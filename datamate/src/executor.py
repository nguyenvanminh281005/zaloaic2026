from __future__ import annotations

import math
import queue
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import duckdb

from src.sql_guard import validate_readonly_sql


_CONNECTION_STATES: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_CONNECTION_LOCKS_GUARD = threading.Lock()


def _connection_lock(conn: duckdb.DuckDBPyConnection) -> threading.Lock:
    with _CONNECTION_LOCKS_GUARD:
        state = _CONNECTION_STATES.get(conn)
        if state is None:
            state = (threading.Lock(), False)
            _CONNECTION_STATES[conn] = state
        return state[0]


def _connection_is_poisoned(conn: duckdb.DuckDBPyConnection) -> bool:
    with _CONNECTION_LOCKS_GUARD:
        state = _CONNECTION_STATES.get(conn)
        return state is not None and state[1]


def _poison_connection(conn: duckdb.DuckDBPyConnection) -> None:
    with _CONNECTION_LOCKS_GUARD:
        lock, _ = _CONNECTION_STATES[conn]
        _CONNECTION_STATES[conn] = (lock, True)


@dataclass
class ExecutionResult:
    success: bool
    sql: str
    columns: List[str] = field(default_factory=list)
    column_types: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    error: Optional[str] = None
    elapsed_ms: float = 0.0


def execute_sql_safely(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    timeout_seconds: float = 10.0,
    max_rows: int = 100_000,
    params: Optional[List[Any]] = None,
    allowed_tables: Optional[set[str]] = None,
) -> ExecutionResult:
    """Validate and execute one read-only query; reject results beyond the row budget."""
    t0 = time.perf_counter()
    if timeout_seconds <= 0 or not math.isfinite(timeout_seconds):
        return ExecutionResult(
            success=False,
            sql=sql,
            error="Query timeout must be greater than zero.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    is_valid, cleaned_or_err = validate_readonly_sql(sql, allowed_tables=allowed_tables)
    if not is_valid:
        return ExecutionResult(
            success=False,
            sql=sql,
            error=cleaned_or_err,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    cleaned_sql = cleaned_or_err

    connection_lock = _connection_lock(conn)
    if _connection_is_poisoned(conn):
        return ExecutionResult(
            success=False,
            sql=cleaned_sql,
            error="DuckDB connection was disabled after a query did not stop within its timeout.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if not connection_lock.acquire(timeout=timeout_seconds):
        return ExecutionResult(
            success=False,
            sql=cleaned_sql,
            error=f"DuckDB connection remained busy for {timeout_seconds}s.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    release_lock = True
    try:
        result_queue: queue.Queue[Tuple[bool, Any]] = queue.Queue(maxsize=1)
        active_connection: List[Optional[duckdb.DuckDBPyConnection]] = [None]

        def _run_query() -> None:
            cursor = None
            try:
                cursor = conn.cursor()
                active_connection[0] = cursor
                # Enforcement in DuckDB, not just the SQL parser. These settings
                # also cover connections supplied by tests or other entrypoints.
                cursor.execute("SET enable_external_access = false")
                cursor.execute("SET autoinstall_known_extensions = false")
                cursor.execute("SET autoload_known_extensions = false")
                cursor.execute("SET memory_limit = '4GB'")
                cursor.execute("SET threads = 2")
                statements = cursor.extract_statements(cleaned_sql)
                if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
                    raise ValueError("DuckDB permits exactly one SELECT statement in this executor.")
                rel = cursor.execute(cleaned_sql, params) if params else cursor.execute(cleaned_sql)
                desc = rel.description or []
                cols = [(d[0], str(d[1])) for d in desc]
                fetched = rel.fetchmany(max_rows + 1)
                result_queue.put((True, (cols, fetched)))
            except Exception as exc:
                result_queue.put((False, exc))
            finally:
                if cursor is not None:
                    cursor.close()

        worker = threading.Thread(target=_run_query, daemon=True)
        worker.start()
        remaining = max(0.0, timeout_seconds - (time.perf_counter() - t0))
        worker.join(remaining)
        if worker.is_alive():
            try:
                active = active_connection[0]
                (active or conn).interrupt()
            except Exception:
                _poison_connection(conn)
                release_lock = False
                return ExecutionResult(
                    success=False,
                    sql=cleaned_sql,
                    error="Query exceeded its timeout and DuckDB could not interrupt it; connection disabled.",
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            worker.join(timeout=1.0)
            if worker.is_alive():
                _poison_connection(conn)
                release_lock = False
                return ExecutionResult(
                    success=False,
                    sql=cleaned_sql,
                    error=(
                        f"Query execution exceeded timeout of {timeout_seconds}s; interrupt requested, "
                        "but the query did not stop within 1s and the connection was disabled."
                    ),
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                )
            return ExecutionResult(
                success=False,
                sql=cleaned_sql,
                error=f"Query execution exceeded timeout of {timeout_seconds}s; DuckDB query was interrupted.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        ok, payload = result_queue.get()
    finally:
        if release_lock:
            connection_lock.release()

    if not ok:
        return ExecutionResult(
            success=False,
            sql=cleaned_sql,
            error=str(payload),
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    columns_with_types, rows = payload
    if len(rows) > max_rows:
        return ExecutionResult(
            success=False,
            sql=cleaned_sql,
            error=f"Query result exceeds the {max_rows}-row result budget; add meaningful filters or aggregation.",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    return ExecutionResult(
        success=True,
        sql=cleaned_sql,
        columns=[name for name, _ in columns_with_types],
        column_types=[column_type for _, column_type in columns_with_types],
        rows=rows,
        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
    )

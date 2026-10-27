from __future__ import annotations

import concurrent.futures
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

import duckdb

from src.sql_guard import validate_readonly_sql


@dataclass
class ExecutionResult:
    success: bool
    sql: str
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    error: Optional[str] = None
    elapsed_ms: float = 0.0


def execute_sql_safely(
    conn: duckdb.DuckDBPyConnection,
    sql: str,
    timeout_seconds: float = 10.0,
    max_rows: int = 1000,
) -> ExecutionResult:
    """Validate and execute a read-only SQL query against the in-memory DuckDB connection with timeout."""
    t0 = time.perf_counter()
    is_valid, cleaned_or_err = validate_readonly_sql(sql)
    if not is_valid:
        return ExecutionResult(
            success=False,
            sql=sql,
            error=cleaned_or_err,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    cleaned_sql = cleaned_or_err

    def _run_query() -> Tuple[List[str], List[Tuple[Any, ...]]]:
        cursor = conn.cursor()
        try:
            rel = cursor.execute(cleaned_sql)
            desc = rel.description or []
            cols = [d[0] for d in desc]
            fetched = rel.fetchmany(max_rows)
            return cols, fetched
        finally:
            cursor.close()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_run_query)
        try:
            cols, rows = future.result(timeout=timeout_seconds)
            return ExecutionResult(
                success=True,
                sql=cleaned_sql,
                columns=cols,
                rows=rows,
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except concurrent.futures.TimeoutError:
            try:
                conn.interrupt()
            except Exception:
                pass
            return ExecutionResult(
                success=False,
                sql=cleaned_sql,
                error=f"Query execution exceeded timeout of {timeout_seconds}s.",
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )
        except Exception as e:
            return ExecutionResult(
                success=False,
                sql=cleaned_sql,
                error=str(e),
                elapsed_ms=(time.perf_counter() - t0) * 1000.0,
            )

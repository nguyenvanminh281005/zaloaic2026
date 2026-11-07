"""Question-local, bounded SQL execution. Model SQL never reaches an unrestricted connection."""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path

import sqlglot
from sqlglot import exp

IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Intentionally an allowlist: new engine functions require review before exposure.
SAFE_FUNCTIONS = set("""ABS ROUND CEIL CEILING FLOOR TRUNC TRUNCATE SQRT POWER POW MOD
COUNT SUM AVG MIN MAX COALESCE NULLIF IF IFNULL GREATEST LEAST
CAST TRY_CAST EXTRACT DATE_TRUNC DATE_PART DATE_DIFF DATEDIFF DATE_ADD
STRFTIME STRPTIME TRY_STRPTIME YEAR MONTH DAY DAYOFMONTH DAYOFWEEK ISODOW
HOUR MINUTE SECOND LAST_DAY MAKE_DATE EPOCH JULIAN
LOWER UPPER TRIM LTRIM RTRIM LENGTH CHAR_LENGTH SUBSTRING SUBSTR LEFT RIGHT STRIP_ACCENTS
REPLACE CONCAT CONCAT_WS STARTS_WITH ENDS_WITH CONTAINS INSTR STRPOS
REGEXP_MATCHES REGEXP_REPLACE REGEXP_EXTRACT SPLIT_PART STRING_SPLIT
STRING_AGG GROUP_CONCAT LIST ARRAY_AGG
JSON_EXTRACT JSON_EXTRACT_STRING JSON_EXTRACT_SCALAR JSON_VALUE JSON_EXISTS JSON_VALID JSON_TYPE
JSON_ARRAY_LENGTH JSON_KEYS JSON_OBJECT JSON_ARRAY TO_JSON
ROW_NUMBER RANK DENSE_RANK LAG LEAD FIRST_VALUE LAST_VALUE NTILE
PERCENT_RANK CUME_DIST NTH_VALUE MEDIAN QUANTILE_CONT STDDEV_POP STDDEV_SAMP
VAR_POP VAR_SAMP FILTER ARRAY_SIZE ARRAY_LENGTH
""".split())


def validate_query(query: str, tables: set[str]) -> str:
    if not isinstance(query, str) or not query.strip() or len(query) > 100_000:
        raise ValueError("query must be nonempty SQL, at most 100000 characters")
    parsed = sqlglot.parse(query, read="duckdb")
    if len(parsed) != 1 or not isinstance(parsed[0], (exp.Select, exp.SetOperation)):
        raise ValueError("Only one SELECT / WITH SELECT / set-operation query is allowed")
    tree = parsed[0]
    ctes = {c.alias.lower() for c in tree.find_all(exp.CTE)}
    forbidden = {"Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command",
                 "Copy", "Attach", "Detach", "Transaction", "Into", "Pragma", "Lock"}
    for node in tree.walk():
        if type(node).__name__ in forbidden:
            raise ValueError(f"Forbidden SQL: {type(node).__name__}")
        if isinstance(node, exp.Identifier) and not IDENTIFIER.fullmatch(node.name):
            raise ValueError(f"Invalid identifier: {node.name!r}; use normalized schema names")
        if isinstance(node, exp.Table):
            if not isinstance(node.this, exp.Identifier) or node.db or node.catalog:
                raise ValueError("File, table-function and cross-schema references are forbidden")
            if node.name.lower() not in tables | ctes:
                raise ValueError(f"Unknown or unauthorized table: {node.name}")
        if isinstance(node, exp.Func):
            name = node.name.upper() if isinstance(node, exp.Anonymous) else node.sql_name().upper()
            # CASE/IF and boolean query constructs are represented as Func by sqlglot.
            if name not in SAFE_FUNCTIONS | {"CASE", "EXISTS", "AND", "OR", "NOT"}:
                # sqlglot normalizes e.g. strftime → TimeToStr and INSTR → StrPosition.
                # Check its DuckDB spelling while still validating every nested node.
                spelling = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)\s*\(", node.sql(dialect="duckdb"))
                if not spelling or spelling.group(1).upper() not in SAFE_FUNCTIONS:
                    raise ValueError(f"Function is not allowed: {name}")
    # Return original text: never silently translate or rewrite arithmetic/limits.
    return query.strip().removesuffix(";")


class SQLWorkspace:
    def __init__(self, db, directory: Path, *, timeout=20.0, max_result_bytes=64 * 1024 * 1024):
        self.db = db
        self.conn = db.conn
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.timeout = timeout
        self.max_result_bytes = max_result_bytes
        self.views: set[str] = set()
        self.next_step = 1
        self.conn.execute("SET memory_limit='512MB'")
        self.conn.execute("SET threads=2")
        self.conn.execute("SET max_temp_directory_size='0B'")
        self.conn.execute("SET enable_external_access=false")
        self.conn.execute("SET autoinstall_known_extensions=false")
        self.conn.execute("SET autoload_known_extensions=false")
        self.conn.execute("SET allow_community_extensions=false")
        self.conn.execute("SET lock_configuration=true")

    def execute(self, query: str) -> dict:
        started = time.perf_counter()
        while f"step_{self.next_step:02d}" in self.db.tables:
            self.next_step += 1
        view = f"step_{self.next_step:02d}"
        artifact = self.directory / f"{view}.jsonl"
        created = False
        timer = None
        expired = threading.Event()
        try:
            query = validate_query(query, {x.lower() for x in self.db.tables} | self.views)
            # Native parser is the final authority on statement kind/count.
            statements = self.conn.extract_statements(query)
            if len(statements) != 1 or statements[0].type.name != "SELECT":
                raise ValueError("DuckDB requires exactly one SELECT statement")

            def interrupt():
                expired.set()
                self.conn.interrupt()

            timer = threading.Timer(self.timeout, interrupt)
            timer.start()
            created = True
            self.conn.execute(f'CREATE TEMP VIEW "{view}" AS {query}')
            cursor = self.conn.execute(f'SELECT * FROM "{view}"')
            schema = [{"name": c[0], "type": str(c[1])} for c in cursor.description]
            if len(schema) > 256:
                raise ValueError("At most 256 result columns; select only relevant columns")
            count, size, preview, preview_bytes, preview_cut = 0, 0, [], 0, False
            with artifact.open("x", encoding="utf-8") as output:
                while True:
                    rows = cursor.fetchmany(256)
                    if not rows:
                        break
                    for row in rows:
                        line = json.dumps(list(row), ensure_ascii=False, default=str)
                        size += len(line.encode("utf-8")) + 1
                        if size > self.max_result_bytes or expired.is_set():
                            raise RuntimeError("Result size limit or query timeout exceeded; aggregate or narrow the query")
                        output.write(line + "\n")
                        count += 1
                        if len(preview) < 10:
                            # Bound both cells and total preview, including a one-row huge string.
                            cells = [v[:500] if isinstance(v, str) else v for v in json.loads(line)]
                            cell_bytes = len(json.dumps(cells, ensure_ascii=False).encode("utf-8"))
                            if preview_bytes + cell_bytes <= 16_000:
                                preview.append(cells)
                                preview_bytes += cell_bytes
                            else:
                                preview_cut = True
            if expired.is_set():
                raise TimeoutError("Query timeout exceeded")
            self.views.add(view)
            self.next_step += 1
            return {"ok": True, "view_name": view, "schema": schema, "row_count": count,
                    "preview": preview, "truncated": preview_cut or count > len(preview) or any(
                        isinstance(v, str) and len(v) >= 500 for row in preview for v in row),
                    "runtime_ms": round((time.perf_counter() - started) * 1000, 2)}
        except Exception as exc:
            if timer:
                timer.cancel()
                timer.join()
                timer = None
            if created:
                self.conn.execute(f'DROP VIEW IF EXISTS "{view}"')
            artifact.unlink(missing_ok=True)
            return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:1500]}",
                    "runtime_ms": round((time.perf_counter() - started) * 1000, 2)}
        finally:
            if timer:
                timer.cancel()
                timer.join()

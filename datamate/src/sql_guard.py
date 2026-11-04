from __future__ import annotations

import re
from typing import Optional, Set, Tuple

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import traverse_scope


_FORBIDDEN_FUNCTIONS = {
    "query",
    "query_table",
    "query_table_scan",
    "getenv",
    "current_setting",
    "set_config",
    "nextval",
    "currval",
    "setval",
    "sleep",
    "system",
    "shell",
    "http_get",
    "http_post",
    "http_head",
    "read_csv",
    "read_csv_auto",
    "read_json",
    "read_json_auto",
    "read_parquet",
    "read_text",
    "read_blob",
    "read_ndjson",
    "sqlite_scan",
    "postgres_scan",
    "mysql_scan",
    "glob",
    "httpfs",
    "iceberg_scan",
}


def extract_sql_from_text(text: str) -> str:
    """Clean markdown code fences or trailing semicolons from generated SQL string."""
    if not text:
        return ""
    s = text.strip()
    m = re.search(r"```(?:sql|duckdb)?\s*(.*?)```", s, re.DOTALL | re.IGNORECASE)
    if m:
        s = m.group(1).strip()
    # Strip trailing semicolon
    s = re.sub(r";+\s*$", "", s).strip()
    return s


def validate_readonly_sql(
    sql: str,
    allowed_tables: Optional[Set[str]] = None,
) -> Tuple[bool, str]:
    """Validate a single SELECT query and restrict its source relations/functions."""
    cleaned = extract_sql_from_text(sql)
    if not cleaned:
        return False, "Empty SQL query."
    if len(cleaned) > 50_000:
        return False, "SQL query exceeds the 50000-character limit."

    try:
        parsed = sqlglot.parse(cleaned, read="duckdb")
    except Exception as e:
        return False, f"SQL syntax error (sqlglot): {e}"

    if not parsed or len(parsed) != 1 or parsed[0] is None:
        return False, "SQL must contain exactly one statement."

    stmt = parsed[0]
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return False, f"Only SELECT / set queries are allowed, got: {type(stmt).__name__}"

    # Resolve CTEs by lexical scope: a CTE called 'private' must not authorize
    # a qualified main.private relation elsewhere in the query.
    physical_tables = []
    for scope in traverse_scope(stmt):
        for _, source in scope.selected_sources.values():
            if isinstance(source, exp.Table):
                physical_tables.append(source)
    for table in physical_tables:
        if not isinstance(table.this, exp.Identifier):
            function = table.this
            name = (function.name if isinstance(function, exp.Anonymous) else function.sql_name() if isinstance(function, exp.Func) else "").casefold()
            if name in {"range", "generate_series", "unnest"}:
                continue
            return False, "Table functions and file scans are not allowed."
        name = table.name
        if not name:
            return False, "A table reference has no name."
        if table.catalog or (table.db and table.db.casefold() != "main"):
            return False, f"Catalog/schema access is not allowed: {table.sql(dialect='duckdb')}."
        qualified = f"{table.db or 'main'}.{name}"
        if allowed_tables is not None and not any(
            candidate.casefold() in {name.casefold(), qualified.casefold()} for candidate in allowed_tables
        ):
            return False, f"Table '{name}' is not in the current business schema."

    for function in stmt.find_all(exp.Func):
        function_name = (
            function.name if isinstance(function, exp.Anonymous) else function.sql_name()
        ).casefold()
        if function_name in _FORBIDDEN_FUNCTIONS:
            return False, f"Function '{function_name}' can access files, networks, or dynamic SQL."

    return True, cleaned

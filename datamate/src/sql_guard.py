from __future__ import annotations

import re
from typing import Tuple

import sqlglot
from sqlglot import exp


_FORBIDDEN_KEYWORDS = re.compile(
    r"\b(?:COPY|ATTACH|DETACH|INSTALL|LOAD|PRAGMA|INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|CALL|EXPORT|IMPORT| read_csv|read_parquet|read_json|sqlite_scan)\b",
    re.IGNORECASE,
)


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


def validate_readonly_sql(sql: str) -> Tuple[bool, str]:
    """Validate that the SQL string is a single, safe, read-only DuckDB SELECT/WITH query."""
    cleaned = extract_sql_from_text(sql)
    if not cleaned:
        return False, "Empty SQL query."

    if _FORBIDDEN_KEYWORDS.search(cleaned):
        return False, f"Forbidden SQL keyword detected in query: {cleaned[:100]}"

    try:
        parsed = sqlglot.parse(cleaned, read="duckdb")
    except Exception as e:
        return False, f"SQL syntax error (sqlglot): {e}"

    if not parsed or len(parsed) != 1 or parsed[0] is None:
        return False, "SQL must contain exactly one statement."

    stmt = parsed[0]
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return False, f"Only SELECT / set queries are allowed, got: {type(stmt).__name__}"

    return True, cleaned

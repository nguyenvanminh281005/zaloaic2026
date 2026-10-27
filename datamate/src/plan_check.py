from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import sqlglot
from sqlglot import exp

from src.ingest import BusinessDatabase
from src.planner import QueryPlan
from src.sql_guard import extract_sql_from_text

_DATE_COL_RE = re.compile(r"ngay|thoi_gian|date|han_|sinh_nhat")
_DATE_LIT_RE = re.compile(r"^\d{4}-\d{2}(-\d{2})?")


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _split_ref(ref: str) -> Tuple[Optional[str], str]:
    s = ref.replace('"', "").replace("`", "").strip()
    if "." in s:
        t, c = s.rsplit(".", 1)
        return t.strip(), c.strip()
    return None, s


def _value_exists(db: BusinessDatabase, table: str, col: str, value: str) -> bool:
    try:
        n = db.conn.execute(
            f"SELECT COUNT(*) FROM {_q(table)} WHERE CAST({_q(col)} AS VARCHAR) = ?", [value]
        ).fetchone()[0]
    except Exception:
        return True  # never block on checker failures
    return n > 0


def _is_text_lookup_col(db: BusinessDatabase, table: str, col: str) -> bool:
    col_type = db.tables[table].column_types.get(col, "")
    return "VARCHAR" in col_type.upper() and not _DATE_COL_RE.search(col)


def _check_column_ref(db: BusinessDatabase, ref: str, where: str) -> Optional[str]:
    table, col = _split_ref(ref)
    if table is None:
        return None
    if table not in db.tables:
        return f"{where}: bảng `{table}` không tồn tại."
    if col not in db.tables[table].column_types:
        cols = ", ".join(db.tables[table].column_types)
        return f"{where}: cột `{table}.{col}` không tồn tại. Các cột của `{table}`: {cols}."
    return None


def _check_slots(db: BusinessDatabase, plan: QueryPlan) -> List[str]:
    issues: List[str] = []
    for t in plan.tables_needed:
        if t not in db.tables:
            issues.append(f"tables_needed: bảng `{t}` không tồn tại.")
    for j in plan.joins:
        sides = [p.strip() for p in j.on.split("=")]
        if len(sides) != 2:
            issues.append(f"joins: '{j.on}' phải có dạng 'bang_a.cot = bang_b.cot'.")
            continue
        for side in sides:
            err = _check_column_ref(db, side, "joins")
            if err:
                issues.append(err)
    for f in plan.filters:
        err = _check_column_ref(db, f.column, "filters")
        if err:
            issues.append(err)
            continue
        table, col = _split_ref(f.column)
        if table is None or f.op not in ("=", "IN") or not _is_text_lookup_col(db, table, col):
            continue
        for v in [x.strip().strip("'") for x in f.value.split("|")] if f.op == "IN" else [f.value.strip().strip("'")]:
            if v and not _value_exists(db, table, col, v):
                issues.append(
                    f"filters: giá trị '{v}' KHÔNG có trong cột `{table}.{col}` -> lọc sẽ ra rỗng. "
                    f"Dùng giá trị/mã chính xác từ resolve_entity (nếu bảng chỉ có cột mã thì lọc bằng `code`)."
                )
    for ref in plan.group_by:
        err = _check_column_ref(db, ref, "group_by")
        if err:
            issues.append(err)
    return issues


def _alias_map(tree: exp.Expression, db: BusinessDatabase) -> Dict[str, str]:
    aliases: Dict[str, str] = {}
    for t in tree.find_all(exp.Table):
        if t.name in db.tables:
            aliases[t.name] = t.name
            if t.alias:
                aliases[t.alias] = t.name
    return aliases


def _resolve_column(col: exp.Column, aliases: Dict[str, str], db: BusinessDatabase) -> Optional[Tuple[str, str]]:
    name = col.name
    if col.table:
        table = aliases.get(col.table)
        return (table, name) if table else None
    owners = {t for t in aliases.values() if name in db.tables[t].column_types}
    return (owners.pop(), name) if len(owners) == 1 else None


def _check_sql_literals(db: BusinessDatabase, sql: str) -> List[str]:
    """Every `col = 'text'` / `col IN ('a','b')` on a text column must hit at least one DB row."""
    try:
        tree = sqlglot.parse_one(extract_sql_from_text(sql), read="duckdb")
    except Exception:
        return []
    if tree is None:
        return []
    aliases = _alias_map(tree, db)
    pairs: List[Tuple[exp.Column, str]] = []
    for eq in tree.find_all(exp.EQ):
        left, right = eq.this, eq.expression
        if isinstance(left, exp.Literal) and isinstance(right, exp.Column):
            left, right = right, left
        if isinstance(left, exp.Column) and isinstance(right, exp.Literal) and right.is_string:
            pairs.append((left, right.this))
    for in_ in tree.find_all(exp.In):
        if isinstance(in_.this, exp.Column):
            for lit in in_.expressions:
                if isinstance(lit, exp.Literal) and lit.is_string:
                    pairs.append((in_.this, lit.this))

    issues: List[str] = []
    seen = set()
    for col, value in pairs:
        resolved = _resolve_column(col, aliases, db)
        if resolved is None or _DATE_LIT_RE.match(value):
            continue
        table, name = resolved
        if name not in db.tables[table].column_types or not _is_text_lookup_col(db, table, name):
            continue
        if (table, name, value) in seen:
            continue
        seen.add((table, name, value))
        if not _value_exists(db, table, name, value):
            issues.append(
                f"sql_query: `{col.sql()} = '{value}'` không khớp dòng nào (giá trị không có trong `{table}.{name}`)."
            )
    return issues


def check_query_plan(db: BusinessDatabase, plan: QueryPlan) -> List[str]:
    """Deterministic machine-plan validation before executing SQL. Returns human/LLM-readable issues."""
    issues = _check_slots(db, plan)
    if plan.sql_query:
        issues.extend(_check_sql_literals(db, plan.sql_query))
    return issues


def unmatched_literals(issues: List[str]) -> List[str]:
    """Extract the unmatched literals from issues so the agent can re-run resolve_entity on them."""
    out: List[str] = []
    for it in issues:
        m = re.search(r"giá trị '([^']+)'", it) or re.search(r"= '([^']+)'` không khớp", it)
        if m and m.group(1) not in out:
            out.append(m.group(1))
    return out

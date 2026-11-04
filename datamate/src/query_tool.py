from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.executor import execute_sql_safely
from src.ingest import BusinessDatabase
from src.schema import strip_accents
from src.tools import find_direct_joins, is_unique_key

# ----------------------------------------------------------------------------------------------
# Tool-call schema. The LLM never writes SQL: it fills these arguments and `compile_query` builds
# a parameterized DuckDB query (all literal values are bound with `?`).
# ----------------------------------------------------------------------------------------------

FilterOp = Literal[
    "=",
    "!=",
    ">",
    ">=",
    "<",
    "<=",
    "between",
    "in",
    "not_in",
    "contains_any",
    "not_contains_any",
    "is_null",
    "not_null",
    "in_step",
    "not_in_step",
    "age_between",
]


class Filter(BaseModel):
    column: str = Field(description="Cột 'bang.cot' hoặc 'fn(bang.cot)' với fn ∈ date|month|year|hour|weekday; trong having là tên metric.")
    op: FilterOp
    value: Optional[str] = Field(default=None, description="Giá trị cho =, !=, >, >=, <, <=.")
    values: List[str] = Field(default_factory=list, description="Danh sách giá trị cho in/not_in/contains_any/not_contains_any; between = [start, end].")
    step: Optional[str] = Field(default=None, description="id step cho in_step/not_in_step (lấy cột đầu tiên của step đó).")
    column2: Optional[str] = Field(default=None, description="So sánh hai cột với = != > >= < <=; không đi kèm value/values/step.")


class Metric(BaseModel):
    name: str = Field(description="Tên cột kết quả (snake_case).")
    agg: Literal["sum", "count", "count_distinct", "avg", "min", "max", "weighted_avg", "value"]
    column: Optional[str] = Field(default=None, description="Cột 'bang.cot'. count không cần cột = COUNT(*), trừ khi distinct=true.")
    distinct: bool = Field(
        default=False,
        description="Chỉ cho count: true = đếm giá trị khác nhau trong column; false = đếm mọi dòng/giá trị không NULL.",
    )
    op: Optional[Literal["*", "-", "+", "/"]] = Field(default=None, description="Biểu thức column op column2 trước khi tổng hợp.")
    column2: Optional[str] = Field(default=None, description="Cột thứ hai; với weighted_avg là cột trọng số.")
    constant: Optional[float] = Field(default=None, description="Hằng số thay column2 cho biểu thức column op constant.")
    column2_default: Optional[float] = Field(default=None, description="Giá trị khi column2 NULL; chỉ dùng 0 cho tổng khoản trả/phát sinh không khớp LEFT JOIN.")
    where: List[Filter] = Field(default_factory=list, description="Điều kiện riêng của metric (tổng hợp có điều kiện).")


class OrderKey(BaseModel):
    key: str = Field(description="Tên metric hoặc cột group_by.")
    desc: bool = True


class Step(BaseModel):
    id: str = Field(description="vd 'q1', 'q2', 'c1'.")
    tool: Literal["query", "compute"]
    source: Optional[str] = Field(default=None, description="query: tên bảng gốc hoặc id của step query trước đó.")
    joins: List[str] = Field(default_factory=list, description="query: điều kiện JOIN 'bang_a.cot = bang_b.cot' (lấy từ join_path).")
    left_joins: List[str] = Field(default_factory=list, description="Nối giữ mọi dòng trái: 'bang.cot = q1.cot'; tổng hợp bảng phải theo khóa TRƯỚC khi nối để không nhân dòng.")
    latest_by: List[str] = Field(default_factory=list, description="Lấy dòng cuối mỗi đối tượng SAU filters: [cột mã, cột ngày giờ, cột thứ tự nếu có]. Chỉ query lấy các cột value, không group/joins; bước sau mới tổng hợp.")
    filters: List[Filter] = Field(default_factory=list)
    group_by: List[str] = Field(default_factory=list)
    metrics: List[Metric] = Field(default_factory=list)
    having: List[Filter] = Field(default_factory=list)
    order_by: List[OrderKey] = Field(default_factory=list)
    limit: Optional[int] = None
    op: Optional[Literal["add", "sub", "mul", "div", "pct", "pct_change", "floordiv", "mod"]] = Field(
        default=None, description="compute: a op b. pct = a*100/b; pct_change = (a-b)*100/b."
    )
    a: Optional[str] = Field(default=None, description="compute: 'q1.ten_metric', 'c1' hoặc số.")
    b: Optional[str] = Field(default=None, description="compute: 'q1.ten_metric', 'c1' hoặc số.")


# ----------------------------------------------------------------------------------------------
# Compiler
# ----------------------------------------------------------------------------------------------

_FN_RE = re.compile(r"^(date|month|year|hour|weekday)\((.+)\)$")
_DATE_LIT_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
_NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")
_DATE_COL_RE = re.compile(r"ngay|thoi_gian|date|han_|sinh_nhat")
# Vietnamese tone placement variants (old vs new style): hủy == huỷ, hóa == hoá
_TONE_VARIANTS = [
    ("ủy", "uỷ"), ("úy", "uý"), ("ùy", "uỳ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
    ("óa", "oá"), ("òa", "oà"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
    ("óe", "oé"), ("òe", "oè"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
]


# Status words in Vietnamese and the English labels some shops export (biz: completed/cancelled/returned)
_STATUS_SYNONYMS = {
    "huy": ["cancel"],
    "tra": ["return", "refund"],
    "tra hang": ["return", "refund"],
    "hoan thanh": ["complete", "done"],
    "dang giao": ["shipping", "deliver"],
}


def _text_variants(value: str) -> List[str]:
    """Lower-cased LIKE patterns for one value: tone-placement variants + status synonyms."""
    out = set(_tone_variants(_nfc_lower(value)))
    a = strip_accents(value).strip()
    for key, syns in _STATUS_SYNONYMS.items():
        if a == key or a.endswith(" " + key) or a.startswith(key + " "):
            out.update(syns)
    return sorted(out)


def _alias_of(ref: str) -> str:
    """Output-column name of a group_by ref: 'month(t.ngay)' -> 'month_ngay', 't.ma_hang' -> 'ma_hang'."""
    s = ref.strip().replace("`", "").replace('"', "")
    m = _FN_RE.match(s)
    if m:
        return f"{m.group(1)}_{m.group(2).strip().rsplit('.', 1)[-1]}"
    return s.rsplit(".", 1)[-1]


def _ref_table(ref: Optional[str]) -> Optional[str]:
    if not ref:
        return None
    s = ref.strip().replace("`", "").replace('"', "")
    m = _FN_RE.match(s)
    if m:
        s = m.group(2).strip()
    return s.rsplit(".", 1)[0] if "." in s else None


class CompileError(Exception):
    pass


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _nfc_lower(s: str) -> str:
    return unicodedata.normalize("NFC", str(s)).lower()


def _tone_variants(s: str) -> List[str]:
    out = {s}
    for a, b in _TONE_VARIANTS:
        for v in list(out):
            if a in v:
                out.add(v.replace(a, b))
            if b in v:
                out.add(v.replace(b, a))
    return sorted(out)


@dataclass
class _Scope:
    """Relations visible in one query: name -> {column: duckdb type}."""

    relations: Dict[str, Dict[str, str]] = field(default_factory=dict)


@dataclass
class CompiledQuery:
    sql: str
    params: List[Any]
    output_columns: List[str]
    output_types: Dict[str, str] = field(default_factory=dict)
    unique_columns: List[str] = field(default_factory=list)


@dataclass
class StepResult:
    step_id: str
    tool: str
    sql: Optional[str] = None
    params: List[Any] = field(default_factory=list)
    columns: List[str] = field(default_factory=list)
    rows: List[Tuple[Any, ...]] = field(default_factory=list)
    value: Any = None
    error: Optional[str] = None

    def to_log(self, max_rows: int = 20) -> Dict[str, Any]:
        d: Dict[str, Any] = {"id": self.step_id, "tool": self.tool}
        if self.sql is not None:
            d["sql"] = self.sql
            d["params"] = [str(p) for p in self.params]
        if self.tool == "compute":
            d["value"] = _jsonable(self.value)
        else:
            d["columns"] = self.columns
            d["rows"] = [[_jsonable(c) for c in r] for r in self.rows[:max_rows]]
            d["row_count"] = len(self.rows)
        if self.error:
            d["error"] = self.error
        return d


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, bool)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else str(v)
    if isinstance(v, Decimal):
        return float(v)
    return str(v)


class QueryCompiler:
    def __init__(self, db: BusinessDatabase) -> None:
        self.db = db
        self.compiled: Dict[str, CompiledQuery] = {}
        self.deps: Dict[str, List[str]] = {}
        self._join_cache: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        self._unique_cache: Dict[Tuple[str, str], bool] = {}

    def _unique(self, table: str, col: str) -> bool:
        if table not in self.db.tables:
            return table in self.compiled and col in self.compiled[table].unique_columns
        return is_unique_key(self.db, table, col, self._unique_cache)

    def _auto_path(self, joined: List[str], target: str) -> Optional[List[Tuple[str, str, str, str]]]:
        """Hops (old_table, old_col, new_table, new_col) from the joined tables to `target`, preferring
        many-to-one hops (key unique on the side being added) so source rows are never multiplied."""
        db_joined = [t for t in joined if t in self.db.tables]
        fallback: Optional[List[Tuple[str, str, str, str]]] = None
        for old in db_joined:
            for j in find_direct_joins(self.db, old, target, self._join_cache):
                hop = (old, j["left"], target, j["right"])
                if self._unique(target, j["right"]):
                    return [hop]
                fallback = fallback or [hop]
        for old in db_joined:
            for mid in sorted(self.db.tables):
                if mid in joined or mid == target:
                    continue
                for j1 in find_direct_joins(self.db, old, mid, self._join_cache):
                    if not self._unique(mid, j1["right"]):
                        continue
                    for j2 in find_direct_joins(self.db, mid, target, self._join_cache):
                        if self._unique(target, j2["right"]):
                            return [(old, j1["left"], mid, j1["right"]), (mid, j2["left"], target, j2["right"])]
        return fallback

    # -------------------------------------------------------------- column refs
    def _resolve(self, ref: str, scope: _Scope) -> Tuple[str, str, str]:
        """Return (sql_expr, column_name, duckdb_type) for 'rel.col' / 'col' / 'fn(rel.col)'."""
        s = ref.strip().replace("`", "").replace('"', "")
        m = _FN_RE.match(s)
        fn = None
        if m:
            fn, s = m.group(1), m.group(2).strip()
        if "." in s:
            rel, col = s.rsplit(".", 1)
            if rel not in scope.relations:
                raise CompileError(
                    f"'{ref}': bảng/step `{rel}` không nằm trong source/joins của query này. Đang có: {sorted(scope.relations)}."
                )
            cols = scope.relations[rel]
            if col not in cols:
                owners = sorted(t for t, m in self.db.tables.items() if col in m.column_types)
                hint = f" Cột `{col}` có ở bảng {owners}: ghi '{owners[0]}.{col}', hệ thống tự nối." if owners else ""
                raise CompileError(f"'{ref}': cột `{col}` không có trong `{rel}`. Các cột: {list(cols)}.{hint}")
        else:
            col = s
            owners = [r for r, cols in scope.relations.items() if col in cols]
            if len(owners) != 1:
                raise CompileError(
                    f"'{ref}': cần ghi rõ 'bang.cot' ({'không bảng nào có cột này' if not owners else 'nhiều bảng có cột này: ' + str(owners)})."
                )
            rel = owners[0]
        ctype = scope.relations[rel][col]
        base = f"{_q(rel)}.{_q(col)}"
        if fn is None:
            return base, col, ctype
        txt = f"CAST({base} AS VARCHAR)"
        expr = {
            "date": f"SUBSTR({txt}, 1, 10)",
            "month": f"SUBSTR({txt}, 1, 7)",
            "year": f"SUBSTR({txt}, 1, 4)",
            "hour": f"TRY_CAST(REGEXP_EXTRACT({txt}, '(\\d{{1,2}}):\\d{{2}}', 1) AS INTEGER)",
            "weekday": f"ISODOW(TRY_CAST(SUBSTR({txt}, 1, 10) AS DATE))",
        }[fn]
        return expr, f"{fn}_{col}", "INTEGER" if fn in ("hour", "weekday") else "VARCHAR"

    @staticmethod
    def _is_numeric_type(ctype: str) -> bool:
        t = ctype.upper()
        return any(k in t for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "NUMERIC"))

    def _operand(self, expr: str, ctype: str, value: str, params: List[Any]) -> Tuple[str, str]:
        """Return (lhs_expr, placeholder) adapting the column expression to the literal's kind."""
        v = str(value).strip()
        if _DATE_LIT_RE.match(v) and not self._is_numeric_type(ctype):
            params.append(v)
            return f"SUBSTR(CAST({expr} AS VARCHAR), 1, {len(v)})", "?"
        if _NUM_RE.match(v):
            params.append(float(v))
            if self._is_numeric_type(ctype):
                return expr, "?"
            return f"TRY_CAST({expr} AS DOUBLE)", "?"
        if self._is_numeric_type(ctype):
            raise CompileError(f"Giá trị '{v}' không phải số nhưng cột kiểu {ctype}.")
        params.append(unicodedata.normalize("NFC", v))
        return expr, "?"

    def _filter_sql(self, f: Filter, scope: _Scope, params: List[Any], ctes: List[str]) -> str:
        expr, col, ctype = self._resolve(f.column, scope)
        op = f.op
        if f.column2 is not None:
            if op not in ("=", "!=", ">", ">=", "<", "<=") or f.value is not None or f.values or f.step:
                raise CompileError("So sánh hai cột chỉ nhận toán tử so sánh, không kèm literal/step.")
            other, _, _ = self._resolve(f.column2, scope)
            return f"{expr} {op} {other}"
        if op in ("is_null", "not_null"):
            return f"{expr} IS {'NOT ' if op == 'not_null' else ''}NULL"
        if op == "age_between":
            if not f.value or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", f.value) or len(f.values) not in (1, 2):
                raise CompileError("age_between cần value=ngày hỏi YYYY-MM-DD, values=[tuổi tối thiểu, tối đa] (bỏ tối đa nếu không chặn trên).")
            if not all(re.fullmatch(r"\d+", v) for v in f.values):
                raise CompileError("age_between: tuổi nợ phải là số ngày nguyên không âm.")
            params.extend([f.value, int(f.values[0])])
            age = f"DATE_DIFF('day', CAST(SUBSTR(CAST({expr} AS VARCHAR),1,10) AS DATE), CAST(? AS DATE))"
            if len(f.values) == 1:
                return f"{age} >= ?"
            if int(f.values[0]) > int(f.values[1]):
                raise CompileError("age_between: cận dưới lớn hơn cận trên.")
            params.append(int(f.values[1]))
            return f"{age} BETWEEN ? AND ?"
        if op in ("in_step", "not_in_step"):
            if not f.step or f.step not in self.compiled:
                raise CompileError(f"Filter {op}: step '{f.step}' chưa được định nghĩa ở trước.")
            self._add_dep(ctes, f.step)
            first = self.compiled[f.step].output_columns[0]
            neg = "NOT " if op == "not_in_step" else ""
            return f"{expr} {neg}IN (SELECT {_q(first)} FROM {_q(f.step)} WHERE {_q(first)} IS NOT NULL)"
        if op in ("=", "!=", ">", ">=", "<", "<="):
            if f.value is None:
                raise CompileError(f"Filter '{f.column} {op}' thiếu `value`.")
            lhs, ph = self._operand(expr, ctype, f.value, params)
            if op == "!=":  # SQL `<>` drops NULLs; "not X" keeps rows with no value
                return f"({expr} IS NULL OR {lhs} <> {ph})"
            return f"{lhs} {op} {ph}"
        if op == "between":
            if len(f.values) != 2:
                raise CompileError(f"Filter '{f.column} between' cần `values` = [start, end].")
            # each bound at its own precision: between '2026-04-01' and '2026-05' keeps all of May
            lo, _ = self._operand(expr, ctype, f.values[0], params)
            hi, _ = self._operand(expr, ctype, f.values[1], params)
            return f"{lo} >= ? AND {hi} <= ?"
        if op in ("in", "not_in"):
            if not f.values:
                raise CompileError(f"Filter '{f.column} {op}' thiếu `values`.")
            parts = []
            lhs = expr
            for v in f.values:
                lhs, ph = self._operand(expr, ctype, v, params)
                parts.append(ph)
            neg = "NOT " if op == "not_in" else ""
            return f"{lhs} {neg}IN ({', '.join(parts)})"
        if op in ("contains_any", "not_contains_any"):
            if not f.values:
                raise CompileError(f"Filter '{f.column} {op}' thiếu `values`.")
            likes = []
            for v in f.values:
                for var in _text_variants(v):
                    params.append(f"%{var}%")
                    likes.append(f"LOWER(CAST({expr} AS VARCHAR)) LIKE ?")
            any_sql = "(" + " OR ".join(likes) + ")"
            if op == "contains_any":
                return any_sql
            return f"({expr} IS NULL OR NOT {any_sql})"
        raise CompileError(f"op không hỗ trợ: {op}")

    def _add_dep(self, ctes: List[str], step_id: str) -> None:
        for d in self.deps.get(step_id, []):
            self._add_dep(ctes, d)
        if step_id not in ctes:
            ctes.append(step_id)

    def _metric_sql(self, m: Metric, scope: _Scope, params: List[Any], ctes: List[str]) -> str:
        if m.distinct and m.agg != "count":
            raise CompileError(f"Metric '{m.name}': distinct chỉ dùng với agg='count'.")
        if m.distinct and not m.column:
            raise CompileError(f"Metric '{m.name}': count distinct cần `column`; không thể dùng COUNT(DISTINCT *).")
        if m.agg == "count" and not m.column:
            inner = "*"
        else:
            if not m.column:
                raise CompileError(f"Metric '{m.name}' ({m.agg}) thiếu `column`.")
            inner, _, ctype = self._resolve(m.column, scope)
            if m.agg in ("sum", "avg", "weighted_avg") and not self._is_numeric_type(ctype):
                inner = f"TRY_CAST({inner} AS DOUBLE)"
            if m.op or m.constant is not None or (m.column2 and m.agg != "weighted_avg"):
                if not m.op or (m.column2 is None) == (m.constant is None):
                    raise CompileError(f"Metric '{m.name}': op cần đúng một trong column2 hoặc constant.")
                if m.constant is not None:
                    if not math.isfinite(m.constant):
                        raise CompileError("constant phải là số hữu hạn.")
                    params.append(m.constant)
                    inner2 = "?"
                else:
                    inner2, _, ctype2 = self._resolve(m.column2, scope)
                    if not self._is_numeric_type(ctype2):
                        inner2 = f"TRY_CAST({inner2} AS DOUBLE)"
                    if m.column2_default is not None:
                        if not math.isfinite(m.column2_default):
                            raise CompileError("column2_default phải là số hữu hạn.")
                        inner2 = f"COALESCE({inner2}, ?)"
                        params.append(m.column2_default)
                if m.agg == "weighted_avg":
                    raise CompileError(f"Metric '{m.name}' weighted_avg: dùng column (giá trị) + column2 (trọng số), không dùng op.")
                if m.op == "/":
                    inner = f"({inner} / NULLIF({inner2}, 0))"
                else:
                    inner = f"({inner} {m.op} {inner2})"
        filt = ""
        if m.where:
            conds = [self._filter_sql(f, scope, params, ctes) for f in m.where]
            filt = " FILTER (WHERE " + " AND ".join(conds) + ")"
        if m.agg == "weighted_avg":
            if not m.column2:
                raise CompileError(f"Metric '{m.name}' weighted_avg cần `column2` = cột trọng số.")
            w, _, wtype = self._resolve(m.column2, scope)
            if not self._is_numeric_type(wtype):
                w = f"TRY_CAST({w} AS DOUBLE)"
            base, _, _ = self._resolve(m.column, scope)
            return f"SUM({base} * {w}){filt} / NULLIF(SUM({w}){filt}, 0)"
        if m.agg == "count_distinct" or (m.agg == "count" and m.distinct):
            return f"COUNT(DISTINCT {inner}){filt}"
        if m.agg == "value":
            return f"MIN({inner}){filt}"
        return f"{m.agg.upper()}({inner}){filt}"

    def compile(self, step: Step) -> CompiledQuery:
        if not step.source:
            raise CompileError("query thiếu `source` (tên bảng hoặc id step trước).")
        scope = _Scope()
        ctes: List[str] = []

        def add_relation(name: str) -> None:
            if name in self.db.tables:
                scope.relations[name] = dict(self.db.tables[name].column_types)
            elif name in self.compiled:
                scope.relations[name] = dict(self.compiled[name].output_types) or {c: "DOUBLE" for c in self.compiled[name].output_columns}
                self._add_dep(ctes, name)
            else:
                raise CompileError(
                    f"`{name}` không phải bảng hay step đã có. Bảng hợp lệ: {sorted(self.db.tables)}; step: {sorted(self.compiled)}."
                )

        add_relation(step.source)
        from_sql = _q(step.source)
        joined: List[str] = [step.source]
        fanned: set = set()  # tables whose rows are repeated by a one-to-many join

        def attach(old_t: str, old_c: str, new_t: str, new_c: str, left: bool = False) -> None:
            nonlocal from_sql
            add_relation(new_t)
            ea, _, _ = self._resolve(f"{old_t}.{old_c}", scope)
            eb, _, _ = self._resolve(f"{new_t}.{new_c}", scope)
            from_sql += f" {'LEFT JOIN' if left else 'JOIN'} {_q(new_t)} ON CAST({ea} AS VARCHAR) = CAST({eb} AS VARCHAR)"
            if not self._unique(new_t, new_c):
                fanned.update(joined)  # every existing row repeats once per matching new row
            if not self._unique(old_t, old_c):
                fanned.add(new_t)
            joined.append(new_t)

        for j, left_join in [(j, False) for j in step.joins] + [(j, True) for j in step.left_joins]:
            sides = [p.strip() for p in j.split("=")]
            if len(sides) != 2 or any("." not in p for p in sides):
                raise CompileError(f"join '{j}' phải có dạng 'bang_a.cot = bang_b.cot'.")
            (ta, ca), (tb, cb) = (p.replace('"', "").rsplit(".", 1) for p in sides)
            if ta in joined and tb in joined:
                continue  # already connected (e.g. by an earlier automatic join)
            if ta not in joined and tb not in joined:
                raise CompileError(
                    f"join '{j}': mỗi join phải nối đúng 1 bảng mới vào {joined} (thứ tự joins theo chuỗi)."
                )
            if ta in joined:
                attach(ta, ca, tb, cb, left_join)
            else:
                if left_join:
                    raise CompileError("LEFT JOIN: phía trái phải có trong source trước; không tự đảo chiều.")
                attach(tb, cb, ta, ca)

        # Automatic joins: any 'bang.cot' of a table not yet in scope is reached through verified keys
        refs = list(step.group_by) + [c for f in step.filters for c in (f.column, f.column2) if c]
        for m in step.metrics:
            refs += [m.column, m.column2] + [c for f in m.where for c in (f.column, f.column2) if c]
        for ref in refs:
            t = _ref_table(ref)
            if not t or t in joined or t not in self.db.tables:
                continue
            path = self._auto_path(joined, t)
            if path is None:
                raise CompileError(
                    f"Không tìm được cột khoá để nối từ {joined} tới `{t}` (cần cho '{ref}'). "
                    f"Đổi `source`, hoặc tách step và dùng in_step."
                )
            for hop in path:
                if hop[2] not in joined:
                    attach(*hop)

        # One-to-many joins repeat the '1'-side rows: SUM/AVG/COUNT over its columns would be multiplied
        for m in step.metrics:
            if m.agg not in ("sum", "avg", "weighted_avg") and not (m.agg == "count" and m.column):
                continue
            for c in (m.column, m.column2):
                t = _ref_table(c)
                if t and t in fanned:
                    raise CompileError(
                        f"Metric '{m.name}': cột '{c}' bị lặp lại theo số dòng của bảng chi tiết khi nối "
                        f"(quan hệ 1-nhiều) nên {m.agg.upper()} sẽ bị nhân. Hãy đặt `source` là bảng chứa cột cần tính "
                        f"và lọc bảng kia bằng in_step, hoặc dùng count_distinct."
                    )

        params: List[Any] = []
        select_parts: List[str] = []
        out_cols: List[str] = []
        out_types: Dict[str, str] = {}
        group_exprs: List[str] = []
        key_like: List[Tuple[str, str]] = []
        for g in step.group_by:
            expr, col, ctype = self._resolve(g, scope)
            out_types[col] = ctype
            group_exprs.append(expr)
            select_parts.append(f"{expr} AS {_q(col)}")
            out_cols.append(col)
            key_like.append((col, expr))
        metric_params: List[Any] = []
        aggregated = bool(step.group_by) or any(m.agg != "value" for m in step.metrics)
        for m in step.metrics:
            if (m.agg == "value" and not m.op and m.name in out_cols
                    and any(_alias_of(g) == _alias_of(m.column or "") for g in step.group_by)):
                continue
            if not aggregated and m.agg == "value" and not m.op:
                expr, _, _ = self._resolve(m.column or "", scope)
                select_parts.append(f"{expr} AS {_q(m.name)}")
            else:
                if not aggregated and m.agg == "value" and m.op:
                    raise CompileError("Biểu thức từng dòng: dùng aggregate sum/min/max và group_by khóa dòng; value chỉ lấy cột.")
                select_parts.append(f"{self._metric_sql(m, scope, metric_params, ctes)} AS {_q(m.name)}")
            out_cols.append(m.name)
            out_types[m.name] = self._resolve(m.column, scope)[2] if m.agg in ("value", "min", "max") and m.column and not m.op else "DOUBLE"
        if not select_parts:
            # A query that only filters, sorts or slices a previous result is a
            # projection, not an aggregation with a missing metric declaration.
            for column,ctype in scope.relations[step.source].items():
                select_parts.append(f'{_q(step.source)}.{_q(column)} AS {_q(column)}')
                out_cols.append(column)
                out_types[column] = ctype
        if len(set(out_cols)) != len(out_cols):
            raise CompileError(f"Tên cột kết quả bị trùng: {out_cols}.")

        where_params: List[Any] = []
        where = [self._filter_sql(f, scope, where_params, ctes) for f in step.filters]

        out_scope = _Scope(relations={"__out__": dict(out_types)})
        having_params: List[Any] = []
        having: List[str] = []
        for h in step.having:
            name = h.column.strip()
            if name not in out_cols:
                name = _alias_of(name)
            if name not in out_cols:
                raise CompileError(f"having '{name}' phải là tên metric/cột kết quả: {out_cols}.")
            h2 = h.model_copy(update={"column": f"__out__.{name}"})
            having.append(self._filter_sql(h2, out_scope, having_params, ctes).replace('"__out__".', ""))

        order_parts: List[str] = []
        for o in step.order_by:
            key = o.key if o.key in out_cols else _alias_of(o.key)
            if key not in out_cols:
                raise CompileError(f"order_by '{o.key}' phải là tên metric/cột group_by: {out_cols}.")
            order_parts.append(f"{_q(key)} {'DESC' if o.desc else 'ASC'}")
        if order_parts:
            # Rulebook: ties are broken by code ascending (no code -> by name): append group keys, codes first.
            ordered_keys = [c for c, _ in key_like if c.startswith("ma_") or c.endswith("_id")] + [
                c for c, _ in key_like if not (c.startswith("ma_") or c.endswith("_id"))
            ]
            for c in ordered_keys:
                if not any(p.startswith(_q(c) + " ") for p in order_parts):
                    order_parts.append(f"{_q(c)} ASC")

        body = f"SELECT {', '.join(select_parts)} FROM {from_sql}"
        if where:
            body += " WHERE " + " AND ".join(where)
        if step.latest_by:
            if aggregated or step.joins or step.left_joins or len(scope.relations) != 1 or len(step.latest_by) not in (2, 3):
                raise CompileError("latest_by: lấy cột value từ một bảng, filters ngày trước; cần [mã,ngày giờ,thứ tự tuỳ chọn]. Tổng hợp ở step sau.")
            keys = [self._resolve(ref, scope)[0] for ref in step.latest_by]
            rank = f"DENSE_RANK() OVER (PARTITION BY {keys[0]} ORDER BY " + ", ".join(f"{ref} DESC NULLS LAST" for ref in keys[1:]) + ")"
            ties = "COUNT(*) OVER (PARTITION BY " + ", ".join(keys) + ")"
            body += (f" QUALIFY CASE WHEN {rank} = 1 AND {ties} > 1 "
                     f"THEN error('latest_by: ambiguous latest row; provide a unique sequence') ELSE {rank} = 1 END")
        if group_exprs:
            body += " GROUP BY " + ", ".join(group_exprs)
        if having:
            # HAVING over output aliases: wrap so aliases are addressable
            body = f"SELECT * FROM ({body}) AS t WHERE " + " AND ".join(having)
        if order_parts:
            body += " ORDER BY " + ", ".join(order_parts)
        if step.limit is not None and step.limit > 0:
            body += f" LIMIT {int(step.limit)}"

        # Parameter order must follow placeholder order in the final text: CTEs, SELECT metrics, WHERE, HAVING
        cte_params: List[Any] = []
        cte_sql: List[str] = []
        for cid in ctes:
            cq = self.compiled[cid]
            cte_sql.append(f"{_q(cid)} AS ({cq.sql})")
            cte_params.extend(cq.params)
        sql = ("WITH " + ", ".join(cte_sql) + " " if cte_sql else "") + body
        all_params = cte_params + metric_params + where_params + having_params
        # CTE bodies are inlined already-resolved: store the body only (deps re-attached by callers)
        unique = [_alias_of(step.group_by[0])] if len(step.group_by) == 1 else []
        if step.latest_by:
            unique = [m.name for m in step.metrics if m.column == step.latest_by[0] and m.agg == "value"]
        self.compiled[step.id] = CompiledQuery(sql=body, params=metric_params + where_params + having_params, output_columns=out_cols, output_types=out_types, unique_columns=unique)
        self.deps[step.id] = list(ctes)
        return CompiledQuery(sql=sql, params=all_params, output_columns=out_cols)


# ----------------------------------------------------------------------------------------------
# Value checks (filter literal must exist in the column) — catches "name compared with code column"
# ----------------------------------------------------------------------------------------------


def _logic_issues(step: Step) -> List[str]:
    """A global filter that excludes X while a metric counts X always yields 0 (classic cancel-rate bug)."""
    issues: List[str] = []
    excluded = {
        strip_accents(v).strip()
        for f in step.filters
        if f.op in ("not_contains_any", "not_in", "!=")
        for v in (f.values or [f.value or ""])
    }
    for m in step.metrics:
        for f in m.where:
            if f.op not in ("contains_any", "in", "="):
                continue
            for v in f.values or [f.value or ""]:
                a = strip_accents(v).strip()
                if a and any(a in x or x in a for x in excluded if x):
                    issues.append(
                        f"Mâu thuẫn: `filters` đang loại '{v}' nhưng metric '{m.name}' lại đếm '{v}' -> luôn = 0. "
                        f"Tỉ lệ huỷ: mẫu số là MỌI đơn đặt trong kỳ (mọi trạng thái) — bỏ filter loại trạng thái ở `filters`."
                    )
                    return issues
    return issues


def _literal_issues(db: BusinessDatabase, step: Step) -> List[str]:
    issues: List[str] = []
    filters = list(step.filters) + [f for m in step.metrics for f in m.where]
    for f in filters:
        if f.op not in ("=", "in", "contains_any") or _FN_RE.match(f.column.strip()):
            continue
        ref = f.column.strip().replace('"', "")
        if "." not in ref:
            continue
        table, col = ref.rsplit(".", 1)
        if table not in db.tables:
            continue
        ctype = db.tables[table].column_types.get(col, "")
        if "VARCHAR" not in ctype.upper() or _DATE_COL_RE.search(col):
            continue
        vals = [f.value] if f.op == "=" else list(f.values)
        for v in vals:
            if v is None or _DATE_LIT_RE.match(str(v).strip()):
                continue
            if f.op == "contains_any":
                pats = [f"%{x}%" for x in _text_variants(v)]
                cond = " OR ".join(f'LOWER(CAST("{col}" AS VARCHAR)) LIKE ?' for _ in pats)
                args: List[Any] = pats
            else:
                cond = f'CAST("{col}" AS VARCHAR) = ?'
                args = [unicodedata.normalize("NFC", str(v).strip())]
            try:
                n = db.conn.execute(f'SELECT COUNT(*) FROM "{table}" WHERE {cond}', args).fetchone()[0]
            except Exception:
                continue
            if n == 0:
                issues.append(
                    f"giá trị '{v}' KHÔNG có trong cột `{table}.{col}` -> lọc sẽ ra rỗng. "
                    f"Dùng giá trị/mã chính xác từ resolve_entity (bảng chỉ có cột mã thì lọc bằng `code`)."
                )
    return issues


# ----------------------------------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------------------------------


def _ref_value(ref: str, results: Dict[str, StepResult]) -> float:
    s = str(ref).strip()
    if _NUM_RE.match(s):
        return float(s)
    if re.match(r"^\w+\(.*\)$", s):
        raise CompileError(
            f"compute: '{ref}' không hợp lệ — compute chỉ nhận 'step.cot', id compute hoặc số. "
            f"Muốn đếm/tổng hợp thì thêm 1 step query (vd source='q2', metric count) rồi tham chiếu step đó."
        )
    sid, _, col = s.partition(".")
    r = results.get(sid)
    if r is None:
        raise CompileError(f"compute: tham chiếu '{ref}' tới step chưa chạy.")
    if r.tool == "compute":
        val = r.value
    else:
        if len(r.rows) != 1:
            raise CompileError(
                f"compute: step {sid} trả về {len(r.rows)} dòng, cần đúng 1 dòng để lấy '{ref}'. "
                f"Muốn đếm số dòng của {sid} thì thêm step {{'id': 'q9', 'tool': 'query', 'source': '{sid}', "
                f"'metrics': [{{'name': 'n', 'agg': 'count'}}]}} rồi dùng 'q9.n'."
            )
        if col:
            if col not in r.columns:
                col = _alias_of(col)
            if col not in r.columns:
                raise CompileError(f"compute: step {sid} không có cột '{col}'. Có: {r.columns}.")
            val = r.rows[0][r.columns.index(col)]
        else:
            val = r.rows[0][0]
    if val is None:
        raise CompileError(f"compute: '{ref}' = NULL (không có dòng khớp điều kiện).")
    try:
        return float(val)
    except (TypeError, ValueError):
        raise CompileError(f"compute: '{ref}' = {val!r} không phải số.")


def _compute(step: Step, results: Dict[str, StepResult]) -> float:
    if not (step.op and step.a is not None and step.b is not None):
        raise CompileError(f"compute {step.id} cần `op`, `a`, `b`.")
    a, b = _ref_value(step.a, results), _ref_value(step.b, results)
    if step.op in ("div", "pct", "pct_change", "floordiv", "mod") and b == 0:
        raise CompileError(f"compute {step.id}: chia cho 0 ({step.b} = 0).")
    return {
        "add": lambda: a + b,
        "sub": lambda: a - b,
        "mul": lambda: a * b,
        "div": lambda: a / b,
        "pct": lambda: a * 100.0 / b,
        "pct_change": lambda: (a - b) * 100.0 / b,
        "floordiv": lambda: float(math.floor(a / b)),
        "mod": lambda: a - b * math.floor(a / b),
    }[step.op]()


@dataclass
class RunOutcome:
    results: Dict[str, StepResult]
    errors: List[str]
    columns: List[str] = field(default_factory=list)
    rows: List[List[Any]] = field(default_factory=list)


_THRESHOLD_OPS = (">", ">=", "<", "<=")
_MONEY_COL_RE = re.compile(r"thanh_tien|tien|doanh_thu|tong|amount")


def _drop_line_thresholds(step: Step) -> None:
    """"Đơn có doanh thu ≥ X": the threshold belongs in `having` on the per-order sum. A copy of it left in
    `filters` drops the order's cheaper lines before summing (a 3-line order of 20k each would vanish)."""
    if step.tool != "query" or not step.group_by or not step.having:
        return
    having = {(h.op, str(h.value).strip()) for h in step.having if h.op in _THRESHOLD_OPS}
    step.filters = [
        f
        for f in step.filters
        if not (
            f.op in _THRESHOLD_OPS
            and (f.op, str(f.value).strip()) in having
            and _MONEY_COL_RE.search(f.column.rsplit(".", 1)[-1])
        )
    ]


def _step_deps(step: Step) -> List[str]:
    refs: List[str] = []
    if step.tool == "query":
        if step.source:
            refs.append(step.source)
        for join in step.joins + step.left_joins:
            refs.extend(side.strip().replace('"', '').rsplit('.', 1)[0] for side in join.split('=') if '.' in side)
        for f in list(step.filters) + [w for m in step.metrics for w in m.where]:
            if f.step:
                refs.append(f.step)
    else:
        refs += [str(x).split(".", 1)[0] for x in (step.a, step.b) if x]
    return refs


def _order_steps(steps: Sequence[Step]) -> List[Step]:
    """Run steps after the steps they read (the model sometimes lists q1 before the q2 its in_step uses).
    Stable: an already valid order is kept; a cycle or unknown id leaves the original order."""
    ids = {st.id for st in steps}
    done: List[Step] = []
    placed: set = set()
    pending = list(steps)
    while pending:
        for i, st in enumerate(pending):
            if all(d in placed or d not in ids or d == st.id for d in _step_deps(st)):
                done.append(st)
                placed.add(st.id)
                del pending[i]
                break
        else:
            return list(steps)
    return done


def run_steps(
    db: BusinessDatabase,
    steps: Sequence[Step],
    answer_source: Sequence[str],
    timeout_seconds: float = 10.0,
) -> RunOutcome:
    """Validate, compile and execute the agent's tool steps; build the (columns, rows) answer table."""
    compiler = QueryCompiler(db)
    results: Dict[str, StepResult] = {}
    errors: List[str] = []
    steps = _order_steps(steps)
    for step in steps:
        _drop_line_thresholds(step)
    for step in steps:
        if step.id in results:
            errors.append(f"step id '{step.id}' bị trùng.")
            break
        res = StepResult(step_id=step.id, tool=step.tool)
        results[step.id] = res
        try:
            if step.tool == "compute":
                res.value = _compute(step, results)
                continue
            issues = _logic_issues(step) + _literal_issues(db, step)
            cq = compiler.compile(step)
            res.sql, res.params = cq.sql, cq.params
            if issues:
                raise CompileError(" | ".join(issues))
            ex = execute_sql_safely(db.conn, cq.sql, timeout_seconds=timeout_seconds, params=cq.params)
            if not ex.success:
                raise CompileError(f"DuckDB lỗi: {ex.error}")
            res.columns, res.rows = cq.output_columns, list(ex.rows)
        except CompileError as e:
            res.error = str(e)
            errors.append(f"step {step.id}: {e}")
            break  # later steps usually depend on this one

    out = RunOutcome(results=results, errors=errors)
    if errors:
        return out

    sources = list(answer_source) or ([steps[-1].id] if steps else [])
    if not sources:
        out.errors.append("Không có step nào để lấy đáp án.")
        return out
    try:
        if len(sources) == 1 and "." not in sources[0]:
            r = results.get(sources[0])
            if r is None:
                raise CompileError(f"answer_source '{sources[0]}' không phải step đã chạy.")
            if r.tool == "compute":
                out.columns, out.rows = [r.step_id], [[r.value]]
            else:
                out.columns, out.rows = list(r.columns), [list(x) for x in r.rows]
        elif len(sources) == 1:
            sid, _, col = sources[0].partition(".")
            r = results.get(sid)
            if r is not None and r.tool == "query" and col not in r.columns:
                col = _alias_of(col)
            if r is None or r.tool != "query" or col not in r.columns:
                raise CompileError(
                    f"answer_source '{sources[0]}' không hợp lệ. Cột của {sid}: {r.columns if r else 'step chưa chạy'}."
                )
            idx = r.columns.index(col)
            out.columns, out.rows = [col], [[x[idx]] for x in r.rows]
        else:
            sids = {s.partition(".")[0] for s in sources}
            r = results.get(next(iter(sids))) if len(sids) == 1 else None
            if r is not None and r.tool == "query" and len(r.rows) != 1 and all("." in s for s in sources):
                # several columns of ONE multi-row step = a table (['q1.ten_khach', 'q1.con_no'])
                cols = []
                for s in sources:
                    col = s.partition(".")[2]
                    col = col if col in r.columns else _alias_of(col)
                    if col not in r.columns:
                        raise CompileError(f"answer_source '{s}' không hợp lệ. Cột của {r.step_id}: {r.columns}.")
                    cols.append(col)
                idx = [r.columns.index(c) for c in cols]
                out.columns, out.rows = cols, [[row[i] for i in idx] for row in r.rows]
            else:
                out.columns = list(sources)
                out.rows = [[_ref_value(s, results) for s in sources]]
    except CompileError as e:
        out.errors.append(str(e))
    return out

"""Atomic tools: each step does ONE simple thing on a result whose columns the model already knows.

Why: with the `query` tool the model wrote one step that filtered, joined, grouped and aggregated at once;
the joined relation it reasoned about was never shown to it, and its mistakes were hard to localise. Here:

- every step is `{"id": "s3", "tool": "<name>", "args": [...]}` with POSITIONAL args, no optional ones;
- every result is one of three kinds, so its columns are always known:
    FRAME  rows of ONE described table (filters keep its columns), or a group table [<key>, gia_tri]
    LIST   one column of values (codes, names) — used to connect tables: distinct -> filter_in
    SCALAR one number / text
- there is no free-form join. Tables connect through code lists (`distinct` then `filter_in`), plus
  `attach_column`, a many-to-one lookup (the key must be unique in the looked-up table, so rows are never
  multiplied) that adds exactly one named column.

Each FRAME is materialised as a temp table (literal values bound as parameters), so a step's SQL never
depends on the SQL of earlier steps and errors point at the one step that caused them.
"""
from __future__ import annotations

import json
import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from src.ingest import BusinessDatabase
from src.query_tool import _text_variants
from src.schema import strip_accents
from src.tools import is_unique_key

FRAME, LIST, SCALAR = "frame", "list", "scalar"
GROUP_VALUE_COL = "gia_tri"
_ORD = "_ord"  # hidden row order of sorted frames

_DATE_LIT_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
_NUM_RE = re.compile(r"^-?\d+(\.\d+)?$")
_STEP_ID_RE = re.compile(r"^s\d+$")
_STATUS_COL_RE = re.compile(r"trang_thai|tinh_trang|tinhtrang|status|xu_ly|ghi_chu_tt|ket_qua|tien_do")
_CANCEL_PATS = ["%hủy%", "%huỷ%", "%cancel%"]
_RETURN_PATS = ["%trả%", "%return%", "%refund%", "%hoàn hàng%"]


_LIST_AS_FRAME = {"count_rows", "count_distinct", "sum", "avg", "min", "max"}


class AtomicError(Exception):
    pass


# ----------------------------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class ToolSpec:
    args: Tuple[str, ...]  # kinds: frame | list | num | table | col | value | int
    returns: str
    doc: str


def _f(*args: str, returns: str = FRAME, doc: str = "") -> ToolSpec:
    return ToolSpec(tuple(args), returns, doc)


TOOLS: Dict[str, ToolSpec] = {
    # source
    "table": _f("table", doc="mọi dòng của bảng gốc"),
    # filters: frame -> frame (same columns)
    "filter_eq": _f("frame", "col", "value", doc="giữ dòng có col = value"),
    "filter_ne": _f("frame", "col", "value", doc="giữ dòng có col khác value"),
    "filter_gt": _f("frame", "col", "value", doc="col > value (số hoặc ngày)"),
    "filter_ge": _f("frame", "col", "value", doc="col >= value"),
    "filter_lt": _f("frame", "col", "value", doc="col < value"),
    "filter_le": _f("frame", "col", "value", doc="col <= value"),
    "filter_between": _f("frame", "col", "value", "value", doc="start <= col <= end (gồm 2 đầu; ngày YYYY-MM-DD)"),
    "filter_contains": _f("frame", "col", "value", doc="col chứa chuỗi (không phân biệt hoa thường, hủy=huỷ)"),
    "filter_not_contains": _f("frame", "col", "value", doc="col không chứa chuỗi"),
    "filter_in": _f("frame", "col", "list", doc="col nằm trong LIST của step trước (hoặc giá trị cụ thể 'A, B')"),
    "filter_not_in": _f("frame", "col", "list", doc="col không nằm trong LIST (hoặc giá trị cụ thể)"),
    "filter_null": _f("frame", "col", doc="col trống"),
    "filter_not_null": _f("frame", "col", doc="col không trống"),
    # order status (§1): the status column of the frame is found automatically
    "valid_orders": _f("frame", doc="bỏ dòng của đơn huỷ và đơn trả hàng (§1)"),
    "cancelled_orders": _f("frame", doc="chỉ giữ dòng của đơn huỷ"),
    "returned_orders": _f("frame", doc="chỉ giữ dòng của đơn trả hàng"),
    # derived columns: frame -> frame + 1 column
    "add_month": _f("frame", "col", doc="thêm cột `thang` = YYYY-MM của col ngày"),
    "add_date": _f("frame", "col", doc="thêm cột `ngay` = YYYY-MM-DD của col ngày/giờ"),
    "add_hour": _f("frame", "col", doc="thêm cột `gio` = giờ 0-23 của col thời gian"),
    "add_weekday": _f("frame", "col", doc="thêm cột `thu` = 1 (Thứ Hai) .. 7 (Chủ nhật)"),
    "add_age_days": _f("frame", "col", "value", doc="thêm tuoi_ngay = số ngày từ ngày đặt đến ngày hỏi YYYY-MM-DD; đơn hôm nay = 0, hôm qua = 1"),
    "add_product": _f("frame", "col", "col", doc="thêm cột `tich` = col_a * col_b"),
    "calculate_column": _f("frame", "col", "op", "operand", "new_col", doc="thêm new_col = col op operand; op=+|-|*|/|floordiv|mod; operand là tên cột hoặc số/id SCALAR. Dùng cho còn thiếu, giá sau giảm, số hộp chẵn và phần lẻ"),
    "filter_compare": _f("frame", "col", "op", "col", doc="so hai cột cùng dòng; op = =|!=|>|>=|<|<=. Ngày nên qua add_date trước để so theo ngày, không theo giờ"),
    "latest_rows": _f("frame", "col", "col", "col", doc="dòng cuối mỗi key_col theo date_col rồi tie_col (mã thứ tự); tie_col='-' nếu không cần. Lọc <= ngày hỏi TRƯỚC tool; báo lỗi nếu mốc cuối không duy nhất"),
    "attach_sum": _f("frame", "col", "frame", "col", "col", "new_col", doc="gắn SUM(value_col) của frame phải theo key phải vào frame trái: (trái,key_trái,phải,key_phải,value_col,new_col). Không nhân dòng; không có khoản trả/phát sinh khớp thì tổng=0. Lọc ngày frame phải trước khi gắn"),
    "attach_column": _f(
        "frame", "col", "table", "col", "col",
        doc="thêm cột value_col của bảng khác: (frame, key_col, bang, bang_key_col, bang_value_col); khoá phải duy nhất ở bảng đó",
    ),
    # frame -> list
    "distinct": _f("frame", "col", returns=LIST, doc="LIST các giá trị khác nhau của col (để lọc bảng khác bằng filter_in)"),
    "column_list": _f("frame", "col", returns=LIST, doc="LIST giá trị col theo đúng thứ tự dòng (sau sort/top_k)"),
    # frame -> scalar
    "sum": _f("frame", "col", returns=SCALAR, doc="tổng col"),
    "avg": _f("frame", "col", returns=SCALAR, doc="trung bình cộng col"),
    "min": _f("frame", "col", returns=SCALAR, doc="nhỏ nhất"),
    "max": _f("frame", "col", returns=SCALAR, doc="lớn nhất"),
    "count_rows": _f("frame", returns=SCALAR, doc="đếm mọi dòng/giá trị, CÓ tính trùng; muốn đếm thực thể duy nhất dùng count_distinct theo cột mã"),
    "count_distinct": _f("frame", "col", returns=SCALAR, doc="đếm giá trị KHÁC NHAU của col, KHÔNG tính trùng (vd số đơn = count_distinct mã đơn)"),
    "weighted_avg": _f("frame", "col", "col", returns=SCALAR, doc="bình quân col_gia_tri theo trọng số col_trong_so"),
    "first_value": _f("frame", "col", returns=SCALAR, doc="giá trị col ở dòng đầu (sau sort_desc/sort_asc)"),
    # frame -> group table [key, gia_tri]
    "group_sum": _f("frame", "col", "col", doc="bảng [key_col, gia_tri = tổng value_col] theo từng key"),
    "group_avg": _f("frame", "col", "col", doc="bảng [key_col, gia_tri = trung bình value_col]"),
    "group_max": _f("frame", "col", "col", doc="bảng [key_col, gia_tri = lớn nhất value_col]"),
    "group_min": _f("frame", "col", "col", doc="bảng [key_col, gia_tri = nhỏ nhất value_col]"),
    "group_count_rows": _f("frame", "col", doc="bảng [key_col, gia_tri = số dòng, có tính trùng]"),
    "group_count_distinct": _f("frame", "col", "col", doc="bảng [key_col, gia_tri = số giá trị khác nhau của value_col, không tính trùng]"),
    "aggregate": _f(
        "frame", "group_col", "agg", "col_a", "op", "col_b", returns="frame/scalar",
        doc="tính biểu thức TỪNG DÒNG rồi tổng hợp: agg=sum|avg|min|max; op=+|-|*|/|value. "
        "group_col='-' để ra SCALAR, hoặc tên cột nhóm để ra [group_col, gia_tri]. "
        "op=value chỉ dùng col_a, col_b='-'. Ví dụ (s1, ten_hang, sum, so_luong, *, he_so) "
        "= SUM(so_luong*he_so) theo hàng; KHÔNG phải SUM(so_luong)*SUM(he_so). "
        "NULL không tham gia tổng hợp; chia cho 0 hoặc dữ liệu không phải số báo lỗi.",
    ),
    # order: frame -> frame
    "sort_desc": _f("frame", "col", doc="sắp col giảm dần; bằng nhau thì theo cột đầu (mã) tăng dần"),
    "sort_asc": _f("frame", "col", doc="sắp col tăng dần; bằng nhau thì theo cột đầu tăng dần"),
    "top_k": _f("frame", "int", doc="k dòng đầu (sau sort)"),
    # arithmetic: scalar, scalar -> scalar
    "add": _f("num", "num", returns=SCALAR, doc="a + b"),
    "sub": _f("num", "num", returns=SCALAR, doc="a - b"),
    "mul": _f("num", "num", returns=SCALAR, doc="a * b"),
    "div": _f("num", "num", returns=SCALAR, doc="a / b"),
    "pct": _f("num", "num", returns=SCALAR, doc="a * 100 / b"),
    "pct_change": _f("num", "num", returns=SCALAR, doc="(a - b) * 100 / b"),
    "floordiv": _f("num", "num", returns=SCALAR, doc="floor(a/b): số đơn vị lớn nguyên"),
    "mod": _f("num", "num", returns=SCALAR, doc="a - floor(a/b)*b: phần lẻ theo đơn vị cơ bản"),
}

AtomicToolName = Literal[tuple(TOOLS)]  # type: ignore[valid-type]


class AtomicStep(BaseModel):
    id: str = Field(description="vd 's1', 's2'.")
    tool: AtomicToolName  # type: ignore[valid-type]
    args: List[str] = Field(default_factory=list, description="Đối số theo vị trí, đúng số lượng của tool.")


# ----------------------------------------------------------------------------------------------- runtime
@dataclass
class Result:
    kind: str
    name: str = ""  # temp table (frame/list)
    columns: Dict[str, str] = field(default_factory=dict)  # visible column -> duckdb type
    ordered: bool = False
    value: Any = None  # scalar
    base: str = ""  # base table the frame's rows come from ("" for group tables)
    alias: Dict[str, str] = field(default_factory=dict)  # group tables: aggregated source column -> gia_tri

    def visible(self) -> List[str]:
        return [c for c in self.columns if c != _ORD]


@dataclass
class AtomicOutcome:
    results: Dict[str, Result]
    logs: List[Dict[str, Any]]
    errors: List[str]
    columns: List[str] = field(default_factory=list)
    rows: List[List[Any]] = field(default_factory=list)


def _q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _is_num_type(t: str) -> bool:
    return any(k in t.upper() for k in ("INT", "DOUBLE", "FLOAT", "DECIMAL", "REAL", "NUMERIC", "HUGEINT"))


class AtomicRunner:
    def __init__(self, db: BusinessDatabase, max_preview: int = 10) -> None:
        self.db = db
        self.conn = db.conn
        self.prefix = f"_at_{uuid.uuid4().hex[:8]}_"
        self.results: Dict[str, Result] = {}
        self.temp: List[str] = []
        self.max_preview = max_preview
        self._uniq: Dict[Tuple[str, str], bool] = {}

    # ---------------------------------------------------------------- helpers
    def _frame(self, ref: str) -> Result:
        r = self.results.get(ref)
        if r is None and ref.strip() in self.db.tables:  # a base table name where a step id was expected
            name = ref.strip()
            return Result(FRAME, name=name, columns=dict(self.db.tables[name].column_types), base=name)
        if r is None:
            raise AtomicError(f"'{ref}' không phải step đã chạy. Step có: {sorted(self.results)}.")
        if r.kind != FRAME:
            raise AtomicError(f"'{ref}' là {r.kind.upper()}, tool này cần FRAME (bảng dòng).")
        return r

    def _list(self, sid: str, ref: str, col: str) -> Tuple[Result, bool]:
        """The value list of filter_in/filter_not_in -> (LIST, is_literal). Besides a LIST step it accepts what
        has only one reading: a FRAME holding the same column (or a single column), or literal values
        ('COD', '["A","B"]', 'A, B') -- these compare case-insensitively."""
        ref = ref.strip()
        r = self.results.get(ref)
        if r is not None and r.kind == LIST:
            return r, False
        if r is not None and r.kind == FRAME:
            name = col.strip().strip('"`').rsplit(".", 1)[-1]
            cols = [name] if name in r.columns else r.visible()
            if len(cols) != 1:
                raise AtomicError(f"'{ref}' là FRAME; cần LIST: distinct({ref}, <cột mã>) trước rồi filter_in.")
            lst = self._materialize(f"{sid}_lst", f"SELECT DISTINCT {_q(cols[0])} AS v FROM {_q(r.name)}", [])
            return Result(LIST, name=lst.name, columns={"v": lst.columns["v"]}), False
        if r is not None or _STEP_ID_RE.match(ref) or ref in self.db.tables:
            raise AtomicError(f"'{ref}' phải là LIST (từ distinct/column_list). Step có: {sorted(self.results)}.")
        vals: Any = None
        if ref.startswith("["):
            try:
                vals = json.loads(ref.replace("'", '"'))
            except ValueError:
                vals = None
        if not isinstance(vals, list):
            vals = ref.strip("[]").split(",")
        vals = [unicodedata.normalize("NFC", str(v).strip().strip("'\"")) for v in vals]
        vals = [v for v in vals if v]
        if not vals:
            raise AtomicError(f"'{ref}' phải là LIST (từ distinct/column_list) hoặc giá trị cụ thể.")
        sql = "SELECT * FROM (VALUES " + ", ".join("(?)" for _ in vals) + ") t(v)"
        lst = self._materialize(f"{sid}_lst", sql, vals)
        return Result(LIST, name=lst.name, columns={"v": "VARCHAR"}), True

    def _col(self, fr: Result, col: str) -> Tuple[str, str]:
        c = col.strip().strip('"`')
        if "." in c:
            c = c.rsplit(".", 1)[-1]
        if c not in fr.columns and c in fr.alias:  # `so_luong` after group_sum(.., so_luong) is gia_tri
            c = fr.alias[c]
        if c not in fr.columns or c == _ORD:
            where = [n for n, m in self.db.tables.items() if c in m.column_types]
            hint = f" Cột `{c}` nằm ở bảng {where}: lọc ở bảng đó, distinct mã rồi filter_in sang đây." if where else ""
            raise AtomicError(f"cột `{c}` không có trong kết quả này. Các cột: {fr.visible()}.{hint}")
        return _q(c), fr.columns[c]

    def _num(self, ref: str) -> float:
        s = str(ref).strip()
        if _NUM_RE.match(s):
            return float(s)
        r = self.results.get(s)
        if r is None or r.kind != SCALAR:
            raise AtomicError(f"'{ref}' phải là số hoặc id step SCALAR.")
        if r.value is None:
            raise AtomicError(f"step '{s}' ra NULL.")
        try:
            return float(r.value)
        except (TypeError, ValueError):
            raise AtomicError(f"step '{s}' không phải số: {r.value!r}.")

    def _operand(self, expr: str, ctype: str, value: str, params: List[Any]) -> str:
        v = str(value).strip()
        if _DATE_LIT_RE.match(v) and not _is_num_type(ctype):
            params.append(v)
            return f"SUBSTR(CAST({expr} AS VARCHAR), 1, {len(v)})"
        if _NUM_RE.match(v):
            params.append(float(v))
            return expr if _is_num_type(ctype) else f"TRY_CAST({expr} AS DOUBLE)"
        if _is_num_type(ctype):
            raise AtomicError(f"giá trị '{v}' không phải số nhưng cột kiểu số.")
        params.append(unicodedata.normalize("NFC", v).lower())
        return f"LOWER(TRIM(CAST({expr} AS VARCHAR)))"

    def _materialize(self, sid: str, select_sql: str, params: List[Any], base: str = "", ordered: bool = False) -> Result:
        name = f"{self.prefix}{re.sub(r'[^A-Za-z0-9_]', '_', sid)}"
        self.conn.execute(f"DROP TABLE IF EXISTS {_q(name)}")
        self.conn.execute(f"CREATE TEMP TABLE {_q(name)} AS {select_sql}", params or None)
        self.temp.append(name)
        cols = {r[0]: r[1] for r in self.conn.execute(f"DESCRIBE {_q(name)}").fetchall()}
        return Result(FRAME, name=name, columns=cols, ordered=ordered, base=base)

    def _check_overlap(self, res: Result, fr: Result, expr: str, col: str, lst: Result, lst_ref: str) -> None:
        """filter_in that keeps nothing although both sides have values almost always compares two different
        kinds of code (order ids against item codes): say so at this step instead of a NULL at the end."""
        if self.conn.execute(f"SELECT COUNT(*) FROM {_q(res.name)}").fetchone()[0]:
            return
        n_list = self.conn.execute(f"SELECT COUNT(*) FROM {_q(lst.name)}").fetchone()[0]
        mine = [r[0] for r in self.conn.execute(f"SELECT DISTINCT {expr} FROM {_q(fr.name)} WHERE {expr} IS NOT NULL LIMIT 3").fetchall()]
        if not n_list or not mine:
            return
        theirs = [r[0] for r in self.conn.execute(f"SELECT v FROM {_q(lst.name)} LIMIT 3").fetchall()]
        raise AtomicError(
            f"không giá trị nào của LIST {lst_ref} (vd {theirs}) có trong cột `{col}` (vd {mine}) -> 0 dòng. "
            f"LIST và cột phải cùng loại mã (mã đơn với mã đơn, mã hàng với mã hàng)."
        )

    def _status_col(self, fr: Result) -> str:
        cols = [c for c in fr.visible() if _STATUS_COL_RE.search(c)]
        cols.sort(key=lambda c: -self.conn.execute(f"SELECT COUNT({_q(c)}) FROM {_q(fr.name)}").fetchone()[0])
        if not cols:
            raise AtomicError(
                f"kết quả này không có cột trạng thái đơn ({fr.visible()}). Lọc trạng thái trên bảng đơn rồi "
                f"distinct mã đơn và filter_in sang bảng này."
            )
        return cols[0]

    @staticmethod
    def _likes(expr: str, pats: Sequence[str], params: List[Any]) -> str:
        params.extend(pats)
        return "(" + " OR ".join(f"LOWER(CAST({expr} AS VARCHAR)) LIKE ?" for _ in pats) + ")"

    def _order_by(self, fr: Result) -> str:
        return f" ORDER BY {_q(_ORD)}" if fr.ordered and _ORD in fr.columns else ""

    # ---------------------------------------------------------------- run one step
    def run_step(self, st: AtomicStep) -> Result:
        res = self._run_step(st)
        src = self.results.get(str(st.args[0]).strip()) if st.args else None
        if res.kind == FRAME and not res.alias and src is not None and src.alias and GROUP_VALUE_COL in res.columns:
            res.alias = dict(src.alias)  # filters / sorts of a group table keep its gia_tri alias
        return res

    def _run_step(self, st: AtomicStep) -> Result:
        spec = TOOLS[st.tool]
        a = [str(x) for x in st.args]
        if len(a) != len(spec.args):
            raise AtomicError(f"tool `{st.tool}` cần đúng {len(spec.args)} đối số {list(spec.args)}, nhận {len(a)}.")
        t = st.tool
        params: List[Any] = []

        if t == "table":
            name = a[0].strip()
            if name not in self.db.tables:
                raise AtomicError(f"bảng `{name}` không có. Bảng hợp lệ: {sorted(self.db.tables)}.")
            return Result(FRAME, name=name, columns=dict(self.db.tables[name].column_types), base=name)

        if spec.args and spec.args[0] == "frame":
            lst_in = self.results.get(a[0].strip())
            if t in _LIST_AS_FRAME and lst_in is not None and lst_in.kind == LIST:
                # counting / aggregating a LIST: its single column is the only reading
                fr = Result(FRAME, name=lst_in.name, columns=dict(lst_in.columns))
                a = [a[0]] + ["v"] * (len(a) - 1)
            else:
                fr = self._frame(a[0])
            src = _q(fr.name)

            def keep(where: str) -> Result:
                sql = f"SELECT * FROM {src} WHERE {where}{self._order_by(fr)}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=fr.ordered)

            if t == "filter_compare":
                left, _ = self._col(fr, a[1])
                right, _ = self._col(fr, a[3])
                if a[2] not in ("=", "!=", ">", ">=", "<", "<="):
                    raise AtomicError("filter_compare: op không hợp lệ.")
                return keep(f"{left} {a[2]} {right}")

            if t == "latest_rows":
                key, _ = self._col(fr, a[1])
                date, _ = self._col(fr, a[2])
                order = f"{date} DESC NULLS LAST"
                if a[3] != "-":
                    tie, _ = self._col(fr, a[3])
                    order += f", {tie} DESC NULLS LAST"
                rank = f"DENSE_RANK() OVER (PARTITION BY {key} ORDER BY {order})"
                sql = f"SELECT * FROM {src} QUALIFY {rank} = 1"
                if self.conn.execute(f"SELECT 1 FROM ({sql}) GROUP BY {key} HAVING COUNT(*) > 1 LIMIT 1").fetchone():
                    raise AtomicError("latest_rows: mốc cuối trùng; cần cột thứ tự duy nhất, không tự chọn tồn kho bất kỳ.")
                return self._materialize(st.id, sql, params, base=fr.base)

            if t in ("calculate_column", "attach_sum"):
                new = a[-1].strip()
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", new) or new in fr.columns:
                    raise AtomicError("Tên cột mới phải là định danh không dấu và chưa tồn tại.")
                left, _ = self._col(fr, a[1])
                if t == "attach_sum":
                    other = self._frame(a[2])
                    key, _ = self._col(other, a[3])
                    val, _ = self._col(other, a[4])
                    expr = (f"COALESCE((SELECT SUM(CAST(r.{val} AS DOUBLE)) FROM {_q(other.name)} r "
                            f"WHERE CAST(r.{key} AS VARCHAR) = CAST(f.{left} AS VARCHAR)), 0)")
                else:
                    op = a[2]
                    if op not in ("+", "-", "*", "/", "floordiv", "mod"):
                        raise AtomicError("calculate_column: op không hợp lệ.")
                    if a[3] in fr.columns:
                        right, _ = self._col(fr, a[3])
                        right = f"CAST({right} AS DOUBLE)"
                    else:
                        right = "?"
                        params.append(self._num(a[3]))
                    left = f"CAST({left} AS DOUBLE)"
                    if op in ("/", "floordiv", "mod"):
                        if self.conn.execute(f"SELECT 1 FROM {src} WHERE {right} = 0 LIMIT 1", params).fetchone():
                            raise AtomicError("calculate_column: chia cho 0.")
                    expr = (f"FLOOR({left}/{right})" if op == "floordiv" else
                            f"({left} - FLOOR({left}/{right})*{right})" if op == "mod" else f"({left} {op} {right})")
                    # A placeholder may occur more than once in the remainder expression.
                    if op == "mod" and params:
                        params *= 2
                sql = f"SELECT f.*, {expr} AS {_q(new)} FROM {src} f{self._order_by(fr)}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=fr.ordered)

            if t.startswith("filter_"):
                expr, ctype = self._col(fr, a[1])
                op = t[len("filter_"):]
                if op in ("eq", "ne", "gt", "ge", "lt", "le"):
                    lhs = self._operand(expr, ctype, a[2], params)
                    sym = {"eq": "=", "ne": "<>", "gt": ">", "ge": ">=", "lt": "<", "le": "<="}[op]
                    if op == "ne":  # SQL `<>` drops NULLs; "not X" keeps rows with no value
                        return keep(f"({expr} IS NULL OR {lhs} <> ?)")
                    return keep(f"{lhs} {sym} ?")
                if op == "between":
                    # each bound at its own precision: between '2026-04-01' and '2026-05' keeps all of May
                    lo = self._operand(expr, ctype, a[2], params)
                    hi = self._operand(expr, ctype, a[3], params)
                    return keep(f"{lo} >= ? AND {hi} <= ?")
                if op in ("contains", "not_contains"):
                    cond = self._likes(expr, [f"%{v}%" for v in _text_variants(a[2])], params)
                    return keep(cond if op == "contains" else f"({expr} IS NULL OR NOT {cond})")
                if op in ("in", "not_in"):
                    lst, literal = self._list(st.id, a[2], a[1])
                    neg = "NOT " if op == "not_in" else ""
                    norm = (lambda e: f"LOWER(TRIM(CAST({e} AS VARCHAR)))") if literal else (lambda e: f"CAST({e} AS VARCHAR)")
                    res = keep(f"{norm(expr)} {neg}IN (SELECT {norm('v')} FROM {_q(lst.name)} WHERE v IS NOT NULL)")
                    if op == "in":
                        self._check_overlap(res, fr, expr, a[1], lst, a[2])
                    return res
                if op == "null":
                    return keep(f"{expr} IS NULL")
                if op == "not_null":
                    return keep(f"{expr} IS NOT NULL")

            if t in ("valid_orders", "cancelled_orders", "returned_orders"):
                sc = _q(self._status_col(fr))
                cancel = self._likes(sc, _CANCEL_PATS, params) if t != "returned_orders" else ""
                if t == "valid_orders":
                    ret = self._likes(sc, _RETURN_PATS, params)
                    return keep(f"({sc} IS NULL OR NOT ({cancel} OR {ret}))")
                if t == "cancelled_orders":
                    return keep(cancel)
                return keep(self._likes(sc, _RETURN_PATS, params))

            if t in ("add_month", "add_date", "add_hour", "add_weekday"):
                expr, _ = self._col(fr, a[1])
                txt = f"CAST({expr} AS VARCHAR)"
                new, e = {
                    "add_month": ("thang", f"SUBSTR({txt}, 1, 7)"),
                    "add_date": ("ngay", f"SUBSTR({txt}, 1, 10)"),
                    "add_hour": ("gio", f"TRY_CAST(REGEXP_EXTRACT({txt}, '(\\d{{1,2}}):\\d{{2}}', 1) AS INTEGER)"),
                    "add_weekday": ("thu", f"ISODOW(TRY_CAST(SUBSTR({txt}, 1, 10) AS DATE))"),
                }[t]
                sql = f"SELECT *, {e} AS {_q(new)} FROM {src}{self._order_by(fr)}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=fr.ordered)
            if t == "add_age_days":
                expr, _ = self._col(fr, a[1])
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", a[2]) or "tuoi_ngay" in fr.columns:
                    raise AtomicError("add_age_days cần ngày YYYY-MM-DD và cột tuoi_ngay chưa tồn tại.")
                sql = (f"SELECT *, DATE_DIFF('day', CAST(SUBSTR(CAST({expr} AS VARCHAR),1,10) AS DATE), "
                       f"CAST(? AS DATE)) AS tuoi_ngay FROM {src}{self._order_by(fr)}")
                return self._materialize(st.id, sql, [a[2]], base=fr.base, ordered=fr.ordered)
            if t == "add_product":
                e1, t1 = self._col(fr, a[1])
                e2, t2 = self._col(fr, a[2])
                e1 = e1 if _is_num_type(t1) else f"TRY_CAST({e1} AS DOUBLE)"
                e2 = e2 if _is_num_type(t2) else f"TRY_CAST({e2} AS DOUBLE)"
                sql = f"SELECT *, {e1} * {e2} AS tich FROM {src}{self._order_by(fr)}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=fr.ordered)
            if t == "attach_column":
                key_expr, _ = self._col(fr, a[1])
                tbl, tkey, tval = a[2].strip(), a[3].strip().rsplit(".", 1)[-1], a[4].strip().rsplit(".", 1)[-1]
                if tbl not in self.db.tables:
                    raise AtomicError(f"bảng `{tbl}` không có. Bảng hợp lệ: {sorted(self.db.tables)}.")
                tcols = self.db.tables[tbl].column_types
                for c in (tkey, tval):
                    if c not in tcols:
                        raise AtomicError(f"cột `{c}` không có trong `{tbl}`. Các cột: {list(tcols)}.")
                if not is_unique_key(self.db, tbl, tkey, self._uniq):
                    raise AtomicError(
                        f"`{tbl}.{tkey}` không duy nhất (một khoá nhiều dòng) nên không gắn cột được. "
                        f"Dùng distinct + filter_in thay vì attach_column."
                    )
                if tval in fr.columns:
                    raise AtomicError(f"kết quả đã có cột `{tval}`.")
                sql = (
                    f"SELECT f.*, (SELECT MIN(b.{_q(tval)}) FROM {_q(tbl)} b "
                    f"WHERE CAST(b.{_q(tkey)} AS VARCHAR) = CAST(f.{key_expr} AS VARCHAR)) AS {_q(tval)} "
                    f"FROM {src} f{(' ORDER BY f.' + _q(_ORD)) if fr.ordered and _ORD in fr.columns else ''}"
                )
                return self._materialize(st.id, sql, params, base=fr.base, ordered=fr.ordered)

            if t in ("distinct", "column_list"):
                expr, _ = self._col(fr, a[1])
                if t == "distinct":
                    sql = f"SELECT DISTINCT {expr} AS v FROM {src} WHERE {expr} IS NOT NULL ORDER BY 1"
                else:
                    sql = f"SELECT {expr} AS v FROM {src}{self._order_by(fr)}"
                r = self._materialize(st.id, sql, params)
                return Result(LIST, name=r.name, columns={"v": r.columns["v"]}, ordered=True)

            if t == "aggregate":
                group, agg, left, op, right = [x.strip() for x in a[1:]]
                if agg not in ("sum", "avg", "min", "max"):
                    raise AtomicError("aggregate: agg phải là sum, avg, min hoặc max.")
                if op not in ("+", "-", "*", "/", "value"):
                    raise AtomicError("aggregate: op phải là +, -, *, / hoặc value; không nhận biểu thức SQL.")

                def number_expr(column: str) -> str:
                    expr, ctype = self._col(fr, column)
                    if _is_num_type(ctype):
                        return expr
                    parsed = f"TRY_CAST({expr} AS DOUBLE)"
                    if self.conn.execute(f"SELECT 1 FROM {src} WHERE {expr} IS NOT NULL AND {parsed} IS NULL LIMIT 1").fetchone():
                        raise AtomicError(f"aggregate: cột `{column}` chứa giá trị không phải số; làm sạch dữ liệu trước.")
                    return parsed

                expr = number_expr(left)
                if op == "value":
                    if right != "-":
                        raise AtomicError("aggregate: op=value chỉ dùng một cột; col_b phải là '-'.")
                else:
                    expr2 = number_expr(right)
                    if op == "/" and self.conn.execute(f"SELECT 1 FROM {src} WHERE {expr2} = 0 LIMIT 1").fetchone():
                        raise AtomicError("aggregate: chia cho 0 trong cột thứ hai.")
                    expr = f"({expr} {op} {expr2})"
                value = f"{agg.upper()}({expr})"
                if group == "-":
                    return Result(SCALAR, value=self.conn.execute(f"SELECT {value} FROM {src}").fetchone()[0])
                key, _ = self._col(fr, group)
                key_name = group.rsplit(".", 1)[-1].strip('"`')
                if key_name == GROUP_VALUE_COL:
                    raise AtomicError("aggregate: cột nhóm không được tên gia_tri (trùng cột kết quả).")
                return self._materialize(
                    st.id, f"SELECT {key} AS {_q(key_name)}, {value} AS gia_tri FROM {src} GROUP BY {key} ORDER BY 1", params
                )

            if t in ("sum", "avg", "min", "max", "count_distinct", "first_value"):
                expr, ctype = self._col(fr, a[1])
                if t in ("sum", "avg") and not _is_num_type(ctype):
                    expr = f"TRY_CAST({expr} AS DOUBLE)"
                if t == "first_value":
                    n = self.conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0]
                    if not fr.ordered and n > 1:
                        raise AtomicError(f"first_value cần FRAME đã sort_desc/sort_asc (FRAME này có {n} dòng, chưa sắp).")
                    row = self.conn.execute(f"SELECT {expr} FROM {src}{self._order_by(fr)} LIMIT 1").fetchone()
                else:
                    fn = "COUNT(DISTINCT " if t == "count_distinct" else f"{t.upper()}("
                    row = self.conn.execute(f"SELECT {fn}{expr}) FROM {src}").fetchone()
                return Result(SCALAR, value=row[0] if row else None)
            if t == "count_rows":
                return Result(SCALAR, value=self.conn.execute(f"SELECT COUNT(*) FROM {src}").fetchone()[0])
            if t == "weighted_avg":
                v, tv = self._col(fr, a[1])
                w, tw = self._col(fr, a[2])
                v = v if _is_num_type(tv) else f"TRY_CAST({v} AS DOUBLE)"
                w = w if _is_num_type(tw) else f"TRY_CAST({w} AS DOUBLE)"
                row = self.conn.execute(f"SELECT SUM({v} * {w}) / NULLIF(SUM({w}), 0) FROM {src}").fetchone()
                return Result(SCALAR, value=row[0])

            if t.startswith("group_"):
                kexpr, _ = self._col(fr, a[1])
                kname = a[1].strip().rsplit(".", 1)[-1]
                vname = ""
                if t == "group_count_rows":
                    agg = "COUNT(*)"
                else:
                    vexpr, vtype = self._col(fr, a[2])
                    vname = a[2].strip().strip('"`').rsplit(".", 1)[-1]
                    if t in ("group_sum", "group_avg") and not _is_num_type(vtype):
                        vexpr = f"TRY_CAST({vexpr} AS DOUBLE)"
                    agg = {
                        "group_sum": f"SUM({vexpr})",
                        "group_avg": f"AVG({vexpr})",
                        "group_max": f"MAX({vexpr})",
                        "group_min": f"MIN({vexpr})",
                        "group_count_distinct": f"COUNT(DISTINCT {vexpr})",
                    }[t]
                sql = f"SELECT {kexpr} AS {_q(kname)}, {agg} AS {GROUP_VALUE_COL} FROM {src} GROUP BY 1 ORDER BY 1"
                res = self._materialize(st.id, sql, params)
                if vname and vname != kname:
                    res.alias = {vname: GROUP_VALUE_COL}
                return res

            if t in ("sort_desc", "sort_asc"):
                expr, _ = self._col(fr, a[1])
                first = _q(fr.visible()[0])
                direction = "DESC" if t == "sort_desc" else "ASC"
                order = f"{expr} {direction} NULLS LAST, {first} ASC"
                cols = ", ".join(_q(c) for c in fr.visible())
                sql = f"SELECT {cols}, ROW_NUMBER() OVER (ORDER BY {order}) AS {_ORD} FROM {src} ORDER BY {_ORD}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=True)
            if t == "top_k":
                try:
                    k = int(float(a[1]))
                except ValueError:
                    raise AtomicError(f"top_k: k phải là số nguyên, nhận '{a[1]}'.")
                if not fr.ordered:
                    raise AtomicError("top_k cần FRAME đã sort_desc/sort_asc trước.")
                sql = f"SELECT * FROM {src} ORDER BY {_q(_ORD)} LIMIT {k}"
                return self._materialize(st.id, sql, params, base=fr.base, ordered=True)

        if spec.returns == SCALAR and spec.args == ("num", "num"):
            x, y = self._num(a[0]), self._num(a[1])
            if t in ("div", "pct", "pct_change", "floordiv", "mod") and y == 0:
                raise AtomicError(f"{t}: chia cho 0 (b = {a[1]}).")
            val = {
                "add": lambda: x + y,
                "sub": lambda: x - y,
                "mul": lambda: x * y,
                "div": lambda: x / y,
                "pct": lambda: x * 100.0 / y,
                "pct_change": lambda: (x - y) * 100.0 / y,
                "floordiv": lambda: x // y,
                "mod": lambda: x % y,
            }[t]()
            return Result(SCALAR, value=val)
        raise AtomicError(f"tool `{t}` chưa hỗ trợ.")

    # ---------------------------------------------------------------- preview / output
    def preview(self, sid: str, r: Result) -> Dict[str, Any]:
        d: Dict[str, Any] = {"id": sid, "kind": r.kind}
        if r.kind == SCALAR:
            d["value"] = _jsonable(r.value)
            return d
        cols = r.visible() if r.kind == FRAME else ["v"]
        n = self.conn.execute(f"SELECT COUNT(*) FROM {_q(r.name)}").fetchone()[0]
        order = f" ORDER BY {_q(_ORD)}" if r.ordered and _ORD in r.columns else ""
        rows = self.conn.execute(
            f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(r.name)}{order} LIMIT {self.max_preview}"
        ).fetchall()
        d.update({"columns": cols, "row_count": n, "rows": [[_jsonable(c) for c in row] for row in rows]})
        if r.base:
            d["rows_of_table"] = r.base
        return d

    def output(self, ref: str) -> Tuple[List[str], List[List[Any]]]:
        r = self.results.get(ref)
        if r is None:
            raise AtomicError(f"answer_source '{ref}' không phải step đã chạy. Step có: {sorted(self.results)}.")
        if r.kind == SCALAR:
            return [ref], [[r.value]]
        cols = r.visible() if r.kind == FRAME else ["v"]
        order = f" ORDER BY {_q(_ORD)}" if r.ordered and _ORD in r.columns else ""
        rows = self.conn.execute(f"SELECT {', '.join(_q(c) for c in cols)} FROM {_q(r.name)}{order} LIMIT 1000").fetchall()
        return cols, [list(x) for x in rows]

    def close(self) -> None:
        for name in self.temp:
            try:
                self.conn.execute(f"DROP TABLE IF EXISTS {_q(name)}")
            except Exception:
                pass
        self.temp.clear()


def _jsonable(v: Any) -> Any:
    if v is None or isinstance(v, (str, int, bool)):
        return v
    if isinstance(v, float):
        return round(v, 6)
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


# tools whose output rows are (a subset of) the input frame's rows, so the frame still has its table's grain
_ROW_PRESERVING = ("filter_", "valid_orders", "cancelled_orders", "returned_orders", "add_", "attach_column", "attach_sum", "calculate_column", "latest_rows", "sort_", "top_k")


def root_table(steps: Sequence[AtomicStep], ref: str, tables: Sequence[str]) -> Optional[str]:
    """Base table whose rows the FRAME `ref` still holds (None after distinct/group_*/scalar steps)."""
    by_id = {st.id: st for st in steps}
    seen = set()
    while ref not in seen:
        seen.add(ref)
        if ref in tables and ref not in by_id:
            return ref
        st = by_id.get(ref)
        if st is None or not st.args:
            return None
        if st.tool == "table":
            return st.args[0].strip()
        if not st.tool.startswith(_ROW_PRESERVING):
            return None
        ref = str(st.args[0]).strip()
    return None


def run_atomic_steps(db: BusinessDatabase, steps: Sequence[AtomicStep], answer_source: str) -> AtomicOutcome:
    """Run the steps in order; stop at the first failing step (later steps read its result)."""
    runner = AtomicRunner(db)
    out = AtomicOutcome(results=runner.results, logs=[], errors=[])
    try:
        for st in steps:
            if st.id in runner.results:
                out.errors.append(f"step id '{st.id}' bị trùng.")
                break
            try:
                res = runner.run_step(st)
            except AtomicError as e:
                out.errors.append(f"step {st.id} ({st.tool}): {e}")
                out.logs.append({"id": st.id, "tool": st.tool, "args": st.args, "error": str(e)})
                break
            except Exception as e:  # DuckDB errors
                out.errors.append(f"step {st.id} ({st.tool}): DuckDB lỗi: {type(e).__name__}: {e}")
                out.logs.append({"id": st.id, "tool": st.tool, "args": st.args, "error": str(e)})
                break
            runner.results[st.id] = res
            log = runner.preview(st.id, res)
            log.update({"tool": st.tool, "args": st.args})
            out.logs.append(log)
        if not out.errors:
            src = answer_source or (steps[-1].id if steps else "")
            try:
                out.columns, out.rows = runner.output(src)
            except AtomicError as e:
                out.errors.append(str(e))
    finally:
        runner.close()
    return out


def tool_catalog() -> str:
    """Tool list for the system prompt."""
    lines = []
    for name, spec in TOOLS.items():
        lines.append(f"- `{name}({', '.join(spec.args)})` -> {spec.returns.upper()}: {spec.doc}")
    return "\n".join(lines)

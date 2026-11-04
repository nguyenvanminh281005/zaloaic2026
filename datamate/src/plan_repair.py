"""Deterministic repairs of the agent's tool plan, applied before the plan runs.

A guard that only explains the mistake is not enough when the model repeats it on every retry (hard-case logs:
the same plan four times in a row -> abstain). When the rulebook leaves one correct reading, the plan is fixed
here and every change is written to the turn log; anything ambiguous stays a guard in src.main.

  missing_group_by     answer_source / a later step reads `q1.ngay` but q1 has no group_by: group q1 by it
                       ("ngày nào doanh thu cao nhất", "mấy ngày doanh thu >= X")
  list_drop_keys       list answer from ['q1.month(...)', 'q1.doanh_thu']: the group key is not part of the list
  debt_filters         §4 balances: keep 'ghi nợ' orders and returned orders, count from the start of the data
  size_filter          "size M" only: drop the '(L)' values the model added (and vice versa)
  rounds_count         §6 "số đợt giao": count the (order, round) groups, not sum their line counts
  share_filter         "nhóm X chiếm bao nhiêu %" in ONE step: the group filter belongs to the part metric only
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence

from src.ingest import BusinessDatabase
from src.query_tool import Filter, Metric, Step, _alias_of, _FN_RE
from src.schema import strip_accents

_DATE_COL_RE = re.compile(r"ngay|thoi_gian|date|time")
_STATUS_COL_RE = re.compile(r"trang_thai|tinh_trang|tinhtrang|status|xu_ly|ghi_chu_tt|ket_qua|tien_do")
_PAY_COL_RE = re.compile(r"phuong_thuc|hinh_thuc|pttt|thanh_toan|httt|tra_bang|trabang")
_ROUND_COL_RE = re.compile(r"(lan|luot|dot)_giao$")
_ISO_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MEASURE_COL_RE = re.compile(r"tien|gia|tong|doanh|so_luong|^sl|thanh|amount|qty|chiet_khau|giam|no$|con_lai|phi")
ASKS_WHO_RE = re.compile(r"\bnao\b|\bai\b|\bten\b|la gi\b")

DEBT_Q_RE = re.compile(r"\b(con|dang|cong|tong|khach) no\b|\bcon thieu\b|\bno (cua hang|shop|tiem|bao nhieu)\b")
DEBT_FLOW_RE = re.compile(r"\b(tra|thu) no\b|\bno them\b")
PER_DAY_RE = re.compile(r"\bngay nao\b|\bmay ngay\b|\bbao nhieu ngay\b|\bnhung ngay\b")
PER_MONTH_RE = re.compile(r"\bthang nao\b|\bmay thang\b|\bbao nhieu thang\b|\bnhung thang\b")
COUNT_DAYS_RE = re.compile(r"\bmay ngay\b|\bbao nhieu ngay\b")
ROUNDS_Q_RE = re.compile(r"\b(dot|chuyen|luot|lan) (giao|cho|hang)\b|\bbao nhieu (dot|chuyen)\b")
SHARE_Q_RE = re.compile(r"chiem|ti trong|ty trong|dong gop|phan cua|\bbao nhieu %|\bmay %|phan tram")


def _col_name(ref: Optional[str]) -> str:
    s = (ref or "").strip().replace('"', "")
    m = _FN_RE.match(s)
    if m:
        s = m.group(2)
    return s.rsplit(".", 1)[-1]


def _outputs(st: Step) -> List[str]:
    return [_alias_of(g) for g in st.group_by] + [m.name for m in st.metrics]


def _locate_column(db: BusinessDatabase, st: Step, col: str) -> Optional[str]:
    """'bang.cot' for a bare column name read from step `st`: its source table first, then tables its filters use."""
    if st.source in db.tables and col in db.tables[st.source].column_types:
        return f"{st.source}.{col}"
    for f in st.filters:
        ref = _FN_RE.match(f.column.strip())
        ref_s = ref.group(2) if ref else f.column.strip()
        if "." in ref_s:
            t, c = ref_s.rsplit(".", 1)
            if c == col and t in db.tables:
                return f"{t}.{c}"
    return None


def _group_key(db: BusinessDatabase, st: Step, ref_col: str, q_fold: str) -> Optional[str]:
    """group_by entry that produces the column `ref_col` (as written by the model) for step `st`."""
    s = ref_col.strip().replace('"', "")
    m = _FN_RE.match(s)
    fn = m.group(1) if m else None
    col = _col_name(s)
    full = _locate_column(db, st, col)
    if full is None:
        return None
    t, c = full.rsplit(".", 1)
    ctype = db.tables[t].column_types.get(c, "").upper()
    is_day = bool(_DATE_COL_RE.search(col)) or "DATE" in ctype or "TIMESTAMP" in ctype
    # a measure ('thanh_tien', 'so_luong') is never the group key the model forgot
    if not is_day and (_MEASURE_COL_RE.search(col) or any(k in ctype for k in ("INT", "DOUBLE", "DECIMAL", "FLOAT"))):
        return None
    if fn is None and _DATE_COL_RE.search(col):
        fn = "month" if PER_MONTH_RE.search(q_fold) and not PER_DAY_RE.search(q_fold) else "date"
    return f"{fn}({full})" if fn else full


def repair_missing_group_by(turn: Any, db: BusinessDatabase, q_fold: str) -> List[str]:
    """`q1` aggregates with ORDER BY / LIMIT / HAVING (a per-group question) and the answer, or a step over q1,
    reads `q1.<column>` that q1 does not output: the model meant to group q1 by that column. Without the repair
    the plan can only fail (hard-case logs: the same plan four times, then abstain)."""
    notes: List[str] = []
    by_id = {st.id: st for st in turn.steps}
    fixed: Dict[str, str] = {}  # step id -> alias of the group key added

    def fix(sid: str, col: str) -> Optional[str]:
        st = by_id.get(sid)
        if st is None or st.tool != "query" or not col:
            return None
        if sid in fixed:
            return fixed[sid] if _col_name(col) in fixed[sid] else None
        if st.group_by or col in _outputs(st) or _alias_of(col) in _outputs(st):
            return None
        per_group = st.order_by or st.having or st.limit or PER_DAY_RE.search(q_fold) or PER_MONTH_RE.search(q_fold)
        if not per_group or not st.metrics:
            return None
        key = _group_key(db, st, col, q_fold)
        if key is None:
            return None
        st.group_by = [key]
        fixed[sid] = _alias_of(key)
        notes.append(f"{sid}: thêm group_by {key} (đáp án/step sau đọc cột {col} của {sid})")
        return fixed[sid]

    # steps over q1 that read q1's missing column ("count_distinct q1.ngay")
    for other in turn.steps:
        src = by_id.get(other.source or "")
        if other.tool != "query" or src is None:
            continue
        for m in other.metrics:
            if not m.column:
                continue
            alias = fix(src.id, _col_name(m.column)) if _col_name(m.column) not in _outputs(src) else None
            if alias:
                m.column = f"{src.id}.{alias}"
                if m.agg == "count_distinct":  # one row per key already
                    m.agg, m.column = "count", None
    sources = list(turn.answer_source)
    for i, ref in enumerate(sources):
        sid, _, col = ref.partition(".")
        alias = fix(sid, col)
        if not alias:
            continue
        sources[i] = f"{sid}.{alias}"
    turn.answer_source = sources
    return notes


COUNT_GROUPS_RE = re.compile(
    r"\b(?:bao nhieu|may|so|dem)\s+(?:cai\s+)?(?:khach|mat hang|san pham|mon|ngay|nhan vien|nha cung cap|ncc|xe|dot|"
    r"thang|nhom|loai|ma hang|thuoc|lo)\b"
)


def asks_total_group_count(q_fold: str) -> bool:
    """An explicit entity count, without a request to enumerate or break down counts.

    'không bán được món nào' describes the unsold condition, not an enumeration.
    """
    if not COUNT_GROUPS_RE.search(q_fold):
        return False
    return not re.search(
        r"\bliet ke\b|\bdanh sach\b|\bke ten\b|\btop\s*\d+|\blan luot\b|"
        r"\b(?:moi|tung)\s+(?:ngay|thang|quy|nam|khach|mat hang|san pham|mon|nhom|loai)\b|"
        r"\b(?:ngay|thang|khach|mat hang|san pham|nhom) nao\b|\bnhung\b",
        q_fold,
    )


def repair_count_groups(turn: Any, q_fold: str) -> List[str]:
    """"có bao nhiêu khách còn nợ" / "mấy ngày doanh thu >= X": q1 groups (customer / day) with `having`, and the
    number answer reads q1's KEY column -> the answer is how many groups q1 has. A LIMIT on q1 would cut the count."""
    if turn.answer_type != "number" or len(turn.answer_source) != 1 or not asks_total_group_count(q_fold):
        return []
    sid, _, col = turn.answer_source[0].partition(".")
    st = next((x for x in turn.steps if x.id == sid and x.tool == "query"), None)
    if st is None or not st.group_by:
        return []
    keys = {g.strip() for g in st.group_by} | {_alias_of(g) for g in st.group_by}
    # A threshold on the grouped metric asks for HOW MANY groups, even if the model
    # points at that metric (or the whole frame) instead of its key.
    threshold_count = bool(st.having) and (not col or col in _outputs(st))
    if col not in keys and _alias_of(col) not in keys and not threshold_count:
        return []
    notes = []
    if st.limit and not re.search(r"\btop\b|\d+\s+(?:khach|mat hang|san pham|ngay)", q_fold):
        st.limit = None
        st.order_by = []
        notes.append(f"{sid}: bỏ limit (đếm cần mọi nhóm)")
    new_id = "q_dem"
    while any(x.id == new_id for x in turn.steps):
        new_id += "_"
    turn.steps.append(Step(id=new_id, tool="query", source=sid, metrics=[Metric(name="n", agg="count")]))
    turn.answer_source = [f"{new_id}.n"]
    notes.append(f"{new_id}: đáp án = số nhóm của {sid} (câu hỏi hỏi 'bao nhiêu/mấy ...')")
    return notes


_NAME_OK_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def repair_metric_names(turn: Any) -> List[str]:
    """'tong_trả' -> 'tong_tra' (metric names are SQL aliases: ascii only), with every reference renamed."""
    ren: Dict[str, str] = {}
    for st in turn.steps:
        for m in getattr(st, "metrics", []) or []:
            if not _NAME_OK_RE.match(m.name):
                new = re.sub(r"[^A-Za-z0-9_]+", "_", strip_accents(m.name)).strip("_") or "gia_tri"
                if new[0].isdigit():
                    new = "m_" + new
                ren[f"{st.id}.{m.name}"] = f"{st.id}.{new}"
                ren[m.name] = new
                m.name = new
    if not ren:
        return []
    for st in turn.steps:
        for o in getattr(st, "order_by", []) or []:
            o.key = ren.get(o.key, o.key)
        for h in getattr(st, "having", []) or []:
            h.column = ren.get(h.column, h.column)
        if st.tool == "compute":
            st.a = ren.get(str(st.a), st.a) if st.a is not None else None
            st.b = ren.get(str(st.b), st.b) if st.b is not None else None
        for m in getattr(st, "metrics", []) or []:
            if m.column:
                m.column = ren.get(m.column, m.column)
    turn.answer_source = [ren.get(s, s) for s in turn.answer_source]
    return [f"đổi tên metric sang không dấu: {sorted(k for k in ren if '.' in k)}"]


def repair_list_sources(turn: Any, q_fold: str) -> List[str]:
    """['q1.month(t.ngay)', 'q1.doanh_thu'] for a list: the per-month values are the list, the month key is not.
    Not when the question asks WHICH ones ("5 khách nào ..., mỗi người nợ bao nhiêu"): names and values both count."""
    if turn.answer_type != "list" or len(turn.answer_source) < 2 or ASKS_WHO_RE.search(q_fold):
        return []
    sids = {s.partition(".")[0] for s in turn.answer_source}
    if len(sids) != 1:
        return []
    st = next((x for x in turn.steps if x.id in sids and x.tool == "query"), None)
    if st is None or not st.group_by:
        return []
    keys = {g.strip() for g in st.group_by} | {_alias_of(g) for g in st.group_by}
    kept = [s for s in turn.answer_source if s.partition(".")[2] not in keys and _alias_of(s.partition(".")[2]) not in keys]
    if len(kept) == 1 and len(kept) < len(turn.answer_source):
        turn.answer_source = kept
        return [f"answer_source: bỏ cột khoá nhóm, đáp án list = {kept[0]}"]
    return []


def repair_monthly_revenue_shape(turn: Any, q_fold: str) -> List[str]:
    """A sequence of monthly revenue figures is a list even if the planner chose a scalar type."""
    if turn.answer_type != "number" or not re.search(r"\b(?:3|ba) thang lien nhau\b|moi thang", q_fold):
        return []
    if len(turn.answer_source) != 1:
        return []
    sid, _, col = turn.answer_source[0].partition(".")
    st = next((step for step in turn.steps if step.id == sid and step.tool == "query"), None)
    if st is None or not any(re.match(r"\s*month\s*\(", group, re.I) for group in st.group_by):
        return []
    if col not in {m.name for m in st.metrics}:
        return []
    turn.answer_type = "list"
    return [f"{sid}: doanh thu theo từng tháng cần trả list theo thứ tự thời gian, không phải một số tổng"]


def _is_debt_value(v: str) -> bool:
    return bool(re.search(r"debt|ghi no|\bno\b|cong no|tra sau|credit", strip_accents(v)))


def repair_debt_filters(turn: Any, q_fold: str, periods: Sequence[Dict[str, Any]]) -> List[str]:
    """§4 balance ('còn nợ', 'công nợ' up to a day): 'ghi nợ' orders ARE the debts; returned orders still count;
    only cancelled orders (and COD / marketplace by the other guard) go; every order from the start of the data."""
    if not DEBT_Q_RE.search(q_fold) or DEBT_FLOW_RE.search(q_fold):
        return []
    notes: List[str] = []
    balance_ends = {p["end"] for p in periods if p.get("ok") and p.get("start") == "2000-01-01"}
    for st in turn.steps:
        if st.tool != "query":
            continue
        kept: List[Filter] = []
        for f in st.filters:
            col = _col_name(f.column)
            if _PAY_COL_RE.search(col) and f.op in ("not_in", "!="):
                vals = f.values or [f.value or ""]
                good = [v for v in vals if not _is_debt_value(v)]
                if len(good) != len(vals):
                    notes.append(f"{st.id}: không loại đơn ghi nợ ở {f.column} (§4)")
                    if not good:
                        continue
                    f = f.model_copy(update={"values": good} if f.op == "not_in" else {"value": good[0]})
            if _STATUS_COL_RE.search(col) and f.op in ("not_contains_any", "not_in"):
                vals = list(f.values)
                good = [v for v in vals if not re.search(r"\btra\b|return|refund", strip_accents(v))]
                if len(good) != len(vals):
                    notes.append(f"{st.id}: đơn trả hàng vẫn tính vào công nợ, chỉ bỏ đơn huỷ (§4)")
                    if not good:
                        continue
                    f = f.model_copy(update={"values": good})
            if (
                f.op == "between"
                and len(f.values) == 2
                and _DATE_COL_RE.search(col)
                and f.values[1][:10] in balance_ends
                and f.values[0][:10] > "2000-01-01"
            ):
                notes.append(f"{st.id}: công nợ đến hết ngày X tính từ đầu dữ liệu (§2)")
                f = f.model_copy(update={"values": ["2000-01-01", f.values[1]]})
            kept.append(f)
        st.filters = kept
    return list(dict.fromkeys(notes))


def repair_size_filter(turn: Any, q_fold: str) -> List[str]:
    """'size m' asked, '(L)' also filtered (or the reverse): the item name ends with the size asked (§ size)."""
    asks_m = bool(re.search(r"\bsize\s*m\b|\(m\)|\bly m\b|\bco m\b", q_fold))
    asks_l = bool(re.search(r"\bsize\s*l\b|\(l\)|\bly l\b|\bco l\b", q_fold))
    if asks_m == asks_l:
        return []
    drop = r"\(l\)|size\s*l\b|^l$" if asks_m else r"\(m\)|size\s*m\b|^m$"
    notes: List[str] = []
    for st in turn.steps:
        if st.tool != "query":
            continue
        for flist in [st.filters] + [m.where for m in st.metrics]:
            for i, f in enumerate(flist):
                if f.op not in ("contains_any", "in") or len(f.values) < 2:
                    continue
                good = [v for v in f.values if not re.search(drop, strip_accents(v).strip())]
                if good and len(good) < len(f.values):
                    flist[i] = f.model_copy(update={"values": good})
                    notes.append(f"{st.id}: câu hỏi chỉ hỏi size {'M' if asks_m else 'L'}, bỏ {sorted(set(f.values) - set(good))}")
    return notes


def repair_rounds_count(turn: Any, q_fold: str) -> List[str]:
    """§6: q1 groups (order, round) with COUNT(*) per group; q2 must count those groups, not SUM the counts
    (the sum is the number of delivery LINES)."""
    if not ROUNDS_Q_RE.search(q_fold):
        return []
    by_id = {st.id: st for st in turn.steps}
    notes: List[str] = []
    for st in turn.steps:
        src = by_id.get(st.source or "")
        if st.tool != "query" or src is None or src.tool != "query":
            continue
        if not any(_ROUND_COL_RE.search(_col_name(g)) for g in src.group_by):
            continue
        row_counts = {m.name for m in src.metrics if m.agg == "count"}
        for m in st.metrics:
            if m.agg == "sum" and _col_name(m.column) in row_counts:
                m.agg, m.column = "count", None
                notes.append(f"{st.id}: số đợt = số nhóm (mã đơn, lần giao) của {src.id}, đếm dòng thay vì cộng (§6)")
    return notes


def repair_share_filter(turn: Any, q_fold: str) -> List[str]:
    """'nhóm X chiếm bao nhiêu % doanh thu' planned as ONE step with the group filter in `filters` and two metrics
    (part, total) -> pct = 100. The total must not be filtered: move the non-date, non-status filters into the
    part metric's `where`."""
    if not SHARE_Q_RE.search(q_fold):
        return []
    by_id = {st.id: st for st in turn.steps}
    notes: List[str] = []
    for c in turn.steps:
        if c.tool != "compute" or c.op != "pct" or not c.a or not c.b:
            continue
        sa, _, ma = str(c.a).partition(".")
        sb, _, mb = str(c.b).partition(".")
        st = by_id.get(sa)
        if sa != sb or st is None or st.tool != "query" or st.group_by:
            continue
        part = next((m for m in st.metrics if m.name == ma), None)
        total = next((m for m in st.metrics if m.name == mb), None)
        if part is None or total is None or part.where or total.where:
            continue
        movable = [
            f for f in st.filters
            if not _DATE_COL_RE.search(_col_name(f.column)) and not _STATUS_COL_RE.search(_col_name(f.column))
            and f.op not in ("in_step", "not_in_step")
        ]
        if not movable:
            continue
        st.filters = [f for f in st.filters if f not in movable]
        part.where = list(movable)
        notes.append(f"{st.id}: lọc {[f.column for f in movable]} chỉ cho tử số '{ma}', mẫu số '{mb}' là cả shop")
    return notes


def repair_plan(turn: Any, db: BusinessDatabase, q_fold: str, periods: Sequence[Dict[str, Any]]) -> List[str]:
    """Apply every repair in place; returns human-readable notes (logged, and shown to the model on a retry)."""
    if not getattr(turn, "steps", None):
        return []
    notes: List[str] = []
    notes += repair_metric_names(turn)
    notes += repair_scalar_period_comparison(turn, q_fold)
    notes += repair_earliest_expiry_order(turn, q_fold)
    notes += repair_missing_group_by(turn, db, q_fold)
    notes += repair_count_groups(turn, q_fold)
    notes += repair_list_sources(turn, q_fold)
    notes += repair_monthly_revenue_shape(turn, q_fold)
    notes += repair_debt_filters(turn, q_fold, periods)
    notes += repair_size_filter(turn, q_fold)
    notes += repair_rounds_count(turn, q_fold)
    notes += repair_share_filter(turn, q_fold)
    return notes


def repair_earliest_expiry_order(turn: Any, q_fold: str) -> List[str]:
    """'Lô gần hết hạn nhất' means the smallest future expiry date, not the latest."""
    qa = strip_accents(q_fold).lower()
    if not re.search(r"gan het han|han dung gan nhat|het han som nhat|lo.*gan nhat", qa):
        return []
    notes = []
    for st in turn.steps:
        if st.tool != "query":
            continue
        changed = False
        for order in st.order_by:
            key = strip_accents(order.key).lower()
            if re.search(r"hsd|han.?dung|expiry|expir", key) and order.desc:
                order.desc = False
                changed = True
        if changed:
            notes.append(f"{st.id}: sắp xếp HSD tăng dần để lấy lô sắp hết hạn trước.")
    return notes


def repair_scalar_period_comparison(turn: Any, q_fold: str) -> List[str]:
    """Drop accidental per-order grouping from whole-period revenue comparisons.

    A comparison such as same month year over year needs one scalar per period. A
    model sometimes groups each period by order ID, which makes pct_change read a
    multirow result and fail even though the date filters and arithmetic are right.
    """
    qa = strip_accents(q_fold).lower()
    if not re.search(r"so cung ky|so voi|so vs|tang|giam|chenh lech", qa):
        return []
    if not re.search(r"doanh thu|dthu|tien ban|tien hang", qa):
        return []
    if not re.search(r"\b%|phan tram|ti le|ty le", qa):
        return []
    notes = []
    for st in turn.steps:
        if st.tool != "query" or not st.group_by:
            continue
        if not any(m.agg == "sum" and m.column and re.search(r"amount|thanh_tien|doanh_thu|tien_ban", m.column)
                   for m in st.metrics):
            continue
        keys = [_col_name(g) for g in st.group_by]
        if keys and all(re.search(r"(?:ma_.*don|don_.*id|order.*id|ma_chung_tu|so_ct)", key) for key in keys):
            st.group_by = []
            notes.append(f"{st.id}: bỏ group_by mã đơn; cần một tổng doanh thu scalar cho mỗi kỳ so sánh.")
    return notes

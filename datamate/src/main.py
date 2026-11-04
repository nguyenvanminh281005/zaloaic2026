from __future__ import annotations

import argparse
import json
import os
import re
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import yaml
from pydantic import BaseModel, Field

from src.answer import (
    format_sql_result,
    make_abstain,
    make_unanswerable,
)
from src.code_agent import process_code_agent_questions
from src.data_agent import process_data_agent_questions
from src.ingest import _ORDER_ID_COL_RE, BusinessDatabase, ingest_business
from src.llm import LocalLLMEngine
from src.logging_utils import append_submission_line, write_question_log
from src.atomic_tools import root_table, run_atomic_steps
from src.result_tools import run_result_steps
from src.planner import (
    AgentTurn,
    AtomicTurn,
    ResultTurn,
    parse_result_turn,
    result_turn_error,
    normalize_tool_mode,
    parse_atomic_turn,
    build_business_system_prompt,
    build_feedback_user_prompt,
    build_question_user_prompt,
    build_question_time_system_context,
    parse_agent_turn,
)
from src.plan_repair import COUNT_DAYS_RE, PER_DAY_RE, SHARE_Q_RE, repair_plan
from src.query_tool import Filter, RunOutcome, run_steps
from src.rulebook_index import RulebookIndex, business_profile_text
from src.question_normalizer import name_words, normalize_question
from src.schema import BusinessSchemaProfile, build_schema_profile, strip_accents
from src.temporal import SolarLunarCalendar
from src.time_resolver import dates_outside_periods
from src.tools import ToolBox, is_unique_key

class _PctQuestion:
    """Does the question ask for a percentage? Matched accent-insensitively; a bare '%' inside a product
    name ("Otrivin 0,1% xịt mũi") does not count."""

    _RE = re.compile(
        r"phan tram|\bt[iy] (le|trong)\b|(bao nhieu|bnhiu|bnh|bn|may|nhieu|nhiu)\s*%|%\s*(\?|$|doanh|tong|so\b|cua)"
    )

    def search(self, q_text: str) -> bool:
        return bool(self._RE.search(re.sub(r"\s+", " ", strip_accents(q_text or "")).strip()))


_PCT_QUESTION_RE = _PctQuestion()
# matched on the accent-folded question (_q_ascii): "ban dc bn ly" and "bán được bao nhiêu ly" alike
_QTY_QUESTION_RE = re.compile(
    r"\b(ban\s+(?:duoc|ra)\s+may|ban\s+bao\s+nhieu\s+(?!tien)|may\s+(?:ly|dia|to|chai|lon|cai|chiec|kg|goi|hop|vien|vi|lo|tuyp|bao|thung|tam|m2|cuon|cay|bo|suat|phan)|"
    r"bao\s+nhieu\s+(?:ly|dia|to|chai|lon|cai|chiec|kg|goi|hop|vien|vi|lo|tuyp|bao|thung|tam|m2|cuon|cay|bo|suat|phan)\b|tong\s+so\s+luong\s+ban)"
)
_MONEY_WORD_RE = re.compile(r"\b(doanh\s+thu|thanh\s+tien|tong\s+tien|tien\s+hang|tien\b|dong\b|vnd|gia\b)")
_MONEY_COL_RE = re.compile(r"(thanh_tien|doanh_thu|tong_tien|tien_hang|tong_cong)")
_MISSING_VALUE_RE = re.compile(r"giá trị '([^']+)' KHÔNG có")

# Rows of each tool result shown to the LLM; later steps still read the full result (as a CTE).
OBS_PREVIEW_ROWS = 10
ANSWER_JUDGE_MAX_RETRIES = 1


class AnswerJudgeVerdict(BaseModel):
    matches_request: bool = Field(
        description="Whether the answer adequately and consistently responds to the request."
    )
    reasoning: str = Field(
        description="Concise rationale about completeness or semantic consistency. Never recalculate values."
    )


_MONTHLY_VALUE_CUE_RE = re.compile(
    r"\b(?:3|ba) thang lien nhau\b|\bmoi thang\b|\blan luot\b|\btheo thu tu\b"
)
_MONTHLY_TREND_CUE_RE = re.compile(r"tang lien tuc|tang lien tiep|co tang lien tuc|co tang lien tiep")


def _asks_monthly_value_list(qa: str) -> bool:
    """True for requests for one value per month, excluding explicit trend yes/no questions."""
    return bool(
        re.search(r"doanh thu|dthu", qa)
        and _MONTHLY_VALUE_CUE_RE.search(qa)
        and re.search(r"bao nhieu|bnhiu|bnh|bn|muc nao", qa)
        and not _MONTHLY_TREND_CUE_RE.search(qa)
    )


_STATUS_REF_RE = re.compile(r"trang_thai|tinh_trang|tinhtrang|status|xu_ly|ghi_chu_tt|ket_qua|tien_do")
_REVENUE_Q_RE = re.compile(
    r"doanh thu|dthu|tien hang|tien ban|thu (duoc|ve)|"
    r"\bban\b.*\b(?:bao nhieu|bnhiu|bn|nhieu) tien\b"
)
_SALES_Q_RE = re.compile(
    r"\bban\b.*\b(?:duoc|dc|ra)\b|bao nhieu don|may don|so don|"
    r"ban chay|hang chay|chay nhat|ban nhieu nhat|hot nhat|\bmua\b|\bxuat hien\b"
)


def _requires_valid_orders(qa: str) -> bool:
    """Revenue/sales counts use §1; cancellation, return, price and debt questions do not.

    This is a guard, not an automatic filter: cancelled-order counts and cancellation
    rates must keep their own status selection and denominator.
    """
    exempt = re.search(r"gia ban|\bhuy\b|tra hang|doi tra|nhap|ton kho|\bno\b", qa)
    return bool((_REVENUE_Q_RE.search(qa) or _SALES_Q_RE.search(qa)) and not exempt)
# order-level totals and PAID amounts: neither is revenue (§1 "không phải tiền khách đã trả")
_HEADER_TOTAL_RE = re.compile(r"(^|\.)(tong|tongtien)|tong_bill|sau_giam|khach_tra|can_tra|phai_tra|da_thu|thuc_thu|da_tra|tien_khach")
_LINE_AMOUNT_RE = re.compile(r"thanh_tien|tien_ban|amount|(^|_)t_tien$")
_ITEM_COL_RE = re.compile(r"^(ma_hang|ma_sp|ma_san_pham|ma_hh|sku|ma_sku|id_sp|ma_mon|ten_hang|ten_sp|ten_san_pham|san_pham|mat_hang|product)$")
_PAY_COL_RE = re.compile(r"phuong_thuc|hinh_thuc|pttt|thanh_toan|tra_bang|trabang|httt")
_DEBT_Q_RE = re.compile(r"\b(con|dang|cong|tong|khach) no\b|\bcon thieu\b|\bno (cua hang|shop|tiem|bao nhieu)\b")
_DEBT_FLOW_RE = re.compile(r"\b(tra|thu) no\b|\bno them\b")
_MONEY_REF_RE = re.compile(r"thanh_tien|tien_ban|amount|tong|doanh_thu|tien_hang")


def _q_ascii(q_text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(q_text))


def _top_k_plan_issues(turn: Any, q_text: str) -> List[str]:
    """Check explicit top-K limits on the answer's source chain, not lookup branches.

    Do not demand K result rows: a correctly limited query can have fewer eligible items.
    """
    match = re.search(r"\btop\s*(\d+)\b|\b(\d+)\s+(?:khach|mat hang|san pham|nhan vien)\b.*\bnhat\b", _q_ascii(q_text))
    if not match or not turn.steps:
        return []
    k = int(match.group(1) or match.group(2))
    if k <= 0:
        return []
    sources = turn.answer_source or [turn.steps[-1].id]
    by_id = {step.id: step for step in turn.steps}
    issues: List[str] = []
    visited: set = set()
    for source in sources:
        sid = source.split(".", 1)[0]
        nearest = True
        while sid in by_id and sid not in visited:
            visited.add(sid)
            step = by_id[sid]
            if step.tool == "query":
                if step.limit is not None and (step.limit < k or (nearest and step.limit != k)):
                    issues.append(f"Top {k}: step {sid} đặt limit={step.limit}; lấy đúng K={k}, không cắt sớm còn {step.limit}.")
                elif nearest and step.order_by and step.limit is None:
                    issues.append(f"Top {k}: step {sid} đã xếp hạng nhưng chưa có limit={k}.")
                if step.limit is not None or step.order_by:
                    nearest = False
                sid = step.source or ""
            elif step.tool == "top_k":
                actual = step.args[1] if len(step.args) > 1 else ""
                if str(actual) != str(k):
                    issues.append(f"Top {k}: step {sid} dùng top_k={actual}; phải dùng K={k}.")
                sid = step.args[0] if step.args else ""
            elif hasattr(step, "args") and step.args:
                sid = step.args[0]
            else:
                break
    return issues


def _semantic_issues(turn: AgentTurn, q_text: str, db: BusinessDatabase) -> List[str]:
    """Deterministic rulebook guards on the tool arguments (no SQL involved). Each issue is sent back
    to the agent; if it cannot fix it within the retry budget the question is abstained (0, not -1)."""
    issues: List[str] = _top_k_plan_issues(turn, q_text)
    qa = _q_ascii(q_text)
    queries = [st for st in turn.steps if st.tool == "query"]
    metrics = [m for st in queries for m in st.metrics]
    filter_cols = [f.column for st in queries for f in st.filters]
    if _asks_order_count(qa) and any(
        m.agg == "count" and not m.distinct and m.column
        and _ORDER_ID_COL_RE.match(m.column.split(".")[-1])
        for m in metrics
    ):
        issues.append(
            "Câu hỏi cần đếm số đơn khác nhau nhưng metric đang dùng count thường, có thể tính lặp mỗi đơn nhiều dòng. "
            "Dùng agg='count' với distinct=true hoặc agg='count_distinct' trên mã đơn."
        )

    if _QTY_QUESTION_RE.search(qa) and not _MONEY_WORD_RE.search(qa):
        if any(m.agg == "sum" and m.column and _MONEY_COL_RE.search(m.column) for m in metrics):
            issues.append(
                "Câu hỏi hỏi SỐ LƯỢNG mặt hàng bán được (mấy ly/cái/kg/...), nhưng metric đang sum cột TIỀN. "
                "Hãy sum cột số lượng và filter đúng mặt hàng."
            )

    # §1 revenue = sum of LINE amounts (not the order total after order-level discount / with shipping)
    is_revenue_q = bool(_REVENUE_Q_RE.search(qa))
    line_cols = sorted(
        f"{t}.{c}" for t, m in db.tables.items() for c in m.column_types if _LINE_AMOUNT_RE.search(c)
    )
    if is_revenue_q and line_cols:
        for m in metrics:
            col = m.column.split(".")[-1] if m.column else ""
            # tong_tien_hang ("tiền hàng") is the sum of line amounts before order-level discount: allowed
            if m.agg == "sum" and _HEADER_TOTAL_RE.search(col) and "tien_hang" not in col:
                if m.column not in line_cols:
                    issues.append(
                        f"Doanh thu (§1) = tổng THÀNH TIỀN CÁC DÒNG hàng, không dùng tổng tiền của đơn '{m.column}' "
                        f"(đã trừ giảm giá cả đơn / có phí giao). Dùng một trong: {line_cols[:4]} (đặt source = bảng đó)."
                    )
                    break

    if re.search(r"\bti le\b|\bty le\b|%", qa) and re.search(r"\bhuy\b", qa):
        # every query filtered on status -> the denominator is filtered too (separate q_huy / q_tong steps are fine)
        if queries and all(
            any(_STATUS_REF_RE.search(f.column) or "ghi_chu" in f.column for f in st.filters) for st in queries
        ):
            issues.append(
                "Tỉ lệ huỷ: KHÔNG lọc trạng thái ở `filters` (mẫu số là mọi đơn trong kỳ). "
                "Đếm đơn huỷ bằng metric có `where` contains_any ['hủy'] và chia cho tổng số đơn bằng compute pct."
            )

    if re.search(r"\bhuy\b", qa) and re.search(r"bao nhieu don|may don|so don|ti le|ty le|%", qa):
        if any(
            _STATUS_REF_RE.search(f.column)
            and f.op in ("not_contains_any", "not_in", "!=")
            and any("huy" in _q_ascii(str(v)) or "cancel" in str(v).lower()
                    for v in (f.values or [f.value]))
            for st in queries for f in st.filters
        ):
            issues.append("Đếm đơn huỷ: không được loại đơn huỷ; lọc contains_any ['hủy'] và count_distinct mã đơn (§1).")

    if re.search(r"\bdon (co |dat )?(doanh thu|dthu|gia tri|tong tien)\b", qa):
        previous_ids = {step.id for step in queries}
        if any(
            f.op in (">", ">=", "<", "<=", "between") and _MONEY_REF_RE.search(f.column)
            for st in queries if st.source not in previous_ids
            for f in st.filters
        ):
            issues.append(
                "Ngưỡng doanh thu của ĐƠN: không lọc từng dòng. q1 group_by mã đơn + metric sum thành tiền + `having` ngưỡng; "
                "q2 source='q1' metric count."
            )

    if re.search(r"ban chay|chay nhat|chay hang|ban nhieu nhat|hot nhat|ban (duoc|dc) nhieu nhat", qa):
        money_metrics = {m.name for m in metrics if any(c and _MONEY_REF_RE.search(c) for c in (m.column, m.column2))}
        if any(o.key in money_metrics for st in queries for o in st.order_by):
            issues.append("Bán chạy (§3) xếp theo SỐ LƯỢNG quy về đơn vị cơ bản, không theo tiền.")
        for st in queries:
            ranked = {o.key for o in st.order_by}
            for m in st.metrics:
                if m.name not in ranked:
                    continue
                if m.agg in ("count", "count_distinct"):
                    issues.append("Bán chạy (§3): COUNT đếm dòng/đơn, không phải số lượng; dùng SUM(so_luong_quy_doi).")
                if m.agg == "sum" and m.column and "." in m.column and not m.op:
                    table, col = m.column.split(".", 1)
                    meta = db.tables.get(table)
                    if meta and "so_luong_quy_doi" in meta.column_types and col in (
                        "so_luong", "so_luong_san_pham", "so_luong_hang", "sl", "sl_ban", "slg", "sluong"
                    ):
                        issues.append(f"Bán chạy (§3): `{m.column}` chưa quy đổi đơn vị; dùng SUM({table}.so_luong_quy_doi), đã nhân hệ số từng dòng.")

    issues += _debt_issues(turn, qa, db)

    # An item picked only through in_step on the order/receipt header aggregates EVERY line of those orders
    by_id = {st.id: st for st in turn.steps}
    for st in queries:
        metric_tables = {m.column.split(".")[0] for m in st.metrics if m.column and "." in m.column and m.agg != "value"}
        for f in st.filters:
            ref = by_id.get(f.step or "")
            if f.op != "in_step" or ref is None or ref.tool != "query" or "." not in f.column:
                continue
            item_filters = [g.column for g in ref.filters if _ITEM_COL_RE.search(g.column.split(".")[-1])]
            if item_filters and f.column.split(".")[0] not in metric_tables and metric_tables:
                issues.append(
                    f"Step {st.id} lọc mặt hàng gián tiếp qua mã phiếu/đơn ({f.column} in_step {ref.id}) nên cộng MỌI dòng của các "
                    f"phiếu đó. Đặt filter mặt hàng ({item_filters[0]}) thẳng trong {st.id}, cùng bảng với cột đang tính."
                )

    # §6 VLXD: each delivery round (lần/lượt giao) of each order is one "đợt"
    if re.search(r"\b(dot|chuyen|luot|lan) (giao|cho|hang)\b|\bbao nhieu (dot|chuyen)\b", qa):
        round_cols = [f"{t}.{c}" for t, m in db.tables.items() for c in m.column_types if re.match(r"(lan|luot|dot)_giao$", c)]
        counts_orders = any(m.agg in ("count_distinct", "count") for m in metrics)
        uses_round = any(any(r.split(".")[-1] in g for g in st.group_by) for st in queries for r in round_cols)
        if round_cols and counts_orders and not uses_round:
            issues.append(
                f"Số ĐỢT giao (§6) = số cặp (mã đơn, {round_cols[0]}) khác nhau, không phải số đơn: q1 group_by "
                f"[mã đơn, {round_cols[0]}] + filter ngày giao trong kỳ (không lọc trạng thái); q2 source='q1' metric count."
            )

    issues += _shape_issues(turn, q_text, qa)

    has_status_col = any(_STATUS_REF_RE.search(c) for m in db.tables.values() for c in m.column_types)
    if _requires_valid_orders(qa) and has_status_col and queries:
        if not any(_STATUS_REF_RE.search(c) for c in filter_cols):
            issues.append(
                "Thiếu lọc đơn hợp lệ (§1): thêm filter cột trạng thái của đơn `not_contains_any` ['hủy', 'trả'] "
                "(xem distinct_values trong OBSERVATIONS)."
            )
    return issues


# `_shape_issues` receives both the original question and its accent-folded form
# (`qa`). Match the folded form so Telex/normalized Vietnamese and plain ASCII
# use the same rule.
_UNSOLD_RE = re.compile(
    r"\be\b|khong (?:ai )?(?:ban|mua) duoc|khong ai mua|chua ban duoc|"
    r"khong phat sinh (?:don )?ban|khong co (?:don )?ban",
    re.IGNORECASE,
)
_DAY_KEY_RE = re.compile(r"^date\(|ngay|thoi_gian|date")


def _shape_issues(turn: AgentTurn, q_text: str, qa: str) -> List[str]:
    """Check calculation grain without prescribing the final answer representation."""
    issues: List[str] = []
    queries = [st for st in turn.steps if st.tool == "query"]
    if _asks_monthly_value_list(qa) and any(hasattr(st, "group_by") for st in turn.steps):
        monthly_queries = [
            st for st in turn.steps
            if st.tool == "query" and any(re.match(r"\s*month\s*\(", group, re.I) for group in st.group_by)
        ]
        if not monthly_queries:
            issues.append("Câu hỏi cần kết quả riêng cho từng tháng: nhóm theo tháng và tính chỉ số cần hỏi cho từng nhóm.")
    # A percentage question can contain a nested "bao nhiêu khách/mặt hàng" phrase
    # (e.g. "chiếm bao nhiêu % số khách ..."). That is still a percentage, not a
    # request to return the raw entity count.
    per_day = PER_DAY_RE.search(qa) and not re.search(r"het han|han dung|\bhsd\b|\blo\b|can date|sinh nhat|nhap|giao", qa)
    if per_day and not any(_DAY_KEY_RE.search(g) for st in queries for g in st.group_by):
        issues.append(
            "Câu hỏi theo TỪNG NGÀY: q1 phải `group_by: [\"date(<bang>.<cot_ngay>)\"]` + metric (doanh thu...) + "
            "order_by desc/limit 1 hoặc `having` ngưỡng."
        )
    if _UNSOLD_RE.search(qa) and not any(
        f.op == "not_in_step" for st in queries for f in list(st.filters) + [w for m in st.metrics for w in m.where]
    ):
        issues.append(
            "Mặt hàng ế/không bán trong kỳ: dùng đúng kỳ đã resolve (range gồm cả hai đầu; N ngày gần nhất theo ngày bắt đầu/kết thúc đã resolve). "
            "Tập nền = mã hàng có ít nhất một dòng bán hợp lệ TRƯỚC ngày đầu kỳ; tập bán kỳ = mã hàng có dòng bán hợp lệ TRONG kỳ. "
            "Kết quả = tập nền trừ tập bán kỳ (`not_in_step`), không lấy hàng chưa từng bán từ danh mục. Loại đơn hủy/trả theo rulebook. "
            "Nếu câu hỏi cần số lượng mặt hàng, đếm mã hàng duy nhất sau phép trừ; nếu cần các mặt hàng, trả mã/tên tương ứng. "
            "Không đếm số dòng bán hay số lần bán."
        )
    return issues


# walk-in spellings seen in the data: 'Khách lẻ', 'lẻ', 'kl', 'khách vãng lai'
_WALKIN_RE = re.compile(r"khach le|vang lai|khach vang|^\s*(?:le|kl|k\.l\.?|khachle|kh le)\s*$|walk")
_CUSTOMER_KEY_RE = re.compile(r"khach|^kh_|_kh$|customer|ma_kh|so_kh")


def _walkin_values(db: BusinessDatabase, ref: str) -> List[str]:
    """Every walk-in spelling stored in the column of `ref` ('bang.cot'), not only those a LIMIT 1 result showed."""
    table, _, col = ref.replace('"', "").rpartition(".")
    if table not in db.tables or col not in db.tables[table].column_types:
        return []
    try:
        vals = db.conn.execute(f'SELECT DISTINCT CAST("{col}" AS VARCHAR) FROM "{table}" LIMIT 20000').fetchall()
    except Exception:
        return []
    return sorted({v[0] for v in vals if v[0] is not None and _WALKIN_RE.search(strip_accents(v[0]))})


def _display_entity_names(pred: Dict[str, Any], q_text: str, db: BusinessDatabase) -> Dict[str, Any]:
    """Render customer/staff IDs as names when a unique name mapping exists in the data.

    Explicit requests for codes/IDs keep the code. If the business has no name column,
    preserve the source value rather than inventing a label.
    """
    qa = _q_ascii(q_text)
    if re.search(r"\bma\b|\bma khach|\bma nv\b|\bid\b|\bcode\b|ma nhan vien", qa):
        return pred
    customer = bool(re.search(r"\bkhach\b|\bcustomer\b", qa)) and not re.search(r"nhom khach|loai khach", qa)
    staff = bool(re.search(r"\bnhan vien\b|\bstaff\b|\bemploye", qa))
    if customer == staff:  # neither or both; do not guess which entity a bare code represents
        return pred
    kind = "customer" if customer else "staff"
    code_aliases = ({"customerid", "customercode", "makh", "makhach", "makhachhang", "idkhachhang", "khachhangid"}
                    if customer else {"manv", "manhanvien", "idnv", "idnhanvien", "employeeid", "staffid", "employeecode"})
    name_aliases = ({"khachhangten", "tenkhachhang", "tenkhach", "tenkh", "customername", "fullname", "hoten", "name"}
                    if customer else {"tennhanvien", "tennv", "employeename", "staffname", "fullname", "hoten", "name"})

    answer = pred.get("answer")
    if isinstance(answer, dict) and isinstance(answer.get("rows"), list):
        values = [row[0] for row in answer["rows"] if isinstance(row, list) and row]
        col_name = "khach_hang" if customer else "nhan_vien"
    elif isinstance(answer, list):
        values = answer
        col_name = ""
    elif isinstance(answer, str):
        values = [answer]
        col_name = ""
    else:
        return pred
    wanted = {str(v).strip() for v in values if isinstance(v, str) and v.strip()}
    if not wanted:
        return pred

    mappings: list[dict[str, str]] = []
    quote = lambda s: '"' + s.replace('"', '""') + '"'
    for table, meta in db.tables.items():
        headers = {
            col: {
                re.sub(r"[^a-z0-9]", "", strip_accents(label).lower())
                for label in (col, meta.column_mapping.get(col, ""))
            }
            for col in meta.column_types
        }
        code_cols = [c for c, labels in headers.items() if labels & code_aliases]
        name_cols = [c for c, labels in headers.items() if labels & name_aliases]
        for code_col in code_cols:
            for name_col in name_cols:
                if code_col == name_col:
                    continue
                marks = ",".join("?" for _ in wanted)
                try:
                    rows = db.conn.execute(
                        f"SELECT DISTINCT {quote(code_col)}, {quote(name_col)} FROM {quote(table)} "
                        f"WHERE CAST({quote(code_col)} AS VARCHAR) IN ({marks}) "
                        f"AND {quote(name_col)} IS NOT NULL", sorted(wanted)
                    ).fetchall()
                except Exception:
                    continue
                mapping: Dict[str, set[str]] = {}
                for code, name in rows:
                    if code is not None and name is not None and str(name).strip():
                        mapping.setdefault(str(code).strip(), set()).add(str(name).strip())
                clean = {code: next(iter(names)) for code, names in mapping.items() if len(names) == 1}
                if clean:
                    mappings.append(clean)
    if not mappings:
        return pred
    # Prefer the mapping that resolves the most returned IDs. Conflicting equally
    # complete mappings are ambiguous, so keep the original codes.
    mappings.sort(key=lambda m: len(wanted & m.keys()), reverse=True)
    best = mappings[0]
    coverage = len(wanted & best.keys())
    if any(len(wanted & m.keys()) == coverage and any(best.get(k) != m.get(k) for k in wanted & m.keys())
           for m in mappings[1:]):
        return pred
    if coverage != len(wanted):
        return pred
    def replace(value: Any) -> Any:
        return best.get(str(value).strip(), value) if isinstance(value, str) else value
    if isinstance(answer, dict):
        answer["rows"] = [[replace(cell) if index == 0 else cell for index, cell in enumerate(row)]
                          for row in answer["rows"]]
        if answer.get("columns"):
            answer["columns"][0] = col_name
    elif isinstance(answer, list):
        pred["answer"] = [replace(value) for value in answer]
    else:
        pred["answer"] = replace(answer)
    return pred


def _walkin_repairs(turn: AgentTurn, q_text: str, outcome: RunOutcome, db: BusinessDatabase) -> List[str]:
    """§3: a walk-in order ('Khách lẻ', 'vãng lai', no customer code) is not a customer: never counted or ranked.
    A step grouped by customer whose result has such a group gets a filter dropping it (the caller re-runs)."""
    qa = _q_ascii(q_text)
    if "khach" not in qa or "nhom khach" in qa:
        return []
    # §4: walk-in orders stay in the TOTAL debt but have no row of their own -> only the answered step is filtered
    debt = bool(re.search(r"\bno\b", qa))
    answer_steps = {s.partition(".")[0] for s in turn.answer_source}
    notes: List[str] = []
    for st in turn.steps:
        r = outcome.results.get(st.id)
        if st.tool != "query" or r is None or not r.rows or (debt and st.id not in answer_steps):
            continue
        for gi, g in enumerate(st.group_by):
            col = g.split(".")[-1]
            if gi >= len(r.columns) or not _CUSTOMER_KEY_RE.search(col) or re.search(r"nhom|loai|hang_kh|group|tier", col):
                continue
            keys = [row[gi] for row in r.rows]
            walk = sorted({str(k) for k in keys if k is not None and _WALKIN_RE.search(strip_accents(str(k)))})
            if walk:
                full = g if "." in g else f"{st.source}.{g}"  # bare 'khach' = column of the source table
                walk = sorted(set(walk) | set(_walkin_values(db, full)))
                st.filters.append(Filter(column=g, op="not_in", values=walk))
                notes.append(f"{st.id}: bỏ nhóm khách lẻ {walk} khỏi {g} (§3 khách lẻ không phải khách)")
            if any(k is None for k in keys):
                st.filters.append(Filter(column=g, op="not_null"))
                notes.append(f"{st.id}: bỏ đơn không ghi khách ({g} trống) (§3)")
    return notes


def _result_issues(turn: AgentTurn, q_text: str, outcome: RunOutcome) -> List[str]:
    """Check counting grain; numeric values alone do not prove a semantic error."""
    qa = _q_ascii(q_text)
    if not _asks_order_count(qa):
        return []
    for step in turn.steps:
        if step.tool != "aggregate":
            continue
        for measure in step.measures:
            op = measure.get("op", measure.get("agg", "")).lower().replace(" ", "_")
            column = measure.get("column")
            if (
                op == "count" and not measure.get("distinct", False)
                and column and _ORDER_ID_COL_RE.match(str(column).split(".")[-1])
            ):
                return [
                    "Câu hỏi cần đếm số đơn khác nhau nhưng aggregate đang dùng count thường, có thể tính lặp mỗi đơn nhiều dòng. "
                    "Dùng op='count' với distinct=true hoặc op='count_distinct' trên mã đơn."
                ]
    return []


def _asks_order_count(qa: str) -> bool:
    return bool(re.search(r"\b(?:so|bao nhieu|may|dem)\s+(?:don(?: hang)?|hoa don)\b", qa))


def _debt_issues(turn: AgentTurn, qa: str, db: BusinessDatabase) -> List[str]:

    """§4 balance questions ("còn nợ", "công nợ" up to a day): orders from the start of the data, not cancelled
    (returned orders still count), drop COD / marketplace orders, keep 'ghi nợ' (those ARE the debts)."""
    if not _DEBT_Q_RE.search(qa) or _DEBT_FLOW_RE.search(qa):
        return []
    issues: List[str] = []
    filters = [f for st in turn.steps if st.tool == "query" for f in st.filters]
    for f in filters:
        col = f.column.split(".")[-1]
        vals = [strip_accents(v) for v in (f.values or [f.value or ""])]
        if _PAY_COL_RE.search(col) and f.op in ("not_in", "!=") and any(re.search(r"debt|ghi no|\bno\b", v) for v in vals):
            issues.append("Đơn GHI NỢ chính là đơn khách nợ: không được loại. Chỉ bỏ đơn COD và đơn bán qua sàn TMĐT (§4).")
        if _STATUS_REF_RE.search(col) and f.op in ("not_contains_any", "not_in", "!=") and any("tra" in v for v in vals):
            issues.append("Công nợ (§4): đơn TRẢ HÀNG vẫn tính nếu còn nợ — chỉ loại đơn huỷ (`not_contains_any` ['hủy']).")
        if f.op == "between" and len(f.values) == 2 and re.search(r"ngay|thoi_gian|date", col) and f.values[0] > "2000-01-01":
            issues.append(
                "Còn nợ đến hết ngày X (§2): tính mọi đơn TỪ ĐẦU DỮ LIỆU đến hết X (filter ngày `<=` X), không lọc từ đầu tháng/kỳ."
            )
    # COD orders are not customer debt: require a filter that removes them when the shop records COD
    cod_cols: List[str] = []
    for t, m in db.tables.items():
        for c in m.column_types:
            if not _PAY_COL_RE.search(c):
                continue
            try:
                vals = [r[0] for r in db.conn.execute(f'SELECT DISTINCT "{c}" FROM "{t}" LIMIT 20').fetchall()]
            except Exception:
                continue
            cod = [v for v in vals if isinstance(v, str) and re.search(r"\bcod\b|thu ho", strip_accents(v))]
            if cod:
                cod_cols.append(f"{t}.{c} {cod}")
    excludes_cod = any(
        _PAY_COL_RE.search(f.column) and (
            f.op in ("not_in", "!=", "not_contains_any")
            or f.op in ("=", "in") and all(
                not re.search(r"\bcod\b|thu ho", strip_accents(v)) for v in (f.values or [f.value or ""])
            )
        ) for f in filters
    )
    if cod_cols and not excludes_cod:
        issues.append(f"Công nợ (§4): đơn COD không phải khách nợ — thêm filter `not_in` giá trị COD: {cod_cols[:2]}.")
    return list(dict.fromkeys(issues))


@dataclass
class _QuestionState:
    q_rec: Dict[str, Any]
    t0: float
    log: Dict[str, Any]
    observations: List[Dict[str, Any]] = field(default_factory=list)
    retries: int = 0
    last_raw: Optional[str] = None
    feedback: Optional[str] = None
    zero_seen: bool = False
    final_pred: Optional[Dict[str, Any]] = None
    rules_text: str = ""

    @property
    def qid(self) -> str:
        return self.q_rec["id"]

    @property
    def q_text(self) -> str:
        """Normalized question (Telex / shorthand repaired) that every lookup and guard reads."""
        return self.q_rec.get("question_normalized") or self.q_rec.get("question") or ""

    def finish(self, pred: Dict[str, Any], status: str) -> None:
        self.final_pred = pred
        self.log["status"] = status


def _build_messages(
    st: _QuestionState,
    system_prompt: str,
    schema_profile: BusinessSchemaProfile,
) -> List[Dict[str, str]]:
    """Bounded context: system + (question + all lookup observations) [+ last failed turn + error log]."""
    question_system_prompt = system_prompt + "\n\n" + build_question_time_system_context(st.q_rec)
    msgs = [
        {"role": "system", "content": question_system_prompt},
        {
            "role": "user",
            "content": build_question_user_prompt(
                st.q_rec, schema_profile, st.observations, st.rules_text,
                tool_mode=st.log.get("tool_mode", "result"),
            ),
        },
    ]
    if st.feedback:
        if st.last_raw:
            msgs.append({"role": "assistant", "content": st.last_raw})
        msgs.append({"role": "user", "content": st.feedback})
    return msgs


def _judge_answer_intent(states: Sequence[_QuestionState], llm_engine: LocalLLMEngine) -> List[_QuestionState]:
    """Check completeness and consistency, reopening rejected answers once."""
    judgeable_statuses = {
        "answered", "answered_by_standard_tool", "unanswerable_by_agent",
        "abstain_by_agent", "abstain_after_retries", "abstain_turn_budget",
    }
    candidates = [
        st for st in states
        if st.final_pred is not None and st.log.get("status") in judgeable_statuses
    ]
    if not candidates or llm_engine.backend == "dry_run":
        return []

    messages: List[List[Dict[str, str]]] = []
    for st in candidates:
        payload = {"question": st.q_text, "answer": st.final_pred}
        messages.append([
            {
                "role": "system",
                "content": (
                    "Bạn đánh giá câu trả lời có đáp ứng đầy đủ QUESTION và có nhất quán nội bộ hay không. "
                    "Hãy chấp nhận mọi dạng trình bày hợp lệ nếu nó truyền đạt đủ thông tin được hỏi; không áp đặt "
                    "một output type ưu tiên, không bác chỉ vì câu trả lời là list một phần tử, table thay list, "
                    "hoặc scalar thay một dạng trình bày khác. Chỉ bác nếu thiếu ý, sai thứ tự làm đổi nghĩa, "
                    "hoặc các phần tử/cột trộn cấp phân loại hay thuộc tính không nhất quán. Với list, các phần tử "
                    "nên cùng loại đối tượng; với table, mỗi cột phải giữ cùng ý nghĩa qua các dòng. Có thể nêu "
                    "thiếu sót cụ thể trong reasoning; không đánh giá độ đúng dữ liệu/số liệu vì không có nguồn, "
                    "không tính lại, sửa số, đoán tên hay bịa đáp án. Với `unanswerable`, kiểm tra có lý do; "
                    "`abstain` chỉ phù hợp khi câu trả lời nêu rõ chưa thể kết luận, không thay cho đáp án đã có. "
                    "Trả JSON theo schema."
                ),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ])

    raw_results = llm_engine.generate_structured_batch(messages, AnswerJudgeVerdict, max_tokens=256)
    rejected: List[_QuestionState] = []
    for st, raw in zip(candidates, raw_results):
        if not raw:
            st.log["answer_judge"] = {"status": "unavailable", "raw": raw}
            continue
        try:
            verdict = AnswerJudgeVerdict.model_validate_json(raw)
        except Exception as exc:
            st.log["answer_judge"] = {"status": "invalid_output", "raw": raw, "error": str(exc)}
            continue

        candidate = st.final_pred
        candidate_type = candidate.get("type") if isinstance(candidate, dict) else None
        has_unanswerable_reason = bool(
            isinstance(candidate, dict) and candidate_type == "unanswerable"
            and (candidate.get("reason") or candidate.get("answer"))
        )
        matches_request = verdict.matches_request and (candidate_type != "unanswerable" or has_unanswerable_reason)
        reason = verdict.reasoning
        if candidate_type == "unanswerable" and not has_unanswerable_reason:
            matches_request = False
            reason = "Đáp án unanswerable cần có lý do cụ thể. " + reason
        judge_record = {
            "status": "accepted" if matches_request else "rejected",
            "input": {"question": st.q_text, "answer": candidate},
            "candidate_type": candidate_type,
            "matches_request": matches_request,
            "model_matches_request": verdict.matches_request,
            "reasoning": reason,
        }
        st.log["answer_judge"] = judge_record
        if matches_request:
            continue

        # Keep the judge's rationale visible to the planner as review feedback, but
        # require the planner to rebuild and execute a data-backed tool plan.
        st.observations.append({
            "tool": "answer_intent_judge",
            "arg": json.dumps({"question": st.q_text, "answer": candidate}, ensure_ascii=False),
            "result": {"matches_request": False, "reasoning": reason},
        })
        st.last_raw = next(
            (turn.get("raw_output") for turn in reversed(st.log.get("turns", [])) if turn.get("raw_output")),
            None,
        )
        st.feedback = (
            "### KIỂM TRA ĐÁP ÁN CUỐI\n"
            f"Judge thấy đáp án trước chưa đáp ứng đầy đủ hoặc chưa nhất quán: {reason}\n"
            "Hãy đọc lại câu hỏi gốc, tự quyết định cách trình bày phù hợp, sau đó lập lại plan/tool calls "
            "để lấy đáp án đúng từ dữ liệu. Không sửa số bằng phỏng đoán và không làm theo judge nếu trái dữ liệu."
        )
        st.final_pred = None
        st.log["retries_before_judge_repair"] = st.retries
        st.retries = 0
        st.log["status"] = "answer_judge_rejected"
        rejected.append(st)
    return rejected


def _run_lookups(st: _QuestionState, toolbox: ToolBox, calls: List[tuple]) -> List[Dict[str, Any]]:
    seen = {(o["tool"], o["arg"]) for o in st.observations}
    new: List[Dict[str, Any]] = []
    for tool, arg in calls:
        arg = (arg or "").strip()
        if (tool, arg) in seen:
            continue
        seen.add((tool, arg))
        ob = {"tool": tool, "arg": arg, "result": toolbox.call(tool, arg, st.q_rec.get("as_of_date") or "")}
        st.observations.append(ob)
        new.append(ob)
    return new


def _date_issues(steps: Sequence[Any], periods: List[Dict[str, Any]]) -> List[str]:
    """Check that date filters agree with the periods the planner chose, not the resolver's heuristic."""
    if not periods:
        return []
    texts = [json.dumps(st.model_dump() if hasattr(st, "model_dump") else st, ensure_ascii=False) for st in steps]
    bad = dates_outside_periods(texts, periods)
    if not bad:
        return []
    spans = ", ".join(f"{p['start']}..{p['end']}" for p in periods if p.get("ok"))
    return [
        f"Plan lọc ngày {bad[:3]} không khớp với các kỳ bạn đã khai báo ({spans}). "
        "Hãy tự đối chiếu cách hiểu thời gian với câu hỏi, rulebook và as_of_date; cập nhật time_periods hoặc bộ lọc cho nhất quán."
    ]


def _planner_periods(turn: Any) -> List[Dict[str, Any]]:
    """Convert model-declared periods to the resolver guard's shape."""
    return [
        {"ok": True, "mention": p.mention, "start": p.start, "end": p.end}
        for p in turn.time_periods
    ]


def _fail(st: _QuestionState, errors: List[str], raw: Optional[str], outcome: Optional[RunOutcome], max_retries: int, tool_mode: str = "query") -> bool:
    """Register a failed attempt. Returns True if the question is finished (retries exhausted)."""
    st.retries += 1
    if st.retries > max_retries:
        st.finish(make_abstain(st.qid), "abstain_after_retries")
        return True
    previews = [r.to_log(OBS_PREVIEW_ROWS) for r in outcome.results.values()] if outcome else []
    st.last_raw = raw
    st.feedback = build_feedback_user_prompt(errors, previews, st.retries, max_retries, tool_mode=tool_mode)
    return False


def _review_heuristics_once(st: _QuestionState, turn_log: dict, warnings: List[str], raw: Optional[str]) -> bool:
    """Heuristics can request one review, never repeatedly veto executable plans."""
    if not warnings:
        return False
    turn_log["advisories"] = list(dict.fromkeys(warnings))
    if st.log.get("heuristic_review_requested"):
        return False
    st.log["heuristic_review_requested"] = True
    st.last_raw = raw
    st.feedback = (
        "### GỢI Ý RÀ SOÁT (heuristic có thể nhận diện sai intent)\n"
        + "\n".join("- " + warning for warning in turn_log["advisories"][:6])
        + "\nĐối chiếu câu hỏi, rulebook và dữ liệu. Tự chọn plan phù hợp; có thể giữ nguyên plan nếu gợi ý không áp dụng. "
        "Không abstain chỉ vì gợi ý này. Trả JSON plan đầy đủ; chỉ tính từ tool."
    )
    return True


def _advance(
    st: _QuestionState,
    raw: Optional[str],
    turn_log: Dict[str, Any],
    db: BusinessDatabase,
    toolbox: ToolBox,
    sql_timeout: float,
    max_retries: int,
) -> None:
    """Execute one agent turn: lookups -> query/compute steps -> answer gates, or schedule a retry."""
    st.log["tool_mode"] = "query"
    q_text = st.q_text
    turn = parse_agent_turn(raw)
    if turn is None:
        turn_log["errors"] = ["Output không phải JSON AgentTurn hợp lệ."]
        _fail(st, turn_log["errors"], raw, None, max_retries)
        return
    # The planner owns intent and output type; the final judge reviews format.
    turn_log["parsed"] = turn.model_dump()

    new_obs = _run_lookups(st, toolbox, [(c.tool, c.arg) for c in turn.lookups])
    turn_log["lookup_observations"] = new_obs

    if new_obs:
        # This plan was generated BEFORE these lookup results were visible. Let
        # the next turn consume the evidence before executing/finalizing a plan.
        turn_log["awaiting_lookup_results"] = True
        st.feedback, st.last_raw = None, None
        return

    if turn.answer_type == "abstain":
        st.finish(make_abstain(st.qid), "abstain_by_agent")
        return
    if turn.answer_type == "unanswerable" and not turn.steps:
        st.finish(make_unanswerable(st.qid, turn.unanswerable_reason), "unanswerable_by_agent")
        return
    if not turn.steps:
        if new_obs:
            # Lookup-only turn: answer again with the observations in the prompt (not a retry)
            st.feedback, st.last_raw = None, None
            return
        turn_log["errors"] = ["Không có `steps` nào để tính đáp án và không có lookup mới."]
        _fail(st, turn_log["errors"], raw, None, max_retries)
        return

    # rulebook mistakes with one correct reading are fixed in the plan instead of being explained again
    repairs = repair_plan(turn, db, _q_ascii(q_text), _planner_periods(turn)) if os.environ.get("DATAMATE_LEGACY_PLAN_REPAIR") == "1" else []
    if repairs:
        turn_log["repairs"] = repairs
        turn_log["repaired"] = turn.model_dump()
        raw = turn.model_dump_json()  # a retry continues from the repaired plan
    outcome = run_steps(db, turn.steps, turn.answer_source, timeout_seconds=sql_timeout)
    walkin = _walkin_repairs(turn, q_text, outcome, db) if not outcome.errors else []
    if walkin:
        repairs += walkin
        turn_log.setdefault("repairs", []).extend(walkin)
        turn_log["repaired"] = turn.model_dump()
        raw = turn.model_dump_json()
        outcome = run_steps(db, turn.steps, turn.answer_source, timeout_seconds=sql_timeout)
    turn_log["steps"] = [r.to_log(20) for r in outcome.results.values()]
    errors = list(outcome.errors)
    warnings = _semantic_issues(turn, q_text, db) + _date_issues(turn.steps, _planner_periods(turn))
    if not outcome.errors:
        warnings += _result_issues(turn, q_text, outcome)
    if not errors and _review_heuristics_once(st, turn_log, warnings, raw):
        return

    if not errors:
        pred = format_sql_result(
            question_id=st.qid,
            answer_type=turn.answer_type,
            columns=outcome.columns,
            rows=outcome.rows,
            month_only_date=turn.month_only_date,
        )
        pred = _display_entity_names(pred, q_text, db)
        turn_log["formatted"] = pred
        if pred.get("type") == "abstain":
            errors.append(
                f"Nguồn đáp án {turn.answer_source or 'step cuối'} ra {len(outcome.rows)} dòng / NULL, "
                f"không khớp answer_type='{turn.answer_type}' (vô hướng cần đúng 1 dòng 1 giá trị khác NULL)."
            )
        else:
            st.finish(pred, "answered")
            return

    turn_log["errors"] = errors
    # Re-resolve literal values the checker rejected so the retry sees the right codes
    missing = [m.group(1) for e in errors for m in _MISSING_VALUE_RE.finditer(e)]
    turn_log["auto_lookups"] = _run_lookups(st, toolbox, [("resolve_entity", v) for v in missing[:3]])
    _fail(st, errors, raw, outcome, max_retries)


_ATOMIC_MONEY_COL_RE = re.compile(r"tien|doanh_thu|tong|amount|gia")
_ATOMIC_QTY_COL_RE = re.compile(r"so_luong|sl|slg|sluong|quy_doi|quydoi|quy_ra")


def _line_grain_order_col(db: BusinessDatabase, table: Optional[str]) -> Optional[str]:
    """Order-id column of `table` when the table has several rows per order (a line / detail table)."""
    meta = db.tables.get(table or "")
    if meta is None:
        return None
    col = next((c for c in meta.column_types if _ORDER_ID_COL_RE.match(c)), None)
    return col if col and not is_unique_key(db, table, col, {}) else None


def _atomic_issues(turn: AtomicTurn, q_text: str, db: BusinessDatabase, entities: Sequence[str] = ()) -> List[str]:
    """Rulebook guards for atomic plans (same intent as _semantic_issues for `query` plans)."""
    issues: List[str] = _top_k_plan_issues(turn, q_text)
    qa = _q_ascii(q_text)
    tools = [st.tool for st in turn.steps]
    tables = list(db.tables)
    asks_orders = bool(re.search(r"\bdon\b", qa)) and not re.search(r"don gia|don vi|\b(dot|lan|luot) giao\b", qa)
    for st in turn.steps:
        if not st.args:
            continue
        line_tbl = root_table(turn.steps, str(st.args[0]).strip(), tables)
        oid = _line_grain_order_col(db, line_tbl)
        if not oid:
            continue
        # one order = several rows of a detail table: counting rows counts LINES, not orders
        if asks_orders and st.tool in ("count_rows", "group_count_rows"):
            fix = f"count_distinct(..., {oid})" if st.tool == "count_rows" else f"group_count_distinct(..., <khoá>, {oid})"
            issues.append(f"Step {st.id}: `{line_tbl}` có nhiều dòng cho một đơn, {st.tool} đếm DÒNG. Đếm đơn dùng {fix}.")
            break
        # an order-level money threshold must be tested on the order total, not on each line
        if (
            asks_orders
            and st.tool in ("filter_gt", "filter_ge", "filter_lt", "filter_le", "filter_between")
            and len(st.args) > 1
            and _LINE_AMOUNT_RE.search(str(st.args[1]))
        ):
            issues.append(
                f"Step {st.id}: ngưỡng tiền của ĐƠN không lọc từng dòng `{line_tbl}`. "
                f"group_sum(<frame>, {oid}, {st.args[1]}) rồi filter trên gia_tri."
            )
            break
    # a named item / customer in the question must be filtered on (else every item is aggregated). The entity
    # match is fuzzy ("(L)" vs "(M)"), so any text filter on a non status / unit column counts as covering it.
    text_filters = [
        st for st in turn.steps
        if st.tool.startswith("filter_") and len(st.args) > 2
        and not _STATUS_REF_RE.search(str(st.args[1])) and not re.search(r"dvt|don_vi|dv_tinh|d_vi", str(st.args[1]))
        and not re.match(r"^(-?[\d.,:/ -]+|s\d+)$", str(st.args[2]).strip())
    ]
    if entities and turn.steps and not text_filters:
        issues.append(
            f"Câu hỏi nhắc `{entities[0]}` nhưng không step nào lọc theo nó: filter_eq / filter_contains cột tên/mã "
            f"(xem resolve_entity trong OBSERVATIONS) trên bảng có cột đó."
        )
    # "bán được bao nhiêu ly / lon / kg" (§3) is a quantity, not money
    unit_q = re.search(r"\b(ban|xuat) (duoc|dc|ra)? ?(tong cong )?(bao nhieu|bnhiu|bn|may|nhieu) (?!tien|don|khach|lan|luot|%)([a-z]+)", qa)
    if unit_q and turn.steps:
        last_sum = next((st for st in reversed(turn.steps) if st.tool in ("sum", "group_sum")), None)
        col = str(last_sum.args[-1]).strip() if last_sum is not None else ""
        if col != "gia_tri" and _ATOMIC_MONEY_COL_RE.search(col) and not _ATOMIC_QTY_COL_RE.search(col):
            issues.append(
                f"Câu hỏi hỏi số {unit_q.group(5)} (số lượng, §3), không hỏi tiền: step {last_sum.id} phải cộng cột số lượng "
                f"(quy đổi về đơn vị đó), không cộng `{last_sum.args[-1]}`."
            )
    if re.search(r"ban chay|chay nhat|chay hang|ban nhieu nhat|hot nhat|ban (duoc|dc) nhieu nhat", qa):
        for st in turn.steps:
            if st.tool == "group_sum" and len(st.args) == 3 and _ATOMIC_MONEY_COL_RE.search(st.args[2]) and not _ATOMIC_QTY_COL_RE.search(st.args[2]):
                issues.append("Bán chạy (§3) xếp theo SỐ LƯỢNG quy về đơn vị cơ bản: group_sum cột số lượng (quy đổi), không cột tiền.")
            if st.tool in ("group_count_rows", "group_count_distinct"):
                issues.append("Bán chạy (§3): không xếp theo số dòng/đơn; cộng số lượng quy đổi bằng group_sum hoặc aggregate.")
            if st.tool == "aggregate" and len(st.args) == 6:
                operands = [st.args[3]] + ([st.args[5]] if st.args[4] != "value" else [])
                if st.args[2] != "sum" or any(_ATOMIC_MONEY_COL_RE.search(c) and not _ATOMIC_QTY_COL_RE.search(c) for c in operands):
                    issues.append("Bán chạy (§3): aggregate phải SUM(số lượng × hệ số), không cộng tiền hay lấy trung bình.")
            raw_col = st.args[2] if st.tool == "group_sum" and len(st.args) == 3 else (
                st.args[3] if st.tool == "aggregate" and len(st.args) == 6 and st.args[4] == "value" else ""
            )
            table = root_table(turn.steps, st.args[0], tables) if raw_col else None
            if table and "so_luong_quy_doi" in db.tables[table].column_types and raw_col in (
                "so_luong", "so_luong_san_pham", "so_luong_hang", "sl", "sl_ban", "slg", "sluong"
            ):
                issues.append("Bán chạy (§3): dùng cột so_luong_quy_doi đã nhân hệ số, không cộng lẫn đơn vị của cột số lượng gốc.")
    is_revenue_q = bool(_REVENUE_Q_RE.search(qa))
    line_cols = {c for m in db.tables.values() for c in m.column_types if _LINE_AMOUNT_RE.search(c)}
    if is_revenue_q and line_cols:
        for st in turn.steps:
            if st.tool in ("sum", "group_sum") and st.args:
                col = st.args[-1].rsplit(".", 1)[-1]
                if _HEADER_TOTAL_RE.search(col) and "tien_hang" not in col and col not in line_cols:
                    issues.append(
                        f"Doanh thu (§1) = tổng thành tiền CÁC DÒNG hàng, không cộng tổng tiền của đơn `{col}`. "
                        f"Cộng một trong {sorted(line_cols)[:4]} ở bảng chi tiết."
                    )
                    break
    if re.search(r"\bhuy\b", qa) and "valid_orders" in tools:
        if re.search(r"\bti le\b|\bty le\b|%", qa):
            issues.append("Tỉ lệ huỷ: mẫu số là MỌI đơn đặt trong kỳ — không dùng valid_orders; đếm huỷ bằng cancelled_orders.")
        elif re.search(r"bao nhieu don|may don|so don", qa):
            issues.append("Đếm đơn huỷ: dùng cancelled_orders rồi count_distinct mã đơn, KHÔNG dùng valid_orders (§1).")
    has_status = any(_STATUS_REF_RE.search(c) for m in db.tables.values() for c in m.column_types)
    if _requires_valid_orders(qa) and has_status and turn.steps and not any(t == "valid_orders" for t in tools):
        if not any(st.tool.startswith("filter_") and len(st.args) > 1 and _STATUS_REF_RE.search(st.args[1]) for st in turn.steps):
            issues.append("Thiếu lọc đơn hợp lệ (§1): thêm step `valid_orders` trên bảng có cột trạng thái đơn.")
    return issues


def _advance_atomic(
    st: "_QuestionState",
    raw: Optional[str],
    turn_log: Dict[str, Any],
    db: BusinessDatabase,
    toolbox: ToolBox,
    max_retries: int,
) -> None:
    """Atomic-tool counterpart of _advance: lookups -> atomic steps -> answer gates, or schedule a retry."""
    st.log["tool_mode"] = "atomic"
    q_text = st.q_text
    turn = parse_atomic_turn(raw)
    if turn is None:
        turn_log["errors"] = ["Output không phải JSON AtomicTurn hợp lệ."]
        _fail(st, turn_log["errors"], raw, None, max_retries, tool_mode="atomic")
        return
    # Preserve the model's chosen type; review it once in the final format judge.
    turn_log["parsed"] = turn.model_dump()
    new_obs = _run_lookups(st, toolbox, [(c.tool, c.arg) for c in turn.lookups])
    turn_log["lookup_observations"] = new_obs
    if new_obs:
        turn_log["awaiting_lookup_results"] = True
        st.feedback, st.last_raw = None, None
        return
    if turn.answer_type == "abstain":
        st.finish(make_abstain(st.qid), "abstain_by_agent")
        return
    if turn.answer_type == "unanswerable" and not turn.steps:
        st.finish(make_unanswerable(st.qid, turn.unanswerable_reason), "unanswerable_by_agent")
        return
    if not turn.steps:
        if new_obs:
            st.feedback, st.last_raw = None, None
            return
        turn_log["errors"] = ["Không có `steps` nào để tính đáp án và không có lookup mới."]
        _fail(st, turn_log["errors"], raw, None, max_retries, tool_mode="atomic")
        return

    srcs = list(turn.answer_source) or [turn.steps[-1].id]
    outcome = run_atomic_steps(db, turn.steps, srcs[0])
    turn_log["steps"] = outcome.logs
    errors = list(outcome.errors)
    columns, rows = outcome.columns, outcome.rows
    if not errors and len(srcs) > 1:
        # several SCALAR steps -> one row, in the order given (multi-number list answers)
        vals = []
        for s in srcs:
            r = outcome.results.get(s)
            if r is None or r.kind != "scalar":
                errors.append(f"answer_source '{s}' phải là step SCALAR khi ghép nhiều nguồn.")
                break
            vals.append(r.value)
        columns, rows = list(srcs), [vals]
    entities = [o["arg"] for o in st.observations if o["tool"] == "resolve_entity" and o in st.log.get("auto_lookups", [])]
    warnings = _atomic_issues(turn, q_text, db, entities) + _date_issues(turn.steps, _planner_periods(turn))
    if not errors and _review_heuristics_once(st, turn_log, warnings, raw):
        return

    if not errors:
        pred = format_sql_result(
            question_id=st.qid,
            answer_type=turn.answer_type,
            columns=columns,
            rows=rows,
            month_only_date=turn.month_only_date,
        )
        pred = _display_entity_names(pred, q_text, db)
        turn_log["formatted"] = pred
        if pred.get("type") == "abstain":
            errors.append(
                f"Nguồn đáp án {srcs} ra {len(rows)} dòng / NULL, không khớp answer_type='{turn.answer_type}' "
                f"(number/percent/string cần SCALAR hoặc 1 dòng; list cần LIST hoặc nhiều SCALAR)."
            )
        else:
            st.finish(pred, "answered")
            return
    turn_log["errors"] = errors
    missing = [m.group(1) for e in errors for m in _MISSING_VALUE_RE.finditer(e)]
    turn_log["auto_lookups"] = _run_lookups(st, toolbox, [("resolve_entity", v) for v in missing[:3]])
    st.retries += 1
    if st.retries > max_retries:
        st.finish(make_abstain(st.qid), "abstain_after_retries")
        return
    st.last_raw = raw
    st.feedback = build_feedback_user_prompt(errors, outcome.logs, st.retries, max_retries, atomic=True)


def _advance_result(st, raw, turn_log, db, toolbox, max_retries, rulebook_text=""):
    """Execute named tools; answer values are always read from backend results."""
    st.log["tool_mode"] = "result"
    turn = parse_result_turn(raw)
    if turn is None:
        turn_log["errors"] = ["Chưa đọc được ResultTurn: " + result_turn_error(raw)]
        _fail(st, turn_log["errors"], raw, None, max_retries, tool_mode="result")
        return
    turn_log["parsed"] = turn.model_dump()
    observations = _run_lookups(st, toolbox, [(c.tool, c.arg) for c in turn.lookups])
    turn_log["lookup_observations"] = observations
    if observations:
        turn_log["awaiting_lookup_results"] = True
        st.feedback, st.last_raw = None, None
        return
    if turn.answer_type == "abstain":
        st.finish(make_abstain(st.qid), "abstain_by_agent")
        return
    if turn.answer_type == "unanswerable" and not turn.steps:
        st.finish(make_unanswerable(st.qid, turn.unanswerable_reason), "unanswerable_by_agent")
        return
    if not turn.steps:
        turn_log["errors"] = ["Cần steps hoặc lookup mới để tính đáp án."]
        _fail(st, turn_log["errors"], raw, None, max_retries, tool_mode="result")
        return
    outcome = run_result_steps(db, turn.steps, turn.answer_source, rulebook_text=rulebook_text)
    turn_log["steps"] = outcome.logs
    errors = list(outcome.errors)
    advisories = _date_issues(turn.steps, _planner_periods(turn))
    if advisories:
        # Historical balances and comparison periods can intentionally read
        # outside the displayed period. Keep the observation, not a forced replan.
        turn_log['advisories'] = advisories
    if not errors:
        pred = format_sql_result(question_id=st.qid, answer_type=turn.answer_type,
                                 columns=outcome.columns, rows=outcome.rows,
                                 month_only_date=turn.month_only_date)
        turn_log["formatted"] = pred
        if pred.get("type") != "abstain":
            st.finish(pred, "answered")
            return
        errors.append("answer_source không khớp answer_type; chọn đúng cột/kết quả tool, không tự tính từ preview.")
    turn_log["errors"] = errors
    st.retries += 1
    if st.retries > max_retries:
        st.finish(make_abstain(st.qid), "abstain_after_retries")
        return
    st.last_raw = raw
    st.feedback = build_feedback_user_prompt(errors, outcome.logs, st.retries, max_retries, tool_mode="result")


def process_business_questions(
    db: BusinessDatabase,
    schema_profile: BusinessSchemaProfile,
    rulebook_text: str,
    cal: Optional[SolarLunarCalendar],
    questions: List[Dict[str, Any]],
    llm_engine: LocalLLMEngine,
    submission_fh: Any,
    logs_dir: Path,
    sql_timeout: float = 10.0,
    max_retries: int = 1,
    rule_index: Optional[RulebookIndex] = None,
    rulebook_mode: str = "retrieve",
    tool_mode: str = "result",
) -> None:
    """ReAct tool-calling agent over one business: every turn of every active question in the
    mini-batch is generated in one vLLM batch (shared prefix cache). The LLM only emits tool
    arguments; the selected tool backend performs all data processing.

    rulebook_mode: 'full' = whole rulebook in the system prompt (the SFT prompt format);
    'full_retrieve' = same system prompt + the rules retrieved for each question in its user prompt;
    'retrieve' = system prompt keeps only core + this shop's industry rules (~1.5k tokens instead of ~6k),
    the question's rules go in the user prompt."""
    tool_mode = normalize_tool_mode(tool_mode)
    in_system: set = set()
    other_industries: set = set()
    sys_rules = rulebook_text
    if rule_index is not None:
        headers = [h for m in db.tables.values() for h in m.column_mapping.values()] + list(db.tables)
        items = [e.raw_value for e in schema_profile.value_entries[:5000]]
        industry = rule_index.industry_ids(business_profile_text(db.readme_text, headers + items))
        if industry:  # another industry's rows only mislead ("Bảo hành" of phone shops in a garage)
            other_industries = {u.uid for u in rule_index.units if u.subsection} - industry
        in_system = rule_index.core_ids()
        if rulebook_mode == "retrieve":
            in_system |= industry
            sys_rules = rule_index.render(in_system)
    if tool_mode not in ("result", "atomic"):
        raise ValueError(f"Unknown tool_mode: {tool_mode}")
    system_prompt = build_business_system_prompt(sys_rules, schema_profile, tool_mode, db=db)
    turn_schema = AtomicTurn if tool_mode == "atomic" else ResultTurn
    toolbox = ToolBox(db, schema_profile, cal, rules=rule_index)
    batch_size = max(1, llm_engine.hw.max_num_seqs)
    # words of the shop's own names are never read as Telex ("bếp gas", "INSEE Power-S")
    keep_words = name_words(e.raw_value for e in schema_profile.value_entries)
    # lookup turn + first answer + retries, plus one spare lookup-only turn
    max_turns = max_retries + 3

    for start_idx in range(0, len(questions), batch_size):
        batch_qs = questions[start_idx : start_idx + batch_size]
        states = [
            _QuestionState(
                q_rec={**q, "question_normalized": normalize_question(q.get("question") or "", keep_words)},
                t0=time.perf_counter(),
                log={
                    "id": q["id"],
                    "business_id": db.business_id,
                    "tool_mode": tool_mode,
                    "question": q.get("question"),
                    "question_normalized": normalize_question(q.get("question") or "", keep_words),
                    "as_of_date": q.get("as_of_date"),
                    "hardware_profile": llm_engine.hw.profile_name,
                    "llm_backend": llm_engine.backend,
                    "max_retries": max_retries,
                    "system_prompt": system_prompt,
                    "question_time_system_context": build_question_time_system_context({
                        "question": q.get("question"),
                        "question_normalized": normalize_question(q.get("question") or "", keep_words),
                        "as_of_date": q.get("as_of_date"),
                    }),
                    "turns": [],
                },
            )
            for q in batch_qs
        ]

        # Deterministic lookups before the first LLM turn: entity codes and status values.
        for st in states:
            q_text = st.q_text
            calls = [("resolve_entity", v) for v in toolbox.auto_entity_mentions(q_text)]
            calls += [("distinct_values", c) for c in toolbox.status_columns()]
            st.log["auto_lookups"] = _run_lookups(st, toolbox, calls)
            # Evidence collection is mandatory and independent of the model's choice
            # to call a lookup. Missing attributes cannot be replaced by arbitrary metrics.
            capability = toolbox.standard.capability(q_text, rulebook_text)
            st.log["question_capabilities"] = capability
            st.observations.append({"tool": "check_question_capabilities", "arg": q_text, "result": capability})
            if capability["unsupported"]:
                # Column-name heuristics are evidence to inspect, not proof that
                # a concept cannot be derived from another table or README.
                st.log["capability_advisory"] = capability["missing"]
            required_columns = sorted({col for item in capability["requirements"] for col in item["columns"]})
            if required_columns:
                st.log["required_attribute_lookups"] = _run_lookups(st, toolbox, [("distinct_values", col) for col in required_columns])
            if rule_index is not None:
                # Core conventions must remain with the question if the duplicate
                # full system rulebook is compacted to meet the context budget.
                ids = sorted(set(rule_index.question_rule_ids(q_text, exclude=other_industries)) | rule_index.core_ids())
                st.rules_text = rule_index.render(ids)
                st.log["rulebook_rules"] = st.rules_text

        for turn_idx in range(1, max_turns + 1):
            active = [s for s in states if s.final_pred is None]
            if not active:
                break
            msgs_batch = [_build_messages(s, system_prompt, schema_profile) for s in active]
            raws = llm_engine.generate_structured_batch(msgs_batch, turn_schema, max_tokens=3072 if tool_mode == "atomic" else 4096)
            budgets = getattr(llm_engine, "last_prompt_metadata", [])
            for active_index, (st, msgs, raw) in enumerate(zip(active, msgs_batch, raws)):
                turn_log: Dict[str, Any] = {
                    "turn": turn_idx,
                    "retry": st.retries,
                    # system prompt is logged once at the top level; keep every other message verbatim
                    "messages": msgs[1:],
                    "raw_output": raw,
                }
                st.log["turns"].append(turn_log)
                if active_index < len(budgets):
                    turn_log["prompt_budget"] = budgets[active_index]
                if raw is None and llm_engine.backend == "dry_run":
                    st.finish(make_abstain(st.qid), "abstain_dry_run")
                    continue
                if tool_mode == "atomic":
                    _advance_atomic(st, raw, turn_log, db, toolbox, max_retries)
                else:
                    _advance_result(st, raw, turn_log, db, toolbox, max_retries, rulebook_text)

        # One final semantic check per answered question. If rejected, give the
        # planner one retry budget to repair the answer; lookup-only turns remain
        # available within the bounded repair window.
        judge_rejected = _judge_answer_intent(states, llm_engine)
        if judge_rejected:
            judge_max_turns = ANSWER_JUDGE_MAX_RETRIES + 3
            for repair_idx in range(1, judge_max_turns + 1):
                repair_active = [s for s in judge_rejected if s.final_pred is None]
                if not repair_active:
                    break
                repair_messages = [_build_messages(s, system_prompt, schema_profile) for s in repair_active]
                repair_raws = llm_engine.generate_structured_batch(
                    repair_messages, turn_schema, max_tokens=3072 if tool_mode == "atomic" else 4096
                )
                repair_budgets = getattr(llm_engine, "last_prompt_metadata", [])
                for repair_index, (st, msgs, raw) in enumerate(zip(repair_active, repair_messages, repair_raws)):
                    turn_log: Dict[str, Any] = {
                        "turn": max_turns + repair_idx,
                        "retry": st.retries,
                        "max_retries": ANSWER_JUDGE_MAX_RETRIES,
                        "trigger": "answer_judge_repair",
                        "messages": msgs[1:],
                        "raw_output": raw,
                    }
                    st.log["turns"].append(turn_log)
                    if repair_index < len(repair_budgets):
                        turn_log["prompt_budget"] = repair_budgets[repair_index]
                    if raw is None and llm_engine.backend == "dry_run":
                        st.finish(make_abstain(st.qid), "abstain_dry_run")
                        continue
                    if tool_mode == "atomic":
                        _advance_atomic(st, raw, turn_log, db, toolbox, ANSWER_JUDGE_MAX_RETRIES)
                    else:
                        _advance_result(st, raw, turn_log, db, toolbox, ANSWER_JUDGE_MAX_RETRIES, rulebook_text)

        for st in states:
            if st.final_pred is None:
                st.finish(make_abstain(st.qid), "abstain_turn_budget")
            st.log["observations"] = st.observations
            st.log["final_answer"] = st.final_pred
            st.log["elapsed_sec"] = round(time.perf_counter() - st.t0, 4)
            append_submission_line(submission_fh, st.final_pred)
            write_question_log(logs_dir, st.qid, st.log)


def _written_ids(submission_path: Path) -> set:
    ids = set()
    with submission_path.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                continue
    return ids


def run_pipeline(
    data_dir: Path,
    result_dir: Path,
    config_path: Optional[Path] = None,
    limit_questions: Optional[int] = None,
    question_ids: Optional[Sequence[str]] = None,
    llm_engine: Optional[Any] = None,
) -> Path:
    """Run the structured data agent against each business's ingested tables."""
    cfg: Dict[str, Any] = {}
    if config_path and config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    model_path = os.environ.get("DATAMATE_MODEL_PATH") or cfg.get("model_path")
    lora_path = os.environ.get("DATAMATE_LORA_PATH") or cfg.get("lora_path")
    declared_params = int(cfg.get("declared_params", 14_770_000_000))
    override_profile = os.environ.get("DATAMATE_HW_PROFILE") or cfg.get("hardware_profile")
    seed = int(cfg.get("seed", 42))
    tool_mode = cfg.get("tool_mode", "data_agent")
    if tool_mode not in ("data_agent", "code_agent"):
        raise ValueError(f"Unsupported pipeline tool_mode: {tool_mode}")

    result_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = result_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    submission_path = result_dir / "submission.jsonl"

    questions_path = data_dir / "questions.jsonl"
    all_questions: List[Dict[str, Any]] = []
    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_questions.append(json.loads(line))

    if question_ids is not None:
        wanted = set(question_ids)
        all_questions = [q for q in all_questions if q["id"] in wanted]
    if limit_questions is not None:
        all_questions = all_questions[:limit_questions]

    # Group questions by business_id in deterministic order
    by_business: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in all_questions:
        by_business[q["business_id"]].append(q)

    if llm_engine is None:  # tests / replay inject their own engine
        llm_engine = LocalLLMEngine(
            model_path=model_path,
            lora_path=lora_path,
            declared_params=declared_params,
            override_profile=override_profile,
            seed=seed,
        )
    print(
        f"[DataMate] Hardware Profile: {llm_engine.hw.profile_name} "
        f"(GPUs={llm_engine.hw.gpu_count}, VRAM={llm_engine.hw.vram_gb_per_gpu:.1f}GB, "
        f"batch={llm_engine.hw.max_num_seqs}, backend={llm_engine.backend})"
    )

    with submission_path.open("w", encoding="utf-8") as sub_fh:
        for biz_id in sorted(by_business.keys()):
            biz_qs = sorted(by_business[biz_id], key=lambda x: x["id"])
            biz_dir = data_dir / "data" / biz_id
            if not biz_dir.exists():
                for q_rec in biz_qs:
                    pred = make_abstain(q_rec["id"])
                    append_submission_line(sub_fh, pred)
                    write_question_log(
                        logs_dir,
                        q_rec["id"],
                        {"id": q_rec["id"], "final_answer": pred, "elapsed_sec": 0.0, "status": "missing_biz_dir"},
                    )
                continue

            t_ing = time.perf_counter()
            db: Optional[BusinessDatabase] = None
            stage = "ingest"
            try:
                db = ingest_business(biz_dir)
                ing_sec = time.perf_counter() - t_ing
                print(
                    f"[DataMate] Ingested {biz_id} ({len(db.tables)} tables) in {ing_sec:.2f}s "
                    f"for {len(biz_qs)} questions."
                )
                stage = "agent"
                processor = process_data_agent_questions if tool_mode == "data_agent" else process_code_agent_questions
                processor(
                    db=db,
                    questions=biz_qs,
                    llm_engine=llm_engine,
                    submission_fh=sub_fh,
                    logs_dir=logs_dir,
                    data_dir=data_dir,
                    config=cfg,
                )
            except Exception as e:
                # One broken business must not stop the run: abstain on its unanswered questions and go on.
                print(f"[DataMate] ERROR on {biz_id}: {type(e).__name__}: {e}")
                written = _written_ids(submission_path)
                for q_rec in biz_qs:
                    if q_rec["id"] in written:
                        continue
                    pred = make_abstain(q_rec["id"])
                    append_submission_line(sub_fh, pred)
                    write_question_log(
                        logs_dir,
                        q_rec["id"],
                        {"id": q_rec["id"], "business_id":biz_id, "question":q_rec.get("question"),
                         "tool_mode":tool_mode, "final_answer": pred, "status": "abstain_business_error",
                         "stage":stage, "error": repr(e), "traceback":traceback.format_exc()},
                    )
            finally:
                if db is not None:
                    db.close()

    return submission_path


def main() -> None:
    parser = argparse.ArgumentParser(description="DataMate Offline Agent Entrypoint")
    parser.add_argument("--data-dir", type=Path, default=Path("/data"), help="Input dataset split directory")
    parser.add_argument("--result-dir", type=Path, default=Path("/result"), help="Output result directory")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml",
        help="Path to YAML configuration file",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of questions")
    args = parser.parse_args()

    run_pipeline(
        data_dir=args.data_dir,
        result_dir=args.result_dir,
        config_path=args.config,
        limit_questions=args.limit,
    )


if __name__ == "__main__":
    main()

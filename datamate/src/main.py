from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.answer import (
    format_sql_result,
    make_abstain,
    make_unanswerable,
)
from src.ingest import BusinessDatabase, ingest_business
from src.llm import LocalLLMEngine
from src.logging_utils import append_submission_line, write_question_log
from src.planner import (
    AgentTurn,
    build_business_system_prompt,
    build_feedback_user_prompt,
    build_question_user_prompt,
    parse_agent_turn,
)
from src.query_tool import RunOutcome, run_steps
from src.rulebook_index import RulebookIndex, business_profile_text
from src.rules import load_rulebook_text
from src.schema import BusinessSchemaProfile, build_schema_profile, strip_accents
from src.temporal import SolarLunarCalendar
from src.tools import ToolBox, extract_time_phrases

class _PctQuestion:
    """Does the question ask for a percentage? Matched accent-insensitively; a bare '%' inside a product
    name ("Otrivin 0,1% xịt mũi") does not count."""

    _RE = re.compile(
        r"phan tram|\bt[iy] (le|trong)\b|(bao nhieu|bnhiu|bnh|bn|may|nhieu|nhiu)\s*%|%\s*(\?|$|doanh|tong|so\b|cua)"
    )

    def search(self, q_text: str) -> bool:
        return bool(self._RE.search(re.sub(r"\s+", " ", strip_accents(q_text or "")).strip()))


_PCT_QUESTION_RE = _PctQuestion()
_QTY_QUESTION_RE = re.compile(
    r"\b(bán\s+được\s+mấy|bán\s+bao\s+nhiêu|mấy\s+(?:ly|đĩa|tô|chai|lon|cái|chiếc|kg|gói|hộp|viên|vỉ|lọ|tuýp|bao|thùng|tấm|m2|cuộn|cây|bộ|suất|phần)|tổng\s+số\s+lượng\s+bán)\b",
    re.IGNORECASE,
)
_MONEY_WORD_RE = re.compile(r"\b(doanh\s+thu|thành\s+tiền|tổng\s+tiền|tiền\s+hàng|đồng|vnd|giá)\b", re.IGNORECASE)
_MONEY_COL_RE = re.compile(r"(thanh_tien|doanh_thu|tong_tien|tien_hang|tong_cong)")
_MISSING_VALUE_RE = re.compile(r"giá trị '([^']+)' KHÔNG có")

# Rows of each tool result shown to the LLM; later steps still read the full result (as a CTE).
OBS_PREVIEW_ROWS = 10


def _align_answer_type(turn: AgentTurn, q_text: str) -> None:
    """Align number vs percent answer_type deterministically from question text."""
    has_pct = bool(_PCT_QUESTION_RE.search(q_text or ""))
    if has_pct and turn.answer_type == "number":
        turn.answer_type = "percent"
    elif not has_pct and turn.answer_type == "percent":
        turn.answer_type = "number"


_STATUS_REF_RE = re.compile(r"trang_thai|tinh_trang|status|xu_ly")
_HEADER_TOTAL_RE = re.compile(r"(^|\.)(tong|tongtien)|tong_bill|sau_giam|khach_tra|can_tra|phai_tra")
_LINE_AMOUNT_RE = re.compile(r"thanh_tien|tien_ban|amount|(^|_)t_tien$")
_ITEM_COL_RE = re.compile(r"^(ma_hang|ma_sp|ma_san_pham|ma_hh|sku|ma_sku|id_sp|ma_mon|ten_hang|ten_sp|ten_san_pham|san_pham|mat_hang|product)$")
_PAY_COL_RE = re.compile(r"phuong_thuc|hinh_thuc|pttt|thanh_toan")
_DEBT_Q_RE = re.compile(r"\b(con|dang|cong|tong|khach) no\b|\bno (cua hang|shop|tiem|bao nhieu)\b")
_DEBT_FLOW_RE = re.compile(r"\b(tra|thu) no\b|\bno them\b")
_MONEY_REF_RE = re.compile(r"thanh_tien|tien_ban|amount|tong|doanh_thu|tien_hang")


def _q_ascii(q_text: str) -> str:
    return re.sub(r"\s+", " ", strip_accents(q_text))


def _semantic_issues(turn: AgentTurn, q_text: str, db: BusinessDatabase) -> List[str]:
    """Deterministic rulebook guards on the tool arguments (no SQL involved). Each issue is sent back
    to the agent; if it cannot fix it within the retry budget the question is abstained (0, not -1)."""
    issues: List[str] = []
    qa = _q_ascii(q_text)
    queries = [st for st in turn.steps if st.tool == "query"]
    metrics = [m for st in queries for m in st.metrics]
    filter_cols = [f.column for st in queries for f in st.filters]

    if turn.answer_type == "number" and not _PCT_QUESTION_RE.search(q_text):
        if any(st.tool == "compute" and st.op in ("pct", "pct_change") for st in turn.steps):
            issues.append(
                "Câu hỏi hỏi SỐ LƯỢNG / SỐ ĐƠN (không hỏi tỉ lệ %), nhưng có compute pct/pct_change. Hãy tính con số thực tế."
            )
    if turn.answer_type == "percent" and not any(st.tool == "compute" for st in turn.steps):
        issues.append("answer_type='percent' cần step compute (pct = a*100/b hoặc pct_change) để ra số phần trăm.")
    if _QTY_QUESTION_RE.search(q_text) and not _MONEY_WORD_RE.search(q_text):
        if any(m.agg == "sum" and m.column and _MONEY_COL_RE.search(m.column) for m in metrics):
            issues.append(
                "Câu hỏi hỏi SỐ LƯỢNG mặt hàng bán được (mấy ly/cái/kg/...), nhưng metric đang sum cột TIỀN. "
                "Hãy sum cột số lượng và filter đúng mặt hàng."
            )

    # §1 revenue = sum of LINE amounts (not the order total after order-level discount / with shipping)
    is_revenue_q = bool(re.search(r"doanh thu|dthu|tien hang|tien ban|ban (duoc|dc)? ?(tong cong )?(bao nhieu|bnhiu|bn|nhieu) tien|thu (duoc|ve)", qa))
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

    if re.search(r"\bdon (co |dat )?(doanh thu|dthu|gia tri|tong tien)\b", qa):
        if any(
            f.op in (">", ">=", "<", "<=", "between") and _MONEY_REF_RE.search(f.column)
            for st in queries
            for f in st.filters
        ):
            issues.append(
                "Ngưỡng doanh thu của ĐƠN: không lọc từng dòng. q1 group_by mã đơn + metric sum thành tiền + `having` ngưỡng; "
                "q2 source='q1' metric count."
            )

    if re.search(r"ban chay|chay nhat|chay hang|ban nhieu nhat|hot nhat|ban (duoc|dc) nhieu nhat", qa):
        money_metrics = {m.name for m in metrics if m.column and _MONEY_REF_RE.search(m.column)}
        if any(o.key in money_metrics for st in queries for o in st.order_by):
            issues.append("Bán chạy (§3) xếp theo SỐ LƯỢNG quy về đơn vị cơ bản, không theo tiền.")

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

    sells = re.search(r"doanh thu|dthu|tien hang|\bban (duoc|dc|ra)\b|bao nhieu don|may don|so don", qa)
    exempt = re.search(r"gia ban|\bhuy\b|tra hang|nhap|ton kho|no\b", qa)
    has_status_col = any(_STATUS_REF_RE.search(c) for m in db.tables.values() for c in m.column_types)
    if sells and not exempt and has_status_col and queries:
        if not any(_STATUS_REF_RE.search(c) for c in filter_cols):
            issues.append(
                "Thiếu lọc đơn hợp lệ (§1): thêm filter cột trạng thái của đơn `not_contains_any` ['hủy', 'trả'] "
                "(xem distinct_values trong OBSERVATIONS)."
            )
    return issues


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
    if cod_cols and not any(
        _PAY_COL_RE.search(f.column) and f.op in ("not_in", "!=", "not_contains_any") for f in filters
    ):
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

    def finish(self, pred: Dict[str, Any], status: str) -> None:
        self.final_pred = pred
        self.log["status"] = status


def _build_messages(
    st: _QuestionState,
    system_prompt: str,
    schema_profile: BusinessSchemaProfile,
    cal: Optional[SolarLunarCalendar],
) -> List[Dict[str, str]]:
    """Bounded context: system + (question + all lookup observations) [+ last failed turn + error log]."""
    msgs = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": build_question_user_prompt(st.q_rec, schema_profile, cal, st.observations, st.rules_text),
        },
    ]
    if st.feedback:
        msgs += [
            {"role": "assistant", "content": st.last_raw or "{}"},
            {"role": "user", "content": st.feedback},
        ]
    return msgs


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


def _fail(st: _QuestionState, errors: List[str], raw: Optional[str], outcome: Optional[RunOutcome], max_retries: int) -> bool:
    """Register a failed attempt. Returns True if the question is finished (retries exhausted)."""
    st.retries += 1
    if st.retries > max_retries:
        st.finish(make_abstain(st.qid), "abstain_after_retries")
        return True
    previews = [r.to_log(OBS_PREVIEW_ROWS) for r in outcome.results.values()] if outcome else []
    st.last_raw = raw
    st.feedback = build_feedback_user_prompt(errors, previews, st.retries, max_retries)
    return False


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
    q_text = st.q_rec.get("question") or ""
    turn = parse_agent_turn(raw)
    if turn is None:
        turn_log["errors"] = ["Output không phải JSON AgentTurn hợp lệ."]
        _fail(st, turn_log["errors"], raw, None, max_retries)
        return
    _align_answer_type(turn, q_text)
    turn_log["parsed"] = turn.model_dump()

    new_obs = _run_lookups(st, toolbox, [(c.tool, c.arg) for c in turn.lookups])
    turn_log["lookup_observations"] = new_obs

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

    outcome = run_steps(db, turn.steps, turn.answer_source, timeout_seconds=sql_timeout)
    turn_log["steps"] = [r.to_log(20) for r in outcome.results.values()]
    errors = list(outcome.errors) + _semantic_issues(turn, q_text, db)

    if not errors:
        pred = format_sql_result(
            question_id=st.qid,
            answer_type=turn.answer_type,
            columns=outcome.columns,
            rows=outcome.rows,
            month_only_date=turn.month_only_date,
        )
        turn_log["formatted"] = pred
        if pred.get("type") == "abstain":
            errors.append(
                f"Nguồn đáp án {turn.answer_source or 'step cuối'} ra {len(outcome.rows)} dòng / NULL, "
                f"không khớp answer_type='{turn.answer_type}' (vô hướng cần đúng 1 dòng 1 giá trị khác NULL)."
            )
        elif pred.get("type") in ("number", "percent") and pred.get("answer") == 0:
            if st.zero_seen:
                st.finish(make_abstain(st.qid), "abstain_zero_after_retry")
                return
            st.zero_seen = True
            errors.append("Kết quả = 0: có thể không có dòng nào khớp filter. Kiểm tra lại giá trị lọc, kỳ và join.")
        else:
            st.finish(pred, "answered")
            return

    turn_log["errors"] = errors
    # Re-resolve literal values the checker rejected so the retry sees the right codes
    missing = [m.group(1) for e in errors for m in _MISSING_VALUE_RE.finditer(e)]
    turn_log["auto_lookups"] = _run_lookups(st, toolbox, [("resolve_entity", v) for v in missing[:3]])
    _fail(st, errors, raw, outcome, max_retries)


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
    max_retries: int = 3,
    rule_index: Optional[RulebookIndex] = None,
    rulebook_mode: str = "full_retrieve",
) -> None:
    """ReAct tool-calling agent over one business: every turn of every active question in the
    mini-batch is generated in one vLLM batch (shared prefix cache). The LLM only emits tool
    arguments; SQL is compiled and executed by `src.query_tool`.

    rulebook_mode: 'full' = whole rulebook in the system prompt (the SFT prompt format);
    'full_retrieve' = same system prompt + the rules retrieved for each question in its user prompt;
    'retrieve' = system prompt keeps only core + this shop's industry rules (~1.5k tokens instead of ~6k),
    the question's rules go in the user prompt."""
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
    system_prompt = build_business_system_prompt(sys_rules, schema_profile)
    toolbox = ToolBox(db, schema_profile, cal, rules=rule_index)
    batch_size = max(1, llm_engine.hw.max_num_seqs)
    # lookup turn + first answer + retries, plus one spare lookup-only turn
    max_turns = max_retries + 3

    for start_idx in range(0, len(questions), batch_size):
        batch_qs = questions[start_idx : start_idx + batch_size]
        states = [
            _QuestionState(
                q_rec=q,
                t0=time.perf_counter(),
                log={
                    "id": q["id"],
                    "business_id": db.business_id,
                    "question": q.get("question"),
                    "as_of_date": q.get("as_of_date"),
                    "hardware_profile": llm_engine.hw.profile_name,
                    "llm_backend": llm_engine.backend,
                    "max_retries": max_retries,
                    "system_prompt": system_prompt,
                    "turns": [],
                },
            )
            for q in batch_qs
        ]

        # Deterministic lookups before the first LLM turn: time windows, entity codes, status values
        for st in states:
            q_text = st.q_rec.get("question") or ""
            calls = [("resolve_time", ph) for ph in extract_time_phrases(q_text)]
            calls += [("resolve_entity", v) for v in toolbox.auto_entity_mentions(q_text)]
            calls += [("distinct_values", c) for c in toolbox.status_columns()]
            st.log["auto_lookups"] = _run_lookups(st, toolbox, calls)
            if rule_index is not None and rulebook_mode != "full":
                skip = (in_system - rule_index.output_rule_ids(q_text)) | other_industries
                ids = rule_index.question_rule_ids(q_text, exclude=skip)
                st.rules_text = rule_index.render(ids)
                st.log["rulebook_rules"] = st.rules_text

        for turn_idx in range(1, max_turns + 1):
            active = [s for s in states if s.final_pred is None]
            if not active:
                break
            msgs_batch = [_build_messages(s, system_prompt, schema_profile, cal) for s in active]
            raws = llm_engine.generate_structured_batch(msgs_batch, AgentTurn, max_tokens=1024)
            for st, msgs, raw in zip(active, msgs_batch, raws):
                turn_log: Dict[str, Any] = {
                    "turn": turn_idx,
                    "retry": st.retries,
                    # system prompt is logged once at the top level; keep every other message verbatim
                    "messages": msgs[1:],
                    "raw_output": raw,
                }
                st.log["turns"].append(turn_log)
                if raw is None and llm_engine.backend == "dry_run":
                    st.finish(make_abstain(st.qid), "abstain_dry_run")
                    continue
                _advance(st, raw, turn_log, db, toolbox, sql_timeout, max_retries)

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
) -> Path:
    """Main end-to-end offline inference pipeline:
    1. Load config, rulebook.md, calendar.csv, and questions.jsonl from data_dir.
    2. Group questions by business_id (preserving deterministic sorted order).
    3. For each business_id: ingest once into in-memory DuckDB, profile schema once, run questions, close DB.
    4. Flush every prediction line to result_dir/submission.jsonl and write per-question logs to result_dir/logs/.
    """
    cfg: Dict[str, Any] = {}
    if config_path and config_path.exists():
        with config_path.open("r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}

    model_path = os.environ.get("DATAMATE_MODEL_PATH") or cfg.get("model_path")
    lora_path = os.environ.get("DATAMATE_LORA_PATH") or cfg.get("lora_path")
    declared_params = int(cfg.get("declared_params", 14_770_000_000))
    override_profile = os.environ.get("DATAMATE_HW_PROFILE") or cfg.get("hardware_profile")
    seed = int(cfg.get("seed", 42))
    sql_timeout = float(cfg.get("sql_timeout_seconds", 10.0))
    max_retries = int(cfg.get("max_retries", 3))
    rulebook_mode = str(os.environ.get("DATAMATE_RULEBOOK_MODE") or cfg.get("rulebook_mode", "full_retrieve"))

    result_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = result_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    submission_path = result_dir / "submission.jsonl"

    rulebook_text = load_rulebook_text(data_dir / "rulebook.md")
    rule_index = RulebookIndex(rulebook_text) if rulebook_text else None
    cal_path = data_dir / "calendar.csv"
    cal = SolarLunarCalendar(cal_path) if cal_path.exists() else None

    questions_path = data_dir / "questions.jsonl"
    all_questions: List[Dict[str, Any]] = []
    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_questions.append(json.loads(line))

    if limit_questions is not None:
        all_questions = all_questions[:limit_questions]

    # Group questions by business_id in deterministic order
    by_business: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in all_questions:
        by_business[q["business_id"]].append(q)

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
            try:
                db = ingest_business(biz_dir)
                schema_profile = build_schema_profile(db)
                ing_sec = time.perf_counter() - t_ing
                print(
                    f"[DataMate] Ingested {biz_id} ({len(db.tables)} tables, "
                    f"{len(schema_profile.value_entries)} entity values) in {ing_sec:.2f}s "
                    f"for {len(biz_qs)} questions."
                )
                process_business_questions(
                    db=db,
                    schema_profile=schema_profile,
                    rulebook_text=rulebook_text,
                    cal=cal,
                    questions=biz_qs,
                    llm_engine=llm_engine,
                    submission_fh=sub_fh,
                    logs_dir=logs_dir,
                    sql_timeout=sql_timeout,
                    max_retries=max_retries,
                    rule_index=rule_index,
                    rulebook_mode=rulebook_mode,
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
                        {"id": q_rec["id"], "final_answer": pred, "status": "abstain_business_error", "error": repr(e)},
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

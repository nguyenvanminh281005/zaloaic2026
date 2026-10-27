from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from src.answer import (
    format_sql_result,
    make_abstain,
    make_unanswerable,
)
from src.executor import ExecutionResult, execute_sql_safely
from src.ingest import BusinessDatabase, ingest_business
from src.llm import LocalLLMEngine
from src.logging_utils import append_submission_line, write_question_log
from src.plan_check import check_query_plan, unmatched_literals
from src.planner import (
    QueryPlan,
    ToolPlan,
    build_business_system_prompt,
    build_observation_user_prompt,
    build_question_user_prompt,
    build_repair_user_prompt,
    parse_query_plan_json,
    parse_tool_plan_json,
)
from src.rules import load_rulebook_text
from src.schema import BusinessSchemaProfile, build_schema_profile
from src.temporal import SolarLunarCalendar
from src.tools import ToolBox

_PCT_QUESTION_RE = re.compile(r"(%|phần\s+trăm|tỉ\s+lệ|tỷ\s+lệ|tỉ\s+trọng|tỷ\s+trọng)", re.IGNORECASE)
_QTY_QUESTION_RE = re.compile(
    r"\b(bán\s+được\s+mấy|bán\s+bao\s+nhiêu|mấy\s+(?:ly|đĩa|tô|chai|lon|cái|chiếc|kg|gói|hộp|viên|vỉ|lọ|tuýp|bao|thùng|tấm|m2|cuộn|cây|bộ|suất|phần)|tổng\s+số\s+lượng\s+bán)\b",
    re.IGNORECASE,
)
_MONEY_WORD_RE = re.compile(r"\b(doanh\s+thu|thành\s+tiền|tổng\s+tiền|tiền\s+hàng|đồng|vnd|giá)\b", re.IGNORECASE)
_SQL_SUM_MONEY_RE = re.compile(
    r"SUM\s*\(\s*(?:\w+\.)?\"?(?:thanh_tien|doanh_thu|tong_tien|tien_hang|tong_cong)\"?\s*\)",
    re.IGNORECASE,
)


def _align_plan_answer_type(plan: QueryPlan, q_text: str) -> None:
    """Align number vs percent answer_type deterministically from question text."""
    has_pct = bool(_PCT_QUESTION_RE.search(q_text or ""))
    if has_pct and plan.answer_type == "number":
        plan.answer_type = "percent"
    elif not has_pct and plan.answer_type == "percent":
        plan.answer_type = "number"


def _run_tool_plan(
    toolbox: ToolBox,
    tool_plan: Optional[ToolPlan],
    as_of_date: str,
) -> List[Dict[str, Any]]:
    """Execute the planner's tool calls (deduplicated) plus a join_path for each consecutive pair of
    tables_needed the planner forgot to ask about."""
    if tool_plan is None:
        return []
    calls = [(c.tool, c.arg.strip()) for c in tool_plan.tool_calls]
    asked_joins = {frozenset(a.replace(" ", "").split(",")) for t, a in calls if t == "join_path"}
    tables = [t for t in tool_plan.tables_needed if t in toolbox.db.tables]
    for a, b in zip(tables, tables[1:]):
        if frozenset((a, b)) not in asked_joins:
            calls.append(("join_path", f"{a},{b}"))

    observations: List[Dict[str, Any]] = []
    seen = set()
    for tool, arg in calls:
        if (tool, arg) in seen:
            continue
        seen.add((tool, arg))
        observations.append({"tool": tool, "arg": arg, "result": toolbox.call(tool, arg, as_of_date)})
    return observations


def _strip_coalesce_sum(sql: str) -> str:
    return re.sub(
        r"\bCOALESCE\s*\(\s*(SUM\s*\([^)]+\))\s*,\s*0(?:\.0+)?\s*\)",
        r"\1",
        sql,
        flags=re.IGNORECASE,
    )


def _exec_log(exec_res: ExecutionResult) -> Dict[str, Any]:
    return {
        "success": exec_res.success,
        "sql": exec_res.sql,
        "columns": exec_res.columns,
        "rows": [list(r) for r in exec_res.rows[:20]],
        "error": exec_res.error,
        "elapsed_ms": round(exec_res.elapsed_ms, 2),
    }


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
) -> None:
    """Process all questions belonging to a single business_id using the in-memory DuckDB instance
    and batched LLM generation with shared prefix caching.
    """
    system_prompt = build_business_system_prompt(rulebook_text, schema_profile)
    toolbox = ToolBox(db, schema_profile, cal)
    batch_size = max(1, llm_engine.hw.max_num_seqs)

    for start_idx in range(0, len(questions), batch_size):
        batch_qs = questions[start_idx : start_idx + batch_size]

        # ReAct Step 1 — machine plan: ToolPlan (template, answer_type, tables, tool_calls)
        base_msgs_batch: List[List[Dict[str, str]]] = []
        for q_rec in batch_qs:
            user_prompt = build_question_user_prompt(q_rec, schema_profile, cal)
            base_msgs_batch.append(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
            )
        raw_tool_plans = llm_engine.generate_structured_batch(base_msgs_batch, ToolPlan, max_tokens=384)

        # Execute tool calls deterministically, then ReAct Step 2 — QueryPlan from observations
        t_q0s: List[float] = []
        tool_states: List[Dict[str, Any]] = []
        messages_batch: List[List[Dict[str, str]]] = []
        for q_rec, base_msgs, raw_tp in zip(batch_qs, base_msgs_batch, raw_tool_plans):
            t_q0s.append(time.perf_counter())
            tool_plan = parse_tool_plan_json(raw_tp)
            observations = _run_tool_plan(toolbox, tool_plan, q_rec.get("as_of_date") or "")
            tool_states.append({"raw": raw_tp, "plan": tool_plan, "observations": observations})
            messages_batch.append(
                base_msgs
                + [
                    {"role": "assistant", "content": raw_tp or "{}"},
                    {"role": "user", "content": build_observation_user_prompt(observations)},
                ]
            )
        raw_plans = llm_engine.generate_structured_batch(messages_batch, QueryPlan, max_tokens=768)

        # Validate plans, run SQL, and collect all ReAct repair requests for batching
        batch_states: List[Dict[str, Any]] = []
        repair_indices: List[int] = []
        repair_msgs_batch: List[List[Dict[str, str]]] = []

        for q_idx, (q_rec, raw_plan_str) in enumerate(zip(batch_qs, raw_plans)):
            t_q0 = t_q0s[q_idx]
            qid = q_rec["id"]
            plan = parse_query_plan_json(raw_plan_str)
            ts = tool_states[q_idx]

            log_data: Dict[str, Any] = {
                "id": qid,
                "business_id": db.business_id,
                "question": q_rec.get("question"),
                "as_of_date": q_rec.get("as_of_date"),
                "hardware_profile": llm_engine.hw.profile_name,
                "llm_backend": llm_engine.backend,
                "tool_plan": ts["plan"].model_dump() if ts["plan"] is not None else None,
                "raw_tool_plan": ts["raw"] if ts["plan"] is None else None,
                "tool_observations": ts["observations"],
                "raw_plan": raw_plan_str,
            }

            state: Dict[str, Any] = {
                "q_rec": q_rec,
                "qid": qid,
                "t_q0": t_q0,
                "plan": plan,
                "log_data": log_data,
                "final_pred": None,
                "exec_res": None,
                "needs_react_retry": False,
            }

            if plan is None:
                state["final_pred"] = make_abstain(qid)
                log_data["status"] = "abstain_no_plan"
                batch_states.append(state)
                continue

            log_data["parsed_plan"] = plan.model_dump()
            log_data["raw_plan"] = None  # parsed_plan already holds the full machine plan

            if plan.decision == "abstain" or plan.answer_type == "abstain" or plan.confidence == "low":
                state["final_pred"] = make_abstain(qid)
                log_data["status"] = "abstain_by_planner"
                batch_states.append(state)
                continue

            if plan.decision == "unanswerable" or plan.answer_type == "unanswerable":
                if plan.confidence == "high":
                    state["final_pred"] = make_unanswerable(qid, plan.unanswerable_reason)
                    log_data["status"] = "unanswerable_high_conf"
                else:
                    state["final_pred"] = make_abstain(qid)
                    log_data["status"] = "abstain_uncertain_unanswerable"
                batch_states.append(state)
                continue

            if not plan.sql_query:
                state["final_pred"] = make_abstain(qid)
                log_data["status"] = "abstain_missing_sql"
                batch_states.append(state)
                continue

            q_text = q_rec.get("question") or ""
            _align_plan_answer_type(plan, q_text)

            plan_issues = check_query_plan(db, plan)
            log_data["plan_issues"] = plan_issues
            extra_obs: List[Dict[str, Any]] = []
            needs_react_retry = False
            empty_obs: Optional[str] = None
            exec_res: Optional[ExecutionResult] = None

            if plan_issues:
                # Do not run SQL that is known to be wrong; re-resolve the bad literals for the repair round
                needs_react_retry = True
                for lit in unmatched_literals(plan_issues)[:3]:
                    extra_obs.append(
                        {"tool": "resolve_entity", "arg": lit, "result": toolbox.call("resolve_entity", lit)}
                    )
            else:
                cleaned_sql = _strip_coalesce_sum(plan.sql_query)
                exec_res = execute_sql_safely(db.conn, cleaned_sql, timeout_seconds=sql_timeout)
                state["exec_res"] = exec_res
                log_data["initial_execution"] = _exec_log(exec_res)

                if not exec_res.success and exec_res.error:
                    needs_react_retry = True
                    for t in plan.tables_needed[:2]:
                        extra_obs.append({"tool": "describe_table", "arg": t, "result": toolbox.call("describe_table", t)})
                elif exec_res.success:
                    if (
                        plan.answer_type == "number"
                        and not _PCT_QUESTION_RE.search(q_text)
                        and re.search(r"\*\s*100(?:\.0+)?\s*/", cleaned_sql)
                    ):
                        needs_react_retry = True
                        empty_obs = (
                            "Câu hỏi hỏi SỐ LƯỢNG / SỐ ĐƠN (không hỏi tỉ lệ %), nhưng SQL lại tính phần trăm "
                            "(* 100.0 / ...). Hãy sửa SQL để đếm/tính con số thực tế (COUNT hoặc SUM)!"
                        )
                    elif (
                        _QTY_QUESTION_RE.search(q_text)
                        and not _MONEY_WORD_RE.search(q_text)
                        and _SQL_SUM_MONEY_RE.search(cleaned_sql)
                    ):
                        needs_react_retry = True
                        empty_obs = (
                            "Câu hỏi hỏi SỐ LƯỢNG mặt hàng bán được (mấy ly/cái/kg/đĩa/...), nhưng SQL lại cộng cột TIỀN "
                            "(thanh_tien/doanh_thu). Hãy đổi sang SUM(cột số lượng) và lọc đúng mặt hàng trong WHERE!"
                        )
                    elif len(exec_res.rows) == 0:
                        needs_react_retry = True
                        empty_obs = "Truy vấn trả về 0 dòng (0 rows)."
                    elif len(exec_res.rows) == 1 and len(exec_res.rows[0]) >= 1:
                        val0 = exec_res.rows[0][0]
                        if val0 is None:
                            needs_react_retry = True
                            empty_obs = f"Truy vấn trả về giá trị NULL (0 dòng thoả mãn điều kiện WHERE): columns={exec_res.columns}"
                        elif val0 == 0 and plan.answer_type in ("number", "percent"):
                            needs_react_retry = True
                            empty_obs = f"Truy vấn trả về 0 (có thể không có dòng nào khớp điều kiện WHERE): columns={exec_res.columns}"

            state["needs_react_retry"] = needs_react_retry
            if needs_react_retry:
                repair_prompt = build_repair_user_prompt(
                    plan,
                    sql_error=exec_res.error if exec_res is not None and not exec_res.success else None,
                    empty_or_null_observation=empty_obs,
                    plan_issues=plan_issues,
                    extra_observations=extra_obs,
                )
                if extra_obs:
                    log_data["repair_observations"] = extra_obs
                repair_msgs = messages_batch[q_idx] + [
                    {"role": "assistant", "content": raw_plan_str or ""},
                    {"role": "user", "content": repair_prompt},
                ]
                repair_indices.append(q_idx)
                repair_msgs_batch.append(repair_msgs)

            batch_states.append(state)

        # Batched ReAct Step 3: run all repair requests in one single vLLM batch!
        if repair_msgs_batch:
            repair_raw_list = llm_engine.generate_structured_batch(
                repair_msgs_batch, QueryPlan, max_tokens=768
            )
            for r_idx, raw_rep in zip(repair_indices, repair_raw_list):
                st = batch_states[r_idx]
                log_data = st["log_data"]
                qid = st["qid"]
                repaired_plan = parse_query_plan_json(raw_rep)
                if repaired_plan is not None:
                    log_data["react_repaired_plan"] = repaired_plan.model_dump()
                    if (
                        repaired_plan.decision in ("abstain", "unanswerable")
                        or repaired_plan.answer_type in ("abstain", "unanswerable")
                    ):
                        st["final_pred"] = make_abstain(qid)
                        log_data["status"] = "abstain_after_react"
                    elif (
                        repaired_plan.decision == "answer"
                        and repaired_plan.sql_query
                        and repaired_plan.confidence != "low"
                    ):
                        _align_plan_answer_type(repaired_plan, st["q_rec"].get("question") or "")
                        st["plan"] = repaired_plan
                        log_data["repair_plan_issues"] = check_query_plan(db, repaired_plan)
                        exec_res = execute_sql_safely(
                            db.conn, _strip_coalesce_sum(repaired_plan.sql_query), timeout_seconds=sql_timeout
                        )
                        st["exec_res"] = exec_res
                        log_data["repair_execution"] = _exec_log(exec_res)

        # Finalize answers and flush logs in deterministic order
        for st in batch_states:
            qid = st["qid"]
            log_data = st["log_data"]
            t_q0 = st["t_q0"]
            if st["final_pred"] is not None:
                final_pred = st["final_pred"]
                log_data["final_answer"] = final_pred
                log_data["elapsed_sec"] = round(time.perf_counter() - t_q0, 4)
                append_submission_line(submission_fh, final_pred)
                write_question_log(logs_dir, qid, log_data)
                continue

            plan = st["plan"]
            exec_res = st["exec_res"]
            needs_react_retry = st["needs_react_retry"]

            if exec_res is None or not exec_res.success:
                final_pred = make_abstain(qid)
                log_data["final_answer"] = final_pred
                log_data["status"] = "abstain_sql_error"
                log_data["elapsed_sec"] = round(time.perf_counter() - t_q0, 4)
                append_submission_line(submission_fh, final_pred)
                write_question_log(logs_dir, qid, log_data)
                continue

            final_pred = format_sql_result(
                question_id=qid,
                answer_type=plan.answer_type,
                columns=exec_res.columns,
                rows=exec_res.rows,
                round_money_to_int=plan.round_money_to_int,
                month_only_date=plan.month_only_date,
            )

            # Conservative PA gate: if both Step 1 and Step 2 matched 0 rows (resulting in scalar 0),
            # abstain (0 pts) rather than risking -1 pt from an unmatched filter or truncated table.
            if needs_react_retry and final_pred.get("type") in ("number", "percent") and final_pred.get("answer") == 0:
                final_pred = make_abstain(qid)
                log_data["status"] = "abstain_zero_after_react"

            # Optional verification SQL cross-check if provided and primary succeeded
            if (
                final_pred.get("type") not in ("abstain", "unanswerable")
                and plan.verification_sql
                and plan.verification_sql.strip() != plan.sql_query.strip()
            ):
                ver_res = execute_sql_safely(
                    db.conn, plan.verification_sql, timeout_seconds=sql_timeout
                )
                if ver_res.success and len(ver_res.rows) > 0:
                    ver_pred = format_sql_result(
                        question_id=qid,
                        answer_type=plan.answer_type,
                        columns=ver_res.columns,
                        rows=ver_res.rows,
                        round_money_to_int=plan.round_money_to_int,
                        month_only_date=plan.month_only_date,
                    )
                    log_data["verification_answer"] = ver_pred
                    if (
                        ver_pred.get("type") == final_pred.get("type")
                        and ver_pred.get("answer") != final_pred.get("answer")
                    ):
                        final_pred = make_abstain(qid)
                        log_data["status"] = "abstain_verification_mismatch"

            log_data["final_answer"] = final_pred
            log_data.setdefault("status", "abstain_by_formatter" if final_pred.get("type") == "abstain" else "answered")
            log_data["elapsed_sec"] = round(time.perf_counter() - t_q0, 4)
            append_submission_line(submission_fh, final_pred)
            write_question_log(logs_dir, qid, log_data)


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

    result_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = result_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    submission_path = result_dir / "submission.jsonl"

    rulebook_text = load_rulebook_text(data_dir / "rulebook.md")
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

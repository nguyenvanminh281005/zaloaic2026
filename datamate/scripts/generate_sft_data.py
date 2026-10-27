from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from openai import OpenAI

from src.answer import format_sql_result, make_abstain, make_unanswerable
from src.evaluator import score_single_prediction
from src.executor import execute_sql_safely
from src.ingest import BusinessDatabase, ingest_business
from src.planner import (
    QueryPlan,
    build_business_system_prompt,
    build_question_user_prompt,
    parse_query_plan_json,
)
from src.rules import load_rulebook_text
from src.schema import BusinessSchemaProfile, build_schema_profile
from src.temporal import SolarLunarCalendar


def build_teacher_hint_prompt(
    original_plan: Optional[QueryPlan],
    sql_error: Optional[str],
    exec_rows: Optional[List[Any]],
    pred_record: Optional[Dict[str, Any]],
    ref_record: Dict[str, Any],
) -> str:
    """When the teacher's first SQL attempt does not match the ground-truth answer in answers.jsonl,
    provide the exact ground-truth type & answer (plus error/rows) so the teacher can fix its QueryPlan
    and SQL query to produce the exact ground-truth output!
    Note: The final saved SFT training trajectory only includes (system_prompt, user_prompt) -> verified_plan_json!
    """
    ref_type = ref_record.get("type")
    ref_ans = ref_record.get("answer")
    ref_alias = ref_record.get("alias")
    prev_sql = original_plan.sql_query if original_plan else None

    return f"""[PHẢN HỒI KIỂM ĐỊNH TRÊN DUCKDB & ĐÁP ÁN CHUẨN]
- Câu SQL trước đó của bạn:
```sql
{prev_sql}
```
- Lỗi SQL (nếu có): `{sql_error}`
- Kết quả chạy DuckDB (5 dòng đầu): `{exec_rows[:5] if exec_rows else []}`
- Kết quả chuẩn hoá từ câu SQL của bạn: `{pred_record}`
- **ĐÁP ÁN CHUẨN (`answers.jsonl`) CẦN ĐẠT ĐƯỢC:**
  - `type`: `"{ref_type}"`
  - `answer`: `{json.dumps(ref_ans, ensure_ascii=False)}`
  - `alias`: `{json.dumps(ref_alias, ensure_ascii=False)}`

Hãy viết lại JSON `QueryPlan` (đặc biệt là `reasoning` và `sql_query`) sao cho khi chạy `sql_query` trên DuckDB sẽ ra ĐÚNG đáp án chuẩn ở trên (lưu ý: tuyệt đối không được hardcode trực tiếp con số đáp án vào SELECT nếu đây là câu hỏi tính toán từ bảng!). Trả về duy nhất 1 JSON object khớp với schema `QueryPlan`."""


def call_teacher_api(
    client: OpenAI,
    model_name: str,
    messages: List[Dict[str, str]],
    temperature: float = 0.0,
) -> Optional[str]:
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=messages,  # type: ignore[arg-type]
            temperature=temperature,
            max_tokens=1200,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content
    except Exception:
        # Fallback without response_format if provider doesn't support json_object mode
        try:
            resp = client.chat.completions.create(
                model=model_name,
                messages=messages,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=1200,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"[TeacherAPI Error] {e}")
            return None


def distill_single_question(
    client: OpenAI,
    teacher_model: str,
    db: BusinessDatabase,
    system_prompt: str,
    q_rec: Dict[str, Any],
    ref_rec: Dict[str, Any],
    schema_profile: BusinessSchemaProfile,
    cal: Optional[SolarLunarCalendar],
    max_attempts: int = 2,
) -> Optional[Dict[str, Any]]:
    """Generate a QueryPlan for a training question using the teacher API, execute its SQL on DuckDB,
    and verify that score_single_prediction(pred, ref_rec) == ('correct', 1).
    Returns an SFT training record in standard ShareGPT/ChatML messages format if verified (+1), else None.
    """
    qid = q_rec["id"]
    user_prompt = build_question_user_prompt(q_rec, schema_profile, cal)
    schema_hint = (
        "\n\nLưu ý định dạng JSON bắt buộc:\n"
        '{"tables_needed": [...], "sql_template_id": "...", "reasoning": "...", '
        '"decision": "answer|unanswerable|abstain", "unanswerable_reason": null, '
        '"answer_type": "number|percent|string|date|boolean|list|table|unanswerable|abstain", '
        '"round_money_to_int": false, "month_only_date": false, '
        '"sql_query": "SELECT ...", "verification_sql": null, "confidence": "high"}'
    )

    messages: List[Dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt + schema_hint},
    ]

    for attempt in range(max_attempts):
        raw_resp = call_teacher_api(client, teacher_model, messages)
        plan = parse_query_plan_json(raw_resp)

        sql_err: Optional[str] = None
        exec_rows: List[Any] = []
        pred_rec: Optional[Dict[str, Any]] = None

        if plan is not None:
            if plan.decision == "unanswerable" or plan.answer_type == "unanswerable":
                pred_rec = make_unanswerable(qid, plan.unanswerable_reason)
            elif plan.decision == "answer" and plan.sql_query:
                exec_res = execute_sql_safely(db.conn, plan.sql_query, timeout_seconds=10.0)
                if exec_res.success:
                    exec_rows = [list(r) for r in exec_res.rows]
                    pred_rec = format_sql_result(
                        question_id=qid,
                        answer_type=plan.answer_type,
                        columns=exec_res.columns,
                        rows=exec_res.rows,
                        round_money_to_int=plan.round_money_to_int,
                        month_only_date=plan.month_only_date,
                    )
                else:
                    sql_err = exec_res.error
            else:
                sql_err = "Missing sql_query or decision='abstain'"

        if pred_rec is not None and plan is not None:
            outcome, pts = score_single_prediction(pred_rec, ref_rec)
            if outcome == "correct" and pts == 1:
                # Force high confidence and clean JSON dump for student SFT target
                plan.confidence = "high"
                clean_assistant_json = json.dumps(plan.model_dump(), ensure_ascii=False)
                return {
                    "id": qid,
                    "business_id": db.business_id,
                    "answer_type": ref_rec.get("type"),
                    "attempt": attempt + 1,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": clean_assistant_json},
                    ],
                }

        # If attempt 1 failed, provide ground-truth feedback for attempt 2
        if attempt + 1 < max_attempts:
            hint_prompt = build_teacher_hint_prompt(plan, sql_err, exec_rows, pred_rec, ref_rec)
            messages.append({"role": "assistant", "content": raw_resp or "{}"})
            messages.append({"role": "user", "content": hint_prompt})

    return None


def main() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    parser = argparse.ArgumentParser(
        description="Rejection-Sampled SFT Data Distillation via OpenRouter / DeepSeek + DuckDB Verification"
    )
    parser.add_argument("--train-dir", type=Path, default=Path("../data/datamate/train"))
    parser.add_argument("--output-file", type=Path, default=Path("outputs/sft_data/sft_train_verified.jsonl"))
    parser.add_argument(
        "--teacher-model",
        type=str,
        default="deepseek/deepseek-chat",
        help="OpenRouter model ID (e.g. deepseek/deepseek-chat, deepseek/deepseek-r1, qwen/qwen-2.5-coder-32b-instruct)",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://openrouter.ai/api/v1",
        help="OpenAI-compatible API base URL",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max questions to process (None = all 3000)")
    parser.add_argument("--max-attempts", type=int, default=2, help="Max teacher attempts per question")
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENROUTER_API_KEY in .env or environment!")

    client = OpenAI(api_key=api_key, base_url=args.base_url)

    args.output_file.parent.mkdir(parents=True, exist_ok=True)

    # Load existing IDs if resuming
    done_ids = set()
    if args.output_file.exists():
        with args.output_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    try:
                        done_ids.add(json.loads(line)["id"])
                    except Exception:
                        pass
        print(f"[Distill] Resuming: {len(done_ids)} verified examples already in {args.output_file}")

    rulebook_text = load_rulebook_text(args.train_dir / "rulebook.md")
    cal = SolarLunarCalendar(args.train_dir / "calendar.csv")

    questions: List[Dict[str, Any]] = []
    with (args.train_dir / "questions.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                questions.append(json.loads(line))

    refs_by_id: Dict[str, Dict[str, Any]] = {}
    with (args.train_dir / "answers.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                refs_by_id[obj["id"]] = obj

    if args.limit is not None:
        questions = questions[: args.limit]

    by_biz: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for q in questions:
        if q["id"] not in done_ids:
            by_biz[q["business_id"]].append(q)

    total_processed = 0
    total_verified = 0

    with args.output_file.open("a", encoding="utf-8") as out_fh:
        for biz_id in sorted(by_biz.keys()):
            biz_qs = by_biz[biz_id]
            biz_dir = args.train_dir / "data" / biz_id
            db = ingest_business(biz_dir)
            try:
                schema_profile = build_schema_profile(db)
                system_prompt = build_business_system_prompt(rulebook_text, schema_profile)
                print(f"[Distill] Processing {biz_id} ({len(biz_qs)} questions) with teacher={args.teacher_model}...")
                for q_rec in biz_qs:
                    total_processed += 1
                    ref_rec = refs_by_id[q_rec["id"]]
                    sft_item = distill_single_question(
                        client=client,
                        teacher_model=args.teacher_model,
                        db=db,
                        system_prompt=system_prompt,
                        q_rec=q_rec,
                        ref_rec=ref_rec,
                        schema_profile=schema_profile,
                        cal=cal,
                        max_attempts=args.max_attempts,
                    )
                    if sft_item is not None:
                        total_verified += 1
                        out_fh.write(json.dumps(sft_item, ensure_ascii=False) + "\n")
                        out_fh.flush()
                    if total_processed % 10 == 0:
                        rate = (total_verified / total_processed) * 100.0
                        print(f"  Progress: {total_processed} processed | {total_verified} verified ({rate:.1f}%)")
            finally:
                db.close()

    print(
        f"[Distill] Finished! Verified {total_verified}/{total_processed} new SFT examples -> {args.output_file}"
    )


if __name__ == "__main__":
    main()

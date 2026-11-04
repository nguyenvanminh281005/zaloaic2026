#!/usr/bin/env python3
"""Harvest verified ResultTurn trajectories with the exact prompts used during inference."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluator import score_single_prediction
from src.planner import parse_result_turn
from src.code_agent import AgentAction


def verified_code_messages(log_obj, reference):
    """Preserve the actual code-agent conversation; never feed gold into it."""
    if log_obj.get("status") != "submitted" or score_single_prediction(log_obj.get("final_answer", {}), reference)[1] != 1:
        return None
    calls = log_obj.get("tool_calls") or []
    if not calls or calls[-1].get("tool") != "submit_answer" or not calls[-1].get("result", {}).get("ok"):
        return None
    last = calls[-1]
    messages = last.get("messages")
    if not messages or "solver.py" not in messages[0].get("content", ""):
        return None
    AgentAction.model_validate_json(last["raw_output"])
    return [dict(m) for m in messages] + [{"role":"assistant", "content":last["raw_output"]}]


def verified_result_messages(log_obj, reference):
    """Skip legacy plans; never pair an old SQL target with a new result-tool prompt."""
    system = log_obj.get("system_prompt", "")
    if "ResultTurn" not in system:
        return None
    final = log_obj.get("final_answer")
    if not final or score_single_prediction(final, reference)[1] != 1:
        return None
    for turn in reversed(log_obj.get("turns", [])):
        if turn.get("errors") or turn.get("awaiting_lookup_results"):
            continue
        parsed = turn.get("parsed")
        plan = parse_result_turn(json.dumps(parsed)) if parsed else None
        formatted = turn.get("formatted")
        if not plan:
            continue
        if plan.answer_type == "unanswerable" and final.get("type") == "unanswerable":
            pass
        elif not formatted or score_single_prediction(formatted, reference)[1] != 1:
            continue
        messages = turn.get("messages")
        if not messages or not any(m.get("role") == "user" for m in messages):
            continue
        system_context = log_obj.get("question_time_system_context", "")
        return ([{"role":"system", "content":system + ("\n\n" + system_context if system_context else "")}]
                + [dict(m) for m in messages if m.get("role") != "system"]
                + [{"role":"assistant", "content":json.dumps(plan.model_dump(), ensure_ascii=False)}])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Harvest verified (+1) trajectories from train_eval logs for SFT")
    parser.add_argument("--data-dir", type=Path, default=Path("../data/datamate/train"))
    parser.add_argument("--logs-dir", type=Path, default=Path("outputs/train_eval/logs"))
    parser.add_argument("--output-path", type=Path, default=Path("outputs/sft_data/sft_train_verified.jsonl"))
    parser.add_argument("--append", action="store_true", help="Append to existing SFT file (deduplicating by id)")
    args = parser.parse_args()

    answers_path = args.data_dir / "answers.jsonl"
    questions_path = args.data_dir / "questions.jsonl"
    if not answers_path.exists() or not questions_path.exists():
        raise FileNotFoundError(f"Missing questions.jsonl or answers.jsonl in {args.data_dir}")

    gt_by_id = {}
    with answers_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                gt_by_id[obj["id"]] = obj

    q_by_id = {}
    with questions_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                q_by_id[obj["id"]] = obj

    existing_ids = set()
    existing_lines = []
    if args.append and args.output_path.exists():
        with args.output_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("tool_mode") != "code_agent" or not rec.get("messages"):
                        raise ValueError("Existing SFT uses another tool contract; choose a new output path for code_agent")
                    AgentAction.model_validate_json(rec["messages"][-1]["content"])
                    existing_ids.add(rec.get("id"))
                    existing_lines.append(rec)

    # Group log files by business_id
    logs_by_biz = {}
    for log_file in sorted(args.logs_dir.glob("*.json")):
        with log_file.open("r", encoding="utf-8") as f:
            log_obj = json.load(f)
        qid = log_obj.get("id")
        if not qid or qid not in gt_by_id or qid not in q_by_id:
            continue
        messages = verified_code_messages(log_obj, gt_by_id[qid])
        if messages:
            biz_id = q_by_id[qid]["business_id"]
            logs_by_biz.setdefault(biz_id, []).append((qid, messages))

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    harvested = 0
    with args.output_path.open("w", encoding="utf-8") as out_fh:
        for rec in existing_lines:
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

        for biz_id in sorted(logs_by_biz.keys()):
            for qid, messages in logs_by_biz[biz_id]:
                if qid in existing_ids:
                    continue
                sft_rec = {"id":qid, "business_id":biz_id, "tool_mode":"code_agent", "messages":messages}
                out_fh.write(json.dumps(sft_rec, ensure_ascii=False) + "\n")
                existing_ids.add(qid)
                harvested += 1

    print(
        f"[HarvestSFT] Harvested {harvested} new verified (+1 PA) trajectories "
        f"(total={len(existing_ids)}) -> {args.output_path}"
    )


if __name__ == "__main__":
    main()

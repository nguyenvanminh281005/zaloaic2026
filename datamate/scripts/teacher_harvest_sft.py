#!/usr/bin/env python3
"""Harvest SFT examples from agent logs whose final answer matches train/answers.jsonl.

Input: one or more run dirs written by `scripts/teacher_generate_sft.py` (API teacher) or by the
local pipeline (`scripts/evaluate_train.py`); every `logs/*.json` below them is read.

A question counts only if its final answer scores +1 (`src.evaluator.score_single_prediction`).
From such a question we keep the turns that led to the answer:
  * lookup turns (`awaiting_lookup_results`): the model asked for evidence it then used;
  * the final turn: the plan that produced the verified answer (possibly a fix after an error
    log; its prompt then contains the error feedback, which teaches the repair).
Turns that failed (`errors`) or were superseded by a later plan are dropped.

The prompt of each example is rebuilt exactly as inference sees it: logged system prompt +
logged messages, compacted with the student tokenizer and context budget
(`src.prompt_budget.fit_message_list`). The target is the turn's JSON re-serialised in schema
field order (vLLM's guided decoder emits fields in that order).

    python scripts/teacher_harvest_sft.py --run-dir outputs/distill/v4flash
    -> outputs/sft_data/{sft_train.jsonl, sft_val.jsonl, harvest_report.json, not_correct_ids.txt}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from src.evaluator import score_single_prediction  # noqa: E402
from src.planner import AgentTurn, AtomicTurn  # noqa: E402
from src.prompt_budget import chat_template_kwargs, fit_message_list  # noqa: E402


def canonical_target(raw: str) -> Optional[str]:
    """Teacher JSON -> schema field order, only the keys the teacher wrote (no invented defaults)."""
    for schema in (AgentTurn, AtomicTurn):
        try:
            obj = schema.model_validate_json(raw)
        except ValidationError:
            continue
        return json.dumps(obj.model_dump(mode="json", exclude_unset=True), ensure_ascii=False)
    return None


def kept_turns(log: Dict[str, Any]) -> List[Dict[str, Any]]:
    turns = [t for t in log.get("turns", []) if t.get("raw_output")]
    if not turns:
        return []
    last = turns[-1]
    keep = []
    for t in turns:
        if t.get("errors"):
            continue
        if t is last or t.get("awaiting_lookup_results"):
            keep.append(t)
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest verified (+1) agent turns as SFT data")
    ap.add_argument("--run-dir", type=Path, nargs="+", default=[ROOT / "outputs" / "distill" / "v4flash"])
    ap.add_argument("--train-dir", type=Path, default=ROOT.parent / "data" / "datamate" / "train")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "sft_data")
    ap.add_argument("--student-tokenizer", type=Path, default=ROOT / "models" / "Qwen3.5-4B")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--max-new-tokens", type=int, default=2048, help="generation budget reserved at inference (query mode)")
    ap.add_argument("--val-businesses", type=int, default=2, help="hold out the last N businesses (sorted) as validation")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.student_tokenizer))
    chat_kwargs = chat_template_kwargs(tok)
    gen = min(args.max_new_tokens, max(256, args.max_model_len // 3))
    budget = args.max_model_len - gen - 64

    gold = {}
    for line in (args.train_dir / "answers.jsonl").open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            gold[r["id"]] = r
    all_biz = sorted({json.loads(l)["business_id"] for l in (args.train_dir / "questions.jsonl").open(encoding="utf-8") if l.strip()})
    val_biz = set(all_biz[-args.val_businesses:]) if args.val_businesses > 0 else set()

    outcomes: Counter = Counter()
    by_type: Dict[str, Counter] = {}
    status_counter: Counter = Counter()
    correct_ids, not_correct = set(), set()
    seen, examples = set(), {"train": [], "val": []}
    dropped: Counter = Counter()
    lengths: List[int] = []

    log_files = sorted({p for d in args.run_dir for p in d.rglob("logs/*.json")})
    for lf in log_files:
        try:
            log = json.loads(lf.read_text(encoding="utf-8"))
        except Exception:
            continue
        qid = log.get("id")
        if qid not in gold:
            continue
        outcome, _ = score_single_prediction(log.get("final_answer"), gold[qid])
        outcomes[outcome] += 1
        gtype = gold[qid].get("type") or "unanswerable"
        by_type.setdefault(gtype, Counter())[outcome] += 1
        status_counter[log.get("status") or "?"] += 1
        if outcome != "correct":
            not_correct.add(qid)
            continue
        correct_ids.add(qid)
        system_prompt = log.get("system_prompt")
        if not system_prompt:
            dropped["no_system_prompt"] += 1
            continue
        for t in kept_turns(log):
            target = canonical_target(t["raw_output"])
            if target is None:
                dropped["target_not_schema_valid"] += 1
                continue
            msgs = [{"role": "system", "content": system_prompt}] + [
                {"role": m["role"], "content": m["content"]} for m in t.get("messages", [])
            ]
            try:
                fitted, _, meta = fit_message_list(tok, msgs, budget, chat_kwargs)
            except ValueError:
                dropped["prompt_too_long"] += 1
                continue
            key = hashlib.sha256(json.dumps([fitted, target], ensure_ascii=False).encode()).hexdigest()
            if key in seen:
                dropped["duplicate"] += 1
                continue
            seen.add(key)
            lengths.append(meta["input_tokens"])
            split = "val" if log.get("business_id") in val_biz else "train"
            examples[split].append({
                "id": qid,
                "business_id": log.get("business_id"),
                "turn": t.get("turn"),
                "answer_type": gtype,
                "kind": "lookup" if t.get("awaiting_lookup_results") else ("repair" if t.get("retry") else "answer"),
                "messages": fitted + [{"role": "assistant", "content": target}],
            })

    not_correct -= correct_ids  # a later pass may have solved it
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in examples.items():
        with (args.out_dir / f"sft_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (args.out_dir / "not_correct_ids.txt").write_text("\n".join(sorted(not_correct)) + "\n", encoding="utf-8")
    n = sum(outcomes.values())
    lengths.sort()
    report = {
        "run_dirs": [str(d) for d in args.run_dir],
        "questions_scored": n,
        "outcomes": dict(outcomes),
        "teacher_PA": round((outcomes["correct"] - outcomes["wrong"]) / n, 4) if n else None,
        "by_gold_type": {k: dict(v) for k, v in sorted(by_type.items())},
        "status": dict(status_counter),
        "examples": {k: len(v) for k, v in examples.items()},
        "example_kinds": dict(Counter(r["kind"] for rows in examples.values() for r in rows)),
        "val_businesses": sorted(val_biz),
        "dropped": dict(dropped),
        "prompt_tokens": {"p50": lengths[len(lengths) // 2], "p95": lengths[int(len(lengths) * 0.95)], "max": lengths[-1]} if lengths else None,
    }
    (args.out_dir / "harvest_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[Harvest] -> {args.out_dir}/sft_train.jsonl, sft_val.jsonl; {len(not_correct)} ids for a resampling pass in not_correct_ids.txt")


if __name__ == "__main__":
    main()

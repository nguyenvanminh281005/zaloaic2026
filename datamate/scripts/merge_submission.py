#!/usr/bin/env python3
"""Build one complete submission.jsonl from the per-question logs of a (sharded / resumed) run.

`scripts/teacher_generate_sft.py` writes `submission.jsonl` only for the questions of each call, so a
run that was split into shards or resumed has partial files. The per-question logs are complete:
this script takes `final_answer` from every `logs/*.json` under --run-dir, writes one line per
question of --data-dir/questions.jsonl in that order, and abstains on any question without a log.
If the split has answers.jsonl (train), the PA score is printed too.

    python scripts/merge_submission.py --run-dir outputs/public_test_api/v4flash \
        --data-dir ../data/datamate/public_test
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_utils import to_submission_record  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge per-question logs into a full submission.jsonl")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None, help="default: <run-dir>/submission_full.jsonl")
    args = ap.parse_args()

    preds = {}
    for lf in sorted(args.run_dir.rglob("logs/*.json")):
        try:
            log = json.loads(lf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if log.get("id") and log.get("final_answer"):
            preds[log["id"]] = log["final_answer"]

    qids = [json.loads(l)["id"] for l in (args.data_dir / "questions.jsonl").open(encoding="utf-8") if l.strip()]
    out = args.out or args.run_dir / "submission_full.jsonl"
    types: Counter = Counter()
    missing = 0
    with out.open("w", encoding="utf-8") as f:
        for qid in qids:
            if qid not in preds:
                missing += 1
            rec = to_submission_record(preds.get(qid) or {"id": qid, "type": "abstain"})
            types[rec["type"]] += 1
            f.write(json.dumps(rec, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"[Merge] {len(qids)} questions -> {out} | without log (abstain): {missing} | types: {dict(types)}")

    answers = args.data_dir / "answers.jsonl"
    if answers.exists():
        from src.evaluator import score_single_prediction

        gold = {r["id"]: r for r in (json.loads(l) for l in answers.open(encoding="utf-8") if l.strip())}
        outcomes = Counter(score_single_prediction(preds.get(q), gold[q])[0] for q in qids if q in gold)
        n = sum(outcomes.values())
        print(f"[Merge] PA = {(outcomes['correct'] - outcomes['wrong']) / n:.4f} on {n} questions | {dict(outcomes)}")


if __name__ == "__main__":
    main()

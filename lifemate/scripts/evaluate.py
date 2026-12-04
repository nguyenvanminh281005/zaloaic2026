from __future__ import annotations

import argparse
import json
from pathlib import Path

from lifemate.data import DEFAULT_ROOT, read_ids
from lifemate.eval.scorer import evaluate, load_submission


def main() -> None:
    parser = argparse.ArgumentParser(description="Score a LifeMate submission.jsonl on a labelled split with the official formula")
    parser.add_argument("--pred", type=Path, required=True, help="submission.jsonl to score")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder holding the split folders")
    parser.add_argument("--split", default="train", help="Labelled split (only train has labels)")
    parser.add_argument("--ids", type=Path, default=None, help="Optional file with one sample id per line, e.g. splits/dev.txt")
    parser.add_argument("--report-json", type=Path, default=None, help="Optional path to write per-sample results")
    args = parser.parse_args()

    ids = read_ids(args.ids) if args.ids else None
    report = evaluate(load_submission(args.pred), args.root, args.split, ids)
    s = report.summary()

    print("\n========================================================")
    print("LIFEMATE LOCAL SCORE (official formula)")
    print("========================================================")
    print(f"Samples              : {s['n']}")
    print(f"Final score          : {s['final_score']:.2f}")
    print(f"state_hash match     : {s['hash_match_rate']}%  (samples with non-empty gold)")
    print(f"Mean F1 if hash ok   : {s['mean_f1_when_hash_ok']}")
    for cat, v in s["by_category"].items():
        print(f"  {cat:<5} n={v['n']:<5} score={v['score']}")
    print(f"Rejected calls       : {s['rejected_calls']}")
    print(f"Submitted hash != replay : {s['submitted_hash_mismatch']}")
    print(f"Missing lines        : {s['missing_lines']}")
    print("--------------------------------------------------------")

    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        with open(args.report_json, "w", encoding="utf-8") as f:
            json.dump({"summary": s, "samples": [r.__dict__ for r in report.results]}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

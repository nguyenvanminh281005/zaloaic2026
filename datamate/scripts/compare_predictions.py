"""Compare a DataMate submission with reference answers and print every mismatch.

Examples (run from the datamate directory):
  python scripts/compare_predictions.py
  python scripts/compare_predictions.py --predictions outputs/list_query_cu128
  python scripts/compare_predictions.py --predictions outputs/public_test_v1 --data-dir public_test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluator import score_single_prediction


def read_jsonl(path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"Invalid JSON at {path}:{line_no}: {exc}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("id"), str):
                raise SystemExit(f"Missing string 'id' at {path}:{line_no}")
            records[record["id"]] = record
    return records


def prediction_file(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        for name in ("submission.jsonl", "predict.jsonl", "predictions.jsonl"):
            candidate = path / name
            if candidate.is_file():
                return candidate
    raise SystemExit(f"Cannot find a prediction JSONL file at: {path}")


def main() -> None:
    root = ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, default=root / "list_query_cu128",
                        help="submission.jsonl or its containing output directory")
    parser.add_argument("--data-dir", type=Path, default=root / "train/train",
                        help="directory containing questions.jsonl and answers.jsonl")
    parser.add_argument("--ids", type=Path, default=None,
                        help="optional expected question-ID list; finds missing predictions too")
    parser.add_argument("--report", type=Path, default=None,
                        help="optional path to save the same mismatch report")
    args = parser.parse_args()

    pred_path = prediction_file(args.predictions)
    preds = read_jsonl(pred_path)
    questions = read_jsonl(args.data_dir / "questions.jsonl")
    gold = read_jsonl(args.data_dir / "answers.jsonl")

    if args.ids:
        expected_ids = list(dict.fromkeys(re.findall(r"q_[0-9a-f]{12}", args.ids.read_text(encoding="utf-8"))))
    else:
        default_ids = root / "List_distinct_query.txt"
        listed_ids = (re.findall(r"q_[0-9a-f]{12}", default_ids.read_text(encoding="utf-8"))
                      if default_ids.is_file() else [])
        expected_ids = list(dict.fromkeys([*listed_ids, *preds]))

    counts: Counter[str] = Counter()
    errors: list[str] = []
    for qid in expected_ids:
        reference = gold.get(qid)
        if reference is None:
            counts["no_gold"] += 1
            errors.append(f"[NO GOLD] {qid}")
            continue
        pred = preds.get(qid)
        outcome, _ = score_single_prediction(pred, reference)
        counts[outcome] += 1
        if outcome == "correct":
            continue
        question = questions.get(qid, {}).get("question", "[question not found]")
        pred_text = "[missing prediction]" if pred is None else json.dumps(
            {k: v for k, v in pred.items() if k != "id"}, ensure_ascii=False
        )
        gold_text = json.dumps(
            {k: v for k, v in reference.items() if k not in ("id", "alias")}, ensure_ascii=False
        )
        label = "ABSTAIN/MISSING" if outcome == "abstain" else "WRONG"
        errors.append(f"[{label}] {qid}\n  Câu hỏi: {question}\n  Dự đoán: {pred_text}\n  Đáp án:  {gold_text}")

    unknown = sorted(set(preds) - set(gold))
    summary = (
        f"Prediction: {pred_path}\n"
        f"Expected IDs: {len(expected_ids)} | scored: {counts['correct'] + counts['wrong'] + counts['abstain']} | correct: {counts['correct']} | "
        f"wrong: {counts['wrong']} | abstain/missing: {counts['abstain']} | "
        f"prediction IDs without gold: {len(unknown)}"
    )
    report = summary + ("\n\n" + "\n\n".join(errors) if errors else "\n\nKhông có câu sai hoặc abstain.")
    if unknown:
        report += "\n\n[NO GOLD] " + ", ".join(unknown)
    print(report)

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report + "\n", encoding="utf-8")
        print(f"\nSaved report: {args.report}")


if __name__ == "__main__":
    main()

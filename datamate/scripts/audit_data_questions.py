"""Inventory questions for expressivity review. Never reads answers or claims accuracy."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def inventory(questions, review_list=None):
    raw = questions.read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    counts = Counter(str(row.get("business_id", "")) for row in rows)
    ids = {row["id"] for row in rows}
    report = {"questions": str(questions), "sha256": hashlib.sha256(raw).hexdigest(), "question_count": len(rows),
              "unique_ids": len(ids), "business_count": len(counts), "questions_with_as_of_date": sum(bool(r.get("as_of_date")) for r in rows),
              "per_business": dict(sorted(counts.items())), "review_status": "inventory_only; composition review is documented separately",
              "reference_answers_read": False, "accuracy_measured": False}
    if review_list is not None:
        selected = re.findall(r"\[([^\]\n]+)\]", review_list.read_text(encoding="utf-8-sig"))
        report["review_list"] = {"path": str(review_list), "entries": len(selected), "matched_question_ids": sum(qid in ids for qid in selected), "unknown_ids": [qid for qid in selected if qid not in ids]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--review-list", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = inventory(args.questions, args.review_list)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("question_count", "unique_ids", "business_count", "accuracy_measured")}))


if __name__ == "__main__": main()

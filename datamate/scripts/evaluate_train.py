from __future__ import annotations

import argparse
from pathlib import Path

from src.evaluator import evaluate_predictions
from src.main import run_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DataMate pipeline on train split and compute PA score")
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=Path("../data/datamate/train"),
        help="Path to train split directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/train_eval"),
        help="Path to write submission.jsonl and logs",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/baseline.yaml"),
        help="Path to YAML config",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional limit on number of questions")
    args = parser.parse_args()

    sub_path = run_pipeline(
        data_dir=args.train_dir,
        result_dir=args.output_dir,
        config_path=args.config,
        limit_questions=args.limit,
    )

    ref_path = args.train_dir / "answers.jsonl"
    if args.limit is not None:
        subset_ref_path = args.output_dir / "answers_subset.jsonl"
        with ref_path.open("r", encoding="utf-8") as fin, subset_ref_path.open("w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                if idx >= args.limit:
                    break
                fout.write(line)
        ref_path = subset_ref_path

    report = evaluate_predictions(sub_path, ref_path)
    print("\n========================================================")
    print("DATAMATE OFFICIAL PENALIZED ACCURACY (PA) REPORT")
    print("========================================================")
    print(f"Total Questions : {report.total_questions}")
    print(f"Correct (+1)    : {report.correct}")
    print(f"Wrong   (-1)    : {report.wrong}")
    print(f"Abstain ( 0)    : {report.abstain}")
    print(f"PA Score        : {report.pa_score:.6f}")
    print("--------------------------------------------------------")
    for t, stats in sorted(report.by_type.items()):
        print(
            f"  {t:<14} | total={stats['total']:<4} "
            f"correct={stats['correct']:<4} wrong={stats['wrong']:<4} abstain={stats['abstain']:<4}"
        )
    print("========================================================")


if __name__ == "__main__":
    main()

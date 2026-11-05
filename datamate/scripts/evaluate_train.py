from __future__ import annotations

import argparse
import json
from pathlib import Path
import random

from src.evaluator import evaluate_predictions
from src.main import run_pipeline


def sample_question_ids(questions_path: Path, size: int, seed: int) -> list[str]:
    with questions_path.open("r", encoding="utf-8") as stream:
        ids = [json.loads(line)["id"] for line in stream if line.strip()]
    return random.Random(seed).sample(ids, size)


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
    parser.add_argument("--sample", type=int, default=None, help="Score N random questions instead of the first N")
    parser.add_argument("--seed", type=int, default=42, help="Seed for --sample: same seed, same questions")
    args = parser.parse_args()
    if args.sample is not None and args.limit is not None:
        parser.error("use either --limit or --sample")

    question_ids = None
    if args.sample is not None:
        question_ids = sample_question_ids(args.train_dir / "questions.jsonl", args.sample, args.seed)

    sub_path = run_pipeline(
        data_dir=args.train_dir,
        result_dir=args.output_dir,
        config_path=args.config,
        limit_questions=args.limit,
        question_ids=question_ids,
    )

    ref_path = args.train_dir / "answers.jsonl"
    if question_ids is not None:
        wanted = set(question_ids)
        subset_ref_path = args.output_dir / "answers_subset.jsonl"
        with ref_path.open("r", encoding="utf-8") as fin, subset_ref_path.open("w", encoding="utf-8") as fout:
            fout.writelines(line for line in fin if line.strip() and json.loads(line)["id"] in wanted)
        ref_path = subset_ref_path
    elif args.limit is not None:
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

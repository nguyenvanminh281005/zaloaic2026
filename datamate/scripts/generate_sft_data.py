"""Generate verified trajectories with the existing local model and current code-agent runtime."""
from __future__ import annotations
import argparse
from pathlib import Path

def main() -> None:
    """Generate trajectories using the same local backend/tools as inference.

    """
    import subprocess
    import sys
    from src.main import run_pipeline

    parser = argparse.ArgumentParser(description="Generate verified local SQL/Python-agent SFT trajectories")
    parser.add_argument("--train-dir", type=Path, default=Path("train/train"))
    parser.add_argument("--output-file", type=Path, default=Path("outputs/sft_data/code_agent_verified.jsonl"))
    parser.add_argument("--run-dir", type=Path, default=Path("outputs/code_agent_sft_run"))
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if (args.run_dir / "submission.jsonl").exists():
        raise ValueError("Choose a new --run-dir; an inference submission already exists")
    run_pipeline(args.train_dir, args.run_dir, args.config, limit_questions=args.limit)
    subprocess.run([sys.executable, "scripts/harvest_verified_sft.py",
                    "--data-dir", str(args.train_dir), "--logs-dir", str(args.run_dir / "logs"),
                    "--output-path", str(args.output_file)], check=True)


if __name__ == "__main__":
    main()

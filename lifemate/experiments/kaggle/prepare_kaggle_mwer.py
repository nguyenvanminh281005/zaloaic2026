"""Prepare (but do not submit) a private Kaggle continuation kernel for MWER."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", default="nhphuoc")
    parser.add_argument("--ce-kernel", default="nhphuoc/lifemate-asr-train")
    parser.add_argument("--ce-epoch", type=int, default=2)
    parser.add_argument("--ce-dataset", help="Private recovered checkpoint dataset; replaces CE notebook input")
    args = parser.parse_args()
    if args.ce_epoch < 1:
        parser.error("--ce-epoch must be positive")
    root = Path(__file__).resolve().parents[2]
    destination = root / "outputs/kaggle/mwer/kernel"
    destination.mkdir(parents=True, exist_ok=True)
    files = {name: (root / "experiments" / "asr_branch_b" / name).read_text(encoding="utf-8") for name in ("train.py", "train_mwer.py", "src/__init__.py", "src/asr.py", "src/kaggle_inputs.py")}
    runner = (root / "experiments/kaggle/kaggle_train_mwer.py").read_text(encoding="utf-8")
    header = "CE_CHECKPOINT_NAME = " + repr(f"checkpoint-epoch-{args.ce_epoch:03d}") + "\n"
    header += "CE_DATASET_NAME = " + repr(args.ce_dataset.rstrip("/").split("/")[-1] if args.ce_dataset else None) + "\n"
    (destination / "kaggle_train_mwer.py").write_text(header + "CODE_FILES = " + repr(files) + "\n" + runner, encoding="utf-8")
    metadata = {"id": f"{args.username}/lifemate-asr-mwer", "title": "LifeMate ASR MWER", "code_file": "kaggle_train_mwer.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{args.username}/lifemate-asr-training"], "kernel_sources": [args.ce_kernel], "competition_sources": []}
    if args.ce_dataset:
        metadata["kernel_sources"] = []
        metadata["dataset_sources"].append(args.ce_dataset)
    (destination / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Prepared: {destination}; CE epoch {args.ce_epoch}. Verify its weights are complete before submitting.")


if __name__ == "__main__":
    main()

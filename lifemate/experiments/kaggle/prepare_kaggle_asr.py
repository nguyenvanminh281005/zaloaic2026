"""Prepare a private Kaggle dataset and GPU training kernel without credentials."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--username", required=True)
    parser.add_argument("--baseline-predictions", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    out = root / "outputs/kaggle/asr"
    dataset, kernel = out / "dataset", out / "kernel"
    dataset.mkdir(parents=True, exist_ok=True)
    kernel.mkdir(parents=True, exist_ok=True)
    data = root / "train_public_test/train"
    dev_ids = set((root / "splits/dev.txt").read_text().split())
    rows = [json.loads(line) for line in (data / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    with zipfile.ZipFile(dataset / "asr-input.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for split in ("train", "dev"):
            selected = [row for row in rows if (row["id"] in dev_ids) == (split == "dev")]
            archive.writestr(f"data/{split}/{split}.jsonl", "\n".join(json.dumps(row, ensure_ascii=False) for row in selected))
            audio = set()
            for row in selected:
                audio.add(row["audio"])
                audio.update(turn["audio"] for turn in row.get("history", []) if turn.get("role") == "user")
            for relative in sorted(audio):
                source = (data / relative).resolve()
                if not source.is_relative_to(data.resolve()):
                    raise ValueError(f"Audio outside train directory: {relative}")
                archive.write(source, f"data/{split}/{relative}")
            print(f"{split}: {len(selected)} samples, {len(audio)} clips", flush=True)
        for relative in ("train.py", "config.example.json", "src/__init__.py", "src/asr.py"):
            archive.write(root / "experiments" / "asr_branch_b" / relative, f"code/{relative}")
    metadata = {"id": f"{args.username}/lifemate-asr-training", "title": "LifeMate ASR training", "licenses": [{"name": "other"}]}
    (dataset / "dataset-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata = {"id": f"{args.username}/lifemate-asr-train", "title": "LifeMate ASR train", "code_file": "kaggle_train_asr.py", "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True, "dataset_sources": [f"{args.username}/lifemate-asr-training"], "competition_sources": [], "kernel_sources": []}
    (kernel / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    trainer = (root / "experiments/asr_branch_b/train.py").read_text(encoding="utf-8")
    runner = (root / "experiments/kaggle/kaggle_train_asr.py").read_text(encoding="utf-8")
    header = "TRAINER_SOURCE = " + repr(trainer) + "\n"
    if args.baseline_predictions:
        header += "BASELINE_PREDICTIONS = " + repr(args.baseline_predictions.read_text(encoding="utf-8")) + "\n"
    (kernel / "kaggle_train_asr.py").write_text(header + runner, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()

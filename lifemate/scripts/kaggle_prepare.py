from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from src.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, read_ids, user_audios

DATASET_SLUG = "lifemate-dev-audio"
KERNEL_SLUG = "lifemate-asr-benchmark"


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the dev audio and the benchmark script for Kaggle")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    parser.add_argument("--out", type=Path, default=Path("outputs/kaggle"))
    parser.add_argument("--user", default=None, help="Kaggle username: also writes the metadata for the kaggle CLI")
    parser.add_argument("--kernel-args", nargs=argparse.REMAINDER, default=[], help="Arguments the kernel runs with, e.g. --models parakeet-ctc-0.6b --limit 32")
    args = parser.parse_args()

    samples = load_samples(args.root, "train", read_ids(args.ids))
    gold = gold_transcripts(samples)
    finals = {s["audio"] for s in samples}
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))

    dataset_dir, kernel_dir = args.out / "dataset", args.out / "kernel"
    dataset_dir.mkdir(parents=True, exist_ok=True)
    kernel_dir.mkdir(parents=True, exist_ok=True)
    archive = dataset_dir / "lifemate_dev.zip"
    manifest = "".join(json.dumps({"audio": a, "reference": gold[a], "turn": "final" if a in finals else "history"}, ensure_ascii=False) + "\n" for a in audios)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
        z.writestr("manifest.jsonl", manifest)
        for a in audios:
            z.write(audio_path(args.root, "train", a), a)
    print(f"{archive}: {len(audios)} clips, {archive.stat().st_size / 1e6:.0f} MB")

    script = "kaggle_asr_benchmark.py"
    source = Path(__file__).with_name(script).read_text(encoding="utf-8")
    placeholder = "KERNEL_ARGS: List[str] = []"
    if source.count(placeholder) != 1:
        raise SystemExit(f"{script}: expected one '{placeholder}'")
    (kernel_dir / script).write_text(source.replace(placeholder, f"KERNEL_ARGS: List[str] = {args.kernel_args!r}"), encoding="utf-8")
    if args.user:
        (dataset_dir / "dataset-metadata.json").write_text(json.dumps({"title": DATASET_SLUG, "id": f"{args.user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
        kernel = {
            "id": f"{args.user}/{KERNEL_SLUG}",
            "title": KERNEL_SLUG,
            "code_file": script,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_internet": True,
            "dataset_sources": [f"{args.user}/{DATASET_SLUG}"],
        }
        (kernel_dir / "kernel-metadata.json").write_text(json.dumps(kernel, indent=1), encoding="utf-8")
        print(f"Metadata written for Kaggle user {args.user}")


if __name__ == "__main__":
    main()

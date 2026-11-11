from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

from src.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, read_ids, user_audios

DATASET_SLUG = "lifemate-asr-train"
SYNTH_SLUG = "lifemate-asr-synth"
SCRIPT = "kaggle_asr_train.py"
PLACEHOLDER = "KERNEL_ARGS: List[str] = []"
REAL = ["--train-splits", "train_fit", "unseen_apps"]
QUICK = ["--skip-base", "--eval-final-only"]
VNSLU_SCRIPT = "kaggle_vnslu_prepare.py"
VNSLU_SLUG = "lifemate-prep-vnslu"  # CPU kernel whose output (vnslu_asr.zip) the VN-SLU training kernel reads
KERNELS = {  # slug: (model, extra arguments, extra sources: "synth" dataset and/or "vnslu" kernel output)
    "lifemate-train-phowhisper-large": ("phowhisper-large", [], []),
    "lifemate-train-parakeet-ctc": ("parakeet-ctc-0.6b", [], []),
    "lifemate-train-medium-real": ("phowhisper-medium", REAL + QUICK, []),
    "lifemate-train-medium-synth": ("phowhisper-medium", REAL + ["synthetic"] + QUICK, ["synth"]),
    "lifemate-train-medium-vnslu": ("phowhisper-medium", REAL + ["vnslu"] + QUICK + ["--cap", "vnslu=8000"], ["vnslu"]),
}
SMOKE_ARGS = ["--epochs", "1", "--limit-train", "64", "--limit-dev", "32"]


def write_dataset(root: Path, splits: dict, folder: Path, user: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(folder / "lifemate_asr_train.zip", "w", zipfile.ZIP_STORED) as z:
        for split, ids_file in splits.items():
            samples = load_samples(root, "train", read_ids(ids_file))
            gold = gold_transcripts(samples)
            finals = {s["audio"] for s in samples}
            for audio in dict.fromkeys(a for s in samples for a in user_audios(s)):
                rows.append({"audio": audio, "reference": gold[audio], "turn": "final" if audio in finals else "history", "split": split})
                z.write(audio_path(root, "train", audio), audio)
        z.writestr("manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": DATASET_SLUG, "id": f"{user}/{DATASET_SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    print(f"{folder}: {len(rows)} clips, {(folder / 'lifemate_asr_train.zip').stat().st_size / 1e6:.0f} MB")


def write_synth_dataset(source: Path, folder: Path, user: str) -> None:
    """The TTS clips of scripts/synth_tts.py with their manifest (split "synthetic")."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = (source / "manifest.jsonl").read_text(encoding="utf-8")
    rows = [json.loads(line) for line in manifest.splitlines() if line.strip()]
    with zipfile.ZipFile(folder / "lifemate_asr_synth.zip", "w", zipfile.ZIP_STORED) as z:
        for row in rows:
            z.write(source / row["audio"], row["audio"])
        z.writestr("manifest.jsonl", manifest)
    (folder / "dataset-metadata.json").write_text(json.dumps({"title": SYNTH_SLUG, "id": f"{user}/{SYNTH_SLUG}", "licenses": [{"name": "other"}]}, indent=1), encoding="utf-8")
    print(f"{folder}: {len(rows)} clips, {(folder / 'lifemate_asr_synth.zip').stat().st_size / 1e6:.0f} MB")


def write_vnslu_kernel(folder: Path, user: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(Path(__file__).with_name(VNSLU_SCRIPT), folder / VNSLU_SCRIPT)
    meta = {"id": f"{user}/{VNSLU_SLUG}", "title": VNSLU_SLUG, "code_file": VNSLU_SCRIPT, "language": "python", "kernel_type": "script",
            "is_private": True, "enable_gpu": False, "enable_internet": True, "dataset_sources": [], "kernel_sources": []}
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def write_kernel(folder: Path, slug: str, model: str, extra: list, sources: list, user: str, smoke: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    args = ["--model", model] + extra + (SMOKE_ARGS if smoke else [])
    source = Path(__file__).with_name(SCRIPT).read_text(encoding="utf-8")
    if source.count(PLACEHOLDER) != 1:
        raise SystemExit(f"{SCRIPT}: expected one '{PLACEHOLDER}'")
    (folder / SCRIPT).write_text(source.replace(PLACEHOLDER, f"KERNEL_ARGS: List[str] = {args!r}"), encoding="utf-8")
    meta = {
        "id": f"{user}/{slug}",
        "title": slug,
        "code_file": SCRIPT,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{DATASET_SLUG}"] + ([f"{user}/{SYNTH_SLUG}"] if "synth" in sources else []),
        "kernel_sources": [f"{user}/{VNSLU_SLUG}"] if "vnslu" in sources else [],
    }
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Package the train audio and the training kernels for Kaggle")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("outputs/kaggle_train"))
    parser.add_argument("--user", required=True, help="Kaggle username")
    parser.add_argument("--smoke", action="store_true", help="Kernels run one epoch on a few clips")
    parser.add_argument("--skip-dataset", action="store_true")
    parser.add_argument("--synthetic", type=Path, default=None, help="Folder of scripts/synth_tts.py output to package as the synthetic dataset")
    parser.add_argument("--kernels", nargs="+", choices=list(KERNELS), default=list(KERNELS))
    args = parser.parse_args()

    if not args.skip_dataset:
        splits = {name: Path(f"splits/{name}.txt") for name in ("train_fit", "unseen_apps", "dev")}
        write_dataset(args.root, splits, args.out / "dataset", args.user)
    if args.synthetic:
        write_synth_dataset(args.synthetic, args.out / "synth_dataset", args.user)
    for slug in args.kernels:
        model, extra, sources = KERNELS[slug]
        if "vnslu" in sources:
            write_vnslu_kernel(args.out / VNSLU_SLUG, args.user)
            print(f"{args.out / VNSLU_SLUG}: tải VN-SLU từ Google Drive (chạy xong kernel này trước)")
        write_kernel(args.out / slug, slug, model, extra, sources, args.user, args.smoke)
        print(f"{args.out / slug}: {model} {' '.join(extra)}{' (smoke)' if args.smoke else ''}")


if __name__ == "__main__":
    main()

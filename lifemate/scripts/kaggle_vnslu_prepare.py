"""Kaggle kernel (CPU, internet): download VN-SLU from Google Drive and package it for kaggle_asr_train.py. Standalone.

VN-SLU (github.com/tuyen-tran1/VN-SLU): Vietnamese smart-home / assistant commands with intent and slot labels.
Output: /kaggle/working/vnslu_asr.zip holding 16 kHz mono 16-bit wavs and manifest.jsonl rows
{"audio", "reference", "turn": "final", "split": "vnslu", "source_split"}, plus vnslu_stats.json.
The text is normalised towards the LifeMate gold style: "%" -> "phần trăm", hours / minutes / durations spelled out,
first letter capitalised and a final full stop.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List

DRIVE_FILES = {  # Drive folder 1BDKK8vg-tByTY2EUWi6aYDjqG1NIFG8H
    "data.zip": "1Kx2AGykuyqsWgKMaJF_fXPFxfx-PncoB",
    "train.jsonl": "1XHQPddYzcNa8iSsoRI4AdWnCYe5jPbjP",
    "dev.jsonl": "1nsr7S050mMZvIk5ZL1K41IQh0fdzHyC7",
    "test.jsonl": "1SU0j995v8Ue_0BRYSac3wMdryctlSrU-",
}
SAMPLE_RATE = 16000
MAX_SECONDS = 30.0
DIGITS = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
SPELLED_UNITS = r"giờ|tiếng|ngày|rưỡi"  # the gold transcripts mostly spell numbers out before these


def spoken_number(n: int) -> str:
    """Vietnamese reading of 0..999 (hai mươi mốt, một trăm lẻ năm); larger numbers stay as digits."""
    if n < 10:
        return DIGITS[n]
    if n >= 1000:
        return str(n)
    hundreds, rest = divmod(n, 100)
    tens, ones = divmod(rest, 10)
    parts = [DIGITS[hundreds], "trăm"] if hundreds else []
    if tens == 0:
        if ones:
            parts += ["lẻ", DIGITS[ones]]
    elif tens == 1:
        parts += ["mười"] + ([{5: "lăm"}.get(ones, DIGITS[ones])] if ones else [])
    else:
        parts += [DIGITS[tens], "mươi"] + ([{1: "mốt", 4: "tư", 5: "lăm"}.get(ones, DIGITS[ones])] if ones else [])
    return " ".join(parts)


def normalize(sentence: str) -> str:
    text = " ".join(sentence.split())
    text = re.sub(r"(\d+)\s*%", r"\1 phần trăm", text)
    text = re.sub(r"\b(\d{1,3})(?= (?:%s)\b)" % SPELLED_UNITS, lambda m: spoken_number(int(m.group(1))), text)
    text = re.sub(r"(?<=giờ )(\d{1,2})(?= phút\b)", lambda m: spoken_number(int(m.group(1))), text)
    if text and text[-1] not in ".?!":
        text += "."
    return text[:1].upper() + text[1:]


def to_pcm16(data: bytes) -> bytes:
    """Any soundfile-readable audio -> 16 kHz mono 16-bit wav bytes."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        from math import gcd

        g = gcd(rate, SAMPLE_RATE)
        audio = resample_poly(audio, SAMPLE_RATE // g, rate // g).astype("float32")
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return out.getvalue()


def download(folder: Path) -> None:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"], check=True)
    import gdown

    folder.mkdir(parents=True, exist_ok=True)
    for name, file_id in DRIVE_FILES.items():
        if not (folder / name).is_file():
            if not gdown.download(id=file_id, output=str(folder / name), quiet=False):
                raise SystemExit(f"Google Drive refused {name} (quota?): rerun later")


def package(source: Path, out: Path) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for split in ("train", "dev", "test"):
        for line in (source / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append({**json.loads(line), "source_split": split})
    stats: Dict[str, Any] = {"labels": len(rows), "rates": {}, "missing": 0, "unreadable": 0, "too_long": 0, "seconds": 0.0}
    manifest = []
    with zipfile.ZipFile(source / "data.zip") as src, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as dst:
        members = {Path(n).name: n for n in src.namelist() if not n.endswith("/")}
        for i, row in enumerate(rows):
            member = members.get(row["file"])
            if member is None:
                stats["missing"] += 1
                continue
            raw = src.read(member)
            try:
                with wave.open(io.BytesIO(raw)) as w:
                    key = f"{w.getframerate()}Hz/{w.getnchannels()}ch/{8 * w.getsampwidth()}bit"
            except (wave.Error, EOFError):
                key = Path(member).suffix or "other"
            stats["rates"][key] = stats["rates"].get(key, 0) + 1
            try:
                pcm = to_pcm16(raw)
            except Exception as error:  # noqa: BLE001 - count and skip broken clips
                stats["unreadable"] += 1
                print(f"skip {member}: {error}", flush=True)
                continue
            seconds = (len(pcm) - 44) / (2 * SAMPLE_RATE)
            if seconds > MAX_SECONDS:
                stats["too_long"] += 1
                continue
            stats["seconds"] += seconds
            audio = f"vnslu/{Path(row['file']).stem}.wav"
            dst.writestr(audio, pcm)
            manifest.append({"audio": audio, "reference": normalize(row["sentence"]), "turn": "final", "split": "vnslu", "source_split": row["source_split"], "intent": row.get("intent")})
            if (i + 1) % 2000 == 0:
                print(f"{i + 1}/{len(rows)} clips", flush=True)
        dst.writestr("manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in manifest))
    stats.update(clips=len(manifest), hours=round(stats["seconds"] / 3600, 2), examples=[[r["source_split"], r["reference"]] for r in manifest[:: max(len(manifest) // 15, 1)]])
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download VN-SLU and package it as an ASR dataset for kaggle_asr_train.py")
    parser.add_argument("--source", type=Path, default=Path("/tmp/vnslu"), help="Folder with data.zip and the jsonl files (downloaded if missing)")
    parser.add_argument("--out", type=Path, default=Path("/kaggle/working"))
    args, _ = parser.parse_known_args()
    download(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    stats = package(args.source, args.out / "vnslu_asr.zip")
    (args.out / "vnslu_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

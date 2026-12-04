"""Build `finetune_asr.py --extra` manifests ({"audio": wav path relative to the manifest, "text"}) for external Vietnamese speech sets.

  smarthome  Vietnamese smart-home voice commands (train/dev/test.jsonl with "sentence", "file"; wavs in audio_raw/data/audio/)
  fosd       FPT Open Speech Dataset (transcriptAll.txt "file.mp3|text|start-end"; wavs converted to wav/<stem>.wav)
"""
from __future__ import annotations

import argparse
import json
import re
import wave
from pathlib import Path

MIN_SECONDS, MAX_SECONDS = 0.5, 28.0
TAG = re.compile(r"(?<!\w)-N(ax)?\b|\\r\\n")      # FOSD noise/markup tags
JUNK = re.compile(r"[`*@()\[\]<>\\]")             # rows with these are dropped
QUESTION_ANY = re.compile(r"\b(bao nhiêu|bao giờ|mấy|gì|đâu|ai|thế nào|như thế nào|tại sao|vì sao|làm sao|có phải)\b")
QUESTION_END = re.compile(r"\b(không|chưa|hả|à|nhỉ|chứ|sao|hông|ha)( ạ| vậy| thế| em| anh| chị| bạn)?$")


def restyle(text: str) -> str:
    """Bring extra transcripts to the LifeMate style (sentence case, final punctuation, no space before punctuation);
    '' = drop the row. Case inside the sentence (names) cannot be recovered and is left as is."""
    text = " ".join(TAG.sub(" ", text).split())
    if not text or JUNK.search(text):
        return ""
    text = re.sub(r"\s+([.,?!:;])", r"\1", text)
    text = text[0].upper() + text[1:]
    if text[-1] not in ".?!":
        body = text.rstrip(",;:").lower()
        text = text.rstrip(",;:") + ("?" if QUESTION_ANY.search(body) or QUESTION_END.search(body) else ".")
    return text


def duration(path: Path) -> float:
    try:
        with wave.open(str(path)) as w:
            if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
                return -1.0
            return w.getnframes() / w.getframerate()
    except (wave.Error, EOFError, FileNotFoundError):
        return -1.0


def smarthome(root: Path) -> list:
    rows = []
    for split in ("train", "dev", "test"):
        for line in open(root / f"{split}.jsonl", encoding="utf-8"):
            r = json.loads(line)
            rows.append((Path("audio_raw/data/audio") / r["file"], r["sentence"]))
    return rows


def fosd(root: Path) -> list:
    rows = []
    for line in open(root / "transcriptAll.txt", encoding="utf-8"):
        parts = line.rstrip("\r\n").split("|")
        if len(parts) >= 2:
            rows.append((Path("wav") / (Path(parts[0]).stem + ".wav"), parts[1]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=["smarthome", "fosd"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None, help="Default: <root>/manifest.jsonl")
    parser.add_argument("--raw-text", action="store_true", help="Keep transcripts as given (default: restyle to LifeMate style)")
    args = parser.parse_args()
    rows = {"smarthome": smarthome, "fosd": fosd}[args.dataset](args.root)
    out = args.out or args.root / "manifest.jsonl"
    kept = skipped = 0
    seconds = 0.0
    with open(out, "w", encoding="utf-8") as f:
        for rel, text in rows:
            text = " ".join(text.split()) if args.raw_text else restyle(text)
            d = duration(args.root / rel)
            if not text or not MIN_SECONDS <= d <= MAX_SECONDS:
                skipped += 1
                continue
            f.write(json.dumps({"audio": rel.as_posix(), "text": text}, ensure_ascii=False) + "\n")
            kept += 1
            seconds += d
    print(f"{args.dataset}: {kept} clips ({seconds / 3600:.1f} h) -> {out}; skipped {skipped} (missing, unreadable, empty or junk text, or outside {MIN_SECONDS}-{MAX_SECONDS} s)")


if __name__ == "__main__":
    main()

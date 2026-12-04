"""Split the LifeMate train manifest into train/ and dev/ folders for train_mwer.py.

dev = the sample ids in splits/dev.txt (300 samples, 942 clips); train = all other samples
(train_fit + unseen_apps, 4.094 clips): the same split model D was trained and selected on.
Audio is symlinked, not copied.
"""
import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--train-dir", type=Path, required=True, help="folder holding train.jsonl and audio/")
parser.add_argument("--dev-ids", type=Path, required=True)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()

dev = set(args.dev_ids.read_text(encoding="utf-8").split())
rows = [line for line in (args.train_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for split in ("train", "dev"):
    folder = args.out / split
    folder.mkdir(parents=True, exist_ok=True)
    kept = [line for line in rows if (json.loads(line)["id"] in dev) == (split == "dev")]
    (folder / f"{split}.jsonl").write_text("\n".join(kept) + "\n", encoding="utf-8")
    link = folder / "audio"
    if not link.exists():
        os.symlink((args.train_dir / "audio").resolve(), link)
    print(f"{split}: {len(kept)} samples -> {folder}")

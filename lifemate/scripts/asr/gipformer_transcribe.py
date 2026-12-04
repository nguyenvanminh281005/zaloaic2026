"""Greedy-decode every user clip of a split with one Gipformer fold -> transcript cache {audio, text} (lowercase words)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lifemate.asr.gipformer import Gipformer
from lifemate.asr import change_speed, read_wav
from lifemate.data import DEFAULT_ROOT, audio_path, load_samples, read_ids, user_audios


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test"); p.add_argument("--ids", type=Path, default=None)
    p.add_argument("--checkpoint", type=Path, required=True, help="models/gipformer_mwer/fold_k/best.pt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--fold-map", type=Path, default=None, help="{audio: fold}; with --fold: only the clips this fold did not train on")
    p.add_argument("--fold", type=int, default=None)
    p.add_argument("--speed", type=float, default=1.0, help="TTA: play the audio this many times faster (lifemate.asr.change_speed)")
    a = p.parse_args()
    torch.set_num_threads(4); torch.manual_seed(42)
    gip = Gipformer.load(a.checkpoint)
    samples = load_samples(a.root, a.split, read_ids(a.ids) if a.ids else None)
    audios = list(dict.fromkeys(x for s in samples for x in user_audios(s)))
    if a.fold_map:
        fold_of = json.loads(a.fold_map.read_text())
        audios = [x for x in audios if fold_of[x] == a.fold]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for i in range(0, len(audios), a.batch_size):
            batch = audios[i:i + a.batch_size]
            waves = [torch.from_numpy(change_speed(read_wav(audio_path(a.root, a.split, x)), a.speed)) for x in batch]
            for x, t in zip(batch, gip.transcribe(waves)):
                f.write(json.dumps({"audio": x, "text": t}, ensure_ascii=False) + "\n")
    print(f"{len(audios)} clips -> {a.out}")


if __name__ == "__main__":
    main()

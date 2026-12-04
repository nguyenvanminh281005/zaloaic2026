"""Blend step 2b: Gipformer RNN-T log P(text | audio) of every candidate -> "lp_g" (mean over the given folds).

--fold-map {audio: fold}: score each clip only with the fold that did not train on it (out-of-fold dev).
Needs only torch + sentencepiece (see gipformer/features.py).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lifemate.asr.gipformer import Gipformer
from lifemate.asr import read_wav
from lifemate.asr.blend import read_rows, write_rows
from lifemate.data import DEFAULT_ROOT, audio_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test"); p.add_argument("--cands", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("models/gipformer_mwer"), help="dir with fold_k/best.pt + bpe.model")
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--fold-map", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    rows = read_rows(a.cands)
    fold_of = json.loads(a.fold_map.read_text()) if a.fold_map else None
    for f in a.folds:
        gip = Gipformer.load(a.weights / f"fold_{f}" / "best.pt")
        for row in rows:
            if fold_of is not None and fold_of[row["audio"]] != f:
                continue
            wave = torch.from_numpy(read_wav(audio_path(a.root, a.split, row["audio"])))
            for c, lp in zip(row["cands"], gip.log_prob(wave, [c["gip"] for c in row["cands"]])):
                c.setdefault("lp_g_folds", {})[str(f)] = lp
        del gip
        torch.cuda.empty_cache()
        print(f"fold {f} done", flush=True)
    for row in rows:
        for c in row["cands"]:
            v = list(c["lp_g_folds"].values()); c["lp_g"] = sum(v) / len(v)
    write_rows(a.out, rows)


if __name__ == "__main__":
    main()

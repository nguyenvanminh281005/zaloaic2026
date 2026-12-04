"""Combine per-fold Gipformer transcripts into one: for each clip, among the distinct fold hypotheses pick the one with
the highest mean RNN-T log P(text | audio) over all fold models (ensemble rescoring of the union of greedy outputs).
Clips where all folds agree are copied without scoring. Output rows: {audio, text, n_distinct, lp (if scored)}."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from lifemate.asr.gipformer import Gipformer
from lifemate.asr import read_wav
from lifemate.data import DEFAULT_ROOT, audio_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="public_test")
    p.add_argument("--hyps", type=Path, nargs="+", required=True, help="per-fold transcripts, same clips")
    p.add_argument("--weights", type=Path, default=Path("models/gipformer_mwer"))
    p.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    per = [{r["audio"]: r["text"] for r in map(json.loads, open(h, encoding="utf-8"))} for h in a.hyps]
    audios = list(per[0])
    assert all(set(d) == set(audios) for d in per), "fold transcripts cover different clips"
    cands = {x: list(dict.fromkeys(d[x] for d in per)) for x in audios}
    todo = [x for x in audios if len(cands[x]) > 1]
    lps = {x: [0.0] * len(cands[x]) for x in todo}
    for f in a.folds:
        gip = Gipformer.load(a.weights / f"fold_{f}" / "best.pt")
        for x in todo:
            wave = torch.from_numpy(read_wav(audio_path(a.root, a.split, x)))
            for i, lp in enumerate(gip.log_prob(wave, cands[x])):
                lps[x][i] += lp / len(a.folds)
        del gip; torch.cuda.empty_cache()
        print(f"fold {f} done", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fo:
        for x in audios:
            row = {"audio": x, "text": cands[x][0], "n_distinct": len(cands[x])}
            if x in lps:
                i = max(range(len(cands[x])), key=lambda j: lps[x][j])
                row.update(text=cands[x][i], lp=round(lps[x][i], 3))
            fo.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(audios)} clips, {len(todo)} with disagreement -> {a.out}")


if __name__ == "__main__":
    main()

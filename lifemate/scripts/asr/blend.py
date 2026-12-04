"""Blend step 3: merge the scored candidates and write the blended transcript cache.

apply: asr_blend.py apply --scores c_w.jsonl c_g.jsonl c_l.jsonl --w W.jsonl --out out.jsonl   (default beta 1.5, tau 2, gamma 1)
tune:  asr_blend.py tune  --scores ... --w dev__W.jsonl --out prefix --gammas 0 0.5 1   (grid on dev + 2-fold CV)
Without an LM score file use --gamma 0 (dev best was beta 1, tau 2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lifemate.asr import edit_distance, normalize_text
from lifemate.asr.blend import DEFAULT_WEIGHTS, combine, filter_cands, merge_scores
from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_samples, load_transcripts, read_ids, user_audios


def write(path, out) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps({"audio": a, "text": t}, ensure_ascii=False) + "\n" for a, t in out.items()), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["tune", "apply"])
    p.add_argument("--scores", type=Path, nargs="+", required=True, help="scored candidate files (Whisper, Gipformer[, LM])")
    p.add_argument("--w", type=Path, required=True); p.add_argument("--out", required=True)
    p.add_argument("--beta", type=float, default=DEFAULT_WEIGHTS["beta"]); p.add_argument("--tau", type=float, default=DEFAULT_WEIGHTS["tau"])
    p.add_argument("--gamma", type=float, default=DEFAULT_WEIGHTS["gamma"]); p.add_argument("--gammas", type=float, nargs="+", default=[0.0])
    p.add_argument("--no-keep-numbers", action="store_true", help="also allow Gipformer swaps that touch numbers")
    p.add_argument("--srcs", nargs="+", default=["gip", "tta"])
    p.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    a = p.parse_args()
    W = load_transcripts(a.w)
    merged = merge_scores(a.scores)
    rows = {k: filter_cands(W[k], merged[k], not a.no_keep_numbers, a.srcs) for k in W}
    if a.mode == "apply":
        out = {k: combine(W[k], rows[k], a.beta, a.tau, a.gamma) for k in W}
        write(a.out, out)
        print(f"{sum(out[k] != W[k] for k in W)}/{len(W)} clips changed -> {a.out}")
        return
    samples = load_samples(DEFAULT_ROOT, "train", read_ids(a.ids))
    gold = gold_transcripts(samples)
    groups = [list(user_audios(s)) for s in samples]
    ref = {k: normalize_text(gold[k], True) for k in W}
    n0 = sum(len(r) for r in ref.values())

    def errs(audios, beta, tau, gamma):
        return sum(edit_distance(ref[k], normalize_text(combine(W[k], rows[k], beta, tau, gamma), True)) for k in audios)

    betas = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
    taus = [-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 5.0, 8.0]
    allaud = [k for g in groups for k in g]
    grid = {(b, t, g): errs(allaud, b, t, g) for g in a.gammas for b in betas for t in taus}
    for g in a.gammas:
        for b in betas:
            print(f"gamma {g:4} beta {b:4}: " + "  ".join(f"{t:+.0f}:{100 * grid[(b, t, g)] / n0:.2f}" for t in taus), flush=True)
    best = min(grid, key=grid.get)
    print(f"base {100 * errs(allaud, 0, 1e9, 0) / n0:.2f}  best beta {best[0]} tau {best[1]} gamma {best[2]}: {100 * grid[best] / n0:.2f}")
    idx = np.random.default_rng(0).permutation(len(groups)); half = [idx[: len(idx) // 2], idx[len(idx) // 2:]]
    cv = 0
    for k in range(2):
        tr = [x for i in half[k] for x in groups[i]]; te = [x for i in half[1 - k] for x in groups[i]]
        bt = min(grid, key=lambda bt: errs(tr, *bt))
        cv += errs(te, *bt)
        print(f"fold {k}: picked {bt}")
    print(f"CV 2-fold: {100 * cv / n0:.2f}")
    write(f"{a.out}_best.jsonl", {k: combine(W[k], rows[k], *best) for k in W})
    json.dump({"grid": {f"{b}|{t}|{g}": 100 * e / n0 for (b, t, g), e in grid.items()}, "best": best}, open(f"{a.out}_grid.json", "w"), indent=1)


if __name__ == "__main__":
    main()

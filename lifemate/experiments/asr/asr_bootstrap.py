"""Paired bootstrap of normalized WER between transcript caches on a labelled split (resampling samples, not clips)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lifemate.asr import edit_distance, normalize_text
from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_samples, load_transcripts, read_ids, user_audios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    parser.add_argument("--base", type=Path, required=True, help="Reference transcript cache")
    parser.add_argument("--other", type=Path, nargs="+", required=True)
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    samples = load_samples(args.root, "train", read_ids(args.ids))
    gold = gold_transcripts(samples)
    caches = [load_transcripts(p) for p in [args.base, *args.other]]
    edits = np.zeros((len(caches), len(samples)))
    words = np.zeros(len(samples))
    for j, s in enumerate(samples):
        for a in user_audios(s):
            ref = normalize_text(gold[a], canonical=True)
            words[j] += len(ref)
            for i, c in enumerate(caches):
                edits[i, j] += edit_distance(ref, normalize_text(c[a], canonical=True))
    rng = np.random.default_rng(args.seed)
    idx = rng.integers(0, len(samples), size=(args.n, len(samples)))
    base = 100 * edits[0].sum() / words.sum()
    print(f"{args.base.stem}: {base:.2f}%")
    for i, p in enumerate(args.other, 1):
        diff = 100 * (edits[i][idx].sum(1) - edits[0][idx].sum(1)) / words[idx].sum(1)
        lo, hi = np.percentile(diff, [2.5, 97.5])
        clips_better = clips_worse = 0
        for s in samples:
            for a in user_audios(s):
                ref = normalize_text(gold[a], canonical=True)
                d = edit_distance(ref, normalize_text(caches[i][a], canonical=True)) - edit_distance(ref, normalize_text(caches[0][a], canonical=True))
                clips_better += d < 0
                clips_worse += d > 0
        print(f"{p.stem}: {100 * edits[i].sum() / words.sum():.2f}%  diff {100 * (edits[i].sum() - edits[0].sum()) / words.sum():+.2f}  CI [{lo:+.2f}, {hi:+.2f}]  clips better/worse {clips_better}/{clips_worse}")


if __name__ == "__main__":
    main()

"""Blend step 1: candidates = W + every single-region swap toward the Gipformer folds and/or PhoWhisper TTA speeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lifemate.asr import consensus
from lifemate.asr.blend import candidates, slot_candidates, write_rows
from lifemate.data import load_transcripts


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--w", type=Path, default=None, help="base PhoWhisper transcript cache (soup + TTA7); default: TTA vote of --tta")
    p.add_argument("--w-out", type=Path, default=None, help="write the W built from --tta here (the plain TTA7 transcript)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gip", type=Path, nargs="*", default=[], help="Gipformer transcript caches, one per fold")
    p.add_argument("--tta", type=Path, default=None, help="TTA cache rows {audio, speed, text} (asr_tta.py cache)")
    p.add_argument("--slots", action="store_true", help="regions = disagreement slots shared by all hypotheses (slot_candidates)")
    a = p.parse_args()
    tta = {}
    if a.tta:
        for line in open(a.tta, encoding="utf-8"):
            r = json.loads(line)
            tta.setdefault(r["audio"], []).append(r["text"])
    if a.w:
        W = load_transcripts(a.w)
    else:  # same vote as transcribe.py --tta: the cache keeps the speeds in order 1.0, 0.85, ..., 1.15
        assert tta, "--w or --tta is required"
        W = {k: consensus(v) for k, v in tta.items()}
        if a.w_out:
            write_rows(a.w_out, [{"audio": k, "text": t} for k, t in W.items()])
    alts = {k: [] for k in W}
    for path in a.gip:
        for k, t in load_transcripts(path).items():
            if k in alts:
                alts[k].append(("gip", t))
    for k, texts in tta.items():
        if k in alts:
            alts[k] += [("tta", t) for t in texts]
    make = slot_candidates if a.slots else candidates
    rows = [{"audio": k, "cands": make(W[k], alts[k])} for k in W]
    write_rows(a.out, rows)
    n = sum(len(r["cands"]) - 1 for r in rows)
    print(f"{len(rows)} clips, {n} swap candidates ({n / len(rows):.2f}/clip) -> {a.out}")


if __name__ == "__main__":
    main()

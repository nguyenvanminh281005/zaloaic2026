"""Paired comparison of two scored runs on the same ids.

    python3 tools/compare.py A_scores.json B_scores.json [--names A B]

Takes the preds_gold_scores.json files that `lifemate.py llm` writes for a train run. Prints both means, the paired bootstrap 95% CI of
B - A, how many samples each side wins, and the means on the samples whose gold calls ask for missing information or are conditional.
"""
import argparse
import json
import random


def load(path):
    return {s["id"]: s for s in json.load(open(path, encoding="utf-8"))["per_sample"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    args = ap.parse_args()
    A, B = load(args.a), load(args.b)
    ids = sorted(set(A) & set(B))
    na, nb = args.names
    d = [B[i]["score"] - A[i]["score"] for i in ids]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
    mean = lambda R, sel=ids: 100 * sum(R[i]["score"] for i in sel) / max(len(sel), 1)
    print(f"n={len(ids)} | {na} {mean(A):.2f} -> {nb} {mean(B):.2f} | diff {100 * sum(d) / len(d):+.2f}  CI95 [{100 * boot[125]:+.2f}, {100 * boot[4875]:+.2f}]")
    print(f"{nb} better on {sum(x > 1e-9 for x in d)} samples | {na} better on {sum(x < -1e-9 for x in d)} | equal on {sum(abs(x) <= 1e-9 for x in d)}")
    perfect = lambda R, i: R[i]["score"] > 0.999
    print(f"perfect: only {na} {sum(perfect(A, i) and not perfect(B, i) for i in ids)} | only {nb} {sum(perfect(B, i) and not perfect(A, i) for i in ids)} | both {sum(perfect(A, i) and perfect(B, i) for i in ids)}")
    for key, label in (("ask", "gold asks for missing info"), ("conditional", "conditional request"), ("empty_gold", "gold is empty")):
        sel = [i for i in ids if A[i].get(key)]
        if sel:
            print(f"  {label}: n={len(sel)}  {na} {mean(A, sel):.1f}  {nb} {mean(B, sel):.1f}")


if __name__ == "__main__":
    main()

"""What does the ASR cost? Compares two scored runs of the same model on the same ids: gold transcripts (preds_gold) and the friend's ASR
transcripts (preds_asr), both written by `run.sh asr_dev LABEL`.

    python3 tools/asr_gap.py outputs/asrgap_LABEL --asr inputs/asr_dev.json --data data [--examples 25]

Prints: the score with gold transcripts, with ASR, the paired difference with its bootstrap 95% interval; the same by group; the score by how
wrong the transcript is (word error rate of the final request plus the history turns); the samples that lost the most with both texts and both
call lists (they hold competition transcripts: look at them here, do not share them).
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lifemate as L  # noqa: E402


def load_scores(d, name):
    return {s["id"]: s for s in json.load(open(os.path.join(d, f"preds_{name}_scores.json"), encoding="utf-8"))["per_sample"]}


def load_preds(d, name):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(d, f"preds_{name}.jsonl"), encoding="utf-8"))}


def texts(row, asr):
    """(reference, hypothesis) of the final request and of every user turn in the history."""
    sid = row["id"]
    refs, hyps = [row.get("audio_text", "")], [asr.get(f"{sid}#final", "")]
    for i, h in enumerate(row["history"]):
        if h["role"] == "user":
            refs.append(h.get("audio_text", ""))
            hyps.append(asr.get(f"{sid}#h{i}", ""))
    return refs, hyps


def calls(r):
    return " ; ".join(c["name"] + json.dumps(c["arguments"], ensure_ascii=False)[:90] for c in r["tool_calls"]) or "(no call)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--asr", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--examples", type=int, default=25)
    a = ap.parse_args()
    G, A = load_scores(a.dir, "gold"), load_scores(a.dir, "asr")
    PG, PA = load_preds(a.dir, "gold"), load_preds(a.dir, "asr")
    asr = json.load(open(a.asr, encoding="utf-8"))["text"]
    rows = {r["id"]: r for r in L.load_rows(a.data)}
    ids = sorted(set(G) & set(A))
    mean = lambda R, sel: 100 * sum(R[i]["score"] for i in sel) / max(len(sel), 1)
    d = [A[i]["score"] - G[i]["score"] for i in ids]
    rng = random.Random(0)
    boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(5000))
    print(f"n={len(ids)} samples (dev: clips the ASR never heard)")
    print(f"gold transcripts {mean(G, ids):.2f} | ASR transcripts {mean(A, ids):.2f} | ASR costs {100 * sum(d) / len(d):+.2f}  CI95 [{100 * boot[125]:+.2f}, {100 * boot[4875]:+.2f}]")
    print(f"ASR better on {sum(x > 1e-9 for x in d)} samples | gold better on {sum(x < -1e-9 for x in d)} | equal on {sum(abs(x) <= 1e-9 for x in d)}")
    perfect = lambda R, i: R[i]["score"] > 0.999
    print(f"perfect (score 1): gold {sum(perfect(G, i) for i in ids)} | ASR {sum(perfect(A, i) for i in ids)} | both {sum(perfect(G, i) and perfect(A, i) for i in ids)}")
    print("\n== by group (gold -> ASR)")
    for key, label in (("ask", "gold asks for missing info"), ("conditional", "conditional request"), ("empty_gold", "gold is empty"),
                       ("history", "has history turns")):
        sel = [i for i in ids if G[i].get(key)]
        if sel:
            print(f"  {label:30s} n={len(sel):3d}  {mean(G, sel):6.1f} -> {mean(A, sel):6.1f}  ({mean(A, sel) - mean(G, sel):+.1f})")
    wer = {}
    for i in ids:
        refs, hyps = texts(rows[i], asr)
        wer[i] = L._wer(refs, hyps)
    allw = L._wer(*[sum((texts(rows[i], asr)[k] for i in ids), []) for k in (0, 1)])
    fin = L._wer([rows[i].get("audio_text", "") for i in ids], [asr.get(f"{i}#final", "") for i in ids])
    print(f"\n== word error rate of the ASR on these samples: final request {100 * fin:.1f}%, final + history {100 * allw:.1f}%")
    print("   score by how wrong the transcript is (WER of the final request + history turns of the sample)")
    for lo, hi, name in ((0, 1e-9, "exact (WER 0)"), (1e-9, 0.1, "WER up to 10%"), (0.1, 0.25, "WER 10-25%"), (0.25, 9, "WER above 25%")):
        sel = [i for i in ids if lo <= wer[i] < hi]
        if sel:
            print(f"  {name:16s} n={len(sel):3d}  gold {mean(G, sel):6.1f} -> ASR {mean(A, sel):6.1f}  ({mean(A, sel) - mean(G, sel):+.1f})")
    worse = sorted((i for i in ids if A[i]["score"] < G[i]["score"] - 1e-9), key=lambda i: A[i]["score"] - G[i]["score"])
    kinds = {"ASR empty": 0, "asked instead of acting": 0, "acted instead of asking": 0, "other tool or arguments": 0}
    for i in worse:
        g, p = PG[i]["tool_calls"], PA[i]["tool_calls"]
        gn, pn = [c["name"] for c in g], [c["name"] for c in p]
        if not p:
            kinds["ASR empty"] += 1
        elif "sys.ask_missing_info" in pn and "sys.ask_missing_info" not in gn:
            kinds["asked instead of acting"] += 1
        elif "sys.ask_missing_info" in gn and "sys.ask_missing_info" not in pn:
            kinds["acted instead of asking"] += 1
        else:
            kinds["other tool or arguments"] += 1
    print(f"\n== {len(worse)} samples lose with ASR: " + ", ".join(f"{k} {v}" for k, v in kinds.items()))
    print(f"\n== the {min(a.examples, len(worse))} largest losses")
    for i in worse[:a.examples]:
        refs, hyps = texts(rows[i], asr)
        print(f"\n[{i}] score {G[i]['score']:.2f} -> {A[i]['score']:.2f}   WER {100 * wer[i]:.0f}%")
        print(f"   said : {refs[0][:200]}\n   heard: {hyps[0][:200]}")
        print(f"   gold transcript -> {calls(PG[i])[:260]}\n   ASR transcript  -> {calls(PA[i])[:260]}")


if __name__ == "__main__":
    main()

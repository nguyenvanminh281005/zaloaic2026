"""Two public runs side by side, no labels needed: where did the calls change when only the ASR transcripts changed?

    python3 tools/public_diff.py outputs/public_sft_lam0.75 outputs/public_sft_lam0.75_asr_large [--names medium large] [--examples 20] [--out FILE]

Each argument is a run folder with preds_pub.jsonl (the `transcript` of every sample is in it). Prints: samples with different calls, how many
are empty or ask a question in each run, the calls to the 34 tools that exist only in public_test, and examples of changed samples with both
transcripts and both call lists. There is no public label: this says what moved, not which side is right. The examples hold competition
transcripts: read them here, do not share them.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lifemate as L  # noqa: E402

ASK = "sys.ask_missing_info"


def load(d):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(d, "preds_pub.jsonl"), encoding="utf-8"))}


def fmt(calls):
    return "; ".join(f"{c['name']}{json.dumps(c.get('arguments') or {}, ensure_ascii=False)}" for c in calls) or "(none)"


def key(calls):
    return json.dumps([(c["name"], c.get("arguments") or {}) for c in calls], sort_keys=True, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--names", nargs=2, default=["A", "B"])
    ap.add_argument("--examples", type=int, default=20)
    ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    ap.add_argument("--out")
    x = ap.parse_args()
    A, B = load(x.a), load(x.b)
    ids = sorted(set(A) & set(B))
    na, nb = x.names
    cat = L.load_catalog(x.data, "public_test")
    train_tools = {c["name"] for r in L.load_rows(x.data) for c in r["label"]["tool_calls"]}
    new_tools = {t for t in cat if t not in train_tools and t != ASK}
    lines = [f"{len(ids)} samples in both runs"]
    changed = [i for i in ids if key(A[i]["tool_calls"]) != key(B[i]["tool_calls"])]
    lines.append(f"calls differ on {len(changed)} samples ({100 * len(changed) / len(ids):.1f}%); the same ASR with the same model differs on about 5% by vLLM nondeterminism alone")
    changed_asr = [i for i in ids if A[i].get("transcript") != B[i].get("transcript")]
    lines.append(f"final transcript differs on {len(changed_asr)} samples; of those the calls differ on {len(set(changed_asr) & set(changed))}")
    for name, R in ((na, A), (nb, B)):
        empty = sum(1 for i in ids if not R[i]["tool_calls"])
        ask = sum(1 for i in ids if any(c["name"] == ASK for c in R[i]["tool_calls"]))
        new = sum(1 for i in ids if any(c["name"] in new_tools for c in R[i]["tool_calls"]))
        ncalls = sum(len(R[i]["tool_calls"]) for i in ids)
        stalled = sum(1 for i in ids if R[i].get("stalled_out"))
        lines.append(f"  {name:10s} empty {empty:4d} | with a question {ask:4d} | calls {ncalls:5d} | samples calling a public-only tool {new:4d} | stalled {stalled}")
    lines.append(f"\nexamples of changed samples (first {x.examples}, those whose transcripts differ first):")
    order = [i for i in changed if i in set(changed_asr)] + [i for i in changed if i not in set(changed_asr)]
    for i in order[:x.examples]:
        lines += [f"-- {i}",
                  f"   {na:8s} text: {A[i].get('transcript', '')[:160]}", f"   {nb:8s} text: {B[i].get('transcript', '')[:160]}",
                  f"   {na:8s} calls: {fmt(A[i]['tool_calls'])[:300]}", f"   {nb:8s} calls: {fmt(B[i]['tool_calls'])[:300]}"]
    text = "\n".join(lines)
    print(text)
    if x.out:
        with open(x.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()

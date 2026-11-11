"""What would moneyguard.py have changed, and what would that have scored?  CPU only, no model.

    python3 tools/moneyguard_eval.py gold
        replay the GOLD calls of every train row with the guard in front of each call: a changed call is one the guard would have broken
        when the model was right (must be 0); also prints how many template rows the guard decided and whether it agreed with gold.
    python3 tools/moneyguard_eval.py preds outputs/asrgap_X/preds_gold.jsonl [--asr inputs/asr_dev_medium_holdout.json]
        replay the calls of a run with the guard (request text: the label's audio_text, or the ASR text with --asr), score every sample again
        with the scorer and print before / after. Exact for the changes made here (an account or a source): no later call reads them.
"""
import argparse
import copy
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import lifemate as L  # noqa: E402
from moneyguard import MoneyGuard  # noqa: E402

DATA = os.path.join(ROOT, "data")


def replay(sid, calls, text, guard=True):
    env = L.tool_env(DATA, sid)
    g = MoneyGuard(text) if guard else None
    notes, out = [], []
    for c in calls:
        c = copy.deepcopy(c)
        if g:
            notes += g.apply(c, env.log)
        env.call(c.get("name", ""), c.get("arguments") or {})
        out.append(c)
    return env.get_tool_calls(), env.get_state_hash(), notes, g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gold", "preds"])
    ap.add_argument("preds", nargs="?")
    ap.add_argument("--asr")
    a = ap.parse_args()
    rows = {r["id"]: r for r in L.load_rows(DATA)}
    if a.mode == "gold":
        changed, decided = [], 0
        for sid, r in rows.items():
            _, _, notes, g = replay(sid, r["label"]["tool_calls"], r["audio_text"])
            decided += bool(g.choice) or any(c["name"] == "bill_payment.pay" for c in r["label"]["tool_calls"]) and g.bill_rule
            if notes:
                changed.append((sid, notes, r["audio_text"][:120]))
        print(f"{len(rows)} train rows: the guard fired on {decided} template rows and changed {len(changed)} gold calls")
        for x in changed:
            print("  CHANGED", *x)
        return
    preds = [json.loads(l) for l in open(a.preds, encoding="utf-8")]
    asr = json.load(open(a.asr, encoding="utf-8"))["text"] if a.asr else None
    cat = L.load_catalog(DATA)
    before = after = 0.0
    lines = []
    for p in preds:
        r = rows[p["id"]]
        text = asr[f"{p['id']}#final"] if asr else r["audio_text"]
        gold_calls, gold_hash, _, _ = replay(p["id"], r["label"]["tool_calls"], "", guard=False)
        s0 = L.score_one(p["tool_calls"], p["state_hash"], r["label"]["tool_calls"], gold_hash, cat)[0]
        calls, h, notes, _ = replay(p["id"], p["tool_calls"], text)
        s1 = L.score_one(calls, h, r["label"]["tool_calls"], gold_hash, cat)[0] if notes else s0
        before += s0
        after += s1
        if notes:
            lines.append(f"  {'BETTER' if s1 > s0 else 'WORSE' if s1 < s0 else 'SAME'} {p['id']} {s0:.2f} -> {s1:.2f} | {'; '.join(notes)} | {text[:110]}")
    n = len(preds)
    print(f"{n} samples; the guard changed {len(lines)}; score {100 * before / n:.2f} -> {100 * after / n:.2f} ({100 * (after - before) / n:+.2f})")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

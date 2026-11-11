"""What would a code-side change (a rule, a guard, a filter option) have scored on a recorded dev run?  CPU only, no model.

    python3 tools/replay_eval.py --preds outputs/vote_v6_synth1/D_e8_tta_g/preds_asr.jsonl --asr inputs/asr_dev_D_e8_tta.json --opt_keep_said
    python3 tools/replay_eval.py --preds outputs/asrgap_X/preds_gold.jsonl --no_code_guards --opt_keep_said     (a gold-text run without the guards)

Feeds the recorded raw model outputs of the run back through the CURRENT lifemate.py Episode (ReplayBackend) twice: with the run's own
flags (base; it must reproduce the recorded calls, reported as drift) and with the extra flags given here. Scores both with the scorer.
Exact while the change does not alter what the model reads afterwards; when it does (e.g. a read call that now returns a filtered list),
the later recorded outputs are replayed against a chat the model never saw, so the number is an estimate: such samples are listed.
The dev setup of run.sh devasr: --pool unseen --select dev.txt --exclude hold_for_dev.txt, en4, 3 shots, opt_filter 0.2, guards, rules.
"""
import argparse
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import lifemate as L  # noqa: E402

DATA = os.path.join(ROOT, "data")
S = os.path.join(ROOT, "inputs", "splits")


def run(recs, rows, cat, a, **extra):
    ns = types.SimpleNamespace(data=DATA, split="train", mode="asr" if a.asr else "gold", asr=a.asr, lang="en4", shots=3, opt_filter=0.2, guards=True,
                               rules=True, pool="unseen", select=os.path.join(S, "dev.txt"), exclude=os.path.join(S, "hold_for_dev.txt"),
                               timeguard=not a.no_code_guards, moneyguard=not a.no_code_guards, **extra)
    eps = L.make_episodes(ns, rows, cat, sorted(recs))
    L.run_agent(eps, L.ReplayBackend(recs), "replay")
    return {e.item["id"]: (e.env.get_tool_calls(), e.env.get_state_hash(), e) for e in eps}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--asr", help="the transcripts of the run (none: gold text)")
    ap.add_argument("--no_code_guards", action="store_true", help="the recorded run had no time/money guards")
    ap.add_argument("--opt_keep_said", action="store_true")
    ap.add_argument("--recheck", action="store_true")
    ap.add_argument("--name_hint", action="store_true")
    a = ap.parse_args()
    rows = {r["id"]: r for r in L.load_rows(DATA)}
    cat = L.load_catalog(DATA)
    recs = {r["id"]: r for r in (json.loads(l) for l in open(a.preds, encoding="utf-8"))}
    extra = {k: True for k in ("opt_keep_said", "recheck", "name_hint") if getattr(a, k)}
    base, new = run(recs, rows, cat, a), run(recs, rows, cat, a, **extra)
    drift = [i for i in recs if base[i][0] != recs[i]["tool_calls"]]
    tot0 = tot1 = 0.0
    lines = []
    for i in sorted(recs):
        gold = rows[i]["label"]["tool_calls"]
        env = L.tool_env(DATA, i)
        for c in gold:
            env.call(c["name"], c.get("arguments") or {})
        gh = env.get_state_hash()
        s0 = L.score_one(base[i][0], base[i][1], gold, gh, cat)[0]
        s1 = L.score_one(new[i][0], new[i][1], gold, gh, cat)[0]
        tot0 += s0
        tot1 += s1
        if new[i][0] != base[i][0]:
            diff = [c for c in new[i][0] if c not in base[i][0]]
            lines.append(f"  {'BETTER' if s1 > s0 else 'WORSE' if s1 < s0 else 'SAME  '} {i} {s0:.2f} -> {s1:.2f} | {json.dumps(diff, ensure_ascii=False)[:230]}")
    n = len(recs)
    print(f"{n} samples, flags {sorted(extra) or 'none'}; base replay drift from the recorded calls: {len(drift)} {drift[:8]}")
    hinted = [i for i in sorted(recs) if getattr(new[i][2], "name_hinted", 0)]
    if a.name_hint:  # a hint changes what the model reads next: the recorded outputs after it are not what it would write, so only count
        print(f"--name_hint would fire on {len(hinted)} samples (score after it needs a GPU run): "
              + ", ".join(f"{i} ({base[i][2].transcript[:60]})" for i in hinted[:12]))
    print(f"score {100 * tot0 / n:.2f} -> {100 * tot1 / n:.2f} ({100 * (tot1 - tot0) / n:+.2f}); calls changed on {len(lines)} samples")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

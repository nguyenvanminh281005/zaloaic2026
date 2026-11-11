"""What would timeguard.py have changed, and what would that have scored?  CPU only, no model.

    python3 tools/timeguard_eval.py gold [--ids inputs/splits/dev.txt]
        apply the guard to the GOLD calls of train rows: every call it changes is a call it would have broken when the model was right.
    python3 tools/timeguard_eval.py preds outputs/eval_X/dev/preds_gold.jsonl [--asr inputs/asr_dev.json]
        apply the guard to the calls a run made (request text: the labels' audio_text, or the ASR text with --asr), run the changed samples again
        in a fresh ToolEnv, score them with the same scorer and print before and after. Needs the scores file next to it (preds_gold.jsonl -> preds_gold_scores.json).
    python3 tools/timeguard_eval.py public outputs/public_sft_lam0.75/preds_pub.jsonl
        no labels: lists every change the guard would make to a public run (for reading), with the ASR text.

    python3 tools/timeguard_eval.py fixed outputs/eval_X_timeguard/dev/preds_gold.jsonl --ref outputs/eval_X/dev/preds_gold.jsonl
        after a real run with --timeguard: the samples whose preds carry time_fixed, their score there and in the reference run, and the rest of the
        samples (which only differ by vLLM nondeterminism: the noise to read the first group against).

The replay runs the logged calls of a sample again in order. It is exact for the changes made here (a time argument); a call whose result the
model read and used later would differ in a real run, so a real run with --timeguard (bash eval_variant.sh LABEL --timeguard) is the final test.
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
from timeguard import TimeGuard  # noqa: E402


def request_text(row, asr):
    return asr[f"{row['id']}#final"] if asr else row.get("audio_text", "")


def cmd_gold(a, rows):
    ids = sorted(L.read_ids(a.ids)) if a.ids else sorted(rows)
    changed, calls, acted = [], 0, 0
    for i in ids:
        r = rows[i]
        g = TimeGuard(r["context"]["current_time"])
        for c in r["label"]["tool_calls"]:
            calls += 1
            c2 = copy.deepcopy(c)
            notes = g.apply(c2, r["audio_text"])
            if notes:
                changed.append((i, notes, r["audio_text"]))
    print(f"{len(ids)} samples, {calls} gold calls, the guard changed {len(changed)} of them")
    for i, notes, text in changed:
        print(f"  BROKE {i}: {'; '.join(notes)} | {text[:140]}")


def replay(data, split, row, calls):
    env = L.tool_env(data, row["id"], split)
    for c in calls:
        env.call(c["name"], c["arguments"])
    return env


def cmd_preds(a, rows, cat):
    preds = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    base = os.path.splitext(a.path)[0] + "_scores.json"
    old = {s["id"]: s["score"] for s in json.load(open(base, encoding="utf-8"))["per_sample"]} if os.path.exists(base) else {}
    asr = json.load(open(a.asr, encoding="utf-8"))["text"] if a.asr else None
    total_old = total_new = 0.0
    changed, replay_bad = [], 0
    for p in preds:
        r = rows[p["id"]]
        gold = r["label"]["tool_calls"]
        genv = replay(a.data, "train", r, gold)
        ghash = genv.get_state_hash()
        g = TimeGuard(r["context"]["current_time"])
        calls = copy.deepcopy(p["tool_calls"])
        notes = [n for c in calls for n in g.apply(c, request_text(r, asr))]
        s_old = old.get(p["id"], L.score_one(p["tool_calls"], p["state_hash"], gold, ghash, cat)[0])
        s_new = s_old
        if notes:
            if replay(a.data, "train", r, p["tool_calls"]).get_state_hash() != p["state_hash"]:
                replay_bad += 1  # the replay does not reproduce the original run for this sample: its numbers are not trusted
            env = replay(a.data, "train", r, calls)
            s_new = L.score_one(calls, env.get_state_hash(), gold, ghash, cat)[0]
            changed.append((p["id"], notes, s_old, s_new, request_text(r, asr)))
        total_old += s_old
        total_new += s_new
    n = len(preds)
    print(f"{n} samples; the guard changed {len(changed)}; score {100 * total_old / n:.2f} -> {100 * total_new / n:.2f} ({100 * (total_new - total_old) / n:+.2f})")
    better = sum(1 for c in changed if c[3] > c[2] + 1e-9)
    worse = sum(1 for c in changed if c[3] < c[2] - 1e-9)
    print(f"  of the changed samples: better {better}, worse {worse}, same {len(changed) - better - worse}; replay did not reproduce the original hash for {replay_bad}")
    for i, notes, so, sn, text in changed:
        tag = "BETTER" if sn > so + 1e-9 else "WORSE " if sn < so - 1e-9 else "same  "
        print(f"  {tag} {i} {so:.2f} -> {sn:.2f} | {'; '.join(notes)} | {text[:110]}")


def cmd_public(a, rows):
    asr = json.load(open(a.asr, encoding="utf-8"))["text"] if a.asr else None
    prows = {r["id"]: r for r in L.load_rows(a.data, "public_test")}
    preds = [json.loads(l) for l in open(a.path, encoding="utf-8") if l.strip()]
    n_changed = 0
    for p in preds:
        r = prows[p["id"]]
        g = TimeGuard(r["context"]["current_time"])
        text = p.get("transcript") or (asr or {}).get(f"{p['id']}#final", "")
        calls = copy.deepcopy(p["tool_calls"])
        notes = [x for c in calls for x in g.apply(c, text)]
        if notes:
            n_changed += 1
            print(f"{p['id']} | {'; '.join(notes)}\n    {text[:200]}")
    print(f"\n{len(preds)} public samples; the guard would change {n_changed}")


def cmd_fixed(a):
    def load(path):
        preds = {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8") if l.strip()}
        scores = {s["id"]: s["score"] for s in json.load(open(os.path.splitext(path)[0] + "_scores.json", encoding="utf-8"))["per_sample"]}
        return preds, scores
    new, sn = load(a.path)
    _, sr = load(a.ref)
    ids = sorted(set(sn) & set(sr))
    fixed = [i for i in ids if new[i].get("time_fixed")]
    rest = [i for i in ids if i not in set(fixed)]
    mean = lambda S, sel: 100 * sum(S[i] for i in sel) / max(len(sel), 1)
    print(f"{len(ids)} samples; time_fixed on {len(fixed)}")
    for label, sel in (("fixed", fixed), ("rest", rest)):
        if sel:
            better = sum(sn[i] > sr[i] + 1e-9 for i in sel)
            worse = sum(sn[i] < sr[i] - 1e-9 for i in sel)
            print(f"  {label:6s} n={len(sel):3d}  ref {mean(sr, sel):6.2f} -> new {mean(sn, sel):6.2f} ({mean(sn, sel) - mean(sr, sel):+6.2f})  better on {better}, worse on {worse};"
                  f" effect on the whole set {100 * (sum(sn[i] for i in sel) - sum(sr[i] for i in sel)) / len(ids):+.2f} points")
    for i in fixed:
        print(f"  {i} ref {sr[i]:.2f} -> new {sn[i]:.2f} | {'; '.join(new[i]['time_fixed'])} | {new[i].get('transcript', '')[:100]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gold", "preds", "public", "fixed"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--ids")
    ap.add_argument("--ref", help="fixed: the reference run's preds_gold.jsonl")
    ap.add_argument("--asr")
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    a = ap.parse_args()
    if a.mode == "public":
        return cmd_public(a, None)
    if a.mode == "fixed":
        return cmd_fixed(a)
    rows = {r["id"]: r for r in L.load_rows(a.data)}
    if a.mode == "gold":
        return cmd_gold(a, rows)
    cmd_preds(a, rows, L.load_catalog(a.data))


if __name__ == "__main__":
    main()

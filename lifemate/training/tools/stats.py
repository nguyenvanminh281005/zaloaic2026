"""Behaviour statistics of a predictions file, without any label.

    python3 tools/stats.py PREDS.jsonl [PREDS2.jsonl ...] --split public_test|train [--data data] [--label NAME]

Replays every sample's submitted calls through a fresh ToolEnv (the same calls the submission holds) to see what the tools answered, and
counts the guard events the run recorded. Several files are merged (shards of one run). Output is printed and, with --out, written to a file.
"""
import argparse
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import lifemate as L  # noqa: E402


def is_empty(res):
    if not isinstance(res, dict) or res.get("ok") is not True:
        return False
    if res.get("done") is False:
        return True
    lists = [v for v in res.values() if isinstance(v, list)]
    return bool(lists) and not any(lists)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--split", default="public_test", choices=["public_test", "train"])
    ap.add_argument("--data", default=os.path.join(ROOT, "data"))
    ap.add_argument("--label", default="run")
    ap.add_argument("--out")
    a = ap.parse_args()
    preds = {}
    for p in a.preds:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            preds[r["id"]] = r
    empties, contacts, with_empty, calls = 0, [0, 0], 0, 0
    for sid, p in sorted(preds.items()):
        env, hit = L.tool_env(a.data, sid, a.split), False
        for c in p["tool_calls"]:
            res = env.call(c["name"], c.get("arguments") or {})
            calls += 1
            e = is_empty(res)
            empties += e
            hit |= e
            if c["name"] == "contacts.search":
                contacts[0] += e
                contacts[1] += 1
        with_empty += hit
    n = len(preds)
    last = lambda r: (r.get("raw") or [""])[-1] if isinstance(r.get("raw"), list) else ""
    ask = sum(1 for r in preds.values() if any(c["name"] == "sys.ask_missing_info" for c in r["tool_calls"]))
    pt, gt = [r["prompt_tokens"] for r in preds.values()], [r["gen_tokens"] for r in preds.values()]
    rows = [
        ("samples", n),
        ("calls", calls),
        ("calls per sample", f"{calls / n:.2f}"),
        ("empty look-up results", f"{empties} ({empties / n:.3f} per sample)"),
        ("samples with an empty result", f"{with_empty} ({100 * with_empty / n:.1f}%)"),
        ("contacts.search empty", f"{contacts[0]}/{contacts[1]}"),
        ("stopped as stuck", sum(1 for r in preds.values() if r.get("stalled_out"))),
        ("reached 8 steps", sum(1 for r in preds.values() if r["steps"] >= 8)),
        ("calls blocked after two empty answers", sum(r.get("blocked", 0) for r in preds.values())),
        ("ends with a plain-text question", sum(1 for r in preds.values() if "<tool_call>" not in last(r) and "?" in last(r))),
        ("sys.ask_missing_info", f"{ask} ({100 * ask / n:.1f}%)"),
        ("nudged", sum(1 for r in preds.values() if r.get("nudged"))),
        ("empty submission", sum(1 for r in preds.values() if not r["tool_calls"])),
        ("mean steps", f"{sum(r['steps'] for r in preds.values()) / n:.2f}"),
        ("prompt tokens median / p90 / max", f"{int(st.median(pt))} / {sorted(pt)[int(.9 * n)]} / {max(pt)}"),
        ("generated tokens median", int(st.median(gt))),
    ]
    text = f"== {a.label} ({a.split})\n" + "\n".join(f"{k:42s} {v}" for k, v in rows) + "\n"
    print(text)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main()

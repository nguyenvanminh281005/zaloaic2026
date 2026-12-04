"""Error analysis of one or more prediction runs on a labelled split: why each sample lost points, and where runs disagree.

  PYTHONPATH=. python scripts/compare_runs.py --ids splits/dev.txt \\
      --pred deepseek=outputs/bench/dev_deepseek/submission.jsonl lora=outputs/dev_lora/submission.jsonl --out outputs/bench/compare_dev.md

Each sample that scores below 1 gets one main error, checked in this order:
  acted_oos      gold is [] (out of scope / chit-chat) but the run called tools
  no_action      gold has calls, the run made none
  missed_ask     gold asks for missing info (sys.ask_missing_info), the run did not
  spurious_ask   the run asked although gold did not
  wrong_arg      a gold write call has a same-name run call that differs in some argument (the argument is named)
  missing_write  a gold write call was not made at all
  extra_write    the run made a write gold does not have (state differs)
  reads_only     the state is right but read calls differ (F1 < 1)
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from lifemate.data import DEFAULT_ROOT, fuzzy_params, load_catalog, load_samples, read_ids, tool_specs
from lifemate.eval.scorer import FUZZY_THRESHOLD, _present, calls_match, evaluate, load_submission, token_f1

ASK = "sys.ask_missing_info"


def arg_diff(pred: Dict[str, Any], gold: Dict[str, Any], fuzzy: set) -> List[str]:
    p, g = _present(pred.get("arguments") if isinstance(pred.get("arguments"), dict) else {}), _present(gold.get("arguments"))
    keys = []
    for key in sorted(set(p) | set(g)):
        if key not in p:
            keys.append(f"-{key}")
        elif key not in g:
            keys.append(f"+{key}")
        elif key in fuzzy:
            if token_f1(p[key], g[key]) <= FUZZY_THRESHOLD:
                keys.append(key)
        elif p[key] != g[key]:
            keys.append(key)
    return keys


def unmatched(pred: Sequence[Dict[str, Any]], gold: Sequence[Dict[str, Any]], specs: Dict[str, Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Greedy one-to-one matching like the scorer; returns (pred calls left, gold calls left)."""
    left = list(pred)
    gold_left = []
    for g in gold:
        fuzzy = fuzzy_params(specs.get(g["name"], {}))
        hit = next((i for i, p in enumerate(left) if calls_match(p, g, fuzzy)), None)
        if hit is None:
            gold_left.append(g)
        else:
            left.pop(hit)
    return left, gold_left


def classify(pred: List[Dict[str, Any]], gold: List[Dict[str, Any]], hash_ok: bool, specs: Dict[str, Dict[str, Any]]) -> Tuple[str, str]:
    """(error type, detail) for a sample that scored below 1."""
    if not gold:
        return "acted_oos", ", ".join(dict.fromkeys(c["name"] for c in pred))
    if not pred:
        return "no_action", ""
    gold_ask, pred_ask = any(c["name"] == ASK for c in gold), any(c["name"] == ASK for c in pred)
    if gold_ask and not pred_ask:
        return "missed_ask", next(c["arguments"].get("tool_name", "") for c in gold if c["name"] == ASK)
    if pred_ask and not gold_ask:
        return "spurious_ask", next(str((c.get("arguments") or {}).get("tool_name", "")) for c in pred if c["name"] == ASK)
    p_left, g_left = unmatched(pred, gold, specs)
    is_write = lambda c: specs.get(c["name"], {}).get("kind") == "write" or c["name"] == ASK  # noqa: E731
    for g in filter(is_write, g_left):
        same = [p for p in p_left if p["name"] == g["name"]]
        if same:
            fuzzy = fuzzy_params(specs.get(g["name"], {}))
            diff = min((arg_diff(p, g, fuzzy) for p in same), key=len)
            return "wrong_arg", f"{g['name']}: {', '.join(diff) or 'same args, other call'}"
    for g in filter(is_write, g_left):
        return "missing_write", g["name"]
    for p in filter(is_write, p_left):
        return "extra_write", p["name"]
    if not hash_ok:
        return "state_other", ""
    return "reads_only", "missing " + ",".join(c["name"] for c in g_left) if g_left else "extra " + ",".join(c["name"] for c in p_left)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pred", nargs="+", required=True, help="name=submission.jsonl, one or more")
    p.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--split", default="train")
    p.add_argument("--out", type=Path, default=Path("outputs/bench/compare.md"))
    p.add_argument("--examples", type=int, default=3, help="sample ids listed per error type")
    args = p.parse_args()

    ids = read_ids(args.ids)
    samples = {s["id"]: s for s in load_samples(args.root, args.split, ids)}
    specs = tool_specs(load_catalog(args.root, args.split))
    runs: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for spec in args.pred:
        name, _, path = spec.partition("=")
        sub = load_submission(Path(path))
        report = evaluate(sub, args.root, args.split, ids)
        rows = {}
        for r in report.results:
            pred = (sub.get(r.id) or {}).get("tool_calls") or []
            gold = samples[r.id]["label"]["tool_calls"]
            err, detail = ("ok", "") if r.score >= 1 else classify(pred, gold, r.hash_ok, specs)
            rows[r.id] = {"score": r.score, "category": r.category, "error": err, "detail": detail, "pred": pred}
        runs[name] = rows
        s = report.summary()
        print(f"{name}: {s['final_score']} ({', '.join(f'{k} {v['score']}' for k, v in s['by_category'].items())})")

    names = list(runs)
    lines = [f"# Error analysis on {args.ids} ({len(ids)} samples)", ""]
    lines += ["| run | score | " + " | ".join(sorted({r['category'] for r in next(iter(runs.values())).values()})) + " |",
              "|---|---|" + "---|" * len({r['category'] for r in next(iter(runs.values())).values()})]
    for name, rows in runs.items():
        by = defaultdict(list)
        for r in rows.values():
            by[r["category"]].append(r["score"])
        lines.append(f"| {name} | {100 * sum(r['score'] for r in rows.values()) / len(rows):.2f} | "
                     + " | ".join(f"{100 * sum(v) / len(v):.1f}" for _, v in sorted(by.items())) + " |")
    types = ["acted_oos", "no_action", "missed_ask", "spurious_ask", "wrong_arg", "missing_write", "extra_write", "state_other", "reads_only"]
    lines += ["", "## Points lost by error type", "", "Each cell: samples (points lost out of the split's 100).", "",
              "| error | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for t in types:
        cells = []
        for name in names:
            rs = [r for r in runs[name].values() if r["error"] == t]
            cells.append(f"{len(rs)} ({100 * sum(1 - r['score'] for r in rs) / len(ids):.1f})" if rs else "")
        if any(cells):
            lines.append(f"| {t} | " + " | ".join(cells) + " |")
    for name in names:
        lines += ["", f"## {name}: most frequent details", ""]
        details = Counter((r["error"], r["detail"]) for r in runs[name].values() if r["error"] not in ("ok",))
        for (err, detail), n in details.most_common(15):
            sids = [sid for sid, r in runs[name].items() if (r["error"], r["detail"]) == (err, detail)][: args.examples]
            lines.append(f"- {n}× **{err}** {detail} — {', '.join(sids)}")
    if len(names) >= 2:
        a, b = names[:2]
        both = sum(1 for sid in ids if runs[a][sid]["score"] >= 1 and runs[b][sid]["score"] >= 1)
        only_a = [sid for sid in ids if runs[a][sid]["score"] >= 1 > runs[b][sid]["score"]]
        only_b = [sid for sid in ids if runs[b][sid]["score"] >= 1 > runs[a][sid]["score"]]
        lines += ["", f"## {a} vs {b}", "", f"Both perfect: {both} · only {a}: {len(only_a)} · only {b}: {len(only_b)} · "
                  f"both imperfect: {len(ids) - both - len(only_a) - len(only_b)}", ""]
        for title, sids, loser in ((f"Only {a} right", only_a, b), (f"Only {b} right", only_b, a)):
            lines += [f"### {title}", ""]
            for sid in sids:
                r = runs[loser][sid]
                lines.append(f"- `{sid}` ({r['category']}) “{samples[sid].get('audio_text', '')[:110]}” → {loser}: **{r['error']}** {r['detail']}")
            lines.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

"""Hand-labelling as an agent: show a sample WITHOUT its label, make tool calls one at a time on a fresh sandbox, score at the end.

Used to check how far labels written by Claude (or a person) agree with the organisers' gold before trusting them as ground truth
for new sets (bench/demo_cases.py). The label is never printed; `score` compares with it only at the end.

  python scripts/claude_label.py pick --n 20 --seed 7            # writes outputs/claude_labels/ids.txt
  python scripts/claude_label.py show train_0079                 # context, history, request, installed tools
  python scripts/claude_label.py call train_0079 contacts.search '{"query": "Lan"}'
  python scripts/claude_label.py undo train_0079 | done train_0079   # `done` with no calls = answer []
  python scripts/claude_label.py score
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from lifemate.agent.specs import available_tools, compact_listing, function_specs
from lifemate.data import DEFAULT_ROOT, load_catalog, load_samples, read_ids, tool_specs
from lifemate.eval.scorer import evaluate
from lifemate.tools.sandbox import open_env

DIR = Path("outputs/claude_labels")
LABELS = DIR / "labels.json"


def load_labels() -> Dict[str, Dict[str, Any]]:
    return json.loads(LABELS.read_text(encoding="utf-8")) if LABELS.is_file() else {}


def save_labels(labels: Dict[str, Dict[str, Any]]) -> None:
    DIR.mkdir(parents=True, exist_ok=True)
    LABELS.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")


def sample(root: Path, sid: str) -> Dict[str, Any]:
    s = load_samples(root, "train", [sid])[0]
    return {k: v for k, v in s.items() if k != "label"}


def run_calls(root: Path, sid: str, calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    env = open_env(root, "train", sid)
    return [env.call(c["name"], c["arguments"]) for c in calls]


def show(root: Path, sid: str, full_tools: bool = False) -> None:
    s = sample(root, sid)
    ctx = s["context"]
    print(f"# {sid}  now={ctx['current_time']} tz={ctx.get('timezone')}\nprofile: {json.dumps(ctx['user_profile'], ensure_ascii=False)}")
    for turn in s["history"]:
        if turn["role"] == "user":
            print(f"USER (earlier): {turn.get('audio_text')}")
        else:
            print(f"  assistant calls: {json.dumps(turn.get('tool_calls'), ensure_ascii=False)}")
            print(f"  results: {json.dumps(turn.get('tool_results'), ensure_ascii=False)[:600]}")
            print(f"  said: {turn.get('text')}")
    print(f"\nREQUEST: {s['audio_text']}\n")
    specs = tool_specs(load_catalog(root, "train"))
    tools = available_tools(s, specs)
    if full_tools:
        print(compact_listing(function_specs(tools)))
    else:
        print("tools: " + ", ".join(t["name"] for t in tools))
    done = load_labels().get(sid)
    if done:
        print(f"\ncalls so far: {json.dumps(done['calls'], ensure_ascii=False)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["pick", "show", "call", "undo", "done", "score"])
    p.add_argument("args", nargs="*")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tools", action="store_true", help="show: full schema of every installed tool")
    a = p.parse_args()

    if a.command == "pick":
        ids = read_ids(a.ids)
        chosen = sorted(random.Random(a.seed).sample(ids, a.n))
        DIR.mkdir(parents=True, exist_ok=True)
        (DIR / "ids.txt").write_text("\n".join(chosen) + "\n", encoding="utf-8")
        print(" ".join(chosen))
    elif a.command == "show":
        show(a.root, a.args[0], a.tools)
    elif a.command == "call":
        sid, name, arguments = a.args[0], a.args[1], json.loads(a.args[2] if len(a.args) > 2 else "{}")
        labels = load_labels()
        entry = labels.setdefault(sid, {"calls": [], "done": False})
        results = run_calls(a.root, sid, entry["calls"] + [{"name": name, "arguments": arguments}])
        print(json.dumps(results[-1], ensure_ascii=False))
        if results[-1].get("ok") is False:
            print("(rejected: not recorded)")
        else:
            entry["calls"].append({"name": name, "arguments": arguments})
            save_labels(labels)
    elif a.command == "undo":
        labels = load_labels()
        print("removed", labels[a.args[0]]["calls"].pop())
        save_labels(labels)
    elif a.command == "done":
        labels = load_labels()
        labels.setdefault(a.args[0], {"calls": [], "done": False})["done"] = True
        save_labels(labels)
        print(f"{a.args[0]}: {len(labels[a.args[0]]['calls'])} calls")
    else:
        labels = {k: v for k, v in load_labels().items() if v["done"]}
        sub = {sid: {"id": sid, "tool_calls": v["calls"]} for sid, v in labels.items()}
        report = evaluate(sub, a.root, "train", sorted(sub))
        print(json.dumps(report.summary(), ensure_ascii=False, indent=1))
        samples = {s["id"]: s for s in load_samples(a.root, "train", sorted(sub))}
        for r in report.results:
            if r.score < 1:
                print(f"\n{r.id} score {r.score:.2f} hash_ok={r.hash_ok}\n  mine: {json.dumps(sub[r.id]['tool_calls'], ensure_ascii=False)}"
                      f"\n  gold: {json.dumps(samples[r.id]['label']['tool_calls'], ensure_ascii=False)}")


if __name__ == "__main__":
    main()

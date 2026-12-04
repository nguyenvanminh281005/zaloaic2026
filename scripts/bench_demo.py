"""Demo-world benchmark (bench/demo_cases.py): check the gold labels, export them for review, or score a model.

  python scripts/bench_demo.py check                                   # every gold call validates and runs; gold scores 100
  python scripts/bench_demo.py review --out bench/demo_review.md       # readable table for a human check of the labels
  python scripts/bench_demo.py run --llm configs/api-deepseek-v4.1-flash.json --workers 8 --name deepseek
  python scripts/bench_demo.py rescore --set hard --name lora          # score a finished run again after a label fix
  python scripts/bench_demo.py check --set hard                        # same for the hard set (bench/hard_cases.py)

Scoring is the competition's (except that the contacts.search query is compared ignoring case, as the tool searches): 0 when the final state differs from gold, else F1 over the scored turn's calls; empty gold
scores 1 only for an empty answer. Earlier turns of a case are replayed from gold, so only the last turn is scored.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import importlib

from lifemate.agent import AgentConfig, ExampleBank, OptFilter, run_agent
from lifemate.agent.backends import build_llm
from lifemate.data import DEFAULT_ROOT, load_catalog, load_samples, tool_specs
from lifemate.eval.scorer import sample_score
from lifemate.tools.sandbox import World

WORLD = Path("serve/world.json")
SETS = {"demo": "bench.demo_cases", "hard": "bench.hard_cases", "more": "bench.more_cases"}  # "all": the three together
CASES: List[Dict[str, Any]] = []


def replay_history(world: World, case: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    """Run the gold calls of earlier turns; return them as competition-format history + transcripts."""
    history: List[Dict[str, Any]] = []
    transcripts: Dict[str, str] = {}
    for i, turn in enumerate(case["history"]):
        env = world.env()
        results = [env.call(call["name"], call["arguments"]) for call in turn["calls"]]
        key = f"turn_{i}"
        transcripts[key] = turn["text"]
        history.append({"role": "user", "audio": key})
        history.append({"role": "assistant", "tool_calls": turn["calls"], "tool_results": results, "text": turn["reply"]})
    return history, transcripts


def gold_hash(case: Dict[str, Any]) -> str:
    world = World.load(WORLD)
    replay_history(world, case)
    env = world.env()
    for call in case["calls"]:
        env.call(call["name"], call["arguments"])
    return env.get_state_hash()


def check(specs: Dict[str, Dict[str, Any]]) -> int:
    problems = 0
    ids = [cs["id"] for cs in CASES]
    assert len(ids) == len(set(ids))
    for case in CASES:
        world = World.load(WORLD)
        replay_history(world, case)
        env = world.env()
        before = world.state()
        for call in case["calls"]:
            v = env.validate(call["name"], call["arguments"])
            out = env.call(call["name"], call["arguments"])
            if not v["ok"] or out.get("ok") is False:
                problems += 1
                print(f"{case['id']} {call['name']}: rejected: {v.get('error') or out.get('error')}")
            elif out.get("done") is False and call["name"] != "sys.ask_missing_info":
                print(f"{case['id']} {call['name']}: ran but did nothing: {out.get('message')}")
        writes = [cl for cl in case["calls"] if specs.get(cl["name"], {}).get("kind") == "write" and cl["name"] != "sys.ask_missing_info"]
        if writes and world.state() == before:
            problems += 1
            print(f"{case['id']}: gold writes but the state did not change")
        score, _ = sample_score(case["calls"], case["calls"], True, specs)
        if score < 1:
            problems += 1
            print(f"{case['id']}: gold does not score 1 against itself")
    cats = defaultdict(int)
    for case in CASES:
        cats[case["category"]] += 1
    print(f"{len(CASES)} cases, {problems} problems; " + ", ".join(f"{k} {v}" for k, v in cats.items()))
    return problems


def review(out: Path) -> None:
    lines = ["# Demo benchmark: labels to review", "",
             "Clock: Wed 2026-11-25 15:10 (Đà Nẵng, Anh Nam). Mark a wrong label with ❌ and the fix; IDs come from serve/world.json.", "",
             "| id | category | request (earlier turns ⟶ scored turn) | gold calls | ok? |", "|---|---|---|---|---|"]
    for case in CASES:
        turns = " ⟶ ".join(f"“{t['text']}”" for t in case["history"]) + (" ⟶ " if case["history"] else "") + f"**“{case['text']}”**"
        calls = "<br>".join(f"`{cl['name']} {json.dumps(cl['arguments'], ensure_ascii=False)}`" for cl in case["calls"]) or "`[]`"
        note = f"<br>_{case['note']}_" if case["note"] else ""
        lines.append(f"| {case['id']} | {case['category']} | {turns}{note} | {calls} | |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def run(args: argparse.Namespace, specs: Dict[str, Dict[str, Any]]) -> None:
    llm = build_llm(args.llm)
    bank_samples = load_samples(args.root, "train")
    bank = ExampleBank(bank_samples)
    optf = OptFilter(bank_samples, specs, args.opt_filter) if args.opt_filter else None
    config = AgentConfig(time_limit=args.time_limit, opt_filter=args.opt_filter)

    def one(case: Dict[str, Any]) -> Dict[str, Any]:
        world = World.load(WORLD)
        history, transcripts = replay_history(world, case)
        transcripts["request"] = case["text"]
        sample = {"id": case["id"], "audio": "request", "context": world.context, "history": history}
        result = run_agent(sample, llm, world.env(), specs, transcripts, config, bank, optf)
        return score_row(case, result.tool_calls, result.state_hash, specs) | {"stop": result.stop_reason, "elapsed": round(result.elapsed, 2)}

    cases = [cs for cs in CASES if not args.ids or cs["id"] in args.ids]
    with ThreadPoolExecutor(max(1, args.workers)) as pool:
        rows = list(pool.map(one, cases))
    write_report(args, rows, usage=getattr(llm, "usage", None))


def fold_query(calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """contacts.search ignores case, so "Mẹ" and "mẹ" are the same search; the competition compares the query exactly."""
    return [{**cl, "arguments": {**cl["arguments"], "query": cl["arguments"]["query"].lower()}}
            if cl.get("name") == "contacts.search" and isinstance(cl.get("arguments"), dict) and isinstance(cl["arguments"].get("query"), str) else cl
            for cl in calls]


def score_row(case: Dict[str, Any], pred: List[Dict[str, Any]], state_hash: str, specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ok = state_hash == gold_hash(case)
    if case["calls"]:
        score, matched = sample_score(fold_query(pred), fold_query(case["calls"]), ok, specs)
    else:
        score, matched = float(not pred), 0
    return {"id": case["id"], "category": case["category"], "text": case["text"], "score": score, "state_ok": ok, "matched": matched,
            "pred": pred, "gold": case["calls"]}


def rescore(args: argparse.Namespace, specs: Dict[str, Dict[str, Any]]) -> None:
    """Score a finished run again against the current labels: its calls are replayed, no model is loaded."""
    path = Path("outputs/bench") / f"{args.set}_{args.name}" / "results.jsonl"
    old = {r["id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    rows = []
    for case in CASES:
        if case["id"] not in old:
            continue
        world = World.load(WORLD)
        replay_history(world, case)
        env = world.env()
        for call in old[case["id"]]["pred"]:
            env.call(call["name"], call["arguments"])
        row = old[case["id"]]
        rows.append(row | score_row(case, row["pred"], env.get_state_hash(), specs))
    summary_path = path.with_name("summary.json")
    usage = json.loads(summary_path.read_text(encoding="utf-8")).get("usage") if summary_path.is_file() else None
    write_report(args, rows, usage=usage, llm=json.loads(summary_path.read_text(encoding="utf-8")).get("llm") if summary_path.is_file() else None)


def write_report(args: argparse.Namespace, rows: List[Dict[str, Any]], usage: Any = None, llm: Any = None) -> None:
    out = Path("outputs/bench") / f"{args.set}_{args.name}"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    by = defaultdict(list)
    for row in rows:
        by[row["category"]].append(row)
    summary = {"name": args.name, "set": args.set, "llm": llm or args.llm, "n": len(rows), "score": 100 * sum(r["score"] for r in rows) / len(rows),
               "state_acc": 100 * sum(r["state_ok"] for r in rows) / len(rows),
               "by_category": {k: round(100 * sum(r["score"] for r in v) / len(v), 1) for k, v in sorted(by.items())},
               "mean_seconds": round(sum(r["elapsed"] for r in rows) / len(rows), 2)}
    if usage:
        summary["usage"] = usage
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for row in rows:
        if row["score"] < 1:
            print(f"  {row['id']} {row['score']:.2f} state_ok={row['state_ok']} “{row['text']}”\n    pred {json.dumps(row['pred'], ensure_ascii=False)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("command", choices=["check", "review", "run", "rescore"])
    p.add_argument("--set", choices=sorted(SETS) + ["all"], default="demo", help="demo: everyday requests; hard: bench/hard_cases.py; more: bench/more_cases.py; all: 250 together")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--llm", default=None)
    p.add_argument("--name", default="model")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--opt-filter", type=float, default=AgentConfig.opt_filter, help="As in predict.py (0 = keep every optional argument)")
    p.add_argument("--time-limit", type=float, default=AgentConfig.time_limit)
    p.add_argument("--ids", nargs="*", default=None)
    p.add_argument("--out", type=Path, default=None, help="review file (default bench/<set>_review.md)")
    args = p.parse_args()
    names = list(SETS) if args.set == "all" else [args.set]
    CASES[:] = [case for name in names for case in importlib.import_module(SETS[name]).CASES]
    if not WORLD.is_file():
        sys.exit(f"{WORLD} missing: run scripts/build_demo_world.py first")
    specs = tool_specs(load_catalog(args.root, "train"))
    if args.command == "check":
        sys.exit(1 if check(specs) else 0)
    if args.command == "review":
        review(args.out or Path(f"bench/{args.set}_review.md"))
    elif args.command == "rescore":
        rescore(args, specs)
    else:
        if not args.llm:
            p.error("run needs --llm")
        run(args, specs)


if __name__ == "__main__":
    main()

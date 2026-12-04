from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lifemate.agent.loop import AgentConfig, run_agent
from lifemate.agent.examples import ExampleBank
from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, load_transcripts, read_ids, split_dir, tool_specs, user_audios
from lifemate.tools.sandbox import open_env
from lifemate.agent.backends import build_llm
from lifemate.agent.optfilter import OptFilter


def validate_submission(root: Path, split: str, path: Path) -> int:
    """Run the organisers' schema check (python -m zaic_tools --validate) in a separate process; returns its exit code."""
    env = {**os.environ, "PYTHONPATH": str(split_dir(root, split).resolve()), "PYTHONUTF8": "1"}
    cmd = [sys.executable, "-m", "zaic_tools", "--split", split, "--root", str(Path(root).resolve()), "--validate", str(path.resolve())]
    out = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8")
    print(out.stdout.strip().splitlines()[-1] if out.stdout.strip() else out.stderr.strip())
    return out.returncode


def percentile(values: list, q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agent on a split and write submission.jsonl")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Folder holding the split folders")
    parser.add_argument("--split", default="train")
    parser.add_argument("--ids", type=Path, default=None, help="Optional file with one sample id per line, e.g. splits/dev.txt")
    parser.add_argument("--llm", default="mock", help="LLM backend (mock replays the gold calls of train)")
    parser.add_argument("--transcripts", default="gold", help="'gold' (train audio_text) or an ASR cache .jsonl")
    parser.add_argument("--out", type=Path, default=None, help="Default: outputs/<split>/submission.jsonl")
    parser.add_argument("--max-steps", type=int, default=AgentConfig.max_steps)
    parser.add_argument("--time-limit", type=float, default=AgentConfig.time_limit)
    parser.add_argument("--prompt", choices=["en", "vi"], default=AgentConfig.prompt, help="en: English rules + 22-day date table + date hints; vi: the original Vietnamese prompt")
    parser.add_argument("--opt-filter", type=float, default=AgentConfig.opt_filter, help="Drop optional arguments that gold passes in fewer than this share of a tool's calls (0 = off)")
    parser.add_argument("--guards", action=argparse.BooleanOptionalAction, default=AgentConfig.guards, help="Plain-text question sent back once, hints for missing tools and empty results, stop when stuck")
    parser.add_argument("--block-repeats", action=argparse.BooleanOptionalAction, default=AgentConfig.block_repeats, help="Skip an exact repeat of any executed call (off: only reads since the last write)")
    parser.add_argument("--rules", action=argparse.BooleanOptionalAction, default=AgentConfig.rules, help="No query on contacts.search for a mail draft or after an empty answer, no date range on list_events without a date in the request, tool-specific empty hints, block a tool after two empty answers")
    parser.add_argument("--offset-hints", action="store_true", help="With --rules: spell out 'before / after N minutes' phrases in the request (off by default: no measured gain)")
    parser.add_argument("--ask-ends-run", action="store_true", help="sys.ask_missing_info ends the sample (the old rule); by default the LLM goes on with the other parts of the request")
    parser.add_argument("--workers", type=int, default=1, help="Samples run in parallel (for API backends; output order is kept)")
    parser.add_argument("--no-validate", action="store_true", help="Skip the zaic_tools schema check of the output")
    parser.add_argument("--n-examples", type=int, default=AgentConfig.n_examples, help="Few-shot examples per request (0 = none)")
    parser.add_argument("--bank-ids", default="splits/train_fit.txt", help="Labelled train samples the few-shot examples and the OptFilter statistics come from: "
                        "a file of ids, or 'all' for every train sample (use it for public/private runs, never when scoring on train)")
    args = parser.parse_args()

    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    specs = tool_specs(load_catalog(args.root, args.split))
    transcripts = gold_transcripts(samples) if args.transcripts == "gold" else load_transcripts(Path(args.transcripts))
    missing = [a for s in samples for a in user_audios(s) if a not in transcripts]
    if missing:
        parser.error(f"{len(missing)} audio files have no transcript, e.g. {missing[0]}")
    llm = build_llm(args.llm, samples)
    config = AgentConfig(max_steps=args.max_steps, time_limit=args.time_limit, n_examples=args.n_examples, prompt=args.prompt, opt_filter=args.opt_filter,
                         guards=args.guards, block_repeats=args.block_repeats, ask_ends_run=args.ask_ends_run, rules=args.rules, offset_hints=args.offset_hints)
    bank_samples = load_samples(args.root, "train", None if args.bank_ids == "all" else read_ids(Path(args.bank_ids))) if (args.n_examples or args.opt_filter) else []
    bank = ExampleBank(bank_samples) if args.n_examples else None
    optf = OptFilter(bank_samples, specs, args.opt_filter) if args.opt_filter else None

    out = args.out or Path("outputs") / args.split / "submission.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    trace_path = out.with_name(out.stem + "_trace.jsonl")
    stops, times = Counter(), []
    def run(sample):
        return run_agent(sample, llm, open_env(args.root, args.split, sample["id"]), specs, transcripts, config, bank, optf)

    pool = ThreadPoolExecutor(args.workers) if args.workers > 1 else None
    results = pool.map(run, samples) if pool else map(run, samples)
    with open(out, "w", encoding="utf-8") as sub, open(trace_path, "w", encoding="utf-8") as trace:
        for i, (sample, result) in enumerate(zip(samples, results), 1):
            sub.write(json.dumps(result.submission_line(), ensure_ascii=False) + "\n")
            trace.write(json.dumps(result.__dict__, ensure_ascii=False) + "\n")
            sub.flush()
            trace.flush()
            stops[result.stop_reason.split(":", 1)[0]] += 1
            times.append(result.elapsed)
            if result.stop_reason.startswith("error"):
                print(f"{sample['id']}: {result.stop_reason}", file=sys.stderr)
            if i % 25 == 0:
                print(f"{i}/{len(samples)}  mean {sum(times) / len(times):.2f}s/sample", flush=True)

    if pool:
        pool.shutdown()
    print(f"Wrote {len(samples)} lines to {out} (trace: {trace_path})")
    if getattr(llm, "usage", None):
        u = llm.usage
        print(f"API usage    : {u['calls']} calls, {u['prompt_tokens']:,} prompt tokens ({u['cached_tokens']:,} cached), "
              f"{u['completion_tokens']:,} completion tokens, cost ${u['cost']:.4f}; providers {llm.providers}")
        with open(out.with_name(out.stem + "_usage.json"), "w", encoding="utf-8") as f:
            json.dump({"usage": u, "providers": llm.providers}, f, indent=1)
    print("Stop reasons : " + ", ".join(f"{k}={v}" for k, v in stops.most_common()))
    print(f"Time/sample  : mean {sum(times) / max(len(times), 1):.3f}s  p95 {percentile(times, 0.95):.3f}s  max {max(times, default=0):.3f}s")
    if not args.no_validate:
        validate_submission(args.root, args.split, out)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from src.agent import AgentConfig, run_agent
from src.examples import ExampleBank
from src.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, load_transcripts, open_env, read_ids, split_dir, tool_specs, user_audios
from src.llm import build_llm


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
    parser.add_argument("--no-validate", action="store_true", help="Skip the zaic_tools schema check of the output")
    parser.add_argument("--n-examples", type=int, default=AgentConfig.n_examples, help="Few-shot examples per request (0 = none)")
    parser.add_argument("--bank-ids", type=Path, default=Path("splits/train_fit.txt"), help="Labelled train samples the few-shot examples come from")
    args = parser.parse_args()

    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    specs = tool_specs(load_catalog(args.root, args.split))
    transcripts = gold_transcripts(samples) if args.transcripts == "gold" else load_transcripts(Path(args.transcripts))
    missing = [a for s in samples for a in user_audios(s) if a not in transcripts]
    if missing:
        parser.error(f"{len(missing)} audio files have no transcript, e.g. {missing[0]}")
    llm = build_llm(args.llm, samples)
    config = AgentConfig(max_steps=args.max_steps, time_limit=args.time_limit, n_examples=args.n_examples)
    bank = ExampleBank(load_samples(args.root, "train", read_ids(args.bank_ids))) if args.n_examples else None

    out = args.out or Path("outputs") / args.split / "submission.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    trace_path = out.with_name(out.stem + "_trace.jsonl")
    stops, times = Counter(), []
    with open(out, "w", encoding="utf-8") as sub, open(trace_path, "w", encoding="utf-8") as trace:
        for i, sample in enumerate(samples, 1):
            result = run_agent(sample, llm, open_env(args.root, args.split, sample["id"]), specs, transcripts, config, bank)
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

    print(f"Wrote {len(samples)} lines to {out} (trace: {trace_path})")
    print("Stop reasons : " + ", ".join(f"{k}={v}" for k, v in stops.most_common()))
    print(f"Time/sample  : mean {sum(times) / max(len(times), 1):.3f}s  p95 {percentile(times, 0.95):.3f}s  max {max(times, default=0):.3f}s")
    if not args.no_validate:
        validate_submission(args.root, args.split, out)


if __name__ == "__main__":
    main()

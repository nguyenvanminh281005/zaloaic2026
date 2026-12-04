"""Record real runs of the demo for replay mode (serve/app.py --replay), so the page still works while the GPU is off.

Each request runs on a fresh copy of the household with the real model; every event is kept with its time, so the replay
shows the real latency. Default requests: the page's example chips plus the demo benchmark's single-turn cases.

  PYTHONPATH=. python serve/record.py --llm configs/qwen3.5-4b-sft-demo.json --out serve/replay.json
  PYTHONPATH=. python serve/record.py --llm configs/qwen3.5-4b-sft-demo.json --texts "Tắt đèn bếp" "Mai có mưa không?"
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import DEMO_CONFIG, HERE, Session, demo_agent_parts, run_turn  # noqa: E402
from lifemate.agent.backends import build_llm  # noqa: E402
from lifemate.data import DEFAULT_ROOT  # noqa: E402
from lifemate.pipeline import VoiceAgent  # noqa: E402


def page_examples() -> List[str]:
    js = (HERE / "static" / "app.js").read_text(encoding="utf-8")
    start = js.index("const EXAMPLE_GROUPS")
    block = js[start:js.index("};", start)]
    return re.findall(r'"([^"]+)"', block)


def default_texts() -> List[str]:
    from bench.demo_cases import CASES
    texts = page_examples() + [c["text"] for c in CASES if not c["history"]]
    return list(dict.fromkeys(texts))


def record(agent: VoiceAgent, world: Path, root: Path, text: str) -> Dict[str, Any]:
    s = Session(world, root)
    log: List[Dict[str, Any]] = []
    t0 = time.monotonic()
    run_turn(agent, s, text, None, lambda e: log.append({**e, "t": round(time.monotonic() - t0, 3)}))
    return {"text": text, "events": log}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--llm", required=True, help="configs/<x>.json; record with the model the live demo uses")
    p.add_argument("--texts", nargs="*", default=None, help="requests to record (default: page examples + demo benchmark)")
    p.add_argument("--world", type=Path, default=HERE / "world.json")
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=HERE / "replay.json")
    args = p.parse_args()

    specs, bank, optf = demo_agent_parts(args.root)
    agent = VoiceAgent(build_llm(args.llm), specs, None, DEMO_CONFIG, bank, optf)  # same agent settings as the live demo
    texts = args.texts or default_texts()
    items = []
    for i, text in enumerate(texts, 1):
        item = record(agent, args.world, args.root, text)
        done = next((e for e in item["events"] if e["type"] == "done"), {})
        print(f"[{i}/{len(texts)}] {done.get('timing', {}).get('total', '?')}s {len(done.get('tool_calls', []))} calls  {text}  →  {done.get('reply', '')}", flush=True)
        items.append(item)
    out = {"llm": args.llm, "recorded_at": datetime.now().isoformat(timespec="seconds"), "items": items}
    args.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {len(items)} recordings to {args.out}")


if __name__ == "__main__":
    main()

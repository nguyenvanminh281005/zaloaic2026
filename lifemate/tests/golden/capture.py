"""Golden record of the agent's prompts: the LoRA model only works on prompts that match its training data character for character.

MockLLM replays the gold calls of every dev sample under a few agent configs; every prompt the agent sends (messages + tool specs)
is hashed, together with the submission line. `tests/test_golden.py` checks that a refactor leaves all of it unchanged.

  python tests/golden/capture.py            # rewrite tests/golden/agent_dev.json (only when a prompt change is intended)
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

try:
    from lifemate.agent import AgentConfig, ExampleBank, OptFilter, run_agent
    from lifemate.agent.backends import MockLLM, Prompt, Reply
    from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, read_ids, tool_specs
    from lifemate.tools.sandbox import open_env
except ImportError:  # the pre-refactor layout, used once to record the golden file
    from src.agent import AgentConfig, run_agent
    from src.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, open_env, read_ids, tool_specs
    from src.examples import ExampleBank
    from src.llm import MockLLM, Prompt, Reply
    from src.optfilter import OptFilter

HERE = Path(__file__).parent
GOLDEN = HERE / "agent_dev.json"
CONFIGS: Dict[str, Dict[str, Any]] = {
    "default": {},
    "vi_plain": {"prompt": "vi", "rules": False, "guards": False, "block_repeats": False},
    "offset_ask": {"offset_hints": True, "ask_ends_run": True},
    "chaos": {},  # the mock also misbehaves (plain-text question, missing tool, repeat, bad arguments) to reach the guards
}


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


class RecordingMock(MockLLM):
    def __init__(self, base: MockLLM, chaos: bool = False):
        super().__init__(base.gold, base.calls_per_step)
        self.prompts: list = []
        self.chaos = chaos

    def generate(self, prompt: Prompt) -> Reply:
        self.prompts.append(digest({"messages": prompt.messages, "tools": prompt.tools}))
        step = len(self.prompts) - 1
        if self.chaos and step < 3:
            kind = (int(hashlib.md5(prompt.sample_id.encode()).hexdigest(), 16) + step) % 5
            gold = self.gold[prompt.sample_id]
            if kind == 0:
                return Reply(text="Bạn muốn gửi cho ai?")
            if kind == 1:
                return Reply(tool_calls=[{"name": "hotel.book", "arguments": {"city": "Huế"}}])
            if kind == 2 and gold:
                return Reply(tool_calls=[dict(gold[0]), dict(gold[0])])
            if kind == 3 and gold:
                return Reply(tool_calls=[{"name": gold[0]["name"], "arguments": "not json"}, {"name": gold[0]["name"], "arguments": {"zz": 1}}])
        return super().generate(prompt)


def capture(root: Path = DEFAULT_ROOT, ids_file: Path = Path("splits/dev.txt")) -> Dict[str, Any]:
    samples = load_samples(root, "train", read_ids(ids_file))
    bank_samples = load_samples(root, "train", read_ids(Path("splits/train_fit.txt")))
    specs = tool_specs(load_catalog(root, "train"))
    transcripts = gold_transcripts(samples)
    bank = ExampleBank(bank_samples)
    out: Dict[str, Any] = {}
    for name, overrides in CONFIGS.items():
        config = AgentConfig(**overrides)
        optf = OptFilter(bank_samples, specs, config.opt_filter) if config.opt_filter else None
        rows = {}
        for sample in samples:
            llm = RecordingMock(MockLLM.from_samples([sample]), chaos=name == "chaos")
            res = run_agent(sample, llm, open_env(root, "train", sample["id"]), specs, transcripts, config, bank, optf)
            rows[sample["id"]] = {"prompts": llm.prompts, "submission": digest(res.submission_line()), "stop": res.stop_reason,
                                  "opt_dropped": res.opt_dropped, "history_dropped": res.history_dropped}
        out[name] = rows
    return out


if __name__ == "__main__":
    data = capture()
    GOLDEN.write_text(json.dumps(data, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
    print(f"wrote {GOLDEN}: {sum(len(v) for v in data.values())} runs, {sum(len(r['prompts']) for v in data.values() for r in v.values())} prompts")

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

from src.tools import estimate_tokens

CONTEXT_LIMIT = 16384  # competition rule: LLM context <= 16,384 tokens


@dataclass
class Prompt:
    """One LLM call: OpenAI-style chat messages + function specs (src.tools.function_specs)."""

    sample_id: str
    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]


@dataclass
class Reply:
    """Tool calls to run next ([{"name", "arguments"}]); no tool calls means the agent is done."""

    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    text: str = ""


class LLM:
    """Interface every backend implements. Decoding must be greedy and seeded (competition rule)."""

    context_limit: int = CONTEXT_LIMIT
    max_new_tokens: int = 1024

    def generate(self, prompt: Prompt) -> Reply:
        raise NotImplementedError

    def count_tokens(self, prompt: Prompt) -> int:
        """Prompt length in tokens; backends with a tokenizer override this with the exact count."""
        return estimate_tokens(prompt.messages, prompt.tools)

    @property
    def prompt_budget(self) -> int:
        return self.context_limit - self.max_new_tokens


def calls_since_last_user(messages: Sequence[Dict[str, Any]]) -> int:
    """Tool calls the assistant has made after the last user message, i.e. in the current agent run."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    return sum(len(m.get("tool_calls") or []) for m in messages[last_user + 1 :] if m["role"] == "assistant")


class MockLLM(LLM):
    """Replays the gold tool calls of labelled samples, `calls_per_step` at a time. Only for checking the pipeline."""

    def __init__(self, gold: Dict[str, List[Dict[str, Any]]], calls_per_step: int = 1):
        self.gold = gold
        self.calls_per_step = calls_per_step

    @classmethod
    def from_samples(cls, samples: Sequence[Dict[str, Any]], calls_per_step: int = 1) -> "MockLLM":
        return cls({s["id"]: s["label"]["tool_calls"] for s in samples}, calls_per_step)

    def generate(self, prompt: Prompt) -> Reply:
        done = calls_since_last_user(prompt.messages)
        todo = self.gold[prompt.sample_id][done : done + self.calls_per_step]
        if not todo:
            return Reply(text="Xong.")
        return Reply(tool_calls=[{"name": c["name"], "arguments": dict(c.get("arguments") or {})} for c in todo])


def build_llm(name: str, samples: Sequence[Dict[str, Any]] = (), **kwargs: Any) -> LLM:
    """Backend factory used by the scripts; the real GPU backends are registered here."""
    if name == "mock":
        if not samples or "label" not in samples[0]:
            raise ValueError("MockLLM needs labelled samples (train split)")
        return MockLLM.from_samples(samples, **kwargs)
    raise ValueError(f"unknown LLM backend {name!r}")

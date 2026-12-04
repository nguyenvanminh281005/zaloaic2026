"""LLM backends for the agent loop: MockLLM (gold replay), ChatTemplateLLM (local model), OpenAICompatLLM (hosted API)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

from lifemate.agent.backends.base import CONTEXT_LIMIT, LLM, SEED, MockLLM, Prompt, Reply, calls_since_last_user
from lifemate.agent.backends.api import OpenAICompatLLM
from lifemate.agent.backends.local import ChatTemplateLLM, parse_reply, text_mode_messages

__all__ = ["CONTEXT_LIMIT", "LLM", "SEED", "MockLLM", "Prompt", "Reply", "calls_since_last_user", "ChatTemplateLLM", "OpenAICompatLLM", "parse_reply",
           "text_mode_messages", "build_llm", "load_llm_config"]


def load_llm_config(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_llm(name: str, samples: Sequence[Dict[str, Any]] = (), **overrides: Any) -> LLM:
    """Backend factory used by the scripts: "mock", or a JSON config (configs/*.json).

    A config's "backend" key picks the class: "local" (default, ChatTemplateLLM) or "api" (OpenAICompatLLM); the other keys are its arguments."""
    if name == "mock":
        if not samples or "label" not in samples[0]:
            raise ValueError("MockLLM needs labelled samples (train split)")
        return MockLLM.from_samples(samples, **overrides)
    path = Path(name)
    if path.suffix == ".json" and path.is_file():
        config = {**load_llm_config(path), **overrides}
        backend = config.pop("backend", "local")
        if backend == "api":
            return OpenAICompatLLM(**config)
        if backend == "local":
            return ChatTemplateLLM(**config)
        raise ValueError(f"{path}: unknown backend {backend!r}")
    raise ValueError(f"unknown LLM backend {name!r}: use 'mock' or a configs/*.json file")

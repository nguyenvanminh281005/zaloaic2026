"""Voice in, actions out: ASR -> agent loop -> tool calls on a ToolEnv, with the conversation kept across requests.

The agent sees each request exactly as it saw a competition sample (same context, history format and prompt), so the
fine-tuned model runs on the prompts it was trained on.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from lifemate.agent import AgentConfig, AgentResult, ExampleBank, OptFilter, run_agent
from lifemate.agent.backends import LLM
from lifemate.asr import ASR
from lifemate.tools import ToolEnv


@dataclass
class Turn:
    """One request and what the agent did for it."""

    text: str
    result: AgentResult
    asr_seconds: float = 0.0


@dataclass
class Conversation:
    """Earlier turns, replayed to the agent as `history` in the competition's sample format."""

    turns: List[Turn] = field(default_factory=list)
    max_turns: int = 4

    def sample(self, context: Dict[str, Any], text: str) -> tuple:
        """(sample, transcripts) for run_agent: earlier user turns and assistant actions, then the new request."""
        history: List[Dict[str, Any]] = []
        transcripts: Dict[str, str] = {}
        for i, turn in enumerate(self.turns[-self.max_turns :]):
            key = f"turn_{i}"
            transcripts[key] = turn.text
            executed = [e for e in turn.result.events if e["status"] == "executed"]
            history.append({"role": "user", "audio": key})
            history.append({"role": "assistant", "tool_calls": [{"name": e["name"], "arguments": e["arguments"]} for e in executed],
                            "tool_results": [e["result"] for e in executed], "text": turn.result.final_text})
        transcripts["request"] = text
        return {"id": "demo", "audio": "request", "context": context, "history": history}, transcripts


class VoiceAgent:
    """The full system. `asr` may be None when only text requests are sent."""

    def __init__(self, llm: LLM, specs: Dict[str, Dict[str, Any]], asr: Optional[ASR] = None, config: Optional[AgentConfig] = None,
                 bank: Optional[ExampleBank] = None, optf: Optional[OptFilter] = None):
        self.llm, self.specs, self.asr = llm, specs, asr
        self.config = config or AgentConfig()
        self.bank, self.optf = bank, optf

    def transcribe(self, audio: np.ndarray) -> tuple:
        if self.asr is None:
            raise RuntimeError("no ASR model loaded")
        start = time.monotonic()
        text = self.asr.transcribe([audio])[0]
        return text, time.monotonic() - start

    def handle(self, text: str, context: Dict[str, Any], env: ToolEnv, conversation: Optional[Conversation] = None) -> Turn:
        conversation = conversation if conversation is not None else Conversation()
        sample, transcripts = conversation.sample(context, text)
        result = run_agent(sample, self.llm, env, self.specs, transcripts, self.config, self.bank, self.optf)
        turn = Turn(text, result)
        conversation.turns.append(turn)
        return turn

    def handle_audio(self, audio: np.ndarray, context: Dict[str, Any], env: ToolEnv, conversation: Optional[Conversation] = None) -> Turn:
        text, seconds = self.transcribe(audio)
        turn = self.handle(text, context, env, conversation)
        turn.asr_seconds = seconds
        return turn

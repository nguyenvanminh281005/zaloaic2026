"""The tool-calling agent: prompt building, guards and code rules around an LLM backend."""
from __future__ import annotations

from lifemate.agent.examples import ExampleBank
from lifemate.agent.loop import AgentConfig, AgentResult, run_agent
from lifemate.agent.optfilter import OptFilter

__all__ = ["AgentConfig", "AgentResult", "ExampleBank", "OptFilter", "run_agent"]

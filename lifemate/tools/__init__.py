"""Where the agent's tool calls land. The agent only needs this protocol, so the simulated apps can be swapped for real devices."""
from __future__ import annotations

from typing import Any, Dict, List, Protocol


class ToolEnv(Protocol):
    def validate(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """{"ok": True} or {"ok": False, "error": <message for the model>}; a rejected call is never executed."""

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one call and return its result."""

    def get_tool_calls(self) -> List[Dict[str, Any]]:
        """Every executed call, in order."""

    def get_state_hash(self) -> str:
        """Fingerprint of the final state."""

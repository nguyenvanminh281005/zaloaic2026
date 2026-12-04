"""The organisers' simulated apps (zaic_tools.ToolEnv): one session per sample, every call logged, state hashed."""
from __future__ import annotations

import copy
import importlib
import json
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

from lifemate.data import DEFAULT_ROOT, split_dir

_loaded_zaic_tools: Dict[str, Path] = {}
_import_lock = threading.Lock()  # samples may run in threads; the first import must happen once


def import_zaic_tools(root: Path, split: str) -> ModuleType:
    """Import the zaic_tools package shipped with `split`.

    Every split ships its own zaic_tools under the same package name, so one process can only use one split's copy.
    """
    with _import_lock:
        return _import_zaic_tools(split_dir(root, split).resolve())


def _import_zaic_tools(pkg_parent: Path) -> ModuleType:
    if "zaic_tools" in sys.modules:
        loaded_from = _loaded_zaic_tools.get("path")
        if loaded_from is not None and loaded_from != pkg_parent:
            raise RuntimeError(f"zaic_tools already imported from {loaded_from}; cannot switch to {pkg_parent} in one process")
        return sys.modules["zaic_tools"]
    sys.path.insert(0, str(pkg_parent))
    module = importlib.import_module("zaic_tools")
    _loaded_zaic_tools["path"] = pkg_parent
    return module


def open_env(root: Path, split: str, sample_id: str):
    """A fresh ToolEnv session for one sample. The rules allow exactly one session per sample in a real run."""
    zt = import_zaic_tools(root, split)
    return zt.ToolEnv(split, sample_id, root=str(Path(root).resolve()))


DEMO_APPS = ("smart_home", "home_security", "robot_vacuum", "tv", "alarm", "reminders", "calendar", "notes", "contacts", "sms", "phone",
             "weather", "music", "food_delivery", "ride_hailing", "ewallet", "medication", "shopping_list")


@dataclass
class World:
    """A persistent sandbox for the demo: one household (context + the state of every installed app), many requests in a row.

    Unlike a competition sample, the state carries over from one request to the next until reset()."""

    context: Dict[str, Any]  # current_time, timezone, location, user_profile, installed_apps {app: {"tools": [...]}}
    initial_state: Dict[str, Any]  # {app: state}
    root: Path
    split: str = "train"
    session: Any = field(default=None, init=False)

    @classmethod
    def load(cls, path: Path, root: Path = DEFAULT_ROOT, split: str = "train") -> "World":
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        world = cls(data["context"], data["state"], Path(root), split)
        world.reset()
        return world

    def reset(self) -> None:
        import_zaic_tools(self.root, self.split)
        tools = [t for app in self.context["installed_apps"].values() for t in app["tools"]]
        entry = {"_meta": {"current_time": self.context["current_time"], "tools": tools, "city": self.context["user_profile"].get("city")},
                 **copy.deepcopy(self.initial_state)}
        with open(split_dir(self.root, self.split) / f"{self.split}_tools_catalog.json", encoding="utf-8") as f:
            catalog = json.load(f)
        self.session = importlib.import_module("zaic_tools.executor").Session("demo", entry, catalog)

    def env(self) -> "WorldEnv":
        """A ToolEnv for one request: calls go to the shared session, get_tool_calls() lists only this request's calls."""
        return WorldEnv(self.session)

    def state(self) -> Dict[str, Any]:
        return self.session.get_state()


class WorldEnv:
    def __init__(self, session: Any):
        self.session = session
        self.start = len(session.calls)

    def validate(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return self.session.validate(name, arguments)

    def call(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        return self.session.call(name, arguments)

    def get_tool_calls(self) -> List[Dict[str, Any]]:
        return self.session.get_tool_calls()[self.start :]

    def get_state_hash(self) -> str:
        return self.session.get_state_hash()

"""The organisers' simulated apps (zaic_tools.ToolEnv): one session per sample, every call logged, state hashed."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Dict

from lifemate.data import split_dir

_loaded_zaic_tools: Dict[str, Path] = {}


def import_zaic_tools(root: Path, split: str) -> ModuleType:
    """Import the zaic_tools package shipped with `split`.

    Every split ships its own zaic_tools under the same package name, so one process can only use one split's copy.
    """
    pkg_parent = split_dir(root, split).resolve()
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

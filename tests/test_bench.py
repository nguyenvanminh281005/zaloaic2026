"""Gold labels of the demo-world benchmarks (bench/*_cases.py) validate, run and change the household as labelled."""
from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from lifemate.data import DEFAULT_ROOT, load_catalog, tool_specs

pytestmark = pytest.mark.skipif(not (DEFAULT_ROOT / "train").is_dir(), reason="needs data/lifemate")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("name", ["demo", "hard", "more"])
def test_gold_labels_check(name: str, tmp_path: Path, monkeypatch):
    import bench_demo

    world = tmp_path / "world.json"
    subprocess.run([sys.executable, "scripts/build_demo_world.py", "--out", str(world)], check=True, capture_output=True)
    monkeypatch.setattr(bench_demo, "WORLD", world)
    monkeypatch.setattr(bench_demo, "CASES", importlib.import_module(bench_demo.SETS[name]).CASES)
    assert bench_demo.check(tool_specs(load_catalog(DEFAULT_ROOT, "train"))) == 0

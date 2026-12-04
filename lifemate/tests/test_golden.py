"""Every prompt the agent builds on dev must stay byte-identical to the golden record (the LoRA model was trained on them)."""
from __future__ import annotations

import json

import pytest

from lifemate.data import DEFAULT_ROOT
from tests.golden.capture import GOLDEN, capture

pytestmark = pytest.mark.skipif(not (DEFAULT_ROOT / "train").is_dir(), reason="needs ../data/lifemate")


@pytest.fixture(scope="module")
def runs():
    return capture()


@pytest.mark.parametrize("config", ["default", "vi_plain", "offset_ask", "chaos"])
def test_prompts_unchanged(runs, config):
    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))[config]
    now = runs[config]
    assert now.keys() == golden.keys()
    changed = [sid for sid in golden if now[sid] != golden[sid]]
    assert not changed, f"{len(changed)} samples differ, e.g. {changed[0]}: {now[changed[0]]} != {golden[changed[0]]}"

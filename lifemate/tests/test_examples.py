from __future__ import annotations

import pytest

from src.data import DEFAULT_ROOT, gold_transcripts, load_samples, read_ids
from src.examples import ExampleBank, format_call, format_examples
from src.prompts import format_shots
from src.tools import installed_tool_names

HAS_DATA = (DEFAULT_ROOT / "train" / "train.jsonl").is_file()


def test_format_call() -> None:
    assert format_call({"name": "alarm.create", "arguments": {"time": "2026-11-11T05:30:00+07:00"}}) == 'alarm.create(time="2026-11-11T05:30:00+07:00")'
    assert format_call({"name": "calendar.list_events", "arguments": {}}) == "calendar.list_events()"


@pytest.mark.skipif(not HAS_DATA, reason="competition data not found at ../data/lifemate")
def test_retrieval_respects_installed_tools_and_never_returns_the_sample() -> None:
    fit = load_samples(DEFAULT_ROOT, "train", read_ids("splits/train_fit.txt"))
    bank = ExampleBank(fit)
    dev = load_samples(DEFAULT_ROOT, "train", read_ids("splits/dev.txt")[:30])
    transcripts = gold_transcripts(dev + fit)
    for sample in dev + fit[:10]:
        shots = bank.top_k(sample, transcripts, 3)
        assert len(shots) == 3 and sample["id"] not in {s["id"] for s in shots}
        allowed = set(installed_tool_names(sample))
        assert all(c["name"] in allowed for s in shots for c in s["label"]["tool_calls"])
    # a near-paraphrase of a bank sample retrieves it first
    target = fit[0]
    probe = {**target, "id": "probe"}
    assert bank.top_k(probe, gold_transcripts([probe]), 1)[0]["id"] == target["id"]
    assert format_examples([target]).count("→") == 1
    # the English prompt shows every gold call on its own line plus a closing "→ done."
    shots = format_shots([target])
    assert shots.count("→") == len(target["label"]["tool_calls"]) + 1 and f'User: "{target["audio_text"]}"' in shots

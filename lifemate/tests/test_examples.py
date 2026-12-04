from __future__ import annotations

import pytest

from lifemate.data import DEFAULT_ROOT, gold_transcripts, load_samples, read_ids
from lifemate.agent.examples import ExampleBank, fold_words, format_call, format_examples
from lifemate.agent.prompts import format_shots
from lifemate.agent.specs import installed_tool_names

HAS_DATA = (DEFAULT_ROOT / "train" / "train.jsonl").is_file()


def test_format_call() -> None:
    assert format_call({"name": "alarm.create", "arguments": {"time": "2026-11-11T05:30:00+07:00"}}) == 'alarm.create(time="2026-11-11T05:30:00+07:00")'
    assert format_call({"name": "calendar.list_events", "arguments": {}}) == "calendar.list_events()"


def test_fold_words_folds_accents_and_adds_word_pairs() -> None:
    assert fold_words("Đặt báo thức") == ["dat", "bao", "thuc", "dat_bao", "bao_thuc"]
    assert fold_words("") == []


def _toy(sample_id: str, text: str) -> dict:
    return {"id": sample_id, "audio": sample_id, "audio_text": text, "history": [], "context": {"installed_apps": {"alarm": {"tools": ["alarm.create"]}}},
            "label": {"tool_calls": [{"name": "alarm.create", "arguments": {}}]}}


def test_retrieval_ranks_phrases_first_and_drops_zero_scores() -> None:
    bank = ExampleBank([_toy("a", "đặt báo thức sáu giờ"), _toy("b", "sáu giờ đặt xe"), _toy("c", "mở nhạc")])
    probe = _toy("q", "báo thức lúc sáu giờ")
    shots = bank.top_k(probe, {"q": probe["audio_text"]}, 3)
    assert [s["id"] for s in shots] == ["a", "b"]  # "c" shares nothing with the request, so it is not an example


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

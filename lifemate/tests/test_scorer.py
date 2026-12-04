from __future__ import annotations

import pytest

from lifemate.data import DEFAULT_ROOT, load_samples
from lifemate.eval.scorer import calls_match, count_matches, evaluate, sample_score, token_f1

SPECS = {
    "sms.send": {"parameters": {"properties": {"contact_id": {"type": "string"}, "content": {"type": "string", "x-match": "fuzzy"}}}},
    "contacts.search": {"parameters": {"properties": {"query": {"type": "string"}}}},
}
HAS_DATA = (DEFAULT_ROOT / "train" / "train.jsonl").is_file()


def test_token_f1() -> None:
    assert token_f1("Mai chạy bộ dời sang 09:00 nhé", "mai chạy bộ dời sang 09:00 nhé") == 1.0
    assert token_f1("", "") == 1.0
    assert token_f1("abc", "") == 0.0
    assert 0.6 < token_f1("mai chạy bộ dời sang 9 giờ", "mai chạy bộ dời sang 09:00 nhé") < 0.7


def test_calls_match_fuzzy_and_exact() -> None:
    gold = {"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "mai chạy bộ dời sang 09:00 nhé"}}
    assert calls_match({"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "Mai chạy bộ dời sang 09:00 nhé!"}}, gold, {"content"})
    assert not calls_match({"name": "sms.send", "arguments": {"contact_id": "c_09", "content": gold["arguments"]["content"]}}, gold, {"content"})
    assert not calls_match({"name": "sms.send", "arguments": {"contact_id": "c_08", "content": "ok"}}, gold, {"content"})
    # an empty optional argument counts as absent
    assert calls_match({"name": "sms.send", "arguments": {**gold["arguments"], "extra": None}}, gold, {"content"})


def test_matching_is_one_to_one_and_order_free() -> None:
    a = {"name": "contacts.search", "arguments": {"query": "Minh"}}
    b = {"name": "contacts.search", "arguments": {"query": "Lan"}}
    assert count_matches([b, a], [a, b], SPECS) == 2
    assert count_matches([a, a], [a], SPECS) == 1


def test_sample_score_rules() -> None:
    a = {"name": "contacts.search", "arguments": {"query": "Minh"}}
    b = {"name": "contacts.search", "arguments": {"query": "Lan"}}
    assert sample_score([], [], True, SPECS) == (1.0, 0)
    assert sample_score([a], [], True, SPECS)[0] == 0.0
    assert sample_score([a], [a], False, SPECS)[0] == 0.0  # wrong state
    assert sample_score([b], [a], True, SPECS)[0] == 0.0  # M = 0
    score, m = sample_score([a, b], [a], True, SPECS)  # one extra call: P = 1/2, R = 1
    assert m == 1 and score == pytest.approx(2 / 3)


@pytest.mark.skipif(not HAS_DATA, reason="competition data not found at ../data/lifemate")
def test_gold_submission_scores_100() -> None:
    samples = load_samples(DEFAULT_ROOT, "train")
    submission = {s["id"]: {"id": s["id"], "tool_calls": s["label"]["tool_calls"]} for s in samples}
    assert evaluate(submission, DEFAULT_ROOT).final_score == pytest.approx(100.0)


@pytest.mark.skipif(not HAS_DATA, reason="competition data not found at ../data/lifemate")
def test_empty_submission_scores_only_out_of_scope() -> None:
    samples = load_samples(DEFAULT_ROOT, "train")
    n_oos = sum(1 for s in samples if not s["label"]["tool_calls"])
    submission = {s["id"]: {"id": s["id"], "tool_calls": []} for s in samples}
    assert evaluate(submission, DEFAULT_ROOT).final_score == pytest.approx(100.0 * n_oos / len(samples))


@pytest.mark.skipif(not HAS_DATA, reason="competition data not found at ../data/lifemate")
def test_extra_read_call_on_train_0001() -> None:
    sample = load_samples(DEFAULT_ROOT, "train", ["train_0001"])[0]
    calls = sample["label"]["tool_calls"] + [{"name": "contacts.search", "arguments": {"query": "Lan"}}]
    report = evaluate({"train_0001": {"id": "train_0001", "tool_calls": calls}}, DEFAULT_ROOT, ids=["train_0001"])
    assert report.results[0].score == pytest.approx(2 * (5 / 6) / (5 / 6 + 1))

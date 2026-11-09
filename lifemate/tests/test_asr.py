from __future__ import annotations

import pytest

from src.asr import normalize_text, number_words, wer


@pytest.mark.parametrize(
    "n, text",
    [
        (0, "không"),
        (5, "năm"),
        (10, "mười"),
        (15, "mười lăm"),
        (21, "hai mươi mốt"),
        (30, "ba mươi"),
        (105, "một trăm linh năm"),
        (134, "một trăm ba mươi bốn"),
        (2026, "hai nghìn không trăm hai mươi sáu"),
        (1500000, "một triệu năm trăm nghìn"),
    ],
)
def test_number_words(n, text):
    assert " ".join(number_words(n)) == text


def test_canonical_merges_numbers_spelling_and_tone_placement():
    assert normalize_text("Đặt báo thức 5 giờ, huỷ 1.500.000 ngàn", canonical=True) == normalize_text("đặt báo thức năm giờ hủy một triệu năm trăm nghìn nghìn", canonical=True)
    assert normalize_text("Hòa 5") == ["hòa", "5"]


def test_wer_canonical():
    refs, hyps = ["Đặt báo thức 5 giờ nhé"], ["đặt báo thức năm giờ nhé"]
    assert wer(refs, hyps)[0] == pytest.approx(1 / 6)
    assert wer(refs, hyps, canonical=True)[0] == 0.0


def test_fold_split_partitions_ids():
    from scripts.finetune_asr import fold_split

    ids = [f"train_{i:04d}" for i in range(23)]
    held = [fold_split(ids, 4, k, 0)[1] for k in range(4)]
    assert sorted(i for h in held for i in h) == sorted(ids)
    train, out = fold_split(ids, 4, 1, 0)
    assert not set(train) & set(out) and len(train) + len(out) == len(ids)

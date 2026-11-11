from __future__ import annotations

from scripts.kaggle_asr_benchmark import wer
from src.asr import wer as repo_wer

PAIRS = (["Bật đèn phòng khách 50 phần trăm!", "Mai trời có nắng không?"], ["bật đến phòng khách năm mươi phần trăm", "mai trời có nắng không"])


def test_standalone_wer_matches_repo_wer() -> None:
    # the Kaggle script cannot import src/, so its copy must give the same numbers
    assert abs(wer(*PAIRS) - 100 * repo_wer(*PAIRS)[0]) < 1e-9
    assert wer(["a b"], ["a b"]) == 0.0

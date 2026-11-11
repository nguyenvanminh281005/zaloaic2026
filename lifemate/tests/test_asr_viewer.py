from __future__ import annotations

from scripts.asr_viewer import diff_segments
from src.asr import edit_distance, normalize_text


def marked(segments: list, kind: str) -> list:
    return [s["t"] for s in segments if s["k"] == kind]


def test_diff_marks_substitution_insertion_and_deletion() -> None:
    segments, errors, words = diff_segments("Nhắc tôi lúc tám rưỡi tối mai nhé", "nhắc tôi lúc tắm duỗi tối mai")
    assert marked(segments, "sub") == ["tắm", "duỗi"] and marked(segments, "del") == ["nhé"]
    assert errors == 3 and words == 8
    segments, errors, _ = diff_segments("đặt báo thức", "đặt cái báo thức")
    assert marked(segments, "ins") == ["cái"] and errors == 1


def test_diff_keeps_hypothesis_text_and_ignores_case_and_punctuation() -> None:
    hyp = "Ờ, nếu mai mưa thì thôi."
    segments, errors, _ = diff_segments("ờ nếu mai mưa thì thôi", hyp)
    assert errors == 0 and "".join(s["t"] for s in segments) == hyp


def test_diff_errors_match_wer_edit_distance() -> None:
    ref, hyp = "Bật đèn phòng khách 50 phần trăm thôi nha", "vận đến phòng khách năm mươi phần trăm thôi nhạc"
    assert diff_segments(ref, hyp)[1] == edit_distance(normalize_text(ref), normalize_text(hyp))
    assert diff_segments("", "")[1:] == (0, 0)

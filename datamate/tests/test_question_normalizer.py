from __future__ import annotations

import pytest

from src.question_normalizer import fold_question, name_words, normalize_question, untelex_word


@pytest.mark.parametrize(
    "typed, expected",
    [
        ("thangs", "tháng"),
        ("tawng", "tăng"),
        ("giamr", "giảm"),
        ("ddeems", "đếm"),
        ("soos", "số"),
        ("thuoocj", "thuộc"),
        ("nhieeu", "nhiêu"),
        ("ddown", "đơn"),
        ("dduwowcj", "được"),
        ("Thangs", "Tháng"),
    ],
)
def test_untelex_repairs_telex_words(typed: str, expected: str) -> None:
    assert untelex_word(typed) == expected


@pytest.mark.parametrize("word", ["Tam", "Ha", "total", "size", "Power", "gas", "Max", "Air", "Omachi", "NV001"])
def test_untelex_keeps_names_and_foreign_words(word: str) -> None:
    assert untelex_word(word) == word


def test_shop_names_are_never_read_as_telex() -> None:
    keep = name_words(["Kem Sees Cream"])
    assert untelex_word("Sees", keep) == "Sees"


def test_shorthand_is_expanded() -> None:
    assert normalize_question("tháng 8/2025 quán bán đc bn ly size m") == "tháng 8/2025 quán bán được bao nhiêu ly size m"
    assert normalize_question("dthu hqua la bnhiu z") == "doanh thu hôm qua la bao nhiêu vậy"
    assert normalize_question("so cùng kỳ năm trước, doanh thu thangs 5/2026 tawng/giamr mấy %") == (
        "so cùng kỳ năm trước, doanh thu tháng 5/2026 tăng/giảm mấy %"
    )


def test_customer_name_without_diacritics_is_untouched() -> None:
    assert normalize_question("cho hoi khach Ha Anh Tam mua bao nhieu") == "cho hoi khach Ha Anh Tam mua bao nhiêu"


def test_kho_is_not_khong() -> None:
    assert "kho" in normalize_question("ton kho hom nay").split()


def test_fold_is_one_form_for_accented_and_plain() -> None:
    assert fold_question("bán được bao nhiêu ly") == fold_question("ban dc bn ly") == "ban duoc bao nhieu ly"

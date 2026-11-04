from __future__ import annotations

from src.answer import format_date, format_number, format_sql_result
from src.evaluator import (
    match_boolean,
    match_date,
    match_list,
    match_number,
    match_string,
    match_table,
    normalize_vietnamese_string,
    score_single_prediction,
)


def test_normalize_vietnamese_string() -> None:
    assert normalize_vietnamese_string("  Sting dâu (330ml) - Lốc! ") == "sting dâu 330ml lốc"
    assert normalize_vietnamese_string("Xi măng Hà Tiên PCB40 bao 50kg") == "xi măng hà tiên pcb40 bao 50kg"


def test_match_string_and_alias() -> None:
    assert match_string("Sting dâu 330ml", "Sting dâu 330ml")
    assert match_string("sp0042", "Sting dâu 330ml", aliases=["SP0042"])
    assert not match_string("Sting dầu 330ml", "Sting dâu 330ml", aliases=["SP0042"])


def test_match_number_and_percent() -> None:
    assert match_number(48250000, 48250000)
    assert match_number(12.4500001, 12.45)
    assert match_number(-12.45, -12.45)
    assert not match_number(12.45, -12.45)


def test_match_list_and_table() -> None:
    ref_list = ["Cà phê sữa (M)", "Trà đào cam sả (M)"]
    aliases = [["SP0003"], ["SP0017"]]
    assert match_list(["SP0003", "trà đào cam sả m"], ref_list, aliases)
    assert not match_list(["Trà đào cam sả (M)", "Cà phê sữa (M)"], ref_list, aliases)

    ref_table = {
        "columns": ["khach_hang", "so_tien_no"],
        "rows": [["Chị Lan", 32000000], ["Anh Tú", 15000000]],
    }
    pred_table_reordered = {
        "columns": ["ten_khach", "no"],
        "rows": [["anh tú", 15000000], ["Chị Lan", 32000000.0]],
    }
    assert match_table(pred_table_reordered, ref_table)


def test_score_single_prediction_pa() -> None:
    ref_num = {"id": "q1", "type": "number", "answer": 100}
    assert score_single_prediction({"id": "q1", "type": "number", "answer": 100}, ref_num) == ("correct", 1)
    assert score_single_prediction({"id": "q1", "type": "abstain"}, ref_num) == ("abstain", 0)
    assert score_single_prediction(None, ref_num) == ("abstain", 0)
    assert score_single_prediction({"id": "q1", "type": "number", "answer": 99}, ref_num) == ("wrong", -1)

    ref_unans = {"id": "q2", "type": "unanswerable", "answer": None}
    assert score_single_prediction({"id": "q2", "type": "unanswerable", "reason": "Thiếu cột"}, ref_unans) == (
        "correct",
        1,
    )
    assert score_single_prediction({"id": "q2", "type": "number", "answer": 0}, ref_unans) == ("wrong", -1)


def test_format_sql_result() -> None:
    res = format_sql_result("q1", "number", ["doanh_thu"], [(48250000.0,)])
    assert res == {"id": "q1", "type": "number", "answer": 48250000}

    # Empty rows -> abstain
    res_empty = format_sql_result("q2", "number", ["doanh_thu"], [])
    assert res_empty == {"id": "q2", "type": "abstain"}

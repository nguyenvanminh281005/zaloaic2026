import pytest

from src.answer import format_sql_result
from src.ingest import ingest_business
from src.main import _align_answer_type, _shape_issues
from src.plan_repair import asks_total_group_count, repair_plan
from src.planner import AgentTurn
from src.query_tool import Step, run_steps
from src.question_normalizer import fold_question


QUESTION = "giai đoạn từ 25/06/2026 đến hết 01/07/2026 có tổng cộng mấy mặt hàng ế, bán không được món nào hả"


def test_unsold_count_repairs_a_name_source_to_number_of_groups(tmp_path):
    (tmp_path / "ban_hang.csv").write_text(
        "Mã đơn,Ngày,Tên hàng,Thành tiền,Trạng thái\n"
        "D1,01/06/2026,Nhang,100,Hoàn thành\n"
        "D2,02/06/2026,Nhang,100,Hoàn thành\n"
        "D3,03/06/2026,Mì,100,Hoàn thành\n"
        "D4,25/06/2026,Mì,100,Hoàn thành\n"
        "D5,26/06/2026,Trứng,100,Hoàn thành\n",
        encoding="utf-8",
    )
    db = ingest_business(tmp_path)
    try:
        turn = AgentTurn(answer_type="list", time_periods=[], steps=[
            Step(id="q1", tool="query", source="ban_hang", filters=[
                {"column": "ban_hang.ngay", "op": "between", "values": ["2026-06-25", "2026-07-01"]},
            ], group_by=["ban_hang.ten_hang"], metrics=[{"name": "n", "agg": "count"}]),
            Step(id="q2", tool="query", source="ban_hang", filters=[
                {"column": "ban_hang.ngay", "op": "<", "value": "2026-06-25"},
                {"column": "ban_hang.ten_hang", "op": "not_in_step", "step": "q1"},
            ], group_by=["ban_hang.ten_hang"], metrics=[{"name": "so_luong", "agg": "count"}]),
        ], answer_source=["q2.ten_hang"])
        _align_answer_type(turn, QUESTION)
        assert turn.answer_type == "number"
        notes = repair_plan(turn, db, fold_question(QUESTION), [])
        assert notes and turn.answer_source == ["q_dem.n"]
        assert not _shape_issues(turn, QUESTION, fold_question(QUESTION))
        result = run_steps(db, turn.steps, turn.answer_source)
        assert not result.errors and result.rows == [[1]]  # 1 item, not its 2 past sales
        assert format_sql_result("q", turn.answer_type, result.columns, result.rows) == {
            "id": "q", "type": "number", "answer": 1,
        }
        turn.answer_source = ["q2.so_luong"]
        assert any("từng nhóm" in e for e in _shape_issues(turn, QUESTION, fold_question(QUESTION)))
    finally:
        db.close()


@pytest.mark.parametrize("question", [
    "Liệt kê các mặt hàng ế", "Những mặt hàng nào không bán được?",
    "Liệt kê tên và cho biết có bao nhiêu mặt hàng ế",
    "Mỗi tháng có bao nhiêu mặt hàng ế?",
    "Ngày nào có mấy mặt hàng không bán được?",
])
def test_enumeration_and_breakdowns_are_not_forced_to_a_total(question):
    assert not asks_total_group_count(fold_question(question))
    turn = AgentTurn(answer_type="list", time_periods=[], steps=[])
    _align_answer_type(turn, question)
    assert turn.answer_type == "list"


@pytest.mark.parametrize("value", ["Nhang Quảng Trí bó", 1, "2026-06-25"])
def test_single_item_list_keeps_requested_type(value):
    assert format_sql_result("q", "list", ["item"], [(value,)]) == {
        "id": "q", "type": "list", "answer": [value],
    }

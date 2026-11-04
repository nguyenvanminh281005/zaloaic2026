from src.main import _top_k_plan_issues
from src.planner import AgentTurn, AtomicTurn
from src.query_tool import Step
from src.atomic_tools import AtomicStep


QUESTION = "tháng 12/2025 top 5 hàng chạy nhất là chi"


def ranking(limit):
    return Step(id="q1", tool="query", source="ban_hang", group_by=["ban_hang.ten_hang"],
                metrics=[{"name": "sl", "agg": "sum", "column": "ban_hang.so_luong"}],
                order_by=[{"key": "sl", "desc": True}], limit=limit)


def test_top_five_rejects_three_missing_and_oversized_limits():
    for limit in (3, None, 10):
        turn = AgentTurn(answer_type="list", time_periods=[], steps=[ranking(limit)], answer_source=["q1.ten_hang"])
        assert _top_k_plan_issues(turn, QUESTION)
    turn.steps[0].limit = 5
    assert not _top_k_plan_issues(turn, QUESTION)


def test_checks_upstream_truncation_but_not_unrelated_lookup():
    unrelated = ranking(1).model_copy(update={"id": "lookup"})
    final = Step(id="q2", tool="query", source="q1", limit=5)
    turn = AgentTurn(answer_type="list", time_periods=[], steps=[unrelated, ranking(3), final],
                     answer_source=["q2.ten_hang"])
    issues = _top_k_plan_issues(turn, QUESTION)
    assert len(issues) == 1 and "q1" in issues[0]
    turn.steps[1].limit = 5
    assert not _top_k_plan_issues(turn, QUESTION)
    assert not _top_k_plan_issues(turn, "liệt kê hàng chạy nhất")


def test_atomic_top_k_matches_requested_count():
    turn = AtomicTurn(answer_type="list", time_periods=[], steps=[
        AtomicStep(id="s1", tool="group_sum", args=["ban_hang", "ten_hang", "so_luong"]),
        AtomicStep(id="s2", tool="sort_desc", args=["s1", "gia_tri"]),
        AtomicStep(id="s3", tool="top_k", args=["s2", "3"]),
        AtomicStep(id="s4", tool="column_list", args=["s3", "ten_hang"]),
    ], answer_source=["s4"])
    assert _top_k_plan_issues(turn, QUESTION)
    turn.steps[2].args[1] = "5"
    assert not _top_k_plan_issues(turn, QUESTION)

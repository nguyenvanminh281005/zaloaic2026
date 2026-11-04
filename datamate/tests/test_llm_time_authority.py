from src.main import _date_issues, _planner_periods
from src.planner import AgentTurn, PeriodDecl, build_question_time_system_context, build_question_user_prompt
from src.query_tool import Filter, Step
from src.schema import BusinessSchemaProfile, ValueEntry


def test_time_hints_are_omitted_from_prompt():
    question = {"id": "q1", "question": "Doanh thu tháng 4/2026", "as_of_date": "2026-09-30"}
    prompt = build_question_user_prompt(
        question,
        BusinessSchemaProfile("fixture", ""),
    )

    assert "GỢI Ý KỲ THỜI GIAN" not in prompt
    assert "GỢI Ý QUY ĐỔI THỜI GIAN TƯƠNG ĐỐI" not in prompt
    assert "Hôm nay (`as_of_date`):" not in prompt
    assert "Doanh thu tháng 4/2026" in prompt
    assert "2026-09-30" in prompt
    assert "gợi ý" not in prompt.lower()


def test_question_prompt_does_not_add_fuzzy_entity_suggestions():
    profile = BusinessSchemaProfile(
        "fixture",
        "",
        value_entries=[
            ValueEntry(
                "products",
                "product_name",
                "Tên sản phẩm",
                "Sting dâu",
                "sting dâu",
                "sting dau",
            )
        ],
    )
    prompt = build_question_user_prompt(
        {"id": "q1", "question": "Doanh thu sản phẩm này", "as_of_date": "2026-09-30"},
        profile,
    )

    assert "FUZZY ENTITY LINKING" not in prompt
    assert "Sting dâu" not in prompt


def test_system_time_context_prefers_question_period_and_uses_as_of_date_as_anchor():
    context = build_question_time_system_context({
        "question": "Doanh thu tháng 4/2026",
        "as_of_date": "2026-09-30",
    })

    assert "Hôm nay là ngày `2026-09-30`" in context
    assert 'Khách hỏi: "Doanh thu tháng 4/2026"' in context
    assert "Ưu tiên thời gian/kỳ được nêu rõ trong câu hỏi" in context
    assert "không thay mốc đó bằng hôm nay" in context
    assert "không nhận kỳ do resolver/heuristic đề xuất" in context
    assert "không tự suy ra khoảng thời gian khác" in context


def test_system_time_context_does_not_make_up_a_missing_anchor():
    context = build_question_time_system_context({"question": "Doanh thu hôm nay"})

    assert "Hôm nay là ngày `không được cung cấp`" in context
    assert "lấy hôm nay làm mốc" in context
    assert "không tự suy ra khoảng thời gian khác" in context


def test_date_guard_uses_planner_declared_periods_not_resolver_periods():
    turn = AgentTurn(
        answer_type="number",
        time_periods=[PeriodDecl(mention="kỳ model chọn", start="2026-03-01", end="2026-03-31")],
        steps=[
            Step(
                id="q1",
                tool="query",
                source="sales",
                filters=[
                    Filter(
                        column="sales.ngay",
                        op="between",
                        values=["2026-03-01", "2026-03-31"],
                    )
                ],
            )
        ],
    )

    assert _date_issues(turn.steps, _planner_periods(turn)) == []


def test_date_guard_only_flags_dates_inconsistent_with_planner_periods():
    turn = AgentTurn(
        answer_type="number",
        time_periods=[PeriodDecl(mention="tháng 3", start="2026-03-01", end="2026-03-31")],
        steps=[
            Step(
                id="q1",
                tool="query",
                source="sales",
                filters=[
                    Filter(
                        column="sales.ngay",
                        op="between",
                        values=["2026-04-01", "2026-04-30"],
                    )
                ],
            )
        ],
    )

    issues = _date_issues(turn.steps, _planner_periods(turn))
    assert issues and "các kỳ bạn đã khai báo" in issues[0]


def test_date_guard_does_not_constrain_plan_without_declared_periods():
    turn = AgentTurn(
        answer_type="number",
        time_periods=[],
        steps=[
            Step(
                id="q1",
                tool="query",
                source="sales",
                filters=[
                    Filter(
                        column="sales.ngay",
                        op="between",
                        values=["2026-04-01", "2026-04-30"],
                    )
                ],
            )
        ],
    )

    assert _date_issues(turn.steps, _planner_periods(turn)) == []

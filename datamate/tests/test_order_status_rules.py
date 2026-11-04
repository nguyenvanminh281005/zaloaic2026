"""Revenue, cancelled counts and cancellation rates must use different populations."""
from types import SimpleNamespace

import pytest

from src.ingest import ingest_business
from src.main import _atomic_issues, _result_issues, _semantic_issues
from src.planner import AgentTurn, AtomicTurn
from src.atomic_tools import AtomicStep, run_atomic_steps
from src.query_tool import Filter, Step, run_steps
from src.result_tools import ResultStep
from src.schema import build_schema_profile
from src.tools import ToolBox


@pytest.fixture
def db(tmp_path):
    (tmp_path / "ban_hang.csv").write_text(
        "Mã hóa đơn,Ngày tháng,Nội dung,Thanh tien,Kết quả\n"
        "D1,01/12/2025,Tương ớt Chinsu 250g,100,Xong\n"
        "D2,02/12/2025,Tương ớt Chinsu 250g,200,Đã hủy\n"
        "D2,02/12/2025,Hàng khác,50,Đã hủy\n"
        "D3,03/12/2025,Tương ớt Chinsu 250g,300,Đổi trả\n"
        "D4,04/12/2025,Tương ớt Chinsu 250g,400,Đang giao\n",
        encoding="utf-8",
    )
    database = ingest_business(tmp_path)
    yield database
    database.close()


STATUS = "ban_hang.ket_qua"
ORDER = "ban_hang.ma_hoa_don"
VALID = {"column": STATUS, "op": "not_contains_any", "values": ["hủy", "trả"]}
CANCELLED = {"column": STATUS, "op": "contains_any", "values": ["hủy"]}


def turn(filters, metric=None):
    return AgentTurn(answer_type="number", time_periods=[], steps=[Step(
        id="q1", tool="query", source="ban_hang", filters=filters,
        metrics=[metric or {"name": "dt", "agg": "sum", "column": "ban_hang.thanh_tien"}],
    )])


def test_named_item_revenue_requires_status_and_includes_shipping(db):
    question = "thang 12/2025 ban tuong ot chinsu 250g duoc bao nhieu tien"
    assert any("Thiếu lọc đơn hợp lệ" in x for x in _semantic_issues(turn([]), question, db))
    good = turn([VALID])
    assert not _semantic_issues(good, question, db)
    result = run_steps(db, good.steps, [])
    assert not result.errors and result.rows == [[500]]  # completed + shipping
    toolbox = ToolBox(db, build_schema_profile(db))
    assert STATUS in toolbox.status_columns()
    assert toolbox.call("distinct_values", STATUS)["ok"]


def test_cancelled_count_counts_orders_not_lines_or_returns(db):
    metric = {"name": "n", "agg": "count_distinct", "column": ORDER}
    question = "Tháng 12/2025 có bao nhiêu đơn bị huỷ?"
    good = turn([CANCELLED], metric)
    assert not _semantic_issues(good, question, db)
    result = run_steps(db, good.steps, [])
    assert not result.errors and result.rows == [[1]]  # D2 has two lines; D3 is returned
    assert any("Đếm đơn huỷ" in x for x in _semantic_issues(turn([VALID], metric), question, db))


def test_order_counting_warns_when_plan_counts_repeated_order_keys(db):
    question = "Tháng 12/2025 có bao nhiêu đơn hàng?"
    query = turn([VALID], {"name": "n", "agg": "count", "column": ORDER})
    assert any("count thường" in issue for issue in _semantic_issues(query, question, db))

    query.steps[0].metrics[0].distinct = True
    assert not any("count thường" in issue for issue in _semantic_issues(query, question, db))

    result = SimpleNamespace(
        steps=[ResultStep(
            id="r1",
            tool="aggregate",
            source_id="ban_hang",
            measures=[{"name": "n", "op": "count", "column": "ma_hoa_don"}],
        )],
    )
    assert any("count thường" in issue for issue in _result_issues(result, question, None))


def test_cancellation_rate_denominator_contains_all_statuses(db):
    plan = AgentTurn(answer_type="percent", time_periods=[], steps=[
        Step(id="q1", tool="query", source="ban_hang", metrics=[
            {"name": "total", "agg": "count_distinct", "column": ORDER},
            {"name": "cancelled", "agg": "count_distinct", "column": ORDER, "where": [CANCELLED]},
        ]),
        Step(id="c1", tool="compute", op="pct", a="q1.cancelled", b="q1.total"),
    ], answer_source=["c1"])
    question = "Tháng 12/2025 tỉ lệ đơn huỷ là bao nhiêu %?"
    assert not _semantic_issues(plan, question, db)
    result = run_steps(db, plan.steps, plan.answer_source)
    assert not result.errors and result.rows == [[25.0]]  # 1 / 4, includes returned + shipping
    plan.steps[0].filters = [Filter(**VALID)]
    assert any("Tỉ lệ huỷ" in x for x in _semantic_issues(plan, question, db))


def atomic(*steps):
    return AtomicTurn(answer_type="number", time_periods=[], steps=[
        AtomicStep(id=f"s{i}", tool=tool, args=args)
        for i, (tool, args) in enumerate(steps, 1)
    ], answer_source=[f"s{len(steps)}"])


def test_atomic_revenue_and_cancelled_counts_are_separate(db):
    revenue = atomic(("table", ["ban_hang"]), ("sum", ["s1", "thanh_tien"]))
    question = "bán tương ớt Chinsu 250g được bao nhiêu tiền"
    assert any("Thiếu lọc đơn hợp lệ" in x for x in _atomic_issues(revenue, question, db))
    cancelled = atomic(("table", ["ban_hang"]), ("cancelled_orders", ["s1"]),
                       ("count_distinct", ["s2", "ma_hoa_don"]))
    question = "Có bao nhiêu đơn bị hủy?"
    assert not _atomic_issues(cancelled, question, db)
    result = run_atomic_steps(db, cancelled.steps, "s3")
    assert not result.errors and result.rows == [[1]]
    cancelled.steps[1].tool = "valid_orders"
    assert any("Đếm đơn huỷ" in x for x in _atomic_issues(cancelled, question, db))

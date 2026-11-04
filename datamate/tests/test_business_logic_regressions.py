"""Regression coverage for reported debt, pharmacy, threshold and unit failures.

Fixtures deliberately vary from training answers: production code must not depend on question IDs.
"""
import json
import time

import duckdb
import pytest

from src.atomic_tools import AtomicStep, run_atomic_steps
from src.ingest import BusinessDatabase, TableMetadata, ingest_business
from src.main import _advance, _advance_atomic, _QuestionState, _requires_valid_orders, _top_k_plan_issues
from src.planner import AgentTurn, build_business_system_prompt, parse_agent_turn
from src.plan_repair import repair_plan
from src.query_tool import Step, run_steps
from src.question_normalizer import fold_question
from src.schema import BusinessSchemaProfile
from src.tools import ToolBox, is_unique_key


@pytest.fixture
def db():
    conn = duckdb.connect(":memory:")
    statements = [
        "CREATE TABLE orders AS SELECT * FROM (VALUES ('D1',10000000,'2025-10-05'),"
        "('D2',1000000,'2025-10-06'),('D3',2000000,'2025-11-01')) t(ma_don,total,ngay_mua)",
        "CREATE TABLE payments AS SELECT * FROM (VALUES ('D1',1000000,'2025-10-05'),"
        "('D1',3000000,'2025-11-05'),('D1',2000000,'2025-12-01'),"
        "('D2',1500000,'2025-10-06')) t(ma_don,amount,ngay_tra)",
        "CREATE TABLE sales AS SELECT * FROM (VALUES ('D1','A',30,100),('D1','A',20,200),"
        "('D2','A',10,300),('D3','B',1,400),('D3','C',1,500)) t(ma_don,ma_hang,qty,revenue)",
        "CREATE TABLE drugs AS SELECT * FROM (VALUES ('A',TRUE,'A + B + C'),"
        "('B',FALSE,'A')) t(ma_hang,rx,hoat_chat)",
        "CREATE TABLE ledger AS SELECT * FROM (VALUES ('A','2025-11-01',1,10),"
        "('A','2025-11-01',2,61),('A','2025-12-01',3,500),('B','2025-10-01',4,9)) t(ma_hang,ngay,seq,ton)",
        "CREATE TABLE units AS SELECT * FROM (VALUES ('A','gói','hộp',24),('B','m³','xe',4)) "
        "t(ma_hang,don_vi_co_ban,don_vi_lon,he_so)",
    ]
    for statement in statements:
        conn.execute(statement)
    result = BusinessDatabase("fixture", conn, "")
    for (table,) in conn.execute("SHOW TABLES").fetchall():
        cols = {row[0]: row[1] for row in conn.execute(f'DESCRIBE "{table}"').fetchall()}
        result.tables[table] = TableMetadata(table, [table], 0, {c: c for c in cols}, cols)
    yield result
    result.close()


def S(i, tool, *args):
    return AtomicStep(id=f"s{i}", tool=tool, args=list(args))


def test_debt_is_positive_balance_per_order_after_dated_payments(db):
    steps = [
        S(1, "filter_le", "payments", "ngay_tra", "2025-11-30"),
        S(2, "attach_sum", "orders", "ma_don", "s1", "ma_don", "amount", "paid"),
        S(3, "calculate_column", "s2", "total", "-", "paid", "debt"),
        S(4, "filter_gt", "s3", "debt", "0"), S(5, "sum", "s4", "debt"),
    ]
    result = run_atomic_steps(db, steps, "s5")
    assert not result.errors, result.errors
    assert result.rows == [[8000000]]  # D1 6m + D3 2m, D2's overpayment cannot offset debt


def test_query_debt_left_join_preserves_orders_without_payments(db):
    steps = [
        Step(id="q1", tool="query", source="payments", group_by=["payments.ma_don"],
             filters=[{"column": "payments.ngay_tra", "op": "<=", "value": "2025-11-30"}],
             metrics=[{"name": "paid", "agg": "sum", "column": "payments.amount"}]),
        Step(id="q2", tool="query", source="orders", left_joins=["orders.ma_don = q1.ma_don"],
             group_by=["orders.ma_don"],
             metrics=[{"name": "debt", "agg": "sum", "column": "orders.total", "op": "-",
                       "column2": "q1.paid", "column2_default": 0}],
             having=[{"column": "debt", "op": ">", "value": "0"}]),
        Step(id="q3", tool="query", source="q2", metrics=[{"name": "n", "agg": "sum", "column": "q2.debt"}]),
    ]
    result = run_steps(db, steps, ["q3.n"])
    assert not result.errors, result.errors
    assert result.rows == [[8000000]]


def test_repayment_is_after_purchase_date_and_in_payment_period(db):
    steps = [S(1, "attach_column", "payments", "ma_don", "orders", "ma_don", "ngay_mua"),
             S(2, "filter_compare", "s1", "ngay_tra", ">", "ngay_mua"),
             S(3, "filter_between", "s2", "ngay_tra", "2025-11-01", "2025-11-30"),
             S(4, "sum", "s3", "amount")]
    result = run_atomic_steps(db, steps, "s4")
    assert not result.errors, result.errors
    assert result.rows == [[3000000]]


def test_query_comparison_between_columns(db):
    step = Step(id="q1", tool="query", source="payments", joins=["payments.ma_don = orders.ma_don"],
                filters=[{"column": "date(payments.ngay_tra)", "op": ">", "column2": "date(orders.ngay_mua)"},
                         {"column": "payments.ngay_tra", "op": "between", "values": ["2025-11-01", "2025-11-30"]}],
                metrics=[{"name": "n", "agg": "sum", "column": "payments.amount"}])
    result = run_steps(db, [step], ["q1.n"])
    assert not result.errors, result.errors
    assert result.rows == [[3000000]]


def test_latest_inventory_then_whole_packs_and_remainder(db):
    prefix = [S(1, "filter_le", "ledger", "ngay", "2025-11-30"),
              S(2, "latest_rows", "s1", "ma_hang", "ngay", "seq"),
              S(3, "attach_column", "s2", "ma_hang", "units", "ma_hang", "he_so")]
    for op, expected in [("floordiv", {"A": 2, "B": 2}), ("mod", {"A": 13, "B": 1})]:
        result = run_atomic_steps(db, prefix + [S(4, "calculate_column", "s3", "ton", op, "he_so", "packs")], "s4")
        assert not result.errors, result.errors
        assert {r[0]: r[-1] for r in result.rows} == expected


def test_latest_inventory_refuses_ambiguous_ties(db):
    db.conn.execute("INSERT INTO ledger VALUES ('A','2025-12-01',3,999)")
    result = run_atomic_steps(db, [S(1, "latest_rows", "ledger", "ma_hang", "ngay", "seq")], "s1")
    assert result.errors and "mốc cuối trùng" in result.errors[0]


def test_query_latest_inventory_is_filtered_before_latest_selection(db):
    steps = [Step(id="q1", tool="query", source="ledger", latest_by=["ledger.ma_hang", "ledger.ngay", "ledger.seq"],
                  filters=[{"column": "ledger.ngay", "op": "<=", "value": "2025-11-30"}],
                  metrics=[{"name": "ma_hang", "agg": "value", "column": "ledger.ma_hang"},
                           {"name": "ton", "agg": "value", "column": "ledger.ton"}]),
             Step(id="q2", tool="query", source="q1", metrics=[{"name": "n", "agg": "sum", "column": "q1.ton"}])]
    result = run_steps(db, steps, ["q2.n"])
    assert not result.errors, result.errors
    assert result.rows == [[70]]


@pytest.mark.parametrize("op,expected", [("floordiv", 2), ("mod", 13)])
def test_scalar_pack_split_and_literal_column_calculation(db, op, expected):
    result = run_atomic_steps(db, [S(1, op, "61", "24")], "s1")
    assert not result.errors and result.rows == [[expected]]
    steps = [S(1, "filter_eq", "ledger", "seq", "2"), S(2, "calculate_column", "s1", "ton", op, "24", "n")]
    result = run_atomic_steps(db, steps, "s2")
    assert not result.errors, result.errors
    assert result.rows[0][-1] == expected


def test_otc_is_complement_including_non_drug_product(db):
    steps = [S(1, "filter_eq", "drugs", "rx", "true"), S(2, "distinct", "s1", "ma_hang"),
             S(3, "filter_not_in", "sales", "ma_hang", "s2"), S(4, "sum", "s3", "revenue")]
    result = run_atomic_steps(db, steps, "s4")
    assert not result.errors, result.errors
    assert result.rows == [[900]]  # B false + C absent from drug catalog


def test_active_ingredient_combination_requires_exact_match(db):
    steps = [S(1, "filter_eq", "drugs", "hoat_chat", "A"), S(2, "distinct", "s1", "ma_hang"),
             S(3, "filter_in", "sales", "ma_hang", "s2"), S(4, "sum", "s3", "revenue")]
    result = run_atomic_steps(db, steps, "s4")
    assert not result.errors and result.rows == [[400]]


def test_inclusive_threshold_counts_products_not_sales_lines(db):
    steps = [S(1, "group_count_distinct", "sales", "ma_hang", "ma_don"),
             S(2, "filter_between", "s1", "gia_tri", "2", "3"), S(3, "count_rows", "s2")]
    result = run_atomic_steps(db, steps, "s3")
    assert not result.errors and result.rows == [[1]]


@pytest.mark.parametrize("source", ["q1", "q1.n", "q1.ma_hang"])
def test_threshold_plan_repairs_metric_and_whole_frame_sources(db, source):
    turn = AgentTurn(answer_type="number", time_periods=[], steps=[Step(
        id="q1", tool="query", source="sales", group_by=["sales.ma_hang"],
        metrics=[{"name": "n", "agg": "count_distinct", "column": "sales.ma_don"}],
        having=[{"column": "n", "op": ">=", "value": "2"}], limit=1,
    )], answer_source=[source])
    assert repair_plan(turn, db, fold_question("có mấy mặt hàng ở từ 2 đơn trở lên"), [])
    result = run_steps(db, turn.steps, turn.answer_source)
    assert not result.errors and result.rows == [[1]]


def test_cte_preserves_dates_instead_of_treating_them_as_numbers(db):
    steps = [Step(id="q1", tool="query", source="payments", group_by=["payments.ngay_tra"],
                  metrics=[{"name": "n", "agg": "sum", "column": "payments.amount"}]),
             Step(id="q2", tool="query", source="q1", filters=[{"column": "q1.ngay_tra", "op": ">=", "value": "2025-11-01"}],
                  metrics=[{"name": "n", "agg": "sum", "column": "q1.n"}])]
    result = run_steps(db, steps, ["q2.n"])
    assert not result.errors and result.rows == [[5000000]]


def test_even_one_duplicate_key_is_not_unique(db):
    db.conn.execute("CREATE TABLE lookup AS SELECT i AS id FROM range(1000) t(i) UNION ALL SELECT 5")
    assert not is_unique_key(db, "lookup", "id", {})


def test_unit_check_scans_all_units_and_normalizes_cubic_metres(db):
    toolbox = ToolBox(db, BusinessSchemaProfile("fixture", ""))
    assert toolbox.call("check_unit", "m3")["matches"] == [
        {"table": "units", "column": "don_vi_co_ban", "value": "m³", "role": "base"}]
    assert not toolbox.call("check_unit", "kg")["unit_exists"]
    assert toolbox.call("check_unit", "hộp")["unit_exists"]


def test_missing_attribute_is_distinct_from_failed_execution(db):
    toolbox = ToolBox(db, BusinessSchemaProfile("fixture", ""))
    result = toolbox.call("check_value_exists", json.dumps({"table": "orders", "column": "gender", "value": "male"}))
    assert result["ok"] and not result["column_exists"]
    assert fold_question("revenue hàng hông kê đơn") == "doanh thu hang khong ke don"
    prompt = build_business_system_prompt("RULEBOOK", BusinessSchemaProfile("fixture", "SCHEMA"))
    assert "PHẦN BÙ" in prompt and "unanswerable" in prompt


def test_query_mode_moves_join_into_its_own_tool():
    prompt = build_business_system_prompt("RULEBOOK", BusinessSchemaProfile("fixture", "SCHEMA"), tool_mode="query")
    assert 'join_rows' in prompt and 'key_mapping' in prompt
    assert 'JSON `ResultTurn`' in prompt
    assert 'CÔNG THỨC GỌI TOOL `query`' not in prompt
    assert "KHÔNG join bảng" in build_business_system_prompt(
        "RULEBOOK", BusinessSchemaProfile("fixture", "SCHEMA"), tool_mode="atomic"
    )


def test_partial_lot_return_excludes_whole_order_with_arbitrary_sheet_name(tmp_path):
    (tmp_path / "sales.csv").write_text(
        "Mã đơn hàng,Tên sản phẩm,Số lượng,Trạng thái đơn hàng\n"
        "D1,A,3,Hoàn thành\nD1,B,4,Hoàn thành\nD2,A,5,Đã huỷ\nD3,C,6,Hoàn thành\n", encoding="utf-8")
    (tmp_path / "export_lots.csv").write_text(
        "Mã đơn hàng,Mã lô,Số lượng trả\nD1,L1,1\nD2,L2,1\nD3,L3,0\n", encoding="utf-8")
    data = ingest_business(tmp_path)
    try:
        result = run_atomic_steps(data, [S(1, "valid_orders", "sales"), S(2, "sum", "s1", "so_luong")], "s2")
        assert not result.errors and result.rows == [[6]]
        assert data.conn.execute("SELECT DISTINCT trang_thai_don_hang FROM sales WHERE ma_don_hang='D2'").fetchall() == [("Đã hủy",)]
    finally:
        data.close()


def test_query_can_scale_a_column_by_constant(db):
    step = Step(id="q1", tool="query", source="sales", metrics=[
        {"name": "n", "agg": "sum", "column": "sales.qty", "op": "*", "constant": 30}])
    result = run_steps(db, [step], ["q1.n"])
    assert not result.errors and result.rows == [[1860]]


@pytest.mark.parametrize("atomic", [False, True])
def test_zero_result_is_not_forced_into_abstention(db, atomic):
    state = _QuestionState(q_rec={"id": "q_zero", "question": "có bao nhiêu dòng số lượng trên 999", "as_of_date": "2025-11-30"},
                           t0=time.perf_counter(), log={"turns": []})
    toolbox = ToolBox(db, BusinessSchemaProfile("fixture", ""))
    plan = {"answer_type": "number", "time_periods": [], "answer_source": ["s2" if atomic else "q1"]}
    plan["steps"] = ([S(1, "filter_gt", "sales", "qty", "999").model_dump(), S(2, "count_rows", "s1").model_dump()] if atomic else
                     [{"id": "q1", "tool": "query", "source": "sales", "filters": [{"column": "sales.qty", "op": ">", "value": "999"}],
                       "metrics": [{"name": "n", "agg": "count"}]}])
    if atomic:
        _advance_atomic(state, json.dumps(plan), {}, db, toolbox, 3)
    else:
        _advance(state, json.dumps(plan), {}, db, toolbox, 10, 3)
    assert state.final_pred == {"id": "q_zero", "type": "number", "answer": 0}


def test_plan_waits_for_new_lookup_evidence_before_execution(db):
    state = _QuestionState(q_rec={"id": "q_lookup", "question": "có bao nhiêu dòng", "as_of_date": "2025-11-30"},
                           t0=time.perf_counter(), log={"turns": []})
    toolbox = ToolBox(db, BusinessSchemaProfile("fixture", ""))
    plan = {"answer_type": "number", "time_periods": [],
            "lookups": [{"tool": "describe_table", "arg": "sales"}],
            "steps": [{"id": "q1", "tool": "query", "source": "sales", "metrics": [{"name": "n", "agg": "count"}]}],
            "answer_source": ["q1.n"]}
    trace = {}
    _advance(state, json.dumps(plan), trace, db, toolbox, 10, 3)
    assert state.final_pred is None and trace["awaiting_lookup_results"]
    _advance(state, json.dumps(plan), {}, db, toolbox, 10, 3)  # cached lookup; evidence now visible
    assert state.final_pred == {"id": "q_lookup", "type": "number", "answer": 5}


def test_parser_preserves_the_final_formula_beyond_eight_steps():
    steps = [{"id": f"c{i}", "tool": "compute", "op": "add", "a": "1", "b": "2"} for i in range(1, 10)]
    turn = parse_agent_turn(json.dumps({"answer_type": "number", "time_periods": [], "steps": steps, "answer_source": ["c9"]}))
    assert turn is not None and len(turn.steps) == 9 and turn.steps[-1].id == "c9"


def test_multiple_requested_values_and_implicit_top_five_are_guarded():
    turn = AgentTurn(answer_type="number", time_periods=[], steps=[Step(
        id="q1", tool="query", source="orders", group_by=["orders.ma_don"],
        metrics=[{"name": "debt", "agg": "sum", "column": "orders.total"}],
        order_by=[{"key": "debt", "desc": True}],
    )], answer_source=["q1"])
    assert _top_k_plan_issues(turn, "cho bảng 5 khách còn nợ nhiều nhất kèm số tiền còn nợ")
    assert _requires_valid_orders(fold_question("số sản phẩm xuất hiện ở từ 140 đơn hàng khác nhau trở lên"))


@pytest.mark.parametrize("bounds,want", [(["0", "7"], 3), (["8", "15"], 2), (["16"], 1)])
def test_age_bucket_inclusive_boundaries_and_no_future_orders(db, bounds, want):
    db.conn.execute("CREATE TABLE ages AS SELECT * FROM (VALUES ('2025-11-30'),('2025-11-29'),"
                    "('2025-11-23'),('2025-11-22'),('2025-11-15'),('2025-11-14'),('2025-12-01')) t(ngay)")
    db.tables["ages"] = TableMetadata("ages", ["ages"], 7, {"ngay": "Ngày"}, {"ngay": "VARCHAR"})
    step = Step(id="q1", tool="query", source="ages", filters=[
        {"column": "ages.ngay", "op": "age_between", "value": "2025-11-30", "values": bounds}],
        metrics=[{"name": "n", "agg": "count"}])
    result = run_steps(db, [step], ["q1.n"])
    assert not result.errors and result.rows == [[want]]
    steps = [S(1, "add_age_days", "ages", "ngay", "2025-11-30")]
    steps += [S(2, "filter_between", "s1", "tuoi_ngay", *bounds)] if len(bounds) == 2 else [S(2, "filter_ge", "s1", "tuoi_ngay", bounds[0])]
    result = run_atomic_steps(db, steps + [S(3, "count_rows", "s2")], "s3")
    assert not result.errors and result.rows == [[want]]

from __future__ import annotations

import json
import time

import pytest

from src.ingest import ingest_business
from src.logging_utils import to_submission_record
from src.main import _advance, _QuestionState
from src.planner import (
    build_business_system_prompt,
    build_question_user_prompt,
    parse_agent_turn,
)
from src.query_tool import Step, run_steps
from src.rulebook_index import RulebookIndex
from src.schema import build_schema_profile
from src.tools import ToolBox


@pytest.fixture(scope="module")
def toolbox(tmp_path_factory: pytest.TempPathFactory) -> ToolBox:
    biz = tmp_path_factory.mktemp("biz_test")
    (biz / "san_pham.csv").write_text(
        "Mã hàng,Tên hàng,ĐVT\nSP01,Mì Omachi sườn hầm,gói\nSP02,Trà sữa trân châu,ly\nSP03,Bánh mì,cái\n",
        encoding="utf-8",
    )
    (biz / "phieu_nhap.csv").write_text(
        "Mã nhập hàng,Thời gian,Trạng thái\nPN1,05/01/2025,Đã nhập hàng\nPN2,20/01/2025,Đã nhập hàng\nPN3,25/01/2025,Đã huỷ\n",
        encoding="utf-8",
    )
    (biz / "chi_tiet_nhap.csv").write_text(
        "Mã nhập hàng,Mã hàng,Số lượng,Đơn giá\nPN1,SP01,6,207000\nPN1,SP02,2,15000\nPN2,SP01,5,201000\n"
        "PN3,SP01,100,1\nPN2,SP03,2,5000\n",
        encoding="utf-8",
    )
    (biz / "README.md").write_text("Cửa hàng tạp hóa kiểm thử.", encoding="utf-8")
    db = ingest_business(biz)
    rules = RulebookIndex("## 1. Quy tắc\nChỉ tính các giao dịch hợp lệ.")
    return ToolBox(db, build_schema_profile(db), rules=rules)


NH, CT = "phieu_nhap", "chi_tiet_nhap"
AVG_STEP = {
    "id": "q1",
    "tool": "query",
    "source": NH,
    "joins": [f"{NH}.ma_nhap_hang = {CT}.ma_nhap_hang"],
    "filters": [
        {"column": f"{NH}.thoi_gian", "op": "between", "values": ["2025-01-01", "2025-01-31"]},
        {"column": f"{NH}.trang_thai", "op": "not_contains_any", "values": ["hủy"]},
        {"column": f"{CT}.ma_hang", "op": "=", "value": "SP01"},
    ],
    "metrics": [{"name": "gia_bq", "agg": "weighted_avg", "column": f"{CT}.don_gia", "column2": f"{CT}.so_luong"}],
}


def test_required_tool_contract_and_question_scoped_refs(toolbox: ToolBox) -> None:
    assert set(toolbox._tools) == {
        "read_document",
        "describe_table",
        "preview_rows",
        "search_values",
        "filter_rows",
        "filter_range",
        "select_columns",
        "distinct_rows",
        "filter_in",
        "filter_not_in",
        "aggregate",
        "count_rows",
        "derive_column",
        "sort_rows",
        "slice_rows",
    }
    description = toolbox.call("describe_table", {"table_id": NH})
    assert description["row_count"] == 3
    assert "ma_nhap_hang" in description["known_keys"]

    filtered = toolbox.call(
        "filter_rows",
        {"ref_id": CT, "column": "ma_hang", "operator": "=", "value": "SP01"},
        scope="question-a",
    )
    assert filtered["ref_id"] == "r1" and filtered["row_count"] == 3
    aggregate = toolbox.call(
        "aggregate",
        {
            "ref_id": filtered["ref_id"],
            "group_columns": [],
            "value_column": "so_luong",
            "function": "sum",
        },
        scope="question-a",
    )
    columns, rows = toolbox.read_result(aggregate["ref_id"], "question-a")
    assert columns == ["sum_so_luong"]
    assert rows == [(111,)]
    assert not toolbox.call(
        "preview_rows",
        {"ref_id": "r1", "offset": 0, "limit": 1},
        scope="question-b",
    )["ok"]


def test_data_tool_ranges_joins_and_safe_derived_columns(toolbox: ToolBox) -> None:
    doc = toolbox.call("read_document", {"document_id": "readme"})
    assert doc["content"] == "Cửa hàng tạp hóa kiểm thử."
    section = toolbox.call("read_document", {"document_id": "rulebook:1"})
    assert "giao dịch hợp lệ" in section["content"]

    selected = toolbox.call("select_columns", {"ref_id": CT, "columns": ["ma_hang"]})
    assert selected["columns"] == ["ma_hang"]

    ranged = toolbox.call(
        "filter_range",
        {"ref_id": CT, "column": "so_luong", "start": 2, "end": 6},
    )
    assert ranged["row_count"] == 4

    keys = toolbox.call("distinct_rows", {"ref_id": CT, "columns": ["ma_hang"]})
    matching = toolbox.call(
        "filter_in",
        {"ref_id": CT, "columns": ["ma_hang"], "keys_ref_id": keys["ref_id"]},
    )
    assert matching["row_count"] == 5
    excluded_keys = toolbox.call(
        "filter_rows",
        {"ref_id": CT, "column": "ma_hang", "operator": "=", "value": "SP01"},
    )
    excluded = toolbox.call(
        "filter_not_in",
        {"ref_id": CT, "columns": ["ma_hang"], "keys_ref_id": excluded_keys["ref_id"]},
    )
    assert excluded["row_count"] == 2

    counts = toolbox.call("count_rows", {"ref_id": CT, "group_columns": ["ma_hang"]})
    sorted_counts = toolbox.call(
        "sort_rows",
        {"ref_id": counts["ref_id"], "sort_keys": ["-count", "ma_hang"]},
    )
    counts_preview = toolbox.call(
        "preview_rows",
        {"ref_id": sorted_counts["ref_id"], "offset": 0, "limit": 1},
    )
    assert counts_preview["rows"] == [["SP01", 3]]
    first_sorted = toolbox.call(
        "slice_rows",
        {"ref_id": sorted_counts["ref_id"], "offset": 0, "limit": 1},
    )
    assert first_sorted["preview"] == [["SP01", 3]]

    derived = toolbox.call(
        "derive_column",
        {"ref_id": CT, "new_column": "line_total", "expression": "so_luong * don_gia"},
    )
    assert derived["ok"]
    sample = toolbox.call("preview_rows", {"ref_id": derived["ref_id"], "offset": 0, "limit": 1})
    assert sample["rows"][0][-1] == 1242000
    unsafe = toolbox.call(
        "derive_column",
        {"ref_id": CT, "new_column": "bad", "expression": "__import__('os')"},
    )
    assert not unsafe["ok"]


def test_query_tool_compiles_parameterized_sql(toolbox: ToolBox) -> None:
    out = run_steps(toolbox.db, [Step(**AVG_STEP)], [])
    assert out.errors == []
    # cancelled PN3 (huỷ written with the other tone placement) is excluded
    assert round(out.rows[0][0]) == round((6 * 207000 + 5 * 201000) / 11)
    sql = out.results["q1"].sql
    assert "?" in sql and "SP01" not in sql  # literals are bound, never spliced into SQL


def test_query_tool_rejects_bad_column_and_name_vs_code(toolbox: ToolBox) -> None:
    bad_val = dict(AVG_STEP, filters=[{"column": f"{CT}.ma_hang", "op": "=", "value": "Mì Omachi sườn hầm"}])
    out = run_steps(toolbox.db, [Step(**bad_val)], [])
    assert out.errors and "KHÔNG có trong cột" in out.errors[0]
    bad_col = dict(AVG_STEP, filters=[{"column": f"{CT}.ten_hang", "op": "=", "value": "x"}])
    out = run_steps(toolbox.db, [Step(**bad_col)], [])
    assert "không có trong" in out.errors[0] and "ma_hang" in out.errors[0]


def test_query_tool_step_chaining_and_tiebreak(toolbox: ToolBox) -> None:
    steps = [
        # SP01 and SP03 tie on so_luong? no: build a ranking where ties fall back to code ASC
        {
            "id": "q1",
            "tool": "query",
            "source": CT,
            "filters": [{"column": f"{CT}.ma_hang", "op": "in", "values": ["SP02", "SP03"]}],
            "group_by": [f"{CT}.ma_hang"],
            "metrics": [{"name": "sl", "agg": "sum", "column": f"{CT}.so_luong"}],
            "order_by": [{"key": "sl", "desc": True}],
        },
        {"id": "q2", "tool": "query", "source": "q1", "metrics": [{"name": "n", "agg": "count"}]},
        {"id": "c1", "tool": "compute", "op": "pct", "a": "q2.n", "b": "4"},
    ]
    out = run_steps(toolbox.db, [Step(**s) for s in steps], ["q1.ma_hang"])
    assert out.errors == []
    assert [r[0] for r in out.rows] == ["SP02", "SP03"]  # tie (2 vs 2) broken by code ascending
    assert out.results["c1"].value == 50.0


def _state(qtext: str = "Tháng 1/2025 giá nhập bình quân Mì Omachi sườn hầm?") -> _QuestionState:
    return _QuestionState(
        q_rec={"id": "q_test", "question": qtext, "as_of_date": "2026-08-05"},
        t0=time.perf_counter(),
        log={"turns": []},
    )


def test_agent_retry_then_success(toolbox: ToolBox) -> None:
    st = _state()
    filter_turn = {
        "answer_type": "number",
        "tool_calls": [
            {
                "tool": "filter_rows",
                "arguments": {
                    "ref_id": CT,
                    "column": "ma_hang",
                    "operator": "=",
                    "value": "SP01",
                },
            }
        ],
    }
    _advance(st, json.dumps(filter_turn), {}, toolbox, 3)
    assert st.final_pred is None and st.retries == 0

    aggregate_turn = {
        "answer_type": "number",
        "tool_calls": [
            {
                "tool": "aggregate",
                "arguments": {
                    "ref_id": "r1",
                    "group_columns": [],
                    "value_column": "so_luong",
                    "function": "sum",
                },
            }
        ],
    }
    _advance(st, json.dumps(aggregate_turn), {}, toolbox, 3)
    final_turn = {"answer_type": "number", "answer_source": "r2"}
    _advance(st, json.dumps(final_turn), {}, toolbox, 3)
    assert st.final_pred == {"id": "q_test", "type": "number", "answer": 111}
    toolbox.release_refs(st.qid)


def test_agent_abstains_after_max_retries(toolbox: ToolBox) -> None:
    st = _state()
    for _ in range(4):
        _advance(st, "not json", {}, toolbox, 3)
    assert st.final_pred == {"id": "q_test", "type": "abstain"}
    assert st.log["status"] == "abstain_after_retries"


def test_parse_agent_turn_and_submission_record() -> None:
    call = '{"tool": "describe_table", "arguments": {"table_id": "don_hang"}}'
    turn = parse_agent_turn('{"answer_type": "list", "tool_calls": [' + ",".join([call] * 12) + "]}")
    assert turn is not None and len(turn.tool_calls) == 8
    assert to_submission_record({"id": "a", "type": "unanswerable", "reason": 3}) == {"id": "a", "type": "unanswerable"}
    assert to_submission_record({"id": "a", "type": "number", "answer": float("nan")}) == {"id": "a", "type": "abstain"}


def test_prompt_leaves_time_intent_to_model(toolbox: ToolBox) -> None:
    prompt = build_question_user_prompt(
        {
            "id": "q_time",
            "question": "Tình hình hiện tại thế nào?",
            "as_of_date": "2026-08-05",
        },
        toolbox.profile,
    )
    assert "2026-08-05" in prompt
    assert "Hãy tự suy luận ý định thời gian" in prompt
    assert "BẢNG QUY ĐỔI THỜI GIAN" not in prompt
    assert "2026-08-01" not in prompt


def test_system_prompt_contains_adapted_analysis_workflow(toolbox: ToolBox) -> None:
    prompt = " ".join(
        build_business_system_prompt("Quy tắc kiểm thử.", toolbox.profile).split()
    )
    assert "as_of_date" in prompt
    assert "Không có tool `save_plan`" in prompt
    assert "kết quả rỗng cũng không tự động chứng minh" in prompt
    assert "Chọn `unanswerable` khi căn cứ" in prompt
    assert "Chọn `abstain` khi chưa giải được" in prompt


# ---------------------------------------------------------------- auto-join / guards / lookups


@pytest.fixture(scope="module")
def sales_box(tmp_path_factory: pytest.TempPathFactory) -> ToolBox:
    biz = tmp_path_factory.mktemp("biz_sales")
    (biz / "don_hang.csv").write_text(
        "Mã chứng từ,Ngày,Tình trạng,Tổng tiền\nHD1,02/03/2025,completed,300\nHD2,05/03/2025,cancelled,50\n"
        "HD3,07/03/2025,Hoàn thành,70\nHD4,09/04/2025,Hoàn thành,10\n",
        encoding="utf-8",
    )
    (biz / "chi_tiet_don.csv").write_text(
        "Mã đơn hàng,Mã hàng,Thành tiền\nHD1,SP01,100\nHD1,SP02,200\nHD2,SP01,50\nHD3,SP02,70\nHD4,SP01,10\n",
        encoding="utf-8",
    )
    db = ingest_business(biz)
    return ToolBox(db, build_schema_profile(db))


def test_auto_join_by_column_reference(sales_box: ToolBox) -> None:
    step = {
        "id": "q1",
        "tool": "query",
        "source": "chi_tiet_don",
        "filters": [
            {"column": "don_hang.ngay", "op": "between", "values": ["2025-03-01", "2025-03-31"]},
            {"column": "don_hang.tinh_trang", "op": "not_contains_any", "values": ["hủy", "trả"]},
        ],
        "metrics": [{"name": "dt", "agg": "sum", "column": "chi_tiet_don.thanh_tien"}],
    }
    out = run_steps(sales_box.db, [Step(**step)], [])
    assert out.errors == []
    assert out.rows == [[370]]  # 'cancelled' excluded via the hủy -> cancel synonym; keys named differently
    assert "JOIN" in out.results["q1"].sql


def test_fanout_guard_and_cancel_rate_contradiction(sales_box: ToolBox) -> None:
    fan = {
        "id": "q1",
        "tool": "query",
        "source": "don_hang",
        "joins": ["don_hang.ma_chung_tu = chi_tiet_don.ma_don_hang"],
        "metrics": [{"name": "x", "agg": "sum", "column": "don_hang.tong_tien"}],
    }
    assert "bị nhân" in run_steps(sales_box.db, [Step(**fan)], []).errors[0]
    contra = {
        "id": "q1",
        "tool": "query",
        "source": "don_hang",
        "filters": [{"column": "don_hang.tinh_trang", "op": "not_contains_any", "values": ["hủy", "trả"]}],
        "metrics": [
            {"name": "huy", "agg": "count_distinct", "column": "don_hang.ma_chung_tu",
             "where": [{"column": "don_hang.tinh_trang", "op": "contains_any", "values": ["hủy"]}]},
        ],
    }
    assert "Mâu thuẫn" in run_steps(sales_box.db, [Step(**contra)], []).errors[0]


def test_order_by_and_answer_source_accept_function_form(sales_box: ToolBox) -> None:
    step = {
        "id": "q1",
        "tool": "query",
        "source": "chi_tiet_don",
        "group_by": ["month(don_hang.ngay)"],
        "metrics": [{"name": "dt", "agg": "sum", "column": "chi_tiet_don.thanh_tien"}],
        "order_by": [{"key": "month(don_hang.ngay)", "desc": False}],
    }
    out = run_steps(sales_box.db, [Step(**step)], ["q1.month(don_hang.ngay)"])
    assert out.errors == [] and out.rows == [["2025-03"], ["2025-04"]]


def test_value_search_preview_and_slice(toolbox: ToolBox) -> None:
    found = toolbox.call(
        "search_values",
        {"ref_id": NH, "column": "trang_thai", "text": "nhập", "limit": 5},
    )
    assert found["matches"] == [{"value": "Đã nhập hàng", "frequency": 2}]

    sliced = toolbox.call("slice_rows", {"ref_id": CT, "offset": 1, "limit": 2})
    preview = toolbox.call("preview_rows", {"ref_id": sliced["ref_id"], "offset": 0, "limit": 10})
    assert len(preview["rows"]) == 2


def test_percent_question_detection_ignores_percent_in_product_name() -> None:
    from src.main import _PCT_QUESTION_RE

    assert not _PCT_QUESTION_RE.search("Tháng 7/2025 mặt hàng Otrivin 0,1% xịt mũi chai 10ml bán được bao nhiêu chai?")
    assert _PCT_QUESTION_RE.search("trong thang 10/2025, ti le don huy la bnhiu %")
    assert _PCT_QUESTION_RE.search("nhóm hải sản chiếm bao nhiêu % doanh thu?")

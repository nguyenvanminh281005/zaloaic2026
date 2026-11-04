from __future__ import annotations

import json
import time

import pytest

from src.ingest import ingest_business
from src.logging_utils import to_submission_record
from src.main import _advance, _QuestionState
from src.planner import AgentTurn, build_business_system_prompt, parse_agent_turn
from src.query_tool import Step, run_steps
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
    db = ingest_business(biz)
    return ToolBox(db, build_schema_profile(db))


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


def test_resolve_entity_expands_to_key_code(toolbox: ToolBox) -> None:
    obs = toolbox.call("resolve_entity", "mi omachi suon ham")
    top = obs["matches"][0]
    assert top["value"] == "Mì Omachi sườn hầm"
    assert top["keys"][0]["code"] == "SP01"
    assert "chi_tiet_nhap.ma_hang" in top["keys"][0]["also_in"]


def test_resolve_time_and_join_path(toolbox: ToolBox) -> None:
    t = toolbox.call("resolve_time", "tháng 1/2025", "2026-08-05")
    assert (t["start"], t["end"]) == ("2025-01-01", "2025-01-31")
    j = toolbox.call("join_path", f"{NH},{CT}")
    assert j["ok"] and j["path"][0]["on"] == f"{NH}.ma_nhap_hang = {CT}.ma_nhap_hang"
    assert not toolbox.call("no_such_tool", "x")["ok"]


def test_check_value_exists_distinguishes_missing_values_from_missing_columns(toolbox: ToolBox) -> None:
    present = toolbox.call(
        "check_value_exists",
        json.dumps({"table": "san_pham", "column": "ten_hang", "value": "mì omachi sườn hầm"}, ensure_ascii=False),
    )
    assert present["ok"] and present["column_exists"] and present["value_exists"]
    assert present["matched_value"] == "Mì Omachi sườn hầm"
    assert present["match_count"] == 1

    absent_value = toolbox.call(
        "check_value_exists",
        json.dumps({"table": "san_pham", "column": "ten_hang", "value": "Mì phở giả định"}, ensure_ascii=False),
    )
    assert absent_value["ok"] and absent_value["column_exists"] and not absent_value["value_exists"]

    absent_column = toolbox.call(
        "check_value_exists",
        json.dumps({"table": "san_pham", "column": "gioi_tinh", "value": "nam"}, ensure_ascii=False),
    )
    assert absent_column["ok"] and not absent_column["column_exists"] and not absent_column["value_exists"]


def test_old_query_mode_uses_small_tools_and_explicit_join(toolbox: ToolBox) -> None:
    prompt = build_business_system_prompt("", toolbox.profile, tool_mode="query")
    assert "check_value_exists" in prompt
    assert "JSON `ResultTurn`" in prompt
    for operation in ('filter_rows','join_rows','aggregate','select_columns'):
        assert operation in prompt
    assert "hệ thống tự dựng `answer` trực tiếp từ kết quả step đó" in prompt
    assert "Trả nợ/thu nợ trong kỳ" in prompt
    assert 'CÔNG THỨC GỌI TOOL `query`' not in prompt


def test_find_value_changes_returns_target_date_for_entity(tmp_path) -> None:
    biz = tmp_path / "biz_price_changes"
    biz.mkdir()
    (biz / "ban_hang.csv").write_text(
        "Ngày,Tên hàng,Đơn giá\n"
        "01/02/2026,Nước tương Maggi 700ml,30000\n"
        "02/02/2026,Nước tương Maggi 700ml,30000\n"
        "03/02/2026,Nước tương Maggi 700ml,31500\n"
        "04/02/2026,Nước tương Maggi 700ml,31500\n"
        "02/02/2026,Nước tương Maggi 500ml,31500\n",
        encoding="utf-8",
    )
    db = ingest_business(biz)
    box = ToolBox(db, build_schema_profile(db))

    result = box.call(
        "find_value_changes",
        json.dumps(
            {
                "table": "ban_hang",
                "date_column": "ngay",
                "value_column": "don_gia",
                "filters": [{"column": "ten_hang", "value": "Nước tương Maggi 700ml"}],
                "target_value": "31.500đ",
            },
            ensure_ascii=False,
        ),
    )

    assert result["ok"]
    assert result["change_count"] == 1
    assert result["changes"] == [
        {"date": "2026-02-03", "previous_value": 30000, "current_value": 31500}
    ]
    db.close()


def test_find_first_value_date_filters_period_entity_and_exact_target(tmp_path) -> None:
    biz = tmp_path / "biz_first_value_date"
    biz.mkdir()
    (biz / "bang_gia.csv").write_text(
        "Ngày,Tên hàng,Đơn vị,Đơn giá\n"
        "01/02/2026,Nước tương Maggi 700ml,chai,30000\n"
        "02/02/2026,Nước tương Maggi 700ml,chai,30000\n"
        "03/02/2026,Nước tương Maggi 700ml,chai,31500\n"
        "04/02/2026,Nước tương Maggi 700ml,chai,31500\n"
        "02/02/2026,Nước tương Maggi 500ml,chai,31500\n"
        "01/03/2026,Nước tương Maggi 700ml,thùng,31500\n",
        encoding="utf-8",
    )
    db = ingest_business(biz)
    box = ToolBox(db, build_schema_profile(db))

    result = box.call(
        "find_first_value_date",
        json.dumps(
            {
                "table": "bang_gia",
                "date_column": "ngay",
                "value_column": "don_gia",
                "start_date": "2026-02-02",
                "end_date": "2026-02-28",
                "filters": [
                    {"column": "ten_hang", "value": "Nước tương Maggi 700ml"},
                    {"column": "don_vi", "value": "chai"},
                ],
                "target_value": "31.500đ",
            },
            ensure_ascii=False,
        ),
    )

    assert result["ok"]
    assert result["found"]
    assert result["first_date"] == "2026-02-03"
    assert result["match_count"] == 2
    db.close()


def test_find_first_value_date_returns_not_found_for_empty_period_match(tmp_path) -> None:
    biz = tmp_path / "biz_first_value_date_empty"
    biz.mkdir()
    (biz / "bang_gia.csv").write_text(
        "Ngày,Tên hàng,Đơn giá\n01/02/2026,Mặt hàng A,30000\n",
        encoding="utf-8",
    )
    db = ingest_business(biz)
    box = ToolBox(db, build_schema_profile(db))

    result = box.call(
        "find_first_value_date",
        json.dumps({
            "table": "bang_gia",
            "date_column": "ngay",
            "value_column": "don_gia",
            "start_date": "2026-02-01",
            "end_date": "2026-02-28",
            "filters": [{"column": "ten_hang", "value": "Mặt hàng A"}],
            "target_value": 31500,
        }),
    )

    assert result["ok"]
    assert not result["found"]
    assert result["first_date"] is None
    assert result["match_count"] == 0
    db.close()


def test_value_change_lookup_is_available_to_both_planner_modes(toolbox: ToolBox) -> None:
    prompt = build_business_system_prompt("", toolbox.profile, tool_mode="query")
    atomic_prompt = build_business_system_prompt("", toolbox.profile, tool_mode="atomic")
    turn = parse_agent_turn(
        json.dumps(
            {
                "answer_type": "date",
                "time_periods": [],
                "lookups": [
                    {
                        "tool": "find_value_changes",
                        "arg": '{"table":"sales","date_column":"date","value_column":"price",'
                        '"filters":[{"column":"product","value":"item"}],"target_value":31500}',
                    }
                ],
                "steps": [],
            }
        )
    )

    assert "find_value_changes" in prompt
    assert "find_value_changes" in atomic_prompt
    assert "find_first_value_date" in prompt
    assert "find_first_value_date" in atomic_prompt
    assert "target_value" in prompt
    assert turn is not None and turn.lookups[0].tool == "find_value_changes"


def test_first_value_date_lookup_is_available_to_planner(toolbox: ToolBox) -> None:
    turn = parse_agent_turn(
        json.dumps(
            {
                "answer_type": "date",
                "time_periods": [],
                "lookups": [
                    {
                        "tool": "find_first_value_date",
                        "arg": '{"table":"sales","date_column":"date","value_column":"price",'
                        '"start_date":"2026-02-01","end_date":"2026-02-28",'
                        '"filters":[{"column":"product","value":"item"}],"target_value":31500}',
                    }
                ],
                "steps": [],
            }
        )
    )

    assert turn is not None
    assert turn.lookups[0].tool == "find_first_value_date"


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


def test_query_can_sort_and_slice_a_result_without_redeclaring_its_measures(toolbox: ToolBox) -> None:
    out = run_steps(toolbox.db,[
        Step(id='q1',tool='query',source=CT,group_by=[f'{CT}.ma_hang'],metrics=[{'name':'tổng_lượng','agg':'sum','column':f'{CT}.so_luong'}]),
        Step(id='q2',tool='query',source='q1',order_by=[{'key':'tổng_lượng','desc':True}],limit=1),
    ],['q2.ma_hang'])
    assert not out.errors
    assert out.rows == [['SP01']]


def _state(qtext: str = "Tháng 1/2025 giá nhập bình quân Mì Omachi sườn hầm?") -> _QuestionState:
    return _QuestionState(
        q_rec={"id": "q_test", "question": qtext, "as_of_date": "2026-08-05"},
        t0=time.perf_counter(),
        log={"turns": []},
    )


def test_agent_retry_then_success(toolbox: ToolBox) -> None:
    st = _state()
    bad = {"answer_type": "number", "steps": [dict(AVG_STEP, filters=[{"column": f"{CT}.ma_hang", "op": "=", "value": "Mì Omachi sườn hầm"}])]}
    log1: dict = {}
    _advance(st, json.dumps(bad, ensure_ascii=False), log1, toolbox.db, toolbox, 10.0, 3)
    assert st.final_pred is None and st.retries == 1
    assert "LOG LỖI" in st.feedback and "KHÔNG có trong cột" in st.feedback
    assert log1["auto_lookups"][0]["tool"] == "resolve_entity"  # bad literal re-resolved for the retry

    good = {"answer_type": "number", "steps": [AVG_STEP]}
    _advance(st, json.dumps(good, ensure_ascii=False), {}, toolbox.db, toolbox, 10.0, 3)
    assert st.final_pred == {"id": "q_test", "type": "number", "answer": round((6 * 207000 + 5 * 201000) / 11)}


def test_agent_abstains_after_max_retries(toolbox: ToolBox) -> None:
    st = _state()
    for _ in range(4):
        _advance(st, "not json", {}, toolbox.db, toolbox, 10.0, 3)
    assert st.final_pred == {"id": "q_test", "type": "abstain"}
    assert st.log["status"] == "abstain_after_retries"


def test_parse_agent_turn_and_submission_record() -> None:
    turn = parse_agent_turn('{"answer_type": "list", "lookups": [' + ",".join(['{"tool": "resolve_time", "arg": "hôm qua"}'] * 12) + "]}")
    assert turn is not None and len(turn.lookups) == 8
    assert "template_id" not in AgentTurn.model_fields
    assert to_submission_record({"id": "a", "type": "unanswerable", "reason": 3}) == {"id": "a", "type": "unanswerable"}
    assert to_submission_record({"id": "a", "type": "number", "answer": float("nan")}) == {"id": "a", "type": "abstain"}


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


def test_query_count_can_explicitly_include_or_exclude_repeated_order_ids(sales_box: ToolBox) -> None:
    step = {
        "id": "q1",
        "tool": "query",
        "source": "chi_tiet_don",
        "metrics": [
            {"name": "rows", "agg": "count", "column": "chi_tiet_don.ma_don_hang"},
            {"name": "orders", "agg": "count", "column": "chi_tiet_don.ma_don_hang", "distinct": True},
        ],
    }
    out = run_steps(sales_box.db, [Step(**step)], [])
    assert not out.errors
    assert out.rows == [[5, 4]]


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


def test_auto_lookup_helpers(toolbox: ToolBox) -> None:
    from src.tools import extract_time_phrases

    assert extract_time_phrases("thang 7/2026 co bao nhiu don, so voi tuan truoc") == ["thang 7/2026", "tuan truoc"]
    t = toolbox.call("resolve_time", "7 ngay ke tu ngay 16/03/2025", "2026-08-05")
    assert (t["start"], t["end"], t["prev_start"], t["prev_end"]) == ("2025-03-16", "2025-03-22", "2025-03-09", "2025-03-15")
    assert toolbox.auto_entity_mentions("thang 1/2025 gia nhap binh quan mi omachi suon ham") == ["Mì Omachi sườn hầm"]


def test_percent_question_detection_ignores_percent_in_product_name() -> None:
    from src.main import _PCT_QUESTION_RE

    assert not _PCT_QUESTION_RE.search("Tháng 7/2025 mặt hàng Otrivin 0,1% xịt mũi chai 10ml bán được bao nhiêu chai?")
    assert _PCT_QUESTION_RE.search("trong thang 10/2025, ti le don huy la bnhiu %")
    assert _PCT_QUESTION_RE.search("nhóm hải sản chiếm bao nhiêu % doanh thu?")

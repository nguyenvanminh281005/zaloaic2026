from __future__ import annotations

from pathlib import Path

import pytest

from src.ingest import ingest_business
from src.plan_check import check_query_plan, unmatched_literals
from src.planner import QueryPlan, parse_tool_plan_json
from src.schema import build_schema_profile
from src.tools import ToolBox


@pytest.fixture(scope="module")
def toolbox(tmp_path_factory: pytest.TempPathFactory) -> ToolBox:
    biz = tmp_path_factory.mktemp("biz_test")
    (biz / "san_pham.csv").write_text(
        "Mã hàng,Tên hàng,ĐVT\nSP01,Mì Omachi sườn hầm,gói\nSP02,Trà sữa trân châu,ly\n", encoding="utf-8"
    )
    (biz / "phieu_nhap.csv").write_text(
        "Mã nhập hàng,Thời gian,Trạng thái\nPN1,05/01/2025,Đã nhập hàng\nPN2,20/02/2025,Đã nhập hàng\n",
        encoding="utf-8",
    )
    (biz / "chi_tiet_nhap.csv").write_text(
        "Mã nhập hàng,Mã hàng,Số lượng,Đơn giá\nPN1,SP01,6,207000\nPN1,SP02,2,15000\nPN2,SP01,5,201000\n",
        encoding="utf-8",
    )
    db = ingest_business(biz)
    return ToolBox(db, build_schema_profile(db))


def test_resolve_entity_expands_to_key_code(toolbox: ToolBox) -> None:
    obs = toolbox.call("resolve_entity", "mi omachi suon ham")
    assert obs["ok"]
    top = obs["matches"][0]
    assert top["value"] == "Mì Omachi sườn hầm"
    assert top["keys"][0]["code"] == "SP01"
    assert "chi_tiet_nhap.ma_hang" in top["keys"][0]["also_in"]


def test_resolve_time_and_join_path(toolbox: ToolBox) -> None:
    t = toolbox.call("resolve_time", "tháng 1/2025", "2026-08-05")
    assert (t["start"], t["end"]) == ("2025-01-01", "2025-01-31")
    j = toolbox.call("join_path", "phieu_nhap,chi_tiet_nhap")
    assert j["ok"] and j["path"][0]["on"] == "phieu_nhap.ma_nhap_hang = chi_tiet_nhap.ma_nhap_hang"
    assert not toolbox.call("no_such_tool", "x")["ok"]


def test_plan_check_rejects_name_compared_to_code_column(toolbox: ToolBox) -> None:
    db = toolbox.db
    sql = (
        "SELECT SUM(ct.so_luong * ct.don_gia) / NULLIF(SUM(ct.so_luong), 0) FROM phieu_nhap nh "
        "JOIN chi_tiet_nhap ct ON nh.ma_nhap_hang = ct.ma_nhap_hang WHERE ct.ma_hang = '{}'"
    )
    bad = QueryPlan(decision="answer", answer_type="number", sql_query=sql.format("Mì Omachi sườn hầm"))
    issues = check_query_plan(db, bad)
    assert issues and unmatched_literals(issues) == ["Mì Omachi sườn hầm"]

    good = QueryPlan(
        decision="answer",
        answer_type="number",
        joins=[{"on": "phieu_nhap.ma_nhap_hang = chi_tiet_nhap.ma_nhap_hang"}],
        filters=[{"column": "chi_tiet_nhap.ma_hang", "op": "=", "value": "SP01", "source": "resolve_entity"}],
        sql_query=sql.format("SP01"),
    )
    assert check_query_plan(db, good) == []

    bad_col = QueryPlan(
        decision="answer",
        answer_type="number",
        filters=[{"column": "chi_tiet_nhap.ten_hang", "op": "=", "value": "x", "source": "question"}],
    )
    assert "không tồn tại" in check_query_plan(db, bad_col)[0]


def test_parse_tool_plan_truncates_calls() -> None:
    raw = '{"answer_type": "number", "tool_calls": [' + ",".join(
        ['{"tool": "resolve_time", "arg": "hôm qua"}'] * 12
    ) + "]}"
    plan = parse_tool_plan_json(raw)
    assert plan is not None and len(plan.tool_calls) == 8

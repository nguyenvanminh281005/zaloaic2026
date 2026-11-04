from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from src.ingest import ingest_business
from src.main import _walkin_repairs
from src.plan_repair import repair_plan
from src.planner import parse_agent_turn
from src.query_tool import run_steps
from src.question_normalizer import fold_question


@pytest.fixture(scope="module")
def db(tmp_path_factory: pytest.TempPathFactory) -> Any:
    biz = tmp_path_factory.mktemp("biz_repair")
    (biz / "ban_hang.csv").write_text(
        "Mã đơn,Ngày,Khách hàng,Tên hàng,Số lượng,Thành tiền,Trạng thái,Hình thức TT\n"
        "D1,01/06/2025,An,Trà sữa (M),2,60000,Hoàn thành,Tiền mặt\n"
        "D2,01/06/2025,Bình,Trà sữa (L),1,40000,Hoàn thành,Ghi nợ\n"
        "D3,02/06/2025,An,Trà sữa (M),3,90000,Hoàn thành,Tiền mặt\n"
        "D4,03/06/2025,Khách lẻ,Trà sữa (M),1,30000,Hoàn thành,Tiền mặt\n"
        "D5,03/06/2025,Bình,Cà phê (M),1,25000,Đã trả hàng,Ghi nợ\n",
        encoding="utf-8",
    )
    (biz / "giao_hang.csv").write_text(
        "Mã đơn,Lần giao,Ngày giao,Mặt hàng\n"
        "D1,1,02/06/2025,Thép\nD1,1,02/06/2025,Xi măng\nD1,2,05/06/2025,Thép\nD2,1,03/06/2025,Cát\n",
        encoding="utf-8",
    )
    return ingest_business(biz)


def _turn(d: Dict[str, Any]) -> Any:
    d.setdefault("time_periods", [])
    return parse_agent_turn(json.dumps(d, ensure_ascii=False))


def _answer(db: Any, turn: Any) -> Any:
    out = run_steps(db, turn.steps, turn.answer_source)
    assert not out.errors, out.errors
    return out.rows


VALID = {"column": "ban_hang.trang_thai", "op": "not_contains_any", "values": ["hủy", "trả"]}
JUNE = {"column": "ban_hang.ngay", "op": "between", "values": ["2025-06-01", "2025-06-30"]}


def test_missing_group_by_for_which_day(db: Any) -> None:
    turn = _turn({
        "answer_type": "date",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "filters": [JUNE, VALID],
                   "metrics": [{"name": "dt", "agg": "sum", "column": "ban_hang.thanh_tien"}],
                   "order_by": [{"key": "dt", "desc": True}], "limit": 1}],
        "answer_source": ["q1.ngay"],
    })
    notes = repair_plan(turn, db, fold_question("thang 6/2025 ngay nao dthu cao nhat"), [])
    assert notes and turn.steps[0].group_by == ["date(ban_hang.ngay)"]
    assert _answer(db, turn) == [["2025-06-01"]]  # D1 + D2 = 100k


def test_count_days_drops_limit_and_counts_groups(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "filters": [JUNE, VALID],
                   "metrics": [{"name": "dt", "agg": "sum", "column": "ban_hang.thanh_tien"}],
                   "having": [{"column": "dt", "op": ">=", "value": "30000"}],
                   "order_by": [{"key": "dt", "desc": True}], "limit": 1}],
        "answer_source": ["q1.ngay"],
    })
    repair_plan(turn, db, fold_question("Tháng 6/2025 có mấy ngày doanh thu đạt 30.000 đồng trở lên?"), [])
    assert _answer(db, turn) == [[3]]


def test_never_groups_by_a_measure(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "filters": [JUNE],
                   "metrics": [{"name": "dt", "agg": "sum", "column": "ban_hang.thanh_tien"}], "limit": 1}],
        "answer_source": ["q1.thanh_tien"],
    })
    repair_plan(turn, db, fold_question("thang 6 ban duoc bao nhieu tien"), [])
    assert turn.steps[0].group_by == []


def test_debt_keeps_ghi_no_and_returned_orders(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "filters": [
            {"column": "ban_hang.ngay", "op": "between", "values": ["2025-06-01", "2025-06-30"]},
            {"column": "ban_hang.trang_thai", "op": "not_contains_any", "values": ["hủy", "trả"]},
            {"column": "ban_hang.hinh_thuc_tt", "op": "not_in", "values": ["COD", "Ghi nợ"]}],
            "metrics": [{"name": "no", "agg": "sum", "column": "ban_hang.thanh_tien"}]}],
        "answer_source": ["q1.no"],
    })
    periods = [{"ok": True, "start": "2000-01-01", "end": "2025-06-30"}]
    repair_plan(turn, db, fold_question("tính đến hết ngày 30/06/2025 khách còn nợ bao nhiêu"), periods)
    f = {x.column: x for x in turn.steps[0].filters}
    assert f["ban_hang.trang_thai"].values == ["hủy"]
    assert f["ban_hang.hinh_thuc_tt"].values == ["COD"]
    assert f["ban_hang.ngay"].values == ["2000-01-01", "2025-06-30"]


def test_size_m_only(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "filters": [
            JUNE, VALID, {"column": "ban_hang.ten_hang", "op": "contains_any", "values": ["(M)", "(L)"]}],
            "metrics": [{"name": "sl", "agg": "sum", "column": "ban_hang.so_luong"}]}],
        "answer_source": ["q1.sl"],
    })
    repair_plan(turn, db, fold_question("tháng 6/2025 quán bán đc bn ly size m"), [])
    assert _answer(db, turn) == [[6.0]] or _answer(db, turn) == [[6]]


def test_rounds_are_counted_not_summed(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [
            {"id": "q1", "tool": "query", "source": "giao_hang",
             "filters": [{"column": "giao_hang.ngay_giao", "op": "between", "values": ["2025-06-01", "2025-06-30"]}],
             "group_by": ["giao_hang.ma_don", "giao_hang.lan_giao"], "metrics": [{"name": "so_dot", "agg": "count"}]},
            {"id": "q2", "tool": "query", "source": "q1", "metrics": [{"name": "so_dot", "agg": "sum", "column": "so_dot"}]},
        ],
        "answer_source": ["q2.so_dot"],
    })
    repair_plan(turn, db, fold_question("tháng 6/2025 cửa hàng giao bao nhiêu đợt hàng"), [])
    assert _answer(db, turn) == [[3]]


def test_customer_top_k_excludes_every_walkin_spelling_before_answer_source(tmp_path: Any) -> None:
    biz = tmp_path / "biz_walkin_top_k"
    biz.mkdir()
    (biz / "ban_hang.csv").write_text(
        "Mã đơn,Ngày,Khách hàng,Thành tiền,Trạng thái\n"
        "D1,01/06/2025,Khách lẻ,500,Hoàn thành\n"
        "D2,01/06/2025,lẻ,400,Hoàn thành\n"
        "D3,01/06/2025,kl,300,Hoàn thành\n"
        "D4,01/06/2025,An,200,Hoàn thành\n"
        "D5,01/06/2025,Bình,100,Hoàn thành\n"
        "D6,01/06/2025,Cường,50,Hoàn thành\n",
        encoding="utf-8",
    )
    walkin_db = ingest_business(biz)
    try:
        turn = _turn({
            "answer_type": "list",
            "steps": [{
                "id": "q1",
                "tool": "query",
                "source": "ban_hang",
                "filters": [JUNE, VALID],
                "group_by": ["ban_hang.khach_hang"],
                "metrics": [{"name": "chi_tieu", "agg": "sum", "column": "ban_hang.thanh_tien"}],
                "order_by": [{"key": "chi_tieu", "desc": True}],
                "limit": 3,
            }],
            "answer_source": ["q1.khach_hang"],
        })
        initial = run_steps(walkin_db, turn.steps, turn.answer_source)
        assert not initial.errors
        assert initial.rows == [["Khách lẻ"], ["lẻ"], ["kl"]]

        repairs = _walkin_repairs(turn, "Liệt kê 3 khách chi tiêu nhiều nhất trong tháng 6 năm 2025", initial, walkin_db)
        assert repairs
        answer = _answer(walkin_db, turn)
        assert answer == [["An"], ["Bình"], ["Cường"]]
    finally:
        walkin_db.close()


def test_share_filter_moves_to_the_part_metric(db: Any) -> None:
    turn = _turn({
        "answer_type": "percent",
        "steps": [
            {"id": "q1", "tool": "query", "source": "ban_hang",
             "filters": [JUNE, VALID, {"column": "ban_hang.khach_hang", "op": "=", "value": "An"}],
             "metrics": [{"name": "phan", "agg": "sum", "column": "ban_hang.thanh_tien"},
                         {"name": "tong", "agg": "sum", "column": "ban_hang.thanh_tien"}]},
            {"id": "c1", "tool": "compute", "op": "pct", "a": "q1.phan", "b": "q1.tong"},
        ],
        "answer_source": ["c1"],
    })
    repair_plan(turn, db, fold_question("tháng 6/2025 khách An chiếm bao nhiêu % doanh thu"), [])
    out = run_steps(db, turn.steps, turn.answer_source)
    assert round(out.rows[0][0], 2) == round(150000 * 100 / 220000, 2)


def test_list_answer_keeps_names_when_question_asks_which(db: Any) -> None:
    turn = _turn({
        "answer_type": "list",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang", "group_by": ["ban_hang.khach_hang"],
                   "metrics": [{"name": "dt", "agg": "sum", "column": "ban_hang.thanh_tien"}]}],
        "answer_source": ["q1.khach_hang", "q1.dt"],
    })
    repair_plan(turn, db, fold_question("2 khách nào mua nhiều nhất, mỗi người bao nhiêu"), [])
    assert turn.answer_source == ["q1.khach_hang", "q1.dt"]
    turn.answer_source = ["q1.month(ban_hang.ngay)", "q1.dt"]
    turn.steps[0].group_by = ["month(ban_hang.ngay)"]
    repair_plan(turn, db, fold_question("doanh thu 3 tháng liền nhau là bao nhiêu mỗi tháng"), [])
    assert turn.answer_source == ["q1.dt"]


def test_metric_names_are_made_ascii(db: Any) -> None:
    turn = _turn({
        "answer_type": "number",
        "steps": [{"id": "q1", "tool": "query", "source": "ban_hang",
                   "metrics": [{"name": "tong_trả", "agg": "sum", "column": "ban_hang.thanh_tien"}]}],
        "answer_source": ["q1.tong_trả"],
    })
    repair_plan(turn, db, "tong tra", [])
    assert turn.answer_source == ["q1.tong_tra"]
    assert _answer(db, turn) == [[245000]]

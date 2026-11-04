from src.atomic_tools import root_table
from src.main import _atomic_issues
from src.planner import AtomicTurn
from tests.test_atomic_tools import S, _db


def _turn(steps, answer_type="number"):
    return AtomicTurn(answer_type=answer_type, time_periods=[], steps=steps, answer_source=[steps[-1].id])


def test_root_table_follows_row_preserving_steps_only():
    steps = [S("s1", "table", "dong"), S("s2", "filter_gt", "s1", "so_luong", "1"), S("s3", "distinct", "s2", "ma_don")]
    assert root_table(steps, "s2", ["dong"]) == "dong"
    assert root_table(steps, "s3", ["dong"]) is None
    assert root_table(steps, "dong", ["dong"]) == "dong"


def test_counting_orders_on_a_line_table_is_flagged():
    db = _db()
    rows = _turn([S("s1", "table", "dong"), S("s2", "count_rows", "s1")])
    assert any("đếm DÒNG" in i for i in _atomic_issues(rows, "tháng 7 có bao nhiêu đơn", db))
    ok = _turn([S("s1", "table", "dong"), S("s2", "count_distinct", "s1", "ma_don")])
    assert not any("đếm DÒNG" in i for i in _atomic_issues(ok, "tháng 7 có bao nhiêu đơn", db))
    header = _turn([S("s1", "table", "don"), S("s2", "count_rows", "s1")])  # one row per order
    assert not any("đếm DÒNG" in i for i in _atomic_issues(header, "tháng 7 có bao nhiêu đơn", db))
    thr = _turn([S("s1", "table", "dong"), S("s2", "filter_ge", "s1", "thanh_tien", "55000"), S("s3", "count_distinct", "s2", "ma_don")])
    assert any("ngưỡng tiền" in i for i in _atomic_issues(thr, "bao nhiêu đơn có doanh thu từ 55.000 trở lên", db))


def test_named_entity_needs_a_text_filter():
    db = _db()
    q = "tháng 7 bán được bao nhiêu tiền Trà"
    plain = _turn([S("s1", "table", "dong"), S("s2", "sum", "s1", "thanh_tien")])
    assert any("Trà" in i for i in _atomic_issues(plain, q, db, ["Trà sữa"]))
    filt = _turn([S("s1", "filter_eq", "hang", "ten_hang", "Trà"), S("s2", "distinct", "s1", "ma_hang"),
                  S("s3", "filter_in", "dong", "ma_hang", "s2"), S("s4", "sum", "s3", "thanh_tien")])
    assert not any("Trà" in i for i in _atomic_issues(filt, q, db, ["Trà sữa"]))


def test_unit_count_question_must_sum_quantity():
    db = _db()
    money = _turn([S("s1", "table", "dong"), S("s2", "sum", "s1", "thanh_tien")])
    assert any("số lượng" in i for i in _atomic_issues(money, "tháng 7 quán bán được bao nhiêu ly", db))
    qty = _turn([S("s1", "table", "dong"), S("s2", "sum", "s1", "so_luong")])
    assert not any("số lượng" in i for i in _atomic_issues(qty, "tháng 7 quán bán được bao nhiêu ly", db))

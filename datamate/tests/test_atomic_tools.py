import duckdb

from src.atomic_tools import AtomicStep, run_atomic_steps
from src.ingest import BusinessDatabase, TableMetadata


def _db() -> BusinessDatabase:
    conn = duckdb.connect(":memory:")
    conn.execute(
        "CREATE TABLE don AS SELECT * FROM (VALUES "
        "('D1','2025-07-02','Hoàn thành','K1'),('D2','2025-07-05','Đã hủy','K1'),"
        "('D3','2025-07-09','Đã trả hàng','K2'),('D4','2025-08-01','Hoàn thành','K2'),('D5','2025-07-20','Hoàn thành','K2')"
        ") t(ma_don, ngay_dat, trang_thai, ma_kh)"
    )
    conn.execute(
        "CREATE TABLE dong AS SELECT * FROM (VALUES "
        "('D1','SP1',2,20000),('D1','SP2',1,50000),('D2','SP1',5,50000),('D3','SP2',1,50000),"
        "('D4','SP1',1,10000),('D5','SP1',3,30000),('D5','SP2',3,150000)"
        ") t(ma_don, ma_hang, so_luong, thanh_tien)"
    )
    conn.execute("CREATE TABLE hang AS SELECT * FROM (VALUES ('SP1','Trà'),('SP2','Bánh')) t(ma_hang, ten_hang)")
    db = BusinessDatabase(business_id="t", conn=conn, readme_text="")
    for name in ("don", "dong", "hang"):
        cols = {r[0]: r[1] for r in conn.execute(f"DESCRIBE {name}").fetchall()}
        n = conn.execute(f"SELECT COUNT(*) FROM {name}").fetchone()[0]
        db.tables[name] = TableMetadata(name, [name], n, {c: c for c in cols}, cols)
    return db


def S(i, tool, *args):
    return AtomicStep(id=i, tool=tool, args=list(args))


def _july_valid_lines():
    return [
        S("s1", "table", "don"),
        S("s2", "filter_between", "s1", "ngay_dat", "2025-07-01", "2025-07-31"),
        S("s3", "valid_orders", "s2"),
        S("s4", "distinct", "s3", "ma_don"),
        S("s5", "table", "dong"),
        S("s6", "filter_in", "s5", "ma_don", "s4"),
    ]


def test_revenue_through_code_list():
    out = run_atomic_steps(_db(), _july_valid_lines() + [S("s7", "sum", "s6", "thanh_tien")], "s7")
    assert out.errors == [] and out.rows == [[250000]]  # D1 + D5 only


def test_top_seller_by_quantity_with_name_and_tie_break():
    steps = _july_valid_lines() + [
        S("s7", "group_sum", "s6", "ma_hang", "so_luong"),  # SP1: 2+3=5, SP2: 1+3=4
        S("s8", "attach_column", "s7", "ma_hang", "hang", "ma_hang", "ten_hang"),
        S("s9", "sort_desc", "s8", "gia_tri"),
        S("s10", "column_list", "s9", "ten_hang"),
    ]
    out = run_atomic_steps(_db(), steps, "s10")
    assert out.errors == [] and out.rows == [["Trà"], ["Bánh"]]


def test_cancel_rate_and_arithmetic():
    steps = [
        S("s1", "table", "don"),
        S("s2", "filter_between", "s1", "ngay_dat", "2025-07-01", "2025-07-31"),
        S("s3", "count_distinct", "s2", "ma_don"),
        S("s4", "cancelled_orders", "s2"),
        S("s5", "count_distinct", "s4", "ma_don"),
        S("s6", "pct", "s5", "s3"),
    ]
    out = run_atomic_steps(_db(), steps, "s6")
    assert out.errors == [] and out.rows == [[25.0]]


def test_errors_name_the_step_and_columns():
    db = _db()
    out = run_atomic_steps(db, [S("s1", "table", "dong"), S("s2", "filter_eq", "s1", "ngay_dat", "2025-07-01")], "s2")
    assert out.errors and out.errors[0].startswith("step s2 (filter_eq)") and "thanh_tien" in out.errors[0]
    out = run_atomic_steps(db, [S("s1", "table", "dong"), S("s2", "sum", "s1")], "s2")
    assert "cần đúng 2 đối số" in out.errors[0]
    # attach_column refuses a non-unique key (would multiply rows)
    out = run_atomic_steps(db, [S("s1", "table", "hang"), S("s2", "attach_column", "s1", "ma_hang", "dong", "ma_hang", "so_luong")], "s2")
    assert "không duy nhất" in out.errors[0]
    # temp tables are dropped after the run
    assert not [r for r in db.conn.execute("SHOW TABLES").fetchall() if r[0].startswith("_at_")]


def test_base_table_name_as_frame_and_code_kind_mismatch():
    db = _db()
    steps = [S("s1", "table", "don"), S("s2", "distinct", "s1", "ma_don"), S("s3", "filter_in", "dong", "ma_hang", "s2")]
    out = run_atomic_steps(db, steps, "s3")
    assert out.errors and "cùng loại mã" in out.errors[0] and "step s3" in out.errors[0]
    out = run_atomic_steps(db, [S("s1", "distinct", "don", "ma_kh")], "s1")
    assert out.errors == [] and out.rows == [["K1"], ["K2"]]


def test_lenient_inputs_with_one_reading():
    db = _db()
    # count a LIST, filter_in with a FRAME holding the same column, filter_in with literal values
    steps = _july_valid_lines()[:4] + [S("s5", "count_rows", "s4")]
    assert run_atomic_steps(db, steps, "s5").rows == [[2]]
    steps = _july_valid_lines()[:3] + [S("s4", "filter_in", "dong", "ma_don", "s3"), S("s5", "sum", "s4", "thanh_tien")]
    assert run_atomic_steps(db, steps, "s5").rows == [[250000]]
    steps = [S("s1", "filter_not_in", "don", "trang_thai", "hoàn thành"), S("s2", "count_rows", "s1")]
    assert run_atomic_steps(db, steps, "s2").rows == [[2]]
    out = run_atomic_steps(db, [S("s1", "filter_in", "don", "ma_don", "['D1', 'D4']"), S("s2", "count_rows", "s1")], "s2")
    assert out.rows == [[2]]
    # a missing column names the table that has it
    out = run_atomic_steps(db, [S("s1", "filter_eq", "dong", "ngay_dat", "2025-07-01")], "s1")
    assert "nằm ở bảng ['don']" in out.errors[0]


def test_group_value_column_reachable_by_source_name():
    steps = _july_valid_lines() + [
        S("s7", "group_sum", "s6", "ma_hang", "so_luong"),
        S("s8", "sort_desc", "s7", "so_luong"),  # means gia_tri
        S("s9", "top_k", "s8", "1"),
        S("s10", "sum", "s9", "so_luong"),
    ]
    out = run_atomic_steps(_db(), steps, "s10")
    assert out.errors == [] and out.rows == [[5]]


def test_filter_semantics_nulls_precision_and_case():
    db = _db()
    db.conn.execute("INSERT INTO don VALUES ('D6', '2025-07-25', NULL, 'K3')")
    # ne keeps NULL statuses; eq on text ignores case / spaces
    out = run_atomic_steps(db, [S("s1", "filter_ne", "don", "trang_thai", "Đã hủy"), S("s2", "count_rows", "s1")], "s2")
    assert out.rows == [[5]]
    out = run_atomic_steps(db, [S("s1", "filter_eq", "don", "trang_thai", " hoàn THÀNH "), S("s2", "count_rows", "s1")], "s2")
    assert out.rows == [[3]]
    # bounds of different precision: the whole of August is in
    out = run_atomic_steps(db, [S("s1", "filter_between", "don", "ngay_dat", "2025-07-20", "2025-08"), S("s2", "count_rows", "s1")], "s2")
    assert out.rows == [[3]]  # D4 (08-01), D5 (07-20), D6 (07-25)
    db.conn.execute("CREATE TABLE ca AS SELECT * FROM (VALUES ('2025-07-01 14:05:00'), ('09:30:00')) t(tg)")
    from src.ingest import TableMetadata
    db.tables["ca"] = TableMetadata("ca", ["ca"], 2, {"tg": "tg"}, {"tg": "VARCHAR"})
    out = run_atomic_steps(db, [S("s1", "add_hour", "ca", "tg"), S("s2", "column_list", "s1", "gio")], "s2")
    assert out.rows == [[14], [9]]

import duckdb
import pytest

from src.atomic_tools import AtomicStep, run_atomic_steps, tool_catalog
from src.ingest import BusinessDatabase, TableMetadata
from src.quantities import add_base_quantity_columns
from src.query_tool import Step, run_steps
from src.main import _semantic_issues
from src.planner import AgentTurn


@pytest.fixture
def db():
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE sales AS SELECT * FROM (VALUES "
                 "('Mì','gói',3,1),('Mì','thùng',2,30),('Trứng','quả',10,1),"
                 "('Trứng','vỉ',4,10)) t(ten_san_pham,don_vi_tinh,so_luong,he_so)")
    database = BusinessDatabase(business_id="test", conn=conn, readme_text="")
    _register(database, "sales")
    yield database
    database.close()


def _register(db, table):
    cols = {row[0]: row[1] for row in db.conn.execute(f'DESCRIBE "{table}"').fetchall()}
    db.tables[table] = TableMetadata(table, [table], db.conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0],
                                    {c: c for c in cols}, cols)


def _run(db, group="-", agg="sum", left="so_luong", op="*", right="he_so"):
    step = AtomicStep(id="s1", tool="aggregate", args=["sales", group, agg, left, op, right])
    return run_atomic_steps(db, [step], "s1")


def test_sum_product_is_per_row_not_product_of_sums(db):
    result = _run(db)
    assert not result.errors and result.rows == [[113]]  # 3 + 2*30 + 10 + 4*10
    result = _run(db, group="ten_san_pham")
    assert not result.errors and dict(result.rows) == {"Mì": 63, "Trứng": 50}
    assert "aggregate(" in tool_catalog()


def test_query_mode_can_aggregate_the_same_two_column_expression(db):
    step = Step(id="q1", tool="query", source="sales", group_by=["sales.ten_san_pham"], metrics=[
        {"name": "sl", "agg": "sum", "column": "sales.so_luong", "op": "*", "column2": "sales.he_so"},
    ])
    result = run_steps(db, [step], [])
    assert not result.errors and dict(result.rows) == {"Mì": 63, "Trứng": 50}


@pytest.mark.parametrize("agg,want", [("sum", 19), ("avg", 4.75), ("min", 2), ("max", 10)])
def test_one_column_aggregation(db, agg, want):
    result = _run(db, agg=agg, op="value", right="-")
    assert not result.errors and result.rows == [[want]]


@pytest.mark.parametrize("op,want", [("+", 61), ("-", -23), ("/", 13 + 2/30 + 0.4)])
def test_binary_operations(db, op, want):
    result = _run(db, op=op)
    assert not result.errors and result.rows[0][0] == pytest.approx(want)


def test_invalid_operator_column_and_data_are_reported(db):
    assert _run(db, op="* 2); DROP TABLE sales; --").errors
    assert _run(db, left="missing").errors
    assert _run(db, left="ten_san_pham").errors
    db.conn.execute("UPDATE sales SET he_so=0 WHERE don_vi_tinh='vỉ'")
    assert any("chia cho 0" in e for e in _run(db, op="/").errors)
    assert db.conn.execute("SELECT COUNT(*) FROM sales").fetchone()[0] == 4


def test_empty_and_null_operands(db):
    db.conn.execute("UPDATE sales SET so_luong=NULL WHERE don_vi_tinh='thùng'")
    assert _run(db).rows == [[53]]  # SQL NULL arithmetic, not factor=1 or zero invention
    db.conn.execute("DELETE FROM sales")
    result = _run(db)
    assert not result.errors and result.rows == [[None]]
    grouped = _run(db, group="ten_san_pham")
    assert not grouped.errors and grouped.rows == []


def test_unit_lookup_uses_product_and_unit_without_multiplying_rows(db):
    db.conn.execute("CREATE TABLE quy_doi AS SELECT * FROM (VALUES "
                    "('Mì','thùng',30),('Mì','thùng',30),('Mì','lốc',6),('Trứng','vỉ',10)) "
                    "t(ten_san_pham,don_vi_quy_doi,ti_le_quy_doi)")
    _register(db, "quy_doi")
    add_base_quantity_columns(db)
    assert db.conn.execute("SELECT COUNT(*),SUM(so_luong_quy_doi),SUM(so_luong) FROM sales").fetchone() == (4,113,19)
    assert "so_luong_quy_doi" in db.tables["sales"].column_types
    add_base_quantity_columns(db)  # must not convert twice
    assert db.conn.execute("SELECT SUM(so_luong_quy_doi) FROM sales").fetchone()[0] == 113
    plan = AgentTurn(answer_type="list", time_periods=[], steps=[Step(
        id="q1", tool="query", source="sales", group_by=["sales.ten_san_pham"],
        metrics=[{"name": "sl", "agg": "sum", "column": "sales.so_luong"}],
        order_by=[{"key": "sl", "desc": True}], limit=5,
    )], answer_source=["q1.ten_san_pham"])
    question = "top 5 hàng chạy nhất"
    assert any("chưa quy đổi" in e for e in _semantic_issues(plan, question, db))
    plan.steps[0].metrics[0].column = "sales.so_luong_quy_doi"
    assert not _semantic_issues(plan, question, db)
    plan.steps[0].metrics[0].agg = "count"
    assert any("COUNT" in e for e in _semantic_issues(plan, question, db))


def test_conflicting_unit_factors_do_not_invent_a_quantity(db):
    db.conn.execute("CREATE TABLE quy_doi AS SELECT * FROM (VALUES ('Mì','thùng',30),('Mì','thùng',24)) "
                    "t(ten_san_pham,don_vi_quy_doi,ti_le_quy_doi)")
    _register(db, "quy_doi")
    add_base_quantity_columns(db)
    assert "so_luong_quy_doi" not in db.tables["sales"].column_types

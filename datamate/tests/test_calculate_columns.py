from decimal import Decimal

import duckdb
import pytest

from src.ingest import BusinessDatabase, TableMetadata
from src.planner import ResultTurn, build_business_system_prompt
from src.result_tools import ResultStep, run_result_steps
from src.schema import BusinessSchemaProfile


@pytest.fixture
def make_db():
    opened = []

    def create(types, rows):
        conn = duckdb.connect()
        conn.execute(f'CREATE TABLE data(a {types[0]}, b {types[1]})')
        if rows:
            conn.executemany('INSERT INTO data VALUES (?,?)',rows)
        columns = {row[0]:row[1] for row in conn.execute('DESCRIBE data').fetchall()}
        db = BusinessDatabase('fixture',conn,'',{'data':TableMetadata('data',[],len(rows),columns,columns)})
        opened.append(db)
        return db

    yield create
    for db in opened:
        db.close()


def calculate(db, operator='+', **options):
    arguments = dict(id='calc',tool='calculate_columns',source_id='data',column_a='a',column_b='b',
                     operator=operator,output_column='value')
    arguments.update(options)
    step = ResultStep.model_validate(arguments)
    return run_result_steps(db,[step],[f'calc.{step.output_column}'])


@pytest.mark.parametrize('operator,expected',[
    ('+',[5,-4]),('-',[1,-8]),('*',[6,-12]),('/',[1.5,-3]),
])
def test_four_operations_are_row_wise(make_db,operator,expected):
    out = calculate(make_db(('BIGINT','BIGINT'),[(3,2),(-6,2)]),operator)
    assert not out.errors
    assert [r[0] for r in out.rows] == expected


def test_integer_and_decimal_addition_preserve_precision(make_db):
    integer = calculate(make_db(('BIGINT','BIGINT'),[(2**53,1),(2**63-1,1)]))
    assert not integer.errors
    assert integer.rows == [(2**53+1,),(2**63,)]
    decimal = calculate(make_db(('DECIMAL(12,2)','DECIMAL(12,2)'),[(Decimal('0.10'),Decimal('0.20'))]))
    assert not decimal.errors
    assert decimal.rows == [(Decimal('0.30'),)]
    assert isinstance(decimal.rows[0][0],Decimal)


def test_division_zero_negative_zero_and_null_are_distinct_diagnostics(make_db):
    out = calculate(make_db(('DOUBLE','DOUBLE'),[(4,0),(4,-0.0),(None,0),(3,2)]),'/')
    assert not out.errors
    assert out.rows == [(None,),(None,),(None,),(1.5,)]
    counts = out.logs[0]['provenance']['diagnostics']
    assert counts['division_by_zero_rows'] == 2
    assert counts['null_input_rows'] == 1


def test_null_propagates_unless_substitution_is_explicit(make_db):
    db = make_db(('INTEGER','INTEGER'),[(None,2),(3,None),(None,None),(4,5)])
    ordinary = calculate(db)
    filled = calculate(db,null_value=0)
    assert not ordinary.errors and not filled.errors
    assert ordinary.rows == [(None,),(None,),(None,),(9,)]
    assert filled.rows == [(2,),(3,),(0,),(9,)]
    assert filled.logs[0]['provenance']['diagnostics']['null_filled_rows'] == 3
    fractional = calculate(db,null_value=0.5)
    assert not fractional.errors
    assert fractional.rows == [(Decimal('2.5'),),(Decimal('3.5'),),(Decimal('1.0'),),(Decimal('9.0'),)]


def test_text_addition_keeps_unicode_whitespace_and_empty_strings(make_db):
    db = make_db(('VARCHAR','VARCHAR'),[('Hà ','Nội'),('','x'),(None,'x'),('12','3')])
    ordinary = calculate(db)
    empty_null = calculate(db,null_value='')
    assert not ordinary.errors and not empty_null.errors
    assert ordinary.rows == [('Hà Nội',),('x',),(None,),('123',)]
    assert empty_null.rows == [('Hà Nội',),('x',),('x',),('123',)]


def test_numeric_string_addition_is_explicit_and_mixed_text_is_predictable(make_db):
    db = make_db(('VARCHAR','VARCHAR'),[('12','3')])
    assert calculate(db).rows == [('123',)]
    numeric = calculate(db,mode='numeric')
    assert not numeric.errors
    assert numeric.rows == [(15.0,)]
    mixed = make_db(('INTEGER','VARCHAR'),[(2,'kg'),(2,'3')])
    assert calculate(mixed).rows == [('2kg',),('23',)]
    multiplied = calculate(mixed,'*')
    assert not multiplied.errors
    assert multiplied.rows == [(None,),(6.0,)]


def test_invalid_and_locale_formatted_numeric_text_is_not_guessed(make_db):
    db = make_db(('VARCHAR','VARCHAR'),[(value,'2') for value in ('abc','','  ','1,000','1_000',' 12.5 ','1e2')])
    out = calculate(db,'*')
    assert not out.errors
    assert out.rows == [(None,)]*5 + [(25.0,),(200.0,)]
    assert out.logs[0]['provenance']['diagnostics']['invalid_number_rows'] == 5


def test_explicit_text_mode_and_incompatible_operator(make_db):
    db = make_db(('INTEGER','INTEGER'),[(12,3)])
    out = calculate(db,mode='text')
    assert not out.errors and out.rows == [('123',)]
    incompatible = calculate(db,'-',mode='text')
    assert incompatible.errors and 'mode=text' in incompatible.errors[0]


def test_non_finite_inputs_and_overflow_never_return_non_finite_results(make_db):
    out = calculate(make_db(('DOUBLE','DOUBLE'),[(float('nan'),1),(float('inf'),1),(-float('inf'),1),(1e308,1e308)]),'*')
    assert not out.errors
    assert out.rows == [(None,)]*4
    counts = out.logs[0]['provenance']['diagnostics']
    assert counts['non_finite_input_rows'] == 3
    assert counts['out_of_range_rows'] == 1
    integer = calculate(make_db(('HUGEINT','HUGEINT'),[(str(2**127-1),1)]))
    assert not integer.errors
    assert integer.rows == [(None,)]
    assert integer.logs[0]['provenance']['diagnostics']['out_of_range_rows'] == 1


def test_diagnostics_cover_rows_beyond_preview_and_do_not_drop_rows(make_db):
    db = make_db(('INTEGER','INTEGER'),[(i,1) for i in range(24)]+[(24,0)])
    out = calculate(db,'/')
    assert not out.errors
    assert len(out.rows) == out.logs[0]['row_count'] == 25
    assert len(out.logs[0]['rows']) == 10
    assert out.rows[-1] == (None,)
    assert out.logs[0]['provenance']['diagnostics']['division_by_zero_rows'] == 1


def test_error_policy_returns_diagnostics_and_cleans_up(make_db):
    db = make_db(('INTEGER','INTEGER'),[(3,0),(None,2)])
    out = calculate(db,'/',on_error='error')
    assert out.errors and 'division_by_zero_rows' in out.errors[0]
    assert not db.conn.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_at_%'").fetchall()
    assert not db.conn.execute("SELECT function_name FROM duckdb_functions() WHERE function_name LIKE '_at_%calculate_%'").fetchall()
    ordinary_null = calculate(make_db(('INTEGER','INTEGER'),[(None,2)]),'/',on_error='error')
    assert not ordinary_null.errors and ordinary_null.rows == [(None,)]


def test_overwrite_only_changes_new_result_and_keeps_reference_chaining(make_db):
    db = make_db(('INTEGER','INTEGER'),[(2,3)])
    out = run_result_steps(db,[
        ResultStep(id='c1',tool='calculate_columns',source_id='data',column_a='a',column_b='b',operator='+',output_column='a'),
        ResultStep(id='c2',tool='calculate_columns',source_id='c1',column_a='a',column_b='b',operator='*',output_column='a'),
    ],['c1.a','c2.a'])
    assert not out.errors
    assert out.rows == [[5,15]]
    assert db.conn.execute('SELECT a,b FROM data').fetchall() == [(2,3)]


def test_existing_sort_order_and_empty_tables_are_preserved(make_db):
    db = make_db(('INTEGER','INTEGER'),[(2,1),(5,1),(1,1)])
    out = run_result_steps(db,[
        ResultStep(id='sorted',tool='sort_rows',source_id='data',sort_keys=[{'column':'a','desc':True}]),
        ResultStep(id='calc',tool='calculate_columns',source_id='sorted',column_a='a',column_b='b',operator='+',output_column='sum'),
    ],['calc.sum'])
    assert not out.errors and out.rows == [(6,),(3,),(2,)]
    empty = calculate(make_db(('INTEGER','INTEGER'),[]),'/')
    assert not empty.errors and not empty.rows
    assert all(v==0 for v in empty.logs[0]['provenance']['diagnostics'].values())


def test_model_schema_and_prompt_expose_the_simple_tool():
    data = dict(answer_type='number',time_periods=[],steps=[dict(id='calc',tool='calculate_columns',source_id='r1',
                column_a='revenue',column_b='cost',operator='-',output_column='profit')],answer_source=['calc.profit'])
    assert ResultTurn.model_validate(data).steps[0].on_error == 'null'
    prompt = build_business_system_prompt('',BusinessSchemaProfile('fixture','SCHEMA'))
    for word in ('calculate_columns','null_value','mode=numeric','diagnostics','on_error=error'):
        assert word in prompt

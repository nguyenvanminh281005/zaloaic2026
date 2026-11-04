import json

import duckdb
import pytest

from src.ingest import BusinessDatabase, TableMetadata
from src.planner import ResultTurn, build_business_system_prompt, parse_result_turn
from src.result_tools import CATALOG, Relation, ResultStep, registered_relations, run_result_steps
from src.schema import BusinessSchemaProfile


@pytest.fixture
def db():
    conn = duckdb.connect()
    conn.execute("CREATE TABLE sales AS SELECT i AS id, CASE WHEN i%2=0 THEN 'A' ELSE 'B' END AS ma_hang, i AS amount, DATE '2025-01-01' AS ngay, 'ok' AS status, 'piece' AS dvt FROM range(1,26) t(i)")
    conn.execute("CREATE TABLE products(ma_hang VARCHAR, ten_hang VARCHAR, don_vi_co_ban VARCHAR)")
    conn.execute("INSERT INTO products VALUES ('A','Alpha','piece'),('B','Beta','piece'),('C','Gamma','piece')")
    conn.execute("CREATE TABLE units(ma_hang VARCHAR, don_vi_quy_doi VARCHAR, he_so_quy_doi INTEGER)")
    conn.execute("INSERT INTO units VALUES ('A','box',12),('B','box',10)")
    conn.execute("CREATE TABLE inventory(ma_hang VARCHAR, ma_lo VARCHAR, ngay DATE, ton_kho INTEGER, gia_von INTEGER)")
    conn.execute("INSERT INTO inventory VALUES ('A','L1','2025-01-01',13,5),('A','L1','2025-02-01',9,6)")
    conn.execute("CREATE TABLE prices(ma_hang VARCHAR, ngay_hieu_luc DATE, dvt VARCHAR, gia_ban INTEGER)")
    conn.execute("INSERT INTO prices VALUES ('A','2025-01-01','piece',5),('A','2025-02-01','piece',7),('A','2025-01-01','box',60)")
    conn.execute("CREATE TABLE orders(ma_don_hang VARCHAR, ma_khach_hang VARCHAR, ngay DATE, tong_tien INTEGER, trang_thai VARCHAR, phuong_thuc_thanh_toan VARCHAR)")
    conn.execute("INSERT INTO orders VALUES ('O1','C1','2025-01-01',100,'ok','credit'),('O2','C1','2025-01-02',70,'ok','credit'),('O3','C2','2025-01-01',500,'ok','COD')")
    conn.execute("CREATE TABLE payments(ma_don_hang VARCHAR, ngay_thu DATE, so_tien INTEGER)")
    conn.execute("INSERT INTO payments VALUES ('O1','2025-01-01',150),('O2','2025-02-01',30)")
    database = BusinessDatabase('fixture',conn,'')
    for (name,) in conn.execute('SHOW TABLES').fetchall():
        columns = {c[0]:c[1] for c in conn.execute(f'DESCRIBE "{name}"').fetchall()}
        database.tables[name] = TableMetadata(name,[],0,{c:c for c in columns},columns)
    yield database
    conn.close()


def run(db, steps, source=None, **kwargs):
    steps = [ResultStep.model_validate(s) for s in steps]
    return run_result_steps(db,steps,source or [steps[-1].id],**kwargs)


def test_full_results_survive_preview_and_final_answer_is_not_truncated(db):
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='sales',predicate={'column':'status','op':'eq','value':'ok'}),
        dict(id='r2',tool='aggregate',source_id='r1',measures=[{'name':'total','op':'sum','column':'amount'}]),
    ])
    assert not out.errors
    assert out.rows == [(325,)]
    assert out.logs[0]['row_count'] == 25
    assert len(out.logs[0]['rows']) == 10
    assert out.logs[0]['result_id'] == 'r1'
    assert not db.conn.execute("SELECT table_name FROM information_schema.tables WHERE table_name LIKE '_at_%'").fetchall()


def test_nested_boolean_predicate(db):
    out = run(db,[dict(id='r1',tool='filter_rows',source_id='sales',predicate={'and':[
        {'or':[{'column':'amount','op':'le','value':2},{'column':'amount','op':'eq','value':25}]},
        {'not':{'column':'amount','op':'eq','value':1}},
    ]})],['r1.amount'])
    assert not out.errors
    assert {row[0] for row in out.rows} == {2,25}


def test_registered_relation_filter_and_lookup_do_not_multiply_rows(db):
    rid = 'sales.ma_hang->products.ma_hang'
    assert rid in registered_relations(db)
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='products',predicate={'column':'ten_hang','op':'contains','value':'Alp'}),
        dict(id='r2',tool='filter_related',source_id='sales',relation_id=rid,related_result_id='r1'),
        dict(id='r3',tool='lookup_fields',source_id='r2',relation_id=rid,fields=['ten_hang']),
    ])
    assert not out.errors
    assert len(out.rows) == 12
    assert out.rows[0][-1] == 'Alpha'


def test_all_aggregates_and_month_grain(db):
    measures = [{'name':op,'op':op,'column':'amount'} for op in ('sum','count','count_distinct','min','max','avg')]
    out = run(db,[dict(id='r1',tool='aggregate',source_id='sales',group_keys=[{'column':'ngay','grain':'month','name':'month'}],measures=measures)])
    assert not out.errors
    assert tuple(out.rows[0][1:]) == (325,25,25,1,25,13)


def test_count_can_explicitly_include_or_exclude_repeated_values(db):
    out = run(db, [
        dict(id='r1', tool='aggregate', source_id='sales', measures=[
            {'name':'rows','op':'count','column':'ma_hang'},
            {'name':'unique_items','op':'count','column':'ma_hang','distinct':True},
            {'name':'unique_items_legacy','op':'count_distinct','column':'ma_hang'},
        ]),
    ])
    assert not out.errors
    assert out.rows == [(25, 2, 2)]


def test_weighted_average_is_one_measure_and_empty_default_is_explicit(db):
    weighted = run(db,[dict(id='r1',tool='aggregate',source_id='sales',measures=[{'name':'average','op':'weighted_avg','column':'amount','weight':'amount'}])])
    assert not weighted.errors
    assert weighted.rows == [(17,)]  # SUM(i*i)/SUM(i), unlike AVG(i)=13.
    empty = run(db,[
        dict(id='r1',tool='filter_rows',source_id='sales',predicate={'column':'amount','op':'lt','value':0}),
        dict(id='r2',tool='aggregate',source_id='r1',measures=[{'name':'total','op':'sum','column':'amount','default':0}]),
    ])
    assert not empty.errors
    assert empty.rows == [(0,)]


def test_derive_scalar_reference_growth_age_and_classification(db):
    out = run(db,[
        dict(id='r1',tool='aggregate',source_id='sales',measures=[{'name':'total','op':'sum','column':'amount'}]),
        dict(id='r2',tool='derive_columns',source_id='sales',expressions=[
            {'name':'share','expression':{'op':'pct','args':[{'column':'amount'},{'result_id':'r1','column':'total'}]}},
            {'name':'growth','expression':{'op':'pct_change','args':[{'column':'amount'},{'value':1}]}},
            {'name':'age','expression':{'op':'age_days','args':[{'column':'ngay'},{'value':'2025-01-03'}]}},
            {'name':'bucket','expression':{'op':'case','when':{'column':'growth','op':'gt','value':0},'then':{'value':'up'},'else':{'value':'same'}}},
        ]),
    ])
    assert not out.errors
    assert out.rows[0][-4] == pytest.approx(100/325)
    assert out.rows[0][-3:] == (0,2,'same')
    assert out.rows[-1][-1] == 'up'


def test_sort_multiple_keys_offset_and_count(db):
    out = run(db,[
        dict(id='r1',tool='sort_rows',source_id='sales',sort_keys=[{'column':'ma_hang','desc':False},{'column':'amount','desc':True}]),
        dict(id='r2',tool='take_rows',source_id='r1',offset=1,count=2),
    ],['r2.amount'])
    assert not out.errors
    assert out.rows == [(22,),(20,)]


def test_difference_uses_keys_and_keeps_left_grain(db):
    out = run(db,[dict(id='r1',tool='difference_keys',left_id='products',right_id='sales',key_mapping={'ma_hang':'ma_hang'})],['r1.ten_hang'])
    assert not out.errors
    assert out.rows == [('Gamma',)]


def test_product_specific_conversion_and_pack_split(db):
    out = run(db,[
        dict(id='r1',tool='convert_quantity',source_id='sales',product_key='ma_hang',quantity_field='amount',from_unit_field='dvt',target_unit_id='box'),
        dict(id='r2',tool='split_quantity',source_id='sales',quantity_field='amount',units_per_pack=12),
    ],['r1.converted_quantity'])
    assert not out.errors
    assert out.rows[0][0] == pytest.approx(1/10)
    assert out.rows[1][0] == pytest.approx(2/12)
    split = out.logs[1]
    assert split['columns'][-2:] == ['whole_packs','remainder']


def test_inventory_exact_cutoff_and_cost(db):
    out = run(db,[dict(id='r1',tool='inventory_at',business_id='fixture',cutoff='2025-01-01')])
    assert not out.errors
    assert out.rows[0][-2:] == (5,65)
    missing = run(db,[dict(id='r1',tool='inventory_at',business_id='fixture',cutoff='2024-12-31')])
    assert missing.errors


def test_price_is_effective_dated_and_unit_specific(db):
    out = run(db,[dict(id='r1',tool='price_at',product_id='A',effective_at='2025-01-31',unit_id='piece')],['r1.gia_ban'])
    assert not out.errors
    assert out.rows == [(5,)]
    db.conn.execute("INSERT INTO prices VALUES ('A','2025-01-01','piece',6)")
    assert run(db,[dict(id='r1',tool='price_at',product_id='A',effective_at='2025-01-31',unit_id='piece')]).errors


def test_receivables_cutoff_overpayment_and_exclusions(db):
    rulebook = '''
| Đơn được tính vào nợ | đơn không huỷ; đơn trả hàng vẫn tính nếu còn nợ | |
| Nợ một đơn tại ngày X | phần chưa trả của tổng đơn (số khách phải trả cả đơn: đã trừ giảm giá trên cả đơn, gồm phí giao), tính các khoản trả đến hết ngày X. Còn nợ = cộng các đơn còn nợ > 0 | |
| Đơn COD, đơn bán qua sàn TMĐT | không phải khách nợ, kể cả khi chưa thu được tiền; bỏ khỏi công nợ và tuổi nợ | |
'''
    out = run(db,[dict(id='r1',tool='receivables_at',business_id='fixture',cutoff='2025-01-31')],rulebook_text=rulebook)
    assert not out.errors
    assert sorted(row[-1] for row in out.rows) == [0,70]


def test_result_turn_executes_and_formats_answer_from_backend(db):
    import time
    from src.main import _advance_result, _QuestionState
    from src.tools import ToolBox
    state = _QuestionState(q_rec={'id':'q','question':'Tổng tiền','as_of_date':'2025-01-31'},t0=time.perf_counter(),log={})
    turn = dict(answer_type='number',time_periods=[],steps=[dict(id='r1',tool='aggregate',source_id='sales',measures=[{'name':'total','op':'sum','column':'amount'}])],answer_source=['r1.total'])
    trace = {}
    _advance_result(state,json.dumps(turn),trace,db,ToolBox(db,BusinessSchemaProfile('fixture','')),1)
    assert state.final_pred == {'id':'q','type':'number','answer':325}
    assert trace['steps'][0]['result_id'] == 'r1'


@pytest.mark.parametrize('steps',[
    [dict(id='r1',tool='filter_rows',source_id='future',predicate={'column':'amount','op':'eq','value':1})],
    [dict(id='r1',tool='filter_related',source_id='sales',relation_id='invented',related_result_id='products')],
    [dict(id='r1',tool='split_quantity',source_id='sales',quantity_field='amount',units_per_pack=0)],
    [dict(id='r1',tool='derive_columns',source_id='sales',expressions=[{'name':'bad','expression':{'op':'div','args':[{'column':'amount'},{'value':0}]}}])],
    [dict(id='r1',tool='convert_quantity',source_id='sales',product_key='ma_hang',quantity_field='amount',from_unit_field='dvt',target_unit_id='unknown')],
])
def test_invalid_operations_stop_at_first_error(db,steps):
    out = run(db,steps + [dict(id='later',tool='aggregate',source_id='sales',measures=[{'name':'n','op':'count'}])])
    assert out.errors
    assert 'later' not in out.results


def test_duplicate_lookup_target_rejected_even_with_explicit_registry(db):
    db.conn.execute("INSERT INTO products VALUES ('A','Other','piece')")
    relations = {'r':Relation('sales','products',{'ma_hang':'ma_hang'})}
    out = run(db,[dict(id='r1',tool='lookup_fields',source_id='sales',relation_id='r',fields=['ten_hang'])],relations=relations)
    assert out.errors


def test_injection_is_literal_and_ids_are_unique(db):
    out = run(db,[dict(id='r1',tool='filter_rows',source_id='sales',predicate={'column':'status','op':'eq','value':"ok' OR 1=1 --"})])
    assert not out.errors and not out.rows
    out = run(db,[dict(id='same',tool='aggregate',source_id='sales',measures=[{'name':'n','op':'count'}])]*2)
    assert out.errors


def test_answer_source_cannot_bypass_executed_results(db):
    out = run(db,[dict(id='r1',tool='aggregate',source_id='sales',measures=[{'name':'n','op':'count'}])],['sales.amount'])
    assert out.errors


def test_related_filter_accepts_aggregated_key_set(db):
    out = run(db,[
        dict(id='r1',tool='aggregate',source_id='products',group_keys=['ma_hang'],measures=[{'name':'n','op':'count'}]),
        dict(id='r2',tool='filter_related',source_id='sales',relation_id='sales.ma_hang->products.ma_hang',related_result_id='r1'),
        dict(id='r3',tool='aggregate',source_id='r2',measures=[{'name':'n','op':'count'}]),
    ])
    assert not out.errors
    assert out.rows == [(25,)]


def test_projection_preserves_ranking_and_can_rename_columns(db):
    out = run(db,[
        dict(id='r1',tool='aggregate',source_id='sales',group_keys=['ma_hang'],measures=[{'name':'total','op':'sum','column':'amount'}]),
        dict(id='r2',tool='sort_rows',source_id='r1',sort_keys=[{'column':'total','desc':True}]),
        dict(id='r3',tool='take_rows',source_id='r2',count=1),
        dict(id='r4',tool='lookup_fields',source_id='r3',relation_id='sales.ma_hang->products.ma_hang',fields=['ten_hang']),
        dict(id='r5',tool='select_columns',source_id='r4',columns=[{'column':'ten_hang','name':'product_name'},'total']),
    ])
    assert not out.errors
    assert out.columns == ['product_name','total']
    assert out.rows == [('Beta',169)]


@pytest.mark.parametrize('how,count', [('inner',2),('left',3),('right',2),('full',3),('outer',3),('semi',2),('anti',1),('cross',6)])
def test_join_modes_have_ordinary_relational_cardinality(db,how,count):
    out = run(db,[dict(id='r1',tool='join_rows',left_id='products',right_id='units',how=how,
                      key_mapping={} if how=='cross' else {'ma_hang':'ma_hang'})])
    assert not out.errors
    assert len(out.rows) == count
    assert out.logs[0]['provenance']['left_rows'] == 3
    assert out.logs[0]['provenance']['right_rows'] == 2


def test_join_full_coalesces_shared_key_and_names_duplicate_attributes(db):
    for table,records in [('left_items',"(1,'left A'),(2,'left B')"),('right_items',"(2,'right B'),(3,'right C')")]:
        db.conn.execute(f"CREATE TABLE {table}(item_id INTEGER, label VARCHAR)")
        db.conn.execute(f"INSERT INTO {table} VALUES {records}")
        cols = {'item_id':'INTEGER','label':'VARCHAR'}
        db.tables[table] = TableMetadata(table,[],2,cols,cols)
    out = run(db,[dict(id='r1',tool='join_rows',left_id='left_items',right_id='right_items',key_mapping={'item_id':'item_id'},how='full')])
    assert not out.errors
    assert out.columns == ['item_id','label','label_right']
    assert set(out.rows) == {(1,'left A',None),(2,'left B','right B'),(3,None,'right C')}


def test_join_composite_keys_and_right_alias(db):
    out = run(db,[dict(id='r1',tool='join_rows',left_id='prices',right_id='units',
                      key_mapping={'ma_hang':'ma_hang','dvt':'don_vi_quy_doi'},
                      right_columns=[{'column':'he_so_quy_doi','name':'pack_size'}])])
    assert not out.errors
    assert len(out.rows) == 1
    assert out.rows[0][-1] == 12
    assert out.columns[-1] == 'pack_size'


def test_join_multiplies_matching_rows_then_aggregate_uses_full_result(db):
    out = run(db,[
        dict(id='r1',tool='join_rows',left_id='products',right_id='sales',key_mapping={'ma_hang':'ma_hang'},how='inner'),
        dict(id='r2',tool='aggregate',source_id='r1',measures=[{'name':'total','op':'sum','column':'amount'}]),
    ])
    assert not out.errors
    assert out.logs[0]['row_count'] == 25
    assert len(out.logs[0]['rows']) == 10
    assert out.rows == [(325,)]


def test_join_left_keeps_unmatched_orders_and_all_payment_rows(db):
    db.conn.execute("INSERT INTO payments VALUES ('O1','2025-01-02',10)")
    out = run(db,[
        dict(id='r1',tool='join_rows',left_id='orders',right_id='payments',key_mapping={'ma_don_hang':'ma_don_hang'},how='left',right_columns=['so_tien']),
        dict(id='r2',tool='select_columns',source_id='r1',columns=['ma_don_hang','so_tien']),
    ])
    assert not out.errors
    assert set(out.rows) == {('O1',150),('O1',10),('O2',30),('O3',None)}


def test_join_preserves_left_ranking_for_a_following_take(db):
    out = run(db,[
        dict(id='r1',tool='sort_rows',source_id='sales',sort_keys=[{'column':'amount','desc':True}]),
        dict(id='r2',tool='join_rows',left_id='r1',right_id='products',key_mapping={'ma_hang':'ma_hang'},how='left'),
        dict(id='r3',tool='take_rows',source_id='r2',count=2),
        dict(id='r4',tool='select_columns',source_id='r3',columns=['amount','ten_hang']),
    ])
    assert not out.errors
    assert out.rows == [(25,'Beta'),(24,'Alpha')]


def test_join_can_use_a_registered_relation(db):
    out = run(db,[dict(id='r1',tool='join_rows',left_id='sales',right_id='products',
                      relation_id='sales.ma_hang->products.ma_hang',right_columns=['ten_hang'])])
    assert not out.errors
    assert len(out.rows) == 25


def test_query_launch_mode_gives_model_result_schema_and_executes_small_tools(db,tmp_path,monkeypatch):
    from types import SimpleNamespace
    from src import main

    class Engine:
        backend = 'mock'
        hw = SimpleNamespace(max_num_seqs=1,profile_name='test')
        last_prompt_metadata = []

        def __init__(self):
            self.schemas = []
            self.prompts = []

        def generate_structured_batch(self,messages,schema,**kwargs):
            self.schemas.append(schema)
            self.prompts.extend(messages)
            return [json.dumps(dict(answer_type='number',time_periods=[],steps=[
                dict(id='r1',tool='aggregate',source_id='sales',measures=[dict(name='total',op='sum',column='amount')])
            ],answer_source=['r1.total'])) for _ in messages]

    monkeypatch.setattr(main,'_judge_answer_intent',lambda *args: [])
    engine = Engine()
    with (tmp_path/'submission.jsonl').open('w',encoding='utf-8') as stream:
        main.process_business_questions(db,BusinessSchemaProfile('fixture','SCHEMA'),'',None,
            [{'id':'q','question':'Tổng tiền','as_of_date':'2025-01-31'}],engine,stream,tmp_path/'logs',tool_mode='query')
    assert engine.schemas == [ResultTurn]
    assert 'join_rows' in engine.prompts[0][0]['content']
    assert 'CÔNG THỨC GỌI TOOL `query`' not in engine.prompts[0][0]['content']
    assert json.loads((tmp_path/'submission.jsonl').read_text(encoding='utf-8'))['answer'] == 325
    assert json.loads((tmp_path/'logs/q.json').read_text(encoding='utf-8'))['tool_mode'] == 'result'


def test_distinct_keys_and_key_only_aggregate_have_same_set(db):
    out = run(db,[dict(id='r1',tool='distinct_rows',source_id='sales',columns=['ma_hang'])])
    grouped = run(db,[dict(id='r1',tool='aggregate',source_id='sales',group_keys=['ma_hang'])])
    assert not out.errors and not grouped.errors
    assert set(out.rows) == set(grouped.rows) == {('A',),('B',)}


def test_summarize_related_preserves_unpaid_orders_and_does_not_net_overpayment(db):
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='orders',predicate={'column':'phuong_thuc_thanh_toan','op':'eq','value':'credit'}),
        dict(id='r2',tool='filter_rows',source_id='payments',predicate={'column':'ngay_thu','op':'le','value':'2025-01-31'}),
        dict(id='r3',tool='summarize_related',source_id='r1',related_result_id='r2',key_mapping={'ma_don_hang':'ma_don_hang'},measures=[{'name':'paid','op':'sum','column':'so_tien','default':0}]),
        dict(id='r4',tool='derive_columns',source_id='r3',expressions=[{'name':'balance','expression':{'op':'greatest','args':[{'op':'sub','args':[{'column':'tong_tien'},{'column':'paid'}]},{'value':0}]}}]),
        dict(id='r5',tool='aggregate',source_id='r4',measures=[{'name':'total','op':'sum','column':'balance'}]),
    ])
    assert not out.errors
    assert out.logs[2]['row_count'] == 2
    assert out.rows == [(70,)]


def test_lookup_dates_and_column_comparison_compute_repayments_as_a_flow(db):
    out = run(db,[
        dict(id='r1',tool='lookup_fields',source_id='payments',relation_id='payments.ma_don_hang->orders.ma_don_hang',fields=[{'column':'ngay','name':'ngay_mua'}]),
        dict(id='r2',tool='filter_rows',source_id='r1',predicate={'column':'ngay_thu','op':'gt','value':{'column':'ngay_mua'}}),
        dict(id='r3',tool='aggregate',source_id='r2',measures=[{'name':'repaid','op':'sum','column':'so_tien'}]),
    ])
    assert not out.errors
    assert out.rows == [(30,)]


def test_latest_per_product_unit_and_cutoff(db):
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='prices',predicate={'column':'ngay_hieu_luc','op':'le','value':'2025-02-02'}),
        dict(id='r2',tool='latest_rows',source_id='r1',partition_keys=['ma_hang','dvt'],sort_keys=[{'column':'ngay_hieu_luc','desc':True}]),
        dict(id='r3',tool='select_columns',source_id='r2',columns=['dvt','gia_ban']),
    ])
    assert not out.errors
    assert set(out.rows) == {('piece',7),('box',60)}


def test_predicate_hour_uses_timestamp_and_preserves_date_source(db):
    db.conn.execute("CREATE TABLE dated_sales AS SELECT '2025-01-01' AS ngay, '2025-01-01 09:15:00' AS thoi_gian_tao UNION ALL SELECT '2025-01-01', '2025-01-01 15:30:00'")
    cols = {'ngay':'VARCHAR','thoi_gian_tao':'VARCHAR'}
    db.tables['dated_sales'] = TableMetadata('dated_sales',[],2,cols,cols)
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='dated_sales',predicate={'and':[{'column':'date(ngay)','op':'eq','value':'2025-01-01'},{'column':'hour(thoi_gian_tao)','op':'lt','value':12}]}),
        dict(id='r2',tool='derive_columns',source_id='r1',expressions=[{'name':'hour','expression':{'op':'hour','args':[{'column':'thoi_gian_tao'}]}}]),
    ],['r2.hour'])
    assert not out.errors
    assert out.rows == [(9,)]


def test_registered_relations_use_renamed_keys_and_product_names(db):
    db.conn.execute("CREATE TABLE named_sales AS SELECT ten_hang FROM products")
    db.conn.execute("CREATE TABLE coded_sales AS SELECT ma_hang AS product_id FROM products")
    for table,col in [('named_sales','ten_hang'),('coded_sales','product_id')]:
        db.tables[table] = TableMetadata(table,[],3,{col:col},{col:'VARCHAR'})
    relations = registered_relations(db)
    assert 'named_sales.ten_hang->products.ten_hang' in relations
    assert 'coded_sales.product_id->products.ma_hang' in relations
    out = run(db,[dict(id='r1',tool='lookup_fields',source_id='named_sales',relation_id='named_sales.ten_hang->products.ten_hang',fields=['ma_hang'])],relations=relations)
    assert not out.errors
    assert len(out.rows) == 3


def test_related_filter_can_follow_the_many_side_without_multiplying_rows(db):
    out = run(db,[
        dict(id='r1',tool='filter_rows',source_id='sales',predicate={'column':'ma_hang','op':'eq','value':'A'}),
        dict(id='r2',tool='filter_related',source_id='products',related_result_id='r1',relation_id='products.ma_hang->sales.ma_hang'),
    ],['r2.ma_hang'])
    assert not out.errors
    assert out.rows == [('A',)]


def test_inventory_report_without_row_dates_uses_documented_snapshot(db):
    db.conn.execute("CREATE TABLE stock_report AS SELECT ma_hang,ton_kho FROM inventory WHERE ngay=DATE '2025-02-01'")
    cols = {'ma_hang':'VARCHAR','ton_kho':'INTEGER'}
    db.tables['stock_report'] = TableMetadata('stock_report',[],1,cols,cols)
    db.readme_text = 'Dữ liệu có đến hết 01/02/2025.\nTồn cuối kỳ là tồn cuối ngày cuối có dữ liệu, theo đơn vị cơ bản.'
    out = run(db,[dict(id='r1',tool='inventory_at',business_id='fixture',source_id='stock_report',cutoff='2025-02-01')])
    assert not out.errors
    assert out.rows == [('A',9)]
    assert out.logs[0]['provenance']['cutoff'] == '2025-02-01'


def test_take_without_ranking_and_benign_annotations_are_ordinary_operations(db):
    step = ResultStep.model_validate(dict(id='r1',tool='take_rows',source_id='sales',count=3,note='read three rows'))
    out = run_result_steps(db,[step],['r1'])
    assert not out.errors
    assert len(out.rows) == 3


def test_customer_capability_supports_flattened_order_lines_and_missing_identity(db):
    from src.standard_tools import StandardTools
    cols = {'ma_don_hang':'VARCHAR','ngay':'DATE','trang_thai':'VARCHAR','khach_hang':'VARCHAR','ten_hang_hoa':'VARCHAR'}
    db.tables = {'flat':TableMetadata('flat',[],2,cols,cols)}
    result = StandardTools(db).capability('Trong số khách đã mua tháng này, bao nhiêu phần trăm mua từ 4 đơn trở lên?')
    related = next(e for e in result['requirements'] if e['required']=='customer identity linked to sales orders')
    assert related['state'] == 'available'
    del cols['khach_hang']
    # Missing relationship evidence has no attribute regex: it must not raise StopIteration.
    result = StandardTools(db).capability('Trong số khách đã mua tháng này, bao nhiêu phần trăm mua từ 4 đơn trở lên?')
    assert any(e['state']=='unrecorded' for e in result['requirements'])


def test_planner_uses_exact_requested_catalog_and_rejects_old_tools(db):
    assert {'select_columns','distinct_rows','summarize_related','latest_rows'} <= set(CATALOG)
    prompt = build_business_system_prompt('',BusinessSchemaProfile('fixture','SCHEMA'),db=db)
    for tool in CATALOG:
        assert f'`{tool}`' in prompt
    assert 'sales.ma_hang->products.ma_hang' in prompt
    assert 'CÔNG THỨC GỌI TOOL `query` / `compute`' not in prompt
    data = dict(answer_type='number',time_periods=[],steps=[dict(id='r1',tool='aggregate',source_id='sales',measures=[{'name':'total','op':'sum','column':'amount'}])],answer_source=['r1.total'])
    assert isinstance(parse_result_turn(json.dumps(data)),ResultTurn)
    data['steps'][0]['tool'] = 'query'
    assert parse_result_turn(json.dumps(data)) is None

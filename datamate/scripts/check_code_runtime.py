"""Real DuckDB + Linux sandbox smoke test, without loading an LLM or GPU."""
from __future__ import annotations

import io
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path
from textwrap import indent

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import duckdb

from src.code_agent import AgentDocument, CodeAgentTools, AGENT_CODE_BEGIN, AGENT_CODE_END
from src.ingest import BusinessDatabase, TableMetadata
from src.code_sandbox import find_bwrap


def main():
    if platform.system() != "Linux" or not find_bwrap():
        raise SystemExit("Requires Linux bubblewrap + libseccomp2; this test does not use a simulated sandbox.")
    checks = []
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE customers(id INTEGER PRIMARY KEY, name VARCHAR)")
    conn.execute("INSERT INTO customers VALUES (1,'An'),(2,'Bình')")
    conn.execute("CREATE TABLE sales(customer_id INTEGER REFERENCES customers(id), amount DECIMAL(12,2))")
    conn.execute("INSERT INTO sales VALUES (1,100.25),(1,50.00),(2,25.75)")
    metadata = {}
    for name in ('customers','sales'):
        cols = {r[0]:r[1] for r in conn.execute(f'DESCRIBE "{name}"').fetchall()}
        metadata[name] = TableMetadata(name,[name+'.csv'],0,cols,cols)
    db = BusinessDatabase('fixture',conn,'',metadata)

    with tempfile.TemporaryDirectory(prefix='dm-check-',dir='/var/tmp') as temp:
        root = Path(temp)
        tools = CodeAgentTools(db,[AgentDocument('law','rulebook','Fixture rules','# Luật\nGiữ Decimal khi tính tiền.','fixture')],
                               {'id':'fixture','question':'Kiểm tra thực thi','as_of_date':'2025-01-31'},
                               root/'q',io.StringIO(),code_timeout=20)

        def call(name, arguments):
            out = tools.call(name, arguments)
            assert out['ok'], (name,out)
            return out['data']

        def edit(logic):
            lines = tools.solver_path.read_text(encoding='utf-8').splitlines()
            return call('replace_code',{'start_line':lines.index(AGENT_CODE_BEGIN)+2,
                                       'end_line':lines.index(AGENT_CODE_END),'replacement':indent(logic, '    ')})

        try:
            described = call('describe_table',{'table_name':'main.sales'})
            assert described['columns'][1]['name'] == 'amount'
            assert described['declared_relations']
            searched = call('search_values',{'table_name':'main.customers','column_name':'name','query':'AN','limit':5})
            assert searched['values'][0]['value'] == 'An'
            checks.append('metadata_and_values')
            assert call('search_documents',{'query':'Decimal','limit':5})['matches']
            assert 'Giữ Decimal' in call('read_document',{'document_id':'law','start_line':1,'end_line':2})['content']
            checks.append('verbatim_rules')
            sql = 'SELECT c.name, SUM(s.amount) AS revenue FROM main.sales s JOIN main.customers c ON s.customer_id=c.id GROUP BY c.name ORDER BY revenue DESC'
            result = call('execute_sql',{'sql':sql})
            assert result['row_count'] == 2
            assert not tools.call('submit_answer',{'result_id':result['result_id'],'answer_type':'table'})['ok']
            for forbidden in ("DELETE FROM sales", "SELECT * FROM read_csv('/etc/passwd')"):
                assert not tools.call('execute_sql',{'sql':forbidden})['ok']
            checks.append('join_aggregate_and_sql_boundary')
            original = tools.solver_path.read_bytes()
            lines = tools.solver_path.read_text(encoding='utf-8').splitlines()
            rejected = tools.call('replace_code', {
                'start_line':lines.index(AGENT_CODE_BEGIN)+2,
                'end_line':lines.index(AGENT_CODE_END),
                'replacement':'    return (',
            })
            assert not rejected['ok'] and rejected['data']['syntax_error']
            assert tools.solver_path.read_bytes() == original
            checks.append('syntax_error')
            edit('''from decimal import Decimal
import socket, subprocess, sys
# Host source files and writes outside the output area are inaccessible.
try:
    Path('/etc/passwd').read_text()
    raise AssertionError('host file exposed')
except OSError:
    pass
try:
    Path('/tmp/forbidden').write_text('x')
    raise AssertionError('write escaped output')
except OSError:
    pass
try:
    subprocess.run([sys.executable, '-c', 'pass'], check=True)
    raise AssertionError('child execution allowed')
except OSError:
    pass
with socket.socket() as sock:
    sock.settimeout(1)
    assert sock.connect_ex(('1.1.1.1',443)) != 0
df = query("SELECT SUM(amount) AS total FROM main.sales")
assert isinstance(df.iloc[0,0], Decimal)
OUTPUT_PATH.joinpath('proof.txt').write_text('persisted')
return save_result(df.iloc[0,0] + Decimal('0.25'))
''')
            run = call('run_code',{})
            rid = run['latest_result_id']
            assert call('inspect_result',{'result_id':rid,'offset':0,'limit':1})['value']['value'] == '176.25'
            assert (tools.workspace/'output'/'proof.txt').read_text() == 'persisted'
            assert call('submit_answer',{'result_id':rid,'answer_type':'number'})['answer']['answer'] == 176.25
            checks.append('python_decimal_sandbox_and_submission')
            edit("print(save_result({'status':'unanswerable','reason':'Fixture lacks the requested field.'}))")
            run = call('run_code',{})
            status = tools._answer_from_result(tools._load_result_record(run['latest_result_id']),'unanswerable')
            assert status['type'] == 'unanswerable'
            checks.append('structured_missing_data')
            tools.code_timeout = 2
            edit('while True:\n    pass')
            timed = tools.call('run_code',{})
            assert not timed['ok'] and timed['data']['exit_status'] != 0
            checks.append('process_timeout')
            assert conn.execute('SELECT SUM(amount) FROM sales').fetchone()[0] == 176
            print(json.dumps({'ok':True,'checks':checks},ensure_ascii=False,indent=2))
        finally:
            db.close()


if __name__ == '__main__':
    main()

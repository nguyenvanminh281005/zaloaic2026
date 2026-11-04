from __future__ import annotations

import io
import json
import platform
import shutil
import socket
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import duckdb
import pytest

from src.code_agent import (
    ARGUMENT_MODELS,
    CodeAgentTools,
    build_documents,
    process_code_agent_questions,
    _decode_json,
    _encode_json,
)
from src.executor import execute_sql_safely
from src.ingest import BusinessDatabase, TableMetadata


def _database() -> BusinessDatabase:
    conn = duckdb.connect(":memory:")
    conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name VARCHAR)")
    conn.execute(
        "CREATE TABLE sales (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customers(id), amount DECIMAL(10,2), code VARCHAR)"
    )
    conn.execute("INSERT INTO customers VALUES (1, 'An'), (2, 'Bình')")
    conn.execute("INSERT INTO sales VALUES (1, 1, 100.25, 'A1'), (2, 1, 50.00, 'A1'), (3, 2, 25.75, 'B2')")
    tables = {}
    for table_name, source_file in (("customers", "customers.csv"), ("sales", "sales.xlsx#Sheet1")):
        description = conn.execute(f'DESCRIBE "{table_name}"').fetchall()
        tables[table_name] = TableMetadata(
            table_name=table_name,
            source_files=[source_file],
            row_count=2 if table_name == "customers" else 3,
            column_mapping={row[0]: row[0] for row in description},
            column_types={row[0]: row[1] for row in description},
        )
    return BusinessDatabase("biz_a", conn, "", tables)


def _tools(tmp_path: Path) -> tuple[BusinessDatabase, CodeAgentTools, io.StringIO]:
    db = _database()
    submission = io.StringIO()
    toolset = CodeAgentTools(
        db=db,
        documents=[],
        question={"id": "q_fixture", "question": "Tổng doanh thu?", "as_of_date": "2025-01-31"},
        workspace=tmp_path / "question",
        submission_fh=submission,
    )
    return db, toolset, submission


def test_tool_argument_models_require_all_declared_fields() -> None:
    for name in ("list_tables", "list_documents", "run_code"):
        assert ARGUMENT_MODELS[name].model_validate({}) is not None
    with pytest.raises(Exception):
        ARGUMENT_MODELS["preview_table"].model_validate({"table_name": "sales"})
    with pytest.raises(Exception):
        ARGUMENT_MODELS["preview_table"].model_validate({"table_name": "sales", "limit": True})


def test_sql_aggregate_join_window_and_full_result_submission(tmp_path: Path) -> None:
    db, tools, submission = _tools(tmp_path)
    try:
        listed = tools.call("list_tables", {})
        assert listed["ok"]
        assert {item["table_name"] for item in listed["data"]} == {"main.customers", "main.sales"}
        assert listed["data"][1]["source_files"] == ["sales.xlsx#Sheet1"]

        query = """
            SELECT c.name, SUM(s.amount) AS revenue,
                   ROW_NUMBER() OVER (ORDER BY SUM(s.amount) DESC) AS position
            FROM sales AS s
            JOIN customers AS c ON c.id = s.customer_id
            GROUP BY c.name
            ORDER BY position
        """
        discovery = tools.call("execute_sql", {"sql":query})
        assert not tools.call("submit_answer", {"result_id":discovery["data"]["result_id"], "answer_type":"table"})["ok"]
        # Only the submission-state unit test simulates a successful solver run.
        # The Linux test below exercises a real child process.
        tools.active_run_id = 'unit-run'
        executed = tools.call("execute_sql", {"sql": query})
        tools.successful_runs.add('unit-run')
        tools.active_run_id = None
        assert executed["ok"], executed
        result_id = executed["data"]["result_id"]
        assert executed["data"]["row_count"] == 2
        assert executed["data"]["columns"][1]["type"].startswith("DECIMAL")

        saved = tools.call("submit_answer", {"result_id": result_id, "answer_type": "table"})
        assert saved["ok"], saved
        answer = saved["data"]["answer"]["answer"]
        assert answer["columns"] == ["name", "revenue", "position"]
        assert answer["rows"] == [["An", 150.25, 1], ["Bình", 25.75, 2]]
        assert json.loads(submission.getvalue())["answer"] == answer
    finally:
        db.close()


def test_describe_declared_foreign_key_and_value_search(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        described = tools.call("describe_table", {"table_name": "sales"})
        assert described["ok"], described
        assert [column['name'] for column in described['data']['columns']] == ['id','customer_id','amount','code']
        assert any(
            relation["references"][0]["table_name"] == "main.customers"
            for relation in described["data"]["declared_relations"]
        )
        assert any(
            constraint["type"] == "FOREIGN KEY"
            and constraint["columns"] == ["customer_id"]
            for constraint in described["data"]["declared_constraints"]
        )

        searched = tools.call(
            "search_values",
            {"table_name": "sales", "column_name": "code", "query": "a1", "limit": 10},
        )
        assert searched["data"]["values"] == [{"value": "A1", "occurrences": 2}]
        distinct = tools.call(
            "search_values",
            {"table_name": "sales", "column_name": "code", "query": "", "limit": 10},
        )
        assert distinct["data"]["values"] == [
            {"value": "A1", "occurrences": 2},
            {"value": "B2", "occurrences": 1},
        ]
    finally:
        db.close()


def test_preview_is_capped_and_reports_truncation(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        preview = tools.call("preview_table", {"table_name": "sales", "limit": 999})
        assert preview["ok"]
        assert preview["data"]["row_count"] == 3
        assert preview["data"]["limit"] == 100
        assert preview["truncated"]
        assert "100" in preview["notice"]
    finally:
        db.close()


def test_parent_rpc_executes_guarded_sql_and_saves_python_artifacts(tmp_path: Path) -> None:
    if not hasattr(socket, "AF_UNIX"):
        pytest.skip("Unix-domain sockets are not supported by this Python runtime")
    db, tools, _ = _tools(tmp_path)
    stop_event = threading.Event()
    server, errors = tools._start_rpc_server(stop_event)
    try:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.connect(str(tools.workspace / ".rpc.sock"))
            client.sendall(b'{"action":"query","sql":"SELECT SUM(amount) AS total FROM sales"}\n')
            query_result = json.loads(client.recv(4096))
        finally:
            client.close()
        assert query_result["ok"]
        assert _decode_json(tools._load_result_record(query_result["result_id"])["rows"])[0]["total"] == 176

        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            client.connect(str(tools.workspace / ".rpc.sock"))
            client.sendall(
                b'{"action":"save_result","value":{"columns":["value"],"rows":[[176]]}}\n'
            )
            saved = json.loads(client.recv(4096))
        finally:
            client.close()
        assert saved["ok"]
        assert tools._load_result_record(saved["result_id"])["kind"] == "table"
        assert not errors
    finally:
        stop_event.set()
        server.close()
        try:
            (tools.workspace / ".rpc.sock").unlink()
        except FileNotFoundError:
            pass
        db.close()


def test_sql_rejects_writes_other_tables_and_file_scans(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        for sql in (
            "DELETE FROM sales",
            "SELECT * FROM other_business_table",
            "SELECT * FROM read_csv('/etc/passwd')",
            "COPY sales TO '/tmp/sales.csv'",
            "WITH RECURSIVE seq(i) AS (SELECT 1 UNION ALL SELECT i+1 FROM seq) SELECT * FROM seq",
        ):
            result = tools.call("execute_sql", {"sql": sql})
            assert not result["ok"], sql
            assert result["error"]["message"]
    finally:
        db.close()


def test_query_timeout_interrupts_active_cursor_and_keeps_connection_safe() -> None:
    conn = duckdb.connect(":memory:")
    try:
        conn.execute("CREATE TABLE nums AS SELECT range AS i FROM range(1000000)")
        timed_out = execute_sql_safely(
            conn,
            "SELECT SUM(a.i * b.i) FROM nums a CROSS JOIN nums b",
            timeout_seconds=0.05,
            allowed_tables={"nums"},
        )
        assert not timed_out.success
        assert "timeout" in (timed_out.error or "").lower()

        recovered = execute_sql_safely(
            conn,
            "SELECT 42",
            timeout_seconds=2,
            allowed_tables={"nums"},
        )
        assert recovered.success
        assert recovered.rows == [(42,)]
    finally:
        conn.close()


def test_cte_scope_and_native_external_access_enforcement(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        db.conn.execute("CREATE TABLE private(amount INTEGER)")
        db.conn.execute("INSERT INTO private VALUES (999)")
        denied = tools.call('execute_sql', {'sql':'WITH private AS (SELECT 1 AS amount) SELECT * FROM main.private'})
        assert not denied['ok']
        allowed = tools.call('execute_sql', {'sql':'WITH selected AS (SELECT * FROM main.sales) SELECT SUM(amount) AS total FROM selected'})
        assert allowed['ok'], allowed
        # Exercise DuckDB's runtime permission independently of the SQL validator.
        with pytest.raises(duckdb.Error):
            db.conn.execute("SELECT * FROM read_text('/etc/passwd')").fetchall()
    finally:
        db.close()


def test_result_ids_cannot_hide_duplicate_columns_or_submit_stale_code(tmp_path: Path) -> None:
    db, tools, submission = _tools(tmp_path)
    try:
        assert not tools.call('execute_sql', {'sql':'SELECT 1 AS x, 2 AS x'})['ok']
        tools.active_run_id = 'unit-run'
        result = tools._execute_sql('SELECT CAST(176.25 AS DECIMAL(10,2)) AS total')
        tools.successful_runs.add('unit-run')
        tools.active_run_id = None
        lines = tools.solver_path.read_text(encoding='utf-8').splitlines()
        line = lines.index('    return None') + 1
        tools.call('replace_code', {'start_line':line, 'end_line':line, 'replacement':'    return save_result(0)'})
        denied = tools.call('submit_answer', {'result_id':result['result_id'], 'answer_type':'number'})
        assert not denied['ok'] and not submission.getvalue()
    finally:
        db.close()


def test_response_budget_accounts_for_json_escaping(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        for response in (tools._ok({'value':'\x00'*20000}), tools._error('\x00'*20000)):
            assert response['truncated']
            assert len(json.dumps(response,ensure_ascii=False).encode()) <= 16*1024
    finally:
        db.close()


def test_relevance_review_rejects_before_submission_and_allows_repair(tmp_path: Path) -> None:
    from src.answer_relevance import AnswerRelevanceJudge
    class Engine:
        def __init__(self):
            self.calls = 0
        def generate_structured_batch(self, *args, **kwargs):
            self.calls += 1
            return [json.dumps({'verdict':'misaligned' if self.calls == 1 else 'aligned',
                                'reason':'Cấp độ thông tin chưa phù hợp.' if self.calls == 1 else 'Phù hợp yêu cầu.'})]
    db, tools, submission = _tools(tmp_path)
    try:
        engine = Engine()
        tools.relevance_judge = AnswerRelevanceJudge(engine)
        tools.active_run_id = 'judge-unit-run'
        tools.successful_runs.add('judge-unit-run')
        first = tools._store_python_result(176)
        rejected = tools.call('submit_answer', {'result_id':first,'answer_type':'number'})
        assert not rejected['ok'] and rejected['error']['type'] == 'AnswerRelevanceMismatch'
        assert not submission.getvalue() and tools.completed_answer is None
        assert not tools.call('submit_answer', {'result_id':first,'answer_type':'number'})['ok']
        assert engine.calls == 1
        revised = tools._store_python_result(177)
        accepted = tools.call('submit_answer', {'result_id':revised,'answer_type':'number'})
        assert accepted['ok'] and tools.completed_answer['answer'] == 177
        assert len(submission.getvalue().splitlines()) == 1
        assert engine.calls == 2
    finally:
        db.close()


def test_uncertain_relevance_is_a_visible_warning_not_a_wrong_answer(tmp_path: Path) -> None:
    from src.answer_relevance import AnswerRelevanceJudge
    class Engine:
        def generate_structured_batch(self,*args,**kwargs):
            return [json.dumps({'verdict':'uncertain','reason':'Chưa xác định được ý nghĩa nhãn.'})]
    db, tools, submission = _tools(tmp_path)
    try:
        tools.relevance_judge = AnswerRelevanceJudge(Engine())
        tools.active_run_id = 'judge-unit-run'
        tools.successful_runs.add('judge-unit-run')
        result = tools._store_python_result(176)
        accepted = tools.call('submit_answer',{'result_id':result,'answer_type':'number'})
        assert accepted['ok'] and accepted['notice']
        assert accepted['data']['relevance_review']['verdict'] == 'uncertain'
        assert submission.getvalue()
    finally:
        db.close()


def test_documents_are_scoped_and_search_is_verbatim(tmp_path: Path) -> None:
    data_dir = tmp_path / "train"
    business_dir = data_dir / "data" / "biz_a"
    other_business = data_dir / "data" / "biz_b"
    business_dir.mkdir(parents=True)
    other_business.mkdir(parents=True)
    (data_dir / "rulebook.md").write_text("# Luật chung\nQuy định chung.", encoding="utf-8")
    (business_dir / "README.md").write_text("# Bối cảnh\n## Thanh toán\nNgày ghi nhận tiền.", encoding="utf-8")
    (other_business / "README.md").write_text("# Secret\nDữ liệu doanh nghiệp khác.", encoding="utf-8")

    documents = build_documents(data_dir, business_dir)
    assert {doc.title for doc in documents} == {"rulebook", "README"}
    assert all("biz_b" not in doc.source for doc in documents)

    db = _database()
    tools = CodeAgentTools(
        db,
        documents,
        {"id": "q_docs"},
        tmp_path / "question",
        io.StringIO(),
    )
    try:
        listed = tools.call("list_documents", {})
        assert len(listed["data"]) == 2
        doc = next(item for item in documents if item.title == "README")
        hit = tools.call("search_documents", {"query": "ngày ghi nhận", "limit": 5})
        match = next(item for item in hit["data"]["matches"] if item["document_id"] == doc.document_id)
        assert match["match_line"] == 3
        read = tools.call(
            "read_document",
            {"document_id": doc.document_id, "start_line": 2, "end_line": 3},
        )
        assert read["data"]["content"] == "## Thanh toán\nNgày ghi nhận tiền."
    finally:
        db.close()


@pytest.mark.parametrize("replacement", [
    "df = query('SELECT 1 AS value')\nreturn save_result(df.iloc[0, 0])",
    "    return (",
])
def test_invalid_body_edit_is_rejected_without_destroying_solver(tmp_path: Path, replacement: str) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        original = tools.solver_path.read_bytes()
        original_version = tools._version()
        region = tools.call('read_code', {'start_line':1, 'end_line':40})['data']['editable_region']
        rejected = tools.call('replace_code', {
            'start_line':region[0], 'end_line':region[1], 'replacement':replacement,
        })
        assert not rejected['ok']
        assert rejected['error']['type'] == 'SyntaxError'
        assert rejected['data']['applied'] is False
        assert rejected['data']['editable_region'] == region
        assert rejected['data']['version'] == original_version
        assert tools.solver_path.read_bytes() == original

        # Reusing the original range must work after a rejected edit.
        repaired = tools.call('replace_code', {
            'start_line':region[0], 'end_line':region[1],
            'replacement':"    df = query('SELECT 1 AS value')\n    return save_result(df.iloc[0, 0])",
        })
        assert repaired['ok'] and repaired['data']['applied']
        compile(tools.solver_path.read_text(encoding='utf-8'), 'solver.py', 'exec')
        assert tools._version() != original_version
    finally:
        db.close()


def test_whole_editable_region_accepts_body_and_protects_solver_scaffolding(tmp_path: Path) -> None:
    db, tools, _ = _tools(tmp_path)
    try:
        original = tools.solver_path.read_text(encoding='utf-8').splitlines()
        region = tools.call('read_code', {'start_line':1, 'end_line':40})['data']['editable_region']
        assert original[region[0] - 3] == 'def solve():'
        assert not tools.call('replace_code', {
            'start_line':region[0] - 2, 'end_line':region[0] - 2, 'replacement':'pass',
        })['ok']
        replacement = "    df = query('SELECT 1 AS value')\n    return save_result(df.iloc[0, 0])"
        edited = tools.call('replace_code', {
            'start_line':region[0], 'end_line':region[1], 'replacement':replacement,
        })
        assert edited['ok'] and edited['data']['applied']
        updated = tools.solver_path.read_text(encoding='utf-8').splitlines()
        new_region = edited['data']['editable_region']
        assert updated[:region[0] - 1] == original[:region[0] - 1]
        assert updated[new_region[1]:] == original[region[1]:]

        # Execute only this fixed fixture; encode values before storage as the RPC client does.
        namespace = {
            '__name__':'__main__',
            'query':lambda sql: db.conn.execute(sql).fetchdf(),
            'save_result':lambda value: tools._store_python_result(_encode_json(value)),
        }
        exec(compile('\n'.join(updated), 'solver.py', 'exec'), namespace)
        assert tools.latest_result_id is not None
        record = tools._load_result_record(tools.latest_result_id)
        assert _decode_json(record['value']) == 1
    finally:
        db.close()


def test_solver_edit_syntax_repair_and_structured_missing_data(tmp_path: Path) -> None:
    db, tools, submission = _tools(tmp_path)
    try:
        original = tools.solver_path.read_bytes()
        lines = tools.solver_path.read_text(encoding="utf-8").splitlines()
        solve_line = next(index for index, line in enumerate(lines, start=1) if line == "    return None")
        invalid = tools.call(
            "replace_code",
            {"start_line": solve_line, "end_line": solve_line, "replacement": "    return ("},
        )
        assert invalid["data"]["syntax_error"]["type"] == "SyntaxError"
        assert not invalid["ok"]
        assert invalid["data"]["applied"] is False
        assert tools.solver_path.read_bytes() == original

        repaired = tools.call(
            "replace_code",
            {"start_line": solve_line, "end_line": solve_line, "replacement": "    return save_result(42)"},
        )
        assert repaired["data"]["syntax_error"] is None
        assert repaired["data"]["applied"] is True
        assert not tools.call("replace_code", {"start_line": 1, "end_line": 1, "replacement": "pass"})["ok"]

        tools.active_run_id = 'unit-run'
        result_id = tools._store_python_result({"status": "unanswerable", "reason": "Không có cột cần thiết."})
        tools.successful_runs.add('unit-run')
        tools.active_run_id = None
        submitted = tools.call(
            "submit_answer",
            {"result_id": result_id, "answer_type": "unanswerable"},
        )
        assert submitted["ok"]
        record = json.loads(submission.getvalue())
        assert record == {
            "id": "q_fixture",
            "type": "unanswerable",
            "reason": "Không có cột cần thiết.",
        }
    finally:
        db.close()


def test_python_execution_requires_a_real_sandbox(tmp_path: Path) -> None:
    from src.code_sandbox import find_bwrap
    db, tools, _ = _tools(tmp_path)
    try:
        if platform.system() != "Linux" or not find_bwrap():
            result = tools.call("run_code", {})
            assert not result["ok"]
            assert result["error"]["type"] == "SandboxUnavailable"
            return

        check = subprocess.run(
            [find_bwrap(), "--unshare-all", "--ro-bind", "/", "/", "/bin/true"],
            capture_output=True,
            timeout=10,
        )
        if check.returncode:
            pytest.skip("bubblewrap namespaces are unavailable in this environment")

        region = tools.call('read_code', {'start_line':1, 'end_line':40})['data']['editable_region']
        edited = tools.call(
            "replace_code",
            {
                "start_line": region[0],
                "end_line": region[1],
                "replacement": "    df = query('SELECT SUM(amount) FROM sales')\n    return save_result(df.iloc[0, 0])",
            },
        )
        assert edited['ok'], edited
        run = tools.call("run_code", {})
        assert run["ok"], run
        assert run["data"]["exit_status"] == 0, run
        result_id = next(item["result_id"] for item in run["data"]["artifacts"] if item["kind"] == "value")
        answer = tools.call("submit_answer", {"result_id": result_id, "answer_type": "number"})
        assert answer["ok"], answer
        assert answer["data"]["answer"]["answer"] == 176
    finally:
        db.close()


class _TwoActionEngine:
    def __init__(self) -> None:
        self.calls = 0

    def generate_structured_batch(self, batches: List[List[Dict[str, str]]], schema: Any, max_tokens: int) -> List[str]:
        if schema.__name__ == 'AnswerRelevanceVerdict':
            return [json.dumps({'verdict':'aligned','reason':'Đáp án thể hiện chỉ tiêu được hỏi.'})]
        self.calls += 1
        if self.calls == 1:
            action = {"tool": "run_code", "arguments": {}}
        else:
            last_result = json.loads(batches[0][-1]["content"].split("Kết quả tool:\n", 1)[1].split("\nTiếp", 1)[0])
            action = {
                "tool": "submit_answer",
                "arguments": {
                    "result_id": last_result["data"]["result_id"],
                    "answer_type": "number",
                },
            }
        return [json.dumps(action)]


def test_agent_loop_submits_and_cleans_per_question_workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = _database()
    data_dir = tmp_path / "train"
    (data_dir / "data" / db.business_id).mkdir(parents=True)
    workspace_root = tmp_path / "agent-workspace"

    def make_workspace(prefix: str, dir: Optional[str] = None) -> str:
        workspace_root.mkdir(mode=0o700)
        return str(workspace_root)

    monkeypatch.setattr("src.code_agent.tempfile.mkdtemp", make_workspace)
    def simulated_solver(self):
        # Isolate agent-loop behavior from Linux process execution in this unit test.
        self.active_run_id = 'loop-unit-run'
        result = self._execute_sql("SELECT SUM(amount) AS total FROM sales")
        self.successful_runs.add(self.active_run_id)
        self.active_run_id = None
        return self._ok(result)
    monkeypatch.setattr(CodeAgentTools, '_run_code', simulated_solver)
    submission = io.StringIO()
    logs_dir = tmp_path / "logs"
    try:
        process_code_agent_questions(
            db,
            [{"id": "q_loop", "business_id": db.business_id, "question": "Tổng doanh thu?"}],
            _TwoActionEngine(),
            submission,
            logs_dir,
            data_dir,
            {"agent_max_calls": 3, "agent_timeout_seconds": 30},
        )
        assert json.loads(submission.getvalue()) == {
            "id": "q_loop",
            "type": "number",
            "answer": 176,
        }
        log = json.loads((logs_dir / "q_loop.json").read_text(encoding="utf-8"))
        assert log["status"] == "submitted"
        assert [call["tool"] for call in log["tool_calls"]] == ["run_code", "submit_answer"]
        assert log["solver_py"]
        assert log['answer_relevance_llm_calls'] == 1
        assert log['answer_relevance_reviews'][0]['verdict'] == 'aligned'
        assert not workspace_root.exists()
    finally:
        db.close()

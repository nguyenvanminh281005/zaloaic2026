from __future__ import annotations

import ast
import base64
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Type

import duckdb
import pandas as pd

from src.agent_contract import (
    SYSTEM_PROMPT_VI, StrictArgs, DescribeTableArgs, PreviewTableArgs, SearchValuesArgs, SearchDocumentsArgs, ReadDocumentArgs, ExecuteSqlArgs, ReadCodeArgs, ReplaceCodeArgs, SubmitAnswerArgs, InspectResultArgs, AgentToolName, AgentAction, ARGUMENT_MODELS, TOOL_DESCRIPTIONS, _encode_json, _decode_json
)
from src.result_contract import SubmissionFormatter
from src.answer_relevance import AnswerRelevanceJudge
from src.code_sandbox import find_bwrap
from src.answer import make_abstain
from src.executor import ExecutionResult, execute_sql_safely
from src.ingest import BusinessDatabase
from src.logging_utils import append_submission_line, write_question_log


AGENT_CODE_BEGIN = "# === AGENT LOGIC BEGIN ==="
AGENT_CODE_END = "# === AGENT LOGIC END ==="
MAX_PREVIEW_ROWS = 20
MAX_TOOL_RESPONSE_BYTES = 16 * 1024
MAX_AGENT_HISTORY_TURNS = 3
MAX_SQL_ROWS = 100_000
MAX_SQL_SECONDS = 12.0
MAX_DOC_BYTES = 2_000_000
MAX_DOC_LINES = 200
MAX_DOC_CHARS = 8_000
MAX_CODE_BYTES = 100_000
MAX_CODE_RESULT_BYTES = 16 * 1024 * 1024
MAX_CODE_OUTPUT_BYTES = 64_000
MAX_WORKSPACE_BYTES = 64 * 1024 * 1024
MAX_CODE_SECONDS = 30
MAX_CODE_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
MAX_AGENT_CALLS = 40
MAX_AGENT_SECONDS = 600
MAX_RPC_CALLS = 200
MAX_INITIAL_TABLES = 24
MAX_INITIAL_DOCUMENTS = 40


@dataclass(frozen=True)
class AgentDocument:
    document_id: str
    kind: str
    title: str
    content: str
    source: str

    @property
    def size_bytes(self) -> int:
        return len(self.content.encode("utf-8"))

    @property
    def headings(self) -> List[str]:
        return [line.lstrip("# ").strip() for line in self.content.splitlines() if line.startswith("#")]


def build_documents(data_dir: Path, business_dir: Path) -> List[AgentDocument]:
    """Load only split/business documentation; never expose arbitrary filesystem paths to tools."""
    candidates: List[tuple[Path, str]] = []
    for root in (data_dir, business_dir):
        if not root.is_dir():
            continue
        iterator = root.glob if root == data_dir else root.rglob
        candidates.extend(
            (path, "data_description")
            for path in sorted(iterator("*"))
            if path.is_file() and path.suffix.casefold() in {".md", ".txt"}
        )
    docs: List[AgentDocument] = []
    seen: set[Path] = set()
    for path, kind in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        allowed_root = data_dir if path.parent == data_dir else business_dir
        allowed_resolved = allowed_root.resolve()
        if resolved != allowed_resolved and allowed_resolved not in resolved.parents:
            continue
        seen.add(resolved)
        try:
            relative_to_business = path.relative_to(business_dir)
            source = f"data/{relative_to_business.as_posix()}"
        except ValueError:
            source = path.relative_to(data_dir).as_posix()
        if resolved.stat().st_size > MAX_DOC_BYTES:
            raise ValueError(f"Document exceeds the {MAX_DOC_BYTES}-byte limit: {source}")
        content = resolved.read_text(encoding="utf-8")
        if path.stem.casefold() == "rulebook":
            kind = "rulebook"
        elif path.stem.casefold() == "readme":
            kind = "readme"
        digest = hashlib.sha256(f"{kind}\0{source}".encode("utf-8")).hexdigest()[:16]
        docs.append(
            AgentDocument(
                document_id=f"doc_{digest}",
                kind=kind,
                title=path.stem,
                content=content,
                source=source,
            )
        )
    return docs


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _full_table_name(name: str) -> str:
    return 'main.' + (name if re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) else _quote_identifier(name))


def _write_json(path: Path, value: Any, max_bytes: int = MAX_WORKSPACE_BYTES) -> None:
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if len(encoded.encode("utf-8")) > max_bytes:
        raise ValueError(f"Result exceeds the {max_bytes}-byte artifact limit.")
    path.write_text(encoded, encoding="utf-8")


def _read_result(path: Path) -> Dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Stored result is not a JSON object.")
    return data


def _rows_as_records(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[Dict[str, Any]]:
    return [
        {name: _encode_json(value) for name, value in zip(columns, row)}
        for row in rows
    ]


def _scaffold(question: Dict[str, Any]) -> str:
    qid = json.dumps(str(question.get("id", "")), ensure_ascii=False)
    as_of_date = json.dumps(str(question.get("as_of_date") or ""), ensure_ascii=False)
    question_text = json.dumps(str(question.get("question", "")), ensure_ascii=False)
    return f'''# DataMate creates this file for one question. Helpers are injected by the protected runtime.
from pathlib import Path
import pandas as pd

QUESTION_ID = {qid}
AS_OF_DATE = {as_of_date}
QUESTION = {question_text}
QUESTION_PATH = Path("/tmp/question.json")
WORKSPACE_PATH = Path("/tmp")
OUTPUT_PATH = Path("/tmp/output")
DATABASE_INFO = "Protected in-memory DuckDB; use query(sql), load_result(result_id), save_result(value)."

# query(sql), load_result(result_id), save_result(value) are supplied by the runtime.
# query returns a full DataFrame; save_result returns a result_id.

def solve():
{AGENT_CODE_BEGIN}
    # Replace this implementation with reproducible SQL/Python for the question.
    return None
{AGENT_CODE_END}

if __name__ == "__main__":
    _result_id = solve()
    if _result_id is not None:
        print(f"saved_result_id={{_result_id}}")
'''


def _read_only_sandbox_command(workspace, rpc_socket, protected_paths=(), seconds=MAX_CODE_SECONDS):
    from src.code_sandbox import LIMITS_BOOTSTRAP, SYSCALL_FILTER, sandbox_command
    if rpc_socket.name != ".rpc.sock":
        raise RuntimeError("Unexpected internal RPC socket name.")
    bootstrap = LIMITS_BOOTSTRAP + _PYTHON_BOOTSTRAP.replace(
        "# INSTALL_SYSCALL_FILTER", SYSCALL_FILTER)
    return sandbox_command(workspace, bootstrap, seconds, protected_paths, MAX_WORKSPACE_BYTES)


_PYTHON_BOOTSTRAP = r'''
import datetime, decimal, json, os, socket, base64, shutil
from pathlib import Path
import pandas as pd

_RESULTS = Path("/tmp/results")
_SOCKET = os.environ["DATAMATE_RPC_SOCKET"]

def _decode(v):
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if isinstance(v, dict):
        t = v.get("__datamate_type__")
        if t == "decimal":
            return decimal.Decimal(v["value"])
        if t == "date": return datetime.date.fromisoformat(v["value"])
        if t == "time": return datetime.time.fromisoformat(v["value"])
        if t == "datetime":
            text = v["value"]
            try: return datetime.datetime.fromisoformat(text)
            except ValueError:
                try: return datetime.date.fromisoformat(text)
                except ValueError: return datetime.time.fromisoformat(text)
        return {k: _decode(x) for k, x in v.items()}
    return v

def _encode(v):
    if v is pd.NA or v is pd.NaT: return None
    if v is None or isinstance(v, (str, bool, int)):
        return v
    if isinstance(v, float):
        if not __import__("math").isfinite(v): raise ValueError("Non-finite value")
        return v
    if isinstance(v, decimal.Decimal):
        if not v.is_finite(): raise ValueError("Non-finite Decimal")
        return {"__datamate_type__":"decimal","value":str(v)}
    if isinstance(v, (datetime.datetime, datetime.date, datetime.time, pd.Timestamp)):
        t = "datetime" if isinstance(v, datetime.datetime) else "time" if isinstance(v, datetime.time) else "date"
        return {"__datamate_type__":t,"value":v.isoformat()}
    if isinstance(v, dict): return {str(k):_encode(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)): return [_encode(x) for x in v]
    if hasattr(v, "item"): return _encode(v.item())
    try:
        if pd.isna(v): return None
    except (TypeError, ValueError):
        pass
    raise ValueError("Unsupported result type: " + type(v).__name__)

def _load_raw(result_id):
    if not isinstance(result_id, str) or not __import__("re").fullmatch(r"[a-f0-9]{32}", result_id):
        raise ValueError("Invalid result_id")
    path = _RESULTS / (result_id + ".json")
    if not path.is_file(): raise ValueError("Unknown result_id: " + result_id)
    return json.loads(path.read_text(encoding="utf-8"))

def load_result(result_id):
    item = _load_raw(result_id)
    kind = item.get("kind")
    if kind == "sql" or kind == "table":
        rows = _decode(item["rows"])
        return pd.DataFrame(rows, columns=item["columns"])
    if kind == "value":
        return _decode(item["value"])
    raise ValueError("Unsupported stored result kind")

def _rpc(request):
    payload = (json.dumps(request, ensure_ascii=False, separators=(",",":")) + "\n").encode("utf-8")
    if len(payload) > 16*1024*1024:
        raise ValueError("RPC request exceeds 16 MiB")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.connect(_SOCKET)
        conn.sendall(payload)
        chunks = bytearray()
        while not chunks.endswith(b"\n"):
            part = conn.recv(65536)
            if not part: raise RuntimeError("SQL service closed the connection")
            chunks.extend(part)
            if len(chunks) > 16*1024*1024: raise RuntimeError("SQL service response too large")
    answer = json.loads(chunks.decode("utf-8"))
    if not answer.get("ok"): raise RuntimeError(answer.get("error", "DataMate RPC failed"))
    return answer

def query(sql):
    if not isinstance(sql, str): raise TypeError("sql must be a string")
    answer = _rpc({"action":"query", "sql":sql})
    return load_result(answer["result_id"])

def save_result(value):
    if isinstance(value, pd.DataFrame):
        columns = [str(x) for x in value.columns]
        rows = [[_encode(x) for x in row] for row in value.itertuples(index=False, name=None)]
        value = {"columns":columns,"rows":rows}
    elif isinstance(value, dict) and "columns" in value and "rows" in value:
        columns = [str(x) for x in value["columns"]]
        rows = [[_encode(x) for x in row] for row in value["rows"]]
        value = {"columns":columns,"rows":rows}
    else:
        value = _encode(value)
    return _rpc({"action":"save_result", "value":value})["result_id"]

__datamate_query = query
__datamate_load_result = load_result
__datamate_save_result = save_result
shutil.copytree("/previous_output", "/tmp/output", dirs_exist_ok=True)
Path("/tmp/output/.tmp").mkdir(exist_ok=True)
source = Path("/tmp/solver.py").read_text(encoding="utf-8")
namespace = {
    "__name__":"__main__",
    "__file__":"/tmp/solver.py",
    "query":query,
    "load_result":load_result,
    "save_result":save_result,
    "__datamate_query":query,
    "__datamate_load_result":load_result,
    "__datamate_save_result":save_result,
}
# INSTALL_SYSCALL_FILTER
try:
    exec(compile(source, "/tmp/solver.py", "exec"), namespace)
finally:
    # Export only regular artifacts through the validated RPC. The live writable
    # filesystem is a size-limited tmpfs, not an unbounded host directory.
    for _file in Path("/tmp/output").rglob("*"):
        if _file.is_symlink(): raise ValueError("Symlink artifacts cannot be persisted")
        if not _file.is_file() or ".tmp" in _file.relative_to("/tmp/output").parts: continue
        if _file.stat().st_size > 10*1024**2: raise ValueError("File artifact exceeds 10 MiB export limit")
        _rpc({"action":"persist_file", "path":_file.relative_to("/tmp/output").as_posix(),
              "content":base64.b64encode(_file.read_bytes()).decode("ascii")})
'''


class CodeAgentTools(SubmissionFormatter):
    def __init__(
        self,
        db: BusinessDatabase,
        documents: Sequence[AgentDocument],
        question: Dict[str, Any],
        workspace: Path,
        submission_fh: Any,
        sql_timeout: float = MAX_SQL_SECONDS,
        code_timeout: int = MAX_CODE_SECONDS,
        data_root: Optional[Path] = None,
        relevance_judge: Optional[AnswerRelevanceJudge] = None,
    ) -> None:
        self.db = db
        self.table_names = {_full_table_name(name): name for name in db.tables}
        self.documents = {doc.document_id: doc for doc in documents}
        self.question = question
        self.workspace = workspace
        self.submission_fh = submission_fh
        self.sql_timeout = sql_timeout
        self.code_timeout = code_timeout
        self.data_root = data_root.resolve() if data_root is not None else None
        self.relevance_judge = relevance_judge
        self.results_dir = workspace / "results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
        self.solver_path = workspace / "solver.py"
        (workspace / "output").mkdir(mode=0o700)
        (workspace / "output" / ".tmp").mkdir(mode=0o700)
        self.solver_path.write_text(_scaffold(question), encoding="utf-8")
        self.completed_answer: Optional[Dict[str, Any]] = None
        self.submitted_result_id: Optional[str] = None
        self.latest_result_id: Optional[str] = None
        self.active_run_id: Optional[str] = None
        self.successful_runs: set[str] = set()
        self.execution_trace: List[Dict[str, Any]] = []
        self.rpc_thread: Optional[threading.Thread] = None
        self.deadline: Optional[float] = None
        self.run_deadline: Optional[float] = None
        _write_json(workspace / "question.json", question)

    def _version(self) -> str:
        return hashlib.sha256(self.solver_path.read_bytes()).hexdigest()[:16]

    def _provenance(self) -> Dict[str, Any]:
        return {"run_id": self.active_run_id, "solver_version": self._version()}

    def _write_result(self, record: Dict[str, Any], max_bytes: int) -> str:
        size = sum(p.stat().st_size for p in self.results_dir.glob("*.json"))
        if size >= MAX_WORKSPACE_BYTES:
            raise ValueError("Question result storage budget exceeded.")
        record["provenance"] = self._provenance()
        path = self.results_dir / f"{record['result_id']}.json"
        _write_json(path, record, min(max_bytes, MAX_WORKSPACE_BYTES - size))
        self.latest_result_id = record["result_id"]
        return record["result_id"]

    def _ok(self, data: Any, truncated: bool = False, notice: Optional[str] = None) -> Dict[str, Any]:
        remaining = [MAX_TOOL_RESPONSE_BYTES - 2048]

        def bound(value: Any) -> tuple[Any, bool]:
            if isinstance(value, str):
                size = len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
                if size <= remaining[0]:
                    remaining[0] -= size
                    return value, False
                low, high = 0, len(value)
                while low < high:
                    mid = (low + high + 1) // 2
                    if len(json.dumps(value[:mid], ensure_ascii=False).encode("utf-8")) <= max(0, remaining[0] - 32):
                        low = mid
                    else:
                        high = mid - 1
                clipped = value[:low] + "…[truncated]"
                remaining[0] = 0
                return clipped, True
            if isinstance(value, list):
                remaining[0] -= 2
                items = []
                changed = False
                for item in value:
                    if remaining[0] <= 0:
                        changed = True
                        break
                    clipped, item_changed = bound(item)
                    remaining[0] -= 1
                    items.append(clipped)
                    changed = changed or item_changed
                return items, changed or len(items) != len(value)
            if isinstance(value, dict):
                remaining[0] -= 2
                result = {}
                changed = False
                for key, item in value.items():
                    if remaining[0] <= 0:
                        changed = True
                        break
                    remaining[0] -= min(len(json.dumps(str(key)).encode("utf-8")) + 2, max(0, remaining[0]))
                    clipped, item_changed = bound(item)
                    result[key] = clipped
                    changed = changed or item_changed
                return result, changed or len(result) != len(value)
            remaining[0] -= len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
            return value, False

        bounded_data, response_truncated = bound(data)
        truncated = truncated or response_truncated
        if response_truncated and isinstance(bounded_data, dict):
            bounded_data["truncated"] = True
        result: Dict[str, Any] = {"ok": True, "data": data, "truncated": truncated}
        result["data"] = bounded_data
        if notice:
            result["notice"] = notice
            if response_truncated:
                result["notice"] += " Tool response was capped; request a smaller range or limit to continue."
        elif response_truncated:
            result["notice"] = "Tool response was capped; request a smaller range or limit to continue."
        return result

    def _error(self, message: str, error_type: str = "ToolError") -> Dict[str, Any]:
        bounded = self._ok({"message":message})
        message = bounded["data"]["message"]
        truncated = bounded["truncated"]
        result: Dict[str, Any] = {
            "ok": False,
            "error": {"type": error_type, "message": message},
            "truncated": truncated,
        }
        if truncated:
            result["notice"] = "Error message was capped."
        return result

    def _check_table(self, table_name: str) -> Any:
        name = self.table_names.get(table_name, table_name)
        if name not in self.db.tables:
            raise ValueError(f"Unknown table '{table_name}'. Use the exact full name returned by list_tables().")
        return self.db.tables[name]

    def _table_sql(self, table_name: str) -> str:
        self._check_table(table_name)
        return '"main".' + _quote_identifier(self.table_names.get(table_name, table_name))

    def _new_result_id(self) -> str:
        return uuid.uuid4().hex

    def _store_sql_result(self, result: ExecutionResult) -> str:
        if len(set(result.columns)) != len(result.columns):
            raise ValueError("Duplicate result column names; add SQL aliases to preserve every cell.")
        result_id = self._new_result_id()
        record = {
            "kind": "sql",
            "result_id": result_id,
            "sql": result.sql,
            "columns": result.columns,
            "column_types": result.column_types,
            "row_count": len(result.rows),
            "rows": _rows_as_records(result.columns, result.rows),
            "elapsed_ms": round(result.elapsed_ms, 3),
        }
        return self._write_result(record, MAX_CODE_RESULT_BYTES)

    def _store_python_result(self, value: Any) -> str:
        if isinstance(value, dict) and "columns" in value and "rows" in value:
            columns = value["columns"]
            rows = value["rows"]
            if not isinstance(columns, list) or not all(isinstance(name, str) for name in columns):
                raise ValueError("Table artifact columns must be a list of strings.")
            if len(set(columns)) != len(columns):
                raise ValueError("Table result column names must be unique.")
            if not isinstance(rows, list) or any(
                not isinstance(row, list) or len(row) != len(columns) for row in rows
            ):
                raise ValueError("Table artifact rows must be lists matching the declared columns.")
            record = {
                "kind": "table",
                "result_id": self._new_result_id(),
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
            }
        else:
            record = {
                "kind": "value",
                "result_id": self._new_result_id(),
                "value": value,
            }
        return self._write_result(record, MAX_CODE_RESULT_BYTES)

    def _execute_sql(self, sql: str) -> Dict[str, Any]:
        deadlines = [d for d in (self.deadline, self.run_deadline) if d is not None]
        timeout = min(self.sql_timeout, max(0, min(deadlines) - time.perf_counter())) if deadlines else self.sql_timeout
        result = execute_sql_safely(
            self.db.conn,
            sql,
            timeout_seconds=timeout,
            max_rows=MAX_SQL_ROWS,
            allowed_tables=set(self.db.tables),
        )
        self.execution_trace.append({"event":"sql", "sql":sql, "run_id":self.active_run_id,
                                     "success":result.success, "error":result.error, "elapsed_ms":result.elapsed_ms})
        if not result.success:
            raise ValueError(result.error or "SQL execution failed without an error message.")
        result_id = self._store_sql_result(result)
        self.execution_trace[-1].update({"result_id":result_id, "columns":result.columns,
                                         "row_count":len(result.rows)})
        stored = _read_result(self.results_dir / f"{result_id}.json")
        count = stored["row_count"]
        preview = stored["rows"][:MAX_PREVIEW_ROWS]
        return {
            "result_id": result_id,
            "columns": [
                {"name": name, "type": result.column_types[index] if index < len(result.column_types) else "UNKNOWN"}
                for index, name in enumerate(result.columns)
            ],
            "row_count": count,
            "preview": preview,
            "truncated": count > len(preview),
            "elapsed_ms": round(result.elapsed_ms, 3),
        }

    def _list_tables(self) -> Dict[str, Any]:
        kinds = dict(self.db.conn.execute(
            "SELECT table_name, table_type FROM information_schema.tables WHERE table_schema='main' AND table_catalog=current_database()"
        ).fetchall())
        tables = [
            {
                "table_name": _full_table_name(name),
                "type": "view" if kinds.get(name) == "VIEW" else "table",
                "description": getattr(metadata, "description", None),
                "source_files": metadata.source_files,
                "row_count": metadata.row_count,
            }
            for name, metadata in sorted(self.db.tables.items())
        ]
        return self._ok(tables)

    def _describe_table(self, args: DescribeTableArgs) -> Dict[str, Any]:
        meta = self._check_table(args.table_name)
        try:
            described = self.db.conn.execute(
                f"DESCRIBE {self._table_sql(args.table_name)}"
            ).fetchall()
        except duckdb.Error as exc:
            raise ValueError(f"Could not describe table {args.table_name}: {exc}") from exc
        nullable: Dict[str, Optional[bool]] = {}
        for row in described:
            if len(row) > 2 and row[2] is not None:
                nullable[str(row[0])] = str(row[2]).upper() == "YES"
        declared_keys = {
            str(row[0]): (str(row[3]) if len(row) > 3 and row[3] else None)
            for row in described
        }
        columns = [
            {
                "name": name,
                "type": col_type,
                "nullable": nullable.get(name),
                "declared_key": declared_keys.get(name),
                "original_name": meta.column_mapping.get(name, name),
                "description": None,
            }
            for name, col_type in meta.column_types.items()
        ]
        constraints: List[Dict[str, Any]] = []
        try:
            rows = self.db.conn.execute(
                """
                SELECT constraint_type, constraint_name, constraint_column_names,
                       referenced_table, referenced_column_names
                FROM duckdb_constraints()
                WHERE schema_name = 'main' AND table_name = ?
                ORDER BY constraint_type, constraint_name
                """,
                [self.table_names.get(args.table_name, args.table_name)],
            ).fetchall()
            constraints = []
            for kind, name, constraint_columns, referenced_table, referenced_columns in rows:
                references = []
                if kind == "FOREIGN KEY" and referenced_table is not None:
                    references = [
                        {"table_name": _full_table_name(str(referenced_table)), "column_name": str(column)}
                        for column in (referenced_columns or [])
                    ]
                constraints.append(
                    {
                        "type": str(kind),
                        "name": str(name),
                        "columns": [str(column) for column in (constraint_columns or [])],
                        "references": references,
                    }
                )
        except duckdb.Error as exc:
            raise ValueError(f"Could not read declared constraints: {exc}") from exc
        return {
            "table_name": args.table_name,
            "columns": columns,
            "declared_constraints": constraints,
            "declared_relations": [
                constraint for constraint in constraints if constraint["type"] == "FOREIGN KEY"
            ],
            "metadata_note": "Chỉ trình bày khóa/quan hệ khai báo; không suy đoán khóa/quan hệ.",
        }

    def _preview_table(self, args: PreviewTableArgs) -> Dict[str, Any]:
        self._check_table(args.table_name)
        limit = min(args.limit, 100)
        result = execute_sql_safely(
            self.db.conn,
            f"SELECT * FROM {self._table_sql(args.table_name)} LIMIT {limit + 1}",
            timeout_seconds=self.sql_timeout,
            max_rows=limit + 1,
            allowed_tables=set(self.db.tables),
        )
        if not result.success:
            raise ValueError(result.error or "Table preview failed without an error message.")
        columns = result.columns
        rows = result.rows[:limit]
        return self._ok(
            {
                "table_name": args.table_name,
                "columns": columns,
                "rows": _rows_as_records(columns, rows),
                "row_count": len(rows),
                "limit": limit,
                "sample_warning": "Mẫu chỉ giúp hiểu dữ liệu, không đại diện cho phân bố hay phạm vi ngày.",
            },
            truncated=args.limit > 100 or len(result.rows) > limit,
            notice="Giới hạn preview tối đa là 100 dòng." if args.limit > 100 else None,
        )

    def _search_values(self, args: SearchValuesArgs) -> Dict[str, Any]:
        self._check_table(args.table_name)
        meta = self._check_table(args.table_name)
        if args.column_name not in meta.column_types:
            raise ValueError(f"Unknown column '{args.column_name}' in table '{args.table_name}'.")
        limit = min(args.limit, 100)
        table = self._table_sql(args.table_name)
        column = _quote_identifier(args.column_name)
        expression = f"CAST({column} AS VARCHAR)"
        sql = (
            f"SELECT {expression} AS value, COUNT(*) AS occurrences FROM {table} "
            f"WHERE {column} IS NOT NULL "
        )
        params: List[Any] = []
        if args.query:
            sql += "AND strpos(lower(" + expression + "), lower(?)) > 0 "
            params.append(args.query)
        sql += "GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT ?"
        params.append(limit + 1)
        result = execute_sql_safely(
            self.db.conn,
            sql,
            timeout_seconds=self.sql_timeout,
            max_rows=limit + 1,
            params=params,
            allowed_tables=set(self.db.tables),
        )
        if not result.success:
            raise ValueError(result.error or "Value search failed without an error message.")
        rows = result.rows
        truncated = len(rows) > limit
        rows = rows[:limit]
        return self._ok(
            {
                "table_name": args.table_name,
                "column_name": args.column_name,
                "query": args.query,
                "values": [{"value": str(value), "occurrences": int(count)} for value, count in rows],
            },
            truncated=truncated or args.limit > 100,
            notice="Đã giới hạn ở 100 giá trị." if args.limit > 100 else None,
        )

    def _list_documents(self) -> Dict[str, Any]:
        docs = [
            {
                "document_id": doc.document_id,
                "type": doc.kind,
                "title": doc.title,
                "size_bytes": doc.size_bytes,
                "headings": doc.headings,
            }
            for doc in self.documents.values()
        ]
        docs.sort(key=lambda doc: (doc["type"], doc["title"], doc["document_id"]))
        return self._ok(docs)

    def _search_documents(self, args: SearchDocumentsArgs) -> Dict[str, Any]:
        query = args.query.casefold()
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        hits: List[Dict[str, Any]] = []
        limit = min(args.limit, 50)
        for doc in self.documents.values():
            lines = doc.content.splitlines()
            for index, line in enumerate(lines):
                if query not in line.casefold():
                    continue
                if len(hits) >= limit:
                    return self._ok(
                        {
                            "matches": hits,
                            "no_match_caveat": "Không thấy đoạn khớp không có nghĩa tài liệu không chứa luật liên quan.",
                        },
                        truncated=True,
                        notice="Đã đạt giới hạn kết quả; có thể tăng limit hoặc đọc mục tài liệu.",
                    )
                start = max(0, index - 2)
                end = min(len(lines), index + 3)
                heading = next(
                    (lines[pos].lstrip("# ").strip() for pos in range(index, -1, -1) if lines[pos].startswith("#")),
                    None,
                )
                hits.append(
                    {
                        "document_id": doc.document_id,
                        "title": doc.title,
                        "heading": heading,
                        "start_line": start + 1,
                        "end_line": end,
                        "match_line": index + 1,
                        "excerpt": "\n".join(f"{line_no + 1}: {lines[line_no]}" for line_no in range(start, end)),
                    }
                )
        return self._ok(
            {
                "matches": hits,
                "no_match_caveat": "Không thấy đoạn khớp không có nghĩa tài liệu không chứa luật liên quan.",
            },
            truncated=False,
        )

    def _read_document(self, args: ReadDocumentArgs) -> Dict[str, Any]:
        doc = self.documents.get(args.document_id)
        if doc is None:
            raise ValueError(f"Unknown document_id '{args.document_id}'. Use list_documents().")
        if args.end_line < args.start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")
        lines = doc.content.splitlines()
        if args.start_line > len(lines):
            raise ValueError(f"start_line exceeds document length ({len(lines)} lines).")
        requested_end = min(args.end_line, args.start_line + MAX_DOC_LINES - 1, len(lines))
        selected: List[str] = []
        char_count = 0
        for line in lines[args.start_line - 1 : requested_end]:
            next_size = len(line.encode("utf-8")) + (1 if selected else 0)
            if char_count + next_size > MAX_DOC_CHARS:
                if not selected:
                    raise ValueError(
                        f"Document line {args.start_line} exceeds the {MAX_DOC_CHARS}-character read limit."
                    )
                break
            selected.append(line)
            char_count += next_size
        end = args.start_line + len(selected) - 1
        body = "\n".join(selected)
        truncated = end < args.end_line and end < len(lines)
        return self._ok(
            {
                "document_id": doc.document_id,
                "start_line": args.start_line,
                "end_line": end,
                "total_lines": len(lines),
                "content": body,
                "next_start_line": end + 1 if end < len(lines) else None,
                "truncated": truncated,
            },
            truncated=truncated,
            notice="Đọc tiếp từ next_start_line để lấy phần còn lại." if truncated else None,
        )

    def _read_code(self, args: ReadCodeArgs) -> Dict[str, Any]:
        if args.end_line < args.start_line:
            raise ValueError("end_line must be greater than or equal to start_line.")
        lines = self.solver_path.read_text(encoding="utf-8").splitlines()
        if args.start_line > len(lines):
            raise ValueError(f"start_line exceeds solver.py length ({len(lines)} lines).")
        requested_end = min(args.end_line, args.start_line + MAX_DOC_LINES - 1, len(lines))
        selected: List[str] = []
        char_count = 0
        for line in lines[args.start_line - 1 : requested_end]:
            next_size = len(line.encode("utf-8")) + (1 if selected else 0)
            if char_count + next_size > MAX_DOC_CHARS:
                if not selected:
                    raise ValueError(
                        f"solver.py line {args.start_line} exceeds the {MAX_DOC_CHARS}-character read limit."
                    )
                break
            selected.append(line)
            char_count += next_size
        end = args.start_line + len(selected) - 1
        return self._ok(
            {
                "start_line": args.start_line,
                "end_line": end,
                "total_lines": len(lines),
                "content": "\n".join(selected),
                "version": self._version(),
                "editable_region": [lines.index(AGENT_CODE_BEGIN) + 2, lines.index(AGENT_CODE_END)],
                "editing_guidance": "Only the solve() body is editable. Indent body statements by four spaces. "
                                    "Do not include def solve() or a call to solve(); those are protected outside the markers.",
                "truncated": end < args.end_line and end < len(lines),
                "next_start_line": end + 1 if end < len(lines) else None,
            },
            truncated=end < args.end_line and end < len(lines),
        )

    def _replace_code(self, args: ReplaceCodeArgs) -> Dict[str, Any]:
        replacement_bytes = len(args.replacement.encode("utf-8"))
        if replacement_bytes > MAX_CODE_BYTES:
            raise ValueError(f"replacement exceeds the {MAX_CODE_BYTES}-byte limit.")
        lines = self.solver_path.read_text(encoding="utf-8").splitlines()
        begin = lines.index(AGENT_CODE_BEGIN) + 1
        end = lines.index(AGENT_CODE_END)
        if args.start_line > args.end_line or args.start_line < begin + 1 or args.end_line > end:
            raise ValueError(
                f"Editable solver.py lines are {begin + 1}..{end}; replacement may not cross system helper markers."
            )
        replacement_lines = args.replacement.splitlines()
        if any(marker in replacement_lines for marker in (AGENT_CODE_BEGIN, AGENT_CODE_END)):
            raise ValueError("Keep the existing editable-region markers outside replacement text.")
        updated = lines[: args.start_line - 1] + replacement_lines + lines[args.end_line :]
        source = "\n".join(updated) + "\n"
        if len(source.encode("utf-8")) > MAX_CODE_BYTES * 2:
            raise ValueError("solver.py exceeds the maximum size.")
        syntax_error: Optional[Dict[str, Any]] = None
        try:
            compile(source, "solver.py", "exec")
        except SyntaxError as exc:
            syntax_error = {
                "type": "SyntaxError",
                "message": exc.msg,
                "line": exc.lineno,
                "offset": exc.offset,
            }
            response = self._ok({
                "applied": False,
                "version": self._version(),
                "total_lines": len(lines),
                "editable_region": [begin + 1, end],
                "syntax_error": syntax_error,
                "candidate_context": [
                    {"line": index + 1, "text": updated[index]}
                    for index in range(max(0, (exc.lineno or 1) - 3),
                                       min(len(updated), (exc.lineno or 1) + 2))
                ],
                "repair_guidance": (
                    "Edit rejected; solver.py and its line numbers are unchanged. "
                    "read_code shows the saved source, not this rejected candidate. "
                    "Only the solve() body is editable. Indent body statements by four spaces; "
                    "keep def solve() and the caller outside the editable region. "
                    "Do not include a new def solve() or call solve() in replacement text. "
                    "Do not run_code until replace_code succeeds."
                ),
            })
            response["ok"] = False
            response["error"] = {
                "type": "SyntaxError",
                "message": f"Edit not applied: solver.py syntax error at line {exc.lineno}: {exc.msg}. "
                           "Read the unchanged solver and correct the replacement range/indentation.",
            }
            return response
        self.solver_path.write_text(source, encoding="utf-8")
        return self._ok(
            {
                "applied": True,
                "version": hashlib.sha256(source.encode("utf-8")).hexdigest()[:16],
                "total_lines": len(updated),
                "editable_region": [begin + 1, end + len(replacement_lines) - (args.end_line - args.start_line + 1)],
                "syntax_error": syntax_error,
            }
        )

    def _start_rpc_server(self, stop_event: threading.Event) -> tuple[socket.socket, List[Dict[str, Any]]]:
        socket_path = self.workspace / ".rpc.sock"
        try:
            socket_path.unlink()
        except FileNotFoundError:
            pass
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(socket_path))
        server.listen(4)
        server.settimeout(0.2)
        rpc_errors: List[Dict[str, Any]] = []

        def serve() -> None:
            calls = 0
            while not stop_event.is_set():
                try:
                    client, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    return
                with client:
                    client.settimeout(self.sql_timeout + 3)
                    try:
                        data = bytearray()
                        while not data.endswith(b"\n"):
                            part = client.recv(65536)
                            if not part:
                                raise ValueError("Incomplete SQL request.")
                            data.extend(part)
                            if len(data) > MAX_CODE_RESULT_BYTES:
                                raise ValueError(f"RPC request exceeds {MAX_CODE_RESULT_BYTES} bytes.")
                        request = json.loads(data.decode("utf-8"))
                        calls += 1
                        if calls > MAX_RPC_CALLS:
                            stop_event.set()
                            raise ValueError(f"run_code exceeded its {MAX_RPC_CALLS}-request RPC budget.")
                        action = request.get("action")
                        if action == "query":
                            sql = request.get("sql")
                            if not isinstance(sql, str):
                                raise ValueError("SQL request requires a string field 'sql'.")
                            result = self._execute_sql(sql)
                            response = {"ok": True, **{k:v for k,v in result.items() if k != "preview"}}
                        elif action == "save_result":
                            result_id = self._store_python_result(request.get("value"))
                            self.execution_trace.append({"event":"save_result", "run_id":self.active_run_id,
                                                         "result_id":result_id})
                            response = {"ok": True, "result_id": result_id}
                        elif action == "persist_file":
                            root = (self.workspace / "output").resolve()
                            relative = request.get("path")
                            if not isinstance(relative, str) or not relative or "\\" in relative:
                                raise ValueError("Invalid output artifact path")
                            path = (root / relative).resolve()
                            if root not in path.parents:
                                raise ValueError("Artifact path must stay inside question output")
                            contents = base64.b64decode(request["content"], validate=True)
                            total = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
                            previous = path.stat().st_size if path.is_file() else 0
                            if total - previous + len(contents) > MAX_WORKSPACE_BYTES:
                                raise ValueError("Persisted output storage budget exceeded")
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(contents)
                            response = {"ok":True, "path":relative, "size_bytes":len(contents)}
                        else:
                            raise ValueError(f"Unsupported RPC action: {action!r}.")
                    except (ValueError, TypeError, KeyError, json.JSONDecodeError, duckdb.Error, OSError) as exc:
                        rpc_errors.append({"type": type(exc).__name__, "message": str(exc)})
                        response = {"ok": False, "error": str(exc)}
                    payload = (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
                    try:
                        client.sendall(payload)
                    except OSError as exc:
                        rpc_errors.append({"type": type(exc).__name__, "message": str(exc)})

        self.rpc_thread = threading.Thread(target=serve, name="datamate-sql-rpc", daemon=True)
        self.rpc_thread.start()
        return server, rpc_errors

    def _run_code(self) -> Dict[str, Any]:
        try:
            ast.parse(self.solver_path.read_text(encoding="utf-8"), filename="solver.py")
        except SyntaxError as exc:
            return self._error(f"solver.py syntax error at line {exc.lineno}: {exc.msg}", "SyntaxError")
        if platform.system() != "Linux" or not find_bwrap():
            return self._error(
                "Secure code execution is unavailable: Linux bubblewrap (bwrap) is required. No unsandboxed fallback was run.",
                "SandboxUnavailable",
            )
        self.active_run_id = uuid.uuid4().hex
        self.latest_result_id = None
        before_results = {p.stem for p in self.results_dir.glob("*.json")}
        seconds = min(self.code_timeout, max(0.01, self.deadline - time.perf_counter())) if self.deadline else self.code_timeout
        self.run_deadline = time.perf_counter() + seconds
        stop_event = threading.Event()
        server: Optional[socket.socket] = None
        try:
            server, rpc_errors = self._start_rpc_server(stop_event)
            protected_paths = [self.data_root] if self.data_root is not None else []
            command = _read_only_sandbox_command(
                self.workspace,
                self.workspace / ".rpc.sock",
                protected_paths,
                seconds=math.ceil(seconds),
            )
        except (OSError, RuntimeError) as exc:
            stop_event.set()
            if server is not None:
                server.close()
            self.active_run_id = None
            self.run_deadline = None
            return self._error(str(exc), "SandboxSetupError")

        started = time.perf_counter()
        process: Optional[subprocess.Popen[bytes]] = None
        captured: Dict[str, bytearray] = {"stdout": bytearray(), "stderr": bytearray()}

        def drain(stream: Any, name: str) -> None:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    return
                if len(captured[name]) < MAX_CODE_OUTPUT_BYTES:
                    captured[name].extend(chunk[: MAX_CODE_OUTPUT_BYTES - len(captured[name])])

        try:
            process = subprocess.Popen(
                command,
                cwd=self.workspace,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env={},
                start_new_session=True,
            )
            readers = [
                threading.Thread(target=drain, args=(process.stdout, "stdout"), daemon=True),
                threading.Thread(target=drain, args=(process.stderr, "stderr"), daemon=True),
            ]
            for reader in readers:
                reader.start()
            exceeded_disk = False
            deadline = self.run_deadline
            while process.poll() is None:
                if time.perf_counter() >= deadline:
                    os.killpg(process.pid, 9)
                    break
                disk_bytes = sum(
                    path.stat().st_size for path in self.workspace.rglob("*") if path.is_file()
                )
                if disk_bytes > MAX_WORKSPACE_BYTES:
                    exceeded_disk = True
                    os.killpg(process.pid, 9)
                    break
                time.sleep(0.1)
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, 9)
                process.wait(timeout=2)
            for reader in readers:
                reader.join(timeout=1)
            elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
            stop_event.set()
            server.close()
            if self.rpc_thread is not None:
                self.rpc_thread.join(timeout=seconds + 1)
            try:
                (self.workspace / ".rpc.sock").unlink()
            except FileNotFoundError:
                pass

            artifacts = []
            for path in sorted(self.results_dir.glob("*.json")):
                if path.stem in before_results:
                    continue
                try:
                    result = _read_result(path)
                    artifacts.append(
                        {
                            "result_id": path.stem,
                            "kind": result.get("kind"),
                            "row_count": result.get("row_count"),
                            "columns": result.get("columns"),
                            "size_bytes": path.stat().st_size,
                        }
                    )
                except (OSError, json.JSONDecodeError, ValueError) as exc:
                    artifacts.append({"path": path.name, "error": str(exc)})
            output_root = self.workspace / "output"
            temp_root = output_root / ".tmp"
            output_files = [
                {
                    "path": path.relative_to(output_root).as_posix(),
                    "size_bytes": path.stat().st_size,
                }
                for path in sorted(output_root.rglob("*"))
                if path.is_file() and temp_root not in path.parents
            ]
            output_files_truncated = len(output_files) > 100
            output_files = output_files[:100]
            output_truncated = any(len(value) >= MAX_CODE_OUTPUT_BYTES for value in captured.values())
            error = None
            if exceeded_disk:
                error = f"Workspace exceeded {MAX_WORKSPACE_BYTES} bytes; process terminated."
            elif process.returncode == -9 and time.perf_counter() >= deadline:
                error = f"Process exceeded {self.code_timeout}s timeout and was terminated."
            if process.returncode != 0 and error is None:
                error = f"solver.py exited with status {process.returncode}; inspect stderr/traceback and repair the code."
            if process.returncode == 0 and error is None:
                self.successful_runs.add(self.active_run_id)
            response = self._ok(
                {
                    "exit_status": process.returncode,
                    "run_id": self.active_run_id,
                    "solver_version": self._version(),
                    "latest_result_id": self.latest_result_id,
                    "result_guidance": (
                        "No result was saved by this run. run_code does not copy exploratory SQL into solver.py. "
                        "Use read_code to see line numbers, then replace_code to implement solve() with "
                        "query(sql) and save_result(value). Run the edited solver and submit its result_id; "
                        "do not submit an execute_sql result_id."
                        if process.returncode == 0 and error is None and self.latest_result_id is None
                        else None
                    ),
                    "elapsed_ms": elapsed_ms,
                    "artifacts": artifacts,
                    "output_files": output_files,
                    "output_files_truncated": output_files_truncated,
                    "output_truncated": output_truncated,
                    "error": error,
                    "rpc_errors": rpc_errors,
                    "sandbox": "bubblewrap allowlisted runtime mounts; network isolated; output tmpfs quota; seccomp; CPU/RAM limits",
                    "stderr": captured["stderr"].decode("utf-8", errors="replace"),
                    "traceback": captured["stderr"].decode("utf-8", errors="replace") if process.returncode else None,
                    "stdout": captured["stdout"].decode("utf-8", errors="replace"),
                }
            )
            if error:
                response["ok"] = False
                response["error"] = {"type":"CodeExecutionError", "message":error}
            return response
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            stop_event.set()
            if server is not None:
                server.close()
            if process and process.poll() is None:
                os.killpg(process.pid, 9)
                process.wait()
            return self._error(f"Could not run solver.py in the sandbox: {exc}", type(exc).__name__)
        finally:
            stop_event.set()
            if server is not None:
                server.close()
            if self.rpc_thread is not None:
                self.rpc_thread.join(timeout=max(0, self.run_deadline - time.perf_counter()) + 1)
            self.active_run_id = None
            self.run_deadline = None

    def _load_result_record(self, result_id: str) -> Dict[str, Any]:
        if not re.fullmatch(r"[a-f0-9]{32}", result_id):
            raise ValueError("Invalid result_id.")
        path = self.results_dir / f"{result_id}.json"
        if not path.is_file():
            raise ValueError(f"Unknown result_id '{result_id}'. Run SQL/code and use its returned id.")
        return _read_result(path)

    def _submit_answer(self, args: SubmitAnswerArgs) -> Dict[str, Any]:
        if self.completed_answer is not None:
            raise ValueError("This question has already been submitted.")
        result = self._load_result_record(args.result_id)
        origin = result.get("provenance", {})
        if origin.get("run_id") not in self.successful_runs or origin.get("solver_version") != self._version():
            raise ValueError(
                "Submit a result from a successful run_code of the current solver.py. "
                "Use read_code for line numbers and replace_code to implement solve() using query(sql) "
                "and save_result(value), then run_code and submit that run's result_id. "
                "run_code does not copy execute_sql queries into solver.py. "
                "Repeating execute_sql or running the unchanged return None solver cannot fix this error."
            )
        prediction = self._answer_from_result(result, args.answer_type)
        review = None
        if self.relevance_judge is not None:
            if self.deadline and time.perf_counter() >= self.deadline:
                return self._error("Hết thời gian trước lượt judge; chưa ghi đáp án.", "AnswerJudgeTimeout")
            logic = self.solver_path.read_text(encoding="utf-8").split(AGENT_CODE_BEGIN,1)[-1].split(AGENT_CODE_END,1)[0]
            run_sql = [item['sql'] for item in self.execution_trace
                       if item.get('event') == 'sql' and item.get('run_id') == origin.get('run_id')]
            judge_prediction = dict(prediction)
            if prediction['type'] == 'abstain':
                judge_prediction['reason'] = _decode_json(result.get('value',{})).get('reason')
            review = self.relevance_judge.review(self.question, judge_prediction, {
                "result_columns":result.get('columns', []),
                "solver_logic":logic,
                "source_context":json.dumps({"sql":run_sql, "schema":{
                    _full_table_name(name):meta.column_mapping for name,meta in self.db.tables.items()
                }},ensure_ascii=False),
            })
            if self.deadline and time.perf_counter() >= self.deadline:
                return self._error("Hết thời gian trong lượt judge; chưa ghi đáp án.", "AnswerJudgeTimeout")
            if review['verdict'] == 'misaligned':
                return self._error("Đáp án đang lệch yêu cầu câu hỏi: " + review['reason'] +
                                   " Sửa cách chọn kết quả hoặc solver.py rồi chạy và submit lại; judge không kết luận số liệu sai.",
                                   "AnswerRelevanceMismatch")
        append_submission_line(self.submission_fh, prediction)
        self.completed_answer = prediction
        self.submitted_result_id = args.result_id
        data = {"submitted": True, "answer": prediction, "result_id": args.result_id}
        if review is not None:
            data['relevance_review'] = {k:review[k] for k in ('verdict','reason')}
        return self._ok(data, notice="Judge chưa đủ thông tin để kết luận mức phù hợp; không phát hiện lệch yêu cầu rõ ràng." if review and review['verdict']=='uncertain' else None)

    def _inspect_result(self, args: InspectResultArgs) -> Dict[str, Any]:
        record = self._load_result_record(args.result_id)
        data = {k:v for k,v in record.items() if k not in ("rows", "value")}
        if "rows" in record:
            end = args.offset + min(args.limit, 100)
            data["preview"] = record["rows"][args.offset:end]
            data["next_offset"] = end if end < len(record["rows"]) else None
        elif isinstance(record.get("value"), list):
            end = args.offset + min(args.limit, 100)
            data["preview"] = record["value"][args.offset:end]
            data["value_count"] = len(record["value"])
            data["next_offset"] = end if end < len(record["value"]) else None
        else:
            data["value"] = record.get("value")
        return self._ok(data, truncated=bool(data.get("next_offset")))

    def call(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        argument_model = ARGUMENT_MODELS.get(tool_name)
        if argument_model is None:
            return self._error(f"Tool '{tool_name}' is not implemented.", "UnknownTool")
        try:
            parsed = argument_model.model_validate(arguments)
        except Exception as exc:
            return self._error(f"Invalid arguments for {tool_name}: {exc}", "ArgumentValidationError")
        try:
            if tool_name == "list_tables":
                return self._list_tables()
            if tool_name == "describe_table":
                if isinstance(parsed, DescribeTableArgs):
                    return self._ok(self._describe_table(parsed))
            if tool_name == "preview_table":
                if isinstance(parsed, PreviewTableArgs):
                    return self._preview_table(parsed)
            if tool_name == "search_values":
                if isinstance(parsed, SearchValuesArgs):
                    return self._search_values(parsed)
            if tool_name == "list_documents":
                return self._list_documents()
            if tool_name == "search_documents":
                if isinstance(parsed, SearchDocumentsArgs):
                    return self._search_documents(parsed)
            if tool_name == "read_document":
                if isinstance(parsed, ReadDocumentArgs):
                    return self._read_document(parsed)
            if tool_name == "execute_sql":
                if isinstance(parsed, ExecuteSqlArgs):
                    data = self._execute_sql(parsed.sql)
                    return self._ok(data, truncated=data["truncated"],
                                    notice="Preview giới hạn; kết quả đầy đủ đã lưu theo result_id." if data["truncated"] else None)
            if tool_name == "read_code":
                if isinstance(parsed, ReadCodeArgs):
                    return self._read_code(parsed)
            if tool_name == "replace_code":
                if isinstance(parsed, ReplaceCodeArgs):
                    return self._replace_code(parsed)
            if tool_name == "run_code":
                return self._run_code()
            if tool_name == "submit_answer":
                if isinstance(parsed, SubmitAnswerArgs):
                    return self._submit_answer(parsed)
            if tool_name == "inspect_result" and isinstance(parsed, InspectResultArgs):
                return self._inspect_result(parsed)
            return self._error(f"Tool '{tool_name}' received an unexpected argument model.", "InternalToolError")
        except (ValueError, duckdb.Error, OSError, json.JSONDecodeError) as exc:
            return self._error(str(exc), type(exc).__name__)
        except Exception as exc:
            return self._error(f"Unexpected {type(exc).__name__}: {exc}", "InternalToolError")


def _initial_context(question: Dict[str, Any], db: BusinessDatabase, docs: Sequence[AgentDocument]) -> str:
    all_tables = [
        {
            "table_name": _full_table_name(name),
            "type": "table",
            "columns": list(meta.column_types)[:12],
            "source": meta.source_files[:1],
        }
        for name, meta in sorted(db.tables.items())
    ]
    all_documents = [
        {"document_id": doc.document_id, "type": doc.kind, "title": doc.title, "headings": doc.headings[:4]}
        for doc in docs
    ]
    tables = all_tables[:MAX_INITIAL_TABLES]
    document_list = all_documents[:MAX_INITIAL_DOCUMENTS]
    omitted = (
        f"Prompt chỉ giữ tối đa {MAX_INITIAL_TABLES} bảng, 12 cột/1 nguồn mỗi bảng, "
        f"{MAX_INITIAL_DOCUMENTS} tài liệu và 4 đề mục mỗi tài liệu; "
        "dùng list_tables/describe_table/list_documents để xem đầy đủ."
    )
    return (
        "### Câu hỏi\n"
        f"QUESTION_ID: {question.get('id', '')}\n"
        f"{json.dumps(question.get('question', ''), ensure_ascii=False)}\n"
        f"### Ngày hỏi (as_of_date)\n{question.get('as_of_date') or 'không có'}\n"
        "### Bảng được cấp (danh sách rút gọn; list_tables/describe_table có thể khám phá thêm)\n"
        f"{json.dumps(tables, ensure_ascii=False)}\n"
        "### Tài liệu\n"
        f"{json.dumps(document_list, ensure_ascii=False)}\n"
        f"{omitted}\n"
        f"### Tool\n{TOOL_DESCRIPTIONS}\n"
        "Danh sách trên chỉ rút gọn prompt, không thu hẹp quyền. Dùng list_tables để xem mọi bảng được cấp."
    )


def _compact_conversation(
    messages: List[Dict[str, str]],
    call_records: Sequence[Dict[str, Any]],
) -> List[Dict[str, str]]:
    keep = MAX_AGENT_HISTORY_TURNS * 2
    if len(messages) <= 2 + keep:
        return messages

    summaries: List[Dict[str, Any]] = []
    for record in call_records[:-MAX_AGENT_HISTORY_TURNS]:
        result = record.get("result") or {}
        data = result.get("data") if isinstance(result, dict) else None
        summary: Dict[str, Any] = {
            "call": record.get("call"),
            "tool": record.get("tool"),
            "arguments": {k:v for k,v in (record.get("arguments") or {}).items() if k != "replacement"},
            "error": record.get("error") or (result.get("error") if isinstance(result, dict) else None),
        }
        if isinstance(data, dict):
            for key in ("result_id", "row_count", "columns", "version", "syntax_error", "answer"):
                if key in data:
                    summary[key] = data[key]
            if "matches" in data:
                summary["matches"] = [
                    {key: item.get(key) for key in ("document_id", "heading", "match_line")}
                    for item in data["matches"]
                    if isinstance(item, dict)
                ]
            if "artifacts" in data:
                summary["artifacts"] = [
                    {key: item.get(key) for key in ("result_id", "kind", "row_count", "columns")}
                    for item in data["artifacts"]
                    if isinstance(item, dict)
                ]
            if record.get("tool") in ("read_document", "describe_table", "search_values"):
                # Preserve bounded verbatim evidence, not an invented LLM summary.
                summary["evidence"] = data
        summaries.append(summary)

    retained = []
    size = 0
    for item in reversed(summaries):
        encoded = json.dumps(item, ensure_ascii=False, default=str)
        if size + len(encoded) <= 12_000:
            retained.append(item)
            size += len(encoded)
    summary_text = json.dumps(list(reversed(retained)), ensure_ascii=False, default=str)
    condensed = {
        "role": "user",
        "content": (
            "Tóm tắt các lượt tool cũ (có thể đọc lại tài liệu hoặc solver.py khi cần):\n"
            + summary_text + "\nLượt cũ có thể đã bỏ khỏi ngữ cảnh; code và artifact vẫn còn trong workspace."
        ),
    }
    return messages[:2] + [condensed] + messages[-keep:]


def process_code_agent_questions(
    db: BusinessDatabase,
    questions: Sequence[Dict[str, Any]],
    llm_engine: Any,
    submission_fh: Any,
    logs_dir: Path,
    data_dir: Path,
    config: Optional[Dict[str, Any]] = None,
) -> None:
    """Run one tool-calling SQL/Python agent with a clean workspace for every question."""
    cfg = config or {}
    tool_budget = int(cfg.get("agent_max_calls", MAX_AGENT_CALLS))
    time_budget = float(cfg.get("agent_timeout_seconds", MAX_AGENT_SECONDS))
    sql_timeout = float(cfg.get("sql_timeout_seconds", MAX_SQL_SECONDS))
    code_timeout = int(cfg.get("code_timeout_seconds", MAX_CODE_SECONDS))
    output_tokens = int(cfg.get("agent_max_output_tokens", 4096))
    if (
        tool_budget < 1
        or not math.isfinite(time_budget)
        or time_budget <= 0
        or not math.isfinite(sql_timeout)
        or sql_timeout <= 0
        or code_timeout < 1
        or output_tokens < 256
    ):
        raise ValueError(
            "agent_max_calls, agent_timeout_seconds, sql_timeout_seconds, and code_timeout_seconds must be positive."
        )
    documents = build_documents(data_dir, data_dir / "data" / db.business_id)
    if platform.system() == "Linux":
        temp_parent = Path("/var/tmp")
        if not temp_parent.is_dir():
            raise RuntimeError("Linux code execution requires /var/tmp for an isolated question workspace.")
        base = Path(tempfile.mkdtemp(prefix="dm-", dir=str(temp_parent)))
    else:
        base = Path(tempfile.mkdtemp(prefix="dm-"))

    try:
        for question in questions:
            started = time.perf_counter()
            question_id = str(question["id"])
            workspace = base / uuid.uuid4().hex[:12]
            toolset: Optional[CodeAgentTools] = None
            system = SYSTEM_PROMPT_VI
            log: Dict[str, Any] = {
                "id": question_id,
                "business_id": db.business_id,
                "question": question.get("question"),
                "as_of_date": question.get("as_of_date"),
                "system_prompt": system,
                "agent_tools": TOOL_DESCRIPTIONS,
                "tool_mode": "code_agent",
                "tool_calls": [],
                "workspace": str(workspace),
                "status": "in_progress",
            }
            try:
                workspace.mkdir(mode=0o700)
                toolset = CodeAgentTools(
                    db=db,
                    documents=documents,
                    question=question,
                    workspace=workspace,
                    submission_fh=submission_fh,
                    sql_timeout=sql_timeout,
                    code_timeout=code_timeout,
                    data_root=data_dir,
                    relevance_judge=AnswerRelevanceJudge(llm_engine, int(cfg.get('answer_judge_max_calls',3)))
                        if cfg.get('answer_judge_enabled',True) else None,
                )
                toolset.deadline = started + time_budget
                messages = [
                    {"role": "system", "content": system},
                    {"role": "user", "content": _initial_context(question, db, documents)},
                ]
                error_streak = 0
                seen_error_states: Dict[str, int] = {}
                last_invalid_raw, invalid_streak = None, 0
                for call_index in range(1, tool_budget + 1):
                    if time.perf_counter() - started > time_budget:
                        log["status"] = "abstain_time_budget"
                        log["error"] = f"Agent exceeded {time_budget}s time budget."
                        break
                    call_record = {"call":call_index, "messages":[dict(m) for m in messages]}
                    raws = llm_engine.generate_structured_batch([messages], AgentAction, max_tokens=output_tokens)
                    raw = raws[0] if raws else None
                    call_record["raw_output"] = raw
                    budgets = getattr(llm_engine, "last_prompt_metadata", [])
                    if budgets and budgets[0].get("sent_messages"):
                        call_record["messages"] = budgets[0]["sent_messages"]
                    call_record["prompt_budget"] = [{k:v for k,v in b.items() if k != "sent_messages"} for b in budgets]
                    if time.perf_counter() >= toolset.deadline:
                        log["tool_calls"].append(call_record)
                        log["status"] = "abstain_time_budget"
                        log["error"] = "Question deadline reached during model generation; no further tool was executed."
                        break
                    if raw is None:
                        call_record["error"] = "Model returned no tool action."
                        log["tool_calls"].append(call_record)
                        log["status"] = "abstain_model_error"
                        break
                    try:
                        action = AgentAction.model_validate_json(raw)
                    except Exception as exc:
                        invalid_streak = invalid_streak + 1 if raw == last_invalid_raw else 1
                        last_invalid_raw = raw
                        call_record["error"] = f"Invalid tool action: {exc}"
                        log["tool_calls"].append(call_record)
                        messages.extend(
                            [
                                {"role": "assistant", "content": raw},
                                {"role": "user", "content": f"Tool action không hợp lệ: {exc}. Hãy trả JSON đúng schema."},
                            ]
                        )
                        messages = _compact_conversation(messages, log["tool_calls"])
                        if invalid_streak >= 4:
                            log["status"] = "abstain_repeated_error"
                            log["error"] = "Model repeatedly returned the same invalid action schema."
                            break
                        continue

                    last_invalid_raw, invalid_streak = None, 0
                    # Reading the same document or re-running repaired code is
                    # legitimate. Count failures for the same action + code version.
                    result = toolset.call(action.tool, action.arguments)
                    call_record["tool"] = action.tool
                    call_record["arguments"] = action.arguments
                    call_record["result"] = result
                    log["tool_calls"].append(call_record)
                    messages.extend(
                        [
                            {"role": "assistant", "content": raw},
                            {
                                "role": "user",
                                "content": "Kết quả tool:\n"
                                + json.dumps(result, ensure_ascii=False, default=str)
                                + "\nTiếp tục phân tích; chỉ submit_answer với result_id của run_code thành công "
                                "trên solver hiện tại. Nếu chưa có, đọc/sửa solver bằng read_code/replace_code "
                                "để tính và save_result, rồi chạy code.",
                            },
                        ]
                    )
                    messages = _compact_conversation(messages, log["tool_calls"])
                    if toolset.completed_answer is not None:
                        log["final_answer"] = toolset.completed_answer
                        log["status"] = "submitted"
                        break
                    if not result.get("ok"):
                        error = result.get("error", {})
                        error_signature = json.dumps(
                            {"tool":action.tool, "arguments":action.arguments,
                             "version":toolset._version(), "type":error.get("type"), "message":error.get("message")},
                            sort_keys=True,
                            ensure_ascii=False,
                        )
                        seen_error_states[error_signature] = seen_error_states.get(error_signature, 0) + 1
                        error_streak = seen_error_states[error_signature]
                    else:
                        error_streak = 0
                    if error_streak == 2:
                        messages.append({"role":"user", "content":"Cùng lỗi vừa lặp lại. Đọc traceback/schema hoặc đổi cách giải; đừng gửi lại nguyên thao tác lỗi."})
                    if error_streak >= 4:
                        log["status"] = "abstain_repeated_error"
                        log["error"] = "Agent repeated the same tool action or error; stopped to avoid an unproductive loop."
                        break
                else:
                    log["status"] = "abstain_tool_budget"
                    log["error"] = f"Agent reached {tool_budget} tool calls without a successful submission."
            except Exception as exc:
                log["status"] = "abstain_agent_error"
                log["error"] = f"{type(exc).__name__}: {exc}"

            try:
                if toolset is None or toolset.completed_answer is None:
                    prediction = make_abstain(question_id)
                    append_submission_line(submission_fh, prediction)
                    log["final_answer"] = prediction
                if toolset is not None:
                    log["solver_py"] = toolset.solver_path.read_text(encoding="utf-8")
                    log["execution_trace"] = toolset.execution_trace
                    log["solver_version"] = toolset._version()
                    artifact_dir = logs_dir / question_id / workspace.name
                    artifact_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(toolset.solver_path, artifact_dir / "solver.py")
                    shutil.copy2(workspace / "question.json", artifact_dir / "question.json")
                    for name in ("results", "output"):
                        shutil.copytree(workspace / name, artifact_dir / name, dirs_exist_ok=True)
                    log["artifact_directory"] = str(artifact_dir)
                    log["submitted_result_id"] = toolset.submitted_result_id
                    if toolset.relevance_judge is not None:
                        log["answer_relevance_reviews"] = toolset.relevance_judge.reviews
                        log["answer_relevance_llm_calls"] = toolset.relevance_judge.calls
                log["elapsed_sec"] = round(time.perf_counter() - started, 4)
                log["tool_call_count"] = len(log["tool_calls"])
                write_question_log(logs_dir, question_id, log)
            finally:
                shutil.rmtree(workspace, ignore_errors=True)
    finally:
        shutil.rmtree(base, ignore_errors=True)

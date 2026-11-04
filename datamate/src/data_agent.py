"""Structured tool loop using the existing model adapter, ingestion and submission writer."""
from __future__ import annotations

from decimal import Decimal
import json
import time
import csv
from typing import Literal

from pydantic import BaseModel, ConfigDict

from src.data_schema import SchemaValidator

from src.answer import make_abstain
from src.data_prompts import DataAgentTurn, build_agent_input, inference_system_prompt, unpack_turn
from src.data_guidance import with_reference_sources
from src.data_engine import DataEngine, ListResult, wire, require, DataError
from src.logging_utils import append_submission_line, write_question_log


class SubmissionIntent(BaseModel):
    """Presentation metadata, never a computation tool or a business definition."""
    model_config = ConfigDict(extra="forbid", strict=True)
    answer_type: Literal["number", "percent", "date", "boolean", "string", "list", "table"]


def submission_intents(questions, llm_engine):
    messages = [[{"role": "system", "content": "Choose only the requested output shape. Return JSON answer_type. number=numeric amount/count/quantity; percent=percentage on 0-100 scale; date=ISO date or month; boolean=yes/no; string=one name/text; list=ordered values; table=objects with multiple fields. This is presentation classification only: do not calculate, supply answers or invent business rules."},
                 {"role": "user", "content": str(q.get("question", ""))}] for q in questions]
    raws = llm_engine.generate_structured_batch(messages, SubmissionIntent, max_tokens=64)
    intents = []
    for index in range(len(questions)):
        try: intents.append(SubmissionIntent.model_validate_json(raws[index]).answer_type)
        except (ValueError, TypeError, IndexError): intents.append(None)
    return intents


def source_from_database(db, documents=(), timezone=None):
    """Snapshot only tables exposed by ingestion. Identifiers are backend quoted, never model SQL."""
    if timezone is not None:
        from zoneinfo import ZoneInfo
        ZoneInfo(timezone)
    tables = {}
    for name, metadata in db.tables.items():
        quoted = '"' + name.replace('"', '""') + '"'
        cursor = db.conn.execute(f'SELECT * FROM main.{quoted}')
        columns = [c[0] for c in cursor.description]
        schema = []
        for col, typ, *_ in cursor.description:
            typ = str(typ).upper()
            if typ == "BOOLEAN": data_type = "boolean"
            elif "INT" in typ: data_type = "integer"
            elif any(t in typ for t in ("DECIMAL", "DOUBLE", "FLOAT", "REAL")): data_type = "number"
            elif typ == "DATE": data_type = "date"
            elif "TIMESTAMP" in typ: data_type = "timestamp"
            elif typ in ("VARCHAR", "TEXT", "CHAR", "NULL"): data_type = "string" if typ != "NULL" else "null"
            else: raise DataError("SOURCE_TYPE_ERROR", f"Unsupported source type {typ}: {name}.{col}")
            schema.append({"name": col, "data_type": data_type, "source_type": typ,
                           "description": metadata.column_mapping.get(col, "")})
        rows = []
        for values in cursor.fetchall():
            row = {}
            for col, value in zip(columns, values):
                if isinstance(value, float):
                    import math
                    require(math.isfinite(value), f"Non-finite source value: {name}.{col}", code="SOURCE_TYPE_ERROR")
                    value = Decimal(str(value))
                row[col] = value
            rows.append(row)
        tables[name] = {"schema": schema, "rows": rows, "order": []}
    return {"readme": db.readme_text,
            "rulebook": "\n\n".join(d.content for d in documents if d.kind == "rulebook"),
            "documents": [{"title": d.title, "kind": d.kind, "content": d.content} for d in documents if d.kind != "rulebook"],
            "timezone": timezone, "tables": tables}


def calendar_source(data_dir):
    """Expose the supplied split calendar as data; never resolve question dates.

    CSV has no declared column types: retain raw strings, empty fields as NULL.
    The model can filter its labels and derive typed dates explicitly.
    """
    path = data_dir / "calendar.csv"
    if not path.is_file(): return None
    require(path.resolve().parent == data_dir.resolve(), "Calendar file escapes the supplied source scope", code="SOURCE_DENIED")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        require(names and len(set(names)) == len(names), "Calendar CSV requires unique column names", code="SOURCE_TYPE_ERROR")
        rows = []
        for row in reader:
            require(set(row) == set(names) and all(value is not None for value in row.values()), "Malformed calendar CSV record", code="SOURCE_TYPE_ERROR")
            rows.append({name: row[name] if row[name] != "" else None for name in names})
    return {"readme": "Supplied split calendar. CSV fields retain raw string types; empty fields are NULL. Use explicit date expressions to create date columns.",
            "rulebook": "", "timezone": None, "tables": {"calendar": {"schema": [{"name": name, "data_type": "string", "source_type": "CSV_TEXT"} for name in names], "rows": rows}}}


def run_data_agent(engine, llm_engine, max_calls=40, max_tokens=4096, timeout_seconds=600, *, preload_context=True):
    if not getattr(engine, "_reference_sources_attached", False):
        engine.sources = with_reference_sources(engine.sources)
        engine._reference_sources_attached = True
    engine.input_context = build_agent_input(engine, preload_context=preload_context, max_calls=max_calls, max_tokens=max_tokens, timeout_seconds=timeout_seconds)
    messages = [{"role": "system", "content": inference_system_prompt()},
                {"role": "user", "content": json.dumps(engine.input_context, ensure_ascii=False)}]
    log = []; started = time.monotonic()
    validator = SchemaValidator(DataAgentTurn.model_json_schema())
    failed_actions = set()
    for _ in range(max_calls):
        if time.monotonic() - started >= timeout_seconds: break
        # Retain source documentation, recent observations, and a compact manifest
        # of EVERY earlier ID. Never put full registry data in the model context.
        if len(messages) > 12:
            initial = messages[:2]
            history = messages[2:]
            retained = []
            for index in range(0, len(history), 2):
                pair = history[index:index+2]
                try:
                    turn = json.loads(pair[0]["content"])
                    action = turn.get("action", turn) if isinstance(turn, dict) else {}
                    if not isinstance(action, dict): action = {}
                except ValueError: action = {}
                if action.get("tool") == "inspect_source" or index >= len(history)-8:
                    retained.extend(pair)
            manifest = {rid: {"kind": "list", "schema": list(value.schema), "row_count": len(value.rows), "order": list(value.order), "operation": value.lineage["operation"]["tool"], "input_ids": value.lineage["input_ids"]}
                        if isinstance(value, ListResult) else {"kind": "scalar", "data_type": value.data_type, "value": wire(value.value), "input_ids": value.lineage["input_ids"]}
                        for rid, value in engine._registry.items()}
            notes = [entry["execution_note"] for entry in log if entry.get("execution_note")]
            model_messages = [*initial, {"role": "user", "content": json.dumps({"registry_manifest": manifest, "execution_trace": notes}, ensure_ascii=False)}, *retained]
        else: model_messages = messages
        raw = llm_engine.generate_structured_batch([model_messages], DataAgentTurn, max_tokens=max_tokens)[0]
        if raw is None: break
        note = None
        try:
            turn = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON number {x}")))
            engine._budget(turn)
            validator.validate(turn)
            action, note = unpack_turn(turn)
            signature = json.dumps(action, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if signature in failed_actions:
                observation = {"ok": False, "error": {"code": "REPEATED_FAILED_ACTION", "message": "This unchanged action already failed; correct its arguments or choose another step.", "path": "$.arguments", "details": {}}}
            else:
                observation = engine.call(action["tool"], action["arguments"])
                if not observation["ok"]: failed_actions.add(signature)
        except Exception as exc:
            observation = {"ok": False, "error": {"code": "ACTION_ERROR", "message": str(exc), "path": "$", "details": {}}}
            action = None
        log.append({"action": action, "execution_note": note, "observation": observation})
        messages.extend([{"role": "assistant", "content": raw}, {"role": "user", "content": json.dumps(observation, ensure_ascii=False)}])
        if engine.submission is not None: return engine.submission, log
    return make_abstain(str(engine.question["id"])), log


def process_data_agent_questions(db, questions, llm_engine, submission_fh, logs_dir, data_dir, config=None):
    # Reuse source document access restrictions from the current ingestion path.
    from src.code_agent import build_documents
    config = config or {}
    documents = build_documents(data_dir, data_dir / "data" / db.business_id)
    source = source_from_database(db, documents, config.get("source_timezones", {}).get(db.business_id))
    sources = {db.business_id: source}
    calendar = calendar_source(data_dir)
    if calendar is not None:
        require("split_calendar" not in sources, "Reserved source ID collision", code="SOURCE_DENIED")
        sources["split_calendar"] = calendar
    intents = submission_intents(questions, llm_engine)
    for index, (question, intent) in enumerate(zip(questions, intents), 1):
        started = time.monotonic()
        print(f"[DataAgent] {db.business_id} {index}/{len(questions)} {question['id']} started", flush=True)
        engine = DataEngine(sources, question, submission_type=intent)
        try:
            prediction, turns = run_data_agent(engine, llm_engine, int(config.get("agent_max_calls", 40)),
                                               int(config.get("agent_max_output_tokens", 4096)), float(config.get("agent_timeout_seconds", 600)),
                                               preload_context=bool(config.get("agent_preload_source_context", True)))
            error = None
        except Exception as exc:
            prediction, turns, error = make_abstain(str(question["id"])), [], repr(exc)
        append_submission_line(submission_fh, prediction)
        print(f"[DataAgent] {question['id']} type={prediction.get('type')} calls={len(turns)} elapsed={time.monotonic()-started:.1f}s", flush=True)
        write_question_log(logs_dir, str(question["id"]), {"id": question["id"], "tool_mode": "data_agent", "turns": turns,
            "input": getattr(engine, "input_context", None),
            "final_answer": prediction, "submission_type_hint": intent, "elapsed_sec": time.monotonic() - started, "error": error,
            "lineage": {rid: wire(value.lineage) for rid, value in engine._registry.items()}})

"""Inference instructions and backend-built inputs; never reads training labels."""
from __future__ import annotations

from copy import deepcopy
from datetime import date
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from src.data_contract import action_schema, obj, array, STRING, DESCRIPTIONS, SYSTEM_PROMPT


OUTPUT_CONTRACT = {
    "submission": "Existing SubmissionFormatter and append_submission_line; answer tool is the only finalization path.",
    "answered": {"shape": {"id": "question_id", "type": "submission type", "answer": "value"},
                 "mapping": {"number": "number, or percent when submission_type_hint=percent (0–100 scale)",
                             "string": "string, or date when hint=date or referenced cell is typed date", "boolean": "boolean", "list": "list", "table": "table"}},
    "unanswerable": {"id": "question_id", "type": "unanswerable", "reason": "nonempty reason"},
    "ambiguous": {"id": "question_id", "type": "abstain"},
    "format": "No unit/% text in numbers. Dates ISO YYYY-MM-DD or YYYY-MM. Tables {columns:[...],rows:[[...]]}. Preserve list cardinality/order; empty lists/tables and NULL cells allowed. Scalar NULL forbidden. Numeric precision at most 2 decimals; apply source-required rounding explicitly using derive. No hidden rounding or data truncation. Scalar references require scalar or 1 row × 1 column; list requires 1 column or 1 row.",
}




def inference_system_prompt():
    return "DATA_AGENT_STRUCTURED_V1\n" + SYSTEM_PROMPT + "\nSubmission contract (fixed):\n" + json.dumps(OUTPUT_CONTRACT, ensure_ascii=False, separators=(",", ":"))


class StrictInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class InputColumn(StrictInput):
    name: str
    data_type: Literal["null", "boolean", "integer", "number", "string", "date", "timestamp", "array"]
    source_type: str | None
    description: str | None


class InputTable(StrictInput):
    table_name: str
    columns: list[InputColumn]


class BusinessRule(StrictInput):
    kind: str
    text: str


class SourceContext(StrictInput):
    description: str | None
    table_schema: list[InputTable] | None = Field(alias="schema")
    readme: str | None
    business_rules: list[BusinessRule] | None
    timezone: str | None


class SourceInfo(StrictInput):
    source_id: str
    description: str


class RuntimeLimits(StrictInput):
    max_calls: int
    max_output_tokens: int
    timeout_seconds: float


class AgentInput(StrictInput):
    question_id: str
    question: str
    as_of_date: str | None
    source_id: str
    source_context: SourceContext
    available_sources: list[SourceInfo]
    reference_sources: dict[str, str]
    submission_type_hint: Literal["number", "percent", "date", "boolean", "string", "list", "table"] | None
    runtime_limits: RuntimeLimits


def build_agent_input(engine, *, source_id=None, preload_context=True, max_calls=40, max_tokens=4096, timeout_seconds=600):
    data_ids = [sid for sid, source in engine.sources.items() if source.get("kind") != "agent_reference"]
    source_id = source_id or (engine.question.get("business_id") if engine.question.get("business_id") in data_ids else next(iter(data_ids), None))
    if source_id not in data_ids: raise ValueError("A primary authorized data source is required")
    source = engine.sources[source_id]
    as_of = engine.question.get("as_of_date") or None
    if as_of is not None:
        if not isinstance(as_of, str) or date.fromisoformat(as_of).isoformat() != as_of:
            raise ValueError("as_of_date must be an ISO YYYY-MM-DD string or null")
    schema = [{"table_name": name, "columns": [{"name": c["name"], "data_type": c["data_type"], "source_type": c.get("source_type"), "description": c.get("description")} for c in table["schema"]]} for name, table in source["tables"].items()]
    payload = {
        "question_id": str(engine.question["id"]), "question": engine.question.get("question", ""), "as_of_date": as_of, "source_id": source_id,
        "source_context": {"description": source.get("description"), "schema": schema if preload_context else None,
                           "readme": (source.get("readme") or None) if preload_context else None,
                           "business_rules": [{"kind": "rulebook", "text": source["rulebook"]}] if preload_context and source.get("rulebook") else None,
                           "timezone": source.get("timezone")},
        "available_sources": [{"source_id": sid, "description": engine.sources[sid].get("description") or f"Authorized data source: {sid}"} for sid in data_ids],
        "reference_sources": {s["reference_key"]: sid for sid, s in engine.sources.items() if s.get("kind") == "agent_reference"},
        "submission_type_hint": engine.submission_type,
        "runtime_limits": {"max_calls": max_calls, "max_output_tokens": max_tokens, "timeout_seconds": float(timeout_seconds)},
    }
    return AgentInput.model_validate(payload).model_dump(by_alias=True)


class DataAgentTurn:
    """Backward-compatible action or action plus a short execution trace."""
    @classmethod
    def model_json_schema(cls, **kwargs):
        schema = deepcopy(action_schema())
        branches = schema.pop("oneOf")
        for branch in branches:
            branch["description"] = DESCRIPTIONS[branch["properties"]["tool"]["const"]]
        schema["$defs"]["tool_action"] = {"oneOf": branches}
        ref = {"$ref": "#/$defs/tool_action"}
        notes = obj(plan={**array(STRING), "maxItems": 4}, conventions={**array(STRING), "maxItems": 4})
        schema["oneOf"] = [ref, obj(execution_note=notes, action=ref)]
        schema["title"] = "DataAgentTurn"
        return schema


def unpack_turn(turn):
    return (turn["action"], turn["execution_note"]) if "action" in turn else (turn, None)

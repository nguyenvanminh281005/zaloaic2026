from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Union


def _is_finite_json(value: Any) -> bool:
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return True
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_finite_json(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _is_finite_json(v) for k, v in value.items())
    return False


def to_submission_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Coerce a prediction to the exact rulebook §9 line format (one format per type):
    - abstain:      {"id", "type": "abstain"}
    - unanswerable: {"id", "type": "unanswerable"} + "reason" only if it is a string (§7)
    - other types:  {"id", "type", "answer"}; a missing / non-JSON / NaN answer becomes abstain
    `alias` is only in reference answers and is never written.
    """
    qid = record["id"]
    rtype = record.get("type")
    if rtype == "unanswerable":
        out: Dict[str, Any] = {"id": qid, "type": "unanswerable"}
        reason = record.get("reason")
        if isinstance(reason, str) and reason.strip():
            out["reason"] = reason.strip()
        return out
    if rtype in ("number", "percent", "string", "date", "boolean", "list", "table"):
        answer = record.get("answer")
        if answer is not None and _is_finite_json(answer):
            return {"id": qid, "type": rtype, "answer": answer}
    return {"id": qid, "type": "abstain"}


def write_question_log(
    logs_dir: Union[str, Path],
    question_id: str,
    log_payload: Dict[str, Any],
) -> None:
    """Write a per-question diagnostic JSON log to /result/logs/<question_id>.json
    as required by 03_data.md and Rule 8.
    """
    ldir = Path(logs_dir)
    ldir.mkdir(parents=True, exist_ok=True)
    log_file = ldir / f"{question_id}.json"
    with log_file.open("w", encoding="utf-8") as f:
        json.dump(log_payload, f, ensure_ascii=False, indent=2, default=str)
        f.flush()


def append_submission_line(
    submission_file_handle: Any,
    record: Dict[str, Any],
) -> None:
    """Write a single JSONL prediction line and immediately flush + fsync
    so partial progress is always preserved under timeout (Rule 8.3).
    """
    line = json.dumps(to_submission_record(record), ensure_ascii=False, allow_nan=False)
    submission_file_handle.write(line + "\n")
    submission_file_handle.flush()
    try:
        os.fsync(submission_file_handle.fileno())
    except OSError:
        pass

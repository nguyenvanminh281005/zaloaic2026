from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Union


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
    line = json.dumps(record, ensure_ascii=False)
    submission_file_handle.write(line + "\n")
    submission_file_handle.flush()
    try:
        os.fsync(submission_file_handle.fileno())
    except OSError:
        pass

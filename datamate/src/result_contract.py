"""Submission shape/type validation. No SQL execution or model dependencies."""
from __future__ import annotations
import datetime as dt
import re
from decimal import Decimal
from typing import Any, Dict, List
import pandas as pd
from src.agent_contract import _decode_json
from src.answer import format_date, format_number, make_abstain, make_unanswerable

class SubmissionFormatter:
    def _answer_from_result(self, result: Dict[str, Any], answer_type: str) -> Dict[str, Any]:
        if result.get("kind") == "sql":
            columns = result.get("columns")
            rows = _decode_json(result.get("rows"))
            rows = [[row.get(col) for col in columns] for row in rows]
        elif result.get("kind") == "table":
            columns = result.get("columns")
            rows = _decode_json(result.get("rows"))
        elif result.get("kind") == "value":
            value = _decode_json(result.get("value"))
            if isinstance(value, dict) and value.get("status") in ("unanswerable", "abstain"):
                status = value["status"]
                reason = value.get("reason")
                if set(value) != {"status", "reason"}:
                    raise ValueError(f"{status} result may contain only 'status' and 'reason'.")
                if not isinstance(reason, str) or not reason.strip():
                    raise ValueError(f"{status} result requires a non-empty reason.")
                if answer_type != status:
                    raise ValueError(f"Result status is '{status}', but answer_type is '{answer_type}'.")
                return make_unanswerable(str(self.question["id"]), reason) if status == "unanswerable" else make_abstain(str(self.question["id"]))
            if answer_type == "table" and isinstance(value, dict) and "columns" in value and "rows" in value:
                columns, rows = value["columns"], value["rows"]
            elif answer_type == "list" and isinstance(value, list):
                columns, rows = ["value"], [[item] for item in value]
            else:
                columns, rows = ["value"], [[value]]
        else:
            raise ValueError(f"Unsupported result kind '{result.get('kind')}'.")

        if not isinstance(columns, list) or not isinstance(rows, list):
            raise ValueError("Stored result is missing a valid columns/rows shape.")
        if any(not isinstance(row, (list, tuple)) or len(row) != len(columns) for row in rows):
            raise ValueError("Result rows do not match the recorded number of columns.")
        if answer_type in ("number", "percent", "string", "date", "boolean"):
            if len(columns) != 1 or len(rows) != 1:
                raise ValueError(f"{answer_type} requires exactly one row and one column; got {len(rows)} x {len(columns)}.")
            value = rows[0][0]
            if value is None:
                raise ValueError("Scalar result is NULL; it is not a valid answer.")
            if answer_type in ("number", "percent"):
                if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                    raise ValueError(f"{answer_type} requires a numeric cell, got {type(value).__name__}.")
                formatted = value if isinstance(value, int) else format_number(value, round_to_int=False)
                if formatted is None or Decimal(str(formatted)) != Decimal(str(value)):
                    raise ValueError("Numeric precision does not match submission precision; round explicitly in SQL.")
                return {"id": self.question["id"], "type": answer_type, "answer": formatted}
            if answer_type == "string":
                if not isinstance(value, str) or not value.strip():
                    raise ValueError("string requires one non-empty string cell.")
                return {"id": self.question["id"], "type": "string", "answer": value}
            if answer_type == "date":
                if not isinstance(value, (str, dt.date, dt.datetime)):
                    raise ValueError("date requires a date/datetime or date string cell.")
                month_only = isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}", value) is not None
                if isinstance(value, str) and not month_only:
                    dt.date.fromisoformat(value)
                formatted_date = format_date(value, month_only=month_only)
                if not formatted_date:
                    raise ValueError("Date cell could not be formatted.")
                try:
                    if month_only:
                        match = re.fullmatch(r"(\d{4})-(\d{2})", formatted_date)
                        if match is None:
                            raise ValueError
                        dt.date(int(match.group(1)), int(match.group(2)), 1)
                    else:
                        dt.date.fromisoformat(formatted_date)
                except ValueError as exc:
                    raise ValueError("Date cell must be a valid ISO date (or YYYY-MM for month-only questions).") from exc
                return {"id": self.question["id"], "type": "date", "answer": formatted_date}
            if answer_type == "boolean":
                if not isinstance(value, bool):
                    raise ValueError("boolean requires an actual BOOLEAN cell; cast/derive explicitly in SQL.")
                return {"id": self.question["id"], "type": "boolean", "answer": value}

        if answer_type == "list":
            if len(columns) == 1:
                values = [row[0] for row in rows]
            elif len(rows) == 1:
                values = list(rows[0])
            else:
                raise ValueError("list requires exactly one column or exactly one row; no cells were discarded.")
            answer: List[Any] = []
            for value in values:
                answer.append(self._format_cell(value))
            return {"id": self.question["id"], "type": "list", "answer": answer}

        if answer_type == "table":
            if not columns:
                raise ValueError("table requires at least one column.")
            formatted_rows = []
            for row in rows:
                formatted_rows.append([self._format_cell(value) for value in row])
            return {
                "id": self.question["id"],
                "type": "table",
                "answer": {"columns": columns, "rows": formatted_rows},
            }
        raise ValueError(f"Unsupported answer_type '{answer_type}'.")

    @staticmethod
    def _format_cell(value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            return value
        if isinstance(value, int):
            return value
        if isinstance(value, (int, float, Decimal)):
            formatted = format_number(value, round_to_int=False)
            if formatted is None or Decimal(str(formatted)) != Decimal(str(value)):
                raise ValueError("Cell precision exceeds submission precision; round explicitly in SQL.")
            return formatted
        if isinstance(value, (dt.date, dt.datetime, pd.Timestamp)):
            return format_date(value)
        if isinstance(value, str):
            return value
        raise ValueError(f"Unsupported answer cell type: {type(value).__name__}.")


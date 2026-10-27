from __future__ import annotations

import datetime
import math
import re
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Dict, List, Optional, Sequence


def format_number(val: Any, round_to_int: bool = False) -> Optional[int | float]:
    """Format a number for submission.jsonl:
    - Reference values are integers (VND amounts, counts, quantities) or rounded to 2 decimals.
    - If round_to_int is True (e.g., VND money averages), round half up to nearest integer.
    """
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, Decimal)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        try:
            d = Decimal(str(val))
        except Exception:
            return None
    elif isinstance(val, str):
        cleaned = val.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            d = Decimal(cleaned)
        except Exception:
            return None
    else:
        return None

    if round_to_int:
        return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    d_quant = d.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if d_quant == d_quant.to_integral_value():
        return int(d_quant)
    return float(d_quant)


def format_percent(val: Any) -> Optional[int | float]:
    """Format a percentage value on the 0-100 scale, rounded to 2 decimal places."""
    return format_number(val, round_to_int=False)


def format_date(val: Any, month_only: bool = False) -> Optional[str]:
    """Format a date/datetime value into ISO 'YYYY-MM-DD' or 'YYYY-MM'."""
    if val is None:
        return None
    if isinstance(val, datetime.datetime):
        return val.strftime("%Y-%m") if month_only else val.strftime("%Y-%m-%d")
    if isinstance(val, datetime.date):
        return val.strftime("%Y-%m") if month_only else val.strftime("%Y-%m-%d")

    s = str(val).strip()
    if not s:
        return None
    # Match YYYY-MM-DD...
    m_iso = re.match(r"^(\d{4})-(\d{2})(?:-(\d{2}))?", s)
    if m_iso:
        y, m, d = m_iso.group(1), m_iso.group(2), m_iso.group(3)
        if month_only or not d:
            return f"{y}-{m}"
        return f"{y}-{m}-{d}"

    # Match DD/MM/YYYY or DD-MM-YYYY
    m_vn = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})", s)
    if m_vn:
        d, m, y = int(m_vn.group(1)), int(m_vn.group(2)), int(m_vn.group(3))
        if month_only:
            return f"{y:04d}-{m:02d}"
        return f"{y:04d}-{m:02d}-{d:02d}"

    # Match MM/YYYY
    m_my = re.match(r"^(\d{1,2})[/-](\d{4})$", s)
    if m_my:
        m, y = int(m_my.group(1)), int(m_my.group(2))
        return f"{y:04d}-{m:02d}"

    return s


def format_boolean(val: Any) -> Optional[bool]:
    """Convert SQL scalar into Python bool."""
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float, Decimal)):
        if isinstance(val, float) and math.isnan(val):
            return None
        return bool(val != 0)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in ("true", "t", "1", "yes", "có", "co", "đúng", "dung"):
            return True
        if low in ("false", "f", "0", "no", "không", "khong", "sai"):
            return False
    return None


def make_abstain(question_id: str) -> Dict[str, Any]:
    return {"id": question_id, "type": "abstain"}


def make_unanswerable(question_id: str, reason: Optional[str] = None) -> Dict[str, Any]:
    rec: Dict[str, Any] = {"id": question_id, "type": "unanswerable"}
    if isinstance(reason, str) and reason.strip():
        rec["reason"] = reason.strip()
    return rec


def format_sql_result(
    question_id: str,
    answer_type: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    round_money_to_int: bool = False,
    month_only_date: bool = False,
) -> Dict[str, Any]:
    """Convert raw DuckDB query output (columns, rows) into a competition submission record,
    applying strict conservative abstention gates to protect Penalized Accuracy (PA).
    """
    if answer_type == "abstain":
        return make_abstain(question_id)
    if answer_type == "unanswerable":
        return make_unanswerable(question_id)

    if rows is None:
        return make_abstain(question_id)

    # Scalar answer types
    if answer_type in ("number", "percent", "string", "date", "boolean"):
        if len(rows) == 0:
            return make_abstain(question_id)
        # If multiple rows returned for a scalar type, abstain unless single column & single row
        if len(rows) > 1:
            return make_abstain(question_id)
        first_row = rows[0]
        if not first_row or len(first_row) == 0:
            return make_abstain(question_id)
        # If multiple columns returned (e.g. code, name, metric), pick the primary value column:
        # For number/percent: last numeric column if 2+ cols, or first col if 1 col
        raw_val = first_row[0]
        if len(first_row) > 1 and answer_type in ("number", "percent"):
            for cell in reversed(first_row):
                if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                    raw_val = cell
                    break

        if raw_val is None:
            return make_abstain(question_id)

        if answer_type == "number":
            formatted = format_number(raw_val, round_to_int=round_money_to_int)
        elif answer_type == "percent":
            formatted = format_percent(raw_val)
        elif answer_type == "string":
            s_val = str(raw_val).strip()
            formatted = s_val if s_val else None
        elif answer_type == "date":
            formatted = format_date(raw_val, month_only=month_only_date)
        elif answer_type == "boolean":
            formatted = format_boolean(raw_val)
        else:
            formatted = None

        if formatted is None:
            return make_abstain(question_id)
        return {"id": question_id, "type": answer_type, "answer": formatted}

    # List answer type
    if answer_type == "list":
        if len(rows) == 0:
            return make_abstain(question_id)
        # Case 1: 1 row with multiple columns (e.g. [thung, le] or multi-number question)
        if len(rows) == 1 and len(rows[0]) > 1:
            out_list: List[Any] = []
            for cell in rows[0]:
                if cell is None:
                    return make_abstain(question_id)
                if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                    num = format_number(cell, round_to_int=round_money_to_int)
                    if num is None:
                        return make_abstain(question_id)
                    out_list.append(num)
                else:
                    out_list.append(str(cell).strip())
            return {"id": question_id, "type": "list", "answer": out_list}

        # Case 2: Multiple rows, extract first column
        out_list = []
        for r in rows:
            if not r or r[0] is None:
                return make_abstain(question_id)
            cell = r[0]
            if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                num = format_number(cell, round_to_int=round_money_to_int)
                if num is None:
                    return make_abstain(question_id)
                out_list.append(num)
            else:
                out_list.append(str(cell).strip())
        return {"id": question_id, "type": "list", "answer": out_list}

    # Table answer type
    if answer_type == "table":
        if len(rows) == 0 or not columns:
            return make_abstain(question_id)
        formatted_rows: List[List[Any]] = []
        for r in rows:
            f_row: List[Any] = []
            for cell in r:
                if cell is None:
                    return make_abstain(question_id)
                if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                    num = format_number(cell, round_to_int=round_money_to_int)
                    if num is None:
                        return make_abstain(question_id)
                    f_row.append(num)
                elif isinstance(cell, (datetime.date, datetime.datetime)):
                    f_row.append(format_date(cell))
                else:
                    f_row.append(str(cell).strip())
            formatted_rows.append(f_row)
        return {
            "id": question_id,
            "type": "table",
            "answer": {"columns": list(columns), "rows": formatted_rows},
        }

    return make_abstain(question_id)

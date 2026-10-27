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
        # For number/percent: if first_row[0] is already numeric, keep first_row[0]; otherwise pick first numeric cell.
        raw_val = first_row[0]
        if len(first_row) > 1 and answer_type in ("number", "percent"):
            if not (isinstance(raw_val, (int, float, Decimal)) and not isinstance(raw_val, bool)):
                for cell in first_row[1:]:
                    if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                        raw_val = cell
                        break

        if raw_val is None:
            return make_abstain(question_id)

        if answer_type == "number":
            # In DataMate ground-truth, 100% of type="number" answers are integers
            formatted = format_number(raw_val, round_to_int=True)
        elif answer_type == "percent":
            formatted = format_percent(raw_val)
        elif answer_type == "string":
            s_val = str(raw_val).strip()
            if s_val and re.match(
                r"^(\d{4}-\d{2}(?:-\d{2})?|\d{1,2}[/-]\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{4})$",
                s_val,
            ):
                is_m = month_only_date or bool(re.match(r"^(\d{4}-\d{2}|\d{1,2}[/-]\d{4})$", s_val))
                d_fmt = format_date(s_val, month_only=is_m)
                if d_fmt:
                    return {"id": question_id, "type": "date", "answer": d_fmt}
            formatted = s_val if s_val else None
        elif answer_type == "date":
            s_raw = str(raw_val).strip()
            is_m = month_only_date or bool(re.match(r"^(\d{4}-\d{2}|\d{1,2}[/-]\d{4})$", s_raw))
            formatted = format_date(raw_val, month_only=is_m)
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
                    num = format_number(cell, round_to_int=True)
                    if num is None:
                        return make_abstain(question_id)
                    out_list.append(num)
                else:
                    out_list.append(str(cell).strip())
            return {"id": question_id, "type": "list", "answer": out_list}

        # Case 2: Multiple rows. If 2+ columns where col 0 is a month/date label and last col is numeric, extract last col.
        use_last_col = False
        if len(rows) > 1 and all(len(r) >= 2 for r in rows):
            if all(
                isinstance(r[0], (str, datetime.date, datetime.datetime))
                and re.match(
                    r"^(\d{4}-\d{2}|\d{1,2}[/-]\d{4}|tháng\s*\d+|q[1-4])",
                    str(r[0]).strip().lower(),
                )
                and isinstance(r[-1], (int, float, Decimal))
                and not isinstance(r[-1], bool)
                for r in rows
            ):
                use_last_col = True

        out_list = []
        for r in rows:
            if not r:
                return make_abstain(question_id)
            cell = r[-1] if use_last_col else r[0]
            if cell is None:
                return make_abstain(question_id)
            if isinstance(cell, (int, float, Decimal)) and not isinstance(cell, bool):
                num = format_number(cell, round_to_int=True)
                if num is None:
                    return make_abstain(question_id)
                out_list.append(num)
            else:
                out_list.append(str(cell).strip())

        # In DataMate ground-truth, 1-element lists do not exist (0/193 in train); scalarize 1-item lists:
        if len(out_list) == 1:
            elem = out_list[0]
            if isinstance(elem, (int, float)) and not isinstance(elem, bool):
                return {"id": question_id, "type": "number", "answer": int(round(elem))}
            if isinstance(elem, str):
                if re.match(
                    r"^(\d{4}-\d{2}(?:-\d{2})?|\d{1,2}[/-]\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{4})$",
                    elem,
                ):
                    is_m = month_only_date or bool(re.match(r"^(\d{4}-\d{2}|\d{1,2}[/-]\d{4})$", elem))
                    return {"id": question_id, "type": "date", "answer": format_date(elem, month_only=is_m)}
                return {"id": question_id, "type": "string", "answer": elem}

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
                    num = format_number(cell, round_to_int=True)
                    if num is None:
                        return make_abstain(question_id)
                    f_row.append(num)
                elif isinstance(cell, (datetime.date, datetime.datetime)):
                    f_row.append(format_date(cell))
                else:
                    f_row.append(str(cell).strip())
            formatted_rows.append(f_row)

        # If a 2-column table has month/date or payment-method labels in col 0 and numbers in col 1,
        # DataMate ground-truth represents this series as a list of numbers:
        if len(columns) == 2 and len(formatted_rows) >= 2:
            if all(
                len(r) == 2
                and isinstance(r[0], str)
                and isinstance(r[1], (int, float))
                and (
                    re.match(r"^(\d{4}-\d{2}|\d{1,2}[/-]\d{4})", r[0].strip())
                    or r[0].strip().lower()
                    in (
                        "cod",
                        "cash",
                        "transfer",
                        "tiền mặt",
                        "chuyển khoản",
                        "công nợ",
                        "ví điện tử",
                        "thẻ",
                    )
                )
                for r in formatted_rows
            ):
                return {
                    "id": question_id,
                    "type": "list",
                    "answer": [int(round(r[1])) for r in formatted_rows],
                }

        return {
            "id": question_id,
            "type": "table",
            "answer": {"columns": list(columns), "rows": formatted_rows},
        }

    return make_abstain(question_id)

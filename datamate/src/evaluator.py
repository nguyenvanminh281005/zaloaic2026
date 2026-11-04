from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union


def normalize_vietnamese_string(s: Any) -> str:
    """Official string normalization from 02_evaluation.md:
    (1) Unicode NFC
    (2) lowercase
    (3) every character that is not a letter, a digit or whitespace -> space
    (4) leading/trailing whitespace removed and runs of whitespace collapsed to one space.
    Diacritics are not removed.
    """
    if s is None:
        return ""
    s_str = unicodedata.normalize("NFC", str(s))
    s_str = s_str.lower()
    s_str = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s_str)
    return re.sub(r"\s+", " ", s_str).strip()


def normalize_number(val: Any) -> Optional[Decimal]:
    """Convert a numeric value (int/float/Decimal) to Decimal rounded to 2 decimal places."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float, Decimal)):
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        try:
            return Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        except Exception:
            return None
    return None


def match_number(pred: Any, ref: Any) -> bool:
    """Exact match for number/percent after rounding to 2 decimal places."""
    p_dec = normalize_number(pred)
    r_dec = normalize_number(ref)
    if p_dec is None or r_dec is None:
        return False
    return p_dec == r_dec


def match_string(pred: Any, ref: Any, aliases: Optional[Sequence[str]] = None) -> bool:
    """Compare normalized predicted string against normalized reference and any aliases."""
    if not isinstance(pred, str) or not isinstance(ref, str):
        return False
    pred_norm = normalize_vietnamese_string(pred)
    if not pred_norm:
        return False
    accepted: Set[str] = {normalize_vietnamese_string(ref)}
    if aliases:
        for a in aliases:
            if isinstance(a, str) and a.strip():
                accepted.add(normalize_vietnamese_string(a))
    return pred_norm in accepted


def match_date(pred: Any, ref: Any) -> bool:
    """Exact string match for ISO date ('YYYY-MM-DD' or 'YYYY-MM')."""
    if not isinstance(pred, str) or not isinstance(ref, str):
        return False
    return pred.strip() == ref.strip()


def match_boolean(pred: Any, ref: Any) -> bool:
    """Exact boolean match (true / false)."""
    if not isinstance(pred, bool) or not isinstance(ref, bool):
        return False
    return pred is ref


def match_list(
    pred: Any,
    ref: Any,
    aliases: Optional[Sequence[Any]] = None,
) -> bool:
    """Positional match for ordered lists of strings or numbers."""
    if not isinstance(pred, list) or not isinstance(ref, list):
        return False
    if len(pred) != len(ref):
        return False
    for idx, (p_item, r_item) in enumerate(zip(pred, ref)):
        item_aliases: Optional[Sequence[str]] = None
        if aliases and idx < len(aliases):
            if isinstance(aliases[idx], list):
                item_aliases = aliases[idx]
            elif isinstance(aliases[idx], str):
                item_aliases = [aliases[idx]]
        if isinstance(r_item, (int, float)) and not isinstance(r_item, bool):
            if not match_number(p_item, r_item):
                return False
        elif isinstance(r_item, str):
            if not match_string(p_item, r_item, item_aliases):
                return False
        else:
            if p_item != r_item:
                return False
    return True


def _canonical_cell(val: Any, aliases: Optional[Sequence[str]] = None) -> Tuple[str, Any]:
    """Return a canonical representation of a table cell for matching."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return ("num", normalize_number(val))
    if isinstance(val, str):
        norms = {normalize_vietnamese_string(val)}
        if aliases:
            for a in aliases:
                if isinstance(a, str) and a.strip():
                    norms.add(normalize_vietnamese_string(a))
        return ("str", frozenset(norms))
    return ("other", val)


def match_table(
    pred: Any,
    ref: Any,
    aliases: Optional[Sequence[Any]] = None,
) -> bool:
    """Match table predictions:
    - Columns are matched by normalized name; if the names do not match, by position.
    - Rows are matched as a set; name cells with the string rule, numeric cells with the number rule.
    """
    if not isinstance(pred, dict) or not isinstance(ref, dict):
        return False
    pred_cols = pred.get("columns")
    pred_rows = pred.get("rows")
    ref_cols = ref.get("columns")
    ref_rows = ref.get("rows")

    if not isinstance(pred_cols, list) or not isinstance(pred_rows, list):
        return False
    if not isinstance(ref_cols, list) or not isinstance(ref_rows, list):
        return False
    if len(pred_cols) != len(ref_cols) or len(pred_rows) != len(ref_rows):
        return False

    # Determine column permutation: match by normalized name if sets equal, else positional
    norm_pred_cols = [normalize_vietnamese_string(c) for c in pred_cols]
    norm_ref_cols = [normalize_vietnamese_string(c) for c in ref_cols]

    if set(norm_pred_cols) == set(norm_ref_cols) and len(set(norm_ref_cols)) == len(norm_ref_cols):
        col_map = [norm_pred_cols.index(rc) for rc in norm_ref_cols]
    else:
        col_map = list(range(len(ref_cols)))

    # Validate and reorder predicted rows according to col_map
    reordered_pred_rows: List[List[Any]] = []
    for row in pred_rows:
        if not isinstance(row, list) or len(row) != len(ref_cols):
            return False
        reordered_pred_rows.append([row[col_map[j]] for j in range(len(ref_cols))])

    # Match each reference row against an unmatched predicted row (bipartite / greedy set match)
    used_pred = [False] * len(reordered_pred_rows)

    for r_idx, r_row in enumerate(ref_rows):
        if not isinstance(r_row, list) or len(r_row) != len(ref_cols):
            return False
        row_alias = None
        if aliases and r_idx < len(aliases):
            row_alias = aliases[r_idx] if isinstance(aliases[r_idx], list) else [aliases[r_idx]]

        matched = False
        for p_idx, p_row in enumerate(reordered_pred_rows):
            if used_pred[p_idx]:
                continue
            cells_ok = True
            for c_idx, (p_cell, r_cell) in enumerate(zip(p_row, r_row)):
                if isinstance(r_cell, (int, float)) and not isinstance(r_cell, bool):
                    if not match_number(p_cell, r_cell):
                        cells_ok = False
                        break
                elif isinstance(r_cell, str):
                    # First column (or string column) may have row_alias
                    cell_aliases = row_alias if c_idx == 0 else None
                    if not match_string(p_cell, r_cell, cell_aliases):
                        cells_ok = False
                        break
                else:
                    if p_cell != r_cell:
                        cells_ok = False
                        break
            if cells_ok:
                used_pred[p_idx] = True
                matched = True
                break
        if not matched:
            return False

    return True


def score_single_prediction(
    pred_record: Optional[Dict[str, Any]],
    ref_record: Dict[str, Any],
) -> Tuple[str, int]:
    """Score a single prediction against reference record.
    Returns (outcome, points) where outcome in {'correct', 'wrong', 'abstain'} and points in {1, -1, 0}.
    """
    if pred_record is None:
        return ("abstain", 0)

    pred_type = pred_record.get("type")
    if pred_type is None or pred_type == "abstain":
        return ("abstain", 0)

    # Rulebook §7: If reason is present on unanswerable and is not a string, line is unreadable -> abstain
    if pred_type == "unanswerable" and "reason" in pred_record and pred_record["reason"] is not None:
        if not isinstance(pred_record["reason"], str):
            return ("abstain", 0)

    ref_type = ref_record.get("type")
    ref_ans = ref_record.get("answer")
    aliases = ref_record.get("alias") or []

    # Unanswerable reference
    if ref_type == "unanswerable" or ref_ans is None:
        if pred_type == "unanswerable":
            return ("correct", 1)
        return ("wrong", -1)

    # If reference is answerable but prediction says unanswerable or wrong type
    if pred_type != ref_type:
        return ("wrong", -1)

    pred_ans = pred_record.get("answer")

    if ref_type in ("number", "percent"):
        is_ok = match_number(pred_ans, ref_ans)
    elif ref_type == "string":
        is_ok = match_string(pred_ans, ref_ans, aliases)
    elif ref_type == "date":
        is_ok = match_date(pred_ans, ref_ans)
    elif ref_type == "boolean":
        is_ok = match_boolean(pred_ans, ref_ans)
    elif ref_type == "list":
        is_ok = match_list(pred_ans, ref_ans, aliases)
    elif ref_type == "table":
        is_ok = match_table(pred_ans, ref_ans, aliases)
    else:
        is_ok = False

    return ("correct", 1) if is_ok else ("wrong", -1)


@dataclass
class EvaluationReport:
    total_questions: int = 0
    correct: int = 0
    wrong: int = 0
    abstain: int = 0
    pa_score: float = 0.0
    by_type: Dict[str, Dict[str, int]] = field(default_factory=dict)
    wrong_cases: List[Dict[str, Any]] = field(default_factory=list)


def evaluate_predictions(
    predictions_path: Union[str, Path],
    references_path: Union[str, Path],
) -> EvaluationReport:
    """Evaluate a submission.jsonl file against an answers.jsonl file."""
    preds_by_id: Dict[str, Dict[str, Any]] = {}
    pred_path = Path(predictions_path)
    if pred_path.exists():
        with pred_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    if isinstance(obj, dict) and "id" in obj:
                        preds_by_id[obj["id"]] = obj
                except json.JSONDecodeError:
                    continue

    refs: List[Dict[str, Any]] = []
    with Path(references_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            refs.append(json.loads(line))

    report = EvaluationReport(total_questions=len(refs))
    total_points = 0

    for ref in refs:
        qid = ref["id"]
        ref_type = ref.get("type", "unknown")
        pred = preds_by_id.get(qid)
        outcome, pts = score_single_prediction(pred, ref)
        total_points += pts

        if ref_type not in report.by_type:
            report.by_type[ref_type] = {"total": 0, "correct": 0, "wrong": 0, "abstain": 0}
        report.by_type[ref_type]["total"] += 1
        report.by_type[ref_type][outcome] += 1

        if outcome == "correct":
            report.correct += 1
        elif outcome == "wrong":
            report.wrong += 1
            report.wrong_cases.append({"id": qid, "ref": ref, "pred": pred})
        else:
            report.abstain += 1

    report.pa_score = total_points / len(refs) if refs else 0.0
    return report

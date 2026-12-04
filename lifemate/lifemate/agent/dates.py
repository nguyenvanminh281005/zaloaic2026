from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import List, Tuple

WEEKDAYS_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
DAY_LABELS = {-1: "yesterday", 0: "today", 1: "tomorrow", 2: "day after tomorrow"}
WEEK_LABELS = {-1: "last week", 0: "this week", 1: "next week", 2: "week after next"}
TABLE_SPAN = (-1, 22)  # days from today: yesterday ... +21 (23 rows); 34 train samples need dates up to 26 days out, the old table stopped at +7

_WEEKDAY = {"hai": 0, "ba": 1, "tư": 2, "năm": 3, "sáu": 4, "bảy": 5}
_UNIT = {"một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}


def date_table(now: datetime) -> str:
    """Dates around `now`, each with its weekday and a day / week label (weeks run Monday to Sunday)."""
    today = now.date()
    monday = today - timedelta(days=today.weekday())
    rows = []
    for k in range(*TABLE_SPAN):
        d = today + timedelta(days=k)
        labels = [DAY_LABELS[k]] if k in DAY_LABELS else []
        week = (d - monday).days // 7
        if week in WEEK_LABELS:
            labels.append(WEEK_LABELS[week])
        rows.append(f"{WEEKDAYS_EN[d.weekday()]} {d.isoformat()}" + (f" ({', '.join(labels)})" if labels else ""))
    return "; ".join(rows)


def vn_number(words: str) -> int | None:
    """1..31 from digits or Vietnamese words ("hai mốt", "hai mươi lăm", "mười ba"); None when it is not a number."""
    w = words.split()
    if not w:
        return None
    if len(w) == 1:
        return int(w[0]) if w[0].isdigit() else 10 if w[0] == "mười" else _UNIT.get(w[0])
    if w[0] == "mười":
        return 10 + _UNIT[w[1]] if w[1] in _UNIT else None
    if w[0] in _UNIT and _UNIT[w[0]] in (2, 3):
        if w[1] in ("mươi", "chục"):
            return _UNIT[w[0]] * 10 + (_UNIT.get(w[2], 0) if len(w) > 2 else 0)
        if w[1] in ("mốt", "lăm", "tư"):
            return _UNIT[w[0]] * 10 + _UNIT[w[1]]
    return None


def resolve_dates(text: str, now: datetime) -> List[Tuple[str, date]]:
    """[(phrase, date)] for the date words of the request. Measured on the 1,545 train labels: "thứ X tuần sau" (Monday-start weeks)
    matches the gold date in 8 of 9 samples, a bare "thứ X" (the next such weekday after today) in 22 of 26."""
    t, today, out = text.lower(), now.date(), []
    monday = today - timedelta(days=today.weekday())
    for m in re.finditer(r"thứ (hai|ba|tư|năm|sáu|bảy)\s+tuần\s+(sau|tới)", t):
        out.append((m.group(0), monday + timedelta(days=7 + _WEEKDAY[m.group(1)])))
    for m in re.finditer(r"chủ nhật\s+tuần\s+(sau|tới)", t):
        out.append((m.group(0), monday + timedelta(days=13)))
    for m in re.finditer(r"thứ (hai|ba|tư|năm|sáu|bảy)(?!\s+tuần)", t):
        out.append((m.group(0), today + timedelta(days=(_WEEKDAY[m.group(1)] - today.weekday()) % 7 or 7)))
    for m in re.finditer(r"chủ nhật(?!\s+tuần)", t):
        out.append((m.group(0), today + timedelta(days=(6 - today.weekday()) % 7 or 7)))
    month = r"\d{1,2}|mười một|mười hai|mười|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín"
    for m in re.finditer(rf"(\d{{1,2}}|[a-zà-ỹ]+(?: [a-zà-ỹ]+){{0,2}})\s+tháng\s+({month})\b", t):
        words = m.group(1).split()  # up to three words before "tháng": keep the longest tail that is a number ("tám giờ sáng hai mốt")
        day = next((n for k in (3, 2, 1) if len(words) >= k and (n := vn_number(" ".join(words[-k:])))), None)
        mon = vn_number(m.group(2))
        if day and mon and 1 <= day <= 31 and 1 <= mon <= 12:
            try:
                out.append((f"{day} tháng {mon}", date(today.year, mon, day)))
            except ValueError:
                pass
    return out


def date_hint(text: str, now: datetime) -> str:
    """Line appended to the request: the dates its date words resolve to. Empty when there are none."""
    found = resolve_dates(text, now)
    if not found:
        return ""
    return "\n\n[Date hints from the words of the request: " + "; ".join(f'"{p}" = {WEEKDAYS_EN[d.weekday()]} {d.isoformat()}' for p, d in found) + "]"

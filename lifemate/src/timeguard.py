"""Code guard for clock times: fixes the time of a call when the request states it plainly and the model wrote another.

The SFT model gets some times wrong although the request is explicit: "mười giờ tối" written as 20:00, "45 phút nữa" rounded to 14:00,
"tám giờ" (said at 06:45) written as 20:00. This reads the request (the ASR transcript at run time) and, only when it holds exactly one
clock expression or exactly one "N phút/tiếng nữa" and nothing that makes it a reference time (trước, sau, sớm, muộn, tới, ...), replaces the
time of day (or the whole time for "nữa") in the model's call. Its one date rule: a request with a single lower-case "mai" and no other day word
puts the call on tomorrow. It never adds a call or touches a call whose arguments it cannot read; for calendar events the end moves with the start.

    python -m src.timeguard         runs the examples at the bottom (the cases that motivated it)

Used by src/agent.py (AgentConfig.timeguard); measured offline against every gold call of train (see docs/RESULTS.md).
"""
from __future__ import annotations

import re
import unicodedata
from datetime import datetime, timedelta

UNITS = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
ALONE = {w: v for w, v in UNITS.items() if w not in ("lăm", "mốt")}
PERIODS = ("sáng", "trưa", "chiều", "tối", "đêm")

# words that make the stated time a reference (an appointment, a deadline, a duration) rather than the time of the action itself
BLOCK = frozenset({"trước", "sớm", "muộn", "trễ", "sau", "cách", "sao", "tới", "đến", "hơn", "thêm", "mất", "bao", "lâu", "khoảng", "tầm", "hết", "xong"})
DURATION_BEFORE = frozenset({"mất", "kéo", "dài", "khoảng", "trong", "thêm", "hơn", "cách", "tầm", "mỗi", "được", "chừng"})

# tool -> (argument holding the time, "iso" = ISO-8601 with offset or "hm" = "HH:MM", argument that moves with it). Only tools whose gold calls the
# rules were checked against (tools/timeguard_eval.py); logs of a past time (medication.log_taken, fitness.log_workout) are left out on purpose.
TARGETS = {
    "reminders.create": ("time", "iso", None),
    "alarm.create": ("time", "iso", None),
    "alarm.update": ("time", "iso", None),
    "tasks.add": ("due", "iso", None),
    "ride_hailing.book": ("schedule_time", "iso", None),
    "learning.schedule_lesson": ("time", "iso", None),
    "package_tracking.reschedule_delivery": ("time", "iso", None),
    "home_automation.create_rule": ("time", "hm", None),
    "video_meeting.create": ("start", "iso", None),
    "calendar.create_event": ("start", "iso", "end"),
    "calendar.update_event": ("start", "iso", "end"),
}
OTHER_DAY = frozenset({"ngày", "tháng", "thứ", "tuần", "kia", "mốt", "hôm", "bữa", "chủ", "nhật", "cuối", "đầu", "qua", "trước", "sau", "nay", "ni", "này"})


def _tokens(text):
    t = unicodedata.normalize("NFC", str(text or "").lower())
    t = re.sub(r"(\d{1,2})\s*[h:]\s*(\d{2})\b", r"\1 giờ \2", t)
    t = re.sub(r"(\d{1,2})\s*h\b", r"\1 giờ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return t.split()


def _num_at(t, i):
    """(value, length) of the number written at t[i:] (digits or Vietnamese words, up to 59), or None."""
    w = t[i]
    if w.isdigit():
        return int(w), 1
    n1 = t[i + 1] if i + 1 < len(t) else None
    n2 = t[i + 2] if i + 2 < len(t) else None
    if w == "mười":
        if n1 in ALONE and n1 not in ("không", "tư"):
            return 10 + UNITS[n1], 2
        if n1 == "lăm":
            return 15, 2
        return 10, 1
    if w in ("hai", "ba", "bốn", "năm"):
        if n1 in ("mươi", "chục"):
            if n2 in UNITS and n2 not in ("không", "tư"):
                return UNITS[w] * 10 + UNITS[n2], 3
            return UNITS[w] * 10, 2
        if n1 in ("lăm", "mốt"):
            return UNITS[w] * 10 + UNITS[n1], 2
    if w in ALONE:
        return ALONE[w], 1
    return None


def numberize(tokens):
    out, i = [], 0
    while i < len(tokens):
        hit = _num_at(tokens, i)
        if hit:
            out.append(hit[0])
            i += hit[1]
        else:
            out.append(tokens[i])
            i += 1
    return out


def _period(T, start, end):
    for x in T[end:end + 2]:
        if x in PERIODS:
            return x
    for x in reversed(T[max(0, start - 3):start]):
        if x in PERIODS:
            return x
    return None


def _hour24(h, period):
    """24-hour hour from a spoken hour and period word; None when the phrase does not settle it."""
    if h > 24:
        return None
    if h >= 13:
        return h % 24 if period in (None, "chiều", "tối", "đêm") else None
    if period == "sáng":
        return h if 1 <= h <= 11 else None
    if period == "trưa":
        return h if 10 <= h <= 12 else (h + 12 if 1 <= h <= 3 else None)
    if period == "chiều":
        return h + 12 if 1 <= h <= 11 else (12 if h == 12 else None)
    if period == "tối":
        return h + 12 if 5 <= h <= 11 else None
    if period == "đêm":
        return h + 12 if 8 <= h <= 11 else None
    return None


def clock_expressions(text):
    """Every clock time in the text: {"h", "m", "period", "ok", "hour"} where hour/m are 24-hour (hour None when unsettled)."""
    T = numberize(_tokens(text))
    found = []
    for i, x in enumerate(T):
        if x == "giờ" and i > 0 and isinstance(T[i - 1], int) and T[i - 1] <= 24:
            if i >= 2 and T[i - 2] in DURATION_BEFORE:
                continue
            h, j, minute = T[i - 1], i + 1, 0
            if j < len(T) and T[j] == "rưỡi":
                minute, j = 30, j + 1
            elif j + 1 < len(T) and T[j] == "kém" and isinstance(T[j + 1], int):
                minute, j = -T[j + 1], j + 2
            elif j < len(T) and isinstance(T[j], int) and T[j] <= 59 and not (j + 1 < len(T) and T[j + 1] in ("giờ", "tiếng")):
                minute, j = T[j], j + 1
                said_minutes = j < len(T) and T[j] in ("phút", "p")
                if j < len(T) and T[j] == "rưỡi" or not (said_minutes or minute >= 10 or minute % 5 == 0):
                    minute = None  # "bảy giờ bảy rưỡi": the ASR repeated a word; "tám giờ ba": not a minute. Count it as a clock time nobody can settle
            if j < len(T) and T[j] in ("phút", "p"):
                j += 1
            if j < len(T) and T[j] in ("nữa", "sau"):
                continue
            start = i - 1
        elif x == "rưỡi" and i > 0 and isinstance(T[i - 1], int) and not (i >= 2 and T[i - 2] in ("tiếng", "giờ", "phút")):
            h, minute, j, start = T[i - 1], 30, i + 1, i - 1
        else:
            continue
        period = _period(T, start, j)
        if minute is None:
            found.append({"h": h, "m": 0, "period": period, "ok": False, "hour": None})
            continue
        hour = _hour24(h, period)
        if hour is not None and minute < 0:  # "8 giờ kém 15" is 7:45
            total = hour * 60 + minute
            hour, minute = (total // 60) % 24, total % 60
        found.append({"h": h, "m": minute, "period": period, "ok": hour is not None, "hour": hour})
    return found


def relative_expressions(text):
    """Every "N phút/tiếng nữa" in the text, as a number of minutes."""
    T = numberize(_tokens(text))
    found = []
    for i, x in enumerate(T):
        if x != "nữa":
            continue
        if i >= 2 and T[i - 1] in ("phút", "p") and isinstance(T[i - 2], int):
            if i >= 4 and T[i - 3] in ("tiếng", "giờ") and isinstance(T[i - 4], int):
                found.append(T[i - 4] * 60 + T[i - 2])
            else:
                found.append(T[i - 2])
        elif i >= 3 and T[i - 1] == "rưỡi" and T[i - 2] in ("tiếng", "giờ") and isinstance(T[i - 3], int):
            found.append(T[i - 3] * 60 + 30)
        elif i >= 2 and T[i - 1] in ("tiếng", "giờ") and T[i - 2] == "nửa":
            found.append(30)
        elif i >= 2 and T[i - 1] in ("tiếng", "giờ") and isinstance(T[i - 2], int):
            found.append(T[i - 2] * 60)
    return found


def expectation(text, now):
    """What the request fixes about the time of its action: {"clock": (hour, minute), "after": datetime, "date": date}, any subset; None when nothing."""
    words = set(_tokens(text))
    clocks, rels = clock_expressions(text), relative_expressions(text)
    out = {}
    if len(clocks) == 1 and not rels and clocks[0]["ok"] and not (words & BLOCK):
        out["clock"] = (clocks[0]["hour"], clocks[0]["m"])
    elif len(rels) == 1 and not clocks and not (words & (BLOCK - {"sau"})):
        out["after"] = (now + timedelta(minutes=rels[0])).replace(second=0, microsecond=0)
    toks = _tokens(text)
    if "after" not in out and toks.count("mai") == 1 and not re.search(r"\bMai\b", text) and not (set(toks) & OTHER_DAY):
        out["date"] = now.date() + timedelta(days=1)  # "mai" as a lower-case word, nothing else that names a day
    return out or None


def _parse_iso(v):
    try:
        return datetime.fromisoformat(v)
    except (TypeError, ValueError):
        return None


class TimeGuard:
    """apply(call, request_text): fixes call["arguments"] in place, returns a list of what changed ("tool.arg: old -> new")."""

    def __init__(self, now_iso, targets=None):
        self.now = datetime.fromisoformat(now_iso)
        self.targets = TARGETS if targets is None else targets
        self._cache = {}

    def expect(self, text):
        if text not in self._cache:
            self._cache[text] = expectation(text, self.now)
        return self._cache[text]

    def apply(self, call, text):
        spec = self.targets.get(call.get("name"))
        args = call.get("arguments")
        if not spec or not isinstance(args, dict) or spec[0] not in args:
            return []
        key, fmt, follow = spec
        exp = self.expect(text)
        if exp is None:
            return []
        old = args[key]
        if fmt == "hm":
            if "clock" not in exp or not isinstance(old, str) or not re.fullmatch(r"\d{2}:\d{2}", old):
                return []
            new = f"{exp['clock'][0]:02d}:{exp['clock'][1]:02d}"
            if new == old:
                return []
            args[key] = new
            return [f"{call['name']}.{key}: {old} -> {new}"]
        dt = _parse_iso(old)
        if dt is None or dt.tzinfo is None:
            return []
        new_dt = dt
        if "clock" in exp:
            new_dt = new_dt.replace(hour=exp["clock"][0], minute=exp["clock"][1], second=0, microsecond=0)
        if "after" in exp:
            new_dt = exp["after"].astimezone(dt.tzinfo)
        if "date" in exp:
            d = exp["date"]
            new_dt = new_dt.replace(year=d.year, month=d.month, day=d.day)
        if new_dt == dt:
            return []
        args[key] = new_dt.isoformat()
        notes = [f"{call['name']}.{key}: {old} -> {args[key]}"]
        if follow and isinstance(args.get(follow), str):
            end = _parse_iso(args[follow])
            if end is not None and end.tzinfo is not None:  # keep the length of the event
                args[follow] = (end + (new_dt - dt)).isoformat()
                notes.append(f"{call['name']}.{follow}: moved with {key}")
        return notes


if __name__ == "__main__":
    now = datetime.fromisoformat("2026-11-05T13:10:00+07:00")
    cases = [
        ("Đặt lời nhắc mười giờ tối cô mở lại nha.", {"clock": (22, 0)}),
        ("Nhắc tui mười giờ tối có khách check-in nghe.", {"clock": (22, 0)}),
        ("Tối mai bảy rưỡi book giùm cô buổi tiếng Anh.", {"clock": (19, 30), "date": datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()}),
        ("Nhắc tôi lúc 8 giờ kém 15 tối mai nhé.", {"clock": (19, 45), "date": datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()}),
        ("Đặt báo thức 5 giờ nhé, à không, 5 rưỡi sáng mai đó.", {"date": datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()}),  # two clock expressions: only the date
        ("45 phút nữa nhắc chị gọi lại cho khách nhé.", {"after": datetime.fromisoformat("2026-11-05T13:55:00+07:00")}),
        ("Một tiếng rưỡi nữa nhắc tôi uống thuốc.", {"after": datetime.fromisoformat("2026-11-05T14:40:00+07:00")}),
        ("Nhắc anh ra khỏi nhà sao cho tới sớm mười lăm phút, chín giờ sáng mai.", {"date": datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()}),  # 9:00 is a reference, tomorrow is not
        ("Dời lịch muộn hơn một tiếng rưỡi.", None),
        ("Nhắc tôi tám giờ đem trả xe nha.", None),  # no period word: left to the model
        ("Đặt nhắc chị qua tiệm giặt lúc bảy giờ bảy rưỡi tối nay.", None),  # repeated word in the ASR text: not settled
        ("Đặt báo thức tám giờ ba sáng nay.", None),
        ("Đặt báo thức tám giờ năm phút sáng mai.", {"clock": (8, 5), "date": datetime.fromisoformat("2026-11-06T00:00:00+07:00").date()}),
        ("Nhắn cho chị Mai là mười giờ sáng nay họp.", {"clock": (10, 0)}),  # a name and "nay": the time is stated, the date is not touched
    ]
    for text, want in cases:
        got = expectation(text, now)
        assert got == want, (text, got, want)
    call = {"name": "reminders.create", "arguments": {"content": "x", "time": "2026-10-12T20:00:00+07:00"}}
    print(TimeGuard("2026-10-12T19:55:00+07:00").apply(call, "đặt lời nhắc mười giờ tối cô mở lại nha"), call["arguments"]["time"])
    print("ok")

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict

from lifemate.agent.dates import _UNIT
from lifemate.agent.prompts import EMPTY_HINT, EMPTY_HINT_KEYWORD, EMPTY_HINT_PLACE, EMPTY_HINTS

PLACE_TOOLS = {"public_transit.next_departures", "public_transit.find_routes", "train_bus_tickets.search", "flights.search", "maps.search_place", "parking.find"}
KEYWORD_TOOLS = {"grocery.search", "recipes.search", "ecommerce.search"}

_MAIL = re.compile(r"\b(?:email|e-mail|mail|thư)\b", re.I)
_MAIL_ACT = re.compile(r"soạn|nháp|viết|draft|gửi", re.I)
_MAIL_NEG = re.compile(r"đổi|sửa|cập nhật", re.I)
_EXPLICIT_DATE = re.compile(r"\d+\s*/\s*\d+|\d+\s+tháng|tháng\s+\w+|thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ nhật|tuần\s+(?:sau|tới|này|trước)", re.I)
_ROLE_CUT = re.compile(r"\s+(?:bên|ở|của|đồng nghiệp|khách hàng)\b.*$", re.I)
_OFFSET = re.compile(
    r"\b(trước|sớm|sau|muộn|trễ)\b([^.,;?!]{0,40}?)\b(nửa tiếng|(?:\d+|[a-zà-ỹ]+(?: [a-zà-ỹ]+){0,3})\s*(?:tiếng|phút)(?:\s*rưỡi)?)", re.I
)


def mail_request(text: str) -> bool:
    """A request to write an email draft: the gold calls contacts.search without a query there (9 of 9 train samples)."""
    return bool(_MAIL.search(text) and _MAIL_ACT.search(text) and not _MAIL_NEG.search(text))


def has_explicit_date(text: str) -> bool:
    return bool(_EXPLICIT_DATE.search(text))


def vn_int(words: list) -> int | None:
    """Whole number below 1000 from digits or Vietnamese words ("mười lăm" 15, "bốn mươi lăm" 45, "một trăm hai mươi" 120)."""
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    total = 0
    if len(words) >= 2 and words[1] == "trăm" and words[0] in _UNIT:
        total, words = _UNIT[words[0]] * 100, words[2:]
        if words and words[0] in ("lẻ", "linh"):
            words = words[1:]
    if not words:
        return total or None

    def unit(rest: list) -> int | None:
        return 0 if not rest else _UNIT[rest[0]] if len(rest) == 1 and rest[0] in _UNIT else None

    if words[0] == "mười":
        v = unit(words[1:])
        return None if v is None else total + 10 + v
    if len(words) >= 2 and words[0] in _UNIT and words[1] == "mươi":
        v = unit(words[2:])
        return None if v is None else total + _UNIT[words[0]] * 10 + v
    return total + _UNIT[words[0]] if len(words) == 1 and words[0] in _UNIT else None


def offset_hint(text: str) -> str:
    """Line appended to the request: each "before / after N minutes" phrase as a signed duration. The LLM keeps adding where it should
    subtract (14 of the 30 benchmark samples with such a phrase lose points). Empty when there is none."""
    out = []
    for m in _OFFSET.finditer(text.lower()):
        dur = m.group(3)
        if dur == "nửa tiếng":
            minutes = 30
        else:
            parts = re.sub(r"\s*rưỡi$", "", dur).rsplit(None, 1)
            unit = parts[1] if len(parts) == 2 else "tiếng" if "tiếng" in dur else "phút"
            tail = parts[0].split() if len(parts) == 2 else [re.match(r"\d+", dur).group()] if dur[0].isdigit() else []
            num = next((n for k in (4, 3, 2, 1) if len(tail) >= k and (n := vn_int(tail[-k:]))), None)
            if not num:
                continue
            minutes = num * (60 if unit == "tiếng" else 1) + (30 if dur.endswith("rưỡi") else 0)
        way = "EARLIER" if m.group(1) in ("trước", "sớm") else "LATER"
        out.append(f'"{m.group(0).strip()}" = {minutes} minutes {way}')
    if not out:
        return ""
    return (
        "\n\n[Time offset hints from the words of the request: " + "; ".join(out)
        + ". Apply each offset to the time it refers to (the event, pickup or deadline time), not to the current time]"
    )


def empty_hint(name: str) -> str:
    """What to tell the LLM after an empty answer from `name`."""
    if name in EMPTY_HINTS:
        return EMPTY_HINTS[name]
    return EMPTY_HINT_KEYWORD if name in KEYWORD_TOOLS else EMPTY_HINT_PLACE if name in PLACE_TOOLS else EMPTY_HINT


def apply_rules(call: Dict[str, Any], mail_req: bool, explicit_date: bool, empties: Counter) -> bool:
    """Code-level fixes on one parsed call, before the repeat check and execution; True when the call changed."""
    args, name, hit = call.get("arguments"), call["name"], False
    if not isinstance(args, dict):
        return False
    if name == "contacts.search" and args.get("query"):
        if mail_req or empties[name] >= 1:  # a mail draft lists the whole address book; after an empty answer no more guesses
            del args["query"]
            hit = True
        else:
            cut = _ROLE_CUT.sub("", args["query"]).strip()  # the search matches one field, so "Minh đồng nghiệp" can never match
            if cut and cut != args["query"]:
                args["query"], hit = cut, True
    elif name == "calendar.list_events" and not explicit_date:
        for key in ("date_from", "date_to"):
            hit |= args.pop(key, None) is not None
    return hit

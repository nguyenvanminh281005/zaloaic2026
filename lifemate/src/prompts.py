from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, Sequence

from src.dates import WEEKDAYS_EN, date_table

INTRO = (
    "You are LifeMate, a voice assistant that controls the apps on the user's device. "
    "Carry out the user's LAST request by calling tools. You are scored on the tool calls and the final app state, "
    "not on your reply. The user's words are a Vietnamese speech-recognition transcript and may contain errors."
)

RULES = """RULES:
1. Only use the tools provided. If the request needs an app that is not in the tool list, or is small talk/praise/thanks/greetings, or the user changes their mind or cancels ("thôi khỏi", "đừng", "cứ để đó"): call NO tool, just reply briefly.
2. Never invent IDs. Every ID (device_id, contact_id, bill_id, event_id, ...) must come from the result of a tool you called or from a tool result in the conversation history. If the history already holds the lookup result you need, reuse it; do not call it again.
3. Contact search: the query is exactly the name the user said (e.g. "Sếp Dũng", "Minh").
4. If a lookup returns 2 or more matches and the user did not make clear which one: do not guess; call sys.ask_missing_info with tool_name = the tool you were going to call and params = the name of the ID parameter to choose. If required information is missing and cannot be inferred (e.g. "chuyển chút tiền" with no amount): call sys.ask_missing_info with params = the names of the missing parameters. Still carry out the other tasks in the request as usual.
5. Conditional requests ("nếu mai mưa thì ...", i.e. "if it rains tomorrow then ..."): call the checking tool first and read its result; if the condition is not met, stop and call no more tools.
6. Times are ISO 8601 with timezone, e.g. 2026-11-08T05:00:00+07:00; dates are YYYY-MM-DD. Money is an integer number of VND (100 nghìn = 100000, 1 triệu rưỡi = 1500000).
7. Only call the tools you really need; no unnecessary lookups. When finished, reply with one short sentence and call no more tools.
8. The user speaks Vietnamese: write free-text argument values (message content, note text, titles, search queries) in Vietnamese."""

FEWSHOT = """EXAMPLES (to show the method; the current user's data will be different):
[1] User: "Trả giùm em tiền điện tháng chín đi, trừ thẳng vô ví điện tử nha."
 → bill_payment.list_bills {}  ⇒ bill_01 water, bill_02 TV, bill_03 electricity EVN 812000 unpaid
 → bill_payment.pay {"bill_id": "bill_03", "source": "ewallet"}
 → done.
[2] Today is 2026-11-07. User: "Đặt báo thức năm giờ sáng mai giúp em, rồi gửi Tuấn chút tiền qua ví nha."
 → contacts.search {"query": "Tuấn"}  ⇒ 1 match: c_04 Tuấn (older brother)
 → alarm.create {"time": "2026-11-08T05:00:00+07:00"}
 → sys.ask_missing_info {"tool_name": "ewallet.transfer", "params": ["amount"]}   (no amount was given, do not guess)
 → done.
[3] Today is 2026-11-27. User: "Nếu mai mưa thì huỷ lịch đá bóng sáng mai với gọi cho bạn Minh nhé, còn không mưa thì thôi ạ."
 → weather.get_forecast {"date": "2026-11-28"}  ⇒ rain: true   (if rain: false, stop right here and call nothing else)
 → calendar.list_events {}  ⇒ evt_01 "đá bóng" 2026-11-28 09:00, evt_02 "đi chơi công viên"
 → calendar.cancel_event {"event_id": "evt_01"}
 → contacts.search {"query": "Minh"}  ⇒ 2 matches: c_05 Minh (colleague), c_08 Minh (customer)
 → sys.ask_missing_info {"tool_name": "phone.call", "params": ["contact_id"]}   (unclear which Minh, do not guess)
 → done.
[4] User: "Tắt đèn phòng làm việc đi à thôi khỏi, không cần."
 → no tool call (the user changed their mind).
[5] History: the assistant already called smart_home.get_status; the result has the living-room light id light_living, currently on.
    User: "Thảo nào. Em tắt cái đèn ấy đi, rồi bỏ luôn hẹn giờ bật nó buổi sáng giúp chị nhé."
 → smart_home.light_set {"device_id": "light_living", "power": "off"}   (ID taken from the history, get_status is not called again)
 → home_automation.list_rules {}  ⇒ ... rule_39: light_living turns on at 06:15 "Bật đèn phòng khách buổi sáng" ...
 → home_automation.delete_rule {"rule_id": "rule_39"}
 → done."""

SHOTS_HEAD = (
    "SIMILAR SOLVED REQUESTS (real examples with the correct calls; their IDs, dates and names belong to other situations: "
    "take real IDs from tool results and resolve dates from the table above):"
)

NUDGE = (
    "Do not ask the user in plain text. If a required value is missing, or a lookup returned several candidates and the user "
    "did not say which one, call sys.ask_missing_info with tool_name (the tool you were about to call) and params (the names "
    "of the missing parameters). If the request is already fully handled, reply with one short statement and no question."
)
RECHECK = (
    "Before you finish: every tool in the tool list is installed on this device, including tools you may not have seen before; "
    "read their names and descriptions. If one of them can carry out the request, call it now. If the user cancels or changes "
    "their mind, is only chatting or thanking, or no listed tool fits, reply with one short sentence and call no tool."
)
EMPTY_HINT = (
    "Nothing was found. The request text comes from speech recognition, so names may be misspelled: retry at most once "
    "with a different or shorter value, or with no filter to list everything and pick the closest match. If there is still "
    "nothing, call sys.ask_missing_info or stop."
)
EMPTY_HINTS = {
    "contacts.search": (
        "Nothing matched. The search compares ONE field (name, relation or phone) as a substring, so a name plus a role word never "
        "matches, and speech recognition may have changed the name. Your next contacts.search must have NO query (the whole address "
        "book); then pick the contact whose name sounds closest. Do not guess other names."
    ),
    "stocks.get_quote": (
        "No such symbol. Do not invent tickers: call stocks.get_portfolio to see the symbols the user holds and pick the one that matches "
        'what the user said. If it is not there, call sys.ask_missing_info with params ["symbol"].'
    ),
    "event_tickets.search": "Nothing found. The query is optional: call event_tickets.search again with NO query to list all events, then pick the closest title.",
}
EMPTY_HINT_KEYWORD = "Nothing found. Retry once with a single common keyword (a noun only, e.g. 'trứng'). If there is still nothing, call sys.ask_missing_info or stop."
EMPTY_HINT_PLACE = (
    "Nothing found. The place name comes from speech recognition and may be distorted: correct it to the most plausible real Vietnamese place "
    "name and retry ONCE (e.g. 'Hồ Tầy' is 'Hồ Tây'); never try a list of different cities or airports. If there is still nothing, call "
    "sys.ask_missing_info or stop."
)
BLOCKED_SEARCH = "this tool already found nothing twice: do not search again; call sys.ask_missing_info for the missing value or finish"
UNAVAILABLE_HINT = "This tool is not available for this user. Use only the available tools; if none can do the request, answer without calling tools."
DUPLICATE_ERROR = "this call was already made above; do not call it again"
INVALID_SUFFIX = " (the call was NOT executed, fix it)"


def system_prompt(sample: Dict[str, Any], examples: str = "") -> str:
    ctx = sample["context"]
    now = datetime.fromisoformat(ctx["current_time"])
    profile, loc = ctx.get("user_profile") or {}, ctx.get("location") or {}
    context = (
        f"CONTEXT:\n- Now: {ctx['current_time']} ({WEEKDAYS_EN[now.weekday()]}), timezone {ctx.get('timezone')}\n- Dates: {date_table(now)}\n"
        "- Weeks run Monday to Sunday: \"thứ X tuần sau\" is weekday X of the next week in the table\n"
        f"- User: {profile.get('name')}; home: {profile.get('home_address')}; work: {profile.get('work_address')}; "
        f"city: {profile.get('city')}; location: {loc.get('lat')},{loc.get('lng')}"
    )
    return f"{INTRO}\n\n{context}\n\n{RULES}\n\n{FEWSHOT}" + (f"\n\n{examples}" if examples else "")


def format_shots(examples: Sequence[Dict[str, Any]]) -> str:
    """Retrieved train samples as worked examples: the date and weekday they happened on, the previous user turn, the calls."""
    if not examples:
        return ""
    out = [SHOTS_HEAD]
    for i, sample in enumerate(examples, 1):
        now = datetime.fromisoformat(sample["context"]["current_time"])
        previous = [t["audio_text"] for t in sample.get("history", []) if t["role"] == "user"]
        had = list(dict.fromkeys(c["name"] for t in sample.get("history", []) for c in t.get("tool_calls") or []))
        head = f"[R{i}] Today is {now.date().isoformat()} ({WEEKDAYS_EN[now.weekday()]}). "
        if previous:
            head += f'Earlier user turn: "{previous[-1]}". '
        if had:
            head += f"The history already holds results of: {', '.join(had)}. "
        out.append(f'{head}User: "{sample["audio_text"]}"')
        calls = sample["label"]["tool_calls"]
        out += [f" → {c['name']} {json.dumps(c['arguments'], ensure_ascii=False)}" for c in calls]
        out.append(" → done." if calls else " → no tool call.")
    return "\n".join(out)

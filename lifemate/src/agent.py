from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from src.dates import date_hint
from src.examples import ExampleBank, format_examples
from src.llm import LLM, Prompt
from src.moneyguard import MoneyGuard
from src.optfilter import OptFilter
from src.rules import apply_rules, empty_hint, has_explicit_date, mail_request, offset_hint
from src.prompts import BLOCKED_SEARCH, DUPLICATE_ERROR, EMPTY_HINT, INVALID_SUFFIX, NUDGE, RECHECK, UNAVAILABLE_HINT, format_shots
from src.prompts import system_prompt as system_prompt_en
from src.timeguard import TimeGuard
from src.tools import available_tools, function_specs, installed_tool_names, observation

ASK_TOOL = "sys.ask_missing_info"
SYS_APP = (ASK_TOOL,)
WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")

# The original Vietnamese prompt, kept for comparison (AgentConfig.prompt = "vi"); the measured English one lives in src/prompts.py.
SYSTEM_RULES_VI = """Quy tắc:
1. Chỉ dùng tool trong danh sách. ID (contact_id, event_id, device_id, ...) phải lấy từ kết quả của tool đọc, không tự đoán.
2. Chỉ gọi những tool thật sự cần, mỗi lời gọi thừa đều bị trừ điểm. Không gọi tool hỏi giá / xem trước nếu người dùng không hỏi. Các lời gọi trong lượt hội thoại trước đã thực hiện xong, không lặp lại.
3. Tham số không bắt buộc: CHỈ truyền khi người dùng nói rõ giá trị đó. Không tự thêm note, label, repeat, location, type, room, address, payment, khoảng ngày... Tool đọc danh sách (list_events, get_status, list_bills, ...) gọi không kèm bộ lọc. Thời tiết ở thành phố của người dùng thì bỏ trống location.
4. Thiếu thông tin thì gọi sys.ask_missing_info(tool_name=<tool cần gọi>, params=[<tham số thiếu>]) rồi dừng, không hỏi bằng lời và không tự bịa giá trị. Các trường hợp: người dùng không nói số tiền / nội dung / thời gian bắt buộc; tìm liên hệ ra nhiều người trùng tên hoặc không ra ai (thiếu contact_id). Vẫn làm trước các phần khác của yêu cầu đã đủ thông tin.
5. Nếu không app nào đã cài làm được yêu cầu (ví dụ đặt khách sạn khi không có app khách sạn), không gọi tool nào và trả lời ngắn gọn.
6. Thời điểm dùng ISO 8601 có múi giờ, ví dụ 2026-11-28T09:00:00+07:00; ngày dạng YYYY-MM-DD. Nội dung tin nhắn / nhắc việc viết ngắn gọn, đúng ý người dùng.
7. Khi đã xong, trả lời người dùng một câu ngắn và không gọi thêm tool."""


@dataclass
class AgentConfig:
    max_steps: int = 8  # LLM calls per sample; gold never needs more than 6 tool calls
    time_limit: float = 25.0  # seconds for the agent loop, leaving room for ASR inside the 30 s rule
    run_reserve_tokens: int = 2048  # prompt room kept free for this run's tool results when trimming history
    n_examples: int = 3  # few-shot examples retrieved from the example bank (0 = none)
    prompt: str = "en"  # "en": English rules, 22-day date table, date hints (measured); "vi": the original Vietnamese prompt
    opt_filter: float = 0.2  # predict.py builds an OptFilter with this threshold from the example bank (0 = off)
    guards: bool = True  # plain-text question sent back once, tool-not-available and empty-result hints, stop when stuck
    block_repeats: bool = True  # an exact repeat of any executed call is skipped (False: only reads since the last write, the old rule)
    ask_ends_run: bool = False  # True: sys.ask_missing_info ends the sample (the old rule); gold keeps doing the other parts of the request
    rules: bool = True  # src/rules.py: contacts.search without query (mail draft, after an empty answer), no date range on list_events unless the request has a date, tool-specific empty hints, a tool is blocked after two empty answers
    timeguard: bool = True  # src/timeguard.py: the request states one clock time (or "N phút nữa") and the call has another: the call is fixed before it runs
    moneyguard: bool = True  # src/moneyguard.py: "(nếu) không đủ thì lấy tiết kiệm / ngân hàng": the paying account follows the balances the agent has read
    recheck_new: bool = True  # one second look (RECHECK) when the first answer has no tool call and an installed app has no labelled call in the example bank
    recheck: bool = False  # the same second look for every sample (measured: +0.22 public with v1, noise)
    opt_keep_said: bool = True  # the OptFilter keeps an optional argument whose value the user said word for word
    offset_hints: bool = False  # with rules: spell out "before / after N minutes" phrases in the request (measured: not a gain, 2 of 17 benchmark samples got worse)


@dataclass
class AgentResult:
    id: str
    tool_calls: List[Dict[str, Any]]
    state_hash: str
    stop_reason: str  # final | ask | stalled | max_steps | time | context | error: ...
    steps: int = 0
    elapsed: float = 0.0
    prompt_tokens: int = 0  # largest prompt sent to the LLM
    history_dropped: int = 0  # user turns of history cut to fit the context
    opt_dropped: List[str] = field(default_factory=list)  # optional arguments removed by the OptFilter, "tool.key"
    time_fixed: List[str] = field(default_factory=list)  # clock times rewritten by the TimeGuard, "tool.arg: old -> new"
    money_fixed: List[str] = field(default_factory=list)  # paying accounts rewritten by the MoneyGuard
    rechecked: int = 0  # second looks sent (RECHECK)
    nudged: int = 0  # plain-text questions sent back to the LLM
    blocked: int = 0  # calls refused because their tool had already answered nothing twice (config.rules)
    final_text: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)
    raw_outputs: List[str] = field(default_factory=list)  # model text of every step (empty for MockLLM)

    def submission_line(self) -> Dict[str, Any]:
        return {"id": self.id, "tool_calls": self.tool_calls, "state_hash": self.state_hash}


def system_prompt_vi(sample: Dict[str, Any], examples: str = "") -> str:
    ctx = sample["context"]
    now = ctx["current_time"]
    weekday = WEEKDAYS[datetime.fromisoformat(now).weekday()]
    profile = ctx.get("user_profile", {})
    loc = ctx.get("location") or {}
    lines = [
        "Bạn là trợ lý ảo trên điện thoại. Người dùng nói tiếng Việt; lời nói được phiên âm tự động nên có thể sai chính tả hoặc sai tên riêng. "
        "Hãy hoàn thành yêu cầu bằng cách gọi các tool được cung cấp.",
        "",
        "Ngữ cảnh:",
        f"- Thời điểm hiện tại: {now} ({weekday}), múi giờ {ctx.get('timezone', '')}",
        f"- Vị trí hiện tại: {loc.get('lat')}, {loc.get('lng')}",
        f"- Người dùng: {profile.get('name', '')}; nhà: {profile.get('home_address', '')}; nơi làm việc: {profile.get('work_address', '')}; thành phố: {profile.get('city', '')}",
        f"- App đã cài: {', '.join(ctx['installed_apps'])}",
        "",
        SYSTEM_RULES_VI,
    ]
    if examples:
        lines += ["", examples]
    return "\n".join(lines)


def assistant_message(calls: Sequence[Dict[str, Any]], text: str = "") -> Dict[str, Any]:
    msg: Dict[str, Any] = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = [{"type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or {}}} for c in calls]
    return msg


def tool_message(name: str, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"role": "tool", "name": name, "content": observation(result)}


def history_messages(sample: Dict[str, Any], transcripts: Dict[str, str]) -> List[Dict[str, Any]]:
    """Earlier turns as chat messages: user text, then assistant tool calls, their results and the assistant's reply."""
    messages: List[Dict[str, Any]] = []
    for turn in sample.get("history", []):
        if turn["role"] == "user":
            messages.append({"role": "user", "content": transcripts[turn["audio"]]})
            continue
        calls = turn.get("tool_calls") or []
        if calls:
            messages.append(assistant_message(calls))
            for call, result in zip(calls, turn.get("tool_results") or []):
                messages.append(tool_message(call["name"], result))
        messages.append(assistant_message([], turn.get("text", "")))
    return messages


def drop_oldest_exchange(history: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """History without its first user turn and everything the assistant did for it."""
    users = [i for i, m in enumerate(history) if m["role"] == "user"]
    return history[users[1] :] if len(users) > 1 else []


def call_key(name: str, arguments: Dict[str, Any]) -> str:
    return name + json.dumps(arguments, ensure_ascii=False, sort_keys=True)


_ASKING = re.compile(r"\?|(?:bạn|anh|chị|cô|chú|bác|em)\s+(?:có\s+)?muốn|cần biết|cho (?:em|tôi|mình) biết|nói rõ", re.I)
_CLOSING = re.compile(r"(?:cần|giúp|làm|muốn) gì (?:thêm|nữa)|còn gì (?:nữa|khác)", re.I)


def is_empty(result: Any) -> bool:
    """A successful look-up with nothing in it: {"ok": true, "contacts": []} or {"ok": true, "done": false, "message": "không tìm thấy ..."}."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return False
    if result.get("done") is False:
        return True
    lists = [v for v in result.values() if isinstance(v, list)]
    return bool(lists) and not any(lists)


def run_agent(
    sample: Dict[str, Any],
    llm: LLM,
    env: Any,
    specs: Dict[str, Dict[str, Any]],
    transcripts: Dict[str, str],
    config: Optional[AgentConfig] = None,
    bank: Optional[ExampleBank] = None,
    optf: Optional[OptFilter] = None,
    known_apps: Optional[set] = None,
) -> AgentResult:
    """Run the LLM tool loop on one sample. `env` is the sample's single ToolEnv; every executed call ends up in the submission.

    A call goes through, in this order: the OptFilter (rare optional arguments removed, so the chat, the log and the state all see the
    same call), the repeat check, `env.validate` (a rejected call is reported back to the LLM but never executed: it would count
    against precision), then `env.call`. With config.guards the loop also: sends a plain-text question back once (the LLM must use
    sys.ask_missing_info), lists the available tools when a missing one is called, adds a hint to empty look-up results (in the chat
    only, never in the logged result) and stops after two steps that executed nothing or four empty results from one tool.
    The TimeGuard (config.timeguard) and the MoneyGuard (config.moneyguard) rewrite a call right after the rules and right before it runs.
    `known_apps` = the apps with at least one labelled call in the example bank: with config.recheck_new, a sample that has any other app
    installed gets one RECHECK message when the model's first answer calls no tool.
    """
    config = config or AgentConfig()
    start = time.monotonic()
    result = AgentResult(sample["id"], [], "", "final")
    try:
        functions = function_specs(available_tools(sample, specs))
        available = [fn["function"]["name"] for fn in functions]
        examples = bank.top_k(sample, transcripts, config.n_examples) if bank and config.n_examples else []
        request_text = transcripts[sample["audio"]]
        spoken = request_text  # what the user said, before the date hints
        tguard = TimeGuard(sample["context"]["current_time"]) if config.timeguard else None
        mguard = MoneyGuard(spoken) if config.moneyguard else None
        recheck = config.recheck or (config.recheck_new and known_apps is not None
                                     and any(t.split(".")[0] not in known_apps for t in installed_tool_names(sample) if t not in SYS_APP))
        mail_req, explicit_date = mail_request(request_text), has_explicit_date(request_text)
        if config.prompt == "vi":
            system = {"role": "system", "content": system_prompt_vi(sample, format_examples(examples))}
        else:
            system = {"role": "system", "content": system_prompt_en(sample, format_shots(examples))}
            request_text += date_hint(request_text, datetime.fromisoformat(sample["context"]["current_time"]))
            if config.rules and config.offset_hints:
                request_text += offset_hint(request_text)
        request = {"role": "user", "content": request_text}
        history = history_messages(sample, transcripts)
        while history:
            prompt = Prompt(sample["id"], [system, *history, request], functions)
            if llm.count_tokens(prompt) <= llm.prompt_budget - config.run_reserve_tokens:
                break
            history = drop_oldest_exchange(history)
            result.history_dropped += 1
        messages = [system, *history, request]
        seen: set = set()  # executed calls that must not run again
        stall, empties = 0, Counter()

        result.stop_reason = "max_steps"
        for step in range(config.max_steps):
            if time.monotonic() - start > config.time_limit:
                result.stop_reason = "time"
                break
            prompt = Prompt(sample["id"], list(messages), functions)
            tokens = llm.count_tokens(prompt)
            result.prompt_tokens = max(result.prompt_tokens, tokens)
            if tokens > llm.prompt_budget:
                result.stop_reason = "context"
                break
            reply = llm.generate(prompt)
            result.steps = step + 1
            if reply.raw:
                result.raw_outputs.append(reply.raw)
            if not reply.tool_calls:
                if recheck and not result.rechecked and step == 0 and step + 1 < config.max_steps:  # no tool at all on the first step: point at the tool list once
                    result.rechecked = 1
                    messages += [assistant_message([], reply.text), {"role": "user", "content": RECHECK}]
                    continue
                asked_before = any(c["name"] == ASK_TOOL for c in env.get_tool_calls())
                if (config.guards and not result.nudged and not asked_before and step + 1 < config.max_steps
                        and _ASKING.search(reply.text) and not _CLOSING.search(reply.text)):
                    result.nudged += 1  # a plain-text question is not an ask: send it back once
                    messages += [assistant_message([], reply.text), {"role": "user", "content": NUDGE}]
                    continue
                result.stop_reason = "final"
                result.final_text = reply.text
                break

            if optf is not None:
                for call in reply.tool_calls:
                    if isinstance(call.get("arguments"), dict):
                        result.opt_dropped += optf.apply(call, spoken if config.opt_keep_said else None)
            if config.rules:
                for call in reply.tool_calls:
                    apply_rules(call, mail_req, explicit_date, empties)
            if tguard:  # the request states a clock time and the call has another
                for call in reply.tool_calls:
                    result.time_fixed += tguard.apply(call, spoken)
            messages.append(assistant_message(reply.tool_calls, reply.text))
            asked, executed = False, 0
            for call in reply.tool_calls:
                name = str(call.get("name") or "")
                arguments = call.get("arguments")
                chat: Dict[str, Any]
                if not isinstance(arguments, dict):
                    status, output = "invalid", {"ok": False, "error": "arguments must be a JSON object"}
                elif call_key(name, arguments) in seen:
                    status, output = "duplicate", {"ok": False, "error": DUPLICATE_ERROR}
                elif config.rules and empties[name] >= 2:
                    status, output = "blocked", {"ok": False, "error": BLOCKED_SEARCH}
                    result.blocked += 1
                else:
                    if mguard:  # just before it runs, so the balances read earlier in this step are in the log
                        result.money_fixed += mguard.apply(call, [e for e in result.events if e["status"] == "executed"])
                    check = env.validate(name, arguments)
                    if not check["ok"]:
                        status, output = "invalid", {"ok": False, "error": check["error"] + INVALID_SUFFIX}
                    else:
                        status, output = "executed", env.call(name, arguments)
                        executed += 1
                        if config.block_repeats or specs.get(name, {}).get("kind") == "read":
                            seen.add(call_key(name, arguments))
                        if not config.block_repeats and specs.get(name, {}).get("kind") != "read":
                            seen.clear()
                chat = output
                if config.guards:
                    if status == "invalid" and ("không thuộc app đã cài" in output["error"] or "không có trong catalog" in output["error"]):
                        chat = {**output, "available_tools": available, "hint": UNAVAILABLE_HINT}
                    elif status == "executed" and is_empty(output):
                        empties[name] += 1
                        chat = {**output, "hint": empty_hint(name) if config.rules else EMPTY_HINT}
                result.events.append({"step": step, "name": name, "arguments": arguments, "status": status, "result": output})
                messages.append(tool_message(name, chat))
                if status == "executed" and name == ASK_TOOL:
                    asked = True
                    if config.ask_ends_run:
                        break  # waiting for the user: later calls in the same reply are dropped
            if asked and config.ask_ends_run:
                result.stop_reason = "ask"
                break
            if config.guards:
                stall = stall + 1 if not executed else 0  # a step that only repeated or got rejected
                if stall >= 2 or max(empties.values(), default=0) >= 4:  # lost: stop instead of burning the step cap
                    result.stop_reason = "stalled"
                    break
    except Exception as e:  # one broken sample must not stop a whole run; the calls already made still stand
        result.stop_reason = f"error: {type(e).__name__}: {e}"
    result.tool_calls = env.get_tool_calls()
    result.state_hash = env.get_state_hash()
    result.elapsed = time.monotonic() - start
    return result

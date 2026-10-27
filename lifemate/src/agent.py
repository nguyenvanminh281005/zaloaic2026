from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from src.examples import ExampleBank, format_examples
from src.llm import LLM, Prompt
from src.tools import available_tools, function_specs, to_json

ASK_TOOL = "sys.ask_missing_info"
WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")

SYSTEM_RULES = """Quy tắc:
1. Chỉ dùng tool trong danh sách. ID (contact_id, event_id, device_id, ...) phải lấy từ kết quả của tool đọc, không tự đoán.
2. Chỉ gọi những tool thật sự cần, mỗi lời gọi thừa đều bị trừ điểm. Không gọi tool hỏi giá / xem trước nếu người dùng không hỏi. Các lời gọi trong lượt hội thoại trước đã thực hiện xong, không lặp lại.
3. Tham số không bắt buộc: CHỈ truyền khi người dùng nói rõ giá trị đó. Không tự thêm note, label, repeat, location, type, room, address, payment, khoảng ngày... Tool đọc danh sách (list_events, get_status, list_bills, ...) gọi không kèm bộ lọc. Thời tiết ở thành phố của người dùng thì bỏ trống location.
4. Thiếu thông tin thì gọi sys.ask_missing_info(tool_name=<tool cần gọi>, params=[<tham số thiếu>]) rồi dừng, không hỏi bằng lời và không tự bịa giá trị. Các trường hợp: người dùng không nói số tiền / nội dung / thời gian bắt buộc; tìm liên hệ ra nhiều người trùng tên hoặc không ra ai (thiếu contact_id). Vẫn làm trước các phần khác của yêu cầu đã đủ thông tin.
5. Nếu không app nào đã cài làm được yêu cầu (ví dụ đặt khách sạn khi không có app khách sạn), không gọi tool nào và trả lời ngắn gọn.
6. Thời điểm dùng ISO 8601 có múi giờ, ví dụ 2026-11-28T09:00:00+07:00; ngày dạng YYYY-MM-DD. Nội dung tin nhắn / nhắc việc viết ngắn gọn, đúng ý người dùng.
7. Khi đã xong, trả lời người dùng một câu ngắn và không gọi thêm tool."""


@dataclass
class AgentConfig:
    max_steps: int = 10  # LLM calls per sample; gold never needs more than 6 tool calls
    time_limit: float = 25.0  # seconds for the agent loop, leaving room for ASR inside the 30 s rule
    run_reserve_tokens: int = 2048  # prompt room kept free for this run's tool results when trimming history
    n_examples: int = 3  # few-shot examples retrieved from the example bank (0 = none)


@dataclass
class AgentResult:
    id: str
    tool_calls: List[Dict[str, Any]]
    state_hash: str
    stop_reason: str  # final | ask | max_steps | time | context | error: ...
    steps: int = 0
    elapsed: float = 0.0
    prompt_tokens: int = 0  # largest prompt sent to the LLM
    history_dropped: int = 0  # user turns of history cut to fit the context
    final_text: str = ""
    events: List[Dict[str, Any]] = field(default_factory=list)
    raw_outputs: List[str] = field(default_factory=list)  # model text of every step (empty for MockLLM)

    def submission_line(self) -> Dict[str, Any]:
        return {"id": self.id, "tool_calls": self.tool_calls, "state_hash": self.state_hash}


def system_prompt(sample: Dict[str, Any], examples: str = "") -> str:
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
        SYSTEM_RULES,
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
    return {"role": "tool", "name": name, "content": to_json(result)}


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


def run_agent(
    sample: Dict[str, Any],
    llm: LLM,
    env: Any,
    specs: Dict[str, Dict[str, Any]],
    transcripts: Dict[str, str],
    config: Optional[AgentConfig] = None,
    bank: Optional[ExampleBank] = None,
) -> AgentResult:
    """Run the LLM tool loop on one sample. `env` is the sample's single ToolEnv; every executed call ends up in the submission.

    A call is schema-checked with env.validate first: a rejected call is reported back to the LLM but never executed (it would
    count against precision). An exact repeat of a read call with no write in between is skipped the same way; repeated
    writes are kept, since gold does repeat them (redeeming the same reward twice).
    """
    config = config or AgentConfig()
    start = time.monotonic()
    result = AgentResult(sample["id"], [], "", "final")
    try:
        functions = function_specs(available_tools(sample, specs))
        shots = format_examples(bank.top_k(sample, transcripts, config.n_examples)) if bank and config.n_examples else ""
        system = {"role": "system", "content": system_prompt(sample, shots)}
        request = {"role": "user", "content": transcripts[sample["audio"]]}
        history = history_messages(sample, transcripts)
        while history:
            prompt = Prompt(sample["id"], [system, *history, request], functions)
            if llm.count_tokens(prompt) <= llm.prompt_budget - config.run_reserve_tokens:
                break
            history = drop_oldest_exchange(history)
            result.history_dropped += 1
        messages = [system, *history, request]
        reads_done: set = set()  # read calls executed since the last write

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
                result.stop_reason = "final"
                result.final_text = reply.text
                break

            messages.append(assistant_message(reply.tool_calls, reply.text))
            asked = False
            for call in reply.tool_calls:
                name = str(call.get("name") or "")
                arguments = call.get("arguments")
                if not isinstance(arguments, dict):
                    status, output = "invalid", {"ok": False, "error": "arguments phải là một JSON object"}
                elif call_key(name, arguments) in reads_done:
                    status, output = "duplicate", {"ok": False, "error": "lời gọi đọc này đã thực hiện ở bước trước, dùng lại kết quả cũ"}
                else:
                    check = env.validate(name, arguments)
                    if not check["ok"]:
                        status, output = "invalid", {"ok": False, "error": check["error"]}
                    else:
                        status, output = "executed", env.call(name, arguments)
                        if specs.get(name, {}).get("kind") == "read":
                            reads_done.add(call_key(name, arguments))
                        else:
                            reads_done.clear()
                result.events.append({"step": step, "name": name, "arguments": arguments, "status": status, "result": output})
                messages.append(tool_message(name, output))
                if status == "executed" and name == ASK_TOOL:
                    asked = True
                    break  # waiting for the user: later calls in the same reply are dropped
            if asked:
                result.stop_reason = "ask"
                break
    except Exception as e:  # one broken sample must not stop a whole run; the calls already made still stand
        result.stop_reason = f"error: {type(e).__name__}: {e}"
    result.tool_calls = env.get_tool_calls()
    result.state_hash = env.get_state_hash()
    result.elapsed = time.monotonic() - start
    return result

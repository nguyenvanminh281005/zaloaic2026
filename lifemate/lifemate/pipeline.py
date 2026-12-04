"""Voice in, actions out: ASR -> agent loop -> tool calls on a ToolEnv, with the conversation kept across requests.

The agent sees each request exactly as it saw a competition sample (same context, history format and prompt), so the
fine-tuned model runs on the prompts it was trained on.
"""
from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from lifemate.agent import AgentConfig, AgentResult, ExampleBank, OptFilter, run_agent
from lifemate.agent.backends import LLM, Prompt
from lifemate.asr import ASR
from lifemate.tools import ToolEnv


RESPONDER_SYSTEM = (
    "Bạn là LifeMate, trợ lý giọng nói tiếng Việt. Bạn xưng \"em\" và gọi người dùng là \"{address}\".\n"
    "Các thao tác bên dưới ĐÃ được thực hiện xong trên điện thoại. Hãy nói lại với người dùng bằng 1–2 câu ngắn, tự nhiên:\n"
    "- Nếu người dùng hỏi thông tin (thời tiết, lịch, số dư, giá...), trả lời đúng nội dung có trong kết quả, chỉ những mục khớp câu hỏi (ví dụ đúng ngày được hỏi).\n"
    "- Nếu đã thay đổi gì (đặt, gửi, bật, tắt, thêm...), xác nhận ngắn gọn việc đã làm.\n"
    "- Nếu có sys.ask_missing_info, hỏi lại đúng thông tin còn thiếu.\n"
    "- Nếu không có thao tác nào: lời chào / cảm ơn / trò chuyện thì đáp lại thân thiện; còn yêu cầu mà các app không làm được thì nói em chưa làm được việc này.\n"
    "Không bịa thêm điều gì ngoài kết quả."
)
WEEKDAYS_VI = ("thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật")
ADDRESS_WORDS = ("anh", "chị", "cô", "chú", "bác", "em", "ông", "bà")


SMALL_TALK = re.compile(r"^\W*(?:dạ\s+)?(?:cảm ơn|cám ơn|thank|chào|xin chào|tạm biệt|bye|ok|oke|được rồi|giỏi|hay quá|tuyệt)", re.I)


def small_talk_reply(text: str, address: str) -> str:
    t = text.lower()
    if "chào" in t and "tạm biệt" not in t:
        return f"Dạ em chào {address}! {address.capitalize()} cần em giúp gì ạ?"
    if "tạm biệt" in t or "bye" in t:
        return f"Dạ, chào {address}, hẹn gặp lại ạ!"
    return f"Dạ, không có gì ạ! {address.capitalize()} cần gì cứ nói em nhé."


def address_of(name: str) -> str:
    """How to call the user: the kinship word of the profile name ("Anh Nam" -> "anh"), else the name."""
    first = (name or "").split(" ")[0].lower()
    return first if first in ADDRESS_WORDS else (name or "bạn")


def clock_text(iso: str) -> str:
    now = datetime.fromisoformat(iso)
    tomorrow = now + timedelta(days=1)
    return (f"Bây giờ là {now:%H:%M} {WEEKDAYS_VI[now.weekday()]} {now:%d/%m/%Y} (hôm nay {now:%Y-%m-%d}, "
            f"ngày mai {WEEKDAYS_VI[tomorrow.weekday()]} {tomorrow:%Y-%m-%d}).")


def describe_events(events: List[Dict[str, Any]], limit: int = 1500) -> str:
    lines = []
    for e in events:
        if e["status"] != "executed":
            continue
        args = json.dumps(e["arguments"], ensure_ascii=False)
        r = e["result"]
        failed = f" (KHÔNG thành công: {r.get('message', '')})" if isinstance(r, dict) and r.get("done") is False else ""
        lines.append(f"- {e['name']} {args}{failed} → {json.dumps(r, ensure_ascii=False)[:limit]}")
    return "\n".join(lines) or "(không có thao tác nào)"


@dataclass
class Turn:
    """One request and what the agent did for it. `reply` is the spoken answer (VoiceAgent.respond), separate from the agent loop."""

    text: str
    result: AgentResult
    asr_seconds: float = 0.0
    agent_seconds: float = 0.0
    reply: str = ""


@dataclass
class Conversation:
    """Earlier turns, replayed to the agent as `history` in the competition's sample format.

    The assistant text of a turn is its spoken reply when there is one: in the training data that text is a real sentence
    ("Anh muốn chuyển cho Minh bao nhiêu ạ?"), which is what tells the model a question is still open."""

    turns: List[Turn] = field(default_factory=list)
    max_turns: int = 4

    def sample(self, context: Dict[str, Any], text: str) -> tuple:
        """(sample, transcripts) for run_agent: earlier user turns and assistant actions, then the new request."""
        history: List[Dict[str, Any]] = []
        transcripts: Dict[str, str] = {}
        for i, turn in enumerate(self.turns[-self.max_turns :]):
            key = f"turn_{i}"
            transcripts[key] = turn.text
            executed = [e for e in turn.result.events if e["status"] == "executed"]
            history.append({"role": "user", "audio": key})
            history.append({"role": "assistant", "tool_calls": [{"name": e["name"], "arguments": e["arguments"]} for e in executed],
                            "tool_results": [e["result"] for e in executed], "text": turn.reply or turn.result.final_text})
        transcripts["request"] = text
        return {"id": "demo", "audio": "request", "context": context, "history": history}, transcripts


class VoiceAgent:
    """The full system. `asr` may be None when only text requests are sent."""

    def __init__(self, llm: LLM, specs: Dict[str, Dict[str, Any]], asr: Optional[ASR] = None, config: Optional[AgentConfig] = None,
                 bank: Optional[ExampleBank] = None, optf: Optional[OptFilter] = None):
        self.llm, self.specs, self.asr = llm, specs, asr
        self.config = config or AgentConfig()
        self.bank, self.optf = bank, optf

    def transcribe(self, audio: np.ndarray) -> tuple:
        if self.asr is None:
            raise RuntimeError("no ASR model loaded")
        start = time.monotonic()
        text = self.asr.transcribe([audio])[0]
        return text, time.monotonic() - start

    def handle(self, text: str, context: Dict[str, Any], env: ToolEnv, conversation: Optional[Conversation] = None,
               on_event: Optional[Callable[[Dict[str, Any]], None]] = None, respond: bool = False) -> Turn:
        """Run the agent on one request; with `respond`, also write the spoken answer."""
        conversation = conversation if conversation is not None else Conversation()
        sample, transcripts = conversation.sample(context, text)
        start = time.monotonic()
        result = run_agent(sample, self.llm, env, self.specs, transcripts, self.config, self.bank, self.optf, on_event=on_event)
        turn = Turn(text, result, agent_seconds=time.monotonic() - start)
        if respond:
            turn.reply = self.respond(text, result, context)
        conversation.turns.append(turn)
        return turn

    def respond(self, text: str, result: AgentResult, context: Dict[str, Any]) -> str:
        """One or two Vietnamese sentences about what was done. The agent's own final text is kept when this fails."""
        address = address_of(context.get("user_profile", {}).get("name", ""))
        if not result.events and SMALL_TALK.search(text):  # the fine-tuned model has no small talk; a fixed answer is enough
            return small_talk_reply(text, address)
        messages = [{"role": "system", "content": RESPONDER_SYSTEM.format(address=address)},
                    {"role": "user", "content": f"{clock_text(context['current_time'])}\nNgười dùng nói: \"{text}\"\n"
                                                f"Thao tác đã làm và kết quả:\n{describe_events(result.events)}"}]
        prefix = ""
        if self.llm.supports_prefill:  # the fine-tuned model answers "Xong." out of habit; starting its sentence breaks that
            prefix = "Dạ,"
            messages.append({"role": "assistant", "content": prefix})
        try:
            reply = self.llm.generate(Prompt("reply", messages, []))
            text = reply.text.strip()
            return f"{prefix} {text}".strip() if text else result.final_text
        except Exception:
            return result.final_text

    def handle_audio(self, audio: np.ndarray, context: Dict[str, Any], env: ToolEnv, conversation: Optional[Conversation] = None,
                     on_event: Optional[Callable[[Dict[str, Any]], None]] = None, respond: bool = False) -> Turn:
        text, seconds = self.transcribe(audio)
        if on_event:
            on_event({"type": "transcript", "text": text, "seconds": seconds})
        turn = self.handle(text, context, env, conversation, on_event, respond)
        turn.asr_seconds = seconds
        return turn

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lifemate.agent.backends import LLM, Prompt, Reply
from lifemate.agent.backends.api import from_wire, to_wire
from lifemate.data import DEFAULT_ROOT


def test_api_wire_round_trip():
    tools = [{"type": "function", "function": {"name": "sms.send", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
    messages = [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "nhắn mẹ"},
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "contacts.search", "arguments": {"query": "mẹ"}}},
                                                           {"type": "function", "function": {"name": "alarm.list", "arguments": {}}}]},
        {"role": "tool", "name": "contacts.search", "content": "{}"},
        {"role": "tool", "name": "alarm.list", "content": "[]"},
    ]
    wire = to_wire(Prompt("x", messages, tools))
    assert wire["tools"][0]["function"]["name"] == "sms__send"
    calls = wire["messages"][2]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["contacts__search", "alarm__list"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"query": "mẹ"}
    assert wire["messages"][2]["content"] is None
    assert [m["tool_call_id"] for m in wire["messages"][3:]] == [c["id"] for c in calls]

    reply = from_wire({"content": None, "tool_calls": [{"function": {"name": "sms__send", "arguments": '{"content": "hi"}'}},
                                                       {"function": {"name": "sms__send", "arguments": "not json"}}]})
    assert reply.tool_calls == [{"name": "sms.send", "arguments": {"content": "hi"}}, {"name": "sms.send", "arguments": "not json"}]
    assert reply.text == ""
    ask = from_wire({"tool_calls": [{"function": {"name": "sys__ask_missing_info", "arguments": '{"tool_name": "ewallet__transfer", "params": ["amount"]}'}}]})
    assert ask.tool_calls[0] == {"name": "sys.ask_missing_info", "arguments": {"tool_name": "ewallet.transfer", "params": ["amount"]}}


def test_reply_helpers():
    from lifemate.pipeline import SMALL_TALK, address_of, clock_text, describe_events

    assert address_of("Anh Nam") == "anh" and address_of("Chị Lan") == "chị" and address_of("Linh") == "Linh"
    assert "ngày mai thứ Năm 2026-11-26" in clock_text("2026-11-25T15:10:00+07:00")
    assert SMALL_TALK.search("Dạ cảm ơn nhiều ạ") and not SMALL_TALK.search("chuyển tiền cho Tuấn")
    text = describe_events([{"status": "executed", "name": "ewallet.transfer", "arguments": {"amount": 1},
                             "result": {"ok": True, "done": False, "message": "số dư không đủ"}},
                            {"status": "invalid", "name": "x.y", "arguments": {}, "result": {}}])
    assert "KHÔNG thành công: số dư không đủ" in text and "x.y" not in text


class ScriptedLLM(LLM):
    """Answers each step from a fixed list of replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt: Prompt) -> Reply:
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else Reply(text="Xong.")


@pytest.mark.skipif(not (DEFAULT_ROOT / "train").is_dir(), reason="needs ../data/lifemate")
def test_voice_agent_keeps_state_and_history(tmp_path: Path):
    import subprocess
    import sys

    from lifemate.data import load_catalog, tool_specs
    from lifemate.pipeline import Conversation, VoiceAgent
    from lifemate.tools.sandbox import World

    world_path = tmp_path / "world.json"
    subprocess.run([sys.executable, "scripts/build_demo_world.py", "--out", str(world_path)], check=True, capture_output=True)
    world = World.load(world_path)
    specs = tool_specs(load_catalog(DEFAULT_ROOT, "train"))
    off = Reply(tool_calls=[{"name": "smart_home.light_set", "arguments": {"device_id": "light_living", "power": "off"}}])
    llm = ScriptedLLM([off, Reply(text="Đã tắt đèn."), Reply(text="Đèn đang tắt.")])
    agent = VoiceAgent(llm, specs)
    conv = Conversation()

    turn = agent.handle("tắt đèn phòng khách", world.context, world.env(), conv)
    assert turn.result.tool_calls == [off.tool_calls[0]]
    assert turn.result.final_text == "Đã tắt đèn."
    light = next(d for d in world.state()["smart_home"]["devices"] if d["id"] == "light_living")
    assert light["state"]["power"] == "off"

    turn2 = agent.handle("đèn tắt chưa", world.context, world.env(), conv)
    assert turn2.result.tool_calls == []  # only this request's calls
    roles = [m["role"] for m in llm.prompts[-1].messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]  # turn 1 replayed as history

    world.reset()
    light = next(d for d in world.state()["smart_home"]["devices"] if d["id"] == "light_living")
    assert light["state"]["power"] == "on"

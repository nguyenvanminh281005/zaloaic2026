from __future__ import annotations

import json

from lifemate.agent.loop import assistant_message, tool_message
from lifemate.agent.backends import parse_reply, text_mode_messages
from lifemate.agent.specs import function_spec

FUNCTIONS = [
    function_spec(
        {
            "name": "smart_home.light_set",
            "description": "Bật/tắt đèn",
            "parameters": {
                "properties": {"device_id": {"type": "string"}, "power": {"type": "string", "enum": ["on", "off"]}, "brightness": {"type": "integer"}},
                "required": ["device_id"],
            },
        }
    ),
    function_spec({"name": "calendar.create_event", "description": "Tạo sự kiện", "parameters": {"properties": {"title": {"type": "string"}, "attendees": {"type": "array", "items": {"type": "string"}}}, "required": ["title"]}}),
]


def test_parse_hermes_json_calls() -> None:
    raw = 'Để tôi bật đèn.\n<tool_call>\n{"name": "smart_home.light_set", "arguments": {"device_id": "light_01", "brightness": 70}}\n</tool_call>\n<tool_call>{"name": "calendar.create_event", "arguments": "{\\"title\\": \\"họp\\"}"}</tool_call><|im_end|>'
    reply = parse_reply(raw, FUNCTIONS)
    assert reply.tool_calls == [
        {"name": "smart_home.light_set", "arguments": {"device_id": "light_01", "brightness": 70}},
        {"name": "calendar.create_event", "arguments": {"title": "họp"}},
    ]
    assert reply.text == "Để tôi bật đèn." and reply.raw == raw


def test_parse_qwen35_xml_calls_with_types() -> None:
    raw = (
        "<tool_call>\n<function=smart_home.light_set>\n<parameter=device_id>\nlight_01\n</parameter>\n<parameter=brightness>\n70\n</parameter>\n</function>\n</tool_call>"
        '\n<tool_call>\n<function=calendar.create_event>\n<parameter=title>\nĐi chợ\nmua rau\n</parameter>\n<parameter=attendees>\n["c_01", "c_02"]\n</parameter>\n</function>\n</tool_call>'
    )
    reply = parse_reply(raw, FUNCTIONS)
    assert reply.tool_calls == [
        {"name": "smart_home.light_set", "arguments": {"device_id": "light_01", "brightness": 70}},
        {"name": "calendar.create_event", "arguments": {"title": "Đi chợ\nmua rau", "attendees": ["c_01", "c_02"]}},
    ]
    assert reply.text == ""


def test_parse_drops_think_broken_blocks_and_keeps_answer() -> None:
    reply = parse_reply("<think>\nnghĩ <tool_call>{}</tool_call>\n</think>\n\nXin lỗi, tôi không làm được việc này.", FUNCTIONS)
    assert reply.tool_calls == [] and reply.text == "Xin lỗi, tôi không làm được việc này."
    assert parse_reply("<tool_call>{not json</tool_call>", FUNCTIONS).tool_calls == []
    # a reply cut by max_new_tokens before </tool_call> is still parsed
    assert parse_reply('<tool_call>{"name": "smart_home.light_set", "arguments": {"device_id": "x"}}', FUNCTIONS).tool_calls[0]["arguments"] == {"device_id": "x"}


def test_text_mode_flattens_tools_calls_and_results() -> None:
    call = {"name": "smart_home.light_set", "arguments": {"device_id": "light_01"}}
    messages = [
        {"role": "system", "content": "Bạn là trợ lý."},
        {"role": "user", "content": "tắt đèn"},
        assistant_message([call, call]),
        tool_message("smart_home.light_set", {"ok": True}),
        tool_message("smart_home.light_set", {"ok": True}),
    ]
    out = text_mode_messages(messages, FUNCTIONS)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "user"]
    assert "device_id*: string" in out[0]["content"]
    assert out[2]["content"].count("<tool_call>") == 2
    assert json.loads(out[2]["content"].split("<tool_call>")[1].split("</tool_call>")[0]) == call
    assert out[3]["content"].count("<tool_response>") == 2
    assert parse_reply(out[2]["content"], FUNCTIONS).tool_calls == [call, call]  # what the model is taught to write parses back

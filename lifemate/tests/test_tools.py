from __future__ import annotations

from lifemate.agent.specs import OBS_CHARS, available_tools, compact_tool, estimate_tokens, function_spec, installed_tool_names, observation

SPECS = {
    "contacts.update": {
        "name": "contacts.update",
        "kind": "write",
        "description": "Sửa số/email liên hệ",
        "parameters": {
            "type": "object",
            "properties": {
                "contact_id": {"type": "string", "description": "ID liên hệ, lấy từ contacts.search", "x-ref": "contacts.contacts"},
                "phone": {"type": "string"},
                "email": {"type": "string", "x-match": "fuzzy"},
            },
            "required": ["contact_id"],
            "x-one-of": [["phone"], ["email"]],
        },
        "returns": "",
    },
    "contacts.search": {"name": "contacts.search", "kind": "read", "description": "Tìm liên hệ", "parameters": {"properties": {"query": {"type": "string"}}, "required": ["query"]}, "returns": "contacts[]"},
    "sys.ask_missing_info": {"name": "sys.ask_missing_info", "kind": "meta", "description": "Báo tham số thiếu", "parameters": {"properties": {}, "required": []}, "returns": ""},
    "sms.send": {"name": "sms.send", "kind": "write", "description": "Gửi SMS", "parameters": {"properties": {}, "required": []}, "returns": ""},
}
SAMPLE = {"context": {"installed_apps": {"contacts": {"tools": ["contacts.search", "contacts.update"]}}}}


def test_available_tools_follow_installed_apps_plus_sys() -> None:
    assert installed_tool_names(SAMPLE) == ["contacts.search", "contacts.update", "sys.ask_missing_info"]
    assert [t["name"] for t in available_tools(SAMPLE, SPECS)] == ["contacts.search", "contacts.update", "sys.ask_missing_info"]


def test_function_spec_drops_scorer_keys_and_states_one_of() -> None:
    fn = function_spec(SPECS["contacts.update"])["function"]
    assert fn["name"] == "contacts.update"
    assert fn["description"] == "Sửa số/email liên hệ (requires one of: phone / email)"
    assert "x-one-of" not in fn["parameters"]
    assert all(not k.startswith("x-") for p in fn["parameters"]["properties"].values() for k in p)
    assert fn["parameters"]["required"] == ["contact_id"]
    assert function_spec(SPECS["contacts.search"])["function"]["description"] == "Tìm liên hệ"  # `returns` is not added: the SFT model never saw it


def test_observation_is_plain_json_cut_at_the_limit() -> None:
    assert observation({"ok": True, "items": ["đ"]}) == '{"ok": true, "items": ["đ"]}'
    assert len(observation({"text": "x" * 10 * OBS_CHARS})) == OBS_CHARS


def test_compact_tool_marks_required() -> None:
    text = compact_tool(function_spec(SPECS["contacts.update"]))
    assert text.splitlines()[0].startswith("- contacts.update:")
    assert "contact_id*: string" in text and "phone: string" in text


def test_estimate_tokens_grows_with_prompt() -> None:
    short = estimate_tokens([{"role": "user", "content": "bật đèn"}])
    long = estimate_tokens([{"role": "user", "content": "bật đèn " * 100}], [function_spec(SPECS["contacts.update"])])
    assert 0 < short < long

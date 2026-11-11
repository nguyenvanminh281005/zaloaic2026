from __future__ import annotations

from typing import Any, Dict

from src.optfilter import OptFilter

SPECS: Dict[str, Dict[str, Any]] = {
    "app.send": {"parameters": {"properties": {"to": {}, "phone": {}, "text": {}, "note": {}}, "required": ["text"], "x-one-of": [["to"], ["phone"]]}},
    "app.rare": {"parameters": {"properties": {"a": {}, "b": {}}, "required": []}},
}


def sample(name: str, **arguments: Any) -> Dict[str, Any]:
    return {"label": {"tool_calls": [{"name": name, "arguments": arguments}]}}


def build(threshold: float = 0.2, min_calls: int = 10) -> OptFilter:
    # app.send: 12 calls, `note` in 1 of them (8%), `to` in all; app.rare: only 3 calls
    bank = [sample("app.send", to="c_1", text="x") for _ in range(11)] + [sample("app.send", to="c_1", text="x", note="n")]
    bank += [sample("app.rare", a=1) for _ in range(3)]
    return OptFilter(bank, SPECS, threshold, min_calls)


def test_rare_optional_arguments_are_dropped_and_reported() -> None:
    call = {"name": "app.send", "arguments": {"to": "c_1", "text": "hi", "note": "n"}}
    assert build().apply(call) == ["app.send.note"]
    assert call["arguments"] == {"to": "c_1", "text": "hi"}


def test_required_and_x_one_of_arguments_are_never_dropped() -> None:
    call = {"name": "app.send", "arguments": {"phone": "09123456785", "text": "hi"}}  # `phone` is in no gold call but is part of x-one-of
    assert build(threshold=1.0).apply(call) == []
    assert call["arguments"] == {"phone": "09123456785", "text": "hi"}


def test_tools_with_too_few_calls_and_unknown_tools_are_left_alone() -> None:
    rare = {"name": "app.rare", "arguments": {"a": 1, "b": 2}}
    assert build().apply(rare) == [] and rare["arguments"] == {"a": 1, "b": 2}
    assert build().apply({"name": "new.tool", "arguments": {"x": 1}}) == []
    assert build().apply({"name": "app.send", "arguments": "not a dict"}) == []


def test_threshold_decides() -> None:
    call = {"name": "app.send", "arguments": {"to": "c_1", "text": "hi", "note": "n"}}
    assert build(threshold=0.05).apply(call) == []  # 8% is above 5%


def test_a_value_the_user_said_is_kept() -> None:
    call = {"name": "app.send", "arguments": {"to": "c_1", "text": "hi", "note": "họp lúc chín giờ"}}
    assert build().apply(call, "Nhắn cho Lan, ghi chú họp lúc chín giờ") == []  # said word for word: stays although gold rarely passes `note`
    assert call["arguments"]["note"] == "họp lúc chín giờ"
    call = {"name": "app.send", "arguments": {"to": "c_1", "text": "hi", "note": "n"}}
    assert build().apply(call, "Nhắn cho Lan") == ["app.send.note"]  # not said: dropped as before

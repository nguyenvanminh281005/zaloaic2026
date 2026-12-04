"""Demo server replay mode: a run recorded with serve/record.py plays back and re-executes its tool calls on a fresh household."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lifemate.agent.backends import Reply
from lifemate.data import DEFAULT_ROOT
from tests.test_pipeline import ScriptedLLM

pytestmark = pytest.mark.skipif(not (DEFAULT_ROOT / "train").is_dir(), reason="needs ../data/lifemate")
pytest.importorskip("fastapi")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "serve"))


def light(state, device="light_living"):
    return next(d for d in state["smart_home"]["devices"] if d["id"] == device)["state"]["power"]


def test_record_then_replay(tmp_path: Path):
    from app import Replay
    from record import record

    from lifemate.data import load_catalog, tool_specs
    from lifemate.pipeline import VoiceAgent

    world = tmp_path / "world.json"
    subprocess.run([sys.executable, "scripts/build_demo_world.py", "--out", str(world)], check=True, capture_output=True)
    calls = [{"name": "smart_home.get_status", "arguments": {}},
             {"name": "smart_home.light_set", "arguments": {"device_id": "light_living", "power": "off"}}]
    llm = ScriptedLLM([Reply(tool_calls=calls[:1]), Reply(tool_calls=calls[1:]), Reply(text="Xong."), Reply(text="Em đã tắt đèn phòng khách.")])
    agent = VoiceAgent(llm, tool_specs(load_catalog(DEFAULT_ROOT, "train")))
    item = record(agent, world, DEFAULT_ROOT, "Tắt đèn phòng khách")
    types = [e["type"] for e in item["events"]]
    assert types[0] == "transcript" and types[-1] == "done" and types.count("call") == 2
    assert all("t" in e for e in item["events"])
    path = tmp_path / "replay.json"
    path.write_text(json.dumps({"llm": "scripted", "items": [item]}, ensure_ascii=False), encoding="utf-8")

    demo = Replay(path, world, DEFAULT_ROOT, speed=1000)
    sid, s = demo.session(None)
    assert demo.info(s)["mode"] == "replay" and demo.info(s)["examples"] == ["Tắt đèn phòng khách"]
    s.world.env().call("smart_home.light_set", {"device_id": "light_kitchen", "power": "off"})  # the replay starts from a fresh house

    events = [json.loads(chunk[6:]) for chunk in demo.run(s, "", " tắt đèn phòng khách. ", None)]
    assert events[0]["type"] == "world" and light(events[0]["state"], "light_kitchen") == "on"
    set_call = [e for e in events if e["type"] == "call"][1]
    assert "smart_home" in set_call["changed"] and light(set_call["changed"]) == "off"
    assert events[-1]["type"] == "done" and events[-1]["replayed"] and events[-1]["reply"] == item["events"][-1]["reply"]
    assert light(s.world.state()) == "off"

    unknown = [json.loads(chunk[6:]) for chunk in demo.run(s, "", "đặt vé máy bay", None)]
    assert unknown[0]["type"] == "error"

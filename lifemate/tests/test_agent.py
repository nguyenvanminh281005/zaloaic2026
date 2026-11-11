from __future__ import annotations

from typing import List

import pytest

from src.agent import AgentConfig, history_messages, run_agent
from src.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, open_env, read_ids, tool_specs
from src.llm import LLM, MockLLM, Prompt, Reply
from src.optfilter import OptFilter
from src.scorer import evaluate

HAS_DATA = (DEFAULT_ROOT / "train" / "train.jsonl").is_file()
pytestmark = pytest.mark.skipif(not HAS_DATA, reason="competition data not found at ../data/lifemate")


class ScriptedLLM(LLM):
    """Returns the given replies in order, then stops."""

    def __init__(self, replies: List[Reply], context_limit: int = 16384):
        self.replies = list(replies)
        self.context_limit = context_limit
        self.prompts: List[Prompt] = []

    def generate(self, prompt: Prompt) -> Reply:
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else Reply(text="Xong.")


@pytest.fixture(scope="module")
def train():
    samples = load_samples(DEFAULT_ROOT, "train")
    return {s["id"]: s for s in samples}, tool_specs(load_catalog(DEFAULT_ROOT, "train")), gold_transcripts(samples)


def run(train, sample_id: str, llm: LLM, optf=None, transcripts=None, **config):
    samples, specs, gold = train
    env = open_env(DEFAULT_ROOT, "train", sample_id)
    return run_agent(samples[sample_id], llm, env, specs, transcripts or gold, AgentConfig(**config), optf=optf)


@pytest.mark.parametrize("calls_per_step", [1, 3])
def test_mock_llm_scores_100_on_train(train, calls_per_step: int) -> None:
    samples = list(train[0].values())
    llm = MockLLM.from_samples(samples, calls_per_step)
    # block_repeats=False: two gold samples redeem the same reward twice, which the default (skip every exact repeat) would not replay;
    # rules=False: the rules rewrite calls (a mail draft lists the address book, list_events loses its date range), gold keeps them
    submission = {s["id"]: run(train, s["id"], llm, block_repeats=False, rules=False).submission_line() for s in samples}
    assert evaluate(submission, DEFAULT_ROOT).final_score == pytest.approx(100.0)


def test_invalid_call_is_reported_not_executed(train) -> None:
    llm = ScriptedLLM([Reply([{"name": "alarm.delete", "arguments": {}}]), Reply([{"name": "alarm.list", "arguments": {}}])])
    result = run(train, "train_0008", llm)
    assert result.tool_calls == [{"name": "alarm.list", "arguments": {}}]
    assert [e["status"] for e in result.events] == ["invalid", "executed"]
    assert "alarm_id" in llm.prompts[1].messages[-1]["content"]  # the schema error went back to the LLM


def test_repeated_read_is_skipped(train) -> None:
    # repeated writes are kept: train_0922 / train_1447 redeem the same reward twice, covered by the MockLLM test above
    read = {"name": "alarm.list", "arguments": {}}
    result = run(train, "train_0008", ScriptedLLM([Reply([read]), Reply([read])]))
    assert result.tool_calls == [read]
    assert result.events[-1]["status"] == "duplicate"


ASK = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "alarm.create", "params": ["time"]}}
LIST = {"name": "alarm.list", "arguments": {}}


def test_ask_missing_info_ends_the_run_when_configured(train) -> None:
    llm = ScriptedLLM([Reply([ASK, LIST]), Reply([LIST])])
    result = run(train, "train_0008", llm, ask_ends_run=True)
    assert result.stop_reason == "ask" and result.tool_calls == [ASK]


def test_ask_missing_info_does_not_end_the_run_by_default(train) -> None:
    # gold keeps doing the other parts of the request after an ask
    result = run(train, "train_0008", ScriptedLLM([Reply([ASK, LIST])]))
    assert result.tool_calls == [ASK, LIST] and result.stop_reason == "final"


def test_repeated_write_is_skipped_unless_block_repeats_is_off(train) -> None:
    create = {"name": "alarm.create", "arguments": {"time": "2026-11-14T05:00:00+07:00"}}
    assert run(train, "train_0008", ScriptedLLM([Reply([create]), Reply([create])])).tool_calls == [create]
    assert len(run(train, "train_0008", ScriptedLLM([Reply([create]), Reply([create])]), block_repeats=False).tool_calls) == 2


def test_plain_text_question_is_sent_back_once(train) -> None:
    llm = ScriptedLLM([Reply(text="Bạn muốn đặt báo thức lúc mấy giờ?"), Reply([ASK])])
    result = run(train, "train_0008", llm)
    assert result.nudged == 1 and result.tool_calls == [ASK]
    assert llm.prompts[1].messages[-1]["role"] == "user" and llm.prompts[1].messages[-1]["content"].startswith("Do not ask")
    assert run(train, "train_0008", ScriptedLLM([Reply(text="Bạn muốn gọi ai?")]), guards=False).steps == 1
    # a second question is not sent back again, and a closing "anything else?" is never a nudge
    twice = run(train, "train_0008", ScriptedLLM([Reply(text="Bạn muốn gọi ai?"), Reply(text="Bạn muốn gọi ai?")]))
    assert twice.nudged == 1 and twice.steps == 2 and twice.tool_calls == []
    assert run(train, "train_0008", ScriptedLLM([Reply(text="Đã xong. Bạn cần gì thêm không?")])).nudged == 0


def test_missing_tool_gets_the_tool_list_and_two_dead_steps_stop_the_run(train) -> None:
    missing = {"name": "smart_home.get_status", "arguments": {}}  # train_0008 has no smart_home
    llm = ScriptedLLM([Reply([missing]), Reply([missing]), Reply([missing])])
    result = run(train, "train_0008", llm)
    assert result.stop_reason == "stalled" and result.steps == 2 and result.tool_calls == []
    assert '"available_tools"' in llm.prompts[1].messages[-1]["content"] and "alarm.list" in llm.prompts[1].messages[-1]["content"]
    assert run(train, "train_0008", ScriptedLLM([Reply([missing])] * 8), guards=False).stop_reason == "max_steps"


def test_empty_result_hint_is_in_the_chat_but_not_in_the_log(train) -> None:
    nobody = {"name": "contacts.search", "arguments": {"query": "zzzz"}}
    llm = ScriptedLLM([Reply([nobody])])
    result = run(train, "train_0008", llm, rules=False)
    assert "Nothing was found" in llm.prompts[0 + 1].messages[-1]["content"]
    assert "hint" not in result.events[0]["result"] and result.tool_calls == [nobody]
    four = [Reply([{"name": "contacts.search", "arguments": {"query": f"zzzz{i}"}}]) for i in range(4)]
    assert run(train, "train_0008", ScriptedLLM(four), rules=False).stop_reason == "stalled"


class EmptyEnv:
    """Every call succeeds and finds nothing: what a misheard name does to a search."""

    def __init__(self) -> None:
        self.calls: List[dict] = []

    def validate(self, name, arguments):
        return {"ok": True}

    def call(self, name, arguments):
        self.calls.append({"name": name, "arguments": arguments})
        return {"ok": True, "items": []}

    def get_tool_calls(self):
        return self.calls

    def get_state_hash(self):
        return "x"


def run_empty(train, replies, **config):
    samples, specs, gold = train
    env = EmptyEnv()
    llm = ScriptedLLM(replies)
    result = run_agent(samples["train_0008"], llm, env, specs, gold, AgentConfig(**config))
    return result, llm


def test_rules_block_a_tool_after_two_empty_answers_and_use_the_tool_specific_hint(train) -> None:
    replies = [Reply([{"name": "grocery.search", "arguments": {"query": q}}]) for q in ("cà phê hạt", "hạt", "cà phê")]
    result, llm = run_empty(train, replies, rules=True)
    assert [c["arguments"] for c in result.tool_calls] == [{"query": "cà phê hạt"}, {"query": "hạt"}] and result.blocked == 1
    assert "single common keyword" in llm.prompts[1].messages[-1]["content"] and "searched" not in result.events[0]["result"]
    result, _ = run_empty(train, replies, rules=False)
    assert len(result.tool_calls) == 3 and result.blocked == 0


def test_rules_turn_the_second_contact_guess_into_the_whole_address_book(train) -> None:
    replies = [Reply([{"name": "contacts.search", "arguments": {"query": "Lê Minh"}}]), Reply([{"name": "contacts.search", "arguments": {"query": "Minh"}}])]
    result, llm = run_empty(train, replies, rules=True)
    assert [c["arguments"] for c in result.tool_calls] == [{"query": "Lê Minh"}, {}]
    assert "NO query" in llm.prompts[1].messages[-1]["content"]


def test_rules_add_offset_hints_to_the_request(train) -> None:
    samples, _, gold = train
    sample = samples["train_0008"]
    spoken = {**gold, sample["audio"]: "Đặt báo thức sớm bốn mươi lăm phút so với giờ hẹn nhé"}
    on, off = ScriptedLLM([]), ScriptedLLM([])
    run(train, "train_0008", on, transcripts=spoken, rules=True, offset_hints=True)
    run(train, "train_0008", off, transcripts=spoken)  # rules on by default, hints off
    assert '"sớm bốn mươi lăm phút" = 45 minutes EARLIER' in on.prompts[0].messages[-1]["content"]
    assert "Time offset" not in off.prompts[0].messages[-1]["content"]


def test_opt_filter_removes_rare_optional_arguments_before_anything_runs(train) -> None:
    fit = load_samples(DEFAULT_ROOT, "train", read_ids("splits/train_fit.txt"))
    optf = OptFilter(fit, train[1], 0.2)
    status = {"name": "smart_home.get_status", "arguments": {"room": "phòng khách"}}
    llm = ScriptedLLM([Reply([status])])
    result = run(train, "train_0001", llm, optf=optf)
    assert result.tool_calls == [{"name": "smart_home.get_status", "arguments": {}}] and result.opt_dropped == ["smart_home.get_status.room"]
    assert result.events[0]["arguments"] == {} and llm.prompts[1].messages[-2]["tool_calls"][0]["function"]["arguments"] == {}


def test_english_prompt_has_the_date_table_and_the_hint_while_the_vietnamese_one_has_neither(train) -> None:
    samples, _, gold = train
    sample = samples["train_0843"]  # Monday 2026-10-05
    spoken = {**gold, sample["audio"]: "Tạo lịch chín giờ sáng thứ sáu tuần sau nhé"}
    llm = ScriptedLLM([])
    run(train, "train_0843", llm, transcripts=spoken)
    assert "Friday 2026-10-16 (next week)" in llm.prompts[0].messages[0]["content"]
    assert llm.prompts[0].messages[-1]["content"].endswith('"thứ sáu tuần sau" = Friday 2026-10-16]')
    vi = ScriptedLLM([])
    run(train, "train_0843", vi, transcripts=spoken, prompt="vi")
    assert "Friday" not in vi.prompts[0].messages[0]["content"] and "Date hints" not in vi.prompts[0].messages[-1]["content"]


def test_no_tool_call_gives_empty_submission(train) -> None:
    result = run(train, "train_0008", ScriptedLLM([Reply(text="Xin lỗi, tôi không làm được.")]))
    assert result.stop_reason == "final" and result.tool_calls == [] and result.steps == 1


def test_time_and_context_limits_stop_the_run(train) -> None:
    assert run(train, "train_0008", ScriptedLLM([]), time_limit=-1).stop_reason == "time"
    assert run(train, "train_0008", ScriptedLLM([])).history_dropped == 0
    cut =run(train, "train_0008", ScriptedLLM([], context_limit=1100), run_reserve_tokens=0)
    assert cut.stop_reason == "context" and cut.tool_calls == [] and cut.history_dropped == 2


def test_history_messages_keep_calls_and_results(train) -> None:
    samples, _, transcripts = train
    messages = history_messages(samples["train_0008"], transcripts)
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "user", "assistant", "tool", "assistant"]
    assert messages[0]["content"] == "Mai tôi có những báo thức nào vậy?"
    assert messages[1]["tool_calls"][0]["function"]["name"] == "alarm.list"


def alarm_transcripts(train, text: str):
    samples, _, gold = train
    return {**gold, samples["train_0008"]["audio"]: text}


def test_timeguard_fixes_a_wrong_clock_time_before_the_call_runs(train) -> None:
    wrong = {"name": "alarm.create", "arguments": {"time": "2026-11-12T20:00:00+07:00"}}
    transcripts = alarm_transcripts(train, "Đặt báo thức mười giờ tối nhé.")
    fixed = run(train, "train_0008", ScriptedLLM([Reply([dict(wrong, arguments=dict(wrong["arguments"]))])]), transcripts=transcripts)
    assert fixed.tool_calls[0]["arguments"]["time"].split("T")[1].startswith("22:00") and fixed.time_fixed
    kept = run(train, "train_0008", ScriptedLLM([Reply([dict(wrong, arguments=dict(wrong["arguments"]))])]), transcripts=transcripts, timeguard=False)
    assert kept.tool_calls[0]["arguments"]["time"].split("T")[1].startswith("20:00") and not kept.time_fixed


def installed_apps(sample) -> set:
    return {t.split(".")[0] for app in sample["context"]["installed_apps"].values() for t in app.get("tools", [])}


def run_with_known(train, sample_id: str, llm: LLM, known: set):
    samples, specs, gold = train
    return run_agent(samples[sample_id], llm, open_env(DEFAULT_ROOT, "train", sample_id), specs, gold, AgentConfig(), known_apps=known)


def test_recheck_new_sends_the_tool_list_reminder_once_for_an_unknown_app(train) -> None:
    from src.prompts import RECHECK

    llm = ScriptedLLM([Reply(text="Không có tool nào."), Reply(text="Xong.")])
    result = run_with_known(train, "train_0008", llm, known=set())  # no app is known: every installed app is "new"
    assert result.rechecked == 1 and len(llm.prompts) == 2 and llm.prompts[1].messages[-1]["content"] == RECHECK
    llm = ScriptedLLM([Reply(text="Không có tool nào.")])
    result = run_with_known(train, "train_0008", llm, known=installed_apps(train[0]["train_0008"]))  # nothing new installed
    assert result.rechecked == 0 and len(llm.prompts) == 1

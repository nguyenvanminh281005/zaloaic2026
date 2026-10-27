from __future__ import annotations

from typing import List

import pytest

from src.agent import AgentConfig, history_messages, run_agent
from src.data import DEFAULT_ROOT, gold_transcripts, load_catalog, load_samples, open_env, tool_specs
from src.llm import LLM, MockLLM, Prompt, Reply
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


def run(train, sample_id: str, llm: LLM, **config):
    samples, specs, transcripts = train
    env = open_env(DEFAULT_ROOT, "train", sample_id)
    return run_agent(samples[sample_id], llm, env, specs, transcripts, AgentConfig(**config))


@pytest.mark.parametrize("calls_per_step", [1, 3])
def test_mock_llm_scores_100_on_train(train, calls_per_step: int) -> None:
    samples = list(train[0].values())
    llm = MockLLM.from_samples(samples, calls_per_step)
    submission = {s["id"]: run(train, s["id"], llm).submission_line() for s in samples}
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


def test_ask_missing_info_ends_the_run(train) -> None:
    ask = {"name": "sys.ask_missing_info", "arguments": {"tool_name": "alarm.create", "params": ["time"]}}
    llm = ScriptedLLM([Reply([ask, {"name": "alarm.list", "arguments": {}}]), Reply([{"name": "alarm.list", "arguments": {}}])])
    result = run(train, "train_0008", llm)
    assert result.stop_reason == "ask" and result.tool_calls == [ask]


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

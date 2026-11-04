import json

from src.main import (
    ANSWER_JUDGE_MAX_RETRIES,
    AnswerJudgeVerdict,
    _QuestionState,
    _fail,
    _judge_answer_intent,
)


class _JudgeLLM:
    backend = "mock"

    def __init__(self):
        self.messages = None

    def generate_structured_batch(self, messages, schema_cls, max_tokens):
        assert schema_cls is AnswerJudgeVerdict
        self.messages = messages
        return [
            json.dumps({
                "matches_request": False,
                "reasoning": "Cột đối tượng trộn nhóm hàng với mặt hàng; hãy thống nhất cùng cấp.",
            })
        ]


class _FlexibleFormatJudgeLLM:
    backend = "mock"

    def __init__(self):
        self.messages = None

    def generate_structured_batch(self, messages, schema_cls, max_tokens):
        assert schema_cls is AnswerJudgeVerdict
        self.messages = messages
        return [
            json.dumps({
                "matches_request": True,
                "reasoning": "List một phần tử vẫn truyền đạt đầy đủ giá trị trả lời.",
            })
        ]


def test_answer_judge_checks_semantic_granularity_and_reopens_inconsistent_table():
    state = _QuestionState(
        q_rec={"id": "q1", "question": "Top nhóm hàng theo doanh thu"},
        t0=0,
        log={"status": "answered"},
        final_pred={
            "id": "q1",
            "type": "table",
            "answer": {
                "columns": ["Đối tượng", "Doanh thu"],
                "rows": [["Nhóm thuốc", 100], ["Paracetamol", 50]],
            },
        },
    )
    llm = _JudgeLLM()

    rejected = _judge_answer_intent([state], llm)

    assert rejected == [state]
    system_prompt = llm.messages[0][0]["content"]
    assert "trộn cấp phân loại" in system_prompt
    assert "mỗi cột phải giữ cùng ý nghĩa" in system_prompt
    assert state.log["answer_judge"]["status"] == "rejected"
    assert "trộn nhóm hàng với mặt hàng" in state.feedback


def test_answer_judge_accepts_a_flexible_singleton_list_when_it_answers_the_question():
    state = _QuestionState(
        q_rec={"id": "q2", "question": "Doanh thu tháng 9 là bao nhiêu?"},
        t0=0,
        log={"status": "answered"},
        final_pred={"id": "q2", "type": "list", "answer": [120000]},
    )
    llm = _FlexibleFormatJudgeLLM()

    rejected = _judge_answer_intent([state], llm)

    assert rejected == []
    system_prompt = llm.messages[0][0]["content"]
    assert "không áp đặt" in system_prompt
    assert "list một phần tử" in system_prompt
    assert "expected_type" not in AnswerJudgeVerdict.model_fields
    assert state.log["answer_judge"]["candidate_type"] == "list"
    assert state.log["answer_judge"]["status"] == "accepted"


def test_answer_judge_repair_allows_only_one_error_retry():
    state = _QuestionState(
        q_rec={"id": "q3", "question": "Doanh thu là bao nhiêu?"},
        t0=0,
        log={},
    )

    assert ANSWER_JUDGE_MAX_RETRIES == 1
    assert not _fail(state, ["lỗi tool"], "plan 1", None, ANSWER_JUDGE_MAX_RETRIES)
    assert state.retries == 1
    assert _fail(state, ["lỗi tool"], "plan 2", None, ANSWER_JUDGE_MAX_RETRIES)
    assert state.final_pred == {"id": "q3", "type": "abstain"}

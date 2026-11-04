from src.main import _QuestionState, _review_heuristics_once


def test_heuristic_review_does_not_consume_retries_or_veto_second_plan():
    state = _QuestionState(q_rec={"id": "example", "question": "total"}, t0=0, log={})
    state.retries = 2
    first = {}
    assert _review_heuristics_once(state, first, ["possible intent mismatch"], "plan")
    assert state.retries == 2
    assert state.final_pred is None
    second = {}
    assert not _review_heuristics_once(state, second, ["possible intent mismatch"], "plan")
    assert second["advisories"] == ["possible intent mismatch"]
    assert state.retries == 2


def test_no_heuristic_warning_does_not_schedule_review():
    state = _QuestionState(q_rec={"id": "example"}, t0=0, log={})
    assert not _review_heuristics_once(state, {}, [], "plan")
    assert state.feedback is None

import json
import unittest

from src.answer_relevance import (
    AnswerRelevanceJudge, AnswerRelevanceVerdict, JUDGE_SYSTEM_PROMPT_VI,
    RelevanceJudgeError, build_review_payload,
)
from src.prompt_budget import fit_messages


class FakeEngine:
    def __init__(self, *outputs):
        self.outputs = iter(outputs)
        self.requests = []

    def generate_structured_batch(self, messages, schema, max_tokens):
        self.requests.append((messages,schema,max_tokens))
        result = next(self.outputs)
        if isinstance(result, Exception):
            raise result
        return [json.dumps(result) if isinstance(result, dict) else result]


class RelevanceTests(unittest.TestCase):
    question = {'question':'Thông tin nào đáp ứng điều kiện đã hỏi?', 'as_of_date':'2025-01-31'}
    prediction = {'id':'fixture','type':'list','answer':['A','B']}

    def test_one_review_uses_same_engine_and_semantic_scope(self):
        engine = FakeEngine({'verdict':'aligned','reason':'Phù hợp thông tin được yêu cầu.'})
        judge = AnswerRelevanceJudge(engine)
        result = judge.review(self.question,self.prediction,{})
        self.assertEqual(result['verdict'],'aligned')
        self.assertEqual(judge.calls,1)
        self.assertIs(engine.requests[0][1],AnswerRelevanceVerdict)
        prompt = engine.requests[0][0][0][0]['content']
        self.assertIn('Không xác minh số liệu',prompt)
        self.assertIn('không kiểm tra công thức/lọc/JOIN đúng sai',prompt)
        payload = json.loads(engine.requests[0][0][0][1]['content'])
        self.assertEqual(payload['proposal']['preview'],['A','B'])

    def test_misaligned_is_explicit_feedback_without_replacement_answer(self):
        judge = AnswerRelevanceJudge(FakeEngine({'verdict':'misaligned','reason':'Kết quả biểu đạt một đối tượng khác với đối tượng được hỏi.'}))
        result = judge.review(self.question,self.prediction,{})
        self.assertEqual(result['verdict'],'misaligned')
        self.assertNotIn('answer',result)

    def test_uncertain_does_not_turn_into_misaligned(self):
        judge = AnswerRelevanceJudge(FakeEngine({'verdict':'uncertain','reason':'Chưa xác định được ý nghĩa cột kết quả.'}))
        self.assertEqual(judge.review(self.question,self.prediction,{})['verdict'],'uncertain')

    def test_same_candidate_is_cached_but_changed_context_is_reviewed(self):
        engine = FakeEngine(*[{'verdict':'aligned','reason':'Phù hợp.'}]*2)
        judge = AnswerRelevanceJudge(engine)
        judge.review(self.question,self.prediction,{'solver_logic':'first'})
        self.assertTrue(judge.review(self.question,self.prediction,{'solver_logic':'first'})['cached'])
        judge.review(self.question,self.prediction,{'solver_logic':'second'})
        self.assertEqual(len(engine.requests),2)

    def test_invalid_or_failed_model_output_is_not_approved(self):
        for output in (None, '{}', {'verdict':'correct','reason':'Số liệu đúng.'}, RuntimeError('backend unavailable')):
            judge = AnswerRelevanceJudge(FakeEngine(output))
            with self.assertRaises(RelevanceJudgeError):
                judge.review(self.question,self.prediction,{})
            self.assertIn('error',judge.reviews[0])
            self.assertFalse(judge.cache)

    def test_judge_budget_is_separate_and_bounded(self):
        judge = AnswerRelevanceJudge(FakeEngine({'verdict':'aligned','reason':'Phù hợp.'}),max_calls=1)
        judge.review(self.question,self.prediction,{})
        with self.assertRaises(RelevanceJudgeError):
            judge.review(self.question,{**self.prediction,'answer':['C']},{})
        self.assertEqual(judge.calls,1)

    def test_table_preview_preserves_order_and_discloses_truncation(self):
        rows = [[str(i),'z'*500] for i in range(20)]
        prediction = {'type':'table','answer':{'columns':['a','b'],'rows':rows}}
        payload = build_review_payload(self.question,prediction,{})
        self.assertTrue(payload['proposal']['truncated'])
        self.assertEqual(payload['proposal']['row_count'],20)
        self.assertEqual(payload['proposal']['preview'][0][0],'0')
        self.assertEqual(prediction['answer']['rows'],rows)

    def test_context_compaction_cannot_erase_the_judge_payload(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return '\n'.join(m['content'] for m in messages)
            def encode(self, text, **kwargs):
                return list(text)
        messages = [{'role':'system','content':JUDGE_SYSTEM_PROMPT_VI},
                    {'role':'user','content':json.dumps({'question':'Q'*3000,'proposal':self.prediction})}]
        with self.assertRaises(ValueError):
            fit_messages(Tokenizer(),messages,2000)


if __name__ == '__main__':
    unittest.main()

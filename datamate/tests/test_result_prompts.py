import json
import time

from src.main import _QuestionState, _advance_result, _build_messages
from src.planner import (
    ResultLookupCall,
    ResultTurn,
    build_business_system_prompt,
    build_feedback_user_prompt,
    build_question_user_prompt,
    parse_result_turn,
    question_concept_hints,
)
from src.prompt_budget import fit_messages
from src.result_tools import CATALOG, result_tool_prompt
from src.schema import BusinessSchemaProfile


PROFILE = BusinessSchemaProfile('fixture', 'SCHEMA')


def test_result_system_has_matching_schema_and_only_current_tool_recipes():
    prompt = build_business_system_prompt('', PROFILE)
    assert 'JSON `ResultTurn`' in prompt
    assert 'JSON `AgentTurn`' not in prompt
    assert 'JSON `AtomicTurn`' not in prompt
    for tool in CATALOG:
        assert f'`{tool}`(' in prompt
    for obsolete in ('`join_path(arg)`', '`filter_in`', '`attach_column`', '`column_list`', '`group_sum`', '`compute`**', 'group_by', 'left_joins'):
        assert obsolete not in prompt
    assert 'source_id' in prompt and 'related_result_id' in prompt
    assert '{"result_id":"r2","column":"total"}' in prompt
    lookup_names = ResultLookupCall.model_json_schema()['properties']['tool']['enum']
    assert 'join_path' not in lookup_names


def test_result_system_example_validates_against_actual_schema():
    prompt = result_tool_prompt()
    example = prompt.split('VÍ DỤ ResultTurn', 1)[1].split('\n', 1)[1]
    data, _ = json.JSONDecoder().raw_decode(example)
    assert isinstance(ResultTurn.model_validate(data), ResultTurn)
    assert data['steps'][-1]['tool'] == 'derive_columns'
    assert data['answer_source'] == ['r4.share']


def test_question_prompt_and_concept_hints_do_not_teach_obsolete_tools():
    question = {'id':'q', 'question':'Doanh thu thuốc không kê đơn tăng bao nhiêu phần trăm?', 'as_of_date':'2025-01-31'}
    prompt = build_question_user_prompt(question, PROFILE)
    for required in ('ResultTurn', 'source_id', 'result_id', 'answer_source', 'PHẦN BÙ', 'Tăng trưởng %'):
        assert required in prompt
    for obsolete in ('filter_not_in', 'group_sum', 'SCALAR', 'sql_query', 'HAVING'):
        assert obsolete not in prompt
    assert 'ResultTurn' in build_question_user_prompt(question, PROFILE, tool_mode='query')


def test_business_concepts_are_matched_by_heading():
    assert 'Sản phẩm & Hoạt chất' in question_concept_hints('Doanh thu theo hoạt chất')
    assert 'Lãi gộp, Lãi ròng' in question_concept_hints('Lãi gộp tháng này')
    assert 'Công nợ & Thu nợ' in question_concept_hints('Khách còn nợ bao nhiêu')
    assert 'Quy đổi Đơn vị' in question_concept_hints('Giá nhập bình quân')
    assert 'Hàng ế / Không bán được' in question_concept_hints('Hàng không bán được')


def test_result_error_feedback_uses_current_contract_and_hides_backend_details():
    feedback = build_feedback_user_prompt(
        ['Cột không tồn tại: total', 'answer_source sai'],
        [{'id':'r1','result_id':'r1','tool':'aggregate','columns':['total'],'row_count':20,
          'rows':[[i] for i in range(20)], 'sql':'PRIVATE BACKEND SQL', 'params':['SECRET']}],
        1, 2, tool_mode='result',
    )
    assert 'ResultTurn' in feedback and 'lookup_fields' in feedback
    assert 'aggregate' in feedback and 'derive_columns' in feedback
    assert 'gửi lại đầy đủ steps' in feedback
    assert 'PRIVATE BACKEND SQL' not in feedback and 'SECRET' not in feedback
    assert 'column_list' not in feedback and 'group_by' not in feedback
    observations = feedback.split('### KẾT QUẢ CÁC STEP',1)[1].split('\n',1)[1]
    data,_ = json.JSONDecoder().raw_decode(observations)
    assert len(data[0]['rows']) == 10
    assert data[0]['result_id'] == 'r1'


def test_result_parse_failure_keeps_result_mode_feedback():
    state = _QuestionState({'id':'q','question':'Tổng tiền','as_of_date':'2025-01-31'}, time.perf_counter(), {'tool_mode':'result'})
    _advance_result(state, 'invalid', {}, None, None, 1)
    assert 'ResultTurn' in state.feedback
    assert 'group_by' not in state.feedback
    assert 'ResultTurn' in _build_messages(state, 'SYSTEM', PROFILE)[1]['content']


def test_result_prompt_compaction_preserves_tool_and_relation_contract():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return '\n'.join(m['content'] for m in messages)

        def encode(self, text, **kwargs):
            return list(text)

    contract = '\nIII. TOOL\nfilter_rows(source_id,predicate)\n{result_id,column}\nanswer_source'
    recipes = '\nCÔNG THỨC LẬP CHUỖI:\n' + 'long recipe ' * 300
    example = '\nVÍ DỤ ResultTurn\n' + 'long example ' * 300
    lifecycle = '\nNếu cần tra cứu, gửi steps=[]\nQUAN HỆ ĐÃ ĐĂNG KÝ:\nsales.ma_hang->products.ma_hang'
    messages = [{'role':'system','content':contract+recipes+example+lifecycle},{'role':'user','content':'QUESTION'}]
    compacted, metadata = fit_messages(Tokenizer(), messages, 1000)
    for required in ('source_id', 'result_id', 'answer_source', 'sales.ma_hang->products.ma_hang', 'QUESTION', 'steps=[]'):
        assert required in compacted
    assert 'result_tool_recipes_and_example' in metadata['compactions']


def test_result_schema_rejects_lookup_join_path():
    assert parse_result_turn(json.dumps({'answer_type':'number','time_periods':[], 'steps':[], 'lookups':[{'tool':'join_path','arg':'a,b'}]})) is None
    annotated = parse_result_turn(json.dumps({'answer_type':'number','time_periods':[], 'steps':[], 'answer':10,'note':'model annotation'}))
    assert annotated is not None and 'answer' not in annotated.model_dump()


def test_old_query_setting_cannot_reintroduce_the_query_tool():
    default = build_business_system_prompt('',PROFILE)
    migrated = build_business_system_prompt('',PROFILE,tool_mode='query')
    assert migrated == default
    tool_names = ResultTurn.model_json_schema()['$defs']['ResultStep']['properties']['tool']['enum']
    assert 'join_rows' in tool_names
    assert 'query' not in tool_names and 'compute' not in tool_names


def test_harvest_preserves_inference_prompt_and_never_relabels_legacy_targets():
    from scripts.harvest_verified_sft import verified_result_messages
    answer = {'id':'q','type':'number','answer':10}
    plan = {'answer_type':'number','time_periods':[], 'steps':[{'id':'r1','tool':'aggregate','source_id':'sales','measures':[{'name':'total','op':'sum','column':'amount'}]}], 'answer_source':['r1.total']}
    log = {'system_prompt':'ResultTurn ORIGINAL SYSTEM', 'question_time_system_context':'TODAY 2025-01-31',
           'final_answer':answer, 'turns':[{'parsed':plan,'formatted':answer,'messages':[{'role':'user','content':'ORIGINAL QUESTION AND OBSERVATIONS'}]}]}
    messages = verified_result_messages(log, answer)
    assert messages[0]['content'] == 'ResultTurn ORIGINAL SYSTEM\n\nTODAY 2025-01-31'
    assert messages[1]['content'] == 'ORIGINAL QUESTION AND OBSERVATIONS'
    assert parse_result_turn(messages[-1]['content']).answer_source == ['r1.total']
    log['turns'][0]['parsed'] = {'decision':'answer','sql_query':'SELECT 10'}
    assert verified_result_messages(log, answer) is None


def test_sft_generator_uses_the_same_local_pipeline(tmp_path, monkeypatch):
    import sys
    import subprocess
    from scripts import generate_sft_data as generate
    from src import main as pipeline
    calls = []
    monkeypatch.setattr(pipeline, 'run_pipeline', lambda *args, **kwargs: calls.append((args,kwargs)))
    monkeypatch.setattr(subprocess, 'run', lambda *args, **kwargs: calls.append((args,kwargs)))
    monkeypatch.setattr(sys, 'argv', ['generate_sft_data.py','--train-dir',str(tmp_path),
                                    '--run-dir',str(tmp_path/'run'),'--output-file',str(tmp_path/'sft.jsonl'),'--limit','2'])
    generate.main()
    assert calls[0][1]['limit_questions'] == 2
    assert 'scripts/harvest_verified_sft.py' in calls[1][0][0]

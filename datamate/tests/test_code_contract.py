"""Run without a model, DuckDB or Linux: python -m unittest discover -s tests -p test_code_contract.py -v."""
import datetime as dt
import json
import os
import unittest
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
from decimal import Decimal

import pandas as pd

from src.agent_contract import AgentAction, ARGUMENT_MODELS, _decode_json, _encode_json
from src.result_contract import SubmissionFormatter
from src.prompt_budget import fit_messages
from src.code_sandbox import sandbox_command, find_bwrap


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.formatter = SubmissionFormatter()
        self.formatter.question = {"id":"fixture"}

    def answer(self, value, kind):
        return self.formatter._answer_from_result({"kind":"value", "value":_encode_json(value)}, kind)["answer"]

    def test_action_schema_requires_the_arguments_for_each_tool(self):
        schema = AgentAction.model_json_schema()
        self.assertEqual(len(schema["oneOf"]), len(ARGUMENT_MODELS))
        AgentAction.model_validate({"tool":"execute_sql", "arguments":{"sql":"SELECT 1"}})
        for action in (
            {"tool":"execute_sql", "arguments":{}},
            {"tool":"preview_table", "arguments":{"table_name":"main.sales", "limit":True}},
            {"tool":"run_code", "arguments":{"shell":"ls"}},
        ):
            with self.assertRaises(ValueError):
                AgentAction.model_validate(action)

    def test_decimal_date_time_and_missing_values_round_trip(self):
        values = [Decimal('9007199254740993.25'), dt.date(2025,1,31),
                  dt.time(12,34), dt.datetime(2025,1,31,12,34), pd.NA, pd.NaT]
        decoded = _decode_json(json.loads(json.dumps(_encode_json(values))))
        self.assertEqual(decoded[:4], values[:4])
        self.assertIs(type(decoded[1]), dt.date)
        self.assertEqual(decoded[4:], [None,None])

    def test_fractional_number_is_not_forced_to_integer(self):
        self.assertEqual(self.answer(Decimal('176.25'), 'number'), 176.25)
        self.assertEqual(self.answer(2**100, 'number'), 2**100)
        with self.assertRaises(ValueError):
            self.answer(Decimal('1.234'), 'number')

    def test_strings_order_duplicates_and_nulls_are_preserved(self):
        self.assertEqual(self.answer('  An  ', 'string'), '  An  ')
        self.assertEqual(self.answer(['B',None,'A','B'], 'list'), ['B',None,'A','B'])
        self.assertEqual(self.answer([], 'list'), [])

    def test_empty_table_keeps_its_columns(self):
        out = self.formatter._answer_from_result({"kind":"table", "columns":["name"], "rows":[]}, 'table')
        self.assertEqual(out['answer'], {'columns':['name'], 'rows':[]})

    def test_date_validation_and_month_precision_are_explicit(self):
        self.assertEqual(self.answer('2025-01', 'date'), '2025-01')
        self.assertEqual(self.answer(dt.date(2025,1,31), 'date'), '2025-01-31')
        for invalid in ('2025-02-30','2025-01-31junk'):
            with self.assertRaises(ValueError):
                self.answer(invalid, 'date')

    def test_status_requires_matching_type_and_nonempty_reason(self):
        status = {"kind":"value", "value":{"status":"unanswerable", "reason":"Thiếu lịch sử tồn kho."}}
        self.assertEqual(self.formatter._answer_from_result(status,'unanswerable')['type'], 'unanswerable')
        with self.assertRaises(ValueError):
            self.formatter._answer_from_result(status,'abstain')
        status['value']['reason'] = ''
        with self.assertRaises(ValueError):
            self.formatter._answer_from_result(status,'unanswerable')

    def test_rejects_bad_shape_boolean_cast_and_nonfinite_values(self):
        with self.assertRaises(ValueError):
            self.answer(1, 'boolean')
        with self.assertRaises(ValueError):
            self.answer(None, 'number')
        with self.assertRaises(ValueError):
            _encode_json(float('nan'))
        with self.assertRaises(ValueError):
            self.formatter._answer_from_result({'kind':'table','columns':['a','b'],'rows':[[1,2],[3,4]]},'list')

    def test_context_never_erases_a_long_question_or_latest_observation(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return '\n'.join(m['content'] for m in messages)
            def encode(self, text, **kwargs):
                return list(text)
        question = '### Câu hỏi\n' + 'câu hỏi ' * 200 + '\n### Bảng được cấp\nmain.sales'
        messages = [{'role':'system','content':'SYSTEM'}, {'role':'user','content':question}]
        messages += [{'role':'assistant','content':'old'*1000}, {'role':'user','content':'old response'*1000}]
        messages += [{'role':'assistant','content':'current tool'}, {'role':'user','content':'LATEST'}]
        text, meta = fit_messages(Tokenizer(),messages,2000)
        self.assertIn(question,text)
        self.assertIn('LATEST',text)
        self.assertTrue(meta['compactions'])

    def test_sandbox_command_exposes_runtime_not_the_host_root(self):
        with tempfile.TemporaryDirectory() as temp, patch('src.code_sandbox.platform.system',return_value='Linux'), patch('src.code_sandbox.shutil.which',return_value='/usr/bin/bwrap'), patch('src.code_sandbox._check_bwrap'):
            command = sandbox_command(Path(temp),'pass',5,(),64*1024**2)
        mounts = [command[i+1:i+3] for i,part in enumerate(command) if part == '--ro-bind']
        self.assertNotIn(['/','/'],mounts)
        self.assertIn('--unshare-all',command)
        self.assertIn('--size',command)
        self.assertNotIn('--bind',command)

    def test_sandbox_rejects_a_runtime_mount_overlapping_source_data(self):
        with tempfile.TemporaryDirectory() as temp, patch('src.code_sandbox.platform.system',return_value='Linux'), patch('src.code_sandbox.shutil.which',return_value='/usr/bin/bwrap'), patch('src.code_sandbox._check_bwrap'):
            with self.assertRaises(RuntimeError):
                sandbox_command(Path(temp),'pass',5,[Path(sys.prefix)],64*1024**2)

    def test_project_bwrap_takes_priority_over_old_system_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            binary = root / '.tools' / 'bubblewrap' / 'bin' / 'bwrap'
            binary.parent.mkdir(parents=True)
            binary.write_text('fixture',encoding='utf-8')
            with patch.dict(os.environ,{},clear=True), patch('src.code_sandbox.__file__',str(root/'src'/'code_sandbox.py')), patch('src.code_sandbox.os.access',return_value=True), patch('src.code_sandbox.shutil.which',return_value='/usr/bin/bwrap'):
                self.assertEqual(find_bwrap(),str(binary))

    def test_explicit_bwrap_override_is_resolved(self):
        with patch.dict(os.environ,{'DATAMATE_BWRAP':'custom-bwrap'}), patch('src.code_sandbox.shutil.which',return_value='/opt/tools/bwrap'):
            self.assertEqual(find_bwrap(),str(Path('/opt/tools/bwrap').resolve()))


if __name__ == '__main__':
    unittest.main()

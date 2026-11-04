"""Verify the inference input, on-demand references and executable example traces."""
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src.data_agent import run_data_agent
from src.data_contract import action_schema, TOOL_SCHEMAS
from src.data_engine import DataEngine
from src.data_examples import build_examples
from src.data_guidance import BUSINESS_GUIDE, WORKFLOW_GUIDE, REFERENCE_IDS, with_reference_sources
from src.data_prompts import AgentInput, DataAgentTurn, build_agent_input, inference_system_prompt
from src.data_schema import SchemaValidator


ROOT = Path(__file__).resolve().parents[1]


def fixture_engine():
    source = {"description": "Synthetic authorized source", "readme": "Backend README", "rulebook": "Backend rulebook",
              "timezone": None, "tables": {"events": {"schema": [{"name": "entity_id", "data_type": "string"}], "rows": [{"entity_id": "a"}]}}}
    return DataEngine({"demo": source}, {"id": "test_input", "question": "Trả số 3 theo yêu cầu minh họa.", "business_id": "demo", "as_of_date": "2026-01-10"})


class PromptingTests(unittest.TestCase):
    def test_backend_input_is_structured_and_excludes_labels_and_overrides(self):
        engine = fixture_engine()
        engine.question.update({"answer": "SECRET_LABEL", "alias": "SECRET_ALIAS", "source_context": {"business_rules": "MODEL_ASSUMPTION"}})
        engine.sources = with_reference_sources(engine.sources)
        payload = build_agent_input(engine)
        self.assertEqual(payload["question_id"], "test_input")
        self.assertEqual(payload["as_of_date"], "2026-01-10")
        self.assertEqual(payload["source_id"], "demo")
        self.assertIsInstance(payload["source_context"]["schema"], list)
        self.assertEqual(payload["source_context"]["schema"][0]["columns"][0]["name"], "entity_id")
        self.assertEqual(payload["source_context"]["readme"], "Backend README")
        self.assertEqual(payload["source_context"]["business_rules"], [{"kind": "rulebook", "text": "Backend rulebook"}])
        text = json.dumps(payload)
        for secret in ("SECRET_LABEL", "SECRET_ALIAS", "MODEL_ASSUMPTION", "output_contract", "expected_submission"):
            self.assertNotIn(secret, text)
        self.assertEqual(payload["reference_sources"], REFERENCE_IDS)
        self.assertEqual([s["source_id"] for s in payload["available_sources"]], ["demo"])
        AgentInput.model_validate(payload)

    def test_unloaded_context_nulls_and_no_system_date_fallback(self):
        engine = fixture_engine()
        payload = build_agent_input(engine, preload_context=False)
        for field in ("schema", "readme", "business_rules"): self.assertIsNone(payload["source_context"][field])
        engine.question["as_of_date"] = None
        self.assertIsNone(build_agent_input(engine)["as_of_date"])
        engine.question["as_of_date"] = "10/01/2026"
        with self.assertRaises(ValueError): build_agent_input(engine)
        engine.question["as_of_date"] = "2026-1-1"
        with self.assertRaises(ValueError): build_agent_input(engine)

    def test_primary_source_and_reserved_reference_scope(self):
        engine = fixture_engine()
        engine.sources["other"] = deepcopy(engine.sources["demo"])
        self.assertEqual(build_agent_input(engine, source_id="other")["source_id"], "other")
        with self.assertRaises(ValueError): build_agent_input(engine, source_id="not_authorized")
        engine.sources[REFERENCE_IDS["workflows"]] = {}
        with self.assertRaises(ValueError): with_reference_sources(engine.sources)

    def test_reference_documents_are_readable_using_real_inspect_source(self):
        engine = fixture_engine()
        engine.sources = with_reference_sources(engine.sources)
        for key, sid in REFERENCE_IDS.items():
            result = engine.call("inspect_source", {"source_id": sid})
            self.assertTrue(result["ok"], result)
            self.assertTrue(result["readme"])
            self.assertEqual(result["tables"], [])
            self.assertFalse(engine.call("load_list", {"source_id": sid, "table_name": "events"})["ok"])
        self.assertIn("15. Định tính", engine.call("inspect_source", {"source_id": REFERENCE_IDS["business_guide"]})["readme"])
        self.assertIn("## 11.", WORKFLOW_GUIDE)
        self.assertEqual(len(TOOL_SCHEMAS), 15)

    def test_system_prompt_is_short_and_has_no_duplicate_tool_schema_or_examples(self):
        system = inference_system_prompt()
        self.assertLess(len(system), 6000)
        self.assertNotIn('"$defs"', system)
        self.assertNotIn('"array_of"', system)
        self.assertNotIn(BUSINESS_GUIDE, system)
        self.assertNotIn(WORKFLOW_GUIDE, system)
        self.assertNotIn("demo_count_ratio", system)
        self.assertIn("resolve_time", system)
        self.assertIn("as_of_date", system)
        self.assertIn("Submission contract (fixed)", system)
        self.assertEqual((ROOT / "docs/data-agent-system-prompt.txt").read_text(encoding="utf-8"), system + "\n")

    def test_plan_envelope_validates_without_changing_tool_arguments(self):
        validator = SchemaValidator(DataAgentTurn.model_json_schema())
        action = {"tool": "inspect_source", "arguments": {"source_id": "demo"}}
        validator.validate(action)
        validator.validate({"execution_note": {"plan": ["Read source"], "conventions": []}, "action": action})
        for turn in [
            {"execution_note": {"plan": ["x"]*5, "conventions": []}, "action": action},
            {"execution_note": {"plan": [], "conventions": [], "source_context": {}}, "action": action},
            {"tool": "inspect_source", "arguments": {"source_id": "demo", "plan": "fake argument"}},
        ]:
            with self.assertRaises(ValueError): validator.validate(turn)
        names = [branch["properties"]["tool"]["const"] for branch in DataAgentTurn.model_json_schema()["$defs"]["tool_action"]["oneOf"]]
        self.assertEqual(set(names), set(TOOL_SCHEMAS))

    def test_read_guide_with_envelope_and_keep_trace_through_compaction(self):
        engine = fixture_engine()
        class Replay:
            step = 0
            def generate_structured_batch(self, batch, schema_cls, max_tokens):
                self.step += 1
                if self.step == 1:
                    payload = json.loads(batch[0][1]["content"])
                    assert payload["source_context"]["schema"] is None
                    turn = {"execution_note": {"plan": ["Tra luồng trước khi tính"], "conventions": ["Không dùng ngày hệ thống; mốc input là 2026-01-10"]}, "action": {"tool": "inspect_source", "arguments": {"source_id": payload["reference_sources"]["workflows"]}}}
                elif self.step < 9:
                    turn = {"tool": "derive", "arguments": {"mode": "scalar", "output_name": "fixture", "expression": {"literal": self.step}}}
                else:
                    compacted = json.loads(batch[0][2]["content"])
                    assert len(compacted["registry_manifest"]) == 7
                    assert compacted["execution_trace"][0]["conventions"]
                    assert any("## 11. So sánh" in message["content"] for message in batch[0])
                    rid = json.loads(batch[0][-1]["content"])["result_id"]
                    turn = {"tool": "answer", "arguments": {"type": "number", "status": "answered", "result": {"result_id": rid}}}
                SchemaValidator(schema_cls.model_json_schema()).validate(turn)
                return [json.dumps(turn)]
        answer, log = run_data_agent(engine, Replay(), preload_context=False)
        self.assertEqual(answer["answer"], 8)
        self.assertEqual(log[0]["execution_note"]["plan"], ["Tra luồng trước khi tính"])
        self.assertTrue(log[0]["observation"]["ok"])

    def test_identical_failed_action_is_not_executed_again(self):
        engine = fixture_engine()
        class Replay:
            def generate_structured_batch(self, *args, **kwargs):
                return [json.dumps({"tool": "take_records", "arguments": {"list_id": "does_not_exist", "k": 1, "flag": 0}})]
        with patch.object(engine, "call", wraps=engine.call) as calls:
            answer, log = run_data_agent(engine, Replay(), max_calls=2)
        self.assertEqual(answer["type"], "abstain")
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(log[1]["observation"]["error"]["code"], "REPEATED_FAILED_ACTION")

    def test_malformed_old_envelope_does_not_break_compaction_or_recovery(self):
        class Replay:
            step = 0
            def generate_structured_batch(self, batch, schema_cls, max_tokens):
                self.step += 1
                if self.step == 1:
                    return ['{"action":{"tool":"inspect_source","arguments":{"source_id":"demo"}}}']
                if self.step < 9:
                    return [json.dumps({"tool": "derive", "arguments": {"mode": "scalar", "output_name": "x", "expression": {"literal": self.step}}})]
                rid = json.loads(batch[0][-1]["content"])["result_id"]
                return [json.dumps({"tool": "answer", "arguments": {"type": "number", "status": "answered", "result": {"result_id": rid}}})]
        prediction, log = run_data_agent(fixture_engine(), Replay())
        self.assertEqual(prediction["answer"], 8)
        self.assertFalse(log[0]["observation"]["ok"])

    def test_exported_inputs_and_artifact_schemas_match_runtime(self):
        self.assertEqual(json.loads((ROOT / "docs/data-agent-input.schema.json").read_text(encoding="utf-8")), AgentInput.model_json_schema(by_alias=True))
        self.assertEqual(json.loads((ROOT / "docs/data-agent-turn.schema.json").read_text(encoding="utf-8")), DataAgentTurn.model_json_schema())
        for i in (1, 2, 3):
            payload = json.loads((ROOT / f"docs/data-agent-example-{i}.input.json").read_text(encoding="utf-8"))
            AgentInput.model_validate(payload)
            self.assertTrue(payload["source_context"]["schema"])
            self.assertNotIn("expected_submission", json.dumps(payload))

    def test_all_three_synthetic_traces_replay_with_new_backend_ids(self):
        examples = json.loads((ROOT / "docs/data-agent-examples.json").read_text(encoding="utf-8"))
        expected_rows = [[[2, 4, 50]], [["a", "2026-01-02", 8, 16, 8]], [["negative", 1, -5], ["zero", 1, 0], ["positive", 2, 163]]]
        for example, expected in zip(examples, expected_rows):
            with self.subTest(example=example["title"]):
                self.assertTrue(example["example_only"])
                sources = deepcopy(example["fixture_sources"])
                for source in sources.values():
                    for table in source["tables"].values():
                        for column in table["schema"]:
                            if column["data_type"] == "date":
                                for row in table["rows"]: row[column["name"]] = date.fromisoformat(row[column["name"]])
                payload = example["input"]
                engine = DataEngine(sources, {"id": payload["question_id"], "question": payload["question"], "as_of_date": payload["as_of_date"]}, submission_type=payload["submission_type_hint"])
                mapping = {}
                def rebind(value):
                    if isinstance(value, dict): return {key: rebind(item) for key, item in value.items()}
                    if isinstance(value, list): return [rebind(item) for item in value]
                    return mapping.get(value, value) if isinstance(value, str) else value
                for step in example["expected_actions"]:
                    action = rebind(step["action"])
                    SchemaValidator(action_schema()).validate(action)
                    result = engine.call(action["tool"], action["arguments"])
                    self.assertTrue(result["ok"], {"step": step["step"], "result": result})
                    if action["tool"] == "valid_list": self.assertEqual(result["status"], "TRUE")
                    if "result_id" in result:
                        old = step["observation"]["result_id"]
                        self.assertNotEqual(old, result["result_id"])
                        mapping[old] = result["result_id"]
                self.assertEqual(engine.submission["answer"]["rows"], expected)
                self.assertEqual(engine.submission, example["expected_submission"])


if __name__ == "__main__": unittest.main()

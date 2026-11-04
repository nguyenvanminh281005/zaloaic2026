"""Selected-set scripts: validate before loading a GPU, score every requested ID."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from scripts.predict_209 import (main, prepare_selection, read_selected_ids, persist_plan,
                                run_lock, score_selected, summarize_submission, execution_diagnostics)


ROOT = Path(__file__).resolve().parents[1]


class Server209Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "dataset"
        (self.data / "data/biz").mkdir(parents=True)
        (self.data / "rulebook.md").write_text("Synthetic source rules", encoding="utf-8")
        self.ids = [f"q_{i:012x}" for i in (1, 2, 3)]
        rows = [{"id": qid, "question": "Synthetic question", "business_id": "biz", "as_of_date": "2026-01-01", "answer": "DO_NOT_EXPOSE"} for qid in self.ids]
        self.write_rows(self.data / "questions.jsonl", rows)
        self.ids_path = self.root / "ids.txt"
        self.ids_path.write_text("\n".join(f"{i}. [{qid}] Synthetic question" for i, qid in enumerate(self.ids, 1)), encoding="utf-8")
        self.config = self.root / "config.yaml"
        self.config.write_text("tool_mode: data_agent\nlora_path: null\n", encoding="utf-8")

    @staticmethod
    def write_rows(path, rows):
        Path(path).write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    def select(self, **kwargs):
        return prepare_selection(self.data, self.ids_path, expected_count=3, **kwargs)

    def args(self, output):
        return ["--data-dir", str(self.data), "--ids", str(self.ids_path), "--expected-count", "3", "--config", str(self.config), "--output-dir", str(output)]

    def test_actual_list_contains_exactly_209_unique_ids(self):
        ids = read_selected_ids(ROOT / "209_cau_hoi.txt")
        self.assertEqual(len(ids), 209)
        self.assertEqual(len(set(ids)), 209)

    def test_ids_in_question_text_are_not_selected(self):
        self.ids_path.write_text(f"1. [{self.ids[0]}] corrupt text containing {self.ids[1]}", encoding="utf-8")
        self.assertEqual(read_selected_ids(self.ids_path, expected_count=1), [self.ids[0]])

    def test_duplicate_wrong_count_and_unknown_ids_fail_early(self):
        with self.assertRaises(ValueError): read_selected_ids(self.ids_path, expected_count=209)
        self.ids_path.write_text(f"{self.ids[0]}\n{self.ids[0]}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"): read_selected_ids(self.ids_path, expected_count=2)
        self.ids_path.write_text("q_ffffffffffff", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Unknown"):
            prepare_selection(self.data, self.ids_path, expected_count=1)

    def test_selection_order_limit_and_no_answer_dependency(self):
        self.ids_path.write_text("\n".join(reversed(self.ids)), encoding="utf-8")
        (self.data / "answers.jsonl").write_text("INVALID JSON MUST NOT BE READ DURING PREPARE", encoding="utf-8")
        selection = self.select(limit=2)
        self.assertEqual(selection["question_ids"], list(reversed(self.ids))[:2])
        self.assertEqual(selection["full_selected_count"], 3)
        self.assertFalse(selection["answers_used_for_inference"])
        self.assertNotIn("DO_NOT_EXPOSE", json.dumps(selection))
        with self.assertRaises(ValueError): self.select(limit=0)
        with self.assertRaises(ValueError): self.select(limit=4)

    def test_prepare_only_works_without_loading_model_and_writes_manifest(self):
        output = self.root / "prepared"
        with patch("scripts.predict_209.run_predictions") as run, redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.args(output) + ["--prepare-only"]), 0)
            run.assert_not_called()
        manifest = json.loads((output / "run_manifest.json").read_text())
        self.assertEqual(manifest["run_count"], 3)
        self.assertFalse((output / "submission.jsonl").exists())
        self.assertFalse((output / "run.lock").exists())
        self.assertNotIn("DO_NOT_EXPOSE", (output / "selected_questions.jsonl").read_text())

    def test_output_cannot_overwrite_submission_or_change_prepared_selection(self):
        output = self.root / "output"
        selection = self.select()
        persist_plan(output, selection, self.config)
        persist_plan(output, selection, self.config)
        with self.assertRaisesRegex(ValueError, "differs"): persist_plan(output, self.select(limit=2), self.config)
        (output / "submission.jsonl").write_text("existing", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists"): persist_plan(output, selection, self.config)
        self.assertEqual((output / "submission.jsonl").read_text(), "existing")

    def test_lock_prevents_concurrent_output_use(self):
        output = self.root / "locked"
        with run_lock(output):
            with self.assertRaisesRegex(ValueError, "locked"):
                with run_lock(output): self.fail("Second writer was admitted")
            self.assertTrue((output / "run.lock").exists())
        self.assertFalse((output / "run.lock").exists())

    def test_score_denominator_includes_missing_predictions(self):
        gold = self.data / "answers.jsonl"
        self.write_rows(gold, [{"id": qid, "type": "number", "answer": 7} for qid in self.ids])
        sub = self.root / "submission.jsonl"
        self.write_rows(sub, [{"id": self.ids[0], "type": "number", "answer": 7}, {"id": self.ids[1], "type": "number", "answer": 8}])
        report = score_selected(sub, gold, self.ids)
        self.assertEqual((report["scored_count"], report["correct"], report["wrong"], report["abstain"]), (3, 1, 1, 1))
        self.assertEqual(report["pa_score"], 0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["missing_ids"], [self.ids[2]])

    def test_duplicate_and_extra_predictions_are_rejected(self):
        sub = self.root / "submission.jsonl"
        row = {"id": self.ids[0], "type": "abstain"}
        self.write_rows(sub, [row, row])
        with self.assertRaisesRegex(ValueError, "Duplicate"): summarize_submission(sub, self.ids)
        self.write_rows(sub, [{"id": "q_ffffffffffff", "type": "abstain"}])
        with self.assertRaisesRegex(ValueError, "Unexpected"): summarize_submission(sub, self.ids)

    def test_predict_dispatches_exact_smoke_ids_and_no_score_mode(self):
        output = self.root / "mock_prediction"
        (self.data / "answers.jsonl").write_text("INVALID REFERENCE MUST NOT BE READ", encoding="utf-8")
        def fake_predict(selection, output, config):
            self.assertEqual(selection["question_ids"], self.ids[:2])
            sub = output / "submission.jsonl"
            self.write_rows(sub, [{"id": qid, "type": "abstain"} for qid in selection["question_ids"]])
            return sub
        with patch("scripts.predict_209.run_predictions", side_effect=fake_predict), redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.args(output) + ["--limit", "2", "--no-score"]), 0)
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["prediction_count"], 2)
        self.assertEqual(summary["scoring"], "disabled")

    def test_score_only_uses_original_smoke_selection(self):
        output = self.root / "scoring"
        persist_plan(output, self.select(limit=2), self.config)
        self.write_rows(output / "submission.jsonl", [{"id": qid, "type": "number", "answer": 7} for qid in self.ids[:2]])
        self.write_rows(self.data / "answers.jsonl", [{"id": qid, "type": "number", "answer": 7} for qid in self.ids])
        with patch("scripts.predict_209.run_predictions") as run, redirect_stdout(io.StringIO()):
            self.assertEqual(main(self.args(output) + ["--score-only"]), 0)
            run.assert_not_called()
        self.assertEqual(json.loads((output / "score.json").read_text())["scored_count"], 2)

    def test_execution_errors_are_separate_from_model_abstention(self):
        output = self.root / "diagnostics"
        (output / "logs").mkdir(parents=True)
        (output / "logs" / f"{self.ids[0]}.json").write_text(json.dumps({"status": "abstain_business_error", "error": "source load failed"}))
        (output / "logs" / f"{self.ids[1]}.json").write_text(json.dumps({"error": None, "turns": [{"observation": {"ok": False}}, {"observation": {"ok": True}}]}))
        report = execution_diagnostics(output, self.ids)
        self.assertEqual(report["execution_errors"], {self.ids[0]: "source load failed"})
        self.assertEqual(report["tool_error_count"], 1)
        self.assertEqual(report["no_tool_trace_ids"], [self.ids[0]])

    def test_shell_syntax_and_help_without_gpu_or_installation(self):
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
        if not bash: self.skipTest("bash is not available")
        for name in ("setup_data_agent_server.sh", "run_predict_209.sh", "setup_inference.sh", "run_inference.sh", "inference_common.sh"):
            path = ROOT / "scripts" / name
            self.assertNotIn(b"\r\n", path.read_bytes())
            subprocess.run([bash, "-n", str(path)], check=True, capture_output=True, timeout=15)
        for name in ("setup_data_agent_server.sh", "run_predict_209.sh"):
            result = subprocess.run([bash, str(ROOT / "scripts" / name), "--help"], check=True, capture_output=True, text=True, timeout=15)
            self.assertIn("Usage:", result.stdout)

    def test_cu128_uses_separate_venv_and_overrides_inherited_cu129_selection(self):
        git_bash = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(git_bash) if git_bash.is_file() else shutil.which("bash")
        if not bash: self.skipTest("bash is not available")
        project = self.root / "fake_project"
        (project / "scripts").mkdir(parents=True)
        (project / "configs").mkdir()
        shutil.copyfile(ROOT / "scripts/setup_data_agent_server.sh", project / "scripts/setup_data_agent_server.sh")
        (project / "configs/data-agent-server.yaml").write_text("tool_mode: data_agent\n", encoding="utf-8")
        # Stop at installation boundary: inspect resolved choices without network/GPU.
        (project / "scripts/setup_inference.sh").write_bytes(b'#!/usr/bin/env bash\nprintf "%s|%s|%s\\n" "$TORCH_BACKEND" "$VLLM_SPEC" "$DATAMATE_VENV"\nexit 19\n')
        env = dict(os.environ, TORCH_BACKEND="auto", VLLM_SPEC="vllm==0.26.0")
        env.pop("DATAMATE_VENV", None)
        result = subprocess.run([bash, str(project / "scripts/setup_data_agent_server.sh"), "--stack", "cu128"], env=env, capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 19, result.stderr)
        backend, wheel, venv = result.stdout.strip().split("|")
        self.assertEqual(backend, "cu128")
        self.assertIn("/v0.15.0/vllm-0.15.0-", wheel)
        self.assertTrue(venv.endswith("/.venv-data-agent-cu128"), venv)
        self.assertFalse((project / ".venv-data-agent").exists())


if __name__ == "__main__": unittest.main()

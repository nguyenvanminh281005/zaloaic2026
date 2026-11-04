"""Check the data boundary that prevents training on prompts or truncated targets."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.train_sft_lora import build_parser, read_sft_records


class ChatTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text)))}


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "train.jsonl"
        self.record = {
            "tool_mode": "code_agent",
            "messages": [
                {"role": "system", "content": "Use solver.py"},
                {"role": "user", "content": "Show tables"},
                {"role": "assistant", "content": '{"tool":"list_tables","arguments":{}}'},
            ],
        }

    def load(self, limit=4096):
        self.path.write_text(json.dumps(self.record) + "\n", encoding="utf-8")
        return read_sft_records(self.path, ChatTokenizer(), limit)

    def test_only_final_assistant_is_completion(self):
        row = self.load()[0]
        self.assertTrue(row["prompt"].endswith("<assistant>"))
        self.assertEqual(row["completion"], self.record["messages"][-1]["content"] + "<end>")
        self.assertNotIn("Show tables", row["completion"])
        self.assertEqual(len(row["completion_mask"]), len(row["input_ids"]))
        self.assertEqual(row["completion_mask"],
                         [0] * len(row["prompt"]) + [1] * len(row["completion"]))

    def test_prior_assistant_stays_in_prompt(self):
        self.record["messages"][2:2] = [
            {"role": "assistant", "content": '{"tool":"list_tables","arguments":{}}'},
            {"role": "user", "content": "Tool result: orders"},
        ]
        row = self.load()[0]
        self.assertIn("Tool result: orders", row["prompt"])
        self.assertNotIn("orders", row["completion"])

    def test_long_target_is_rejected_with_line_number(self):
        with self.assertRaisesRegex(ValueError, r"train.jsonl:1:.*exceeds"):
            self.load(limit=10)

    def test_legacy_contract_rejected(self):
        self.record["tool_mode"] = "legacy"
        with self.assertRaisesRegex(ValueError, "code-agent"):
            self.load()

    def test_invalid_tool_arguments_rejected(self):
        self.record["messages"][-1]["content"] = '{"tool":"execute_sql","arguments":{}}'
        with self.assertRaisesRegex(ValueError, "train.jsonl:1:"):
            self.load()

    def test_missing_messages_rejected(self):
        self.record.pop("messages")
        with self.assertRaisesRegex(ValueError, "messages must contain"):
            self.load()

    def test_empty_file_rejected(self):
        self.path.write_text("\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "No training records"):
            read_sft_records(self.path, ChatTokenizer(), 4096)

    def test_cli_defaults_use_original_weights_and_qlora(self):
        args = build_parser().parse_args([])
        self.assertTrue(args.load_in_4bit)
        self.assertNotIn("AWQ", args.base_model)
        self.assertFalse(build_parser().parse_args(["--no-load-in-4bit"]).load_in_4bit)


if __name__ == "__main__":
    unittest.main()

import unittest

from src.prompt_budget import fit_messages


class CharacterTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m["role"] + ":" + m["content"] for m in messages)

    def encode(self, text, **kwargs):
        return list(text)


class PromptBudgetTests(unittest.TestCase):
    def test_short_prompt_is_unchanged(self):
        messages = [{"role": "system", "content": "schema"}, {"role": "user", "content": "question"}]
        text, info = fit_messages(CharacterTokenizer(), messages, 100)
        self.assertEqual(text, CharacterTokenizer().apply_chat_template(messages))
        self.assertEqual(info["compactions"], [])

    def test_compaction_keeps_columns_contract_question_and_periods(self):
        system = "workflow " * 300 + "\nI. BỘ LUẬT\n" + "duplicated rule " * 300
        system += "\nII. THÔNG TIN\n### CẤU TRÚC BẢNG\n|ma_don|Mã đơn|VARCHAR|" + "sample " * 300 + "|\nIII. TOOL\ncount_distinct(frame,ma_don)"
        question = "q_original quý 4/2025\nstart=2025-10-01 end=2025-12-31\n### LUẬT RULEBOOK ÁP DỤNG\nKhông huỷ/trả\nOBSERVATIONS: columns verified"
        messages = [{"role": "system", "content": system}, {"role": "user", "content": question}]
        text, info = fit_messages(CharacterTokenizer(), messages, 1500)
        for required in ("ma_don", "Mã đơn", "VARCHAR", "count_distinct(frame,ma_don)", question):
            self.assertIn(required, text)
        self.assertLessEqual(info["input_tokens"], 1500)
        self.assertEqual(messages[0]["content"], system)

    def test_overflow_never_splices_partial_messages(self):
        with self.assertRaisesRegex(ValueError, "refusing to cut"):
            fit_messages(CharacterTokenizer(), [{"role": "user", "content": "important " * 100}], 10)

    def test_question_rules_replace_duplicate_system_rules_even_below_limit(self):
        messages = [
            {"role": "system", "content": "workflow\nI. BỘ LUẬT\nDUPLICATE_RULE\nII. THÔNG TIN\ncolumns\nIII. TOOL\nquery"},
            {"role": "user", "content": "question\n### LUẬT RULEBOOK ÁP DỤNG\nRELEVANT_RULE"},
        ]
        text, info = fit_messages(CharacterTokenizer(), messages, 10000)
        self.assertNotIn("DUPLICATE_RULE", text)
        for required in ("RELEVANT_RULE", "columns", "query", "question"):
            self.assertIn(required, text)
        self.assertEqual(info["input_tokens"], len(text))
        self.assertIn("DUPLICATE_RULE", messages[0]["content"])


if __name__ == "__main__":
    unittest.main()

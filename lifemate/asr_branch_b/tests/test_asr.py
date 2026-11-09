from __future__ import annotations

import unittest

from src.asr import edit_alignment, edit_counts, normalize_words, score_texts, token_error_weights


class AlignmentTests(unittest.TestCase):
    def test_baseline_normalization(self):
        self.assertEqual(normalize_words("TÔI, muốn 12 ly cà phê!"), ["tôi", "muốn", "12", "ly", "cà", "phê"])

    def test_substitution_and_deletion_mark_only_reference_words(self):
        reference = ["tôi", "cần", "nước"]
        hypothesis = ["tôi", "muốn"]
        alignment = edit_alignment(reference, hypothesis)
        self.assertEqual(alignment, [(0, "match"), (1, "deletion"), (2, "substitution")])
        self.assertEqual(edit_counts(reference, hypothesis), (1, 1, 0))
        weights = token_error_weights(
            "tôi cần nước",
            "tôi muốn",
            [(0, 3), (4, 8), (9, 13)],
            1.5,
        )
        self.assertEqual(weights, [1.0, 1.5, 1.5])

    def test_insertions_do_not_change_target_weights(self):
        weights = token_error_weights(
            "tôi cần nước",
            "tôi rất cần nước",
            [(0, 3), (4, 8), (9, 13)],
            1.5,
        )
        self.assertEqual(weights, [1.0, 1.0, 1.0])
        self.assertEqual(edit_counts(["tôi", "cần"], ["tôi", "rất", "cần"]), (0, 0, 1))

    def test_scores_include_corpus_wer_cer_and_edit_counts(self):
        result = score_texts(["tôi cần nước"], ["tôi muốn"])
        self.assertEqual(result["substitutions"], 1)
        self.assertEqual(result["deletions"], 1)
        self.assertEqual(result["insertions"], 0)
        self.assertAlmostEqual(result["wer"], 2 / 3)
        self.assertGreater(result["cer"], 0)


if __name__ == "__main__":
    unittest.main()

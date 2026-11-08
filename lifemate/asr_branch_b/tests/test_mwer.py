import unittest

from train_mwer import word_errors, unique_hypotheses

try:
    import torch
except ImportError:
    torch = None


class RiskTests(unittest.TestCase):
    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_raw_whisper_beams_keep_prefix_and_eos_for_scoring(self):
        from transformers import WhisperConfig, WhisperForConditionalGeneration
        from train_mwer import generate_candidates
        model = WhisperForConditionalGeneration(WhisperConfig(
            vocab_size=32, num_mel_bins=4, d_model=8,
            encoder_layers=1, decoder_layers=1, encoder_attention_heads=2,
            decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16,
            max_source_positions=4, max_target_positions=12,
            decoder_start_token_id=1, bos_token_id=1, eos_token_id=2,
            pad_token_id=2, suppress_tokens=[], begin_suppress_tokens=[],
        )).eval()
        model.generation_config.forced_eos_token_id = 2
        with torch.no_grad():
            sequences = generate_candidates(model, torch.randn(1, 4, 8), [1, 3, 4], 4, 3)
        self.assertEqual(sequences.shape[0], 4)
        for row in sequences.tolist():
            self.assertEqual(row[:3], [1, 3, 4])
            self.assertIn(2, row[3:])
        candidates = unique_hypotheses(sequences, 1, 2)
        self.assertGreaterEqual(len(candidates), 2)
        self.assertTrue(all(h[:2] == [3, 4] and h[-1] == 2 for h in candidates))

    def test_word_error_counts_include_insertions_deletions(self):
        self.assertEqual(word_errors("Tôi muốn cà phê", "tôi muốn trà"), 2)
        self.assertEqual(word_errors("", "thêm từ"), 2)

    @unittest.skipIf(torch is None, "PyTorch is required for gradient checks")
    def test_two_pass_gradient_matches_expected_risk(self):
        from train_mwer import risk_coefficients
        scores = torch.tensor([-4., -2., -3.], requires_grad=True)
        errors = torch.tensor([0., 3., 1.])
        expected = (torch.softmax(scores / 0.7, 0) * errors).sum()
        exact, = torch.autograd.grad(expected, scores)
        coefficients, risk = risk_coefficients(scores, errors, 0.7)
        actual, = torch.autograd.grad((scores * coefficients).sum(), scores)
        torch.testing.assert_close(exact, actual)
        torch.testing.assert_close(risk, expected.detach())
        self.assertLess(float(actual[0]), 0.)  # descent increases probability of error-free candidate

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_equal_risks_have_no_mwer_gradient(self):
        from train_mwer import risk_coefficients
        coefficients, _ = risk_coefficients(torch.tensor([-5., -1.]), torch.tensor([2., 2.]))
        torch.testing.assert_close(coefficients, torch.zeros(2))

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_candidates_preserve_eos_and_remove_duplicates_and_truncations(self):
        seqs = torch.tensor([[1, 3, 4, 2, 2], [1, 3, 4, 2, 2], [1, 3, 5, 5, 5]])
        self.assertEqual(unique_hypotheses(seqs, 1, 2), [[3, 4, 2]])

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_sequence_score_masks_prefix_but_scores_eos(self):
        from train_mwer import sequence_score
        from types import SimpleNamespace
        logits = torch.zeros(1, 3, 6, requires_grad=True)

        class Model:
            config = SimpleNamespace(decoder_start_token_id=1)

            def __call__(self, **kwargs):
                self.decoder = kwargs["decoder_input_ids"]
                return SimpleNamespace(logits=logits)

        model = Model()
        score, ce = sequence_score(model, torch.zeros(1), [3, 4, 2], 1)
        score.backward()
        self.assertEqual(model.decoder.tolist(), [[1, 3, 4]])
        self.assertEqual(float(logits.grad[:, 0].abs().sum()), 0.)
        self.assertGreater(float(logits.grad[:, 2].abs().sum()), 0.)
        torch.testing.assert_close(score, -2 * ce)

    @unittest.skipIf(torch is None, "PyTorch is required")
    def test_tiny_whisper_two_pass_parameter_gradients(self):
        from transformers import WhisperConfig, WhisperForConditionalGeneration
        from train_mwer import sequence_score, risk_coefficients
        import copy
        torch.manual_seed(7)
        config = WhisperConfig(vocab_size=32, num_mel_bins=4, d_model=8,
                               encoder_layers=1, decoder_layers=1,
                               encoder_attention_heads=2, decoder_attention_heads=2,
                               encoder_ffn_dim=16, decoder_ffn_dim=16,
                               max_source_positions=4, max_target_positions=12,
                               decoder_start_token_id=1, bos_token_id=1,
                               eos_token_id=2, pad_token_id=0, use_cache=False)
        model = WhisperForConditionalGeneration(config).eval()
        recompute = copy.deepcopy(model)
        features = torch.randn(1, 4, 8)
        hypotheses = [[3, 4, 2], [3, 5, 6, 2]]
        errors = torch.tensor([0., 2.])
        scores = torch.stack([sequence_score(model, features, h, 1)[0] for h in hypotheses])
        exact = (torch.softmax(scores, 0) * errors).sum()
        exact.backward()
        with torch.no_grad():
            detached = torch.stack([sequence_score(recompute, features, h, 1)[0] for h in hypotheses])
        coefficients, _ = risk_coefficients(detached, errors)
        recompute.train()
        recompute.gradient_checkpointing_enable()
        for h, c in zip(hypotheses, coefficients):
            (sequence_score(recompute, features, h, 1)[0] * c).backward()
        for p, q in zip(model.parameters(), recompute.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)

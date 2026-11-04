import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.llm import detect_hardware_profile, verify_model_parameter_budget


class LLMHardwareProfileTests(unittest.TestCase):
    def profile_for(self, gpu_count: int, vram_gb: int):
        torch = SimpleNamespace(
            cuda=SimpleNamespace(
                is_available=lambda: gpu_count > 0,
                device_count=lambda: gpu_count,
                get_device_properties=lambda _index: SimpleNamespace(total_memory=vram_gb * 1024**3),
            )
        )
        with patch.dict(sys.modules, {"torch": torch}):
            return detect_hardware_profile()

    def test_local_16gb_uses_qwen25_context_profile(self):
        profile = self.profile_for(1, 16)

        self.assertEqual(profile.profile_name, "local_16gb")
        self.assertEqual(profile.max_model_len, 16384)
        self.assertEqual(profile.max_num_seqs, 8)
        self.assertEqual(profile.max_num_batched_tokens, 4096)

    def test_server_uses_long_context_with_bounded_concurrency(self):
        profile = self.profile_for(2, 32)

        self.assertEqual(profile.profile_name, "server_64gb")
        self.assertEqual(profile.max_model_len, 24576)
        self.assertEqual(profile.max_num_seqs, 64)
        self.assertEqual(profile.max_num_batched_tokens, 8192)

    def test_two_16gb_gpus_do_not_select_server_context_profile(self):
        profile = self.profile_for(2, 16)

        self.assertEqual(profile.profile_name, "local_16gb")
        self.assertEqual(profile.max_model_len, 16384)

    def test_default_parameter_budget_matches_qwen25_model(self):
        self.assertEqual(
            verify_model_parameter_budget("Qwen2.5-Coder-14B-Instruct-AWQ"),
            14_770_000_000,
        )


if __name__ == "__main__":
    unittest.main()

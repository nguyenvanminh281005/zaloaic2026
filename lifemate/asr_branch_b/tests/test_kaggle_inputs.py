import tempfile
import unittest
from pathlib import Path

from src.kaggle_inputs import find_ce_checkpoint


class KaggleInputTests(unittest.TestCase):
    def make_checkpoint(self, root, name):
        path = root / name
        path.mkdir(parents=True)
        (path / "config.json").write_text("{}")
        (path / "model.safetensors").touch()
        return path

    def test_flat_dataset_root_matches_only_explicit_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wanted = self.make_checkpoint(root, "datasets/owner/lifemate-asr-ce-epoch2")
            self.make_checkpoint(root, "datasets/owner/unrelated-model")
            self.assertEqual(find_ce_checkpoint(root, "checkpoint-epoch-002", "lifemate-asr-ce-epoch2"), wanted)

    def test_nested_notebook_output_selects_requested_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wanted = self.make_checkpoint(root, "ce/asr-model/checkpoint-epoch-002")
            self.make_checkpoint(root, "ce/asr-model/checkpoint-epoch-003")
            self.assertEqual(find_ce_checkpoint(root, "checkpoint-epoch-002"), wanted)

    def test_flat_dataset_requires_explicit_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root, "lifemate-asr-ce-epoch2")
            with self.assertRaises(RuntimeError):
                find_ce_checkpoint(root, "checkpoint-epoch-002")

    def test_duplicate_epoch_inputs_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_checkpoint(root, "first/checkpoint-epoch-002")
            self.make_checkpoint(root, "second/checkpoint-epoch-002")
            with self.assertRaises(RuntimeError):
                find_ce_checkpoint(root, "checkpoint-epoch-002")

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from train import prune_checkpoints, save_checkpoint


class CheckpointTests(unittest.TestCase):
    def test_pruning_keeps_latest_numeric_epoch_and_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("checkpoint-epoch-999", "checkpoint-epoch-1000", "checkpoint-epoch-notes"):
                (root / name).mkdir()
            (root / "metrics.jsonl").touch()
            prune_checkpoints(root, 1)
            self.assertFalse((root / "checkpoint-epoch-999").exists())
            self.assertTrue((root / "checkpoint-epoch-1000").exists())
            self.assertTrue((root / "checkpoint-epoch-notes").exists())
            self.assertTrue((root / "metrics.jsonl").exists())

    def test_training_state_is_optional_and_enabled_by_default(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Mock(config=SimpleNamespace(use_cache=False))
            processor, optimizer, scheduler, scaler, torch = (Mock() for _ in range(5))
            args = (Path(directory), model, processor, optimizer, scheduler,
                    1, 10, 30, {}, [], [], None, None, scaler, torch)
            save_checkpoint(*args, save_training_state=False)
            torch.save.assert_not_called()
            optimizer.state_dict.assert_not_called()
            model.save_pretrained.assert_called_once()
            save_checkpoint(*args)
            torch.save.assert_called_once()
            self.assertEqual(torch.save.call_args.args[0]["next_epoch"], 1)


if __name__ == "__main__":
    unittest.main()

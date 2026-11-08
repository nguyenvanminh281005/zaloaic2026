"""Resolve explicitly selected CE checkpoints in Kaggle notebook inputs."""
from pathlib import Path


def find_ce_checkpoint(inputs: Path, checkpoint_name: str, dataset_name: str | None = None) -> Path:
    candidates = set()
    for config in inputs.rglob("config.json"):
        path = config.parent
        # Kaggle expands uploaded checkpoint archives directly into the dataset root.
        if path.name != checkpoint_name and (dataset_name is None or path.name != dataset_name):
            continue
        if any((path / name).is_file() for name in (
            "model.safetensors", "pytorch_model.bin", "model.safetensors.index.json",
        )):
            candidates.add(path)
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one CE input for {checkpoint_name} (dataset={dataset_name}), "
            f"found {sorted(candidates)}"
        )
    return candidates.pop()

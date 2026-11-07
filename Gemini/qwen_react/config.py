import json
from pathlib import Path


def load(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["max_seq_length"] < 128:
        raise ValueError("max_seq_length too small")
    return config


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")

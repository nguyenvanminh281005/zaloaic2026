from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

# Data layout (relative to lifemate/): ../data/lifemate/<split>/{<split>.jsonl, <split>_tools_catalog.json, audio/, zaic_tools/}
DEFAULT_ROOT = Path("../data/lifemate")

CATEGORY_EXEC = "exec"  # gold has tool calls and no sys.ask_missing_info
CATEGORY_ASK = "ask"  # gold contains sys.ask_missing_info
CATEGORY_OOS = "oos"  # gold is empty: no installed app can handle the request
CATEGORIES = (CATEGORY_EXEC, CATEGORY_ASK, CATEGORY_OOS)

def split_dir(root: Path, split: str) -> Path:
    return Path(root) / split


def load_samples(root: Path, split: str, ids: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """Read <split>.jsonl. If `ids` is given, keep only those samples (in file order)."""
    path = split_dir(root, split) / f"{split}.jsonl"
    keep = set(ids) if ids is not None else None
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            if keep is None or sample["id"] in keep:
                samples.append(sample)
    return samples


def load_catalog(root: Path, split: str) -> Dict[str, Any]:
    path = split_dir(root, split) / f"{split}_tools_catalog.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def tool_specs(catalog: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """{tool name: tool spec} for every tool of every app in the catalog."""
    return {t["name"]: t for app in catalog["apps"] for t in app["tools"]}


def fuzzy_params(spec: Dict[str, Any]) -> set:
    """Parameter names marked `x-match: fuzzy` (free text, scored by token-F1)."""
    props = spec.get("parameters", {}).get("properties", {})
    return {name for name, p in props.items() if p.get("x-match") == "fuzzy"}


def audio_path(root: Path, split: str, relative: str) -> Path:
    return split_dir(root, split) / relative


def category(sample: Dict[str, Any]) -> str:
    calls = sample["label"]["tool_calls"]
    if not calls:
        return CATEGORY_OOS
    if any(c["name"] == "sys.ask_missing_info" for c in calls):
        return CATEGORY_ASK
    return CATEGORY_EXEC


def read_ids(path: Path) -> List[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def user_audios(sample: Dict[str, Any]) -> List[str]:
    """Relative paths of every user audio of a sample: history turns first, then the final request."""
    return [t["audio"] for t in sample.get("history", []) if t["role"] == "user"] + [sample["audio"]]


def gold_transcripts(samples: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """{audio path: audio_text} from the labelled split, standing in for ASR output."""
    out = {}
    for s in samples:
        out[s["audio"]] = s["audio_text"]
        for t in s.get("history", []):
            if t["role"] == "user":
                out[t["audio"]] = t["audio_text"]
    return out


def load_transcripts(path: Path) -> Dict[str, str]:
    """ASR cache: one {"audio": <relative path>, "text": ...} per line."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["audio"]] = row["text"]
    return out

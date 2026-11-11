from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence


class OptFilter:
    """Drops optional arguments that the gold calls of a tool almost never pass.

    Rates are measured per (tool, parameter) on labelled samples: a key goes when it appears in fewer than `threshold` of that tool's gold
    calls. Required parameters and x-one-of groups are never touched, and tools seen fewer than `min_calls` times (e.g. the 34 tools that
    exist only in public_test) are left alone because the rates would be guesses.
    """

    def __init__(self, samples: Sequence[Dict[str, Any]], specs: Dict[str, Dict[str, Any]], threshold: float = 0.2, min_calls: int = 10):
        self.specs, self.threshold, self.min_calls = specs, threshold, min_calls
        self.total: Counter = Counter()
        self.present: Counter = Counter()
        for sample in samples:
            for call in sample["label"]["tool_calls"]:
                self.total[call["name"]] += 1
                for key in call.get("arguments") or {}:
                    self.present[(call["name"], key)] += 1

    def apply(self, call: Dict[str, Any], text: Optional[str] = None) -> List[str]:
        """Remove the rare optional keys from call["arguments"] in place; returns what was removed as ["tool.key", ...].

        With `text` (the request): a key whose string value the user said word for word (3+ characters) stays. Gold passes
        smart_home.get_status.room in 7% of its calls, but always when the request names the room.
        """
        name, spec, n = call["name"], self.specs.get(call["name"]), self.total[call["name"]]
        if spec is None or n < self.min_calls or not isinstance(call.get("arguments"), dict):
            return []
        params = spec.get("parameters", {})
        keep = set(params.get("required", [])) | {k for group in params.get("x-one-of") or [] for k in group}
        said = (lambda v: isinstance(v, str) and len(v) >= 3 and v.lower() in text.lower()) if text else (lambda v: False)
        gone = [k for k in list(call["arguments"]) if k not in keep and self.present[(name, k)] / n < self.threshold and not said(call["arguments"][k])]
        for key in gone:
            del call["arguments"][key]
        return [f"{name}.{key}" for key in gone]

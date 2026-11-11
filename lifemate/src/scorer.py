from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data import CATEGORIES, category, fuzzy_params, load_catalog, load_samples, open_env, tool_specs

# Scoring rules (challenge.zalo.ai/portal/lifemate, tab Evaluation):
#   gold empty      -> 1 if the submission is also empty, else 0
#   otherwise       -> 0 if state_hash differs from gold or M == 0, else F1 with P = M / (M + U), R = M / |G|
#   final score     -> 100 / N * sum(score_i)
# A submitted call matches a gold call when the tool name is the same, every non-fuzzy argument is identical and every
# fuzzy argument has token-F1 > 0.6 (lowercase + Unicode NFC). Each call matches at most one call; order is ignored.
# U counts unmatched submitted calls, including calls rejected with a schema error.
#
# Assumptions where the page is silent (kept explicit so they are easy to revisit):
#   - arguments whose value is empty (None, "", [], {}) are treated as absent, like the schema validator does;
#   - the state_hash used for scoring is the one obtained by replaying the submitted calls, as the organisers do.

FUZZY_THRESHOLD = 0.6
_EMPTY = (None, "", [], {})
_TOKEN = re.compile(r"\w+")


def fuzzy_tokens(text: Any) -> List[str]:
    if text is None:
        return []
    return _TOKEN.findall(unicodedata.normalize("NFC", str(text)).lower())


def token_f1(pred: Any, ref: Any) -> float:
    """Token-level F1 between two free-text values (multiset overlap of word tokens)."""
    p, r = fuzzy_tokens(pred), fuzzy_tokens(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    overlap = sum((Counter(p) & Counter(r)).values())
    if overlap == 0:
        return 0.0
    precision, recall = overlap / len(p), overlap / len(r)
    return 2 * precision * recall / (precision + recall)


def _present(arguments: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    return {k: v for k, v in (arguments or {}).items() if v not in _EMPTY}


def calls_match(pred: Dict[str, Any], gold: Dict[str, Any], fuzzy: set) -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    p_args, g_args = _present(pred.get("arguments")), _present(gold.get("arguments"))
    if set(p_args) != set(g_args):
        return False
    for key, g_val in g_args.items():
        p_val = p_args[key]
        if key in fuzzy:
            if token_f1(p_val, g_val) <= FUZZY_THRESHOLD:
                return False
        elif p_val != g_val:
            return False
    return True


def count_matches(pred_calls: Sequence[Dict[str, Any]], gold_calls: Sequence[Dict[str, Any]], specs: Dict[str, Dict[str, Any]]) -> int:
    """Maximum one-to-one matching between submitted and gold calls (bipartite matching, order ignored)."""
    return len(match_pairs(pred_calls, gold_calls, specs))


def match_pairs(pred_calls: Sequence[Dict[str, Any]], gold_calls: Sequence[Dict[str, Any]], specs: Dict[str, Dict[str, Any]]) -> Dict[int, int]:
    """A maximum one-to-one matching as {submitted call index: gold call index}."""
    edges = [
        [j for j, g in enumerate(gold_calls) if calls_match(p, g, fuzzy_params(specs.get(g.get("name"), {})))]
        for p in pred_calls
    ]
    gold_owner: Dict[int, int] = {}

    def assign(i: int, seen: set) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in gold_owner or assign(gold_owner[j], seen):
                gold_owner[j] = i
                return True
        return False

    for i in range(len(pred_calls)):
        assign(i, set())
    return {i: j for j, i in gold_owner.items()}


def sample_score(pred_calls: Sequence[Dict[str, Any]], gold_calls: Sequence[Dict[str, Any]], hash_ok: bool, specs: Dict[str, Dict[str, Any]]) -> Tuple[float, int]:
    """Score of one sample in [0, 1] and the number of matched calls M."""
    if not gold_calls:
        return (1.0 if not pred_calls else 0.0), 0
    m = count_matches(pred_calls, gold_calls, specs)
    if not hash_ok or m == 0:
        return 0.0, m
    precision = m / len(pred_calls)
    recall = m / len(gold_calls)
    return 2 * precision * recall / (precision + recall), m


def replay(root: Path, split: str, sample_id: str, calls: Sequence[Dict[str, Any]]) -> Tuple[str, int]:
    """Replay calls on a fresh session: (state_hash, number of calls rejected with a schema error)."""
    env = open_env(root, split, sample_id)
    rejected = 0
    for c in calls:
        result = env.call(c.get("name", ""), c.get("arguments") or {})
        if result.get("ok") is False:
            rejected += 1
    return env.get_state_hash(), rejected


@dataclass
class SampleResult:
    id: str
    category: str
    score: float
    matched: int
    n_pred: int
    n_gold: int
    hash_ok: bool
    rejected: int
    submitted_hash_ok: bool
    missing: bool = False


@dataclass
class Report:
    results: List[SampleResult] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.results)

    @property
    def final_score(self) -> float:
        return 100.0 * sum(r.score for r in self.results) / self.n if self.n else 0.0

    def summary(self) -> Dict[str, Any]:
        with_gold = [r for r in self.results if r.n_gold > 0]
        hash_ok = [r for r in with_gold if r.hash_ok]
        by_cat = {}
        for cat in CATEGORIES:
            rs = [r for r in self.results if r.category == cat]
            by_cat[cat] = {"n": len(rs), "score": round(100.0 * sum(r.score for r in rs) / len(rs), 2) if rs else None}
        return {
            "n": self.n,
            "final_score": round(self.final_score, 2),
            "hash_match_rate": round(100.0 * len(hash_ok) / len(with_gold), 2) if with_gold else None,
            "mean_f1_when_hash_ok": round(sum(r.score for r in hash_ok) / len(hash_ok), 4) if hash_ok else None,
            "by_category": by_cat,
            "rejected_calls": sum(r.rejected for r in self.results),
            "submitted_hash_mismatch": sum(1 for r in self.results if not r.missing and not r.submitted_hash_ok),
            "missing_lines": sum(1 for r in self.results if r.missing),
        }


def load_submission(path: Path) -> Dict[str, Dict[str, Any]]:
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    return rows


def evaluate(submission: Dict[str, Dict[str, Any]], root: Path, split: str = "train", ids: Optional[Sequence[str]] = None) -> Report:
    """Score a submission ({id: row}) against the labelled split. Samples without a submission line score 0."""
    samples = load_samples(root, split, ids)
    specs = tool_specs(load_catalog(root, split))
    report = Report()
    for sample in samples:
        gold_calls = sample["label"]["tool_calls"]
        gold_hash, _ = replay(root, split, sample["id"], gold_calls)
        row = submission.get(sample["id"])
        if row is None:
            report.results.append(SampleResult(sample["id"], category(sample), 0.0, 0, 0, len(gold_calls), False, 0, False, missing=True))
            continue
        pred_calls = row.get("tool_calls") or []
        pred_hash, rejected = replay(root, split, sample["id"], pred_calls)
        hash_ok = pred_hash == gold_hash
        score, m = sample_score(pred_calls, gold_calls, hash_ok, specs)
        report.results.append(
            SampleResult(sample["id"], category(sample), score, m, len(pred_calls), len(gold_calls), hash_ok, rejected, row.get("state_hash") == pred_hash)
        )
    return report

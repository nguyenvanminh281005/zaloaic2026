from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from lifemate.agent.specs import installed_tool_names, to_json

WEEKDAYS = ("Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật")


def fold_words(text: str) -> List[str]:
    """Words with accents folded (đ -> d), plus every pair of neighbouring words: the units BM25 matches on."""
    decomposed = unicodedata.normalize("NFD", str(text or "").lower().replace("đ", "d"))
    words = re.findall(r"[^\W_]+", "".join(c for c in decomposed if not unicodedata.combining(c)))
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def _request_text(sample: Dict[str, Any], transcripts: Optional[Dict[str, str]] = None) -> str:
    if transcripts is None:
        return sample.get("audio_text", "")
    return transcripts.get(sample["audio"], "")


def _previous_user_text(sample: Dict[str, Any], transcripts: Optional[Dict[str, str]] = None) -> str:
    users = [t for t in sample.get("history", []) if t["role"] == "user"]
    if not users:
        return ""
    return users[-1].get("audio_text", "") if transcripts is None else transcripts.get(users[-1]["audio"], "")


class ExampleBank:
    """Labelled train samples retrieved by BM25 over words and word pairs of the request, shown to the LLM as few-shot examples."""

    def __init__(self, samples: Sequence[Dict[str, Any]], k1: float = 1.2, b: float = 0.75):
        self.samples = list(samples)
        self.docs = [Counter(fold_words(_request_text(s))) for s in self.samples]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(w for d in self.docs for w in d)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def _score(self, query: Counter, i: int) -> float:
        doc, length = self.docs[i], self.lengths[i]
        score = 0.0
        for w, qf in query.items():
            tf = doc.get(w, 0)
            if tf:
                score += qf * self.idf.get(w, 0.0) * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * length / self.avg_len))
        return score

    def top_k(self, sample: Dict[str, Any], transcripts: Dict[str, str], k: int = 3) -> List[Dict[str, Any]]:
        """Most similar labelled samples (score above 0) whose gold calls only use tools installed for `sample` (plus sys)."""
        query = Counter(fold_words(_request_text(sample, transcripts)))
        allowed = set(installed_tool_names(sample))
        scored = []
        for i, s in enumerate(self.samples):
            if s["id"] == sample.get("id"):
                continue
            if any(c["name"] not in allowed for c in s["label"]["tool_calls"]):
                continue
            score = self._score(query, i)
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [self.samples[i] for _, i in scored[:k]]


def format_call(call: Dict[str, Any]) -> str:
    args = ", ".join(f"{k}={to_json(v)}" for k, v in (call.get("arguments") or {}).items())
    return f"{call['name']}({args})"


def format_examples(examples: Sequence[Dict[str, Any]]) -> str:
    """Few-shot block for the Vietnamese system prompt (the English prompt uses lifemate.agent.prompts.format_shots)."""
    if not examples:
        return ""
    lines = ["Ví dụ các yêu cầu tương tự đã xử lý đúng (ID chỉ là minh hoạ, luôn lấy ID thật từ kết quả tool):"]
    for s in examples:
        now = s["context"]["current_time"]
        weekday = WEEKDAYS[datetime.fromisoformat(now).weekday()]
        prev = _previous_user_text(s)
        lines.append(f"- Lúc {now[:16]} ({weekday}){' | lượt trước: “' + prev + '”' if prev else ''} | người dùng: “{s['audio_text']}”")
        calls = s["label"]["tool_calls"]
        lines.append("  → " + (" ; ".join(format_call(c) for c in calls) if calls else "không gọi tool nào"))
    return "\n".join(lines)

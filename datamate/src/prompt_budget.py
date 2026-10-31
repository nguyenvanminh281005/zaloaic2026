"""Fit complete chat messages without splicing unrelated token fragments.

Schema column names, tool contracts, the question, resolved periods and observations
are preserved. Large duplicated documentation can be compacted at section boundaries.
"""
from __future__ import annotations

import re
from typing import Any


def _compact_schema(text: str) -> str:
    lines = []
    in_readme = False
    in_conventions = False
    for line in text.splitlines():
        if line.startswith("### MÔ TẢ CỬA HÀNG"):
            in_readme = True
        if line.startswith("### CẤU TRÚC BẢNG"):
            in_readme = False
        if in_readme:
            if line.startswith("## Quy ước"):
                in_conventions = True
            # README column lists duplicate the complete schema printed below.
            if not in_conventions and not line.startswith("### MÔ TẢ"):
                continue
        if line.startswith("|") and len(line.split("|")) >= 6:
            cells = line.split("|")
            # Keep SQL name, original label and type; remove only sample/preview notes.
            line = "|" + "|".join(cells[1:4]) + "|"
        lines.append(line)
    return "\n".join(lines)


def fit_messages(tokenizer: Any, messages: list[dict], max_input_tokens: int) -> tuple[str, dict]:
    current = [dict(message) for message in messages]

    def render():
        text = tokenizer.apply_chat_template(current, tokenize=False, add_generation_prompt=True)
        return text, len(tokenizer.encode(text, add_special_tokens=False))

    prompt, original = render()
    size = original
    actions = []
    if size > max_input_tokens:
        for message in current:
            if message["role"] == "system":
                message["content"] = _compact_schema(message["content"])
        actions.append("schema_samples_and_duplicate_readme_columns")
        prompt, size = render()
    has_question_rules = any("### LUẬT RULEBOOK ÁP DỤNG" in m["content"] for m in current if m["role"] == "user")
    if size > max_input_tokens and has_question_rules:
        for message in current:
            if message["role"] != "system":
                continue
            content = message["content"]
            start, end = content.find("\nI. BỘ LUẬT"), content.find("\nII. THÔNG TIN")
            if 0 <= start < end:
                message["content"] = content[:start] + "\nI. BỘ LUẬT\nTheo khối LUẬT RULEBOOK ÁP DỤNG trong câu hỏi.\n" + content[end:]
        actions.append("duplicate_full_rulebook")
        prompt, size = render()
    if size > max_input_tokens:
        # Error feedback and the original user question stay; the old generated JSON
        # is redundant with the execution log and current observations.
        current = [m for m in current if m["role"] != "assistant"]
        actions.append("old_assistant_plan")
        prompt, size = render()
    if size > max_input_tokens:
        for message in current:
            if message["role"] != "system":
                continue
            split = message["content"].find("\nI. BỘ LUẬT")
            if split >= 0:
                message["content"] = (
                    "Bạn là agent DataMate. Chỉ trả JSON theo schema. Câu hỏi quyết định yêu cầu, rulebook quyết định "
                    "cách tính. Dùng đúng tên bảng/cột và tool contract dưới đây; số liệu chỉ lấy từ tool, không suy đoán "
                    "thuộc tính thiếu. unanswerable=thiếu dữ liệu; abstain=chưa giải được.\n" + message["content"][split:]
                )
        actions.append("verbose_system_workflow")
        prompt, size = render()
    metadata = {"original_input_tokens": original, "input_tokens": size, "limit": max_input_tokens,
                "compactions": actions}
    if size > max_input_tokens:
        raise ValueError(f"Prompt still exceeds context ({size}>{max_input_tokens}); refusing to cut schema/tool/question tokens.")
    return prompt, metadata

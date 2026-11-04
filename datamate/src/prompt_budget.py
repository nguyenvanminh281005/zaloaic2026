"""Fit complete chat messages without splicing unrelated token fragments.

Schema column names, tool contracts, the question, resolved periods and observations
are preserved. Large duplicated documentation can be compacted at section boundaries.
"""
from __future__ import annotations

import re
from typing import Any, Optional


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


def _dense_schema(text: str) -> str:
    """Retain every SQL column and its original label, without Markdown overhead."""
    return re.sub(
        r"^\|\s*`([^`]+)`\s*\|\s*([^|]+)\|\s*([^|]+)\|[^\n]*$",
        lambda m: m[1] + "=" + m[2].strip() + " (" + m[3].strip() + ")", text, flags=re.M,
    )


def fit_message_list(
    tokenizer: Any, messages: list[dict], max_input_tokens: int, chat_kwargs: Optional[dict] = None
) -> tuple[list[dict], str, dict]:
    """Compact `messages` until the rendered prompt fits; returns (messages, prompt, metadata).

    The returned message list is what the model actually sees, so the API teacher and the SFT data
    use it too: teacher prompt == student training prompt == inference prompt."""
    current = [dict(message) for message in messages]
    kwargs = dict(chat_kwargs or {})

    def render():
        text = tokenizer.apply_chat_template(current, tokenize=False, add_generation_prompt=True, **kwargs)
        return text, len(tokenizer.encode(text, add_special_tokens=False))

    prompt, original = render()
    size = original
    actions = []
    if current and current[0].get("content", "").startswith("DATA_AGENT_STRUCTURED_V1\n"):
        # The loop has already compacted history while retaining documentation,
        # question, every live ID/schema and recent observations. Never erase a
        # long JSON line here: it could be the only source of a rule or result ID.
        if size > max_input_tokens:
            raise ValueError(f"Structured data-agent context exceeds limit ({size}>{max_input_tokens}); increase model context or reduce source scope.")
        return current, prompt, {"original_input_tokens": original, "input_tokens": size,
                        "limit": max_input_tokens, "compactions": [], "sent_messages": current}
    from src.answer_relevance import JUDGE_SYSTEM_PROMPT_VI
    if current and current[0].get('content') == JUDGE_SYSTEM_PROMPT_VI:
        if size > max_input_tokens:
            raise ValueError(f"Answer relevance review exceeds context ({size}>{max_input_tokens}); refusing to drop its question or proposal.")
        return current, prompt, {"original_input_tokens":original, "input_tokens":size,
                        "limit":max_input_tokens, "compactions":[]}
    if any(m["role"] == "user" and "### Câu hỏi\n" in m["content"] and "### Bảng được cấp" in m["content"] for m in current):
        # Code-agent conversations contain tool observations, not legacy plans.
        # Never apply line-length filters that can erase a question or JSON result.
        while size > max_input_tokens and len(current) > 4:
            del current[2]
            actions.append("old_code_agent_message")
            prompt, size = render()
        if size > max_input_tokens:
            raise ValueError(f"Code-agent question/latest observation exceeds context ({size}>{max_input_tokens}); reduce the requested preview or read range.")
        return current, prompt, {"original_input_tokens":original, "input_tokens":size,
                        "limit":max_input_tokens, "compactions":actions,
                        "sent_messages":current}
    if size > max_input_tokens:
        for message in current:
            if message["role"] == "system":
                message["content"] = _compact_schema(message["content"])
        actions.append("schema_samples_and_duplicate_readme_columns")
        prompt, size = render()
    has_question_rules = any("### LUẬT RULEBOOK ÁP DỤNG" in m["content"] for m in current if m["role"] == "user")
    if has_question_rules:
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
        # Result-tool recipes/examples repeat the argument contract. Preserve all
        # tool definitions, expression syntax, answer-source rules and relation IDs.
        for message in current:
            if message["role"] == "system":
                content = re.sub(r"\nCÔNG THỨC LẬP CHUỖI:.*?(?=\nVÍ DỤ ResultTurn)", "", message["content"], flags=re.S)
                message["content"] = re.sub(r"\nVÍ DỤ ResultTurn.*?(?=\nNếu cần tra cứu,)", "", content, flags=re.S)
        actions.append("result_tool_recipes_and_example")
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
    if size > max_input_tokens:
        for message in current:
            if message["role"] == "system":
                message["content"] = _dense_schema(message["content"])
                # The workflow below repeats the same instructions already in
                # the question, tool contracts and error feedback. Keep lookups.
                message["content"] = re.sub(
                    r"\n1\. Hệ thống đã giải.*$", "", message["content"], flags=re.S,
                )
        actions.append("dense_column_labels")
        prompt, size = render()
    if size > max_input_tokens:
        # Retry logs are advisory; retain the latest feedback, question, rules,
        # schema and observations. Never cut the actual question or a column.
        for message in current:
            if message["role"] == "user" and "### CÂU HỎI CẦN TRẢ LỜI" not in message["content"]:
                lines = message["content"].splitlines()
                message["content"] = "\n".join(line for line in lines if len(line) < 1200)
        actions.append("verbose_retry_log_lines")
        prompt, size = render()
    if size > max_input_tokens:
        raise ValueError(f"Prompt still exceeds context ({size}>{max_input_tokens}); refusing to cut schema/tool/question tokens.")
    metadata = {"original_input_tokens": original, "input_tokens": size, "limit": max_input_tokens,
                "compactions": actions}
    return current, prompt, metadata


def fit_messages(
    tokenizer: Any, messages: list[dict], max_input_tokens: int, chat_kwargs: Optional[dict] = None
) -> tuple[str, dict]:
    _, prompt, metadata = fit_message_list(tokenizer, messages, max_input_tokens, chat_kwargs)
    return prompt, metadata


def chat_template_kwargs(tokenizer: Any) -> dict:
    """Qwen3.5 templates open a `<think>` block by default; the agent emits plain JSON, so thinking is
    switched off at inference, in the teacher prompt and in the SFT data alike."""
    template = getattr(tokenizer, "chat_template", None) or ""
    return {"enable_thinking": False} if "enable_thinking" in template else {}

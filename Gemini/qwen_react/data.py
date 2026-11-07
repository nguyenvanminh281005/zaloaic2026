"""Validate native trajectories; instrument the ORIGINAL template without changing text."""
import copy
import hashlib
import json
import re
import unicodedata


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def question_keys(record):
    questions = []
    for message in record["messages"]:
        if message["role"] != "user":
            continue
        content = message["content"]
        try:
            content = json.loads(content)["question"]
        except (ValueError, KeyError, TypeError):
            pass
        content = unicodedata.normalize("NFKC", content).casefold()
        questions.append(re.sub(r"\s+", " ", content).strip())
    return [digest(question) for question in questions]


def question_key(record):
    return digest(json.dumps(question_keys(record)))


def normalize(record):
    record = copy.deepcopy(record)
    messages = record["messages"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Trajectory must finish with an assistant answer")
    schemas = {t["function"]["name"] for t in record.get("tools", [])}
    pending = set()
    seen = set()
    users = 0
    for i, message in enumerate(messages):
        role = message["role"]
        if role not in {"system", "user", "assistant", "tool"}:
            raise ValueError("Invalid role")
        if role == "system" and i != 0:
            raise ValueError("System must be first")
        if not isinstance(message.get("content", ""), str):
            raise ValueError("This project accepts text-only content")
        message.setdefault("content", "")
        if role != "tool" and pending:
            raise ValueError("Missing tool responses")
        users += role == "user"
        for call in message.get("tool_calls", []):
            if role != "assistant" or call["id"] in seen:
                raise ValueError("Invalid or duplicate tool call")
            seen.add(call["id"])
            function = call["function"]
            if function["name"] not in schemas:
                raise ValueError("Tool not declared in tools")
            if isinstance(function["arguments"], str):
                function["arguments"] = json.loads(function["arguments"])
            if not isinstance(function["arguments"], dict):
                raise ValueError("Tool arguments must be an object")
            pending.add(call["id"])
        if role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in pending:
                raise ValueError("Orphan tool response")
            pending.remove(call_id)
    if pending or not users:
        raise ValueError("Incomplete trajectory")
    return record


def masked_template(template):
    # Qwen3.5 official template has no generation blocks. Tags only annotate
    # assistant regions: headers, original reasoning (if supplied), calls, EOS.
    start = '{%- elif message.role == "assistant" %}'
    end = '{%- elif message.role == "tool" %}'
    if template.count(start) != 1 or template.count(end) != 1:
        raise ValueError("Unsupported chat template; inspect upstream changes")
    return template.replace(start, start + "{%- generation -%}").replace(
        end, "{%- endgeneration -%}" + end
    )


def encode(record, tokenizer):
    record = normalize(record)
    template = tokenizer.chat_template
    kwargs = dict(tools=record.get("tools", []), add_generation_prompt=False,
                  enable_thinking=False)
    original = tokenizer.apply_chat_template(record["messages"], tokenize=False, **kwargs)
    annotated = masked_template(template)
    rendered = tokenizer.apply_chat_template(record["messages"], chat_template=annotated,
                                            tokenize=False, **kwargs)
    if original != rendered:
        raise ValueError("Assistant masking changed native template rendering")
    encoded = tokenizer.apply_chat_template(
        record["messages"], chat_template=annotated, tokenize=True,
        return_dict=True, return_assistant_tokens_mask=True, **kwargs
    )
    ids = encoded["input_ids"]
    masks = encoded["assistant_masks"]
    if len(ids) != len(masks) or not any(masks):
        raise ValueError("Missing assistant supervision")
    return {"id": record["id"], "question_key": question_key(record),
            "question_keys": question_keys(record),
            "input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [token if mask else -100 for token, mask in zip(ids, masks)]}


def split_records(records, ratio, seed):
    if not 0 < ratio < 1:
        raise ValueError("validation_ratio must be between 0 and 1")
    # Connected components ensure overlapping questions in multi-user
    # conversations cannot leak across the split (A,B and B,C stay together).
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while key != parent[key]:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    def keys(row):
        return row.get("question_keys") or [row["question_key"]]
    for row in records:
        root = find(keys(row)[0])
        for key in keys(row)[1:]:
            a, b = sorted((find(root), find(key)))
            parent[b] = a
            root = a
    groups = sorted({find(keys(r)[0]) for r in records},
                    key=lambda key: digest(f"{seed}:{key}"))
    if len(groups) < 2:
        raise ValueError("Need at least two unique questions")
    val = set(groups[:max(1, min(len(groups)-1, round(len(groups)*ratio)))])
    return ([r for r in records if find(keys(r)[0]) not in val],
            [r for r in records if find(keys(r)[0]) in val])


class AssistantCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, features):
        import torch
        return {key: torch.tensor(value, dtype=torch.long)
                for key, value in padded_batch(features, self.pad_token_id).items()}


def padded_batch(features, pad_token_id):
    size = max(len(f["input_ids"]) for f in features)
    for feature in features:
        if not len(feature["input_ids"]) == len(feature["attention_mask"]) == len(feature["labels"]):
            raise ValueError("Misaligned inputs/mask/labels")
    return {key: [f[key] + [padding] * (size-len(f[key])) for f in features]
            for key, padding in (("input_ids", pad_token_id), ("attention_mask", 0), ("labels", -100))}

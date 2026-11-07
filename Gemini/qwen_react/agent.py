"""Bounded ReAct rollout using Qwen3.5 native XML tool-call format."""
import json
import re
import uuid


def parse_output(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    # enable_thinking=False puts the empty think block in the prompt already.
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    blocks = list(re.finditer(r"<tool_call>\s*<function=([\w]+)>\s*(.*?)</function>\s*</tool_call>",
                              text, re.S))
    if text.count("<tool_call>") != len(blocks):
        raise ValueError("Malformed native tool call")
    calls = []
    for block in blocks:
        arguments = {}
        body = block.group(2)
        parameters = list(re.finditer(r"<parameter=([\w]+)>\n?(.*?)\n?</parameter>", body, re.S))
        if re.sub(r"<parameter=[\w]+>.*?</parameter>", "", body, flags=re.S).strip():
            raise ValueError("Unexpected content inside function")
        for parameter in parameters:
            name, value = parameter.groups()
            if name in arguments:
                raise ValueError("Duplicate parameter")
            arguments[name] = value.strip()
        calls.append({"id": "call_" + uuid.uuid4().hex, "type": "function",
                      "function": {"name": block.group(1), "arguments": arguments}})
    if blocks and text[blocks[-1].end():].strip():
        raise ValueError("Unexpected suffix after tool call")
    return (text[:blocks[0].start()].strip() if blocks else text), calls


def typed_arguments(arguments, schema):
    from jsonschema import validate
    result = dict(arguments)
    for key, value in result.items():
        specification = schema.get("properties", {}).get(key, {})
        kind = specification.get("type")
        alternatives = specification.get("anyOf", specification.get("oneOf", []))
        types = set(kind if isinstance(kind, list) else [kind])
        types.update(option.get("type") for option in alternatives)
        if types != {"string"} and isinstance(value, str):
            try:
                decoded = json.loads(value)
            except ValueError:
                continue
            decoded_type = ("null" if decoded is None else "boolean" if isinstance(decoded, bool)
                            else "integer" if isinstance(decoded, int) else "number" if isinstance(decoded, float)
                            else "object" if isinstance(decoded, dict) else "array" if isinstance(decoded, list)
                            else "string")
            if decoded_type in types or (decoded_type == "integer" and "number" in types):
                result[key] = decoded
    validate(result, schema)
    return result


def rollout(record, tokenizer, generate, backend, max_length=2048, max_new_tokens=384, max_calls=15):
    from .data import normalize
    # Only previous conversation history and the last user query enter the prompt.
    last_user = max(i for i, m in enumerate(record["messages"]) if m["role"] == "user")
    messages = normalize(record)["messages"][:last_user+1]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in record["tools"]}
    used = 0
    for _ in range(max_calls+1):
        inputs = tokenizer.apply_chat_template(
            messages, tools=record["tools"], tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_dict=True)
        available = max_length-len(inputs["input_ids"])
        if available < max_new_tokens:
            return {"status": "context_overflow", "messages": messages, "tool_calls": used}
        text, complete = generate(inputs, max_new_tokens)
        if not complete:
            return {"status": "generation_truncated", "messages": messages,
                    "partial_output": text, "tool_calls": used}
        content, calls = parse_output(text)
        messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        if not calls:
            return {"status": "completed", "messages": messages, "answer": content, "tool_calls": used}
        if used + len(calls) > max_calls:
            return {"status": "tool_budget_exceeded", "messages": messages, "tool_calls": used}
        for call in calls:
            used += 1
            function = call["function"]
            try:
                if function["name"] not in schemas:
                    raise ValueError("Tool not declared")
                arguments = typed_arguments(function["arguments"], schemas[function["name"]])
                function["arguments"] = arguments
                observation = backend.call(function["name"], arguments)
            except Exception as exc:
                observation = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if isinstance(observation, dict):
                observation["remaining_calls"] = max_calls-used
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "name": function["name"],
                             "content": json.dumps(observation, ensure_ascii=False, default=str)})
    raise AssertionError("Unreachable")

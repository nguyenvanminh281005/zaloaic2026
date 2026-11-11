from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

SYS_TOOLS = ("sys.ask_missing_info",)  # always available, even though they are not in installed_apps

# Characters per token for the fallback estimate (Vietnamese text + JSON); replaced by the real tokenizer on the GPU backend.
CHARS_PER_TOKEN = 3.0
OBS_CHARS = 6000  # a tool result longer than this is cut in the prompt (the fine-tuned model was trained on prompts built this way)


def installed_tool_names(sample: Dict[str, Any]) -> List[str]:
    names = [t for app in sample["context"]["installed_apps"].values() for t in app.get("tools", [])]
    return names + [t for t in SYS_TOOLS if t not in names]


def available_tools(sample: Dict[str, Any], specs: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Catalog specs of the tools the sample may call (installed apps + sys), in installed order."""
    return [specs[name] for name in installed_tool_names(sample) if name in specs]


def _clean(value: Any) -> Any:
    """Drop scorer-only keys (x-match, x-ref, x-one-of) at every level; keep everything the validator checks."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if not k.startswith("x-")}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def function_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Catalog tool spec -> OpenAI-style function spec, the format HF chat templates take via `tools=`.

    The description is the catalog's own plus the x-one-of rule; the `returns` text is not added (the SFT model never saw it).
    """
    params = spec.get("parameters", {})
    description = spec.get("description", "")
    one_of = params.get("x-one-of")
    if one_of:
        description += " (requires one of: " + " / ".join(" + ".join(group) for group in one_of) + ")"
    return {"type": "function", "function": {"name": spec["name"], "description": description, "parameters": _clean(params)}}


def function_specs(specs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [function_spec(s) for s in specs]


def _type_text(prop: Dict[str, Any]) -> str:
    text = prop.get("type", "any")
    if text == "array" and isinstance(prop.get("items"), dict):
        text = f"{prop['items'].get('type', 'any')}[]"
    if "enum" in prop:
        text = "|".join(map(str, prop["enum"]))
    if "format" in prop:
        text += f" ({prop['format']})"
    if "minimum" in prop:
        text += f" >= {prop['minimum']}"
    if "exclusiveMinimum" in prop:
        text += f" > {prop['exclusiveMinimum']}"
    return text


def compact_tool(fn: Dict[str, Any]) -> str:
    """One tool as a few lines of text; `*` marks a required parameter."""
    f = fn["function"]
    required = set(f["parameters"].get("required", []))
    lines = [f"- {f['name']}: {f['description']}"]
    for name, prop in f["parameters"].get("properties", {}).items():
        line = f"    {name}{'*' if name in required else ''}: {_type_text(prop)}"
        if prop.get("description"):
            line += f" — {prop['description']}"
        lines.append(line)
    return "\n".join(lines)


def compact_listing(functions: Sequence[Dict[str, Any]]) -> str:
    """Tool list as plain text, for backends that put the tools in the system prompt themselves."""
    return "\n".join(compact_tool(fn) for fn in functions)


def to_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def observation(value: Any) -> str:
    """A tool result as the model reads it: plain json.dumps (default separators), cut at OBS_CHARS."""
    return json.dumps(value, ensure_ascii=False)[:OBS_CHARS]


def estimate_tokens(messages: Sequence[Dict[str, Any]], functions: Sequence[Dict[str, Any]] = ()) -> int:
    """Rough token count of a chat prompt; only for budgeting when no tokenizer is loaded."""
    chars = sum(len(to_json(m)) for m in messages) + sum(len(to_json(fn)) for fn in functions)
    return int(chars / CHARS_PER_TOKEN) + 8 * len(messages)

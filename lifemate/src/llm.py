from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.tools import compact_listing, estimate_tokens, to_json

CONTEXT_LIMIT = 16384  # competition rule: LLM context <= 16,384 tokens
SEED = 0

_TOOL_CALL = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.S)
_XML_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_END_MARKERS = ("<|im_end|>", "<|endoftext|>", "<end_of_turn>", "<|eot_id|>", "<|end|>")

TEXT_MODE_INSTRUCTIONS = """# Tools
Các tool có thể gọi (* = bắt buộc):
{listing}

Để gọi tool, mỗi lời gọi viết trên một dòng, đúng dạng:
<tool_call>{{"name": "<tên tool>", "arguments": {{<tham số>}}}}</tool_call>
Kết quả trả về trong <tool_response>...</tool_response>. Khi đã xong, trả lời bằng văn bản, không có <tool_call>."""


@dataclass
class Prompt:
    """One LLM call: OpenAI-style chat messages + function specs (src.tools.function_specs)."""

    sample_id: str
    messages: List[Dict[str, Any]]
    tools: List[Dict[str, Any]]


@dataclass
class Reply:
    """Tool calls to run next ([{"name", "arguments"}]); no tool calls means the agent is done."""

    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    text: str = ""
    raw: str = ""  # untouched model output, kept in the trace for error analysis


class LLM:
    """Interface every backend implements. Decoding must be greedy and seeded (competition rule)."""

    context_limit: int = CONTEXT_LIMIT
    max_new_tokens: int = 1024

    def generate(self, prompt: Prompt) -> Reply:
        raise NotImplementedError

    def count_tokens(self, prompt: Prompt) -> int:
        """Prompt length in tokens; backends with a tokenizer override this with the exact count."""
        return estimate_tokens(prompt.messages, prompt.tools)

    @property
    def prompt_budget(self) -> int:
        return self.context_limit - self.max_new_tokens


def calls_since_last_user(messages: Sequence[Dict[str, Any]]) -> int:
    """Tool calls the assistant has made after the last user message, i.e. in the current agent run."""
    last_user = max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)
    return sum(len(m.get("tool_calls") or []) for m in messages[last_user + 1 :] if m["role"] == "assistant")


class MockLLM(LLM):
    """Replays the gold tool calls of labelled samples, `calls_per_step` at a time. Only for checking the pipeline."""

    def __init__(self, gold: Dict[str, List[Dict[str, Any]]], calls_per_step: int = 1):
        self.gold = gold
        self.calls_per_step = calls_per_step

    @classmethod
    def from_samples(cls, samples: Sequence[Dict[str, Any]], calls_per_step: int = 1) -> "MockLLM":
        return cls({s["id"]: s["label"]["tool_calls"] for s in samples}, calls_per_step)

    def generate(self, prompt: Prompt) -> Reply:
        done = calls_since_last_user(prompt.messages)
        todo = self.gold[prompt.sample_id][done : done + self.calls_per_step]
        if not todo:
            return Reply(text="Xong.")
        return Reply(tool_calls=[{"name": c["name"], "arguments": dict(c.get("arguments") or {})} for c in todo])


def _param_types(functions: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, str]]:
    return {fn["function"]["name"]: {k: p.get("type", "string") for k, p in fn["function"]["parameters"].get("properties", {}).items()} for fn in functions}


def _coerce(value: str, type_: str) -> Any:
    """XML-format parameter values are plain text; turn them into the schema type (left as text if that fails)."""
    if type_ == "string":
        return value
    try:
        if type_ == "integer":
            return int(value.strip())
        if type_ == "number":
            number = float(value.strip())
            return int(number) if number.is_integer() and "." not in value else number
        if type_ == "boolean":
            return {"true": True, "false": False}[value.strip().lower()]
        return json.loads(value)
    except (ValueError, KeyError):
        return value


def _parse_block(block: str, types: Dict[str, Dict[str, str]]) -> Optional[Dict[str, Any]]:
    block = block.strip()
    xml = _XML_FUNCTION.search(block)
    if xml:  # Qwen3.5 / Qwen3-Coder: <function=name><parameter=p>value</parameter></function>
        name = xml.group(1).strip()
        ptypes = types.get(name, {})
        args = {k.strip(): _coerce(v, ptypes.get(k.strip(), "string")) for k, v in _XML_PARAM.findall(xml.group(2))}
        return {"name": name, "arguments": args}
    try:  # Hermes / Qwen3: {"name": ..., "arguments": {...}}
        obj = json.loads(block)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "name" not in obj:
        return None
    args = obj.get("arguments", obj.get("parameters", {}))
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return {"name": str(obj["name"]), "arguments": args}


def parse_reply(raw: str, functions: Sequence[Dict[str, Any]] = ()) -> Reply:
    """Model text -> tool calls (JSON or XML inside <tool_call> blocks) + the remaining text. Unparseable blocks are dropped."""
    text = raw
    for marker in _END_MARKERS:
        text = text.split(marker)[0]
    text = _THINK.sub("", text)
    types = _param_types(functions)
    calls = [c for c in (_parse_block(b, types) for b in _TOOL_CALL.findall(text)) if c is not None]
    return Reply(tool_calls=calls, text=_TOOL_CALL.sub("", text).strip(), raw=raw)


def text_mode_messages(messages: Sequence[Dict[str, Any]], functions: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Plain user/assistant chat for templates without tool support: tools listed in the system prompt, calls and results as text."""
    out: List[Dict[str, Any]] = []
    for m in messages:
        if m["role"] == "system":
            out.append({"role": "system", "content": m["content"] + "\n\n" + TEXT_MODE_INSTRUCTIONS.format(listing=compact_listing(functions))})
        elif m["role"] == "assistant":
            calls = [f"<tool_call>{to_json({'name': c['function']['name'], 'arguments': c['function']['arguments']})}</tool_call>" for c in m.get("tool_calls") or []]
            out.append({"role": "assistant", "content": "\n".join(filter(None, [m.get("content", "")] + calls))})
        elif m["role"] == "tool":
            response = f"<tool_response>\n{m['content']}\n</tool_response>"
            if out and out[-1]["role"] == "user" and out[-1]["content"].startswith("<tool_response>"):
                out[-1]["content"] += "\n" + response
            else:
                out.append({"role": "user", "content": response})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
    except ImportError:
        pass


class VLLMEngine:
    """Offline vLLM on GPU, greedy, prefix caching on (the system prompt + tools repeat at every step of a sample)."""

    def __init__(self, model: str, max_model_len: int, seed: int, **engine_kwargs: Any):
        from vllm import LLM as _VLLM

        options = {"dtype": "bfloat16", "gpu_memory_utilization": 0.85, "enable_prefix_caching": True, **engine_kwargs}
        self.llm = _VLLM(model=model, max_model_len=max_model_len, seed=seed, **options)
        self.seed = seed

    def complete(self, token_ids: List[int], max_new_tokens: int, stop_ids: Sequence[int] = ()) -> str:
        from vllm import SamplingParams

        params = SamplingParams(temperature=0.0, max_tokens=max_new_tokens, seed=self.seed, skip_special_tokens=False, stop_token_ids=list(stop_ids))
        out = self.llm.generate([{"prompt_token_ids": token_ids}], params, use_tqdm=False)
        return out[0].outputs[0].text


class HFEngine:
    """transformers generate(); slow, for CPU smoke tests and as a fallback when vLLM is unavailable."""

    def __init__(self, model: str, tokenizer: Any, device: Optional[str] = None, dtype: str = "bfloat16", **_: Any):
        import torch
        import transformers

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizer
        loaded = None
        for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
            try:
                loaded = getattr(transformers, cls).from_pretrained(model, dtype=getattr(torch, dtype))
                break
            except ValueError:  # architecture not registered for this auto class
                continue
        if loaded is None:
            raise ValueError(f"cannot load {model} with transformers")
        self.model = loaded.to(self.device).eval()

    def complete(self, token_ids: List[int], max_new_tokens: int, stop_ids: Sequence[int] = ()) -> str:
        import torch

        ids = torch.tensor([token_ids], device=self.device)
        stop = {"eos_token_id": list(stop_ids)} if stop_ids else {}
        with torch.inference_mode():
            out = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens, do_sample=False, **stop)
        return self.tokenizer.decode(out[0, len(token_ids) :], skip_special_tokens=False)


class ChatTemplateLLM(LLM):
    """Any HF chat model: render with its chat template, generate with an engine, parse <tool_call> blocks.

    tool_mode "native" passes the function specs to the template (tools=...); "text" lists them compactly in the system prompt
    instead, for templates without tool support or to save tokens.
    """

    def __init__(
        self,
        model: str,
        engine: str = "vllm",
        tool_mode: str = "native",
        max_new_tokens: int = 384,
        context_limit: int = CONTEXT_LIMIT,
        template_kwargs: Optional[Dict[str, Any]] = None,
        engine_kwargs: Optional[Dict[str, Any]] = None,
        seed: int = SEED,
    ):
        from transformers import AutoTokenizer

        set_seed(seed)
        self.model_name = model
        self.tool_mode = tool_mode
        self.max_new_tokens = max_new_tokens
        self.context_limit = context_limit
        self.template_kwargs = {"enable_thinking": False, **(template_kwargs or {})}
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.stop_ids = end_of_turn_ids(self.tokenizer)
        if engine == "vllm":
            self.engine: Any = VLLMEngine(model, context_limit, seed, **(engine_kwargs or {}))
        elif engine == "hf":
            self.engine = HFEngine(model, self.tokenizer, **(engine_kwargs or {}))
        else:
            raise ValueError(f"unknown engine {engine!r}")
        self._cache: Optional[tuple] = None

    def render(self, prompt: Prompt) -> str:
        if self.tool_mode == "text":
            messages, tools = text_mode_messages(prompt.messages, prompt.tools), None
        else:
            messages, tools = prompt.messages, prompt.tools or None
        return self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, **self.template_kwargs)

    def token_ids(self, prompt: Prompt) -> List[int]:
        if self._cache is None or self._cache[0] is not prompt:  # count_tokens and generate get the same Prompt object
            text = self.render(prompt)
            self._cache = (prompt, self.tokenizer(text, add_special_tokens=False)["input_ids"])
        return self._cache[1]

    def count_tokens(self, prompt: Prompt) -> int:
        return len(self.token_ids(prompt))

    def generate(self, prompt: Prompt) -> Reply:
        raw = self.engine.complete(self.token_ids(prompt), self.max_new_tokens, self.stop_ids)
        return parse_reply(raw, prompt.tools)


def end_of_turn_ids(tokenizer: Any) -> List[int]:
    """Ids that end an assistant turn. Some repos (Qwen3.5) ship no generation_config.json, so the engine would not stop at <|im_end|>."""
    ids = {tokenizer.eos_token_id} if tokenizer.eos_token_id is not None else set()
    vocab = tokenizer.get_vocab()
    ids |= {vocab[m] for m in _END_MARKERS if m in vocab}
    return sorted(ids)


def load_llm_config(path: Path) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_llm(name: str, samples: Sequence[Dict[str, Any]] = (), **overrides: Any) -> LLM:
    """Backend factory used by the scripts: "mock", or a JSON config (configs/*.json) of ChatTemplateLLM arguments."""
    if name == "mock":
        if not samples or "label" not in samples[0]:
            raise ValueError("MockLLM needs labelled samples (train split)")
        return MockLLM.from_samples(samples, **overrides)
    path = Path(name)
    if path.suffix == ".json" and path.is_file():
        return ChatTemplateLLM(**{**load_llm_config(path), **overrides})
    raise ValueError(f"unknown LLM backend {name!r}: use 'mock' or a configs/*.json file")

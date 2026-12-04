"""Hosted or served models behind an OpenAI-compatible /chat/completions endpoint (OpenAI, OpenRouter, Gemini, vLLM serve, Ollama ...).

Native tool calling: the agent's function specs go in `tools`, the reply's `tool_calls` come back as Reply.tool_calls. Tool names have
dots (sms.send), which most APIs refuse, so they travel as sms__send and are mapped back.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lifemate.agent.backends.base import LLM, Prompt, Reply

DOT = "__"


def wire_name(name: str) -> str:
    return name.replace(".", DOT)


def local_name(name: str) -> str:
    return name.replace(DOT, ".")


def to_wire(prompt: Prompt) -> Dict[str, Any]:
    """Agent messages -> OpenAI chat format: call ids added, arguments as JSON text, each tool message tied to its call."""
    messages: List[Dict[str, Any]] = []
    pending: List[str] = []  # ids of the last assistant message's calls not answered yet
    n = 0
    for m in prompt.messages:
        if m["role"] == "assistant":
            msg: Dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
            calls = []
            for c in m.get("tool_calls") or []:
                n += 1
                calls.append({"id": f"call_{n}", "type": "function",
                              "function": {"name": wire_name(c["function"]["name"]), "arguments": json.dumps(c["function"]["arguments"], ensure_ascii=False)}})
            if calls:
                msg["tool_calls"] = calls
                if not msg["content"]:
                    msg["content"] = None
            pending = [c["id"] for c in calls]
            messages.append(msg)
        elif m["role"] == "tool":
            call_id = pending.pop(0) if pending else f"call_orphan_{len(messages)}"
            messages.append({"role": "tool", "tool_call_id": call_id, "content": m["content"]})
        else:
            messages.append({"role": m["role"], "content": m["content"]})
    tools = [{"type": "function", "function": {**t["function"], "name": wire_name(t["function"]["name"])}} for t in prompt.tools]
    return {"messages": messages, "tools": tools}


def from_wire(message: Dict[str, Any]) -> Reply:
    calls = []
    for c in message.get("tool_calls") or []:
        fn = c.get("function") or {}
        raw = fn.get("arguments") or "{}"
        try:
            args: Any = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            args = raw  # left as text: the agent reports "arguments must be a JSON object" back to the model
        name = local_name(fn.get("name", ""))
        if isinstance(args, dict) and isinstance(args.get("tool_name"), str):  # sys.ask_missing_info names a tool the way the model saw it
            args = {**args, "tool_name": local_name(args["tool_name"])}
        calls.append({"name": name, "arguments": args})
    return Reply(tool_calls=calls, text=(message.get("content") or "").strip(), raw=json.dumps(message, ensure_ascii=False))


def load_dotenv(paths: Sequence[Path] = (Path(".env"), Path("../.env"))) -> None:
    """KEY=VALUE lines of the first .env files found into os.environ, never overriding a variable that is already set."""
    for path in paths:
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.removeprefix("export ").strip(), value.strip().strip('"').strip("'"))


class OpenAICompatLLM(LLM):
    """Greedy (temperature 0) chat completions with native tools. `api_key_env` names the environment variable holding the key
    (looked up in .env too). Transient errors (429, 5xx, timeouts) are retried; token use and cost (when the server reports it,
    as OpenRouter does) are summed in `usage`."""

    def __init__(self, model: str, base_url: str = "https://api.openai.com/v1", api_key_env: str = "OPENAI_API_KEY",
                 max_new_tokens: int = 1024, context_limit: int = 128000, timeout: float = 60.0, retries: int = 5,
                 extra_body: Optional[Dict[str, Any]] = None):
        load_dotenv()
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = os.environ.get(api_key_env, "")
        self.max_new_tokens = max_new_tokens
        self.context_limit = context_limit
        self.timeout = timeout
        self.retries = retries
        self.extra_body = extra_body or {}
        self.usage: Dict[str, float] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost": 0.0}
        self.providers: Dict[str, int] = {}
        self._lock = threading.Lock()

    def _post(self, body: Dict[str, Any]) -> Dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body, ensure_ascii=False).encode()
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    out = json.load(resp)
                if "choices" in out and out["choices"]:
                    return out
                error = RuntimeError(f"no choices: {json.dumps(out)[:300]}")
            except urllib.error.HTTPError as e:
                if e.code not in (408, 409, 429) and e.code < 500:
                    raise RuntimeError(f"HTTP {e.code}: {e.read()[:300]!r}") from None
                error = e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                error = e
            if attempt < self.retries:
                time.sleep(min(30.0, 2.0 * 2 ** attempt))
        raise RuntimeError(f"API failed after {self.retries + 1} tries: {error}")

    def generate(self, prompt: Prompt) -> Reply:
        body = {"model": self.model, **to_wire(prompt), "temperature": 0, "max_tokens": self.max_new_tokens, **self.extra_body}
        if not body["tools"]:
            del body["tools"]
        data = self._post(body)
        usage = data.get("usage") or {}
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
            self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
            self.usage["cached_tokens"] += (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
            self.usage["cost"] += float(usage.get("cost") or 0)
            provider = data.get("provider")
            if provider:
                self.providers[provider] = self.providers.get(provider, 0) + 1
        return from_wire(data["choices"][0]["message"])

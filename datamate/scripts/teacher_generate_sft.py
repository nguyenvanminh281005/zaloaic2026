#!/usr/bin/env python3
"""Distil SFT data from an API teacher by running the *current* DataMate agent flow.

The teacher (an OpenRouter model, default deepseek/deepseek-v4-flash) replaces the local vLLM engine
inside `src.main.run_pipeline`: same ingest, same system/user prompts, same tools, same guards,
same retries and the same answer judge. Only the generator changes. Afterwards
`scripts/teacher_harvest_sft.py` scores every question against train/answers.jsonl and keeps
the turns of correctly answered questions as SFT examples (rejection sampling / distillation).

The teacher never sees the gold answer, so a kept trajectory is one the student could have
produced from the same prompt.

Every prompt is compacted with the *student* tokenizer and context budget
(`src.prompt_budget.fit_message_list`), so the teacher reads exactly what the student will read
at inference time.

    python scripts/teacher_generate_sft.py --limit 20                      # smoke test (~cents)
    python scripts/teacher_generate_sft.py --num-shards 4 --shard-index 0  # run 4 processes in parallel
    python scripts/teacher_harvest_sft.py --run-dir outputs/distill/v4flash

Re-running the same command resumes: finished questions (a log with final_answer) are skipped
and identical API requests are answered from <run-dir>/api_cache.jsonl without paying again.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import BaseModel, ValidationError  # noqa: E402

from src.llm import HardwareProfile  # noqa: E402
from src.prompt_budget import chat_template_kwargs, fit_message_list  # noqa: E402

DEFAULT_TEACHER = "deepseek/deepseek-v4-flash"
JSON_ONLY_NOTE = (
    "\n\n[ĐỊNH DẠNG ĐẦU RA] Trả về đúng MỘT JSON object khớp JSON schema sau, không markdown, "
    "không giải thích ngoài JSON:\n"
)


def _strip_fences(text: str) -> str:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m.group(1).strip()
    start, end = s.find("{"), s.rfind("}")
    return s[start : end + 1] if 0 <= start < end else s


class BudgetExceeded(RuntimeError):
    pass


class Truncated(RuntimeError):
    """finish_reason == "length": the token budget ran out (usually inside the reasoning) before the JSON."""


# Token budget escalation when a completion is cut by max_tokens: retrying with the same budget
# usually runs out again. (extra reasoning tokens on top of the JSON budget, reasoning setting)
#   1) normal room to think   2) much more room   3) no thinking, write the JSON directly
REASONING_ROOM = (8192, 24576)


class TeacherEngine:
    """Drop-in replacement for `LocalLLMEngine` backed by an OpenAI-compatible API.

    Implements what `src.main` uses: `.backend`, `.hw` (`max_num_seqs` = questions per batch =
    parallel API calls), `.last_prompt_metadata` and `generate_structured_batch()`."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        student_tokenizer: Any,
        max_model_len: int,
        concurrency: int,
        cache_path: Path,
        reasoning: str = "low",
        temperature: float = 0.0,
        max_cost_usd: Optional[float] = None,
        provider: Optional[Dict[str, Any]] = None,
        request_timeout: float = 180.0,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=request_timeout, max_retries=0)
        self.tokenizer = student_tokenizer
        self.chat_kwargs = chat_template_kwargs(student_tokenizer)
        self.reasoning = reasoning
        self.temperature = temperature
        self.max_cost_usd = max_cost_usd
        self.provider = provider
        self.cost_by_provider: Dict[str, List[float]] = {}  # provider -> [calls, cost, prompt tok, cached tok]
        self.backend = "api_teacher"
        self.hw = HardwareProfile(
            profile_name=f"teacher:{model}",
            gpu_count=0,
            vram_gb_per_gpu=0.0,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.0,
            max_model_len=max_model_len,
            max_num_seqs=concurrency,
            max_num_batched_tokens=max_model_len,
            dtype="api",
        )
        self.last_prompt_metadata: List[Dict[str, Any]] = []
        self._json_schema_ok = True  # flips to json_object mode if the provider rejects json_schema
        self._lock = threading.Lock()
        self.cache_path = cache_path
        self._cache: Dict[str, str] = {}
        if cache_path.exists():
            with cache_path.open("r", encoding="utf-8") as f:
                for line in f:
                    try:
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec["content"]
                    except Exception:
                        continue
        self._cache_fh = cache_path.open("a", encoding="utf-8")
        self.stats = {"calls": 0, "cache_hits": 0, "errors": 0, "invalid_json": 0,
                      "truncated": 0, "rescued_after_truncation": 0, "cached_prompt_tokens": 0,
                      "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0}

    # ------------------------------------------------------------------ API
    def _extra_body(self, reasoning: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {"usage": {"include": True}}
        if self.provider:
            body["provider"] = self.provider
        if reasoning == "off":
            body["reasoning"] = {"enabled": False}
        else:
            # the reasoning text is billed but never trained on: only the JSON answer is kept
            body["reasoning"] = {"effort": reasoning, "exclude": True}
        return body

    def _request(self, messages: List[Dict[str, str]], schema_cls: Type[BaseModel], max_tokens: int,
                 reasoning: str) -> str:
        schema = schema_cls.model_json_schema()
        if self._json_schema_ok:
            response_format: Dict[str, Any] = {
                "type": "json_schema",
                "json_schema": {"name": schema_cls.__name__, "schema": schema, "strict": False},
            }
            send = messages
        else:
            response_format = {"type": "json_object"}
            send = [dict(m) for m in messages]
            send[0]["content"] = send[0]["content"] + JSON_ONLY_NOTE + json.dumps(schema, ensure_ascii=False)
        delay = 2.0
        for attempt in range(6):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=send,  # type: ignore[arg-type]
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,  # type: ignore[arg-type]
                    extra_body=self._extra_body(reasoning),
                )
                usage = getattr(resp, "usage", None)
                prov = str(getattr(resp, "provider", None) or (getattr(resp, "model_extra", None) or {}).get("provider") or "?")
                with self._lock:
                    self.stats["calls"] += 1
                    if usage is not None:
                        cost = float(getattr(usage, "cost", 0.0) or 0.0)
                        ptok = int(getattr(usage, "prompt_tokens", 0) or 0)
                        details = getattr(usage, "prompt_tokens_details", None)
                        cached = int(getattr(details, "cached_tokens", 0) or 0) if details is not None else 0
                        self.stats["prompt_tokens"] += ptok
                        self.stats["cached_prompt_tokens"] += cached
                        self.stats["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
                        self.stats["cost_usd"] += cost
                        row = self.cost_by_provider.setdefault(prov, [0, 0.0, 0, 0])
                        row[0] += 1; row[1] += cost; row[2] += ptok; row[3] += cached
                choice = resp.choices[0] if resp.choices else None
                content = choice.message.content if choice else None
                if choice is not None and choice.finish_reason == "length":
                    # not a provider error: retrying the same budget would be cut again (and billed again)
                    raise Truncated(f"cut at max_tokens={max_tokens} (reasoning={reasoning}, content={len(content or '')} chars)")
                if not content:
                    raise RuntimeError(f"empty completion (finish_reason={choice.finish_reason if choice else None})")
                return content
            except Truncated:
                raise
            except Exception as e:  # rate limits, provider hiccups, unsupported json_schema
                msg = str(e)
                if self._json_schema_ok and ("json_schema" in msg or "response_format" in msg) and "400" in msg:
                    print("[Teacher] provider rejected json_schema; switching to json_object mode")
                    self._json_schema_ok = False
                    return self._request(messages, schema_cls, max_tokens, reasoning)
                if attempt == 5:
                    raise
                time.sleep(delay + random.random())
                delay = min(delay * 2, 60.0)
        raise RuntimeError("unreachable")

    def _call_with_escalation(self, conversation: List[Dict[str, str]], schema_cls: Type[BaseModel],
                              gen_tokens: int) -> str:
        if self.reasoning == "off":
            plan = [(gen_tokens, "off"), (gen_tokens * 2, "off")]
        else:
            plan = [(gen_tokens + room, self.reasoning) for room in REASONING_ROOM] + [(gen_tokens, "off")]
        last: Optional[Exception] = None
        for step, (budget, reasoning) in enumerate(plan):
            try:
                content = self._request(conversation, schema_cls, budget, reasoning)
                if step:
                    with self._lock:
                        self.stats["rescued_after_truncation"] += 1
                return content
            except Truncated as e:
                last = e
                with self._lock:
                    self.stats["truncated"] += 1
        raise last or RuntimeError("no budget left")

    def _generate_one(self, msgs: List[Dict[str, str]], schema_cls: Type[BaseModel], gen_tokens: int) -> Optional[str]:
        if self.max_cost_usd is not None and self.stats["cost_usd"] >= self.max_cost_usd:
            raise BudgetExceeded(f"cost {self.stats['cost_usd']:.2f} USD >= --max-cost-usd {self.max_cost_usd}")
        key_src = json.dumps([self.model, self.reasoning, self.temperature, schema_cls.__name__, msgs], ensure_ascii=False)
        key = hashlib.sha256(key_src.encode("utf-8")).hexdigest()
        if key in self._cache:
            with self._lock:
                self.stats["cache_hits"] += 1
            return self._cache[key]
        conversation = list(msgs)
        content: Optional[str] = None
        for fix_round in range(2):  # one repair round for invalid JSON, like a guided decoder would never need
            try:
                raw = self._call_with_escalation(conversation, schema_cls, gen_tokens)
            except Exception as e:
                with self._lock:
                    self.stats["errors"] += 1
                print(f"[Teacher] API error: {type(e).__name__}: {str(e)[:200]}")
                return None
            candidate = _strip_fences(raw)
            try:
                schema_cls.model_validate_json(candidate)
                content = candidate
                break
            except ValidationError as ve:
                with self._lock:
                    self.stats["invalid_json"] += 1
                conversation = conversation + [
                    {"role": "assistant", "content": raw},
                    {"role": "user", "content": f"JSON không hợp lệ theo schema: {str(ve)[:800]}\nTrả lại JSON đúng schema."},
                ]
        if content is not None:
            with self._lock:
                self._cache[key] = content
                self._cache_fh.write(json.dumps({"key": key, "content": content}, ensure_ascii=False) + "\n")
                self._cache_fh.flush()
        return content

    # ------------------------------------------------------- engine contract
    def generate_structured_batch(
        self,
        messages_batch: Sequence[List[Dict[str, str]]],
        schema_cls: Type[BaseModel],
        max_tokens: int = 1024,
        sampling: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Optional[str]]:
        # Same input budget as LocalLLMEngine: the student must be able to read this prompt.
        gen_tokens = min(max_tokens, max(256, self.hw.max_model_len // 3))
        max_input = max(1, self.hw.max_model_len - gen_tokens - 64)
        fitted: List[Optional[List[Dict[str, str]]]] = []
        self.last_prompt_metadata = []
        for msgs in messages_batch:
            try:
                fit_msgs, _, meta = fit_message_list(self.tokenizer, list(msgs), max_input, self.chat_kwargs)
                fitted.append(fit_msgs)
                self.last_prompt_metadata.append(meta)
            except ValueError as exc:  # the student would get None here as well
                fitted.append(None)
                self.last_prompt_metadata.append({"error": str(exc), "limit": max_input})
        results: List[Optional[str]] = [None] * len(fitted)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, self.hw.max_num_seqs)) as pool:
            futures = {
                pool.submit(self._generate_one, m, schema_cls, gen_tokens): i
                for i, m in enumerate(fitted) if m is not None
            }
            for fut in concurrent.futures.as_completed(futures):
                results[futures[fut]] = fut.result()
        return results

    def close(self) -> None:
        self._cache_fh.close()


def _finished_ids(logs_dir: Path) -> set:
    done = set()
    if not logs_dir.exists():
        return done
    for f in logs_dir.glob("*.json"):
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if d.get("final_answer") is None or d.get("status") == "abstain_business_error":
            continue
        # a turn without output = API failure (or budget stop): run the question again on resume
        if any(t.get("raw_output") is None for t in d.get("turns", [])):
            continue
        done.add(d.get("id") or f.stem)
    return done


def main() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    ap = argparse.ArgumentParser(description="Distil SFT trajectories from an API teacher through the current agent flow")
    ap.add_argument("--data-dir", "--train-dir", dest="data_dir", type=Path, default=ROOT.parent / "data" / "datamate" / "train",
                    help="split to run (train for distillation, public_test for an API submission)")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "outputs" / "distill" / "v4flash")
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "baseline.yaml")
    ap.add_argument("--teacher-model", default=os.environ.get("TEACHER_MODEL", DEFAULT_TEACHER))
    ap.add_argument("--base-url", default="https://openrouter.ai/api/v1")
    ap.add_argument("--reasoning", choices=["off", "low", "medium", "high"], default="low",
                    help="teacher thinking effort (billed as output tokens, never stored in the SFT data)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--concurrency", type=int, default=32, help="questions per batch = parallel API requests")
    ap.add_argument("--student-tokenizer", type=Path, default=ROOT / "models" / "Qwen3.5-4B")
    ap.add_argument("--max-model-len", type=int, default=16384, help="student context window (local_16gb profile)")
    ap.add_argument("--limit", type=int, default=None, help="first N questions (in questions.jsonl order)")
    ap.add_argument("--question-ids-file", type=Path, default=None, help="one id per line, e.g. the wrong ones of a previous pass")
    ap.add_argument("--num-shards", type=int, default=1, help="split businesses across processes")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--max-cost-usd", type=float, default=None, help="stop when this process has spent this much")
    # OpenRouter load-balances across providers. Under load it falls back to expensive ones (up to ~5x the price)
    # and every provider switch loses the prompt cache, which is ~60% of the saving on these long prompts.
    ap.add_argument("--providers", default="DeepInfra,GMICloud,StreamLake",
                    help="OpenRouter provider order to try (sticky -> prompt cache hits); '' = OpenRouter default routing")
    ap.add_argument("--max-price-in", type=float, default=0.10, help="USD per 1M prompt tokens; dearer providers are never used (0 = no cap)")
    ap.add_argument("--max-price-out", type=float, default=0.20, help="USD per 1M completion tokens (0 = no cap)")
    args = ap.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENROUTER_API_KEY (put it in datamate/.env or the environment)")

    from transformers import AutoTokenizer

    from src.main import run_pipeline

    tokenizer = AutoTokenizer.from_pretrained(str(args.student_tokenizer))

    questions = [json.loads(l) for l in (args.data_dir / "questions.jsonl").open(encoding="utf-8") if l.strip()]
    if args.question_ids_file:
        wanted = {l.strip() for l in args.question_ids_file.open(encoding="utf-8") if l.strip()}
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit is not None:
        questions = questions[: args.limit]
    businesses = sorted({q["business_id"] for q in questions})
    mine = set(businesses[args.shard_index :: args.num_shards])
    questions = [q for q in questions if q["business_id"] in mine]

    shard_dir = args.run_dir if args.num_shards == 1 else args.run_dir / f"shard{args.shard_index}"
    shard_dir.mkdir(parents=True, exist_ok=True)
    done = _finished_ids(shard_dir / "logs")
    todo = [q["id"] for q in questions if q["id"] not in done]
    print(f"[Distill] teacher={args.teacher_model} reasoning={args.reasoning} | shard {args.shard_index}/{args.num_shards}: "
          f"{len(mine)} businesses, {len(questions)} questions, {len(done & {q['id'] for q in questions})} already done, "
          f"{len(todo)} to run -> {shard_dir}")
    if not todo:
        return

    provider: Dict[str, Any] = {}
    if args.providers.strip():
        provider["order"] = [x.strip() for x in args.providers.split(",") if x.strip()]
    if args.max_price_in > 0 or args.max_price_out > 0:
        provider["max_price"] = {k: v for k, v in (("prompt", args.max_price_in), ("completion", args.max_price_out)) if v > 0}
    print(f"[Distill] provider routing: {provider or 'OpenRouter default'}")
    engine = TeacherEngine(
        model=args.teacher_model,
        base_url=args.base_url,
        api_key=api_key,
        student_tokenizer=tokenizer,
        max_model_len=args.max_model_len,
        concurrency=args.concurrency,
        cache_path=args.run_dir / "api_cache.jsonl" if args.num_shards == 1 else shard_dir / "api_cache.jsonl",
        reasoning=args.reasoning,
        temperature=args.temperature,
        max_cost_usd=args.max_cost_usd,
        provider=provider,
    )
    (shard_dir / "run_config.json").write_text(json.dumps({
        "teacher_model": args.teacher_model, "reasoning": args.reasoning, "temperature": args.temperature,
        "student_tokenizer": str(args.student_tokenizer), "max_model_len": args.max_model_len,
        "chat_template_kwargs": engine.chat_kwargs, "config": str(args.config), "provider": provider,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    t0 = time.time()
    # run_pipeline rewrites submission.jsonl for the questions of this call; the per-question logs
    # (the source of truth for harvesting) accumulate across resumed calls.
    try:
        run_pipeline(
            data_dir=args.data_dir,
            result_dir=shard_dir,
            config_path=args.config,
            question_ids=todo,
            llm_engine=engine,
        )
    except BudgetExceeded as e:
        print(f"[Distill] stopped: {e}")
    finally:
        engine.close()
        s = engine.stats
        print(f"[Distill] {time.time() - t0:.0f}s | calls={s['calls']} cache_hits={s['cache_hits']} errors={s['errors']} "
              f"invalid_json={s['invalid_json']} truncated={s['truncated']} rescued={s['rescued_after_truncation']} | tokens in={s['prompt_tokens']:,} out={s['completion_tokens']:,} "
              f"| cached prompt={s['cached_prompt_tokens'] / max(1, s['prompt_tokens']):.0%} | cost≈{s['cost_usd']:.3f} USD")
        for prov, (n, cost, ptok, cached) in sorted(engine.cost_by_provider.items(), key=lambda x: -x[1][1]):
            print(f"[Distill]   {prov:14s} calls={n:5d} cost={cost:.3f} USD  cached prompt={cached / max(1, ptok):.0%}")
        s = {**s, "by_provider": {k: {"calls": v[0], "cost_usd": round(v[1], 4), "cached_ratio": round(v[3] / max(1, v[2]), 3)}
                                  for k, v in engine.cost_by_provider.items()}}
        with (shard_dir / "api_usage.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **s}) + "\n")


if __name__ == "__main__":
    main()

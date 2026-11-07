from __future__ import annotations

import ctypes
import json
import math
import os
import site
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type

from pydantic import BaseModel
from src.prompt_budget import fit_messages


def _preload_cuda_runtime_libs() -> None:
    """Preload the CUDA 13 runtime + NVRTC from Python site-packages and set Blackwell (sm_120)
    environment variables so vLLM works out-of-the-box without FlashInfer JIT crashes.

    The pip `vllm` wheel links libcudart.so.13 / libnvrtc.so.13 while torch (cu128) ships the CUDA 12
    runtime; setting LD_LIBRARY_PATH from inside Python is too late for this process' dynamic loader,
    so the libraries must be dlopen'ed with RTLD_GLOBAL before `import vllm`.
    """
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "12.0")
    search_dirs: List[Path] = []
    for sp in site.getsitepackages():
        search_dirs.append(Path(sp) / "nvidia" / "cu13" / "lib")
        search_dirs.append(Path(sp) / "nvidia" / "cuda_runtime" / "lib")
    for d in search_dirs:
        if d.is_dir():
            os.environ["LD_LIBRARY_PATH"] = f"{d}:{os.environ.get('LD_LIBRARY_PATH', '')}"
            builtins = sorted(d.glob("libnvrtc-builtins.so*"))
            for so_path in [d / "libcudart.so.13", d / "libcudart.so.12", *builtins, d / "libnvrtc.so.13"]:
                if so_path.exists():
                    try:
                        ctypes.CDLL(str(so_path), mode=ctypes.RTLD_GLOBAL)
                    except Exception:
                        pass


_preload_cuda_runtime_libs()


MAX_COMPETITION_PARAMS = 15_000_000_000


@dataclass
class HardwareProfile:
    profile_name: str  # "local_16gb" | "server_64gb" | "cpu_only"
    gpu_count: int
    vram_gb_per_gpu: float
    tensor_parallel_size: int
    gpu_memory_utilization: float
    max_model_len: int
    max_num_seqs: int
    max_num_batched_tokens: int  # caps the profiling/prefill activation peak (chunked prefill)
    dtype: str


def apply_runtime_overrides(profile: HardwareProfile, environ=None) -> HardwareProfile:
    """Apply explicit limits without silently shortening the agent context."""
    environ = os.environ if environ is None else environ
    changes = {}
    name = "DATAMATE_GPU_MEMORY_UTILIZATION"
    if name in environ:
        value = float(environ[name])
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ValueError(f"{name} must be within (0, 1]")
        changes["gpu_memory_utilization"] = value
    for name, field in (("DATAMATE_MAX_MODEL_LEN", "max_model_len"),
                        ("DATAMATE_MAX_NUM_SEQS", "max_num_seqs"),
                        ("DATAMATE_MAX_NUM_BATCHED_TOKENS", "max_num_batched_tokens")):
        if name in environ:
            value = int(environ[name])
            if value < 1: raise ValueError(f"{name} must be a positive integer")
            changes[field] = value
    return replace(profile, **changes)


def detect_hardware_profile(override_profile: Optional[str] = None) -> HardwareProfile:
    """Auto-detect GPU count and VRAM to select between:
    - 'local_16gb' (e.g. 1 x RTX 5060 Ti 16GB VRAM): TP=1, batch=8, max_model_len=16384
    - 'server_64gb' (e.g. 2 x RTX 5090 32GBx2=64GB VRAM): TP=1, batch=64, max_model_len=24576
    """
    try:
        import torch

        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
        else:
            gpu_count = 0
            vram_gb = 0.0
    except Exception:
        gpu_count = 0
        vram_gb = 0.0

    if override_profile == "server_64gb" or (override_profile is None and vram_gb >= 26.0):
        return HardwareProfile(
            profile_name="server_64gb",
            gpu_count=max(gpu_count, 1),
            vram_gb_per_gpu=vram_gb,
            tensor_parallel_size=1,  # Keep inference on one GPU for consistent local/server behavior.
            gpu_memory_utilization=0.90,
            max_model_len=24576,
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            dtype="auto",
        )

    if gpu_count >= 1:
        return HardwareProfile(
            profile_name="local_16gb",
            gpu_count=gpu_count,
            vram_gb_per_gpu=vram_gb,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.90,
            max_model_len=16384,
            max_num_seqs=8,
            max_num_batched_tokens=4096,
            dtype="auto",
        )

    return HardwareProfile(
        profile_name="cpu_only",
        gpu_count=0,
        vram_gb_per_gpu=0.0,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.0,
        max_model_len=4096,
        max_num_seqs=1,
        max_num_batched_tokens=4096,
        dtype="float32",
    )


def verify_model_parameter_budget(model_path_or_id: str, declared_params: int = 14_770_000_000) -> int:
    """Enforce Rule 2: Total parameters across all inference models <= 15,000,000,000."""
    if declared_params > MAX_COMPETITION_PARAMS:
        raise ValueError(
            f"Model '{model_path_or_id}' has {declared_params:,} parameters, exceeding the 15B limit!"
        )
    return declared_params


class LocalLLMEngine:
    """Offline LLM inference wrapper supporting vLLM (primary, with Prefix Caching & Guided JSON)
    and HuggingFace Transformers fallback, plus dry-run abstain mode when no weights are loaded.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        lora_path: Optional[str] = None,
        declared_params: int = 14_770_000_000,
        override_profile: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.model_path = model_path
        self.lora_path = lora_path if (lora_path and Path(lora_path).exists()) else None
        self.seed = seed
        self.hw = apply_runtime_overrides(detect_hardware_profile(override_profile))
        self.backend: str = "dry_run"
        self._vllm_engine: Any = None
        self._vllm_lora_request: Any = None
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None
        self.last_prompt_metadata: List[Dict[str, Any]] = []

        if model_path and Path(model_path).exists() or (model_path and not model_path.startswith("/")):
            verify_model_parameter_budget(model_path, declared_params)
            self._init_engine(model_path)

    def _init_engine(self, model_path: str) -> None:
        # Try vLLM first
        try:
            print(f"[LocalLLMEngine] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')} "
                  f"memory_utilization={self.hw.gpu_memory_utilization} context={self.hw.max_model_len} "
                  f"max_num_seqs={self.hw.max_num_seqs} batched_tokens={self.hw.max_num_batched_tokens}", flush=True)
            from vllm import LLM

            tp_size = self.hw.tensor_parallel_size
            # If BF16 14B (non-AWQ/GPTQ) on 2 GPUs, use TP=2
            if "14b" in model_path.lower() and not any(q in model_path.lower() for q in ("awq", "gptq", "fp8")):
                if self.hw.gpu_count >= 2:
                    tp_size = 2

            enable_lora = self.lora_path is not None
            enforce_eager = self.hw.profile_name == "local_16gb"
            self._vllm_engine = LLM(
                model=model_path,
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=self.hw.gpu_memory_utilization,
                max_model_len=self.hw.max_model_len,
                max_num_seqs=self.hw.max_num_seqs,
                max_num_batched_tokens=self.hw.max_num_batched_tokens,
                enable_prefix_caching=True,
                enable_lora=enable_lora,
                enforce_eager=enforce_eager,
                trust_remote_code=False,
                seed=self.seed,
            )
            if enable_lora and self.lora_path:
                from vllm.lora.request import LoRARequest

                self._vllm_lora_request = LoRARequest("datamate_lora", 1, self.lora_path)
            self.backend = "vllm"
            return
        except Exception as e:
            if os.environ.get("DATAMATE_REQUIRE_VLLM") == "1":
                raise RuntimeError(f"vLLM initialization failed: {e}. Check GPU identity/free VRAM and DATAMATE_GPU_MEMORY_UTILIZATION. "
                                   "The selected run requires vLLM; Transformers fallback was not attempted.") from e
            print(f"[LocalLLMEngine] vLLM initialization failed ({type(e).__name__}: {e}), falling back to Transformers...")

        # Fallback to HuggingFace Transformers
        try:
            import torch
            from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

            config = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
            if config.model_type == "qwen3_5":
                from transformers import AutoModelForImageTextToText

                model_class = AutoModelForImageTextToText
            else:
                model_class = AutoModelForCausalLM
            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
            self._hf_model = model_class.from_pretrained(
                model_path,
                config=config,
                dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=False,
            )
            self._hf_model.eval()
            self.backend = "transformers"
        except Exception as e:
            print(f"[LocalLLMEngine] Transformers initialization failed ({e}).")
            # A silent dry_run turns every answer into abstain (PA = 0); only allow it when asked explicitly.
            if os.environ.get("DATAMATE_ALLOW_DRY_RUN") != "1":
                raise RuntimeError(
                    f"No LLM backend could load '{model_path}'. Set DATAMATE_ALLOW_DRY_RUN=1 to run abstain-only."
                ) from e
            self.backend = "dry_run"

    def generate_structured_batch(
        self,
        messages_batch: Sequence[List[Dict[str, str]]],
        schema_cls: Type[BaseModel],
        max_tokens: int = 1024,
        sampling: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> List[Optional[str]]:
        """Generate structured JSON strings for a batch of chat conversations.

        Greedy by default. `sampling` (vLLM only) gives one dict per conversation with any of
        temperature / top_p / top_k / seed, e.g. for drawing several independent plans per question."""
        if not messages_batch:
            return []

        if self.backend == "dry_run":
            return [None for _ in messages_batch]

        # Always reserve generation space inside the actual context window.
        max_tokens = min(max_tokens, max(256, self.hw.max_model_len // 3))

        if self.backend == "vllm":
            from vllm import SamplingParams

            json_schema = schema_cls.model_json_schema()

            def make_params(cfg: Dict[str, Any]) -> Any:
                base = dict(
                    temperature=float(cfg.get("temperature", 0.0)),
                    top_p=float(cfg.get("top_p", 1.0)),
                    top_k=int(cfg.get("top_k", -1)),
                    max_tokens=max_tokens,
                    seed=int(cfg.get("seed", self.seed)),
                )
                # Support both vLLM v0.26+ (StructuredOutputsParams) and earlier vLLM (GuidedDecodingParams)
                try:
                    from vllm.sampling_params import StructuredOutputsParams

                    return SamplingParams(**base, structured_outputs=StructuredOutputsParams(json=json_schema))
                except Exception:
                    try:
                        from vllm.sampling_params import GuidedDecodingParams

                        return SamplingParams(**base, guided_decoding=GuidedDecodingParams(json=json_schema))
                    except Exception:
                        return SamplingParams(**base)

            if sampling is None:
                sampling_params: Any = make_params({})
            else:
                sampling_params = [make_params(c or {}) for c in sampling]

            tokenizer = self._vllm_engine.get_tokenizer()
            max_input_tokens = max(1, self.hw.max_model_len - max_tokens - 64)
            prompts: List[str] = []
            prompt_indices = []
            self.last_prompt_metadata = []
            for index, msgs in enumerate(messages_batch):
                try:
                    prompt_str, budget = fit_messages(tokenizer, list(msgs), max_input_tokens)
                except ValueError as exc:
                    self.last_prompt_metadata.append({"error": str(exc), "limit": max_input_tokens})
                    continue
                self.last_prompt_metadata.append(budget)
                prompts.append(prompt_str)
                prompt_indices.append(index)

            results: List[Optional[str]] = [None] * len(messages_batch)
            if not prompts:
                return results
            if isinstance(sampling_params, list):
                sampling_params = [sampling_params[i] for i in prompt_indices]

            outputs = self._vllm_engine.generate(
                prompts,
                sampling_params=sampling_params,
                lora_request=self._vllm_lora_request,
                use_tqdm=False,
            )
            for index, out in zip(prompt_indices, outputs):
                results[index] = out.outputs[0].text.strip() if out.outputs else None
            return results

        if self.backend == "transformers":
            import torch

            results: List[Optional[str]] = []
            self.last_prompt_metadata = []
            for msgs in messages_batch:
                try:
                    prompt_text, budget = fit_messages(self._hf_tokenizer, list(msgs), max(1, self.hw.max_model_len - max_tokens - 64))
                except ValueError as exc:
                    self.last_prompt_metadata.append({"error": str(exc)})
                    results.append(None)
                    continue
                self.last_prompt_metadata.append(budget)
                inputs = self._hf_tokenizer(prompt_text, return_tensors="pt")
                if torch.cuda.is_available():
                    inputs = {k: v.to(self._hf_model.device) for k, v in inputs.items()}
                with torch.no_grad():
                    gen_ids = self._hf_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        do_sample=False,
                        pad_token_id=self._hf_tokenizer.eos_token_id,
                    )
                new_tokens = gen_ids[0][inputs["input_ids"].shape[1] :]
                text = self._hf_tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
                results.append(text)
            return results

        return [None for _ in messages_batch]

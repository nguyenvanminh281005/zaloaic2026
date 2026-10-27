from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Type

from pydantic import BaseModel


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
    dtype: str


def detect_hardware_profile(override_profile: Optional[str] = None) -> HardwareProfile:
    """Auto-detect GPU count and VRAM to select between:
    - 'local_16gb' (e.g. 1 x RTX 5060 Ti 16GB VRAM): TP=1, batch=8, max_model_len=8192
    - 'server_64gb' (e.g. 2 x RTX 5090 32GBx2=64GB VRAM): TP=1 (for AWQ parity) or TP=2, batch=64, max_model_len=16384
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

    if override_profile == "server_64gb" or (override_profile is None and (vram_gb >= 26.0 or gpu_count >= 2)):
        return HardwareProfile(
            profile_name="server_64gb",
            gpu_count=max(gpu_count, 1),
            vram_gb_per_gpu=vram_gb,
            tensor_parallel_size=1,  # Keep TP=1 for AWQ/7B so floating-point kernels match local 16GB 100%!
            gpu_memory_utilization=0.90,
            max_model_len=16384,
            max_num_seqs=64,
            dtype="auto",
        )

    if gpu_count >= 1:
        return HardwareProfile(
            profile_name="local_16gb",
            gpu_count=gpu_count,
            vram_gb_per_gpu=vram_gb,
            tensor_parallel_size=1,
            gpu_memory_utilization=0.88,
            max_model_len=8192,
            max_num_seqs=8,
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
        declared_params: int = 14_770_000_000,
        override_profile: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        self.model_path = model_path
        self.seed = seed
        self.hw = detect_hardware_profile(override_profile)
        self.backend: str = "dry_run"
        self._vllm_engine: Any = None
        self._hf_model: Any = None
        self._hf_tokenizer: Any = None

        if model_path and Path(model_path).exists() or (model_path and not model_path.startswith("/")):
            verify_model_parameter_budget(model_path, declared_params)
            self._init_engine(model_path)

    def _init_engine(self, model_path: str) -> None:
        # Try vLLM first
        try:
            from vllm import LLM

            tp_size = self.hw.tensor_parallel_size
            # If BF16 14B (non-AWQ/GPTQ) on 2 GPUs, use TP=2
            if "14b" in model_path.lower() and not any(q in model_path.lower() for q in ("awq", "gptq", "fp8")):
                if self.hw.gpu_count >= 2:
                    tp_size = 2

            self._vllm_engine = LLM(
                model=model_path,
                tensor_parallel_size=tp_size,
                gpu_memory_utilization=self.hw.gpu_memory_utilization,
                max_model_len=self.hw.max_model_len,
                max_num_seqs=self.hw.max_num_seqs,
                enable_prefix_caching=True,
                trust_remote_code=False,
                seed=self.seed,
            )
            self.backend = "vllm"
            return
        except ImportError:
            pass
        except Exception as e:
            print(f"[LocalLLMEngine] vLLM initialization failed ({e}), falling back to Transformers...")

        # Fallback to HuggingFace Transformers
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._hf_tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
            self._hf_model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=False,
            )
            self._hf_model.eval()
            self.backend = "transformers"
        except Exception as e:
            print(f"[LocalLLMEngine] Transformers initialization failed ({e}). Using dry_run mode.")
            self.backend = "dry_run"

    def generate_structured_batch(
        self,
        messages_batch: Sequence[List[Dict[str, str]]],
        schema_cls: Type[BaseModel],
        max_tokens: int = 1024,
    ) -> List[Optional[str]]:
        """Generate structured JSON strings for a batch of chat conversations using greedy decoding."""
        if not messages_batch:
            return []

        if self.backend == "dry_run":
            return [None for _ in messages_batch]

        if self.backend == "vllm":
            from vllm import SamplingParams

            json_schema = schema_cls.model_json_schema()
            try:
                from vllm.sampling_params import GuidedDecodingParams

                guided = GuidedDecodingParams(json=json_schema)
                sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=max_tokens,
                    seed=self.seed,
                    guided_decoding=guided,
                )
            except Exception:
                sampling_params = SamplingParams(
                    temperature=0.0,
                    top_p=1.0,
                    max_tokens=max_tokens,
                    seed=self.seed,
                )

            outputs = self._vllm_engine.chat(
                messages=list(messages_batch),
                sampling_params=sampling_params,
                use_tqdm=False,
            )
            return [out.outputs[0].text.strip() if out.outputs else None for out in outputs]

        if self.backend == "transformers":
            import torch

            results: List[Optional[str]] = []
            for msgs in messages_batch:
                prompt_text = self._hf_tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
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

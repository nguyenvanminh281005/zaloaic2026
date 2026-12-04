from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from lifemate.asr.audio import SAMPLE_RATE


class ASR:
    """Batch speech-to-text; greedy decoding."""

    def transcribe(self, audios: Sequence[np.ndarray]) -> List[str]:
        raise NotImplementedError


def _device_and_dtype(device: Optional[str], dtype: str) -> Tuple[str, Any]:
    import torch

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return device, getattr(torch, dtype)


class WhisperASR(ASR):
    """Whisper-family checkpoints (openai/whisper-*, vinai/PhoWhisper-*)."""

    def __init__(self, model: str, device: Optional[str] = None, dtype: str = "float16", language: str = "vi", max_new_tokens: int = 200):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device, self.dtype = _device_and_dtype(device, dtype)
        self.processor = WhisperProcessor.from_pretrained(model)
        self.model = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype).to(self.device).eval()
        self.language = language
        self.max_new_tokens = max_new_tokens

    def transcribe(self, audios: Sequence[np.ndarray]) -> List[str]:
        import torch

        feats = self.processor.feature_extractor(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = self.model.generate(
                feats.input_features.to(self.device, self.dtype),
                attention_mask=feats.attention_mask.to(self.device),
                language=self.language,
                task="transcribe",
                num_beams=1,
                do_sample=False,
                max_new_tokens=self.max_new_tokens,
            )
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


class Qwen3ASR(ASR):
    """Qwen/Qwen3-ASR-*-hf (transformers >= 5.13)."""

    def __init__(self, model: str, device: Optional[str] = None, dtype: str = "bfloat16", language: str = "vi", max_new_tokens: int = 200):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.device, self.dtype = _device_and_dtype(device, dtype)
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModelForMultimodalLM.from_pretrained(model, dtype=self.dtype).to(self.device).eval()
        self.language = language
        self.max_new_tokens = max_new_tokens

    def transcribe(self, audios: Sequence[np.ndarray]) -> List[str]:
        import torch

        inputs = self.processor.apply_transcription_request(list(audios), language=[self.language] * len(audios)).to(self.device, self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        texts = self.processor.decode(out[:, inputs["input_ids"].shape[1] :], return_format="transcription_only")
        return [t.strip() for t in texts]


def build_asr(model: str, **kwargs: Any) -> ASR:
    if "qwen3-asr" in model.lower():
        return Qwen3ASR(model, **kwargs)
    return WhisperASR(model, **kwargs)

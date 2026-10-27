from __future__ import annotations

import re
import unicodedata
import wave
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000  # every competition clip is 16 kHz mono 16-bit PCM, at most ~22 s
_WORD = re.compile(r"\w+")


def read_wav(path: Path) -> np.ndarray:
    """16-bit PCM wav -> float32 mono in [-1, 1] at 16 kHz."""
    with wave.open(str(path)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        n = int(round(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio


def normalize_text(text: str) -> List[str]:
    """Words for WER: NFC, lowercase, punctuation dropped."""
    return _WORD.findall(unicodedata.normalize("NFC", text or "").lower())


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(refs: Sequence[str], hyps: Sequence[str]) -> Tuple[float, int]:
    """Corpus WER (total word edits / total reference words) and the number of reference words."""
    edits = words = 0
    for ref, hyp in zip(refs, hyps):
        r, h = normalize_text(ref), normalize_text(hyp)
        edits += edit_distance(r, h)
        words += len(r)
    return (edits / words if words else 0.0), words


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

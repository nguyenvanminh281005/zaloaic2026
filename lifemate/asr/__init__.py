"""Speech recognition: audio I/O, Vietnamese text normalisation / WER, model wrappers and the multi-model blend."""
from __future__ import annotations

from lifemate.asr.audio import SAMPLE_RATE, change_speed, read_wav
from lifemate.asr.models import ASR, Qwen3ASR, WhisperASR, build_asr
from lifemate.asr.text import consensus, edit_distance, normalize_text, number_words, wer

__all__ = ["SAMPLE_RATE", "change_speed", "read_wav", "ASR", "Qwen3ASR", "WhisperASR", "build_asr", "consensus", "edit_distance",
           "normalize_text", "number_words", "wer"]

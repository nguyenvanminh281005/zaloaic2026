from __future__ import annotations

import wave
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np

SAMPLE_RATE = 16000  # every competition clip is 16 kHz mono 16-bit PCM, at most ~22 s


def read_wav(path: Union[Path, str, BinaryIO]) -> np.ndarray:
    """16-bit PCM wav (a path or an open binary file) -> float32 mono in [-1, 1] at 16 kHz."""
    with wave.open(path if hasattr(path, "read") else str(path)) as w:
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


def change_speed(audio: np.ndarray, factor: float) -> np.ndarray:
    """Play `factor` times faster (pitch moves with it), by linear resampling."""
    if factor == 1.0:
        return audio
    n = max(1, int(round(len(audio) / factor)))
    return np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)

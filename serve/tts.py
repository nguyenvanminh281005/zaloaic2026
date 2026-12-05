"""Spoken replies on the server: Piper (VITS, ONNX) on the CPU, no VRAM.

Voice `vi_VN-vais1000-medium` (rhasspy/piper-voices, 63 MB): the only Vietnamese Piper voice whose phoneme map has the
tone digits the current espeak-ng phonemizer emits; the others silently drop every tone.
"""
from __future__ import annotations

import io
import threading
import wave
from collections import OrderedDict
from pathlib import Path

MAX_CHARS = 400


class PiperTTS:
    def __init__(self, model: Path, cache_size: int = 256):
        self.model = model
        self.voice = None
        self.lock = threading.Lock()
        self.cache: "OrderedDict[str, bytes]" = OrderedDict()
        self.cache_size = cache_size

    def wav(self, text: str) -> bytes:
        text = " ".join(text.split())[:MAX_CHARS]
        with self.lock:
            if text in self.cache:
                self.cache.move_to_end(text)
                return self.cache[text]
            if self.voice is None:
                from piper import PiperVoice

                self.voice = PiperVoice.load(str(self.model))
            buf = io.BytesIO()
            with wave.open(buf, "wb") as w:
                self.voice.synthesize_wav(text, w)
            data = buf.getvalue()
            self.cache[text] = data
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
            return data

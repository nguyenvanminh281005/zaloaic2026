from __future__ import annotations

import re
import unicodedata
import wave
from pathlib import Path
from typing import Sequence

import numpy as np

SAMPLE_RATE = 16000
_WORD = re.compile(r"\w+", flags=re.UNICODE)


def read_wav(path: Path) -> np.ndarray:
    """Read PCM WAV audio and resample it to 16 kHz mono float32."""
    with wave.open(str(path)) as wav_file:
        rate = wav_file.getframerate()
        channels = wav_file.getnchannels()
        width = wav_file.getsampwidth()
        frames = wav_file.readframes(wav_file.getnframes())
    if width != 2:
        raise ValueError(f"{path}: expected 16-bit PCM, got {8 * width}-bit")
    audio = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        size = int(round(len(audio) * SAMPLE_RATE / rate))
        audio = np.interp(
            np.linspace(0, len(audio) - 1, size),
            np.arange(len(audio)),
            audio,
        ).astype(np.float32)
    return audio


def normalize_words(text: str) -> list[str]:
    """Match the baseline WER normalization: NFC, lowercase, punctuation dropped."""
    return _WORD.findall(unicodedata.normalize("NFC", text or "").lower())


def edit_counts(reference: Sequence[str], hypothesis: Sequence[str]) -> tuple[int, int, int]:
    """Return substitution, deletion, and insertion counts for word sequences."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    costs = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        costs[i][0] = i
    for j in range(cols):
        costs[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            costs[i][j] = min(
                costs[i - 1][j] + 1,
                costs[i][j - 1] + 1,
                costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )

    substitutions = deletions = insertions = 0
    i, j = len(reference), len(hypothesis)
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and costs[i][j] == costs[i - 1][j - 1]:
            i -= 1
            j -= 1
        elif i and j and costs[i][j] == costs[i - 1][j - 1] + 1:
            substitutions += 1
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            deletions += 1
            i -= 1
        else:
            insertions += 1
            j -= 1
    return substitutions, deletions, insertions


def edit_alignment(reference: Sequence[str], hypothesis: Sequence[str]) -> list[tuple[int | None, str]]:
    """Map each reference word to match/substitution/deletion; insertion has no reference."""
    rows = len(reference) + 1
    cols = len(hypothesis) + 1
    costs = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        costs[i][0] = i
    for j in range(cols):
        costs[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            costs[i][j] = min(
                costs[i - 1][j] + 1,
                costs[i][j - 1] + 1,
                costs[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
            )

    aligned: list[tuple[int | None, str]] = []
    i, j = len(reference), len(hypothesis)
    while i or j:
        if i and j and reference[i - 1] == hypothesis[j - 1] and costs[i][j] == costs[i - 1][j - 1]:
            aligned.append((i - 1, "match"))
            i -= 1
            j -= 1
        elif i and j and costs[i][j] == costs[i - 1][j - 1] + 1:
            aligned.append((i - 1, "substitution"))
            i -= 1
            j -= 1
        elif i and costs[i][j] == costs[i - 1][j] + 1:
            aligned.append((i - 1, "deletion"))
            i -= 1
        else:
            aligned.append((None, "insertion"))
            j -= 1
    return list(reversed(aligned))


def token_error_weights(
    text: str,
    hypothesis: str,
    offsets: Sequence[tuple[int, int]],
    error_weight: float,
) -> list[float]:
    """Weight target subwords for replaced/missed reference words; insertions do not affect weights."""
    normalized_text = unicodedata.normalize("NFC", text or "")
    word_spans = [(match.start(), match.end()) for match in _WORD.finditer(normalized_text)]
    reference_words = normalize_words(normalized_text)
    hypothesis_words = normalize_words(hypothesis)
    bad_words = {
        word_index
        for word_index, operation in edit_alignment(reference_words, hypothesis_words)
        if word_index is not None and operation in {"substitution", "deletion"}
    }

    weights = [1.0] * len(offsets)
    for token_index, (start, end) in enumerate(offsets):
        if end <= start:
            continue
        overlapping = [
            word_index
            for word_index, (word_start, word_end) in enumerate(word_spans)
            if start < word_end and end > word_start
        ]
        if any(word_index in bad_words for word_index in overlapping):
            weights[token_index] = error_weight
    return weights


def score_texts(references: Sequence[str], hypotheses: Sequence[str]) -> dict[str, int | float]:
    """Corpus WER/CER and WER S/D/I counts using baseline word normalization."""
    substitutions = deletions = insertions = reference_words = 0
    character_errors = reference_characters = 0
    for reference, hypothesis in zip(references, hypotheses):
        ref_words = normalize_words(reference)
        hyp_words = normalize_words(hypothesis)
        sub, delete, insert = edit_counts(ref_words, hyp_words)
        substitutions += sub
        deletions += delete
        insertions += insert
        reference_words += len(ref_words)
        ref_chars = " ".join(ref_words)
        hyp_chars = " ".join(hyp_words)
        character_errors += _levenshtein(ref_chars, hyp_chars)
        reference_characters += len(ref_chars)
    total_errors = substitutions + deletions + insertions
    return {
        "wer": total_errors / reference_words if reference_words else 0.0,
        "cer": character_errors / reference_characters if reference_characters else 0.0,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "reference_words": reference_words,
        "character_errors": character_errors,
        "reference_characters": reference_characters,
    }


def _levenshtein(reference: str, hypothesis: str) -> int:
    row = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, hyp_char in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(
                row[j] + 1,
                row[j - 1] + 1,
                previous + (ref_char != hyp_char),
            )
    return row[-1]

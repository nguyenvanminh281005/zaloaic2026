"""Read the synthetic sentences with edge-tts (two Vietnamese voices, random rate and pitch) into 16 kHz mono WAV plus a manifest."""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import random
import wave
from pathlib import Path
from typing import Any, Dict, List

VOICES = ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"]
SAMPLE_RATE = 16000


def to_wav(mp3: bytes, path: Path) -> float:
    """Decode, resample to 16 kHz mono 16-bit and write; returns seconds."""
    import librosa
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(io.BytesIO(mp3), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = librosa.resample(audio, orig_sr=rate, target_sr=SAMPLE_RATE)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm.tobytes())
    return len(pcm) / SAMPLE_RATE


async def speak(row: Dict[str, Any], out: Path, gate: asyncio.Semaphore) -> Dict[str, Any]:
    import edge_tts

    path = out / row["audio"]
    async with gate:
        for attempt in range(5):
            try:
                if not path.exists():
                    chunks = []

                    async def receive() -> None:
                        async for part in edge_tts.Communicate(row["reference"], row["voice"], rate=row["rate"], pitch=row["pitch"]).stream():
                            if part["type"] == "audio":
                                chunks.append(part["data"])

                    await asyncio.wait_for(receive(), timeout=60)
                    await asyncio.to_thread(to_wav, b"".join(chunks), path)
                with wave.open(str(path)) as w:
                    row["seconds"] = round(w.getnframes() / SAMPLE_RATE, 2)
                return row
            except Exception as error:  # network hiccups: retry, then give up on this sentence
                path.unlink(missing_ok=True)
                if attempt == 4:
                    print(f"{row['id']}: {type(error).__name__}: {error}", flush=True)
                    return {}
                await asyncio.sleep(2 * (attempt + 1))
    return {}


async def run(rows: List[Dict[str, Any]], out: Path, workers: int) -> List[Dict[str, Any]]:
    gate = asyncio.Semaphore(workers)
    done = await asyncio.gather(*(speak(r, out, gate) for r in rows))
    return [r for r in done if r]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texts", type=Path, default=Path("outputs/synth_asr/texts.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("outputs/synth_asr"))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for line in args.texts.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        rows.append({
            "id": item["id"], "audio": f"synth/{item['id']}.wav", "reference": item["text"], "turn": "final", "split": "synthetic",
            "voice": rng.choice(VOICES), "rate": f"{rng.randint(-15, 20):+d}%", "pitch": f"{rng.randint(-12, 12):+d}Hz",
        })
    done = asyncio.run(run(rows, args.out, args.workers))
    (args.out / "manifest.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done), encoding="utf-8")
    print(f"{len(done)}/{len(rows)} clip, {sum(r['seconds'] for r in done) / 60:.0f} phút audio -> {args.out / 'manifest.jsonl'}")


if __name__ == "__main__":
    main()

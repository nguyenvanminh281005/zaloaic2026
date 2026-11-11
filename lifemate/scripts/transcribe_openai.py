from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Optional, Tuple

from src.asr import wer
from src.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, load_transcripts, read_ids, user_audios

# Benchmark only: the final solution must run offline. Labelled train samples only, so public_test audio never leaves the machine.
API_URL = "https://api.openai.com/v1/audio/transcriptions"
USD_PER_MINUTE = {"gpt-transcribe": 0.0045, "gpt-4o-transcribe": 0.006, "gpt-4o-mini-transcribe": 0.003, "whisper-1": 0.006}


class FatalAPIError(RuntimeError):
    """Retrying cannot help: bad key, no quota, unknown model."""


def load_api_key(env_file: Path = Path(".env")) -> Optional[str]:
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        return key.strip()
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("OPENAI_API_KEY="):
                return line.split("=", 1)[1].strip().strip("\"'") or None
    return None


def multipart(fields: Dict[str, str], filename: str, data: bytes) -> Tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode("utf-8") for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\nContent-Type: audio/wav\r\n\r\n'.encode("utf-8") + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe_file(path: Path, model: str, language: str, key: str, url: str = API_URL, retries: int = 5, backoff: float = 2.0) -> str:
    language_field = "languages[]" if model.startswith("gpt-transcribe") else "language"  # gpt-transcribe replaced the singular field
    body, content_type = multipart({"model": model, language_field: language, "response_format": "json"}, path.name, path.read_bytes())
    request = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}", "Content-Type": content_type})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)["text"].strip()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (400, 401, 403, 404) or "insufficient_quota" in detail:
                raise FatalAPIError(f"HTTP {e.code}: {detail}") from e
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"HTTP {e.code}: {detail}") from e
            error = f"HTTP {e.code}: {detail}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            error = str(e)
        if attempt < retries:
            time.sleep(backoff * 2**attempt)
    raise RuntimeError(error)


def clip_seconds(path: Path) -> float:
    with wave.open(str(path)) as w:
        return w.getnframes() / w.getframerate()


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe labelled dev audio with the OpenAI API as a benchmark; resumable, logged, WER printed")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--ids", type=Path, default=Path("splits/dev.txt"))
    parser.add_argument("--model", default="gpt-4o-transcribe")
    parser.add_argument("--language", default="vi")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N clips (quick check)")
    parser.add_argument("--out", type=Path, default=None, help="Default: outputs/transcripts/train__openai-api__<model>.jsonl")
    parser.add_argument("--log", type=Path, default=None, help="Default: outputs/logs/asr_openai_<model>.jsonl")
    parser.add_argument("--url", default=API_URL)
    args = parser.parse_args()

    key = load_api_key()
    if not key:
        parser.error("no API key: set OPENAI_API_KEY or put OPENAI_API_KEY=... in lifemate/.env")
    samples = load_samples(args.root, "train", read_ids(args.ids))
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))[: args.limit]
    out = args.out or Path("outputs/transcripts") / f"train__openai-api__{args.model}.jsonl"
    log_path = args.log or Path("outputs/logs") / f"asr_openai_{args.model}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    done = load_transcripts(out) if out.is_file() else {}
    todo = [a for a in audios if a not in done]
    minutes = sum(clip_seconds(audio_path(args.root, "train", a)) for a in todo) / 60
    price = USD_PER_MINUTE.get(args.model)
    cost = f", about {minutes * price:.2f} USD" if price else ""
    print(f"{len(audios)} clips, {len(audios) - len(todo)} already done, {len(todo)} to send ({minutes:.1f} min{cost})", flush=True)

    lock = threading.Lock()
    stop = threading.Event()
    counts = {"ok": 0, "failed": 0}
    start = time.monotonic()

    def work(audio: str) -> None:
        if stop.is_set():
            return
        t = time.monotonic()
        row = {"audio": audio, "model": args.model, "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
        text = None
        try:
            text = transcribe_file(audio_path(args.root, "train", audio), args.model, args.language, key, args.url)
            row["status"] = "ok"
        except FatalAPIError as e:
            stop.set()
            row.update(status="fatal", error=str(e))
        except Exception as e:  # one failed clip stays out of the cache and is retried on the next run
            row.update(status="failed", error=str(e))
        row["latency"] = round(time.monotonic() - t, 2)
        with lock:
            if text is not None:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"audio": audio, "text": text}, ensure_ascii=False) + "\n")
                done[audio] = text
                counts["ok"] += 1
            else:
                counts["failed"] += 1
                print(f"{audio}: {row['status']}: {row['error']}", flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if (counts["ok"] + counts["failed"]) % 50 == 0:
                print(f"{counts['ok'] + counts['failed']}/{len(todo)}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))

    summary = {"model": args.model, "language": args.language, "clips": len(audios), "done": sum(a in done for a in audios), "sent_ok": counts["ok"], "failed": counts["failed"], "seconds": round(time.monotonic() - start, 1)}
    gold = gold_transcripts(samples)
    finals = {s["audio"] for s in samples}
    covered = [a for a in audios if a in done]
    for name, keys in (("all", covered), ("final", [a for a in covered if a in finals]), ("history", [a for a in covered if a not in finals])):
        if keys:
            score, words = wer([gold[a] for a in keys], [done[a] for a in keys])
            summary[f"wer_{name}"] = round(100 * score, 2)
            print(f"WER {name:<8}: {100 * score:.2f}%  ({len(keys)} clips, {words} words)")
    log_path.with_suffix(".summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Sent ok {counts['ok']}, failed {counts['failed']}, {summary['seconds']}s. Transcripts: {out}  Log: {log_path}")
    if stop.is_set():
        raise SystemExit("Stopped: the API refused the request (see the message above). Fix it and run again; finished clips are kept.")


if __name__ == "__main__":
    main()

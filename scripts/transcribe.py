from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lifemate.asr import build_asr, change_speed, consensus, read_wav, wer
from lifemate.data import DEFAULT_ROOT, audio_path, gold_transcripts, load_samples, load_transcripts, read_ids, user_audios


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe every user audio of a split into a resumable cache (.jsonl) and report WER on train")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", default="train")
    parser.add_argument("--ids", type=Path, default=None, help="Optional file with one sample id per line")
    parser.add_argument("--model", default="openai/whisper-large-v3-turbo")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Only the first N audios (quick checks)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, help="torch dtype, default float16 (Whisper) / bfloat16 (Qwen3-ASR)")
    parser.add_argument("--out", type=Path, default=None, help="Default: outputs/transcripts/<split>__<model>.jsonl")
    parser.add_argument("--tta", type=float, nargs="*", default=[], help="Test-time augmentation: also decode the audio at these speeds (e.g. 0.9 1.1) and keep the consensus hypothesis")
    parser.add_argument("--tta-weights", type=float, nargs="*", default=[], help="Vote weight per variant, speed 1.0 first then --tta order (scripts/asr/tta.py tune); default equal")
    args = parser.parse_args()
    if args.tta_weights and len(args.tta_weights) != len(args.tta) + 1:
        parser.error("--tta-weights needs 1 + len(--tta) values (speed 1.0 first)")

    samples = load_samples(args.root, args.split, read_ids(args.ids) if args.ids else None)
    audios = list(dict.fromkeys(a for s in samples for a in user_audios(s)))[: args.limit]
    out = args.out or Path("outputs") / "transcripts" / f"{args.split}__{args.model.replace('/', '__')}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_transcripts(out) if out.is_file() else {}
    todo = [a for a in audios if a not in done]
    print(f"{len(audios)} audios, {len(audios) - len(todo)} already in {out}, {len(todo)} to transcribe", flush=True)

    if todo:
        kwargs = {"device": args.device, **({"dtype": args.dtype} if args.dtype else {})}
        asr = build_asr(args.model, **kwargs)
        start, seconds = time.monotonic(), 0.0
        with open(out, "a", encoding="utf-8") as f:
            for i in range(0, len(todo), args.batch_size):
                batch = todo[i : i + args.batch_size]
                waves = [read_wav(audio_path(args.root, args.split, a)) for a in batch]
                seconds += sum(len(w) for w in waves) / 16000
                texts = asr.transcribe(waves)
                if args.tta:
                    variants = [asr.transcribe([change_speed(w, f) for w in waves]) for f in args.tta]
                    texts = [consensus([t, *(v[i] for v in variants)], args.tta_weights or None) for i, t in enumerate(texts)]
                for a, text in zip(batch, texts):
                    f.write(json.dumps({"audio": a, "text": text}, ensure_ascii=False) + "\n")
                    done[a] = text
                f.flush()
                print(f"{min(i + args.batch_size, len(todo))}/{len(todo)}", flush=True)
        elapsed = time.monotonic() - start
        print(f"ASR time {elapsed:.1f}s for {seconds / 60:.1f} min of audio ({elapsed / len(todo):.3f}s per clip, batch {args.batch_size})")

    if "audio_text" in samples[0]:
        gold = gold_transcripts(samples)
        finals = {s["audio"] for s in samples}
        for name, keys in (("all", audios), ("final request", [a for a in audios if a in finals]), ("history turns", [a for a in audios if a not in finals])):
            if keys:
                refs, hyps = [gold[a] for a in keys], [done[a] for a in keys]
                score, words = wer(refs, hyps)
                norm, _ = wer(refs, hyps, canonical=True)
                print(f"WER {name:<14}: {100 * score:.2f}%  normalized {100 * norm:.2f}%  ({len(keys)} clips, {words} words)")


if __name__ == "__main__":
    main()

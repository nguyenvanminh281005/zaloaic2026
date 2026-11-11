from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.asr import build_asr, read_wav, wer
from src.data import DEFAULT_ROOT, audio_path, load_samples


def sample_clips(root: Path, split: str, sample_id: str) -> list:
    """(label, wav path, reference text or None) for every user turn of one sample, history first."""
    sample = load_samples(root, split, [sample_id])
    if not sample:
        raise SystemExit(f"{sample_id}: không có trong split {split}")
    s = sample[0]
    turns = [t for t in s.get("history", []) if t["role"] == "user"]
    clips = [(f"{sample_id} lượt trước {i}", t["audio"], t.get("audio_text")) for i, t in enumerate(turns, 1)]
    clips.append((f"{sample_id} câu cuối", s["audio"], s.get("audio_text")))
    return [(label, audio_path(root, split, a), ref) for label, a, ref in clips]


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe WAV files or competition samples with the ASR model and print the text")
    parser.add_argument("inputs", nargs="*", help="WAV files (16-bit PCM) or sample ids such as train_0016; none = type them one by one")
    parser.add_argument("--model", default="models/phowhisper-medium-ft")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--split", default=None, help="Split of the sample ids (default: from the id prefix)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, help="Default float32 on CPU, float16 on GPU")
    args = parser.parse_args()

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = args.dtype or ("float16" if device == "cuda" else "float32")
    start = time.monotonic()
    asr = build_asr(args.model, device=device, dtype=dtype)
    print(f"Đã nạp {args.model} trên {device} ({dtype}) trong {time.monotonic() - start:.0f}s\n", flush=True)

    def run(item: str) -> None:
        path = Path(item)
        if path.suffix.lower() == ".wav":
            clips = [(path.name, path, None)]
        elif path.suffix:
            print(f"{item}: chỉ nhận .wav; chuyển trước, vd. ffmpeg -i {path.name} -ar 16000 -ac 1 -sample_fmt s16 {path.stem}.wav\n")
            return
        else:
            split = args.split or ("public_test" if item.startswith("public") else "train")
            clips = sample_clips(args.root, split, item)
        for label, wav, ref in clips:
            if not Path(wav).is_file():
                print(f"{label}: không tìm thấy file {wav}\n")
                continue
            try:
                audio = read_wav(wav)
            except Exception as e:  # wrong format, e.g. 24-bit or float WAV
                print(f"{label}: không đọc được {wav} (cần WAV 16-bit PCM): {e}\n")
                continue
            t = time.monotonic()
            text = asr.transcribe([audio])[0]
            print(f"[{label}] {len(audio) / 16000:.1f}s audio, {time.monotonic() - t:.1f}s")
            print(f"  ASR : {text}")
            if ref:
                print(f"  Chuẩn: {ref}")
                print(f"  WER : {100 * wer([ref], [text])[0]:.1f}%")
            print(flush=True)

    if args.inputs:
        for item in args.inputs:
            run(item)
        return
    print("Nhập đường dẫn file .wav hoặc mã mẫu (vd. train_0016); Enter trống để thoát.")
    while True:
        try:
            item = input("> ").strip().strip('"')
        except EOFError:
            break
        if not item:
            break
        run(item)


if __name__ == "__main__":
    main()

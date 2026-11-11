"""Measure open ASR models on the dev audio, on a Kaggle GPU. Standalone: Kaggle runs this one file, without the repo.

Input: a private dataset made by scripts/kaggle_prepare.py (manifest.jsonl + audio). Output in /kaggle/working:
<model>.jsonl with {"audio", "text"} per clip (same format as outputs/transcripts) and summary.json.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import time
import traceback
import unicodedata
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
TRANSFORMERS = "transformers==5.17.0"  # Qwen3-ASR and Nemotron need >= 5.13
NEMO = "nemo_toolkit[asr]>=2.6"
KERNEL_ARGS: List[str] = []  # rewritten by kaggle_prepare.py: a Kaggle script cannot receive arguments
SAMPLE_RATE = 16000
MODELS = {  # name: (adapter, Hugging Face id, batch size)
    "qwen3-asr-0.6b": ("qwen", "Qwen/Qwen3-ASR-0.6B-hf", 8),
    "qwen3-asr-1.7b": ("qwen", "Qwen/Qwen3-ASR-1.7B-hf", 4),
    "nemotron-3.5-asr": ("nemotron", "nvidia/nemotron-3.5-asr-streaming-0.6b", 1),
    "phowhisper-large": ("whisper", "vinai/PhoWhisper-large", 8),
    "parakeet-ctc-0.6b": ("parakeet", "nvidia/parakeet-ctc-0.6b-Vietnamese", 16),
}
_WORD = re.compile(r"\w+")


def words(text: str) -> List[str]:
    return _WORD.findall(unicodedata.normalize("NFC", text or "").lower())


def edit_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def wer(refs: Sequence[str], hyps: Sequence[str]) -> float:
    pairs = [(words(r), words(h)) for r, h in zip(refs, hyps)]
    total = sum(len(r) for r, _ in pairs)
    return 100 * sum(edit_distance(r, h) for r, h in pairs) / max(total, 1)


def find_dataset(data: Path | None) -> Path:
    """Folder holding manifest.jsonl; a zip that Kaggle did not unpack is extracted first."""
    roots = [data] if data else [KAGGLE_INPUT]
    for root in roots:
        if root.is_file() and root.suffix == ".zip":
            archives = [root]
        else:
            found = sorted(root.rglob("manifest.jsonl"))
            if found:
                return found[0].parent
            archives = sorted(root.rglob("*.zip"))
        if archives:
            target = (KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path("outputs/kaggle")) / "unpacked"
            with zipfile.ZipFile(archives[0]) as z:
                z.extractall(target)
            return next(target.rglob("manifest.jsonl")).parent
    raise SystemExit(f"no manifest.jsonl or zip under {roots}; attach the dataset to this notebook")


def read_wav(path: Path) -> Any:
    import numpy as np

    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit")
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def pick_dtype(device: str, name: str | None) -> Any:
    import torch

    if name:
        return getattr(torch, name)
    if device != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


class QwenASR:
    def __init__(self, model_id: str, device: str, dtype: Any):
        from transformers import AutoModelForMultimodalLM, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype

    def transcribe(self, audios: Sequence[Any]) -> List[str]:
        import torch

        inputs = self.processor.apply_transcription_request(list(audios), language=["vi"] * len(audios)).to(self.device, self.dtype)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=200, do_sample=False)
        return [t.strip() for t in self.processor.decode(out[:, inputs["input_ids"].shape[1] :], return_format="transcription_only")]


class NemotronASR:
    """Offline (not streaming) transcription conditioned on vi-VN, as in the model card's Transformers example."""

    def __init__(self, model_id: str, device: str, dtype: Any):
        from transformers import AutoModelForRNNT, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForRNNT.from_pretrained(model_id, dtype=dtype).to(device).eval()

    def transcribe(self, audios: Sequence[Any]) -> List[str]:
        import torch

        texts = []
        for audio in audios:
            inputs = self.processor(audio, sampling_rate=SAMPLE_RATE, language="vi-VN")
            inputs = inputs.to(self.model.device, dtype=self.model.dtype)
            with torch.inference_mode():
                output = self.model.generate(**inputs, return_dict_in_generate=True)
            decoded = self.processor.decode(output.sequences, skip_special_tokens=True)
            texts.append((decoded[0] if isinstance(decoded, list) else decoded).strip())
        return texts


class WhisperASR:
    """Same call as src/asr.py: float16 on GPU, language forced, greedy."""

    def __init__(self, model_id: str, device: str, dtype: Any):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.device = device
        self.dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=self.dtype).to(device).eval()

    def transcribe(self, audios: Sequence[Any]) -> List[str]:
        import torch

        feats = self.processor.feature_extractor(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt", return_attention_mask=True)
        with torch.inference_mode():
            ids = self.model.generate(feats.input_features.to(self.device, self.dtype), attention_mask=feats.attention_mask.to(self.device), language="vi", task="transcribe", num_beams=1, do_sample=False, max_new_tokens=200)
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]


class ParakeetASR:
    """NeMo FastConformer-CTC with its default greedy decoding (the repo's KenLM beam search is not used)."""

    FILE = "parakeet-ctc-0.6b-vi.nemo"

    def __init__(self, model_id: str, device: str, dtype: Any):
        import nemo.collections.asr as nemo_asr
        from huggingface_hub import hf_hub_download

        self.model = nemo_asr.models.ASRModel.restore_from(hf_hub_download(model_id, self.FILE), map_location=device).to(device).eval()

    def transcribe(self, audios: Sequence[Any]) -> List[str]:
        output = self.model.transcribe(list(audios), batch_size=len(audios), num_workers=0, verbose=False)
        return [(h.text if hasattr(h, "text") else str(h)).strip() for h in output]


ADAPTERS = {"qwen": QwenASR, "nemotron": NemotronASR, "whisper": WhisperASR, "parakeet": ParakeetASR}


def transcribe_safely(asr: Any, audios: Sequence[Any]) -> List[str]:
    """On running out of GPU memory, retry with half the batch."""
    import torch

    try:
        return asr.transcribe(audios)
    except torch.cuda.OutOfMemoryError:
        if len(audios) == 1:
            raise
        torch.cuda.empty_cache()
        middle = len(audios) // 2
        return transcribe_safely(asr, audios[:middle]) + transcribe_safely(asr, audios[middle:])


def run_model(name: str, clips: List[Dict[str, Any]], dataset: Path, out_dir: Path, device: str, dtype_name: str | None) -> Dict[str, Any]:
    import torch

    adapter, model_id, batch_size = MODELS[name]
    out = out_dir / f"{name}.jsonl"
    done: Dict[str, str] = {}
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["audio"]] = row["text"]
    todo = [c for c in clips if c["audio"] not in done]
    print(f"\n=== {name} ({model_id}): {len(clips)} clips, {len(todo)} to transcribe", flush=True)
    dtype = pick_dtype(device, dtype_name)
    start = time.monotonic()
    asr: Tuple[Any, ...] | Any = ADAPTERS[adapter](model_id, device, dtype)
    load_seconds = time.monotonic() - start
    params = sum(p.numel() for p in asr.model.parameters())
    dtype = next(asr.model.parameters()).dtype  # the adapter may not use the requested one
    print(f"loaded in {load_seconds:.0f}s, {params / 1e9:.3f}B parameters, {dtype}", flush=True)
    start = time.monotonic()
    audio_seconds = 0.0
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(todo), batch_size):
            batch = todo[i : i + batch_size]
            audios = [read_wav(dataset / c["audio"]) for c in batch]
            audio_seconds += sum(len(a) for a in audios) / SAMPLE_RATE
            for clip, text in zip(batch, transcribe_safely(asr, audios)):
                f.write(json.dumps({"audio": clip["audio"], "text": text}, ensure_ascii=False) + "\n")
                done[clip["audio"]] = text
            f.flush()
            if (i // batch_size + 1) % 25 == 0:
                print(f"{min(i + batch_size, len(todo))}/{len(todo)}  {time.monotonic() - start:.0f}s", flush=True)
    seconds = time.monotonic() - start
    finals = [c for c in clips if c["turn"] == "final"]
    history = [c for c in clips if c["turn"] != "final"]
    summary = {
        "model": model_id,
        "parameters": params,
        "dtype": str(dtype),
        "clips": len(clips),
        "empty_outputs": sum(not done[c["audio"]] for c in clips),
        "wer_all": round(wer([c["reference"] for c in clips], [done[c["audio"]] for c in clips]), 2),
        "seconds": round(seconds, 1),
        "seconds_per_clip": round(seconds / max(len(todo), 1), 3),
        "audio_minutes": round(audio_seconds / 60, 1),
    }
    for key, group in (("wer_final", finals), ("wer_history", history)):
        if group:
            summary[key] = round(wer([c["reference"] for c in group], [done[c["audio"]] for c in group]), 2)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    del asr
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure open ASR models on the dev audio")
    parser.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    parser.add_argument("--data", type=Path, default=None, help="Dataset folder or zip (default: search /kaggle/input)")
    parser.add_argument("--out", type=Path, default=None, help="Default: /kaggle/working on Kaggle, else outputs/kaggle/results")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N clips (quick check)")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, help="torch dtype; default bfloat16 if the GPU supports it, else float16, float32 on CPU")
    args, _ = parser.parse_known_args(sys.argv[1:] or KERNEL_ARGS)  # a notebook kernel adds its own arguments

    if KAGGLE_INPUT.is_dir():
        adapters = {MODELS[m][0] for m in args.models}
        packages = [NEMO] if "parakeet" in adapters else [TRANSFORMERS, "librosa"]  # Nemotron's feature extractor needs librosa
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)
    import torch
    import transformers

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "cpu"
    print(f"torch {torch.__version__} | transformers {transformers.__version__} | {gpu}", flush=True)
    dataset = find_dataset(args.data)
    clips = [json.loads(line) for line in (dataset / "manifest.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()][: args.limit]
    out_dir = args.out or (KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path("outputs/kaggle/results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    report: Dict[str, Any] = {"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__, "models": {}}
    for name in args.models:
        try:
            report["models"][name] = run_model(name, clips, dataset, out_dir, device, args.dtype)
        except Exception:  # one broken model must not lose the others
            traceback.print_exc()
            report["models"][name] = {"error": traceback.format_exc()[-1500:]}
            gc.collect()
            torch.cuda.empty_cache()
        (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n=== Results (WER on the clips above)")
    for name, result in report["models"].items():
        print(f"{name:<20} " + (f"WER {result['wer_all']}%  {result['seconds_per_clip']} s/clip  {result['parameters'] / 1e9:.2f}B" if "wer_all" in result else "FAILED, see the error above"))


if __name__ == "__main__":
    main()

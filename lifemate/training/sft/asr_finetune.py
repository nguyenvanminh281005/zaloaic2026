"""Fine-tune PhoWhisper (the trainer of the group's notebook lifemate-train-phowhisper-large, as adapted for Kaggle in baseline/finetune_asr_kaggle.py).

This is a copy of baseline/finetune_asr_kaggle.py, the file the two Kaggle kernels of 4/11 ran (they reproduced the friend's dev WER: 9.71% against
9.62%). Here it is only used as a library by sft/asr_kfold.py (WhisperTrainer, fit, load_clips, read_wav, MODELS); its own main() still works for a
single run. The one change: from_pretrained(dtype=...) falls back to torch_dtype= on a transformers older than 4.56. Keep the two files in step.

Original docstring: the clips come from our own dataset (data/train/train.jsonl + audio, split by the files train_fit.txt, unseen_apps.txt,
dev.txt); phowhisper-medium is in MODELS with the recipe of the group's medium fine-tune (3 epochs, lr 1e-5, effective batch 16); --save last
keeps the last epoch; a wav that is not 16 kHz is resampled. Output: <model>-base.jsonl, <model>-ft.jsonl, the weights in <model>-ft/ and summary.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
TRANSFORMERS = "transformers==5.17.0"
NEMO = "nemo_toolkit[asr]>=2.6"
SAMPLE_RATE = 16000
KERNEL_ARGS: List[str] = ['--model', 'phowhisper-medium']
MODELS = {
    "phowhisper-medium": {"adapter": "whisper", "id": "vinai/PhoWhisper-medium", "epochs": 3, "lr": 1e-5, "batch": 4, "accumulate": 4, "eval_batch": 16},
    "phowhisper-large": {"adapter": "whisper", "id": "vinai/PhoWhisper-large", "epochs": 3, "lr": 1e-5, "batch": 4, "accumulate": 4, "eval_batch": 16},
    "parakeet-ctc-0.6b": {"adapter": "parakeet", "id": "nvidia/parakeet-ctc-0.6b-Vietnamese", "file": "parakeet-ctc-0.6b-vi.nemo", "epochs": 8, "lr": 1e-4, "batch": 8, "accumulate": 2, "eval_batch": 16},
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
    return 100 * sum(edit_distance(r, h) for r, h in pairs) / max(sum(len(r) for r, _ in pairs), 1)


def load_clips(data: Path, splits_dir: Path) -> List[Dict[str, Any]]:
    """Every user clip (final request and history turns) of the 1,545 train samples, labelled with its split."""
    rows = {}
    for line in (data / "train" / "train.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["id"]] = r
    clips = []
    for split in ("train_fit", "unseen_apps", "dev"):
        for sid in (splits_dir / f"{split}.txt").read_text(encoding="utf-8").split():
            r = rows[sid]
            turns = [(f"{sid}#final", "final", r["audio"], r.get("audio_text", ""))]
            turns += [(f"{sid}#h{i}", "history", h["audio"], h.get("audio_text", "")) for i, h in enumerate(r["history"]) if h["role"] == "user"]
            for cid, turn, audio, text in turns:
                if text.strip():
                    clips.append({"id": cid, "split": split, "turn": turn, "audio": audio, "reference": text, "path": data / "train" / audio})
    return clips


def find_dataset(data: Path | None) -> Path:
    """Folder holding manifest.jsonl; a zip that Kaggle did not unpack is extracted first."""
    root = data or KAGGLE_INPUT
    found = sorted(root.rglob("manifest.jsonl")) if root.is_dir() else []
    if found:
        return found[0].parent
    archives = [root] if root.is_file() else sorted(root.rglob("*.zip"))
    if not archives:
        raise SystemExit(f"no manifest.jsonl or zip under {root}; attach the dataset to this kernel")
    target = (KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path("outputs/kaggle_train")) / "unpacked"
    with zipfile.ZipFile(archives[0]) as z:
        z.extractall(target)
    return next(target.rglob("manifest.jsonl")).parent


def read_wav(path: Path) -> Any:
    import numpy as np

    with wave.open(str(path)) as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        if width != 2:
            raise ValueError(f"{path}: expected 16-bit samples")
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    if rate != SAMPLE_RATE:
        print(f"resampling {path} from {rate} Hz", flush=True)
        data = np.interp(np.arange(0, len(data), rate / SAMPLE_RATE), np.arange(len(data)), data).astype(np.float32)
    return data


def move_tensors(value: Any, device: Any) -> Any:
    if hasattr(value, "to") and hasattr(value, "is_floating_point"):
        return value.to(device)
    if isinstance(value, (list, tuple)):
        return type(value)(move_tensors(v, device) for v in value)
    if isinstance(value, dict):
        return {k: move_tensors(v, device) for k, v in value.items()}
    return value


def inputs_follow(module: Any, device: Any) -> None:
    """Move a module's tensor inputs to the given device when it is called."""
    module.register_forward_pre_hook(lambda _, args, kwargs: (move_tensors(args, device), move_tensors(kwargs, device)), with_kwargs=True)


def move_last_decoder_layers(model: Any, count: int, device: Any, output_device: Any) -> None:
    """Put the last decoder layers on another device; the layer norm after them brings the output back."""
    layers = model.model.decoder.layers
    for layer in list(layers)[len(layers) - count :]:
        layer.to(device)
        inputs_follow(layer, device)
    inputs_follow(model.model.decoder.layer_norm, output_device)


class WhisperTrainer:
    """Whisper-family model, split evenly over two GPUs when available: AdamW on PhoWhisper-large needs ~25 GB, one T4 has 14.5 GiB."""

    def __init__(self, model_id: str):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        count = torch.cuda.device_count()
        self.enc_device = torch.device("cuda:0" if count else "cpu")
        self.dec_device = torch.device(f"cuda:{min(count, 2) - 1}" if count else "cpu")
        self.processor = WhisperProcessor.from_pretrained(model_id)
        self.processor.tokenizer.set_prefix_tokens(language="vi", task="transcribe")
        try:
            self.model = WhisperForConditionalGeneration.from_pretrained(model_id, dtype=torch.float32)
        except TypeError:  # transformers < 4.56 has no dtype= (it is torch_dtype=)
            self.model = WhisperForConditionalGeneration.from_pretrained(model_id, torch_dtype=torch.float32)
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.model.encoder.to(self.enc_device)
        self.model.model.decoder.to(self.dec_device)
        self.model.proj_out.to(self.dec_device)
        if self.enc_device != self.dec_device:
            encoder = sum(p.numel() for p in self.model.model.encoder.parameters())
            decoder = sum(p.numel() for p in self.model.model.decoder.parameters())
            per_layer = sum(p.numel() for p in self.model.model.decoder.layers[0].parameters())
            move_last_decoder_layers(self.model, max((decoder - encoder) // (2 * per_layer), 0), self.enc_device, self.dec_device)

    def parameters(self) -> Any:
        return self.model.parameters()

    def features(self, audios: Sequence[Any]) -> Any:
        return self.processor.feature_extractor(list(audios), sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features.to(self.enc_device)

    def loss(self, clips: Sequence[Dict[str, Any]]) -> Any:
        import torch
        from transformers.models.whisper.modeling_whisper import shift_tokens_right

        config = self.model.config
        seqs = [self.processor.tokenizer(c["reference"]).input_ids for c in clips]
        seqs = [s[1:] if s[0] == config.decoder_start_token_id else s for s in seqs]  # shift_tokens_right prepends it again
        target = torch.full((len(seqs), max(len(s) for s in seqs)), -100, dtype=torch.long)
        for row, s in enumerate(seqs):
            target[row, : len(s)] = torch.tensor(s)
        target = target.to(self.dec_device)
        decoder_input = shift_tokens_right(target, config.pad_token_id, config.decoder_start_token_id)
        encoded = self.model.model.encoder(self.features([c["wave"] for c in clips])).last_hidden_state.to(self.dec_device)
        decoded = self.model.model.decoder(input_ids=decoder_input, encoder_hidden_states=encoded, use_cache=False).last_hidden_state
        logits = self.model.proj_out(decoded)
        return torch.nn.functional.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1), ignore_index=-100)

    def _greedy(self, audios: Sequence[Any], max_new_tokens: int = 200) -> List[str]:
        """Same tokens as generate(language="vi", task="transcribe", num_beams=1), which cannot run a model split over two GPUs."""
        import torch

        generation = self.model.generation_config
        encoded = self.model.model.encoder(self.features(audios)).last_hidden_state.to(self.dec_device)
        ids = torch.tensor([self.processor.tokenizer.prefix_tokens], device=self.dec_device).repeat(len(audios), 1)
        eos = generation.eos_token_id
        done = torch.zeros(len(audios), dtype=torch.bool, device=self.dec_device)
        for step in range(max_new_tokens):
            decoded = self.model.model.decoder(input_ids=ids, encoder_hidden_states=encoded, use_cache=False).last_hidden_state[:, -1]
            logits = self.model.proj_out(decoded).float()
            if generation.suppress_tokens:
                logits[:, list(generation.suppress_tokens)] = -math.inf
            if step == 0 and generation.begin_suppress_tokens:
                logits[:, list(generation.begin_suppress_tokens)] = -math.inf
            token = logits.argmax(-1).masked_fill(done, eos)
            ids = torch.cat([ids, token[:, None]], dim=1)
            done |= token == eos
            if done.all():
                break
        return [t.strip() for t in self.processor.batch_decode(ids, skip_special_tokens=True)]

    def transcribe(self, clips: Sequence[Dict[str, Any]], batch_size: int) -> List[str]:
        import torch

        self.model.eval()
        order = sorted(range(len(clips)), key=lambda i: len(clips[i]["wave"]))  # short clips together: decoding cost grows with the longest
        texts = [""] * len(clips)
        with torch.inference_mode():
            for b in range(0, len(order), batch_size):
                batch = order[b : b + batch_size]
                for i, text in zip(batch, self._greedy([clips[i]["wave"] for i in batch])):
                    texts[i] = text
        self.model.train()
        return texts

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.config.use_cache = True
        self.model.save_pretrained(folder)
        self.processor.save_pretrained(folder)
        self.model.config.use_cache = False


class ParakeetTrainer:
    """NeMo FastConformer-CTC on one GPU, greedy CTC decoding (the repo's KenLM beam search is not used)."""

    def __init__(self, model_id: str, filename: str):
        import nemo.collections.asr as nemo_asr
        import torch
        from huggingface_hub import hf_hub_download

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.model = nemo_asr.models.ASRModel.restore_from(hf_hub_download(model_id, filename), map_location=device).to(device)

    def parameters(self) -> Any:
        return self.model.parameters()

    def labels_with_unknown(self, clips: Sequence[Dict[str, Any]]) -> int:
        """Clips whose reference holds characters outside the model's tokenizer."""
        unk = getattr(self.model.tokenizer, "unk_id", None)
        if unk is None or unk < 0:
            return 0
        return sum(unk in self.model.tokenizer.text_to_ids(c["reference"]) for c in clips)

    def loss(self, clips: Sequence[Dict[str, Any]]) -> Any:
        import torch

        lengths = torch.tensor([len(c["wave"]) for c in clips], device=self.device)
        signal = torch.zeros(len(clips), int(lengths.max()), device=self.device)
        for row, c in enumerate(clips):
            signal[row, : len(c["wave"])] = torch.from_numpy(c["wave"]).to(self.device)
        seqs = [self.model.tokenizer.text_to_ids(c["reference"]) for c in clips]
        target = torch.zeros(len(seqs), max(len(s) for s in seqs), dtype=torch.long, device=self.device)
        for row, s in enumerate(seqs):
            target[row, : len(s)] = torch.tensor(s, device=self.device)
        target_lengths = torch.tensor([len(s) for s in seqs], device=self.device)
        log_probs, encoded_lengths, _ = self.model(input_signal=signal, input_signal_length=lengths)
        return self.model.loss(log_probs=log_probs, targets=target, input_lengths=encoded_lengths, target_lengths=target_lengths)

    def transcribe(self, clips: Sequence[Dict[str, Any]], batch_size: int) -> List[str]:
        output = self.model.transcribe([str(c["path"]) for c in clips], batch_size=batch_size, num_workers=0, verbose=False)
        self.model.train()
        return [(h.text if hasattr(h, "text") else str(h)).strip() for h in output]

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.model.save_to(str(folder / "model.nemo"))


def write_transcripts(path: Path, clips: Sequence[Dict[str, Any]], texts: Sequence[str]) -> None:
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False, suffix=".tmp") as f:
        for clip, text in zip(clips, texts):
            f.write(json.dumps({"audio": clip["audio"], "text": text}, ensure_ascii=False) + "\n")
    Path(f.name).replace(path)


def measure(clips: Sequence[Dict[str, Any]], texts: Sequence[str]) -> Dict[str, Any]:
    result = {"wer_all": round(wer([c["reference"] for c in clips], texts), 2), "empty_outputs": sum(not t for t in texts)}
    for key, turn in (("wer_final", True), ("wer_history", False)):
        group = [(c["reference"], t) for c, t in zip(clips, texts) if (c["turn"] == "final") == turn]
        if group:
            result[key] = round(wer(*zip(*group)), 2)
    return result


def memory() -> str:
    import torch

    return " | ".join(f"GPU{i} peak {torch.cuda.max_memory_allocated(i) / 1e9:.1f} GB" for i in range(torch.cuda.device_count())) or "cpu"


def train_batches(count: int, batch_size: int) -> List[List[int]]:
    order = list(range(count))
    random.shuffle(order)
    return [order[b : b + batch_size] for b in range(0, count, batch_size)]


def fit(name: str, trainer: Any, spec: Dict[str, Any], train: List[Dict[str, Any]], dev: List[Dict[str, Any]], out_dir: Path, report: Dict[str, Any], save: str = "best") -> None:
    import torch

    summary_path = out_dir / "summary.json"
    params = sum(p.numel() for p in trainer.parameters())
    report.update(model=spec["id"], parameters=params, train_clips=len(train), dev_clips=len(dev), lr=spec["lr"], batch=spec["batch"], accumulate=spec["accumulate"], epochs=[])
    print(f"{params / 1e9:.3f}B parameters, {len(train)} train clips, {len(dev)} dev clips", flush=True)
    if hasattr(trainer, "labels_with_unknown"):
        report["train_labels_with_unknown"] = trainer.labels_with_unknown(train)
        print(f"train labels with unknown tokens: {report['train_labels_with_unknown']}", flush=True)

    amp = torch.cuda.is_available()
    start = time.monotonic()
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        texts = trainer.transcribe(dev, spec["eval_batch"])
    write_transcripts(out_dir / f"{name}-base.jsonl", dev, texts)
    report["base"] = {**measure(dev, texts), "seconds": round(time.monotonic() - start, 1)}
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("base:", json.dumps(report["base"], ensure_ascii=False), flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    optimizer = torch.optim.AdamW(trainer.parameters(), lr=spec["lr"], weight_decay=0.01, foreach=False)  # foreach needs ~3 GB of temporaries per T4
    batches_per_epoch = math.ceil(len(train) / spec["batch"])
    steps = spec["epochs"] * math.ceil(batches_per_epoch / spec["accumulate"])
    warmup = min(50, max(steps // 10, 1))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, 1 - s / steps))
    step, best, begin = 0, math.inf, time.monotonic()
    for epoch in range(1, spec["epochs"] + 1):
        batches = train_batches(len(train), spec["batch"])
        running = 0.0
        for index, batch in enumerate(batches, 1):
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                loss = trainer.loss([train[i] for i in batch])
            scaler.scale(loss / spec["accumulate"]).backward()
            running += loss.item()
            if index % spec["accumulate"] == 0 or index == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainer.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step % 25 == 0 or step == steps:
                    print(f"epoch {epoch} step {step}/{steps} loss {running / index:.4f} lr {scheduler.get_last_lr()[0]:.2e} {time.monotonic() - begin:.0f}s {memory()}", flush=True)
        start = time.monotonic()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            texts = trainer.transcribe(dev, spec["eval_batch"])
        scores = {"epoch": epoch, **measure(dev, texts), "train_loss": round(running / len(batches), 4), "eval_seconds": round(time.monotonic() - start, 1), "elapsed_seconds": round(time.monotonic() - begin, 1)}
        if (save == "best" and scores["wer_all"] < best) or save == "last":  # "last": every epoch overwrites, so an interrupted run still leaves weights
            best = min(best, scores["wer_all"])
            write_transcripts(out_dir / f"{name}-ft.jsonl", dev, texts)
            trainer.save(out_dir / f"{name}-ft")
            scores["saved"] = True
        report["epochs"].append(scores)
        report["memory"] = memory()
        summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(scores, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune one ASR model on the train audio, measuring on dev after each epoch")
    parser.add_argument("--model", choices=list(MODELS), required=True)
    parser.add_argument("--train-splits", nargs="+", default=["train_fit", "unseen_apps"], choices=["train_fit", "unseen_apps", "dev"],
                        help="Default matches the group's fine-tuned PhoWhisper-medium, so the WER is comparable; add dev to train on all 1,545 samples")
    parser.add_argument("--data", type=Path, default=None, help="folder with train/train.jsonl and train/audio (default: /kaggle/working/data)")
    parser.add_argument("--splits-dir", type=Path, default=None, help="folder with train_fit.txt, unseen_apps.txt, dev.txt (default: /kaggle/working)")
    parser.add_argument("--save", choices=["best", "last"], default="best", help="best: weights of the epoch with the lowest dev WER; last: the last epoch")
    parser.add_argument("--no-pip", action="store_true", help="do not install the pinned transformers")
    parser.add_argument("--out", type=Path, default=None, help="Default: /kaggle/working on Kaggle, else outputs/kaggle_train/results")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--limit-train", type=int, default=None, help="Keep the N longest train clips: a smoke test of the worst-case GPU memory")
    parser.add_argument("--limit-dev", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    args, _ = parser.parse_known_args(sys.argv[1:] or KERNEL_ARGS)  # a notebook kernel adds its own arguments

    spec = dict(MODELS[args.model])
    spec["epochs"] = args.epochs or spec["epochs"]
    spec["lr"] = args.lr or spec["lr"]
    if KAGGLE_INPUT.is_dir() and not args.no_pip:
        packages = [TRANSFORMERS] if spec["adapter"] == "whisper" else [NEMO]
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *packages], check=True)

    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    import numpy as np
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(f"torch {torch.__version__} | {gpus or 'cpu'}", flush=True)

    clips = load_clips(args.data or KAGGLE_WORKING / "data", args.splits_dir or KAGGLE_WORKING)
    train = [c for c in clips if c["split"] in args.train_splits]
    dev = [c for c in clips if c["split"] == "dev"]
    if args.limit_train:
        train = sorted(train, key=lambda c: -len(c["reference"]))[: args.limit_train]
    dev = dev[: args.limit_dev]
    dev_seen = "dev" in args.train_splits  # the dev WER below is then measured on clips the model trained on: a fit check, not a held-out number
    print(f"{len(train)} train clips ({', '.join(args.train_splits)}), {len(dev)} dev clips" + (" (dev is IN the training data: its WER is in-sample)" if dev_seen else ""), flush=True)
    for clip in train + dev:
        if "wave" not in clip:
            clip["wave"] = read_wav(clip["path"])
    out_dir = args.out or (KAGGLE_WORKING if KAGGLE_WORKING.is_dir() else Path("outputs/kaggle_train/results"))
    out_dir.mkdir(parents=True, exist_ok=True)

    trainer = WhisperTrainer(spec["id"]) if spec["adapter"] == "whisper" else ParakeetTrainer(spec["id"], spec["file"])
    report: Dict[str, Any] = {"name": args.model, "gpus": gpus, "torch": torch.__version__, "train_splits": args.train_splits, "dev_in_training": dev_seen, "save": args.save}
    fit(args.model, trainer, spec, train, dev, out_dir, report, args.save)
    print("\n=== Results (WER on dev)", flush=True)
    print(json.dumps({k: report[k] for k in ("base", "epochs", "memory") if k in report}, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()

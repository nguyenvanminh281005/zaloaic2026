from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.asr import SAMPLE_RATE, read_wav, score_texts, token_error_weights

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR / "config.example.json"


@dataclass(frozen=True)
class Clip:
    audio: Path
    relative_audio: str
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Branch B: baseline-guided, word-aligned weighted Whisper fine-tuning."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local baseline Whisper-medium checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validation-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--error-weight", type=float, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16"), default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--max-audios", type=int, default=None, help="Limit clips for a small smoke test")
    parser.add_argument("--smoke-test", action="store_true", help="Run one training batch and do not save a checkpoint")
    parser.add_argument("--check-data", action="store_true", help="Validate and count data without loading a model")
    parser.add_argument("--baseline-predictions", type=Path, help="Reuse predictions made by the same initial baseline checkpoint")
    parser.add_argument("--save-total-limit", type=int, default=0, help="Retain this many completed epoch checkpoints; 0 keeps all")
    parser.add_argument("--start-epoch", type=int, default=0, help="Epochs the --checkpoint already has when it carries no training_state.pt; the LR schedule starts there with a fresh optimizer and a new warmup")
    parser.add_argument("--sgd-epochs", type=int, default=0, help="Switch from AdamW to SGD with momentum for the last N epochs")
    parser.add_argument("--sgd-lr", type=float, default=5e-3)
    parser.add_argument("--sgd-momentum", type=float, default=0.9)
    parser.add_argument("--decode-batch-size", type=int, default=None, help="Batch size for decoding train/dev between epochs (default: --batch-size)")
    parser.add_argument("--training-state-policy", choices=("all", "final"), default="all", help="Save optimizer/resume state every epoch or only at the final epoch")
    return parser.parse_args()


def load_config(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    with path.open(encoding="utf-8") as file:
        config = json.load(file)
    cli_values = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "error_weight": args.error_weight,
        "learning_rate": args.learning_rate,
        "warmup_steps": args.warmup_steps,
        "precision": args.precision,
        "seed": args.seed,
    }
    config.update({key: value for key, value in cli_values.items() if value is not None})
    for key in ("epochs", "batch_size", "error_weight", "learning_rate", "warmup_steps", "precision", "seed"):
        if key not in config:
            raise ValueError(f"Missing {key!r} in {path}")
    if config["epochs"] < 1 or config["batch_size"] < 1:
        raise ValueError("epochs and batch_size must be positive")
    if not math.isfinite(config["error_weight"]) or config["error_weight"] < 1.0:
        raise ValueError("error_weight must be at least 1.0")
    if config["learning_rate"] <= 0 or config["warmup_steps"] < 0:
        raise ValueError("learning_rate must be positive and warmup_steps cannot be negative")
    if config["precision"] not in {"bf16", "fp16"}:
        raise ValueError("precision must be bf16 or fp16")
    return config


def locate_split(root: Path, split: str) -> tuple[Path, Path]:
    root = root.expanduser().resolve()
    candidates = [root / split / f"{split}.jsonl", root / f"{split}.jsonl"]
    if split == "dev":
        candidates.extend(
            (
                root / "validation" / "validation.jsonl",
                root / "valid" / "valid.jsonl",
                root / "validation.jsonl",
                root / "valid.jsonl",
            )
        )
        if root.name in {"dev", "validation", "valid"}:
            candidates.append(root / f"{root.name}.jsonl")
    for manifest in candidates:
        if manifest.is_file():
            return manifest.parent, manifest
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Could not find {split} JSONL data. Checked: {searched}")


def load_clips(data_dir: Path, split: str, max_audios: int | None = None) -> list[Clip]:
    split_dir, manifest = locate_split(data_dir, split)
    clips: list[Clip] = []
    seen: set[str] = set()
    with manifest.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            sample = json.loads(line)
            entries = [(sample["audio"], sample["audio_text"])]
            entries.extend(
                (turn["audio"], turn["audio_text"])
                for turn in sample.get("history", [])
                if turn.get("role") == "user"
            )
            for relative_audio, text in entries:
                audio_path = Path(relative_audio)
                resolved_audio = audio_path if audio_path.is_absolute() else split_dir / audio_path
                if not resolved_audio.is_file():
                    raise FileNotFoundError(
                        f"{manifest}:{line_number}: audio file not found: {resolved_audio}"
                    )
                key = str(resolved_audio.resolve())
                if key in seen:
                    continue
                seen.add(key)
                clips.append(Clip(resolved_audio.resolve(), str(relative_audio), str(text or "")))
                if max_audios is not None and len(clips) >= max_audios:
                    return clips
    if not clips:
        raise ValueError(f"No audio clips found in {manifest}")
    return clips


def find_validation_dir(data_dir: Path, explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit.expanduser().resolve()
    root = data_dir.expanduser().resolve()
    roots = (root, root.parent)
    for candidate_root in roots:
        for split in ("dev", "validation", "valid"):
            if (
                (candidate_root / split / f"{split}.jsonl").is_file()
                or (candidate_root / f"{split}.jsonl").is_file()
            ):
                return candidate_root
    return None


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_predictions(path: Path, clips: list[Clip], predictions: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for clip, text in zip(clips, predictions):
            file.write(
                json.dumps(
                    {"audio": clip.relative_audio, "text": text},
                    ensure_ascii=False,
                )
                + "\n"
            )


def read_predictions(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8") as file:
        return {
            row["audio"]: row["text"]
            for line in file
            if line.strip()
            for row in [json.loads(line)]
        }


def aligned_predictions(clips: list[Clip], predictions: dict[str, str]) -> list[str]:
    missing = [clip.relative_audio for clip in clips if clip.relative_audio not in predictions]
    if missing:
        raise ValueError(f"Checkpoint prediction cache is missing {len(missing)} audio clips")
    return [predictions[clip.relative_audio] for clip in clips]


def print_metrics(split: str, epoch: int | str, clips: list[Clip], predictions: list[str]) -> dict[str, Any]:
    scores = score_texts([clip.text for clip in clips], predictions)
    record = {"split": split, "epoch": epoch, "clips": len(clips), **scores}
    print(
        f"{split} epoch={epoch} WER={scores['wer']:.4%} CER={scores['cer']:.4%} "
        f"S/D/I={scores['substitutions']}/{scores['deletions']}/{scores['insertions']}",
        flush=True,
    )
    return record


def load_training_components(checkpoint: Path, config: dict[str, Any]):
    import torch
    from transformers import (
        WhisperForConditionalGeneration,
        WhisperProcessor,
        WhisperTokenizerFast,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled Linux GPU is required for training.")
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Baseline checkpoint directory does not exist: {checkpoint}")

    tokenizer = WhisperTokenizerFast.from_pretrained(checkpoint, local_files_only=True)
    tokenizer.set_prefix_tokens(language=config.get("language", "vi"), task="transcribe")
    # Keep fast offsets for loss alignment; older processors require the slow tokenizer.
    processor = WhisperProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        checkpoint,
        torch_dtype=torch.float32,
        local_files_only=True,
    ).cuda()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    return torch, processor, tokenizer, model


def prediction_batches(
    clips: list[Clip],
    processor,
    model,
    torch,
    batch_size: int,
    amp_dtype,
    language: str,
) -> list[str]:
    model.eval()
    predictions: list[str] = []
    with torch.inference_mode():
        for start in range(0, len(clips), batch_size):
            batch = clips[start : start + batch_size]
            audio = [read_wav(clip.audio) for clip in batch]
            features = processor.feature_extractor(
                audio,
                sampling_rate=SAMPLE_RATE,
                return_tensors="pt",
                return_attention_mask=True,
            )
            input_features = features.input_features.cuda()
            attention_mask = features.attention_mask.cuda()
            with torch.autocast("cuda", dtype=amp_dtype):
                generated = model.generate(
                    input_features=input_features,
                    attention_mask=attention_mask,
                    language=language,
                    task="transcribe",
                    num_beams=1,
                    do_sample=False,
                    max_new_tokens=200,
                )
            predictions.extend(processor.batch_decode(generated, skip_special_tokens=True))
            print(f"decode {min(start + len(batch), len(clips))}/{len(clips)}", flush=True)
    return [text.strip() for text in predictions]


def encoded_target(tokenizer, text: str, start_token: int, hypothesis: str, error_weight: float):
    import unicodedata

    text = unicodedata.normalize("NFC", text or "")
    encoded = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
    token_ids = list(encoded["input_ids"])
    offsets = [tuple(offset) for offset in encoded["offset_mapping"]]
    if token_ids and token_ids[0] == start_token:
        token_ids = token_ids[1:]
        offsets = offsets[1:]
    weights = token_error_weights(text, hypothesis, offsets, error_weight)
    return token_ids, weights


def train_epoch(
    clips: list[Clip],
    predictions: list[str],
    processor,
    tokenizer,
    model,
    torch,
    optimizer,
    scheduler,
    config: dict[str, Any],
    epoch: int,
    smoke_test: bool,
    scaler,
) -> tuple[float, int]:
    import torch.nn.functional as functional

    model.train()
    start_token = model.config.decoder_start_token_id
    targets = [
        encoded_target(tokenizer, clip.text, start_token, hypothesis, config["error_weight"])
        for clip, hypothesis in zip(clips, predictions)
    ]
    order = list(range(len(clips)))
    random.Random(config["seed"] + epoch).shuffle(order)
    total_loss = 0.0
    batches = 0
    amp_dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    batch_size = config["batch_size"]
    for start in range(0, len(order), batch_size):
        indexes = order[start : start + batch_size]
        batch = [clips[index] for index in indexes]
        audio = [read_wav(clip.audio) for clip in batch]
        features = processor.feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
        )
        input_features = features.input_features.cuda()
        batch_targets = [targets[index][0] for index in indexes]
        batch_weights = [targets[index][1] for index in indexes]
        width = max(map(len, batch_targets))
        labels = torch.full((len(batch), width), -100, dtype=torch.long, device="cuda")
        weights = torch.zeros((len(batch), width), dtype=torch.float32, device="cuda")
        for row, (ids, token_weights) in enumerate(zip(batch_targets, batch_weights)):
            labels[row, : len(ids)] = torch.tensor(ids, dtype=torch.long, device="cuda")
            weights[row, : len(token_weights)] = torch.tensor(
                token_weights,
                dtype=torch.float32,
                device="cuda",
            )

        with torch.autocast("cuda", dtype=amp_dtype):
            outputs = model(input_features=input_features, labels=labels)
        logits = outputs.logits.float()
        token_losses = functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape_as(labels)
        valid_weights = weights * labels.ne(-100)
        denominator = valid_weights.sum()
        if denominator.item() == 0:
            raise ValueError("A batch has no valid target tokens after padding is excluded")
        loss = (token_losses * valid_weights).sum() / denominator
        scaler.scale(loss).backward()
        loss_value = float(loss.detach())
        del outputs, logits, token_losses, loss, valid_weights
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        old_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        total_loss += loss_value
        batches += 1
        print(
            f"epoch={epoch + 1} batch={batches} loss={loss_value:.4f} "
            f"lr={scheduler.get_last_lr()[0]:.2e}",
            flush=True,
        )
        if smoke_test:
            break
    return total_loss / max(1, batches), batches


def prune_checkpoints(output_dir: Path, limit: int) -> None:
    if limit <= 0:
        return
    checkpoints = sorted(
        (p for p in output_dir.glob("checkpoint-epoch-*")
         if p.is_dir() and not p.is_symlink()
         and p.name.removeprefix("checkpoint-epoch-").isdigit()),
        key=lambda p: int(p.name.removeprefix("checkpoint-epoch-")),
    )
    for old_checkpoint in checkpoints[:-limit]:
        shutil.rmtree(old_checkpoint)
        print(f"removed old checkpoint: {old_checkpoint}", flush=True)


def save_checkpoint(
    path: Path,
    model,
    processor,
    optimizer,
    scheduler,
    next_epoch: int,
    global_step: int,
    total_steps: int,
    config: dict[str, Any],
    train_clips: list[Clip],
    train_predictions: list[str],
    validation_clips: list[Clip] | None,
    validation_predictions: list[str] | None,
    scaler,
    torch,
    save_training_state: bool = True,
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(path)
    processor.save_pretrained(path)
    if save_training_state:
        torch.save(
            {
                "next_epoch": next_epoch,
                "global_step": global_step,
                "total_steps": total_steps,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "config": config,
            },
            path / "training_state.pt",
        )
    write_predictions(path / "train_predictions.jsonl", train_clips, train_predictions)
    if validation_clips is not None and validation_predictions is not None:
        write_predictions(
            path / "validation_predictions.jsonl",
            validation_clips,
            validation_predictions,
        )
    model.config.use_cache = False


def main() -> None:
    args = parse_args()
    if args.max_audios is not None and args.max_audios < 1:
        raise ValueError("--max-audios must be positive")
    if args.save_total_limit < 0:
        raise ValueError("--save-total-limit cannot be negative")
    config = load_config(args.config, args)
    checkpoint = args.checkpoint.expanduser().resolve()
    train_clips = load_clips(args.data_dir, "train", args.max_audios)
    validation_dir = find_validation_dir(args.data_dir, args.validation_dir)
    validation_clips = (
        load_clips(validation_dir, "dev", args.max_audios) if validation_dir is not None else None
    )
    if args.check_data:
        print(f"train clips: {len(train_clips)}")
        print(f"validation clips: {len(validation_clips) if validation_clips is not None else 'not found'}")
        return

    if args.smoke_test:
        # Stress the longest targets, rather than only the first short utterances.
        train_clips = sorted(train_clips, key=lambda c: len(c.text), reverse=True)[: max(2, config["batch_size"])]
        if validation_clips is not None:
            validation_clips = validation_clips[:2]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "metrics.jsonl"
    torch, processor, tokenizer, model = load_training_components(checkpoint, config)
    is_bf16 = config["precision"] == "bf16" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if is_bf16 else torch.float16
    if config["precision"] == "bf16" and not is_bf16:
        print("GPU does not support bf16; using fp16 autocast.", flush=True)

    steps_per_epoch = math.ceil(len(train_clips) / config["batch_size"])
    total_steps = steps_per_epoch * config["epochs"]
    if not 0 <= args.start_epoch < config["epochs"] or not 0 <= args.sgd_epochs <= config["epochs"] - args.start_epoch:
        raise ValueError("need 0 <= --start-epoch < epochs and --sgd-epochs <= epochs - --start-epoch")
    sgd_from = config["epochs"] - args.sgd_epochs
    decode_batch = args.decode_batch_size or config["batch_size"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=0.01, foreach=False)
    warmup = config["warmup_steps"]
    offset = args.start_epoch * steps_per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (min(1.0, (step + 1) / warmup) if warmup else 1.0) * max(0.0, 1 - (step + offset) / total_steps),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=amp_dtype == torch.float16)
    state_path = checkpoint / "training_state.pt"
    state = None
    if state_path.is_file():
        try:
            state = torch.load(state_path, map_location="cpu", weights_only=False)
        except TypeError:
            state = torch.load(state_path, map_location="cpu")
        if state["total_steps"] != total_steps:
            raise ValueError(
                "Resume configuration changes the total training steps; keep epochs, batch size, "
                "and data size unchanged."
            )
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if "scaler" in state:
            scaler.load_state_dict(state["scaler"])
        initial_epoch = int(state["next_epoch"])
        global_step = int(state["global_step"])
        cached_predictions = checkpoint / "train_predictions.jsonl"
        train_predictions = aligned_predictions(train_clips, read_predictions(cached_predictions))
        print(f"resuming at epoch {initial_epoch + 1}", flush=True)
    else:
        initial_epoch = args.start_epoch
        global_step = offset
        train_predictions = aligned_predictions(train_clips, read_predictions(args.baseline_predictions)) if args.baseline_predictions else prediction_batches(
            train_clips,
            processor,
            model,
            torch,
            decode_batch,
            amp_dtype,
            config.get("language", "vi"),
        )
        write_predictions(args.output_dir / "train_predictions_baseline.jsonl", train_clips, train_predictions)
        baseline = print_metrics("train", "baseline", train_clips, train_predictions)
        append_jsonl(log_path, baseline)

    if validation_clips is not None:
        cached_val = checkpoint / "validation_predictions.jsonl" if state is not None else None
        if cached_val is not None and cached_val.is_file():
            validation_predictions = aligned_predictions(validation_clips, read_predictions(cached_val))
        else:
            validation_predictions = prediction_batches(
                validation_clips,
                processor,
                model,
                torch,
                decode_batch,
                amp_dtype,
                config.get("language", "vi"),
            )
        val_record = print_metrics("validation", initial_epoch or "baseline", validation_clips, validation_predictions)
        append_jsonl(log_path, val_record)
    else:
        validation_predictions = None
        print("No dev/validation split found; WER/CER will be reported on train.", flush=True)

    if args.smoke_test:
        loss, batch_count = train_epoch(
            train_clips,
            train_predictions,
            processor,
            tokenizer,
            model,
            torch,
            optimizer,
            scheduler,
            config,
            initial_epoch,
            smoke_test=True,
            scaler=scaler,
        )
        print(f"smoke test passed: {batch_count} batch, weighted loss={loss:.4f}, peak GPU {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        return

    start_time = time.monotonic()
    for epoch in range(initial_epoch, config["epochs"]):
        if epoch == sgd_from and args.sgd_epochs:
            # Last epochs: SGD with momentum, its own short warmup and a linear decay to zero.
            del optimizer, scheduler
            torch.cuda.empty_cache()
            optimizer = torch.optim.SGD(model.parameters(), lr=args.sgd_lr, momentum=args.sgd_momentum)
            sgd_steps = args.sgd_epochs * steps_per_epoch
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lambda step: (min(1.0, (step + 1) / warmup) if warmup else 1.0) * max(0.0, 1 - step / sgd_steps),
            )
            print(f"epoch {epoch + 1}: switched to SGD lr={args.sgd_lr} momentum={args.sgd_momentum}", flush=True)
        loss, batches = train_epoch(
            train_clips,
            train_predictions,
            processor,
            tokenizer,
            model,
            torch,
            optimizer,
            scheduler,
            config,
            epoch,
            smoke_test=False,
            scaler=scaler,
        )
        global_step += batches
        train_predictions = prediction_batches(
            train_clips,
            processor,
            model,
            torch,
            decode_batch,
            amp_dtype,
            config.get("language", "vi"),
        )
        write_predictions(
            args.output_dir / f"train_predictions_epoch_{epoch + 1:03d}.jsonl",
            train_clips,
            train_predictions,
        )
        record = print_metrics("train", epoch + 1, train_clips, train_predictions)
        record.update({"weighted_loss": loss, "global_step": global_step, "optimizer": type(optimizer).__name__, "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        append_jsonl(log_path, record)

        if validation_clips is not None:
            validation_predictions = prediction_batches(
                validation_clips,
                processor,
                model,
                torch,
                decode_batch,
                amp_dtype,
                config.get("language", "vi"),
            )
            val_record = print_metrics("validation", epoch + 1, validation_clips, validation_predictions)
            append_jsonl(log_path, val_record)

        checkpoint_dir = args.output_dir / f"checkpoint-epoch-{epoch + 1:03d}"
        save_checkpoint(
            checkpoint_dir,
            model,
            processor,
            optimizer,
            scheduler,
            epoch + 1,
            global_step,
            total_steps,
            config,
            train_clips,
            train_predictions,
            validation_clips,
            validation_predictions,
            scaler,
            torch,
            # The resume path rebuilds AdamW, so SGD-phase states are not saved.
            save_training_state=(args.training_state_policy == "all" or epoch + 1 == config["epochs"]) and epoch < sgd_from,
        )
        print(f"saved checkpoint: {checkpoint_dir}", flush=True)
        prune_checkpoints(args.output_dir, args.save_total_limit)

    print(f"training complete in {time.monotonic() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()

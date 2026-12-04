"""N-best MWER continuation of a CE Whisper checkpoint, one utterance per update."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

from src.asr import SAMPLE_RATE, edit_counts, normalize_words, read_wav
from train import (append_jsonl, find_validation_dir, load_clips,
                   load_training_components, prediction_batches, print_metrics)


def word_errors(reference: str, hypothesis: str) -> int:
    return sum(edit_counts(normalize_words(reference), normalize_words(hypothesis)))


def risk_coefficients(scores, errors, temperature=1.0):
    """Exact d(expected word errors)/d(sequence log probability), detached."""
    import torch
    posterior = torch.softmax(scores.detach().float() / temperature, dim=0)
    expected = (posterior * errors).sum()
    return posterior * (errors - expected) / temperature, expected


def sequence_score(model, features, ids, prefix_length):
    """Sum token log probabilities, including EOS, excluding forced language prefix."""
    import torch
    target = torch.tensor([ids], device=features.device, dtype=torch.long)
    decoder = torch.cat((target.new_full((1, 1), model.config.decoder_start_token_id), target[:, :-1]), dim=1)
    logits = model(input_features=features, decoder_input_ids=decoder, use_cache=False).logits
    scores = logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    scores = scores[:, prefix_length:]
    if scores.numel() == 0:
        raise ValueError("No lexical or EOS tokens to score")
    return scores.sum(), -scores.mean()


def unique_hypotheses(sequences, start_token, eos_token):
    result = []
    seen = set()
    for seq in sequences:
        ids = seq.tolist()
        if ids and ids[0] == start_token:
            ids = ids[1:]
        # Discard capped beams: a missing EOS is an incomplete sequence probability.
        if eos_token not in ids:
            continue
        ids = ids[:ids.index(eos_token) + 1]
        key = tuple(ids)
        if key not in seen:
            seen.add(key)
            result.append(ids)
    return result


def generate_candidates(model, features, prefix_tokens, nbest, max_new_tokens):
    """Keep raw beam sequences, including the forced prefix and generated EOS."""
    import copy
    import torch
    from transformers.generation import GenerationMixin

    config = copy.deepcopy(model.generation_config)
    config.forced_decoder_ids = None
    prefix = torch.tensor([prefix_tokens], device=features.device, dtype=torch.long)
    # Whisper.generate postprocesses segments and can strip EOS/prefix tokens.
    # MWER must score the original complete sequences, not display transcripts.
    return GenerationMixin.generate(
        model, input_features=features, decoder_input_ids=prefix,
        generation_config=config, num_beams=nbest, num_return_sequences=nbest,
        do_sample=False, length_penalty=0.0, max_new_tokens=max_new_tokens,
        return_dict_in_generate=False, use_cache=True,
    )


def add_augment_args(parser):
    """Fixed per-clip input perturbation, so a checkpoint that memorised train still makes errors to learn from."""
    parser.add_argument("--augment", action="store_true",
                        help="Perturb each train clip once per epoch (speed + SpecAugment-style masks); the same "
                             "perturbed input is used for N-best generation, rescoring and the CE term")
    parser.add_argument("--aug-speeds", type=float, nargs="+", default=[0.9, 1.0, 1.1])
    parser.add_argument("--aug-time-prob", type=float, default=0.05, help="Share of valid frames masked (as in D's training)")
    parser.add_argument("--aug-time-len", type=int, default=10)
    parser.add_argument("--aug-time-min", type=int, default=2)
    parser.add_argument("--aug-freq-prob", type=float, default=0.05)
    parser.add_argument("--aug-freq-len", type=int, default=10)


def clip_features(processor, audio, args, rng=None):
    """Log-mel input (1, 80, 3000) on CPU; perturbed when args.augment and an rng are given."""
    if not (getattr(args, "augment", False) and rng is not None):
        return processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    speed = rng.choice(args.aug_speeds)
    if speed != 1.0:
        size = max(1, int(round(len(audio) / speed)))
        audio = np.interp(np.linspace(0, len(audio) - 1, size), np.arange(len(audio)), audio).astype(np.float32)
    features = processor.feature_extractor(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_features
    bins, frames = features.shape[1], min(features.shape[2], -(-len(audio) // 160))
    spans = max(args.aug_time_min, int(args.aug_time_prob * frames / args.aug_time_len + rng.random()))
    for _ in range(spans):
        start = rng.randrange(max(1, frames - args.aug_time_len))
        features[:, :, start:start + args.aug_time_len] = 0.0
    for _ in range(int(args.aug_freq_prob * bins / args.aug_freq_len + rng.random())):
        start = rng.randrange(max(1, bins - args.aug_freq_len))
        features[:, start:start + args.aug_freq_len, :] = 0.0
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validation-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--nbest", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--ce-weight", type=float, default=0.1)
    parser.add_argument("--mwer-weight", type=float, default=1.0,
                        help="Scale of the N-best expected-error term; 0 = CE-only control run with the same LR and steps")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="fp16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-audios", type=int)
    parser.add_argument("--smoke-test", action="store_true")
    add_augment_args(parser)
    args = parser.parse_args()
    if (args.epochs < 1 or args.nbest < 2 or args.learning_rate <= 0 or
            args.ce_weight <= 0 or args.mwer_weight < 0 or args.temperature <= 0 or args.max_new_tokens < 2 or
            (args.max_audios is not None and args.max_audios < 1)):
        parser.error("Use positive parameters, nbest >= 2 and max-new-tokens >= 2")
    random.seed(args.seed)
    np.random.seed(args.seed)
    config = {"language": "vi"}
    torch, processor, tokenizer, model = load_training_components(args.checkpoint, config)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    # The two passes must use identical probabilities. Disable all Whisper dropout.
    for module in model.modules():
        for name in ("dropout", "attention_dropout", "activation_dropout", "layerdrop"):
            if isinstance(getattr(module, name, None), float):
                setattr(module, name, 0.0)
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    # SpecAugment-trained checkpoints (config D) keep apply_spec_augment=True: in train mode the encoder
    # would mask the input at random on every forward, so rescoring would not match the N-best posterior.
    model.config.apply_spec_augment = False
    dtype = torch.bfloat16 if args.precision == "bf16" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=256.0)
    # Do not inherit CE optimizer moments or its scheduler into the MWER stage.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    train = load_clips(args.data_dir, "train", args.max_audios)
    val_dir = find_validation_dir(args.data_dir, args.validation_dir)
    if val_dir is None:
        raise ValueError("MWER requires a held-out labeled dev split")
    dev = load_clips(val_dir, "dev", args.max_audios)
    if {c.audio.resolve() for c in train} & {c.audio.resolve() for c in dev}:
        raise ValueError("Train/dev audio overlap")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    initial, step, best = 0, 0, float("inf")
    best_record = None
    state_file = args.checkpoint / "mwer_state.pt"
    signature = {k: str(v) for k, v in vars(args).items() if k not in ("checkpoint", "output_dir", "smoke_test")}
    if state_file.is_file():
        state = torch.load(state_file, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Resume must keep MWER arguments and data paths unchanged")
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        initial, step, best = state["epoch"], state["step"], state["best_wer"]
        best_record = state["best_record"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    log = args.output_dir / "metrics.jsonl"
    (args.output_dir / "run_info.json").write_text(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, indent=2), encoding="utf-8")

    def evaluate(epoch):
        predictions = prediction_batches(dev, processor, model, torch, 1, dtype, "vi")
        metrics = print_metrics("validation", epoch, dev, predictions)
        append_jsonl(log, metrics)
        return metrics["wer"]

    if initial == 0:
        best = evaluate("ce-baseline")
        best_record = {"wer": best, "checkpoint": str(args.checkpoint.resolve()), "stage": "ce"}
    (args.output_dir / "best.json").write_text(json.dumps(best_record), encoding="utf-8")
    prefix_length = len(tokenizer.prefix_tokens) - 1
    start, eos = model.config.decoder_start_token_id, tokenizer.eos_token_id
    for epoch in range(initial, args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        for index in order:
            clip = train[index]
            # Deterministic per (seed, epoch, clip): an epoch resume perturbs the same way.
            rng = random.Random(f"{args.seed}-{epoch}-{index}")
            features = clip_features(processor, read_wav(clip.audio), args, rng).cuda()
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                generated = generate_candidates(model, features, tokenizer.prefix_tokens, args.nbest, args.max_new_tokens)
                hypotheses = unique_hypotheses(generated, start, eos)
                values = [sequence_score(model, features, h, prefix_length)[0] for h in hypotheses]
            errors = torch.tensor([word_errors(clip.text, tokenizer.decode(h, skip_special_tokens=True)) for h in hypotheses], dtype=torch.float32, device="cuda")
            coefficients, risk = risk_coefficients(torch.stack(values), errors, args.temperature) if values else ([], errors.new_tensor(0.0))
            for attempt in range(10):
                optimizer.zero_grad(set_to_none=True)
                model.train()
                # Recompute/backpropagate one hypothesis at a time: no N-best graphs held together.
                for hypothesis, coefficient in zip(hypotheses, coefficients):
                    if not args.mwer_weight:
                        break
                    with torch.autocast("cuda", dtype=dtype):
                        score, _ = sequence_score(model, features, hypothesis, prefix_length)
                        loss = args.mwer_weight * coefficient * score
                    scaler.scale(loss).backward()
                reference = tokenizer(clip.text).input_ids
                if reference[0] == start:
                    reference = reference[1:]
                with torch.autocast("cuda", dtype=dtype):
                    _, ce = sequence_score(model, features, reference, prefix_length)
                scaler.scale(args.ce_weight * ce).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updated = scaler.get_scale() >= old_scale
                if updated:
                    break
                print(f'FP16 overflow: retry={attempt+1} scale={scaler.get_scale()}', flush=True)
            if not updated:
                raise RuntimeError('No finite optimizer update after 10 loss-scale retries')
            step += int(updated)
            print(f"epoch={epoch+1} step={step} nbest={len(hypotheses)} expected_errors={float(risk):.4f} ce={float(ce.detach()):.4f} updated={updated}", flush=True)
            if args.smoke_test:
                if not updated or len(hypotheses) < 2:
                    raise RuntimeError("Smoke requires a finite update and at least two complete hypotheses")
                print("MWER smoke test passed", flush=True)
                return
        wer = evaluate(epoch + 1)
        path = args.output_dir / f"checkpoint-mwer-{epoch+1:03d}"
        model.config.use_cache = True
        model.save_pretrained(path)
        processor.save_pretrained(path)
        tokenizer.save_pretrained(path)
        model.config.use_cache = False
        if wer < best:
            best = wer
            best_record = {"wer": best, "checkpoint": str(path.resolve()), "stage": "mwer"}
            (args.output_dir / "best.json").write_text(json.dumps(best_record), encoding="utf-8")
        torch.save({"epoch": epoch+1, "step": step, "best_wer": best, "best_record": best_record, "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "signature": signature, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}, path / "mwer_state.pt")
        print(f"Saved {path}; best dev WER={best:.4%}", flush=True)


if __name__ == "__main__":
    main()

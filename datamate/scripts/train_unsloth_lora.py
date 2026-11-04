#!/usr/bin/env python3
"""bf16 LoRA SFT of Qwen3.5-4B with Unsloth on the harvested agent turns.

Data: outputs/sft_data/sft_{train,val}.jsonl from scripts/harvest_verified_sft.py, one example =
{"messages": [system, user, (assistant, user)..., assistant(target JSON)]}.

Each example is rendered with the student chat template with thinking OFF, the same string
LocalLLMEngine builds at inference (`src.prompt_budget.chat_template_kwargs`):
    prompt     = template(messages[:-1], add_generation_prompt=True)   -> labels -100
    completion = target JSON + "<|im_end|>"                           -> trained
so the loss covers only the answer the model must generate.

bf16 LoRA, not QLoRA: Unsloth advises against 4-bit training for Qwen3.5 (large quantisation
error), and the 4B fits a 16 GB card in bf16 (~10 GB at short context; long prompts add activations).

    python scripts/train_unsloth_lora.py --dry-run          # tokenise + length stats, no GPU
    python scripts/train_unsloth_lora.py                    # train -> models/datamate-qwen35-4b-lora
    python scripts/train_unsloth_lora.py --merge            # + merged bf16 model for vLLM
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

IM_END = "<|im_end|>"


def load_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]


def tokenize_rows(rows, tok, chat_kwargs, max_len: int):
    out, too_long = [], 0
    for r in rows:
        msgs = r["messages"]
        assert msgs[-1]["role"] == "assistant", "last message must be the assistant target"
        prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, **chat_kwargs)
        completion = msgs[-1]["content"] + IM_END
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        c_ids = tok(completion, add_special_tokens=False)["input_ids"]
        if len(p_ids) + len(c_ids) > max_len:
            too_long += 1  # never truncate: a cut prompt/target teaches the wrong thing
            continue
        out.append({"input_ids": p_ids + c_ids, "labels": [-100] * len(p_ids) + c_ids})
    return out, too_long


def check_template(tok, chat_kwargs) -> None:
    """prompt + completion must reproduce the full rendered conversation (fails loudly otherwise)."""
    m = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": '{"a": 1}'}]
    full = tok.apply_chat_template(m, tokenize=False, **chat_kwargs)
    prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True, **chat_kwargs)
    if not (full.startswith(prompt) and full[len(prompt):].startswith('{"a": 1}' + IM_END)):
        raise SystemExit(f"chat template split mismatch:\nprompt={prompt[-80:]!r}\nfull={full[-80:]!r}")


def stats(name: str, data) -> None:
    if not data:
        print(f"[SFT] {name}: 0 examples")
        return
    lens = sorted(len(d["input_ids"]) for d in data)
    tgt = sorted(sum(1 for x in d["labels"] if x != -100) for d in data)
    print(f"[SFT] {name}: {len(data)} examples | seq len p50={lens[len(lens)//2]} p95={lens[int(len(lens)*.95)]} "
          f"max={lens[-1]} | target tokens p50={tgt[len(tgt)//2]} max={tgt[-1]} | total tokens={sum(lens):,}")


class Collator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, feats):
        import torch

        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(feats), n), -100, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            k = len(f["input_ids"])
            ids[i, :k] = torch.tensor(f["input_ids"])
            lab[i, :k] = torch.tensor(f["labels"])
            att[i, :k] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def main() -> None:
    ap = argparse.ArgumentParser(description="Unsloth bf16 LoRA SFT for the DataMate student model")
    ap.add_argument("--base-model", type=Path, default=ROOT / "models" / "Qwen3.5-4B")
    ap.add_argument("--train-data", type=Path, default=ROOT / "outputs" / "sft_data" / "sft_train.jsonl")
    ap.add_argument("--val-data", type=Path, default=ROOT / "outputs" / "sft_data" / "sft_val.jsonl")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "models" / "datamate-qwen35-4b-lora")
    ap.add_argument("--max-seq-length", type=int, default=16384, help="lower to 12288 if the GPU runs out of memory")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", action="store_true", help="also save a merged bf16 model (<output-dir>-merged) for vLLM")
    ap.add_argument("--dry-run", action="store_true", help="tokenise and print stats only (no GPU)")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (smoke test)")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N train/val examples (smoke test)")
    args = ap.parse_args()

    from src.prompt_budget import chat_template_kwargs

    train_rows, val_rows = load_rows(args.train_data), load_rows(args.val_data)
    if args.limit:
        train_rows, val_rows = train_rows[: args.limit], val_rows[: max(1, args.limit // 4)]
    if not train_rows:
        raise SystemExit(f"no training data at {args.train_data}; run scripts/run_distill_sft_data.sh first")

    if args.dry_run:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.base_model))
    else:
        import torch
        from unsloth import FastModel

        model, processor = FastModel.from_pretrained(
            model_name=str(args.base_model),
            max_seq_length=args.max_seq_length,
            dtype=torch.bfloat16,
            load_in_4bit=False,
            load_in_16bit=True,
            full_finetuning=False,
            text_only=True,          # the agent never sends images; skip the vision tower
            random_state=args.seed,
        )
        tok = getattr(processor, "tokenizer", processor)

    chat_kwargs = chat_template_kwargs(tok)
    check_template(tok, chat_kwargs)
    train, n_long = tokenize_rows(train_rows, tok, chat_kwargs, args.max_seq_length)
    val, n_long_val = tokenize_rows(val_rows, tok, chat_kwargs, args.max_seq_length)
    print(f"[SFT] chat kwargs={chat_kwargs} | dropped (> {args.max_seq_length} tokens): train={n_long} val={n_long_val}")
    stats("train", train)
    stats("val", val)
    steps = math.ceil(len(train) / (args.batch_size * args.grad_accum) * args.epochs)
    if args.max_steps > 0:
        steps = min(steps, args.max_steps)
    print(f"[SFT] optimizer steps ≈ {steps}")
    if args.dry_run:
        return

    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    from unsloth import FastModel

    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # offloaded checkpointing: long prompts on 16 GB
        random_state=args.seed,
    )
    model.print_trainable_parameters()

    random.Random(args.seed).shuffle(train)
    targs = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # transformers 5.x: a float in [0, 1) is a ratio of total steps (warmup_ratio was removed)
        weight_decay=0.0,
        optim="adamw_8bit",
        bf16=True,
        logging_steps=5,
        eval_strategy="steps" if val else "no",
        eval_steps=max(10, steps // 8),
        save_strategy="steps",
        save_steps=max(10, steps // 4),
        save_total_limit=3,
        seed=args.seed,
        report_to="none",
        remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=Dataset.from_list(train),
        eval_dataset=Dataset.from_list(val) if val else None,
        data_collator=Collator(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id),
    )
    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    print(f"[SFT] peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.output_dir))
    tok.save_pretrained(str(args.output_dir))
    print(f"[SFT] LoRA adapter -> {args.output_dir}")
    if args.merge:
        merged = Path(str(args.output_dir) + "-merged")
        model.save_pretrained_merged(str(merged), processor, save_method="merged_16bit")
        print(f"[SFT] merged bf16 model -> {merged}")


if __name__ == "__main__":
    main()

"""PEFT LoRA/QLoRA training for verified DataMate code-agent examples."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def read_sft_records(path: Path, tokenizer: Any, max_length: int) -> list[dict[str, Any]]:
    from src.agent_contract import AgentAction

    records = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                messages = obj.get("messages")
                if not isinstance(messages, list) or len(messages) < 2:
                    raise ValueError("messages must contain a prompt and an assistant response")
                if not all(isinstance(m, dict) and isinstance(m.get("content"), str)
                           and m.get("role") in {"system", "user", "assistant", "tool"}
                           for m in messages):
                    raise ValueError("invalid message role or text content")
                if (obj.get("tool_mode") != "code_agent" or messages[0]["role"] != "system"
                        or "solver.py" not in messages[0]["content"]
                        or messages[-1]["role"] != "assistant"
                        or not any(m["role"] == "user" for m in messages[:-1])):
                    raise ValueError("record does not match code-agent prompts; regenerate legacy data")
                AgentAction.model_validate_json(messages[-1]["content"])
                prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
                full = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
                if not full.startswith(prompt):
                    raise ValueError("chat template does not preserve the prompt prefix")
                completion = full[len(prompt):]
                if not completion.strip():
                    raise ValueError("empty assistant completion")
                input_ids = tokenizer(full, add_special_tokens=False)["input_ids"]
                prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
                if input_ids[:len(prompt_ids)] != prompt_ids or len(input_ids) <= len(prompt_ids):
                    raise ValueError("tokenizer does not preserve the prompt/completion boundary")
                length = len(input_ids)
                if length > max_length:
                    raise ValueError(f"{length} tokens exceeds --max-seq-length={max_length}; increase limit or shorten example")
                # Pretokenize once so TRL cannot add BOS/EOS or change the boundary.
                records.append({
                    "prompt": prompt, "completion": completion, "input_ids": input_ids,
                    "completion_mask": [0] * len(prompt_ids) + [1] * (length - len(prompt_ids)),
                })
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
    if not records:
        raise ValueError(f"No training records in {path}")
    return records


def load_sft_dataset(path: Path, tokenizer: Any, max_length: int = 4096) -> Any:
    from datasets import Dataset
    return Dataset.from_list(read_sft_records(path, tokenizer, max_length))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    parser.add_argument("--train-data", type=Path, default=Path("outputs/sft_data/sft_train_verified.jsonl"))
    parser.add_argument("--eval-data", type=Path, help="Separate verified validation JSONL")
    parser.add_argument("--output-dir", type=Path, default=Path("models/datamate-qwen-7b-lora"))
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--max-seq-length", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=-1, help="Positive value overrides epochs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    for key in ("epochs", "max_seq_length", "lr", "lora_r", "lora_alpha", "batch_size", "gradient_accumulation_steps"):
        if getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive")
    if not 0 <= args.lora_dropout < 1:
        parser.error("--lora-dropout must be in [0, 1)")
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be -1 or positive")
    if args.resume_from_checkpoint and not args.resume_from_checkpoint.is_dir():
        parser.error("checkpoint directory does not exist")
    if any(tag in args.base_model.lower() for tag in ("awq", "gptq")):
        parser.error("Use original base weights: Qwen/Qwen2.5-Coder-7B-Instruct")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; install CUDA-enabled PyTorch before training")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    set_seed(args.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    config = AutoConfig.from_pretrained(args.base_model, trust_remote_code=False)
    if getattr(config, "quantization_config", None):
        raise ValueError("Use original weights, not a prequantized checkpoint")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=False)
    if not tokenizer.chat_template or tokenizer.eos_token is None:
        raise ValueError("Tokenizer must provide a chat template and EOS token")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    dataset = load_sft_dataset(args.train_data, tokenizer, args.max_seq_length)
    eval_dataset = load_sft_dataset(args.eval_data, tokenizer, args.max_seq_length) if args.eval_data else None
    kwargs: dict[str, Any] = {"torch_dtype": dtype, "device_map": {"": local_rank}, "trust_remote_code": False}
    if args.load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **kwargs)
    model.config.use_cache = False
    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.print_trainable_parameters()
    training_args = SFTConfig(
        output_dir=str(args.output_dir), num_train_epochs=args.epochs, max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.gradient_accumulation_steps, learning_rate=args.lr,
        bf16=dtype == torch.bfloat16, fp16=dtype == torch.float16,
        logging_steps=10, save_strategy="epoch", save_total_limit=2,
        eval_strategy="epoch" if eval_dataset is not None else "no",
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_seq_length, completion_only_loss=True, packing=False,
        optim="adamw_torch", lr_scheduler_type="cosine", warmup_ratio=0.03,
        report_to="none", seed=args.seed, ddp_find_unused_parameters=False,
    )
    trainer = SFTTrainer(model=model, processing_class=tokenizer, train_dataset=dataset,
                         eval_dataset=eval_dataset, args=training_args)
    print(f"[SFT] Training on {len(dataset)} examples; 4-bit={args.load_in_4bit}")
    result = trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if args.resume_from_checkpoint else None)
    trainer.save_model(str(args.output_dir))
    trainer.save_state()
    trainer.log_metrics("train", result.metrics)
    trainer.save_metrics("train", result.metrics)
    if eval_dataset is not None:
        trainer.save_metrics("eval", trainer.evaluate())
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(args.output_dir))
        (args.output_dir / "training_config.json").write_text(
            json.dumps(vars(args), default=str, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
    print(f"[SFT] Saved PEFT adapter to {args.output_dir}")


if __name__ == "__main__":
    main()

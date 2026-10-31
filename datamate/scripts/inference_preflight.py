"""Preflight and dispatch for the Linux SSH scripts. Run from datamate/."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def configuration(path: Path) -> tuple[dict, Path]:
    import yaml

    if not path.is_file():
        raise ValueError(f"Config missing: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    model = os.environ.get("DATAMATE_MODEL_PATH") or cfg.get("model_path")
    if not model:
        raise ValueError("Set model_path in config or DATAMATE_MODEL_PATH.")
    return cfg, Path(model).expanduser().resolve()


def check_environment() -> None:
    import torch
    import vllm
    import duckdb
    import openpyxl
    import pandas
    import pydantic
    import rapidfuzz
    import sqlglot
    import yaml

    print(f"Python: {sys.executable}\nTorch: {torch.__version__}, CUDA: {torch.version.cuda}\nvLLM: {vllm.__version__}")
    print(
        f"CUDA_DEVICE_ORDER: {os.environ.get('CUDA_DEVICE_ORDER', '(default)')}\n"
        f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')}\n"
        f"VLLM_USE_V2_MODEL_RUNNER: {os.environ.get('VLLM_USE_V2_MODEL_RUNNER', '(auto)')}"
    )
    if not torch.cuda.is_available():
        raise ValueError("No CUDA GPU visible. Check allocation, nvidia-smi and CUDA_VISIBLE_DEVICES.")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GiB, capability {props.major}.{props.minor}")
        # Actually launch a CUDA kernel: availability alone misses incompatible wheels.
        value = (torch.ones(1, device=f"cuda:{i}") + 1).item()
        if value != 2:
            raise ValueError(f"CUDA computation failed on GPU {i}")


def check_model(cfg: dict, model: Path) -> None:
    if int(cfg.get("declared_params", 14_770_000_000)) > 15_000_000_000:
        raise ValueError("declared_params exceeds 15B.")
    if not (model / "config.json").is_file():
        raise ValueError(f"Model config missing: {model}/config.json. Run setup without --skip-download.")
    indexes = list(model.glob("*.index.json"))
    for index in indexes:
        weights = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
        missing = [name for name in set(weights.values()) if not (model / name).is_file()]
        if missing:
            raise ValueError(f"Incomplete model download: {missing}")
    if not list(model.glob("*.safetensors")) and not list(model.glob("pytorch_model*.bin")):
        raise ValueError(f"Model weights missing: {model}")
    if not (model / "tokenizer.json").is_file() and not (model / "tokenizer.model").is_file():
        raise ValueError(f"Tokenizer missing: {model}")
    os.environ["DATAMATE_MODEL_PATH"] = str(model)
    lora = os.environ.get("DATAMATE_LORA_PATH") or cfg.get("lora_path")
    print(f"Model: {model}")
    if lora and Path(lora).exists():
        print(f"LoRA: {Path(lora).resolve()}")
    elif os.environ.get("DATAMATE_LORA_PATH"):
        raise ValueError(f"Explicit LoRA path does not exist: {lora}")
    else:
        print("LoRA: no local adapter found; using base model")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["env", "download", "check", "eval", "predict", "list_query"])
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.yaml"))
    parser.add_argument("--train-dir", type=Path, default=Path("../data/datamate/train"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/train_eval"))
    parser.add_argument("--data-dir", type=Path, default=Path("../data/datamate/public_test"))
    parser.add_argument("--result-dir", type=Path, default=Path("outputs/public_test"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--ids", type=Path, default=Path("List_distinct_query.txt"))
    args = parser.parse_args()
    if args.mode == "env":
        check_environment()
        return
    cfg, model = configuration(args.config)
    if args.mode == "download":
        from huggingface_hub import snapshot_download

        repo = os.environ.get("MODEL_REPO", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ")
        snapshot_download(repo_id=repo, local_dir=str(model))
        check_model(cfg, model)
        return
    check_environment()
    check_model(cfg, model)
    if args.mode == "check":
        print("Preflight OK. Use eval --limit 5 to test loading the model and inference.")
        return
    is_train = args.mode in ("eval", "list_query")
    data = args.train_dir if is_train else args.data_dir
    required = [data / "questions.jsonl", data / "rulebook.md", data / "data"]
    if is_train:
        required.append(data / "answers.jsonl")
    for path in required:
        if not path.exists():
            raise ValueError(f"Dataset file/directory missing: {path.resolve()}")
    if args.limit is not None and args.limit <= 0:
        raise ValueError("--limit must be greater than zero")
    if args.mode == "list_query":
        if args.limit is not None:
            raise ValueError("list_query does not support --limit; use a smaller --ids file.")
        # Validate IDs before spending GPU time; eval_hard otherwise skips unknown IDs.
        import re

        ids = set(re.findall(r"q_[0-9a-f]{12}", re.sub(r"\s+", "", args.ids.read_text(encoding="utf-8"))))
        known = {json.loads(line)["id"] for line in (data / "questions.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
        if not ids or ids - known:
            raise ValueError(f"ID list empty or contains unknown train IDs: {sorted(ids - known)[:10]}")
        print(f"Selected {len(ids)} question IDs from {args.ids}")
    output = args.output_dir if is_train else args.result_dir
    if (output / "submission.jsonl").exists():
        raise ValueError(f"Output already exists: {output}/submission.jsonl. Choose a new output directory.")
    command = [sys.executable]
    if args.mode == "list_query":
        command += ["scripts/eval_hard.py", "--mode", "llm", "--ids", str(args.ids),
                    "--train-dir", str(data), "--output-dir", str(output)]
    elif args.mode == "eval":
        command += ["scripts/evaluate_train.py", "--train-dir", str(data), "--output-dir", str(output)]
    else:
        command += ["-m", "src.main", "--data-dir", str(data), "--result-dir", str(output)]
    command += ["--config", str(args.config)]
    if args.limit is not None:
        command += ["--limit", str(args.limit)]
    print(f"Output: {output.resolve()}", flush=True)
    subprocess.run(command, check=True)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, ImportError) as exc:
        raise SystemExit(f"Preflight failed: {exc}") from exc

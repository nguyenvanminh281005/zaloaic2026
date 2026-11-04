"""Preflight and dispatch for the Linux SSH scripts. Run from datamate/."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import tempfile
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


def check_environment(tool_mode: str = "data_agent") -> None:
    import torch
    import vllm
    import duckdb
    import openpyxl
    import pandas
    import pydantic
    import rapidfuzz
    import sqlglot
    import yaml

    if tool_mode == "code_agent":
        bwrap = shutil.which("bwrap")
        if not bwrap:
            raise ValueError(
                "Secure solver.py execution requires bubblewrap (bwrap). Ask the server administrator to install it."
            )
        sandbox_check = subprocess.run(
            [bwrap, "--unshare-all", "--ro-bind", "/", "/", "/bin/true"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if sandbox_check.returncode:
            raise ValueError(
                "bubblewrap is installed but its namespaces are unavailable: "
                + (sandbox_check.stderr.strip() or f"exit status {sandbox_check.returncode}")
            )
        if not Path("/var/tmp").is_dir():
            raise ValueError("Secure solver.py execution requires a writable /var/tmp.")
        with tempfile.TemporaryDirectory(prefix="datamate-sandbox-check-", dir="/var/tmp") as workspace_dir:
            workspace = Path(workspace_dir)
            output_dir = workspace / "output"
            output_dir.mkdir()
            if not (Path("/home").is_dir() and Path("/root").is_dir() and Path("/run").is_dir()):
                raise ValueError("Secure solver.py execution requires /home, /root and /run mount points.")
            if Path("/data").exists() and not Path("/data").is_dir():
                raise ValueError("/data exists but is not a directory; cannot mask it in the solver sandbox.")
            if Path("/data").is_dir():
                workspace_data = Path("/data")
            else:
                workspace_data = None
            sandbox_args = [
                bwrap,
                "--unshare-all",
                "--die-with-parent",
                "--new-session",
                "--ro-bind",
                "/",
                "/",
                "--ro-bind",
                str(workspace),
                "/tmp",
                "--bind",
                str(output_dir),
                "/tmp/output",
            ]
            if workspace_data is not None:
                sandbox_args.extend(["--tmpfs", "/data", "--remount-ro", "/data"])
            for path in ("/home", "/root", "/run", "/var/tmp"):
                sandbox_args.extend(["--tmpfs", path, "--remount-ro", path])
            sandbox_args.extend(
                [
                    "--proc",
                    "/proc",
                    "--dev",
                    "/dev",
                    "--remount-ro",
                    "/dev",
                    "--clearenv",
                    "--setenv",
                    "PATH",
                    "/usr/bin:/bin",
                    "/bin/sh",
                    "-c",
                    "touch /tmp/output/probe && if touch /tmp/probe 2>/dev/null; then exit 8; fi "
                    "&& if [ -d /data ] && [ -n \"$(find /data -mindepth 1 -print -quit)\" ]; then exit 9; fi",
                ]
            )
            sandbox_probe = subprocess.run(
                sandbox_args,
                capture_output=True,
                text=True,
                timeout=10,
            )
            if sandbox_probe.returncode or not (output_dir / "probe").is_file():
                raise ValueError(
                    "bubblewrap could not enforce the required writable-output-only sandbox: "
                    + (sandbox_probe.stderr.strip() or f"exit status {sandbox_probe.returncode}")
                )
    print(f"Python: {sys.executable}\nTorch: {torch.__version__}, CUDA: {torch.version.cuda}\nvLLM: {vllm.__version__}")
    print(f"Torch path: {torch.__file__}\nvLLM path: {vllm.__file__}")
    print(
        f"CUDA_DEVICE_ORDER: {os.environ.get('CUDA_DEVICE_ORDER', '(default)')}\n"
        f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '(all)')}\n"
        f"VLLM_USE_V2_MODEL_RUNNER: {os.environ.get('VLLM_USE_V2_MODEL_RUNNER', '(auto)')}"
    )
    if not torch.cuda.is_available():
        raise ValueError("No CUDA GPU visible. Check allocation, nvidia-smi and CUDA_VISIBLE_DEVICES.")
    # Torch arithmetic alone can pass while vLLM's compiled CUDA runtime fails.
    from vllm.platforms import current_platform

    current_platform.import_kernels()
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name}, {props.total_memory / 1024**3:.1f} GiB, capability {props.major}.{props.minor}")
        # Actually launch a CUDA kernel: availability alone misses incompatible wheels.
        value = (torch.ones(1, device=f"cuda:{i}") + 1).item()
        if value != 2:
            raise ValueError(f"CUDA computation failed on GPU {i}")
        try:
            x = torch.ones((2, 16), device=f"cuda:{i}", dtype=torch.float16)
            out = torch.empty((2, 8), device=x.device, dtype=x.dtype)
            torch.ops._C.silu_and_mul(out, x)
            torch.cuda.synchronize(i)
            expected = torch.nn.functional.silu(x[:, :8]) * x[:, 8:]
            if not torch.allclose(out, expected, rtol=1e-3, atol=1e-3):
                raise ValueError("silu_and_mul returned incorrect values")
        except Exception as exc:
            raise ValueError(
                f"vLLM CUDA kernel failed on GPU {i}: {exc}. "
                "Check nvidia-smi, the vLLM/Torch CUDA builds and LD_LIBRARY_PATH. "
                "For the project CUDA 12.8 stack, create a separate environment: "
                "CUDA_VISIBLE_DEVICES=2 DATAMATE_VENV=.venv-data-agent-cu128 "
                "bash scripts/setup_data_agent_server.sh --stack cu128. "
                "A successful torch operation alone does not verify the vLLM kernel."
            ) from exc
        free, total = torch.cuda.mem_get_info(i)
        print(f"  vLLM silu_and_mul OK; free {free / 1024**3:.2f}/{total / 1024**3:.2f} GiB")
    if tool_mode == "code_agent":
        check_code_sandbox()


def check_code_sandbox() -> None:
    from src.code_sandbox import LIMITS_BOOTSTRAP, SYSCALL_FILTER, sandbox_command

    # Check real namespaces/seccomp before spending time loading LLM weights.
    with tempfile.TemporaryDirectory(prefix="dm-preflight-") as directory:
        workspace = Path(directory)
        (workspace / "output").mkdir()
        try:
            command = sandbox_command(workspace, LIMITS_BOOTSTRAP + SYSCALL_FILTER + '\nprint("SANDBOX_OK")',
                                      5, (), 64 * 1024 * 1024)
            checked = subprocess.run(command, capture_output=True, text=True, timeout=10)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            raise ValueError(f"Python sandbox unavailable: {exc}. Install bubblewrap/libseccomp2 and enable user namespaces.") from exc
        if checked.returncode or "SANDBOX_OK" not in checked.stdout:
            raise ValueError(f"Python sandbox probe failed: {checked.stderr[-2000:]}. Check bubblewrap, libseccomp2 and namespace permissions.")
    print("Python sandbox: namespaces + seccomp OK (model not loaded)")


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
        import yaml
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) if args.config.is_file() else {}
        check_environment((cfg or {}).get("tool_mode", "data_agent"))
        return
    cfg, model = configuration(args.config)
    if args.mode == "download":
        if __package__:
            from .model_storage import download_snapshot
        else:
            from model_storage import download_snapshot

        repo = os.environ.get("MODEL_REPO", "Qwen/Qwen2.5-Coder-14B-Instruct-AWQ")
        download_snapshot(repo_id=repo, model_dir=model)
        check_model(cfg, model)
        return
    check_environment(cfg.get("tool_mode", "data_agent"))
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
    except (ValueError, ImportError, OSError) as exc:
        raise SystemExit(f"Preflight failed: {exc}") from exc

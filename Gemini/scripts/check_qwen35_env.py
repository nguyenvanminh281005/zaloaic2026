"""Print package versions BEFORE importing Unsloth; no model weights loaded."""
import importlib.metadata as metadata
import json
import sys


def main():
    versions = {}
    for name in ("unsloth", "unsloth_zoo", "trl", "transformers", "torch", "torchvision", "peft"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "NOT INSTALLED"
    print(json.dumps({"python": sys.version, "executable": sys.executable, "packages": versions}, indent=2), flush=True)
    try:
        from unsloth import FastLanguageModel
        import torch
        from transformers import AutoConfig
        config = AutoConfig.for_model("qwen3_5")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        print(f"OK: Unsloth import; model_type={config.model_type}; GPU={torch.cuda.get_device_name()}; CUDA={torch.version.cuda}")
    except Exception:
        print("Environment check failed. Run bash scripts/repair_qwen35_env.sh with this venv. No model weights were downloaded.", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()

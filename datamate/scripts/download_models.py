from __future__ import annotations

import argparse
import json
from pathlib import Path


MAX_PARAMS = 15_000_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and verify <=15B model weights for offline Docker build")
    parser.add_argument(
        "--repo-id",
        type=str,
        default="Qwen/Qwen2.5-Coder-14B-Instruct-AWQ",
        help="HuggingFace model repo ID (must be <=15B total parameters and released before 2026-10-01)",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=Path("models/Qwen2.5-Coder-14B-Instruct-AWQ"),
        help="Local directory to save model weights",
    )
    parser.add_argument(
        "--declared-params",
        type=int,
        default=14_770_000_000,
        help="Official unquantized parameter count of the model",
    )
    args = parser.parse_args()

    if args.declared_params > MAX_PARAMS:
        raise ValueError(f"Declared parameter count {args.declared_params:,} exceeds 15B competition limit!")

    from huggingface_hub import snapshot_download

    print(f"Downloading {args.repo_id} ({args.declared_params:,} params <= 15B) to {args.local_dir}...")
    args.local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(args.local_dir),
        local_dir_use_symlinks=False,
    )
    print(f"Successfully downloaded to {args.local_dir}")


if __name__ == "__main__":
    main()

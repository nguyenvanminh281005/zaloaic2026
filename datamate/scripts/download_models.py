from __future__ import annotations

import argparse
import json
import os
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
        default=Path(os.environ.get("DATAMATE_MODEL_PATH", "models/Qwen2.5-Coder-14B-Instruct-AWQ")),
        help="Local directory to save model weights",
    )
    parser.add_argument(
        "--declared-params",
        type=int,
        default=14_770_000_000,
        help="Official unquantized parameter count of the model",
    )
    parser.add_argument("--storage-only", action="store_true", help="Report model/cache/temp filesystems without importing Hub or downloading")
    parser.add_argument("--workers", type=int, default=None, help="Concurrent file downloads; default DATAMATE_DOWNLOAD_WORKERS or 1")
    args = parser.parse_args()

    if args.declared_params > MAX_PARAMS:
        raise ValueError(f"Declared parameter count {args.declared_params:,} exceeds 15B competition limit!")

    if __package__:
        from .model_storage import download_snapshot, storage_report
    else:
        from model_storage import download_snapshot, storage_report
    if args.storage_only:
        print(json.dumps(storage_report(args.local_dir), indent=2))
        return

    print(f"Downloading {args.repo_id} ({args.declared_params:,} params <= 15B) to {args.local_dir}...")
    download_snapshot(
        repo_id=args.repo_id,
        model_dir=args.local_dir, max_workers=args.workers,
    )
    print(f"Successfully downloaded to {args.local_dir}")


if __name__ == "__main__":
    main()

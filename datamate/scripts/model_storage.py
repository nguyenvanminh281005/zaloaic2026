"""Storage diagnostics and resumable Hub download; never deletes user files."""
from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import shutil
import tempfile


def storage_report(model_dir):
    home = Path(os.environ.get("HF_HOME") or Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "huggingface")
    paths = {"model": Path(model_dir), "hub_cache": Path(os.environ.get("HF_HUB_CACHE", str(home / "hub"))),
             "xet_cache": Path(os.environ.get("HF_XET_CACHE", str(home / "xet"))),
             "temporary": Path(os.environ.get("TMPDIR") or tempfile.gettempdir())}
    report = []
    for kind, target in paths.items():
        target = target.expanduser().resolve()
        existing = target
        while not existing.exists() and existing.parent != existing: existing = existing.parent
        entry = {"kind": kind, "path": str(target), "filesystem_probe": str(existing)}
        try:
            usage = shutil.disk_usage(existing)
            entry["free_bytes"] = usage.free
            entry["free_gib"] = round(usage.free / 1024**3, 2)
            if hasattr(os, "statvfs"):
                stat = os.statvfs(existing)
                entry["free_inodes"] = stat.f_favail if stat.f_files > 0 else None
        except OSError as exc: entry["diagnostic_error"] = str(exc)
        report.append(entry)
    return report


def no_space(exc):
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if getattr(exc, "errno", None) == errno.ENOSPC or "no space left on device" in str(exc).lower(): return True
        exc = exc.__cause__ or exc.__context__
    return False


def download_snapshot(repo_id, model_dir, *, max_workers=None):
    workers = int(max_workers if max_workers is not None else os.environ.get("DATAMATE_DOWNLOAD_WORKERS", "1"))
    if workers < 1: raise ValueError("DATAMATE_DOWNLOAD_WORKERS/--workers must be positive")
    report = storage_report(model_dir)
    print("Download storage: " + json.dumps(report), flush=True)
    try:
        if any(row.get("free_bytes") == 0 or row.get("free_inodes") == 0 for row in report):
            raise OSError(errno.ENOSPC, "No space left on device in model/cache/temp storage")
        model_dir = Path(model_dir).expanduser().resolve()
        model_dir.mkdir(parents=True, exist_ok=True)
        # Import after the caller has set HF_HOME/HF_XET_CACHE/etc in the shell.
        from huggingface_hub import snapshot_download
        return snapshot_download(repo_id=repo_id, local_dir=str(model_dir), max_workers=workers)
    except OSError as exc:
        if not no_space(exc): raise
        raise OSError(errno.ENOSPC,
            "Model download exhausted storage. Check df -h, df -i and user/project quota for model, Hub/Xet cache and TMPDIR. "
            "Set DATAMATE_MODEL_PATH, HF_HOME, HF_HUB_CACHE, HF_XET_CACHE and TMPDIR to writable storage with enough free space, "
            "then rerun download only (no CUDA reinstall). Existing model files and local .cache/huggingface metadata were preserved. "
            "HF_HUB_DISABLE_XET=1 is an optional transfer fallback; it does not create free space. Storage: "
            + json.dumps(storage_report(model_dir))) from exc

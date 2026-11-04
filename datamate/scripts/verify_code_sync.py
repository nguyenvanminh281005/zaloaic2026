"""Verify a server update was extracted into the correct DataMate directory.

Uses only the Python standard library; run before installing or collecting tests.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = root / "code-sync-manifest.json"
    if not manifest.is_file():
        raise SystemExit(f"Missing {manifest}; extract the complete server update into {root}.")
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    errors = []
    for name, digest in expected.items():
        path = root / name
        if not path.is_file():
            errors.append(f"MISSING: {name}")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f"DIFFERENT: {name}")
    for folder in ("src", "tests", "scripts"):
        if (root / folder / folder).is_dir():
            errors.append(f"NESTED DIRECTORY: {folder}/{folder}; restore the directory layout from the archive.")
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"OK: {len(expected)} files match the server update; root={root}")


if __name__ == "__main__":
    main()

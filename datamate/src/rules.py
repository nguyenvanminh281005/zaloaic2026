from __future__ import annotations

from pathlib import Path
from typing import Union


def load_rulebook_text(rulebook_path: Union[str, Path]) -> str:
    """Dynamically load the split's rulebook.md at runtime.
    Per Rule 4 and 03_data.md, public/private test splits ship their own rulebook.md
    with extra or modified rules, so we must always read the split's rulebook dynamically.
    """
    path = Path(rulebook_path)
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="replace").strip()

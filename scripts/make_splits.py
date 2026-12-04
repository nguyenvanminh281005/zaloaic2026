from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

from lifemate.data import CATEGORIES, DEFAULT_ROOT, category, load_samples

# Train-only apps (absent from public_test) held out to estimate how the agent copes with tools it has never seen.
UNSEEN_APPS = ("door_lock", "medication", "bike_rental", "library", "podcast_radio")


def uses_unseen_app(sample: dict) -> bool:
    return any(c["name"].split(".", 1)[0] in UNSEEN_APPS for c in sample["label"]["tool_calls"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Split train into train_fit / dev / unseen_apps id lists")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--out", type=Path, default=Path("splits"))
    parser.add_argument("--dev-size", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    samples = load_samples(args.root, "train")
    unseen = [s for s in samples if uses_unseen_app(s)]
    rest = [s for s in samples if not uses_unseen_app(s)]

    # dev keeps the category mix of the remaining train samples
    rng = random.Random(args.seed)
    by_cat = {cat: [s for s in rest if category(s) == cat] for cat in CATEGORIES}
    dev = []
    for cat, group in by_cat.items():
        k = round(args.dev_size * len(group) / len(rest))
        dev += rng.sample(group, k)
    dev_ids = {s["id"] for s in dev}
    train_fit = [s for s in rest if s["id"] not in dev_ids]

    args.out.mkdir(parents=True, exist_ok=True)
    for name, group in (("train_fit", train_fit), ("dev", dev), ("unseen_apps", unseen)):
        ids = sorted(s["id"] for s in group)
        (args.out / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")
        mix = Counter(category(s) for s in group)
        print(f"{name:<12} {len(ids):>5}  " + "  ".join(f"{c}={mix.get(c, 0)}" for c in CATEGORIES))


if __name__ == "__main__":
    main()

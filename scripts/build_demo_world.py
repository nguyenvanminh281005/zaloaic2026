"""Build the demo household (serve/world.json): context of one train sample + the richest train state of every demo app.

The base sample gives the user, the clock and the apps it has; every other app of DEMO_APPS takes its state from the train
sample whose environment holds the most data for it. Development-only: it reads <split>_environment/, which the agent never does.

  python scripts/build_demo_world.py --base train_0283 --out serve/world.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from lifemate.data import DEFAULT_ROOT, load_catalog, load_samples, split_dir
from lifemate.tools.sandbox import DEMO_APPS

OVERRIDES = {("ewallet", "balance"): 3_500_000}  # enough money that "chuyển 200 nghìn" works in the demo


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--base", default="train_0283")
    p.add_argument("--apps", nargs="+", default=list(DEMO_APPS))
    p.add_argument("--out", type=Path, default=Path("serve/world.json"))
    args = p.parse_args()

    env_dir = split_dir(args.root, "train") / "train_environment"
    samples = {s["id"]: s for s in load_samples(args.root, "train")}
    tools = {app["id"]: [t["name"] for t in app["tools"]] for app in load_catalog(args.root, "train")["apps"]}

    def state_of(sid: str) -> dict:
        with open(env_dir / sid / "state.json", encoding="utf-8") as f:
            return json.load(f)

    base = state_of(args.base)
    state = {app: base[app] for app in args.apps if app in base}
    for app in args.apps:
        if app in state:
            continue
        best, size = None, -1
        for sid, sample in samples.items():
            if app in sample["context"]["installed_apps"]:
                s = state_of(sid).get(app)
                n = len(json.dumps(s, ensure_ascii=False)) if s is not None else -1
                if n > size:
                    best, size = s, n
        state[app] = best if best is not None else {}
    for (app, key), value in OVERRIDES.items():
        if isinstance(state.get(app), dict):
            state[app][key] = value
    ctx = dict(samples[args.base]["context"])
    ctx["installed_apps"] = {app: {"tools": tools[app]} for app in args.apps}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"base": args.base, "context": ctx, "state": state}, f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}: {len(args.apps)} apps, user {ctx['user_profile'].get('name')}, clock {ctx['current_time']}")


if __name__ == "__main__":
    main()

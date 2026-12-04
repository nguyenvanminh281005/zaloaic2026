#!/usr/bin/env bash
# Local machine (Git Bash) <-> rented GPU box over ssh; the team repo is private, so code and data travel by tar instead of git clone.
# Needs a host alias in ~/.ssh/config (default `vast`).
#   bash experiments/legacy/sync_vast.sh push-data   # once per machine: ../data/lifemate (~1.1 GB)
#   bash experiments/legacy/sync_vast.sh push        # code: lifemate/ without .venv, outputs, models
#   bash experiments/legacy/sync_vast.sh pull        # remote lifemate/outputs -> local lifemate/outputs
set -euo pipefail
HOST=${VAST_HOST:-vast}
REMOTE=${VAST_DIR:-zaloaic2026}  # relative to the remote home
REPO=$(cd "$(dirname "$0")/../.." && pwd)  # legacy: still tars a lifemate/ folder

case "${1:-}" in
  push-data)
    tar -C "$REPO/data" -cf - lifemate | ssh "$HOST" "mkdir -p $REMOTE/data && tar -C $REMOTE/data -xf -"
    ;;
  push)
    tar -C "$REPO" --exclude=lifemate/.venv --exclude=lifemate/outputs --exclude=lifemate/models --exclude=__pycache__ --exclude=.pytest_cache \
      -cf - lifemate | ssh "$HOST" "mkdir -p $REMOTE && tar -C $REMOTE -xf -"
    ;;
  pull)
    mkdir -p "$REPO/lifemate/outputs"
    ssh "$HOST" "tar -C $REMOTE/lifemate -cf - outputs" | tar -C "$REPO/lifemate" -xf -
    ;;
  *)
    echo "usage: $0 push-data | push | pull" >&2
    exit 2
    ;;
esac
echo "$1 done ($HOST:$REMOTE)"

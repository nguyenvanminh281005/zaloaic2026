#!/usr/bin/env bash
# Container entry: find the mounted env's CUDA 13 runtime (vLLM wheel), build the demo household once, start the server.
# Extra arguments are added to serve/app.py's defaults (and win over them), e.g. `--replay serve/replay.json`.
set -euo pipefail
PY=${LIFEMATE_PY:-/opt/env/bin/python}
SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$SP/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}"
mkdir -p "$HOME" outputs/serve
[ -f serve/world.json ] || "$PY" scripts/build_demo_world.py --out serve/world.json
exec "$PY" serve/app.py --host 0.0.0.0 --port 3636 --idle-minutes "${IDLE_MINUTES:-15}" "$@"

#!/usr/bin/env bash
# LifeMate web demo in Docker (compose.yaml), http://127.0.0.1:3636 and the cloudflared hostname.
#   bash demo.sh on        start: free API model (Nemotron via OpenRouter) by default, the project's model on the GPU
#                          when a visitor picks it and the GPU has room (loads on demand, unloads after idle minutes)
#   bash demo.sh off       stop (the container stays, `on` starts it again)
#   bash demo.sh restart   restart, e.g. after editing Python code or to free the VRAM right away
#   bash demo.sh replay    start in replay mode: plays back recorded runs, no GPU at all
#   bash demo.sh api       API model only, the GPU is never touched (e.g. during a long training run)
#   bash demo.sh status    container, model and GPU state
#   bash demo.sh logs      follow the server log (Ctrl+C to quit)
#   bash demo.sh build     rebuild the image (after editing docker/Dockerfile) and start
set -euo pipefail
cd "$(dirname "$0")"

health() {
  local out
  if out=$(curl -s --max-time 5 http://127.0.0.1:3636/api/health); then
    python3 - "$out" <<'EOF'
import json, sys
d = json.loads(sys.argv[1])
m = d.get("models") or {}
g = m.get("gpu") or {}
print(f"server: {'ok' if d.get('ok') else 'GPU lost, restarting'} · mode: {d.get('mode')}")
if m:
    state = "loaded" if m.get("loaded") else "sleeping (VRAM freed)"
    print(f"model:  {state} · idle {m.get('idle_seconds')}s / unload after {m.get('unload_after', 0) / 60:.0f} min · loads: {m.get('loads')}")
if g.get("ok"):
    print(f"GPU:    {g['used_mb'] / 1024:.1f}/{g['total_mb'] / 1024:.0f} GB used (all processes) · util {g['util']}%")
EOF
  else
    echo "server: not answering on 127.0.0.1:3636"
  fi
}

case "${1:-status}" in
  on)      LIFEMATE_ARGS= docker compose up -d && echo "http://127.0.0.1:3636" ;;
  off)     docker compose stop ;;
  restart) docker compose restart ;;
  api)     grep -q '^OPEN_ROUTER_API_KEY=.' .env 2>/dev/null || { echo "OPEN_ROUTER_API_KEY missing in .env"; exit 1; }
           LIFEMATE_ARGS="--llm api=configs/api-nemotron-super-free.json" docker compose up -d ;;
  replay)  [ -f serve/replay.json ] || { echo "serve/replay.json missing: record it first (docs/DEMO.md)"; exit 1; }
           LIFEMATE_ARGS="--replay serve/replay.json" docker compose up -d ;;
  build)   LIFEMATE_ARGS= docker compose up -d --build ;;
  status)  docker compose ps; echo; health ;;
  logs)    docker compose logs -f --tail 50 ;;
  *)       sed -n '2,11p' "$0"; exit 1 ;;
esac

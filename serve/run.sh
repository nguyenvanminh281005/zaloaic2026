#!/usr/bin/env bash
# LifeMate demo server, kept alive: restarted 10 s after any exit.
#   bash serve/run.sh start [app.py args]   # e.g. --llm local=configs/qwen3.5-4b-sft-demo.json api=configs/api-gpt-4.1-mini.json
#   bash serve/run.sh start --replay serve/replay.json   # no model, no GPU: plays back runs recorded by serve/record.py
#   bash serve/run.sh stop | status | log
# Env: PY (python of the env with torch + vllm), PORT (default 3636). Logs: outputs/serve/server.log
set -u
cd "$(dirname "$0")/.."
PY=${PY:-/mnt/data/Application/miniconda3/envs/aime/bin/python}
PORT=${PORT:-3636}
DIR=outputs/serve
PIDFILE=$DIR/run.pid
mkdir -p "$DIR"

running() { [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; }
tree() { local p; for p in $(ps -o pid= --ppid "$1"); do tree "$p"; done; echo "$1"; }  # a pid and all its descendants (vLLM's EngineCore leaves the group)

case "${1:-start}" in
  start)
    shift || true
    if running; then echo "already running (pid $(cat "$PIDFILE")), see: bash serve/run.sh log"; exit 0; fi
    [ -f serve/world.json ] || PYTHONPATH=. "$PY" scripts/build_demo_world.py --out serve/world.json
    SP=$("$PY" -c "import site; print(site.getsitepackages()[0])")
    # vLLM wheel is built for CUDA 13 (runtime ships in the env); FlashInfer's sampler needs a JIT build, greedy decoding does not.
    export LD_LIBRARY_PATH="$SP/nvidia/cu13/lib:${LD_LIBRARY_PATH:-}" VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH=. PYTHONUTF8=1
    ARGS=("$@")
    setsid bash -c '
      trap "kill \$child 2>/dev/null; exit 0" TERM INT
      while true; do
        "$0" serve/app.py --port "$1" "${@:2}" >> "'"$DIR"'/server.log" 2>&1 & child=$!
        wait $child
        echo "$(date "+%F %T") server exited ($?), restarting in 10 s" >> "'"$DIR"'/server.log"
        sleep 10
      done' "$PY" "$PORT" "${ARGS[@]}" > /dev/null 2>&1 < /dev/null &
    echo $! > "$PIDFILE"
    echo "started (pid $!), http://127.0.0.1:$PORT  ·  log: bash serve/run.sh log"
    ;;
  stop)
    if running; then
      pids=$(tree "$(cat "$PIDFILE")")
      kill $pids 2>/dev/null; sleep 5; kill -9 $pids 2>/dev/null
      rm -f "$PIDFILE"; echo stopped
    else echo "not running"; fi
    ;;
  status)
    if running; then echo "running (pid $(cat "$PIDFILE"))"; curl -s -o /dev/null -w "http %{http_code}\n" "http://127.0.0.1:$PORT/api/info" || true
    else echo "not running"; fi
    ;;
  log)
    tail -n 50 -f "$DIR/server.log"
    ;;
  *) echo "usage: bash serve/run.sh start|stop|status|log"; exit 1 ;;
esac

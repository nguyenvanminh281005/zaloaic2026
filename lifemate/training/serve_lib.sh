# Start and stop a vLLM server from a script (sourced by sweep_lambda.sh and p1.sh, after env.sh).
#   vllm_check_free        exit if something already answers on $VLLM_URL (stop your own vLLM first)
#   vllm_start PATH LOG    serve PATH (a merged folder or an HF id) as $MODEL, wait until it answers (up to 20 minutes)
#   vllm_stop              stop it (the whole process group: vLLM starts worker processes); also runs on exit
# SERVE_CMD replaces serve_vllm.sh (tests use a fake server).
SERVE_CMD="${SERVE_CMD:-bash $RUN_DIR/serve_vllm.sh}"
VLLM_PID=""

# no proxy: an http_proxy in the shell must not swallow the check of a local server
vllm_up() { "$PYTHON" -c "import sys,urllib.request as u; u.build_opener(u.ProxyHandler({})).open(sys.argv[1].rstrip('/') + '/models', timeout=3)" "$VLLM_URL" >/dev/null 2>&1; }

vllm_check_free() {
  if vllm_up; then echo "something already answers at $VLLM_URL: stop that vLLM first (this script starts its own)"; exit 2; fi
}

vllm_stop() {
  [ -n "$VLLM_PID" ] || return 0
  kill -TERM -- "-$VLLM_PID" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$VLLM_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$VLLM_PID" 2>/dev/null || true
  wait "$VLLM_PID" 2>/dev/null || true
  VLLM_PID=""
  sleep 5                                                   # let the GPU memory come back
}
trap vllm_stop EXIT

vllm_start() {  # path log
  MODEL_PATH="$1" setsid $SERVE_CMD >"$2" 2>&1 &
  VLLM_PID=$!
  echo "vLLM started for $1 (pid $VLLM_PID, log $2); waiting for it ..."
  for _ in $(seq 1 120); do
    vllm_up && { echo "vLLM is up"; return 0; }
    kill -0 "$VLLM_PID" 2>/dev/null || { echo "vLLM exited early; last lines of $2:"; tail -n 25 "$2"; exit 1; }
    sleep 10
  done
  echo "vLLM did not come up in 20 minutes; see $2"; exit 1
}

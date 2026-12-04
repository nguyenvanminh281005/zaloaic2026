#!/usr/bin/env bash
# Single-model Optuna on the mmlab box, then 7-speed dev caches of the top 2 trials (for soups / TTA).
# Run inside lifemate/:  GPU=2 HOURS=40 setsid nohup bash experiments/asr/asr_optuna_mmlab.sh > outputs/asr_optuna/run.log 2>&1 < /dev/null &
# Several GPUs: start one copy per GPU with the same study (sqlite storage is shared); set TOP=0 on all but one.
R=${R:-/disk01/lucdq_zaloai}
export XDG_CONFIG_HOME=$R/config XDG_CACHE_HOME=$R/cache TMPDIR=$R/tmp HF_HOME=$R/hf
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-2} PYTHONPATH=. PYTHONUTF8=1
PY=${PY:-$R/venv/bin/python}
mkdir -p outputs/asr_optuna

echo "== $(date '+%F %T') optuna on GPU $CUDA_VISIBLE_DEVICES"
$PY -u experiments/asr/asr_optuna_single.py --python "$PY" --n-trials "${TRIALS:-30}" --hours "${HOURS:-40}"

[ "${TOP:-2}" -gt 0 ] || exit 0
for dir in $($PY - <<EOF
import json
rows = [r for r in json.load(open("outputs/asr_optuna/summary.json")) if r["state"] == "COMPLETE" and not r["seeded"]]
for r in sorted(rows, key=lambda r: r["value"])[:${TOP:-2}]:
    print(r["dir"])
EOF
); do
  echo "== $(date '+%F %T') dev TTA cache $dir"
  $PY scripts/asr/tta.py cache --ids splits/dev.txt --model "$dir" --out "$dir/dev_tta_cache.jsonl" 2>&1 | grep -E "^speed|Error|Traceback"
done
echo "== $(date '+%F %T') done"

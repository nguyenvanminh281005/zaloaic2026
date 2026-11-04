#!/usr/bin/env bash
# Shared by the SSH setup/run scripts. All relative paths are DataMate-relative.
DATAMATE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${DATAMATE_ROOT}"
export DATAMATE_VENV="${DATAMATE_VENV:-${DATAMATE_ROOT}/.venv-inference}"
# Inference dependencies belong to the selected env, not ~/.local or a caller's
# PYTHONPATH. Export before setup too, so pip/uv use the same isolation.
export PYTHONNOUSERSITE=1
export PYTHONPATH="${DATAMATE_ROOT}"
# Requested server default. Explicit environment/scheduler selection takes precedence.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"

inference_activate() {
    if [[ ! -x "${DATAMATE_VENV}/bin/python" ]]; then
        echo "Missing venv: ${DATAMATE_VENV}. Run bash scripts/setup_inference.sh first." >&2
        return 1
    fi
    # No dependency on the caller's activated conda/venv.
    export VIRTUAL_ENV="${DATAMATE_VENV}"
    export PATH="${DATAMATE_VENV}/bin:${PATH}"
    export PYTHONUNBUFFERED=1 PYTHONHASHSEED=42
    # Establish device ordering before any torch/CUDA import on mixed-GPU hosts.
    export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
    export CUBLAS_WORKSPACE_CONFIG=:4096:8 TOKENIZERS_PARALLELISM=false
    export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
    # v0.26's V2 runner uses UVA host mappings, which can fail on older drivers
    # even when a basic torch CUDA kernel works. Use the original runner by default.
    export VLLM_USE_V2_MODEL_RUNNER="${VLLM_USE_V2_MODEL_RUNNER:-0}"
    export VLLM_WORKER_MULTIPROC_METHOD="${VLLM_WORKER_MULTIPROC_METHOD:-spawn}"
    local libs
    libs="$("${DATAMATE_VENV}/bin/python" - <<'PY'
import site
from pathlib import Path
dirs = []
for base in site.getsitepackages():
    dirs.extend(str(p) for p in sorted((Path(base) / 'nvidia').glob('*/lib')) if p.is_dir())
print(':'.join(dirs))
PY
    )"
    export LD_LIBRARY_PATH="${libs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    # src/llm.py defaults to sm_120; override for the actual selected GPU.
    if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]]; then
        TORCH_CUDA_ARCH_LIST="$("${DATAMATE_VENV}/bin/python" - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit('CUDA unavailable. Check nvidia-smi, CUDA_VISIBLE_DEVICES and the installed torch wheel.')
major, minor = torch.cuda.get_device_capability(0)
print(f'{major}.{minor}')
PY
        )" || return 1
        export TORCH_CUDA_ARCH_LIST
    fi
}

#!/usr/bin/env bash
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/inference_common.sh"
inference_activate
echo 'Generate verified SQL/Python-agent trajectories with the configured local model.'
"${DATAMATE_VENV}/bin/python" scripts/generate_sft_data.py "$@"

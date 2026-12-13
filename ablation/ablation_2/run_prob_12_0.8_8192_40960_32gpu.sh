#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."
exec "${PYTHON_BIN:-python}" -u internal_time_series/ablation/ablation_2/run_prob_32gpu.py "$@"

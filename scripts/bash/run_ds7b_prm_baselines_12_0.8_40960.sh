#!/usr/bin/env bash
set -euo pipefail

# README 1.4.4-新增. Reuse the completed DS-7B rollout pool; run six PRMs only.
# Defaults: physical GPUs 0-31; seven tasks sequentially; N=1,2,4,8.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" "${PROJECT_ROOT}/scripts/run_ds7b_prm_baselines.py" "$@"

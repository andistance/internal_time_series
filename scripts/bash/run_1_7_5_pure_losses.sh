#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."
# Start only 1.7.5. Leave the already-running 3.3 process tree untouched.
# Edit the allowed physical GPUs if this server exposes fewer than 32 cards.
AVAILABLE_GPUS="${AVAILABLE_GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31}"
# Upper bound: use fewer idle cards when necessary, preserving the original TP.
EVAL_MAX_GPUS="${EVAL_MAX_GPUS:-32}"
POLL_SECONDS="${POLL_SECONDS:-5}"
exec "${PYTHON_BIN:-python}" -u internal_time_series/scripts/run_loss_only_with_ablation4.py \
  --gpus "$AVAILABLE_GPUS" --eval_max_gpus "$EVAL_MAX_GPUS" --poll_seconds "$POLL_SECONDS" "$@"

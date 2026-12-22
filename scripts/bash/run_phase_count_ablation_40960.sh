#!/usr/bin/env bash
set -euo pipefail

# README 1.4.5. Defaults: K=4,8,16,20; seven tasks; one Transformer + six PRMs.
# Default physical GPU pool: 0-31. Existing TP sizes are preserved.
# Each evaluator owns the configured GPU pool until it finishes. No GPU jobs
# run concurrently. CLI arguments are forwarded to the Python controller.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
exec "$PYTHON_BIN" "${PROJECT_ROOT}/scripts/run_phase_count_ablation.py" "$@"

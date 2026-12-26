#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."
exec python -u internal_time_series/scripts/run_ds_1_5b_12_0_8_experiment.py "$@"

#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# Backward-compatible filename. It now starts ONLY 1.7.5; never restart 3.3.
exec bash "${SCRIPT_DIR}/run_1_7_5_pure_losses.sh" "$@"

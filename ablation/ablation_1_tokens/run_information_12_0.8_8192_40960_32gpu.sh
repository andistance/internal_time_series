#!/usr/bin/env bash
# Compatibility entry point; the shared pipeline now defaults to GPUs 0-37.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$SCRIPT_DIR/run_information_12_0.8_8192_40960_38gpu.sh" "$@"

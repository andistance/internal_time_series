#!/usr/bin/env bash
# Default pool: GPUs 0-37. Python owns GPU defaults and the dependency plan.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."
PYTHON="${PYTHON_BIN:-python}"
RUNNER="internal_time_series/ablation/ablation_1_tokens/run_information_32gpu.py"
ARGS=("$@")

for argument in "${ARGS[@]}"; do
    if [[ "$argument" == "--help" || "$argument" == "-h" ]]; then
        exec "$PYTHON" "$RUNNER" "${ARGS[@]}"
    fi
done

mapfile -t PLAN < <("$PYTHON" "$RUNNER" "${ARGS[@]}" --pipeline_plan)
PLAN_CR="$(printf '\r')"
PLAN=("${PLAN[@]%$PLAN_CR}")
[[ "${#PLAN[@]}" -eq 9 ]] || exit 1
if [[ "${PLAN[0]}" != "all" || "${PLAN[1]}" != "text,hidden_states" || "${PLAN[8]}" -lt 10 ]]; then
    exec "$PYTHON" -u "$RUNNER" "${ARGS[@]}"
fi
if [[ "${PLAN[6]}" == "1" ]]; then
    exec "$PYTHON" -u "$RUNNER" "${ARGS[@]}" --pipeline_preview
fi

ALL_GPUS="${PLAN[2]}"
TEXT_GPUS="${PLAN[3]}"
FORWARD_GPUS="${PLAN[4]}"
HIDDEN_GPUS="${PLAN[5]}"
PIPELINE_DIR="${PLAN[7]}"
if [[ -z "$PIPELINE_DIR" ]]; then
    PIPELINE_DIR="$(pwd)/internal_time_series/results/eval/logs/ablation_1_tokens_pipeline/$(date +%Y%m%d_%H%M%S)_$$"
fi
mkdir -p -- "$PIPELINE_DIR"
rm -f -- "$PIPELINE_DIR/hidden_trained.ready"
COMMON=(--pipeline_dir "$PIPELINE_DIR" --reserved_training_gpus "$HIDDEN_GPUS")

"$PYTHON" -u "$RUNNER" "${ARGS[@]}" --stage preflight
printf 'Pipeline logs: %s\n' "$PIPELINE_DIR"

text_pipeline() {
    trap - EXIT
    run_stage "${ARGS[@]}" "${COMMON[@]}" --stage train --signals text --gpus "$TEXT_GPUS"
    run_stage "${ARGS[@]}" "${COMMON[@]}" --stage eval --signals text --gpus "$ALL_GPUS"
}

hidden_pipeline() {
    trap - EXIT
    run_stage "${ARGS[@]}" "${COMMON[@]}" --stage forward --signals hidden_states --gpus "$FORWARD_GPUS"
    run_stage "${ARGS[@]}" "${COMMON[@]}" --stage train --signals hidden_states --gpus "$HIDDEN_GPUS"
    run_stage "${COMMON[@]}" --mark_pipeline hidden_trained
    run_stage "${ARGS[@]}" "${COMMON[@]}" --stage eval --signals hidden_states --gpus "$ALL_GPUS"
}

run_stage() {
    "$PYTHON" -u "$RUNNER" "$@" &
    local child=$!
    trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 143' TERM
    trap 'kill -TERM "$child" 2>/dev/null || true; wait "$child" 2>/dev/null || true; exit 130' INT
    wait "$child"
    trap - TERM INT
}

PIDS=()
is_running() {
    local candidate
    for candidate in $(jobs -pr); do
        [[ "$candidate" == "$1" ]] && return 0
    done
    return 1
}
cleanup() {
    local status=$?
    trap - EXIT
    for pid in "${PIDS[@]}"; do
        if is_running "$pid"; then kill -TERM "$pid" 2>/dev/null || true; fi
    done
    for pid in "${PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Supervisors forward termination to the active Python stage runner.
text_pipeline >"$PIPELINE_DIR/text_pipeline.log" 2>&1 &
PIDS+=("$!")
hidden_pipeline >"$PIPELINE_DIR/hidden_pipeline.log" 2>&1 &
PIDS+=("$!")
while [[ "${#PIDS[@]}" -gt 0 ]]; do
    ACTIVE_PIDS=()
    for pid in "${PIDS[@]}"; do
        if is_running "$pid"; then
            ACTIVE_PIDS+=("$pid")
        else
            wait "$pid"
        fi
    done
    PIDS=("${ACTIVE_PIDS[@]}")
    if [[ "${#PIDS[@]}" -gt 0 ]]; then sleep 0.2; fi
done
"$PYTHON" -u "$RUNNER" "${ARGS[@]}" --stage report
printf 'Pipeline completed. Logs: %s\n' "$PIPELINE_DIR"

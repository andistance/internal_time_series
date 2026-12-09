#!/usr/bin/env bash
set -euo pipefail

# Shared run configuration: all subsets/all samples, first-error threshold 0.3.
# Preview from any directory:
#   bash /path/to/internal_time_series/scripts/bash/eval_deltabench_prms.sh --dry-run
# After reviewing parameters, omit --dry-run to run all six models sequentially.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
BENCHMARK_ROOT="${PROJECT_ROOT}/DeltaBench"
MODELS_ROOT="${MODELS_ROOT:-/mnt/wangchenglong/models}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Shared evaluator parameters: explicitly listed so each can be reviewed.
DATASET="Deltabench_v1"
EVAL_BACKEND="prm"
SAMPLES_PER_SUBSET=0  # 0 selects every sample in every task_l1 subset.
SAMPLE_SEED=42
STEP_THRESHOLD=0.3
SCORING_DEVICE="0,1;2,3;4,5"
DTYPE="float16"
MAX_SCORING_LENGTH=500000
TRUST_REMOTE_CODE=true
OVERWRITE=false
# --prm_positive_token is intentionally omitted: each backend uses its default.

MODEL_DIRS=(
  "Qwen2.5-Math-PRM-7B"
  "Qwen-2.5-7B-FoVer-PRM-2026"
  "VersaPRM"
  "RLHFlow-PRM-Deepseek-8B"
  "RLHFlow-PRM-Mistral-8B"
  "math-shepherd-mistral-7b-prm"
)
PRM_BACKENDS=(
  "qwen2.5-math-prm-7b"
  "fover"
  "versa"
  "rlhflow-deepseek"
  "rlhflow-mistral"
  "math-shepherd"
)
# --call_modelname uses the matching MODEL_DIRS name, preserving original paths:
# DeltaBench/evaluation/Deltabench_v1_<MODEL_DIRS name>.jsonl and .csv.

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" && $# -eq 1 ]]; then
  DRY_RUN=true
elif [[ $# -ne 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "${BASH_SOURCE[0]}" >&2
  exit 2
fi

if [[ ! -f "${BENCHMARK_ROOT}/evaluation.py" || ! -f "${BENCHMARK_ROOT}/data/${DATASET}.jsonl" ]]; then
  printf 'DeltaBench evaluator or dataset not found: %s\n' "${BENCHMARK_ROOT}" >&2
  exit 1
fi
if [[ "${DRY_RUN}" == false ]]; then
  for model_dir in "${MODEL_DIRS[@]}" "Llama-PRM800K"; do
    if [[ ! -d "${MODELS_ROOT}/${model_dir}" ]]; then
      printf 'Model directory not found: %s\n' "${MODELS_ROOT}/${model_dir}" >&2
      exit 1
    fi
  done
  # VersaPRM's adapter_config.json must point to the local Llama-PRM800K.
  # This launcher does not modify checkpoints or adapter configuration.
fi

cd -- "${BENCHMARK_ROOT}"
printf 'Working directory: %s\nResults: %s/evaluation\n' "${BENCHMARK_ROOT}" "${BENCHMARK_ROOT}"
for index in "${!MODEL_DIRS[@]}"; do
  command=(
    "${PYTHON_BIN}" -u evaluation.py
    --dataset "${DATASET}"
    --call_modelname "${MODEL_DIRS[index]}"
    --eval_backend "${EVAL_BACKEND}"
    --prm_name "${PRM_BACKENDS[index]}"
    --eval_model_name "${MODELS_ROOT}/${MODEL_DIRS[index]}"
    --samples_per_subset "${SAMPLES_PER_SUBSET}"
    --sample_seed "${SAMPLE_SEED}"
    --step_threshold "${STEP_THRESHOLD}"
    --scoring_device "${SCORING_DEVICE}"
    --dtype "${DTYPE}"
    --max_scoring_length "${MAX_SCORING_LENGTH}"
  )
  if [[ "${TRUST_REMOTE_CODE}" == true ]]; then
    command+=(--trust_remote_code)
  fi
  if [[ "${OVERWRITE}" == true ]]; then
    command+=(--overwrite)
  fi
  printf '\n[%s/%s] %s\n' "$((index + 1))" "${#MODEL_DIRS[@]}" "${MODEL_DIRS[index]}"
  printf '%q ' "${command[@]}"
  printf '\n'
  if [[ "${DRY_RUN}" == false ]]; then
    "${command[@]}"
  fi
done

if [[ "${DRY_RUN}" == true ]]; then
  printf '\nPreview only; no models loaded or evaluations started.\n'
else
  printf '\nFinished all six PRMs. Results: %s/evaluation\n' "${BENCHMARK_ROOT}"
fi

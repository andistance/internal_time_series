#!/usr/bin/env bash
set -euo pipefail

# README 1.7.3: unpruned logit/gprob/entropy checkpoints only.
# All subsets/all samples, first-error threshold 0.3.
# Preview: bash scripts/bash/eval_deltabench_multi_signal_1_7.sh --dry-run
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
BENCHMARK_ROOT="${PROJECT_ROOT}/DeltaBench"
TRAIN_ROOT="${TRAIN_ROOT:-${PROJECT_ROOT}/results/train/phase_predict/12_0.8_8192/Qwen3-8B}"
CONFIDENCE_MODEL_PATH="${CONFIDENCE_MODEL_PATH:-/mnt/wangchenglong/models/Qwen3-8B}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export CUDA_VISIBLE_DEVICES="${EVAL_GPUS:-0,1,2,3}"

DATASET="Deltabench_v1"
EVAL_BACKEND="transformer_multi_signal"
SAMPLES_PER_SUBSET=0
SAMPLE_SEED=42
STEP_THRESHOLD=0.3
TRANSFORMER_TYPE="causal"
ENABLE_THINKING="true"
SCORING_DEVICE="cuda:0"
# Transformer scoring_device currently rejects GPU-group strings such as 0,1.
# Value inference supports DP+TP: commas join TP GPUs, semicolons separate DP.
# With the default visible list: confidence LM on GPU 0, value TP on GPUs 2/3.
# GPU 1 remains unused. An EVAL_GPUS override must expose at least four GPUs.
VALUE_DEVICE="2,3"
DTYPE="bfloat16"
MAX_SCORING_LENGTH=40960
FORWARD_TEMPERATURE=1.0
FORWARD_TOP_P=1.0
FORWARD_TOP_K=0
LEGACY_SCRIPT_PATH="${PROJECT_ROOT}/scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py"
TRUST_REMOTE_CODE=true
OVERWRITE=false
# --fold_index is omitted: infer from the original training metadata.
# --confidence_chunk_size is omitted: this backend uses reference fixed chunks.

EXPERIMENTS=(
  logit gprob entropy
)
MODEL_DIRS=()
for experiment in "${EXPERIMENTS[@]}"; do
  MODEL_DIRS+=("Qwen3-8B_5000_12_0.8_8192_transformer_${experiment}_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1")
done

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" && $# -eq 1 ]]; then
  DRY_RUN=true
elif [[ $# -ne 0 ]]; then
  printf 'Usage: bash %s [--dry-run]\n' "${BASH_SOURCE[0]}" >&2
  exit 2
fi
if [[ ! -f "${BENCHMARK_ROOT}/evaluation_multi_signal.py" || ! -f "${BENCHMARK_ROOT}/data/${DATASET}.jsonl" || ! -f "${LEGACY_SCRIPT_PATH}" ]]; then
  printf 'Required DeltaBench input or multi-signal scoring runtime is missing.\n' >&2
  exit 1
fi
if [[ "${DRY_RUN}" == false ]]; then
  if [[ ! -d "${CONFIDENCE_MODEL_PATH}" ]]; then
    printf 'Confidence model not found: %s\n' "${CONFIDENCE_MODEL_PATH}" >&2
    exit 1
  fi
  for model in "${MODEL_DIRS[@]}"; do
    for file in best_model.pt metrics.json; do
      if [[ ! -f "${TRAIN_ROOT}/${model}/${file}" ]]; then
        printf 'Checkpoint/metadata not found: %s\n' "${TRAIN_ROOT}/${model}/${file}" >&2
        exit 1
      fi
    done
  done
fi

cd -- "${BENCHMARK_ROOT}"
printf 'Working directory: %s\nVisible GPUs: %s\nResults: %s/evaluation\n' "${BENCHMARK_ROOT}" "${CUDA_VISIBLE_DEVICES}" "${BENCHMARK_ROOT}"
for index in "${!EXPERIMENTS[@]}"; do
  experiment="${EXPERIMENTS[index]}"
  model="${MODEL_DIRS[index]}"
  signal="${experiment%%_pruned_*}"
  if [[ "${signal}" == gprob ]]; then signal=prob; fi
  percent=0
  if [[ "${experiment}" == *_pruned_*pct ]]; then
    percent="${experiment##*_pruned_}"
    percent="${percent%pct}"
  fi
  command=(
    "${PYTHON_BIN}" -u evaluation_multi_signal.py
    --dataset "${DATASET}"
    --call_modelname "${model}"
    --eval_backend "${EVAL_BACKEND}"
    --checkpoint_path "${TRAIN_ROOT}/${model}/best_model.pt"
    --training_metrics_json "${TRAIN_ROOT}/${model}/metrics.json"
    --confidence_model_path "${CONFIDENCE_MODEL_PATH}"
    --transformer_type "${TRANSFORMER_TYPE}"
    --transformer_signal "${signal}"
    --transformer_useless_token_percent "${percent}"
    --forward_temperature "${FORWARD_TEMPERATURE}"
    --forward_top_p "${FORWARD_TOP_P}"
    --forward_top_k "${FORWARD_TOP_K}"
    --enable_thinking "${ENABLE_THINKING}"
    --scoring_device "${SCORING_DEVICE}"
    --value_device "${VALUE_DEVICE}"
    --dtype "${DTYPE}"
    --max_scoring_length "${MAX_SCORING_LENGTH}"
    --legacy_script_path "${LEGACY_SCRIPT_PATH}"
    --samples_per_subset "${SAMPLES_PER_SUBSET}"
    --sample_seed "${SAMPLE_SEED}"
    --step_threshold "${STEP_THRESHOLD}"
  )
  if [[ "${TRUST_REMOTE_CODE}" == true ]]; then command+=(--trust_remote_code); fi
  if [[ "${OVERWRITE}" == true ]]; then command+=(--overwrite); fi
  printf '\n[%s/%s] %s (signal=%s, pruning=%s%%)\n' "$((index + 1))" "${#EXPERIMENTS[@]}" "${experiment}" "${signal}" "${percent}"
  printf '%q ' "${command[@]}"
  printf '\n'
  if [[ "${DRY_RUN}" == false ]]; then "${command[@]}"; fi
done
if [[ "${DRY_RUN}" == true ]]; then
  printf '\nPreview only; no inference started.\n'
else
  printf '\nFinished three unpruned checkpoints. Results: %s/evaluation\n' "${BENCHMARK_ROOT}"
fi

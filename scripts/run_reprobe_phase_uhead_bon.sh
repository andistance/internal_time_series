#!/usr/bin/env bash

# This script must be launched from the directory that contains the
# internal_time_series repository.  REPROBE_ROOT must be the absolute path to
# this checkout's internal_time_series/ReProbe directory.

set -euo pipefail

cd internal_time_series/ReProbe

: "${REPROBE_ROOT:?Set REPROBE_ROOT to the absolute path of internal_time_series/ReProbe}"
: "${UHEAD_PATH:?Set UHEAD_PATH to the downloaded ReProbe_Qwen3-8B_DeepSeek_anno directory}"

CURRENT_REPROBE_ROOT="$(pwd -P)"
EXPECTED_REPROBE_ROOT="$(cd -- "${REPROBE_ROOT}" && pwd -P)"
if [[ "${CURRENT_REPROBE_ROOT}" != "${EXPECTED_REPROBE_ROOT}" ]]; then
  echo "[ERROR] REPROBE_ROOT does not point to the checkout opened by this script." >&2
  echo "        Current:  ${CURRENT_REPROBE_ROOT}" >&2
  echo "        Provided: ${EXPECTED_REPROBE_ROOT}" >&2
  exit 1
fi

PYTHON_BIN="${PYTHON_BIN:-python}"
DATA_ROOT="$(cd -- "${REPROBE_ROOT}/.." && pwd -P)"
MODEL_PATH="${MODEL_PATH:-/mnt/wangchenglong/models/Qwen3-8B}"
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5}"

SOURCE_RESULT_DIR="Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
OUTPUT_NAME="ReProbe_Qwen3-8B_DeepSeek_anno_phases"
RESULTS_ROOT="${DATA_ROOT}/results/eval/best_of_n_prms/Qwen3-8B"
LOG_ROOT="${DATA_ROOT}/results/eval/logs/reprobe_phase_uhead_bon"

# AIME and MATH are intentionally excluded from both download instructions and
# evaluation.  The six remaining datasets run concurrently, one per GPU.
DATASETS=(
  calendar
  causal_judgement
  gpqa_diamond
  livecodebench_v6
  logical_deduction_five_objects
  meeting
)

read -r -a GPU_ARRAY <<< "${GPU_IDS}"
if [[ "${#GPU_ARRAY[@]}" -ne "${#DATASETS[@]}" ]]; then
  echo "[ERROR] GPU_IDS must contain exactly ${#DATASETS[@]} space-separated GPU IDs." >&2
  echo "        Example: GPU_IDS=\"0 1 2 3 4 5\"" >&2
  exit 1
fi
for ((left = 0; left < ${#GPU_ARRAY[@]}; left++)); do
  for ((right = left + 1; right < ${#GPU_ARRAY[@]}; right++)); do
    if [[ "${GPU_ARRAY[left]}" == "${GPU_ARRAY[right]}" ]]; then
      echo "[ERROR] GPU_IDS contains duplicate GPU ${GPU_ARRAY[left]}." >&2
      exit 1
    fi
  done
done

if [[ ! -e "${MODEL_PATH}" ]]; then
  echo "[ERROR] Qwen3-8B model path does not exist: ${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -e "${UHEAD_PATH}" ]]; then
  echo "[ERROR] ReProbe UHead path does not exist: ${UHEAD_PATH}" >&2
  exit 1
fi

# Check all inputs before occupying any GPU.
for dataset in "${DATASETS[@]}"; do
  input_dir="${RESULTS_ROOT}/${dataset}/${SOURCE_RESULT_DIR}"
  for filename in summary.jsonl steps.jsonl; do
    if [[ ! -f "${input_dir}/${filename}" ]]; then
      echo "[ERROR] Missing input: ${input_dir}/${filename}" >&2
      exit 1
    fi
  done
done

mkdir -p "${LOG_ROOT}"

pids=()
task_names=()
log_files=()

for index in "${!DATASETS[@]}"; do
  dataset="${DATASETS[index]}"
  gpu_id="${GPU_ARRAY[index]}"
  input_dir="${RESULTS_ROOT}/${dataset}/${SOURCE_RESULT_DIR}"
  output_dir="${RESULTS_ROOT}/${dataset}/${OUTPUT_NAME}"
  log_file="${LOG_ROOT}/${dataset}.log"

  echo "[START] ${dataset}: physical GPU ${gpu_id}"
  echo "        input:  ${input_dir}"
  echo "        output: ${output_dir}"
  echo "        log:    ${log_file}"

  (
    export CUDA_VISIBLE_DEVICES="${gpu_id}"
    "${PYTHON_BIN}" -m bestofn_optimized.run_phase_uhead_bon \
      --summary_jsonl "${input_dir}/summary.jsonl" \
      --steps_jsonl "${input_dir}/steps.jsonl" \
      --model_path "${MODEL_PATH}" \
      --uhead_path "${UHEAD_PATH}" \
      --output_dir "${output_dir}" \
      --N 8 \
      --ns 1 2 4 8 \
      --n_trials 1 \
      --eval_seed 42 \
      --gpus "0" \
      --tensor_parallel_size 1 \
      --dtype bfloat16 \
      --cache_dtype float16 \
      --max_length 500000 \
      --resume
  ) >"${log_file}" 2>&1 &

  pids+=("$!")
  task_names+=("${dataset}")
  log_files+=("${log_file}")
done

failed=0
for index in "${!pids[@]}"; do
  if wait "${pids[index]}"; then
    echo "[DONE] ${task_names[index]}"
  else
    echo "[FAIL] ${task_names[index]}; inspect ${log_files[index]}" >&2
    failed=1
  fi
done

if [[ "${failed}" -ne 0 ]]; then
  echo "One or more ReProbe evaluations failed." >&2
  exit 1
fi

echo "All six ReProbe phase Best-of-N evaluations completed successfully."
echo "Results root: ${RESULTS_ROOT}"

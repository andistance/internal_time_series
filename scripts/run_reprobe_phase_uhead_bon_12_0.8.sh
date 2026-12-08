#!/usr/bin/env bash
# Reuse completed 1.4 rollouts and their saved original 12/0.8 phase boundaries.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CHECKOUT_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"
: "${REPROBE_ROOT:?Set the absolute path to this checkout ReProbe directory}"
: "${MODEL_PATH:?Set the absolute path to the Qwen3-8B model directory}"
: "${UHEAD_PATH:?Set the absolute path to ReProbe_Qwen3-8B_DeepSeek_anno}"
for path in "$REPROBE_ROOT" "$MODEL_PATH" "$UHEAD_PATH"; do
  [[ "$path" == /* && -d "$path" ]] || { echo "[ERROR] Expected an existing absolute directory: $path" >&2; exit 2; }
done
[[ "$(cd -- "$REPROBE_ROOT" && pwd -P)" == "$(cd -- "$CHECKOUT_ROOT/ReProbe" && pwd -P)" ]] || { echo '[ERROR] REPROBE_ROOT points to a different checkout' >&2; exit 2; }
for name in config.yaml weights.pth; do
  [[ -f "$UHEAD_PATH/$name" ]] || { echo "[ERROR] Missing UHead file: $UHEAD_PATH/$name" >&2; exit 2; }
done
PYTHON_BIN="${PYTHON_BIN:-python}"
RESULTS_ROOT="${RESULTS_ROOT:-$CHECKOUT_ROOT/results/eval/best_of_n_prms/Qwen3-8B}"
SOURCE_RESULT_DIR="${SOURCE_RESULT_DIR:-Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1}"
OUTPUT_NAME="${OUTPUT_NAME:-ReProbe_Qwen3-8B_DeepSeek_anno_phases}"
GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6}"
MAX_LENGTH="${MAX_LENGTH:-500000}"
[[ "$RESULTS_ROOT" == /* && -d "$RESULTS_ROOT" ]] || { echo '[ERROR] RESULTS_ROOT must be an existing absolute directory' >&2; exit 2; }
for name in "$SOURCE_RESULT_DIR" "$OUTPUT_NAME"; do
  [[ -n "$name" && "$name" != */* && "$name" != . && "$name" != .. ]] || { echo '[ERROR] Source and output names must be directory leaf names' >&2; exit 2; }
done
[[ "$SOURCE_RESULT_DIR" != "$OUTPUT_NAME" ]] || { echo '[ERROR] Output directory must differ from the input directory' >&2; exit 2; }
[[ "$MAX_LENGTH" =~ ^[1-9][0-9]*$ ]] || { echo '[ERROR] MAX_LENGTH must be a positive integer' >&2; exit 2; }
DATASETS=(aime math gpqa_diamond calendar meeting logical_deduction_five_objects causal_judgement)
read -r -a GPU_ARRAY <<< "$GPU_IDS"
[[ ${#GPU_ARRAY[@]} -eq ${#DATASETS[@]} ]] || { echo '[ERROR] GPU_IDS requires exactly 7 space-separated physical GPU IDs' >&2; exit 2; }
declare -A used=()
for gpu in "${GPU_ARRAY[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && -z "${used[$gpu]+yes}" ]] || { echo '[ERROR] GPU IDs must be numeric and unique' >&2; exit 2; }
  used[$gpu]=1
done
# Read all summary/steps pairs before launching any model.
"$PYTHON_BIN" "$SCRIPT_DIR/check_reprobe_12_0.8_inputs.py" --results_root "$RESULTS_ROOT" --source_result_dir "$SOURCE_RESULT_DIR"
if [[ "${CHECK_ONLY:-0}" == 1 ]]; then
  echo '[DONE] Read-only checks passed; no GPU jobs launched.'
  exit 0
fi
cd -- "$REPROBE_ROOT"
LOG_ROOT="$CHECKOUT_ROOT/results/eval/logs/reprobe_phase_uhead_bon_12_0.8/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$LOG_ROOT"
pids=(); names=()
for index in "${!DATASETS[@]}"; do
  dataset="${DATASETS[index]}"
  input_dir="$RESULTS_ROOT/${dataset}_12_0.8/$SOURCE_RESULT_DIR"
  output_dir="$RESULTS_ROOT/${dataset}_12_0.8/$OUTPUT_NAME"
  echo "[START] $dataset: physical GPU ${GPU_ARRAY[index]}; input=$input_dir; output=$output_dir; log=$LOG_ROOT/$dataset.log"
  (
    export CUDA_VISIBLE_DEVICES="${GPU_ARRAY[index]}"
    "$PYTHON_BIN" -m bestofn_optimized.run_phase_uhead_bon \
      --summary_jsonl "$input_dir/summary.jsonl" --steps_jsonl "$input_dir/steps.jsonl" \
      --model_path "$MODEL_PATH" --uhead_path "$UHEAD_PATH" --output_dir "$output_dir" \
      --N 8 --ns 1 2 4 8 --n_trials 1 --eval_seed 42 \
      --gpus 0 --tensor_parallel_size 1 --dtype bfloat16 --cache_dtype float16 \
      --max_length "$MAX_LENGTH" --resume
  ) >"$LOG_ROOT/$dataset.log" 2>&1 &
  pids+=("$!"); names+=("$dataset")
done
failed=0
for index in "${!pids[@]}"; do
  if wait "${pids[index]}"; then
    echo "[DONE] ${names[index]}"
  else
    echo "[FAIL] ${names[index]}; see $LOG_ROOT/${names[index]}.log" >&2
    failed=1
  fi
done
[[ "$failed" -eq 0 ]] || exit 1
echo "All 7 ReProbe 12/0.8 evaluations completed; results root: $RESULTS_ROOT"

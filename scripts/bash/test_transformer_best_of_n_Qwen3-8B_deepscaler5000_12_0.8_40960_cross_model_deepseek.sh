#!/usr/bin/env bash
set -euo pipefail

# README 1.4.4: one Qwen3-8B-trained Transformer, two DeepSeek generators.
# Each generator runs all seven datasets sequentially with DP=16 and TP=1.
# The two generator pipelines run concurrently on disjoint physical GPU sets.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."

PYTHON_BIN="${PYTHON_BIN:-python}"
TRANSFORMER_DIR="${TRANSFORMER_DIR:-internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1}"
TRANSFORMER_DIR="${TRANSFORMER_DIR%/}"
TRANSFORMER_NAME="${TRANSFORMER_DIR##*/}"
CHECKPOINT_PATH="${TRANSFORMER_DIR}/best_model.pt"
TRAINING_METRICS_JSON="${TRANSFORMER_DIR}/metrics.json"
DS_1_5B_MODEL_PATH="${DS_1_5B_MODEL_PATH:-/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-1.5B}"
DS_7B_MODEL_PATH="${DS_7B_MODEL_PATH:-/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-7B}"
RESULTS_ROOT="${RESULTS_ROOT:-internal_time_series/results/eval/best_of_n_prms}"
LOG_ROOT="${LOG_ROOT:-internal_time_series/results/eval/logs/$(basename -- "${BASH_SOURCE[0]}" .sh)}"
LOG_DIR="${LOG_ROOT}/$(date +%Y%m%d_%H%M%S)_$$"
LEGACY_SCRIPT="internal_time_series/scripts/3_best_of_n_via_phases_scores.py"
DATA_DIR="internal_time_series/deepscaler/data/test"
TASKS=(
  aime math gpqa_diamond calendar meeting
  logical_deduction_five_objects causal_judgement
)

# Validate shared inputs before starting either expensive evaluation pipeline.
command -v "$PYTHON_BIN" >/dev/null || {
  printf 'Python executable not found: %s\n' "$PYTHON_BIN" >&2
  exit 1
}
for required_file in "$CHECKPOINT_PATH" "$TRAINING_METRICS_JSON" "$LEGACY_SCRIPT" \
  internal_time_series/GPQA/baselines/run_transformer_bon.py \
  internal_time_series/BBH/run_transformer_bon.py \
  internal_time_series/NaturalPlan/evaluate_calendar_scheduling.py \
  internal_time_series/NaturalPlan/evaluate_meeting_planning.py; do
  [[ -f "$required_file" ]] || {
    printf 'Required file not found: %s\n' "$required_file" >&2
    exit 1
  }
done
for task_name in "${TASKS[@]}"; do
  [[ -f "${DATA_DIR}/${task_name}.json" ]] || {
    printf 'Dataset not found: %s/%s.json\n' "$DATA_DIR" "$task_name" >&2
    exit 1
  }
done
for model_path in "$DS_1_5B_MODEL_PATH" "$DS_7B_MODEL_PATH"; do
  [[ -d "$model_path" ]] || {
    printf 'Generator model directory not found: %s\n' "$model_path" >&2
    exit 1
  }
done
mkdir -p -- "${LOG_DIR}/DS-1.5B" "${LOG_DIR}/DS-7B"

run_task() {
  local model_alias="$1" task_name="$2" visible_gpus="$3"
  shift 3
  local task_log="${LOG_DIR}/${model_alias}/${task_name}.log"
  printf 'Started %s / %s on GPUs %s, log: %s\n' \
    "$model_alias" "$task_name" "$visible_gpus" "$task_log"
  # Blocking invocation: the next dataset starts only after this one succeeds.
  if CUDA_VISIBLE_DEVICES="$visible_gpus" "$PYTHON_BIN" -u "$@" >"$task_log" 2>&1; then
    printf 'Completed %s / %s\n' "$model_alias" "$task_name"
  else
    local task_status=$?
    printf 'FAILED %s / %s (exit %s), log: %s\n' \
      "$model_alias" "$task_name" "$task_status" "$task_log" >&2
    return "$task_status"
  fi
}

run_model() {
  local model_alias="$1" model_path="$2" first_gpu="$3"
  local visible_gpus="" gpu_groups="" gpu task_name output_dir candidate_batch_size
  for ((gpu = first_gpu; gpu < first_gpu + 16; gpu++)); do
    visible_gpus+="${visible_gpus:+,}${gpu}"
    gpu_groups+="${gpu_groups:+;}${gpu}"
  done
  # Parents use local cuda:0; workers receive physical IDs because they set
  # CUDA_VISIBLE_DEVICES themselves. A semicolon creates one TP=1 DP worker.
  local -a common_args=(
    --model_path "$model_path"
    --checkpoint_path "$CHECKPOINT_PATH"
    --training_metrics_json "$TRAINING_METRICS_JSON"
    --transformer_type causal --value_device cuda:0 --scoring_batch_size 128
    --max_tokens 40960 --max_model_len 40960
    --gpus "$gpu_groups" --tensor_parallel_size 1
    --gpu_memory_utilization 0.98 --vllm_enforce_eager
    --phase_partition_algorithm original --num_segments 12 --entropy_threshold 0.8
    --entropy_chunk_size 16 --ns 1 2 4 8 --resume
  )
  local -a bon_args=(
    --bon_model_path "$model_path"
    --bon_checkpoint_path "$CHECKPOINT_PATH"
    --bon_training_metrics_json "$TRAINING_METRICS_JSON"
    --bon_chat_template deepseek_r1_distill_qwen
    --bon_legacy_script_path "$LEGACY_SCRIPT"
    --bon_N 8 --ns 1 2 4 8
    --bon_transformer_type causal --bon_value_device cuda:0
    --bon_scoring_batch_size 128 --bon_candidate_batch_size 8
    --bon_max_tokens 40960 --bon_max_model_len 40960
    --bon_gpus "$gpu_groups" --bon_tensor_parallel_size 1
    --bon_gpu_memory_utilization 0.98 --bon_vllm_enforce_eager
    --bon_phase_partition_algorithm original --bon_num_segments 12
    --bon_entropy_threshold 0.8 --bon_entropy_chunk_size 16 --bon_resume
  )

  for task_name in "${TASKS[@]}"; do
    output_dir="${RESULTS_ROOT}/${model_alias}/${task_name}_12_0.8/${TRANSFORMER_NAME}"
    case "$task_name" in
      aime|math)
        candidate_batch_size=8
        [[ "$task_name" != aime ]] || candidate_batch_size=1
        run_task "$model_alias" "$task_name" "$visible_gpus" \
          "$LEGACY_SCRIPT" "${common_args[@]}" \
          --input_json "${DATA_DIR}/${task_name}.json" --output_dir "$output_dir" \
          --N 8 --batch_size "$candidate_batch_size" || return $?
        ;;
      gpqa_diamond)
        run_task "$model_alias" "$task_name" "$visible_gpus" \
          internal_time_series/GPQA/baselines/run_transformer_bon.py \
          "${bon_args[@]}" --dataset_source local \
          --local_dataset_path "${DATA_DIR}/gpqa_diamond.json" \
          --bon_output_dir "$output_dir" || return $?
        ;;
      calendar|meeting)
        local entry_point
        case "$task_name" in
          calendar) entry_point=internal_time_series/NaturalPlan/evaluate_calendar_scheduling.py ;;
          meeting) entry_point=internal_time_series/NaturalPlan/evaluate_meeting_planning.py ;;
        esac
        run_task "$model_alias" "$task_name" "$visible_gpus" \
          "$entry_point" "${common_args[@]}" \
          --input_json "${DATA_DIR}/${task_name}.json" --output_dir "$output_dir" \
          --qwen3_model false --legacy_script_path "$LEGACY_SCRIPT" \
          --BoN_N 8 --batch_size 8 || return $?
        ;;
      *)
        run_task "$model_alias" "$task_name" "$visible_gpus" \
          internal_time_series/BBH/run_transformer_bon.py "${bon_args[@]}" \
          --data_dir "$DATA_DIR" --description_dir internal_time_series/BBH/cot_zeroshot \
          --tasks "$task_name" --bon_output_dir "$output_dir" || return $?
        ;;
    esac
  done
}

# Only these two pipelines are concurrent; datasets inside each are sequential.
run_model DS-1.5B "$DS_1_5B_MODEL_PATH" 0 &
ds_1_5b_pid=$!
run_model DS-7B "$DS_7B_MODEL_PATH" 16 &
ds_7b_pid=$!

exit_status=0
if wait "$ds_1_5b_pid"; then
  printf 'Completed all seven datasets for DS-1.5B\n'
else
  printf 'DS-1.5B pipeline failed; inspect logs in %s/DS-1.5B\n' "$LOG_DIR" >&2
  exit_status=1
fi
if wait "$ds_7b_pid"; then
  printf 'Completed all seven datasets for DS-7B\n'
else
  printf 'DS-7B pipeline failed; inspect logs in %s/DS-7B\n' "$LOG_DIR" >&2
  exit_status=1
fi
exit "$exit_status"

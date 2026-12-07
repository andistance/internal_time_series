#!/usr/bin/env bash

# Run the LiveCodeBench phase-partition grid for every configured scorer.
#
# Scheduling policy:
#   - one phase setting per six-GPU group (DP=3, TP=2);
#   - the three settings for one baseline start together and run in parallel;
#   - the next baseline starts only after all three settings finish.
#
# GPU layout:
#   8 segments, entropy 0.8  -> GPUs 0-5   (0,1;2,3;4,5)
#   12 segments, entropy 0.8 -> GPUs 6-11  (6,7;8,9;10,11)
#   12 segments, entropy 1.2 -> GPUs 12-17 (12,13;14,15;16,17)

set -uo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/mnt/wangchenglong/changkaiyan/internal_time_series}"
LCB_ROOT="${LCB_ROOT:-${PROJECT_ROOT}/LiveCodeBench}"
PYTHON_BIN="${PYTHON_BIN:-python}"

DATASET_PATH="${DATASET_PATH:-${PROJECT_ROOT}/deepscaler/data/test/livecodebench_v6.json}"
GENERATOR_MODEL="${GENERATOR_MODEL:-/mnt/wangchenglong/models/Qwen3-8B}"
VALUE_RUN="transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1"
VALUE_ROOT="${PROJECT_ROOT}/results/train/phase_predict/Qwen3-8B/${VALUE_RUN}"
VALUE_CHECKPOINT="${VALUE_CHECKPOINT:-${VALUE_ROOT}/best_model.pt}"
VALUE_METRICS="${VALUE_METRICS:-${VALUE_ROOT}/metrics.json}"
RESULT_ROOT="${RESULT_ROOT:-${PROJECT_ROOT}/results/eval/best_of_n_prms/Qwen3-8B}"

QWEN_PRM_MODEL="${QWEN_PRM_MODEL:-/mnt/wangchenglong/changkaiyan/models/Qwen2.5-Math-PRM-7B}"
FOVER_PRM_MODEL="${FOVER_PRM_MODEL:-/mnt/wangchenglong/changkaiyan/models/Qwen-2.5-7B-FoVer-PRM-2026}"
VERSA_PRM_MODEL="${VERSA_PRM_MODEL:-/mnt/wangchenglong/changkaiyan/models/VersaPRM}"
RLHFLOW_DEEPSEEK_MODEL="${RLHFLOW_DEEPSEEK_MODEL:-/mnt/wangchenglong/changkaiyan/models/RLHFlow-PRM-Deepseek-8B}"
RLHFLOW_MISTRAL_MODEL="${RLHFLOW_MISTRAL_MODEL:-/mnt/wangchenglong/changkaiyan/models/RLHFlow-PRM-Mistral-8B}"
MATH_SHEPHERD_MODEL="${MATH_SHEPHERD_MODEL:-/mnt/wangchenglong/changkaiyan/models/math-shepherd-mistral-7b-prm}"

# Format: num_segments entropy_threshold gpu_layout
PHASE_CONFIGS=(
  "8 0.8 0,1;2,3;4,5"
  "12 0.8 6,7;8,9;10,11"
  "12 1.2 12,13;14,15;16,17"
)

BASELINES=(
  transformer
  qwen_math_prm
  fover_prm
  versa_prm
  rlhflow_deepseek_prm
  rlhflow_mistral_prm
  math_shepherd_prm
)

baseline_output_name() {
  case "$1" in
    transformer) echo "Qwen3-8B_deepscaler5000_${VALUE_RUN}" ;;
    qwen_math_prm) echo "Qwen2.5-Math-PRM-7B_phases" ;;
    fover_prm) echo "Qwen-2.5-7B-FoVer-PRM-2026_phases" ;;
    versa_prm) echo "VersaPRM_phases" ;;
    rlhflow_deepseek_prm) echo "RLHFlow-PRM-Deepseek-8B_phases" ;;
    rlhflow_mistral_prm) echo "RLHFlow-PRM-Mistral-8B_phases" ;;
    math_shepherd_prm) echo "Math-Shepherd-PRM-7B_phases" ;;
    *) echo "Unknown baseline: $1" >&2; return 2 ;;
  esac
}

run_one() {
  local baseline="$1"
  local num_segments="$2"
  local entropy_threshold="$3"
  local gpu_layout="$4"
  local output_name output_dir log_path

  output_name="$(baseline_output_name "${baseline}")" || return
  output_dir="${RESULT_ROOT}/livecodebench_v6_${num_segments}_${entropy_threshold}_40960/${output_name}"
  log_path="${output_dir}/run.log"
  mkdir -p "${output_dir}"

  local common_args=(
    -m lcb_runner.runner.main
    --generation_backend transformer_bon
    --scenario codegeneration
    --dataset_source local
    --local_dataset_path "${DATASET_PATH}"
    --max_tokens 40960
    --evaluate
    --bon_model_path "${GENERATOR_MODEL}"
    --bon_model_repr "Qwen3-8B-${baseline}-segments${num_segments}-entropy${entropy_threshold}"
    --bon_output_dir "${output_dir}"
    --bon_enable_thinking true
    --bon_N 8
    --ns 1 2 4 8
    --bon_transformer_type causal
    --bon_scoring_batch_size 128
    --bon_candidate_batch_size 1
    --bon_max_tokens 40960
    --bon_max_model_len 40960
    --bon_tensor_parallel_size 2
    --bon_gpus "${gpu_layout}"
    --bon_vllm_enforce_eager
    --bon_gpu_memory_utilization 0.98
    --bon_phase_partition_algorithm original
    --bon_num_segments "${num_segments}"
    --bon_entropy_threshold "${entropy_threshold}"
    --bon_resume
    --continue_existing_with_eval
  )

  local scorer_args=()
  case "${baseline}" in
    transformer)
      scorer_args=(
        --bon_scoring_backend transformer
        --bon_checkpoint_path "${VALUE_CHECKPOINT}"
        --bon_training_metrics_json "${VALUE_METRICS}"
        --bon_value_device "${gpu_layout}"
      )
      ;;
    qwen_math_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${QWEN_PRM_MODEL}"
        --bon_prm_name qwen2.5-math-prm-7b
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 500000
        --bon_prm_phase_marker "<extra_0>"
        --bon_prm_trust_remote_code
      )
      ;;
    fover_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${FOVER_PRM_MODEL}"
        --bon_prm_name qwen-2.5-7b-fover-prm-2026
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 70960
        --bon_prm_trust_remote_code
      )
      ;;
    versa_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${VERSA_PRM_MODEL}"
        --bon_prm_name versa-prm
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 500000
        --bon_prm_trust_remote_code
      )
      ;;
    rlhflow_deepseek_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${RLHFLOW_DEEPSEEK_MODEL}"
        --bon_prm_name rlhflow-llama3.1-8b-prm-deepseek-data
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 70960
        --bon_prm_trust_remote_code
      )
      ;;
    rlhflow_mistral_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${RLHFLOW_MISTRAL_MODEL}"
        --bon_prm_name rlhflow-llama3.1-8b-prm-mistral-data
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 500000
        --bon_prm_trust_remote_code
      )
      ;;
    math_shepherd_prm)
      scorer_args=(
        --bon_scoring_backend prm
        --bon_prm_model_path "${MATH_SHEPHERD_MODEL}"
        --bon_prm_name math-shepherd-mistral-7b-prm
        --bon_prm_gpus "${gpu_layout}"
        --bon_prm_tensor_parallel_size 2
        --bon_prm_dtype float16
        --bon_prm_max_length 500000
        --bon_prm_positive_token "+"
        --bon_prm_phase_marker "ки"
        --bon_prm_trust_remote_code
      )
      ;;
    *)
      echo "Unknown baseline: ${baseline}" >&2
      return 2
      ;;
  esac

  echo "[$(date '+%F %T')] START baseline=${baseline} segments=${num_segments} entropy=${entropy_threshold} GPUs=${gpu_layout} (DP=3, TP=2)"
  echo "Log: ${log_path}"
  (
    cd "${LCB_ROOT}" || exit 1
    "${PYTHON_BIN}" "${common_args[@]}" "${scorer_args[@]}"
  ) 2>&1 | tee "${log_path}"
}

run_baseline_grid() {
  local baseline="$1"
  local -a pids=()
  local -a labels=()
  local config num_segments entropy_threshold gpu_layout
  local failed=0

  echo
  echo "========== ${baseline}: launching three phase configurations =========="
  for config in "${PHASE_CONFIGS[@]}"; do
    read -r num_segments entropy_threshold gpu_layout <<< "${config}"
    run_one "${baseline}" "${num_segments}" "${entropy_threshold}" "${gpu_layout}" &
    pids+=("$!")
    labels+=("segments=${num_segments},entropy=${entropy_threshold},GPUs=${gpu_layout},DP=3,TP=2")
  done

  for index in "${!pids[@]}"; do
    if wait "${pids[$index]}"; then
      echo "[OK] ${baseline} ${labels[$index]}"
    else
      echo "[FAILED] ${baseline} ${labels[$index]}" >&2
      failed=1
    fi
  done
  return "${failed}"
}

main() {
  local baseline
  local overall_status=0

  if [[ ! -d "${LCB_ROOT}" ]]; then
    echo "LiveCodeBench directory does not exist: ${LCB_ROOT}" >&2
    return 2
  fi
  if [[ ! -f "${DATASET_PATH}" ]]; then
    echo "Dataset does not exist: ${DATASET_PATH}" >&2
    return 2
  fi

  for baseline in "${BASELINES[@]}"; do
    if ! run_baseline_grid "${baseline}"; then
      overall_status=1
    fi
  done

  if (( overall_status != 0 )); then
    echo "One or more LiveCodeBench runs failed. Check each output directory's run.log." >&2
  else
    echo "All LiveCodeBench phase-grid runs completed successfully."
  fi
  return "${overall_status}"
}

main "$@"

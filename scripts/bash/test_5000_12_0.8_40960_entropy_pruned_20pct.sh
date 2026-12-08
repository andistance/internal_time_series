#!/usr/bin/env bash
set -euo pipefail

# Each checkpoint has its own script. Run these model scripts sequentially; tasks within a script run concurrently.
# Run from the parent directory of internal_time_series.
# Resolve paths relative to this file so data/output paths stay valid.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."


# Set your absolute model path and 16 distinct physical GPU IDs before launch.
MODEL_PATH="${MODEL_PATH:-/mnt/wangchenglong/models/Qwen3-8B}"
EVAL_GPUS="${EVAL_GPUS:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
IFS=',' read -r -a EVAL_GPU_IDS <<< "$EVAL_GPUS"
[[ ${#EVAL_GPU_IDS[@]} -eq 16 ]] || { echo 'EVAL_GPUS requires exactly 16 GPUs' >&2; exit 2; }
declare -A used_gpus=()
for gpu in "${EVAL_GPU_IDS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && -z "${used_gpus[$gpu]+yes}" ]] || { echo 'GPU IDs must be numeric and unique' >&2; exit 2; }
  used_gpus[$gpu]=1
done

LOG_DIR="internal_time_series/results/eval/logs/$(basename -- "${BASH_SOURCE[0]}" .sh)/$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p -- "$LOG_DIR"
pids=()
task_names=()

run_on_gpu() {
  local task_name="$1"
  local gpu_id="$2"
  shift 2
  # The parent sees assigned physical GPUs as cuda:0[,1]. The --gpus arguments below
  # also use physical IDs because Python workers reset CUDA_VISIBLE_DEVICES.
  CUDA_VISIBLE_DEVICES="$gpu_id" "$@" >"${LOG_DIR}/${task_name}.log" 2>&1 &
  pids+=("$!")
  task_names+=("$task_name")
  printf 'Started %s on GPU %s, log: %s/%s.log\n' \
    "$task_name" "$gpu_id" "$LOG_DIR" "$task_name"
}


# aime
run_on_gpu aime "${EVAL_GPU_IDS[0]},${EVAL_GPU_IDS[1]}" python -u internal_time_series/scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py \
  --input_json internal_time_series/deepscaler/data/test/aime.json \
  --model_path "$MODEL_PATH" \
  --checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/aime_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --transformer_type "causal" \
  --transformer_signal entropy \
  --useless_token_percent 20 \
  --transformer_useless_token_percent 20 \
  --value_device "cuda:0" \
  --scoring_batch_size 128 \
  --N 8 \
  --batch_size 1 \
  --max_tokens 40960 \
  --max_model_len 40960 \
  --gpus "${EVAL_GPU_IDS[0]};${EVAL_GPU_IDS[1]}" \
  --tensor_parallel_size 1 \
  --vllm_enforce_eager \
  --gpu_memory_utilization 0.98 \
  --phase_partition_algorithm original \
  --num_segments 12 \
  --entropy_threshold 0.8 \
  --ns 1 2 4 8 \
  --resume


# math
run_on_gpu math "${EVAL_GPU_IDS[2]},${EVAL_GPU_IDS[3]}" python -u internal_time_series/scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py \
  --input_json internal_time_series/deepscaler/data/test/math.json \
  --model_path "$MODEL_PATH" \
  --checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/math_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --transformer_type "causal" \
  --transformer_signal entropy \
  --useless_token_percent 20 \
  --transformer_useless_token_percent 20 \
  --value_device "cuda:0" \
  --scoring_batch_size 128 \
  --N 8 \
  --batch_size 8 \
  --max_tokens 40960 \
  --max_model_len 40960 \
  --tensor_parallel_size 1 \
  --gpus "${EVAL_GPU_IDS[2]};${EVAL_GPU_IDS[3]}" \
  --gpu_memory_utilization 0.98 \
  --vllm_enforce_eager \
  --phase_partition_algorithm original \
  --num_segments 12 \
  --entropy_threshold 0.8 \
  --ns 1 2 4 8 \
  --resume


# GPQA Diamond
run_on_gpu gpqa_diamond "${EVAL_GPU_IDS[4]},${EVAL_GPU_IDS[5]}" python -u internal_time_series/GPQA/baselines/run_transformer_bon_multi_signal.py \
  --dataset_source local \
  --local_dataset_path internal_time_series/deepscaler/data/test/gpqa_diamond.json \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/gpqa_diamond_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[4]};${EVAL_GPU_IDS[5]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_entropy_chunk_size 16 \
  --bon_resume


# calendar
run_on_gpu calendar "${EVAL_GPU_IDS[6]},${EVAL_GPU_IDS[7]}" python -u internal_time_series/NaturalPlan/run_transformer_bon_multi_signal.py --benchmark calendar \
  --input_json internal_time_series/deepscaler/data/test/calendar.json \
  --model_path "$MODEL_PATH" \
  --checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/calendar_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --transformer_type "causal" \
  --transformer_signal entropy \
  --useless_token_percent 20 \
  --transformer_useless_token_percent 20 \
  --value_device "cuda:0" \
  --scoring_batch_size 128 \
  --batch_size 8 \
  --max_tokens 40960 \
  --max_model_len 40960 \
  --gpus "${EVAL_GPU_IDS[6]};${EVAL_GPU_IDS[7]}" \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization 0.98 \
  --phase_partition_algorithm original \
  --num_segments 12 \
  --entropy_threshold 0.8 \
  --BoN_N 8 \
  --ns 1 2 4 8 \
  --vllm_enforce_eager \
  --resume


# meeting
run_on_gpu meeting "${EVAL_GPU_IDS[8]},${EVAL_GPU_IDS[9]}" python -u internal_time_series/NaturalPlan/run_transformer_bon_multi_signal.py --benchmark meeting \
  --input_json internal_time_series/deepscaler/data/test/meeting.json \
  --model_path "$MODEL_PATH" \
  --checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/meeting_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --transformer_type "causal" \
  --transformer_signal entropy \
  --useless_token_percent 20 \
  --transformer_useless_token_percent 20 \
  --value_device "cuda:0" \
  --scoring_batch_size 128 \
  --batch_size 8 \
  --max_tokens 40960 \
  --max_model_len 40960 \
  --gpus "${EVAL_GPU_IDS[8]};${EVAL_GPU_IDS[9]}" \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization 0.98 \
  --phase_partition_algorithm original \
  --num_segments 12 \
  --entropy_threshold 0.8 \
  --BoN_N 8 \
  --ns 1 2 4 8 \
  --vllm_enforce_eager \
  --resume


# trip
run_on_gpu trip "${EVAL_GPU_IDS[10]}" python -u internal_time_series/NaturalPlan/run_transformer_bon_multi_signal.py --benchmark trip \
  --input_json internal_time_series/deepscaler/data/test/trip.json \
  --model_path "$MODEL_PATH" \
  --checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/trip_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --transformer_type "causal" \
  --transformer_signal entropy \
  --useless_token_percent 20 \
  --transformer_useless_token_percent 20 \
  --value_device "cuda:0" \
  --scoring_batch_size 128 \
  --batch_size 8 \
  --max_tokens 40960 \
  --max_model_len 40960 \
  --gpus "${EVAL_GPU_IDS[10]}" \
  --tensor_parallel_size 1 \
  --gpu_memory_utilization 0.98 \
  --phase_partition_algorithm original \
  --num_segments 12 \
  --entropy_threshold 0.8 \
  --BoN_N 8 \
  --ns 1 2 4 8 \
  --vllm_enforce_eager \
  --resume


# logical_deduction_five_objects
run_on_gpu logical_deduction_five_objects "${EVAL_GPU_IDS[11]}" python -u internal_time_series/BBH/run_transformer_bon_multi_signal.py \
  --data_dir internal_time_series/deepscaler/data/test \
  --description_dir internal_time_series/BBH/cot_zeroshot \
  --tasks logical_deduction_five_objects \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/logical_deduction_five_objects_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_enable_thinking true \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[11]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_resume


# tracking_shuffled_objects_five_objects
run_on_gpu tracking_shuffled_objects_five_objects "${EVAL_GPU_IDS[12]}" python -u internal_time_series/BBH/run_transformer_bon_multi_signal.py \
  --data_dir internal_time_series/deepscaler/data/test \
  --description_dir internal_time_series/BBH/cot_zeroshot \
  --tasks tracking_shuffled_objects_five_objects \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/tracking_shuffled_objects_five_objects_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_enable_thinking true \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[12]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_resume


# causal_judgement
run_on_gpu causal_judgement "${EVAL_GPU_IDS[13]}" python -u internal_time_series/BBH/run_transformer_bon_multi_signal.py \
  --data_dir internal_time_series/deepscaler/data/test \
  --description_dir internal_time_series/BBH/cot_zeroshot \
  --tasks causal_judgement \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/causal_judgement_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_enable_thinking true \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[13]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_resume


# temporal_sequences
run_on_gpu temporal_sequences "${EVAL_GPU_IDS[14]}" python -u internal_time_series/BBH/run_transformer_bon_multi_signal.py \
  --data_dir internal_time_series/deepscaler/data/test \
  --description_dir internal_time_series/BBH/cot_zeroshot \
  --tasks temporal_sequences \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/temporal_sequences_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[14]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_resume


# web_of_lies
run_on_gpu web_of_lies "${EVAL_GPU_IDS[15]}" python -u internal_time_series/BBH/run_transformer_bon_multi_signal.py \
  --data_dir internal_time_series/deepscaler/data/test \
  --description_dir internal_time_series/BBH/cot_zeroshot \
  --tasks web_of_lies \
  --bon_model_path "$MODEL_PATH" \
  --bon_checkpoint_path internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/best_model.pt \
  --bon_training_metrics_json internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.json \
  --bon_output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/web_of_lies_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 \
  --bon_enable_thinking true \
  --bon_N 8 \
  --ns 1 2 4 8 \
  --bon_transformer_type "causal" \
  --bon_transformer_signal entropy \
  --bon_useless_token_percent 20 \
  --bon_transformer_useless_token_percent 20 \
  --bon_value_device "cuda:0" \
  --bon_scoring_batch_size 128 \
  --bon_candidate_batch_size 8 \
  --bon_max_tokens 40960 \
  --bon_max_model_len 40960 \
  --bon_tensor_parallel_size 1 \
  --bon_gpus "${EVAL_GPU_IDS[15]}" \
  --bon_vllm_enforce_eager \
  --bon_gpu_memory_utilization 0.98 \
  --bon_phase_partition_algorithm original \
  --bon_num_segments 12 \
  --bon_entropy_threshold 0.8 \
  --bon_resume

# All commands have been launched; wait for every task and report failures.
exit_status=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    printf 'Completed %s\n' "${task_names[$i]}"
  else
    task_status=$?
    printf 'FAILED %s (exit %s), log: %s/%s.log\n' \
      "${task_names[$i]}" "$task_status" "$LOG_DIR" "${task_names[$i]}" >&2
    exit_status=1
  fi
done
exit "$exit_status"

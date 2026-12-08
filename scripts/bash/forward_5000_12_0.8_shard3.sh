#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."

MODEL_PATH="${MODEL_PATH:-/mnt/wangchenglong/models/Qwen3-8B}"
FORWARD_GPUS="${FORWARD_GPUS:-0;1;2;3}"
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard3_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard3_total40/steps_labeled.jsonl --model_path "$MODEL_PATH" --output_dir internal_time_series/data/train/deepscaler_phases_12_0.8_8192_multi_signal/Qwen3-8B/shard3_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "$FORWARD_GPUS" --tensor_parallel_size 1 "$@"

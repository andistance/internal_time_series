#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."

# Scalar sigmoid classifier, unpruned entropy, BCE=0.8, ranking=0.2.
CUDA_VISIBLE_DEVICES=31 python internal_time_series/scripts/1_train_transformer_entropy_binary_bce_ranking_scalar_head.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce0.8_ranking0.2_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

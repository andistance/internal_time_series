#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."

# Scalar training script: HYBRID_BCE_WEIGHT=1.0, HYBRID_PAIRWISE_WEIGHT=0.0.
CUDA_VISIBLE_DEVICES=31 python internal_time_series/scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/transformer_prob_multi_dim_causal_bce_hard_label_scalar_head_l8_h12_d384_dffn1536_6000_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

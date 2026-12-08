#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/../../.."

# entropy，剪枝 20%; loss weights are set only in this process; existing Python files are unchanged.
TRAIN_GPU="${TRAIN_GPU:-15}"
CUDA_VISIBLE_DEVICES="$TRAIN_GPU" python - internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py HYBRID_ABSOLUTE_WEIGHT 0.8 0.2 --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192_multi_signal/Qwen3-8B/steps_labeled_1-5040_entropy_pruned_20pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_entropy_pruned_20pct_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 --dropout 0.25 --lr 1e-6 --batch_size 1 <<'PY'
from importlib import import_module
from pathlib import Path
import sys
script,key,absolute,pairwise=sys.argv[1:5]
sys.path.insert(0,str(Path(script).resolve().parents[1]))
training=import_module('scripts.'+Path(script).stem)
setattr(training,key,float(absolute))
training.HYBRID_PAIRWISE_WEIGHT=float(pairwise)
sys.argv=[script,*sys.argv[5:]]
training.main()
PY

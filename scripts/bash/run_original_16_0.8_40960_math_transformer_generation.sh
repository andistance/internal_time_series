#!/usr/bin/env bash
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export RAYON_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# aime
python internal_time_series/scripts/3_best_of_n_via_phases_scores_qwen.py --input_json internal_time_series/deepscaler/data/test/aime.json --model_path /mnt/wangchenglong/models/Qwen3-8B --checkpoint_path internal_time_series/results/train/phase_predict/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/best_model.pt --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/aime_16_0.8_40960/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1 --training_metrics_json internal_time_series/results/train/phase_predict/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/metrics.json --transformer_type "causal" --value_device "cuda:1" --scoring_batch_size 256 --N 8 --batch_size 1 --max_tokens 40960 --max_model_len 40960 --gpus "0;1;2;3;4;5;6;7;8;9;10;11;12;13;14;15" --tensor_parallel_size 1 --vllm_enforce_eager --gpu_memory_utilization 0.98 --phase_partition_algorithm original --num_segments 16 --entropy_threshold 0.8 --ns 1 2 4 8 --resume

# Math500
python internal_time_series/scripts/3_best_of_n_via_phases_scores_qwen.py --input_json internal_time_series/deepscaler/data/test/math.json --model_path /mnt/wangchenglong/models/Qwen3-8B --checkpoint_path internal_time_series/results/train/phase_predict/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/best_model.pt --output_dir internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/math_16_0.8_40960/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1 --training_metrics_json internal_time_series/results/train/phase_predict/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/metrics.json --transformer_type "causal" --value_device "0,1,2,3" --scoring_batch_size 256 --N 8 --batch_size 8 --max_tokens 40960 --max_model_len 40960 --tensor_parallel_size 1 --gpus "0;1;2;3;4;5;6;7;8;9;10;11;12;13;14;15" --gpu_memory_utilization 0.98 --vllm_enforce_eager --phase_partition_algorithm original --num_segments 16 --entropy_threshold 0.8 --ns 1 2 4 8 --resume

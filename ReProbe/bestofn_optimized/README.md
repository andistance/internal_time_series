## Optimized offline Best-of-N evaluation

1. Generate texts using `synthetic_dataset_generation/run_generate_texts.py`:

```bash
python -m synthetic_dataset_generation.run_generate_texts \
  --dataset-path rediska0123/test_math_no_prm800k_Qwen3-8B --dataset-split train \
  --model-path Qwen/Qwen3-8B \
  --save-path ./test_math_no_prm800k_Qwen3-8B_texts \
  --n-samples-per-input 32 --batch-size 8 --max-new-tokens 256 
```

2. Score texts with UHead and unsupervised baselines:

```bash
python -m bestofn_optimized.run_uhead \
  --dataset-path local,./test_math_no_prm800k_Qwen3-8B_texts \
  --model-path Qwen/Qwen3-8B \
  --uhead-path JingweiNi/uhead_claim_Qwen3-8B_fixed_prm_layer1_dim512_head16_e5_lr5e-4_pos3 \
  --save-path ./test_math_no_prm800k_Qwen3-8B_texts_uhead \
  --save-every 50 --batch-size 10
```

3. Score texts with all PRMs:

```bash
python -m bestofn_optimized.run_prm \
  --dataset-path local,./test_math_no_prm800k_Qwen3-8B_texts_uhead \
  --model-path Qwen/Qwen3-8B \
  --save-path ./test_math_no_prm800k_Qwen3-8B_texts_uhead_prm \
  --save-every 50
```

4. DeepSeek annotation

```bash
python -m bestofn_optimized.deepseek_annotation \
  --dataset-path local,./test_math_no_prm800k_Qwen3-8B_texts_uhead_prm \
  --save-path ./test_math_no_prm800k_Qwen3-8B_texts_uhead_prm_annotated \
  --prompt-file configs/qwen3_prompt_general.txt --n-threads 16
```

5. Visualize results: `bestofn_optimized/plot_bon_results.ipynb`

## Phase-level UHead scoring of existing JSONL rollouts

`run_phase_uhead_bon` replays already generated Qwen3 responses with
teacher-forcing, scores every supplied step with a ReProbe UHead, uses only
steps whose `phase_frontier` is `2` as phase endpoints, and evaluates all of
`product`, `min`, `mean`, and `last` for every requested Best-of-N size.

The prompt is intentionally fixed to the generation setup used by
`build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py`:
the Qwen3 chat template, its `PROMPT_SUFFIX`, `add_generation_prompt=True`, and
`enable_thinking=True`.

```bash
python -m bestofn_optimized.run_phase_uhead_bon \
  --summary_jsonl /path/to/summary.jsonl \
  --steps_jsonl /path/to/steps.jsonl \
  --model_path Qwen/Qwen3-8B \
  --uhead_path JingweiNi/uhead_claim_Qwen3-8B_fixed_prm_layer1_dim512_head16_e5_lr5e-4_pos3 \
  --output_dir /path/to/reprobe_results \
  --N 8 --ns 1 2 4 8 \
  --gpus "0,1;2,3" --tensor_parallel_size 2 \
  --dtype bfloat16 --cache_dtype float16 \
  --uhead_claim_batch_size 1 \
  --uhead_attention_query_chunk_size 64 \
  --resume
```

Semicolons in `--gpus` separate independent data-parallel replicas; commas
list the GPUs used by one model-parallel/Transformers-TP group.  Each rollout
has independent Forward and UHead score caches under
`output_dir/_reprobe_cache`.  Resume checks every `(sample_idx, sequence_idx)`
key separately, so a cached later rollout never causes an uncached earlier
rollout to be skipped.

Final outputs match the phase-PRM evaluator: `summary.jsonl`, `steps.jsonl`,
`phase_scores_checkpoint.jsonl`, `metrics.csv`, `details_<n>.csv`, and
`metrics.png`.  UHead logits are converted to quality scores with
`1 - sigmoid(logit)` before phase aggregation because the native UHead value is
an uncertainty/error probability.

Claim-UHead scoring uses mathematically equivalent full-key attention with a
bounded query chunk. It never truncates the rollout: every query still attends
to every unmasked key/value, but the temporary attention workspace is
`query_chunk_size * sequence_length` instead of `sequence_length ** 2`. For
very long rollouts, reduce `--uhead_attention_query_chunk_size` from 64 to 32
or 16. This changes speed and peak VRAM, not the scoring definition.

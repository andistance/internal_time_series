
<p align="center">
  <img src="image/logo.jpg" width="500px"/>
</p>


# Local extension: discriminative PRMs and trained Transformer

Run the existing `evaluation.py` entry point from this `DeltaBench` directory,
using the Python 3 environment for `scripts/transformer_bon`. Keep the sibling
`Mr-Ben` directory and workspace `scripts` package: this extension directly
reuses `Mr-Ben/script/discriminative.py` so its PRM protocols, checkpoint loading,
confidence alignment, Transformer features/normalization and first-failure rule
remain identical. No GPU models are loaded in the default `critic` mode.

| Option | Meaning |
| --- | --- |
| `--eval_backend critic` | Original generative critic (default). |
| `--eval_backend prm` | Registered local discriminative PRM. |
| `--eval_backend transformer` | Trained confidence-trajectory Transformer. |
| `--eval_backend transformer_multi_signal` | Transformer using the existing multi-signal feature pipeline. |
| `--eval_backend rlhflow` | MR-Ben's greedy one-token `+/-` API protocol. |
| `--samples_per_subset N` | Randomly select up to N samples per `task_l1` subset, without replacement; 0 means all. Applies to every backend. |
| `--sample_seed 42` | Independent reproducible sampling per subset, retaining source order. |
| `--step_threshold 0.5` | PRM/Transformer scores strictly above the threshold pass; the first section at or below it fails. |
| `--call_modelname NAME` | Original result filename model name; use a filename-safe alias for local models. |
| `--eval_model_name PATH` | PRM weights/API model; defaults to `call_modelname`. |
| `--overwrite` | Ignore existing local scores and recompute selected samples. |

The subsets are `math`, `code`, `Physics&Chemistry&Biology`, and `general`.
Sampling counts complete problem/CoT samples, not sections. A request above a
subset's size selects the whole subset. With the same seed, sampling matches
MR-Ben's independently seeded selection rule.

Each **whole original section** is supplied as one scoring unit. Blank lines,
code indentation, and multiple steps inside a section do not create new scoring
units. Input section numbers are retained; human annotations, reference answers,
and `error_step` never enter discriminative scoring. PRMs receive the ordered
section sequence using their existing input builders and separators. The
Transformer teacher-forces the section text with `--confidence_model_path`,
aligns token probability confidence to sections, and reuses the original
single-signal features, normalization, and checkpoint forward. The original
`transformer` backend does not use the multi-signal pipeline; select
`transformer_multi_signal` below for that. Neither backend generates another answer. Inputs that
exceed `--max_scoring_length` or have missing scores fail rather than silently
truncating sections.

As in MR-Ben, select the **first** score `<= step_threshold` in input order,
not the lowest score. Emit that single section as `Error Section Number`, or
`Conclusion: no error` when all pass. RLHFlow API mode uses the first response
not beginning with `+`, may stop there, and ignores `step_threshold`.

Everything after this prediction uses DeltaBench's existing implementation:

- `reason_unuseful_section_numbers` union `reason_error_section_numbers` is the
  target set, not only reasoning errors or their earliest occurrence.
- `parse_output` and its original filtering by the maximum target section are
  retained, including its behavior of dropping predictions after that section.
- Original per-sample and macro/micro P/R/F1 remain; no MR-Score, first-error
  accuracy column, Z-score threshold, or HitRate metric is introduced.
- Local models supply a singleton error set, so multiple target errors can limit
  recall even when the predicted first error is correct.
- Paths remain `evaluation/<dataset>_<call_modelname>.jsonl` and the matching
  `.csv`, relative to the working directory. The directory is created if absent.
  JSONL sample fields and CSV columns are unchanged. The existing raw text fields
  (`critic`/`all_info`) include section scores and a configuration fingerprint;
  explanations say `Not provided (discriminative model).`, and `token_info` is `{}`.

Successful local scores are restored only for matching input samples and scoring
configurations, while metrics are recomputed against current labels. Changed
model/threshold/checkpoint settings at the same output path are rejected before
overwriting; use a different `call_modelname` or `--overwrite`. A sampled rerun
saves only its selected samples at the original paths. Local scorers persist
across samples and close on completion or failure. PRM `--scoring_device` also
retains MR-Ben's GPU-group syntax (`"0;1"` for replicas, `"0,1;2,3"` for two
replicas each sharded across two GPUs).

Local PRM example (from `DeltaBench`):

```bash
python evaluation.py --dataset Deltabench_v1 --call_modelname qwen-prm \
  --eval_backend prm --prm_name qwen2.5-math-prm-7b \
  --eval_model_name /models/Qwen2.5-Math-PRM-7B \
  --samples_per_subset 100 --sample_seed 42 --step_threshold 0.5 \
  --scoring_device cuda:0 --trust_remote_code
```

The same registry supports `fover`, `versa`, `math-shepherd`,
`rlhflow-deepseek`, and `rlhflow-mistral` via `--prm_name` and matching weights.
Use the existing model environment and optional backend dependencies.

Trained Transformer example:

```bash
python evaluation.py --dataset Deltabench_v1 --call_modelname my-transformer \
  --eval_backend transformer \
  --checkpoint_path /checkpoints/experiment/best_model.pt \
  --training_metrics_json /checkpoints/experiment/metrics.json \
  --confidence_model_path /models/Qwen3-8B --enable_thinking false \
  --value_device cuda:0 --scoring_device cuda:1 \
  --samples_per_subset 100 --sample_seed 42 --step_threshold 0.5
```

Match the confidence language model and training metadata to the checkpoint.
`--training_metrics_json` may be omitted when the existing runtime can infer it.
`--transformer_type`, `--fold_index`, and `--legacy_script_path` pass through to
the existing checkpoint runtime. `--confidence_chunk_size` defaults to 256 and
`--max_scoring_length` to 16384, as in MR-Ben.

Multi-signal Transformer example (from `DeltaBench`):

```bash
python evaluation_multi_signal.py --dataset Deltabench_v1 --call_modelname my-entropy-transformer \
  --transformer_signal entropy \
  --checkpoint_path /checkpoints/entropy/best_model.pt \
  --training_metrics_json /checkpoints/entropy/metrics.json \
  --confidence_model_path /models/Qwen3-8B --enable_thinking false \
  --value_device cuda:0 --scoring_device cuda:1 \
  --samples_per_subset 100 --sample_seed 42 --step_threshold 0.5
```

This is equivalent to `python evaluation.py --eval_backend transformer_multi_signal`
with the same arguments. Choose `--transformer_signal entropy`, `logit`, or
`prob` (`gprob` is an alias of `prob`). Each invocation uses **one signal and its
matching checkpoint/normalization**, as in `transformer_bon_multi_signal`; this
does not concatenate three signals into a new model input. Use a different
`call_modelname` for each experiment to keep the original result paths separate.

The adapter loads `3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py`
through the existing `transformer_bon` loader, then reuses its reference
`build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py`
forward/sampling implementation. Token `logit` is the selected token's normalized
log probability after temperature/nucleus filtering, rather than an unnormalized
LM-head logit. `prob`/`gprob` uses the geometric mean of token probabilities;
`entropy` and `logit` use arithmetic means. Token assignment retains the original
maximum character-overlap rule, with ties assigned to the earlier section.
The resulting section series uses the existing feature builder, checkpoint
normalization, and value-model forward.

`--forward_temperature 1 --forward_top_p 1 --forward_top_k 0` are the reference
service defaults (full-vocabulary entropy); match any changed forward settings
to training. The reference helper bounds LM-head projection with its existing
fixed chunk size. `--confidence_chunk_size` continues to apply only to the old
single-signal backend. Optional `--transformer_useless_token_percent P` (default
0) removes the globally lowest closing-marker attention scores using the
reference `ceil(N*P/100)` rule. Missing attention or a section left without valid
signal tokens raises an error instead of shifting or discarding sections.

For DeltaBench, all original sections are scored, including any content after
an embedded `</think>`; no entropy-based phase split or reasoning-span crop is
performed. A forced closing marker may be appended solely as an unscored
attention query, following the reference extraction design. The input length
check includes that marker. No additional solution is generated. The new
backend's cache fingerprint includes signal, pruning percentage, and forward
distribution settings; the old backends' fingerprints remain unchanged.
Section-level first-failure detection, target labels, filtering, sampling,
metrics, and saved JSONL/CSV paths/fields all use the same existing pipeline.

RLHFlow API example:

```bash
python evaluation.py --dataset Deltabench_v1 --call_modelname rlhflow-api \
  --eval_backend rlhflow --eval_model_name Llama3.1-8B-PRM-Mistral-Data \
  --eval_base_url http://localhost:8000/v1 --eval_api_key token-abc123 \
  --samples_per_subset 100 --sample_seed 42
```

Original critic invocation (uses `OPENAI_API_KEY` and `OPENAI_BASE_URL`):

```bash
python evaluation.py --dataset Deltabench_v1 --call_modelname gpt-4o-0806
```

Validation from the workspace root:

```bash
python -m unittest discover -s DeltaBench/tests -v
```

Tests check actual dataset section boundaries, per-subset sampling, first-error
decisions, all registry input builders, original label/filter semantics,
JSONL/CSV schema and paths, cache compatibility, and worker cleanup. Integration
tests use fake scores; they do not download weights or launch GPU inference.

# Overview



<p align="center">
  <img src="image/intro_longcot.png" width="800px"/>
</p>
<p align="center">
   🌐 <a href="https://openstellarteam.github.io/DeltaBench" target="_blank">Website</a> • 🤗 <a href="https://huggingface.co/datasets/OpenStellarTeam/DeltaBench" target="_blank">Hugging Face</a> • ⏬ <a href="#data" target="https://huggingface.co/datasets/OpenStellarTeam/DeltaBench/resolve/main/Deltabench_v1.jsonl?download=true">Data</a> •   📃 <a href="https://arxiv.org/abs/2502.19361" target="_blank">Paper</a> •  🖥️ <a href="https://github.com/OpenStellarTeam/DeltaBench" target="_blank">Github</a>
</p> 


## 💥 DeltaBench

**DeltaBench** is the first dataset to analyze the qualities of the long CoTs generated by o1-like models and evaluate the critique abilities to **D**etect **E**rror in Long Co**T** Re**A**soning of existing critic models and PRMs. Specifically, DeltaBench comprises 1,236 samples across diverse domains, including **Math**, **Programming**, **PCB** (physics, chemistry and biology), and **General Reasoning**. Each sample encompasses a problem, its corresponding long CoT solution, and comprehensive human annotations

 Please visit our [website](https://openstellarteam.github.io/xxx/) or check our [paper](https://arxiv.org/abs/2502.19361) for more details. 

<p align="center">
  <img src="image/main.png" width="700px"/>
</p>

## 🆕 News

- **[Soon]** We plan to release more of our labeled datasets, which will be available for training and research purposes. **Stay tuned** 🔥🔥🔥

- **\[2025.03.05\]** We have released the DeltaBench dataset 🤗[huggingface](https://huggingface.co/datasets/OpenStellarTeam/DeltaBench) 🚀🚀🚀.

  

## 💫 Introduction

* We introduce DeltaBench, the first dataset to analyze the qualities of the long CoTs generated by o1-like models and evaluate the critique abilities to **D**etect **E**rror in Long Co**T** Re**A**soning of existing critic models and PRMs. Specifically, in DeltaBench, we first collect a diverse collection of long CoTs generated by various o1-like models (i.e., QwQ, DeepSeek-R1, and Gemini-2.0 Flash Thinking) across different reasoning tasks such as **Math**, **Programming**, **PCB** (physics, chemistry and biology), and **General Reasoning**.
  Then, we divide each long COT into different sections, where each section denotes an independent subtask, as shown in Figure 1. 

<p align="center">
  <img src="image/crop_div_sections.png" width="700px"/>
  <figcaption style="text-align:center;">Figure 1: An example of dividing sections.</figcaption>
</p>
​	After that, each section includes the following tags:

* 1️⃣**Strategy Shift:** whether this section introduces a new method or strategy attempt. If a new strategy is introduced, the specific step is annotated.
* 2️⃣**Reasoning Usefulness:** whether the reasoning in this section is useful. 
* 3️⃣**Reasoning Correctness:** whether this section contains any errors. If an error is present, additional error-related fields are annotated, including the first step number at which the error occurs, explanation and correction.
* 4️⃣**Reflection Efficiency:** whether this section contains reflection and whether the reflection is correct. If reflection is present, the step at which the reflection begins is annotated.

<p align="center">
  <img src="image/human_annotation.png" width="800px"/>
</p>


## 📊 Leaderboard

<p align="center">
  <img src="image/exp.jpg" width="700px"/>
</p>


## ⚖️ Evals

The startup command is as follows: 

- Step 1: set your openai key in scripts/chinese_simpleqa_easy.py:

  ```
  os.environ["OPENAI_API_KEY"] = "replace your key here"
  os.environ["OPENAI_BASE_URL"] = "replace your key here"
  ```

- Step 2: run the eval script:

  ```
  python evaluation.py <model_name>
  ```


  

## 📜 Citation

Please cite our paper if you use our dataset.

```
@misc{he2025largelanguagemodelsdetect,
      title={Can Large Language Models Detect Errors in Long Chain-of-Thought Reasoning?}, 
      author={Yancheng He and Shilong Li and Jiaheng Liu and Weixun Wang and Xingyuan Bu and Ge Zhang and Zhongyuan Peng and Zhaoxiang Zhang and Zhicheng Zheng and Wenbo Su and Bo Zheng},
      year={2025},
      eprint={2502.19361},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2502.19361}, 
}
```


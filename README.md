# 推理轨迹数据构造

当前实验：测试六个 PRM 在 `40960` 长度下，按 step 划分的 Best-of-N 效果。先下载模型和旧实验中可复用的中间结果，再按 1.2.1 的步骤运行评测。数据构造相关说明保留在 1.3～1.5，历史实验流程见 README 备份。

## 1. 安装、运行与使用说明

### 1.1 配置环境并下载代码

在 **CUDA 12.2、已安装 Conda 的 Linux 服务器**上，将项目根目录的 `requirements.txt` 放到服务器当前工作目录，然后依次执行：

```bash
# 创建 Python 3.12.8 环境，其他库全部通过 pip 安装。
conda create -n internal_time_series python=3.12.8 -y
conda activate internal_time_series
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu118

# 下载代码，最后停在仓库上一级目录，后续命令都在这里执行。
git clone https://github.com/andistance/internal_time_series.git
cd internal_time_series
cd ..
```

清单固定了 `torch==2.6.0+cu118`，额外索引用于下载该构建，见 [PyTorch 安装说明](https://docs.pytorch.org/get-started/previous-versions/)。CUDA 12.2 描述的是服务器环境，不会自动改变清单中的包版本；PyTorch 与 vLLM 的 CUDA 构建仍需匹配。这里未实际安装或验证目标服务器环境。

### 1.2 PRM评测准备与运行

下面在 Linux 服务器上操作，使用 1.1 中准备好的 Python 环境。所有命令都写成单行，按顺序运行即可。

#### 1.2.1 测试各PRM在40960长度下的step划分Best-of-N效果

本次使用 Qwen3-8B 生成回答，按 step 划分，再用六个 PRM 分别打分，比较 Best-of-N 的效果。生成长度和上下文长度均设置为 `40960`。先准备模型和旧实验结果，再启动评测。

**（1）登录 ModelScope**

如果还没有安装 ModelScope，先运行：
```bash
python -m pip install modelscope
```
之后，登录 ModelScope 以访问私有仓库，把下面的占位符换成你自己的 token：
```bash
modelscope login --token "你的ModelScope_token"
```
**（2）下载六个PRM和Llama-PRM800K**

把下面每条命令的 `--local_dir "{local_base_path}"` 都换成你想保存模型的真实绝对路径。例如填 `/data/prm`，Qwen2.5-Math-PRM-7B 就会下载到 `/data/prm/models/Qwen2.5-Math-PRM-7B/`。
VersaPRM 是在 Llama-PRM800K 上训练的 LoRA，两个都要下载，因此这里一共是七条下载命令。
```bash
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/Qwen2.5-Math-PRM-7B/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/Qwen-2.5-7B-FoVer-PRM-2026/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/VersaPRM/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/RLHFlow-PRM-Deepseek-8B/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/RLHFlow-PRM-Mistral-8B/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/math-shepherd-mistral-7b-prm/**"
modelscope download --dataset andistance/internal_time_series --local_dir "{local_base_path}" --include "models/Llama-PRM800K/**"
```
**（3）下载评测需要的Transformer checkpoint**

这次虽然只评测六个 PRM baseline，但评测程序仍会检查 Bash 中指定的 Transformer checkpoint 是否存在。先把命令行切换到 `internal_time_series` 仓库的上一级目录，再运行下面的命令，将该 checkpoint 下载到对应的位置。
```bash
modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "results/train/phase_predict/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**"
```
**（4）下载旧实验中可复用的中间结果**

下载完成后，旧结果会保存在 `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/` 下各数据集的 `_12_0.8` 目录中。
```bash
modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "results/eval/best_of_n_prms/Qwen3-8B/aime_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/calendar_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/causal_judgement_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/gpqa_diamond_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/logical_deduction_five_objects_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/math_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/meeting_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/temporal_sequences_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/tracking_shuffled_objects_five_objects_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/trip_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/web_of_lies_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**"
```
**（5）把中间结果复制到本次评测目录**

先运行下面的脚本，创建各数据集的 `{数据集名}_steps_40960` 目录，并把可复用的生成结果和 token 置信度、熵文件复制到其中的 `Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1` 文件夹。
```bash
python internal_time_series/scripts/copy_transformer_output_dir.py
```
再运行下面的脚本，把这些文件复制到同一数据集目录下的六个 PRM 文件夹中，供评测断点续跑时使用。
```bash
python internal_time_series/scripts/copy_prm_output_dir.py
```
**（6）设置模型软链接**

让脚本通过 `/mnt/wangchenglong/models` 访问你实际存放模型的 `{local_base_path}/models`。把下面的 `{local_base_path}` 换成第（2）步使用的真实绝对路径：
```bash
sudo mkdir -p /mnt/wangchenglong
sudo ln -sT "{local_base_path}/models" /mnt/wangchenglong/models
```
如果 `/mnt/wangchenglong/models` 已经是实际的模型目录，或软链接已经指向正确的位置，就跳过上面的创建命令。这个目录里还需要有评测用的 `Qwen3-8B` 模型。

另外，检查你下载的VersaPRM这个模型的 checkpoint 文件夹中的 `adapter_config.json`，**将其中的 `base_model_name_or_path` 设为 `/mnt/wangchenglong/models/Llama-PRM800K`（如果你已经设置了软链接将 `{local_base_path}/models` 指向了`/mnt/wangchenglong/models` ）或 `{local_base_path}/models/Llama-PRM800K`（ `{local_base_path}` 为你实际存放模型的 `models` 文件夹的上一级目录）**，让 VersaPRM 使用刚下载的本地基座模型。

**（7）开始评测**

确保GPU的配置和当前服务器上可用的GPU编号一致，每个命令的DP和TP策略最好保持不变。

```bash
bash internal_time_series/scripts/bash/run_step_eval.sh
```
脚本中被注释掉的评测命令不会执行，需要测试时再取消对应行的注释。
评测结果保存在下面的 `metrics.json` 中：
```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{对应数据集}_steps_40960/{对应PRM名}_steps/metrics.json
```

#### 1.2.2 不同phase划分下的40960长度Best-of-N评测（最新）

本节分别测试 `8_0.8`、`12_0.4`、`12_1.2`、`16_0.8` 四组划分配置。先完成 1.2.1 中的模型、checkpoint 和旧实验结果下载，并设置好模型软链接。下面的命令都在 `internal_time_series` 仓库的上一级目录运行。

**（1）复制旧实验中可复用的文件**

先运行这四个脚本，把原来 `{数据集名}_12_0.8` 目录中的可复用文件，分别复制到四组测试各自的目录中。
```bash
python internal_time_series/scripts/copy_transformer_output_dir_8_0.8_40960.py
python internal_time_series/scripts/copy_transformer_output_dir_12_0.4_40960.py
python internal_time_series/scripts/copy_transformer_output_dir_12_1.2_40960.py
python internal_time_series/scripts/copy_transformer_output_dir_16_0.8_40960.py
```
**（2）生成AIME和MATH的steps.jsonl**

每组先用 Transformer 打分，生成该组 AIME 和 MATH 的 `steps.jsonl`，后面的六个 PRM 会用到这些文件。
确保GPU的配置和当前服务器上可用的GPU编号一致，每个命令的DP和TP策略最好保持不变。
```bash
bash internal_time_series/scripts/bash/run_original_8_0.8_40960_math_transformer_generation.sh
bash internal_time_series/scripts/bash/run_original_12_0.4_40960_math_transformer_generation.sh
bash internal_time_series/scripts/bash/run_original_12_1.2_40960_math_transformer_generation.sh
bash internal_time_series/scripts/bash/run_original_16_0.8_40960_math_transformer_generation.sh
```
**（3）把其他数据集的中间结果复制到六个PRM目录**

完成上一步后，每组再运行对应的复制脚本，把其他数据集可复用的中间结果放到六个 PRM 的评测文件夹中。
```bash
python internal_time_series/scripts/copy_prm_output_dir_8_0.8_40960.py
python internal_time_series/scripts/copy_prm_output_dir_12_0.4_40960.py
python internal_time_series/scripts/copy_prm_output_dir_12_1.2_40960.py
python internal_time_series/scripts/copy_prm_output_dir_16_0.8_40960.py
```
**（4）运行六个PRM的评测**

确保GPU的配置和当前服务器上可用的GPU编号一致，每个命令的DP和TP策略最好保持不变。
```bash
bash internal_time_series/scripts/bash/run_original_8_0.8_40960_phase_eval.sh
bash internal_time_series/scripts/bash/run_original_12_0.4_40960_phase_eval.sh
bash internal_time_series/scripts/bash/run_original_12_1.2_40960_phase_eval.sh
bash internal_time_series/scripts/bash/run_original_16_0.8_40960_phase_eval.sh
```
---

> **实验运行顺序到此结束。以下内容用于按需理解、修改或恢复命令，不是需要接着执行的任务。**

---

### 1.3 命令修改与断点续跑

#### Bash的三条命令各做什么

一个Bash包含三条命令：先生成回答，判断每个回答的正确性，再对推理前缀做 Monte Carlo 标注。恢复前先分清自己停在哪一条命令；修改实验时，也只改对应的那条命令。普通 Bash 的三步如下，拆分与合并在 1.5 介绍。

| 顺序 | Python 文件 | 作用和产物 |
| --- | --- | --- |
| 1 | `1_generate_internal_time_series_with_phases_vllm[_qwen].py` | 每题生成一条完整回答，再计算 token 熵、step 置信度和 phase 边界，写出 summary/steps。方括号表示按模型选择后缀，不是实际文件名。 |
| 2 | `2_validate_answer_correctness.py` | 提取完整回答中 boxed 最终答案并判题，将样本级 `is_correct` 写回 summary/steps，不删除答错样本。优先使用 `</think>` 后的回答。 |
| 3 | `4_build_phase_prospective_correctness_label_via_monte_carlo[_qwen].py` | 在选中的 phase 终点续写并判题，输出 labeled steps 与详情。 |

step 置信度 `token_avg_confidence` 是该 step 内实际生成 token 概率 `exp(logprob)` 的算术平均。Monte Carlo 的 `step_prospective_correctness` 则是**答对的续写数 ÷ 实际续写数**，例如 8 条中答对 6 条为 0.75；它与原始回答的 `is_correct` 是不同标签。

标注只选择 `phase_frontier == 2` 的终点，默认相邻选中位置至少间隔 128 token；包含 `</think>` 的 step 及后续 step 不标注。`phase_frontier` 的 0/1/2 通常表示起点/内部/终点，单 step phase 可能优先保留起点标记。最终仍保留完整轨迹，不是每个 step 或每个 phase 都必须有 Monte Carlo 标签。生成时的 `phase_ranges` 覆盖到含首次 `</think>` 的 step，范围里的 step 编号从 1 开始；后续答案仍保留在文件中。

#### 生成命令：想改 phase、长度或题目范围时看这里

这一步决定用哪批题、由哪个模型生成，以及如何划分 phase。下面列出脚本默认值，按需求修改对应参数，并同步更新后面判题和标注的路径。

| 参数 | 当前值 | 含义及怎么改 |
| --- | --- | --- |
| `--input_json` | `.../deepscaler_random_shuffled.json` | JSON 数组题库，每题包含 `problem`、`answer`。换路径或文件时保持顺序与版本一致，否则同一 shard 会变成不同题目。 |
| `--model_path` | 本机模型绝对路径 | 生成模型和 tokenizer 来源，标注阶段也须改为同一模型；跨系列切换见 1.4。 |
| `--summary_jsonl` | 本批 `summary.jsonl` | 完整回答、长度、step 置信度序列和 phase 范围的输出路径。 |
| `--step_jsonl` | 本批 `steps.jsonl` | 全部 steps、置信度、token 起点和 phase 标记的输出路径；后续使用 `--steps_path` 读取，注意单复数。 |
| `--max_tokens` | `16384` | 原始回答最多新增 token 数，不强制生成到上限。 |
| `--max_model_len` | `16384` | prompt 与输出合计的上下文上限，不是额外生成长度。 |
| `--tensor_parallel_size` | `1` | 每个模型副本内部的 TP 卡数，不是总 GPU 数。 |
| `--gpus` | `"0;1;2;3;4;5"` | 分号分隔独立 worker，逗号分隔同组 TP 卡；组内卡数与 TP 一致，字符串需加引号。 |
| `--gpu_memory_utilization` | `0.98` | vLLM 显存预算比例；影响显存分配，不是算力利用率，也不设置 Transformers 熵计算的显存比例。 |
| `--num_input_parts` | `40` | 把整个题库等分的份数，不是本次题目数量。 |
| `--input_part_id` | 对应分片编号 | 从 0 开始选择一份，必须小于总份数；实际范围见下文的样本范围表。 |
| `--phase_partition_algorithm` | `adaptive` | 当前使用高熵候选比例与目标 phase 长度自适应划分；另一选项 `original` 使用目标段数与熵阈值。 |
| `--high_entropy_ratio` | `0.12` | 高熵 token 的候选比例，不是熵阈值或标注 step 的比例。 |
| `--target_phase_tokens` | `500` | 期望平均 phase 长度，不保证每段等长。 |
| `--entropy_chunk_size` | `16` | 精确熵前向的 token 分块大小，影响显存和速度；不是 phase 长度、样本数或生成上限。 |

#### 判题命令：读取生成结果并写入正确性

这一步给原始完整回答判题，不生成 Monte Carlo 标签。通常只需让下面两个输入路径跟随本批生成结果。

| 参数 | 含义 |
| --- | --- |
| `--summary_path` | 第一条生成命令的 summary 输出，用于读取完整回答。 |
| `--steps_path` | 同一批 steps 输出，将对应的样本级判题结果写回其中。 |
| `--no_backup` | 无后续值的开关：本次判题不生成 `.bak`。去掉它会先备份；不要写成 `--no_backup false`。 |

#### 标注命令：想改采样次数或批大小时看这里

这一步从已生成的推理前缀继续采样，估计最终答对的概率。修改 K 就是修改每个选中终点的续写次数；修改 batch_size 只是调整同时处理多少个前缀。表中的 GPU 配置是仓库默认值，H100 可按 1.2 改成每卡一个 DP。

| 参数 | 当前值/含义及怎么改 |
| --- | --- |
| `--steps_path` | 已生成并判题的完整 steps 或指定 part；不能混用其他模型、phase 配置或 shard。 |
| `--output_steps_path` | labeled 轨迹输出；未开启可选 `--inplace` 时不覆盖原输入。 |
| `--output_details_path` | 终点级续写、判题、正确次数和实际采样数等详情输出，父目录须存在。 |
| `--model_path` | 同一生成模型的本机路径；生成、标注两处都要修改。 |
| `--tensor_parallel_size`、`--gpu_groups` | 每 worker 的 TP 和本机 GPU 分组。当前三份脚本的生成和标注均为 TP=1、DP=6，分组为 `"0;1;2;3;4;5"`。注意参数名不是生成的 `--gpus`。 |
| `--work_dir` | worker 输入副本、已有标签、详情和日志的状态目录。每个实验/part 独立，恢复原任务才复用。 |
| `--K` | 当前为 8，表示每个选中终点续写次数；Python 默认值是 10，所以应显式传入。 |
| `--batch_size` | 当前为 8，表示每个 worker 一批处理多少前缀任务；K=8 时最多产生 64 条续写，不表示 8 道原题。 |
| `--save_every` | 当前为 30，累计至少完成这么多个前缀任务后保存；按批检查，batch=8 时通常到 32 个任务保存。 |
| `--max_tokens` | 每条续写新增 token 上限，当前 16384；独立于原始生成阶段的同名设置。 |
| `--max_model_len` | 题目、已有前缀与续写合计上限，当前 16384；已有前缀越长，剩余续写空间越少。 |
| `--gpu_memory_utilization` | 当前为 0.98，标注 vLLM 的显存预算；增加 K、批大小和前缀长度都会影响显存。 |
| `--vllm_enforce_eager` | 无值开关，禁用 CUDA Graph，减少图捕获相关显存开销，可能影响速度。当前三份脚本均未开启。 |

生成和标注默认采样温度为 `--temperature 0.7`、`--top_p 0.95`，可分别显式修改；默认未设置 `--seed`。固定 seed 有助于复现，但不同 GPU 分组或软件版本仍可能得到不同输出。Qwen thinking 默认 true，可显式传 `--enable_thinking true`。

标注的可选参数 `--min_label_token_gap` 默认 128，设为 0 可关闭间隔过滤，仍保留 phase 和 think-end 筛选。需要在详情额外保存前缀、prompt、拼接后的回答时，分别加 `--save_prefix_in_details`、`--save_prompt_in_details`、`--save_full_output_in_details`。

**区分同名 `--K`：生成脚本里它是 original 模式固定段数的别名，标注脚本里才是 Monte Carlo 次数。** 当前采用 adaptive 模式，phase 数量由轨迹长度和划分参数决定。

#### 修改样本范围和其他设置

当你想生成下一批题目时，先确定题库位置，再根据下面的表修改生成命令的两个分片参数。这样不会重复生成前面的题目。

完整题库的分片对应关系：

| 题目范围 | 数量 | `num_input_parts` | `input_part_id` | shard 目录 |
| --- | ---: | ---: | ---: | --- |
| 1～504 | 504 | 80 | 0 | `shard0_total80` |
| 505～1008 | 504 | 80 | 1 | `shard1_total80` |
| 1009～2016 | 1008 | 40 | 1 | `shard1_total40` |
| 2017～3024 | 1008 | 40 | 2 | `shard2_total40` |
| 3025～4032 | 1008 | 40 | 3 | `shard3_total40` |
| 4033～5040 | 1008 | 40 | 4 | `shard4_total40` |
| 5041～6048 | 1008 | 40 | 5 | `shard5_total40` |
| 6049～7056 | 1008 | 40 | 6 | `shard6_total40` |
| 7057～8064 | 1008 | 40 | 7 | `shard7_total40` |
| 8065～9072 | 1008 | 40 | 8 | `shard8_total40` |
| 9073～10080 | 1008 | 40 | 9 | `shard9_total40` |
| 10081～11088 | 1008 | 40 | 10 | `shard10_total40` |

对于题目总数 N、总份数 P 和 0-based 分片 i，代码的计算方式是：

```text
q, r = divmod(N, P)
start = i*q + min(i, r)
size = q + (1 if i < r else 0)
选取 data[start:start+size]，对应人类编号 start+1 ～ start+size
```

前 r 份各多一题。40315 条题库在 80 等分时前 75 份各 504 条、后 5 份各 503 条；40 等分时前 35 份各 1008 条、后 5 份各 1007 条。先完成两个 504 条分片，再从 40 等分的第 1 份继续，恰好衔接为 1009～2016。

| 需求 | 怎么修改命令 |
| --- | --- |
| 换成 `0.08_800` | 生成改 `--high_entropy_ratio 0.08 --target_phase_tokens 800`，同时替换所有上下游结果路径和独立工作目录中的配置标识。仅改目录名或重跑标注不会重新划分已有 steps。 |
| 换到下一批 505～1008 | 生成改 `--num_input_parts 80 --input_part_id 1`，所有上下游路径指向 `shard1_total80`，标注换新工作目录。 |
| 原始回答上限改 8192 | 生成改 `--max_tokens 8192`。总上下文 `--max_model_len` 是否同改，由实验决定；例如仍设 16384 就是输出上限 8192、总上下文上限 16384。 |
| 续写上限改 8192 | 在标注命令改 `--max_tokens 8192`；不会改变原始回答。两阶段都要改长度时，需要分别修改。 |
| 每终点采样改 4 次 | 只改标注的 `--K 4`，不是 `--batch_size 4`；新配置使用独立输出和工作目录。 |
| 降低批量并发 | 改标注 `--batch_size`，不改变 K、题目数或 phase 参数。 |

所有参数都要改在对应 Python 命令中；目录名不控制程序行为。路径应保持同一条数据链：

```text
生成 --summary_jsonl → 判题 --summary_path
生成 --step_jsonl → 判题 --steps_path → 标注 --steps_path
标注输出 → 本实验自己的 labeled/details 目录
标注 --work_dir → 本实验自己的 worker 状态与日志目录
```

当前接口不提供任意“起点 + 条数”参数，不能添加未实现的 `--start_idx` 或 `--num_samples`；不能由等分表达的范围，需要另存精确输入切片或明确修改 Python 接口。本流程使用全部 40315 条，不截断输入。更换题库或顺序后重新计算范围和文件名。

#### 最后会得到哪些文件

- `summary.jsonl`：每题完整回答、长度、step 置信度序列、phase 范围及原始回答的判题结果。
- `steps.jsonl`：全部 steps、置信度、token 起点、phase 标记及样本级判题结果。
- `steps_labeled.jsonl`：保留完整轨迹，在部分选中终点增加 `step_prospective_correctness`。
- Monte Carlo details：保留续写文本、判题、采样数量等标签来源；整份版一个文件，sharded 版五个 part。

选中题目数量不等于成功产出数量，错误信息可从结果和日志定位。当前脚本不执行人工筛选，也不调用 `6_filter_llm_judged_bad_labeled_samples.py`。不同生成 shard 的 `sample_idx` 会重新从局部位置编号，跨批汇总时保留模型、配置和生成 shard 身份，不能仅用它当全局唯一 ID。

交给 Codex 改命令时，说明目标 Bash、服务器路径、模型、题目范围、phase 参数、两阶段长度、K、GPU 分组和标注方式；要求联动更新上下游路径与独立工作目录即可。

#### 断点续跑

一个Bash包含三条命令：先生成回答，判断每个回答的正确性，再对推理前缀做 Monte Carlo 标注。第一条和第三条命令支持断点续跑。**如果中途停止，你需要先确定是Bash中的哪条命令中途停止了，通常只需要继续没有完成的那个命令，不必重跑全部流程**。 本节先说明怎样继续，再解释每条命令的参数，方便你调整实验需求。

| 情况 | 怎么操作 |
| --- | --- |
| 原始生成中断 | 在原来的生成 Python 命令中加 `--resume`，保持输入、分片、模型、phase 配置和输出路径不变。它复用生成中间记录，并跳过 summary/steps 中已成对完成的样本。 |
| Monte Carlo 标注中断 | 重跑原来的标注 Python 命令，保留同一输入、GPU worker 分组和 `--work_dir`。默认会复用状态并跳过已有标签，不需要加 `--resume`。 |
| 想从头生成 | 使用新输出目录；确认要删除本次生成文件时才加生成的 `--overwrite`。不能和 `--resume` 同用。 |
| 改了模型、phase、K、续写长度或分片 | 使用新结果目录和新 `--work_dir`，不要将旧标签当成新配置继续使用。 |

标注的 `--restart` 会重建 worker 中间状态，标注的 `--overwrite` 则要求重算符合条件的已有标签，二者与生成的同名开关含义不同。改变标注 worker 分组时也应重新准备状态，避免复用旧的任务分配。

恢复哪一步，就单独执行哪条 Python 命令。现有 Bash 不接收额外 CLI 参数，`bash 文件.sh --resume` 或 `bash 文件.sh --K 4` 不会修改内部命令。不加恢复选项就重跑整个 Bash，可能重新生成并追加重复记录。

### 1.4 更换模型系列

当你想让另一个系列的模型生成轨迹并为自己的轨迹标注时，需要同时切换生成和标注两条命令的模型及提示词模板。在这个项目中，生成阶段和 Monte Carlo标注阶段支持两种prompt模板，并且每个阶段各配套了两种不同的python文件： **Qwen系列的用带_qwen后缀的python文件，用Qwen的提示词模板，DeepSeek系列的用不带后缀的通用python文件，用通用的提示词模板**。下面列出两条路线的对应文件，再说明需要一起修改哪些地方。

| 项目 | Qwen3-8B thinking | DeepSeek-R1-Distill-Qwen-1.5B |
| --- | --- | --- |
| 生成 Python 文件 | `1_generate_internal_time_series_with_phases_vllm_qwen.py` | `1_generate_internal_time_series_with_phases_vllm.py` |
| 标注 Python 文件 | `4_build_phase_prospective_correctness_label_via_monte_carlo_qwen.py` | `4_build_phase_prospective_correctness_label_via_monte_carlo.py` |
| 提示词 | Qwen3 chat template | 通用题目 + `PROMPT_SUFFIX`，续写时再接推理前缀 |
| thinking 参数 | 默认 true，可显式传 `--enable_thinking true` | 通用脚本不接受该参数，需要删除 |
| 结果目录别名 | `Qwen3-8B` | `DS-1.5B` |

换模型时一并修改：**两阶段 Python 文件、两处 `--model_path`、所有结果路径中的模型别名、独立工作目录**。判题、拆分和合并脚本共用，不需要更换。若另外传过 `--entropy_model_path`，也要同步处理；当前不传时熵模型跟随生成模型。

DeepSeek 名称中虽然带 Qwen，本项目仍使用不带 `_qwen` 的通用脚本。其他 Qwen 型号也要确认 tokenizer 支持现有 Qwen3 thinking 模板，不能只根据名字选文件。

题目分片独立于模型：DeepSeek 这批用 `--num_input_parts 40 --input_part_id 5` 是实验计划的选择，换模型不会自动选中这批题目。

### 1.5 sharded：人工把标注分给多台服务器

如果一批数据由一台服务器标注太慢，可以先把已经生成的题目分成 5 个文件，让五台服务器同时各标一份，最后收集结果再合并。这是在分配不同题目的标注工作，不是在用 TP 把一份模型拆到多台机器。你需要人工启动服务器，并为每台准备它负责的那条命令。

仓库保留的两份 `0.12_500` 历史配置命令清单是（当前三份脚本使用整份标注；以下为按需拆分的历史示例）：

```text
scripts/bash/0.12_500/build_data_1009-2016_samples_0.12_500_sharded_Qwen3-8B.sh
scripts/bash/0.12_500/build_data_5041-6048_samples_0.12_500_sharded_DS-1.5B.sh
```

相同范围的整份版与 sharded 版选一种即可；已经生成并判题过的数据可以直接使用，不必重新生成。

**第一步：生成和判题只做一次，再拆分 `steps.jsonl`。** 以 Qwen 第 1009～2016 题为例，先执行清单前两条生成、判题命令，然后：

```bash
RUN_DIR=internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40
python internal_time_series/build_data/3_split_step_jsonl_to_shards.py --input_jsonl "$RUN_DIR/steps.jsonl" --output_folder "$RUN_DIR/steps_shards"
```

`--input_jsonl` 是完整输入，`--output_folder` 是自动创建的拆分目录。每行仍是一道题的全部 steps。当前 main 固定拆 5 份，1008 条依次分为 **202、202、202、201、201** 条，文件名为 `part_01.jsonl`～`part_05.jsonl`。没有 `--num_parts` 参数；要改份数，需修改 Python 的 `num_parts=5` 或另行增加接口，并增减 part 标注命令。

**第二步：人工登录各台服务器，分别运行自己的 part。** 将输入 part 复制到负责它的服务器。可以从清单复制对应的一条标注命令，另存为 `label_part_01.sh` 等脚本；例如服务器 A 的脚本内容如下：

```bash
#!/usr/bin/env bash
MODEL_PATH=/srv/models/Qwen3-8B
RUN_DIR=internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40
PART=part_01
WORK_DIR="internal_time_series/log/mc_parallel_work_shard1_total40_${PART}"
mkdir -p "$RUN_DIR/steps_labeled_shards" "$RUN_DIR/step_monte_carlo_details_shards"

python internal_time_series/build_data/4_build_phase_prospective_correctness_label_via_monte_carlo_qwen.py --steps_path "$RUN_DIR/steps_shards/${PART}.jsonl" --output_steps_path "$RUN_DIR/steps_labeled_shards/${PART}.jsonl" --output_details_path "$RUN_DIR/step_monte_carlo_details_shards/${PART}.jsonl" --model_path "$MODEL_PATH" --tensor_parallel_size 1 --gpu_groups "0;1;2;3;4;5" --work_dir "$WORK_DIR" --K 8 --batch_size 8 --save_every 30 --max_tokens 16384 --max_model_len 16384 --gpu_memory_utilization 0.98
```

服务器 A 从仓库上一级目录运行 `bash -e label_part_01.sh`；服务器 B 改 `PART=part_02`，另存并运行 `label_part_02.sh`，其余同理。这些单 part 脚本是人工另存的，不是仓库附带的额外文件。

每台按本机修改模型路径、GPU 分组；各 part 保持相同模型版本、K 和采样设置，并使用独立工作目录。日志同样在该 `WORK_DIR/worker_shard*.log`。标注最终文件的父目录不会全部自动创建，所以保留示例中的 `mkdir -p`。同一台机器若同时运行多个 part，需要人工分配不重叠的 GPU。

DeepSeek 按相同方式分发，但改用通用标注 Python、DeepSeek 模型路径、`DS-1.5B/shard5_total40` 数据目录和独立的 DeepSeek 工作目录；不传 `--enable_thinking`。不要让每台服务器都执行整份清单。

**第三步：收齐所有 labeled part，再合并一次。** 在汇总服务器将五个文件放进同一个 `steps_labeled_shards/` 后执行：

```bash
RUN_DIR=internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40
python internal_time_series/build_data/5_merge_step_labeled_jsonls.py --folder "$RUN_DIR/steps_labeled_shards" --output "$RUN_DIR/steps_labeled.jsonl"
```

`--folder` 必须是已标注的目录，程序按 `part_数字.jsonl` 的数字顺序拼接；`--output` 是最终文件，已有同名结果会被覆盖，父目录须存在。合并前确认五份均完成且属于同一实验；程序不会自动判断缺份、标签完成情况或去重。

详情分别保留在 `step_monte_carlo_details_shards/part_0x.jsonl`，现有清单最后只合并 labeled steps。详情中的 `source_line_idx` 是 part 局部行号，汇总时保留 part 来源。

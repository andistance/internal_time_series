# 推理轨迹数据构造

当前实验包括六个 PRM 在 `40960` 长度下的 Best-of-N 评测，以及自适应划分下不同训练方式的分析。PRM 评测流程见 1.2，自适应划分的分析实验见 1.3，5000 条 `12_0.8` 训练数据的构造、训练与评测见 1.4，ReProbe UHead 的 phase 级 Best-of-N 评测见 1.5，三组 phase 参数的 LiveCodeBench 评测见 1.6，DeltaBench 的 PRM、原始 Transformer 和多信号模型评测见 2.1，token 级与 step 级状态建模的消融实验见 3.1，token 级文本与隐藏向量的信息来源对比见 3.2，Transformer 四个输入维度的逐维消融见 3.3，构造训练数据代码的参数说明见第 4 节，历史实验流程见 README 备份。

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

### 1.2 PRM评测准备与运行（已完成）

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

#### 1.2.2 不同phase划分下的40960长度Best-of-N评测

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
### 1.3 自适应划分的分析实验（新增1.3.4）

开始实验前，先从仓库上一级目录更新 GitHub 的 `main` 分支代码：

```bash
git -C internal_time_series pull --ff-only origin main
```

本节使用的代码包括三份训练 Python、`build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py`、`build_data/5_merge_qwen3_8b_adaptive_multi_signal_steps.py`、`scripts/copy_prm_output_dir.py`、四份评测 Bash，以及 `scripts/3_best_of_n_via_phases_scores_qwen.py` 和它依赖的共享评测模块、数据集适配代码。请完整更新仓库，以同步训练头加载、缓存复用和自适应划分逻辑。训练数据、模型、checkpoint 和评测缓存需另行准备，位置见下文命令。

#### 1.3.1 不同训练方式的分析实验（已完成）

本节使用同一份自适应划分训练数据，比较两种二分类训练方式，以及回归任务中不同混合损失权重的效果。下面在 Linux 服务器上使用 1.1 中的 Python 环境，所有命令都在 `internal_time_series` 仓库的上一级目录运行。运行前，确保训练数据 `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl` 已准备好。

命令中的 `CUDA_VISIBLE_DEVICES=16`～`19` 分别指定单张 GPU，请按服务器实际可用的 GPU 编号调整。四组实验保持相同的输入数据、模型规模、学习率和批大小，均启用 5 折 GroupKFold，并按验证损失选择 checkpoint；每组使用独立的输出目录。

**（1）使用二分类头进行二分类训练**

这条命令把原来的正确率回归任务改为硬标签二分类任务，使用二分类头输出两个类别的 logits，再通过 softmax 得到正类概率。训练时，Monte Carlo 正确率为 `0` 的标签映射为 `0`，非零标签映射为 `1`，不是按 `0.5` 划分标签。

```bash
CUDA_VISIBLE_DEVICES=16 python internal_time_series/scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_binary_classification_head.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_hard_label_classification_head_l8_h12_d384_dffn1536_6000_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

**（2）使用标量头进行二分类训练**

这条命令使用相同的硬标签规则，但将输出头换成标量头：每个 step 输出一个 logit，通过 sigmoid 得到正类概率。它仍然是二分类任务，用于与上面的二分类头比较。

```bash
CUDA_VISIBLE_DEVICES=17 python internal_time_series/scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/transformer_prob_multi_dim_causal_hybrid_hard_label_scalar_head_l8_h12_d384_dffn1536_6000_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

**（3）将回归任务的混合损失权重改为 `0.5 / 0.5` 并训练**

下面两组实验保留正确率回归任务，只调整绝对值损失和成对排序损失的权重。`HYBRID_ABSOLUTE_WEIGHT` 控制预测正确率与 Monte Carlo 正确率之间的 MSE 损失，`HYBRID_PAIRWISE_WEIGHT` 控制同一轨迹中不同位置之间的成对排序损失。

先打开实际运行的回归脚本：

```text
internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py
```

注意：`..._kford.py` 和 `..._kford_tp.py` 各自定义损失权重。下面的命令运行的是不带 `_tp` 的脚本，因此必须修改上面的文件；仅修改 `_tp.py` 不会改变下面实验的权重。

找到以下两个常量（中间还有其他权重常量，只修改这两项）：

```python
HYBRID_ABSOLUTE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2
```

将它们改为以下数值并保存，其他权重保持不变：

```python
HYBRID_ABSOLUTE_WEIGHT = 0.5
HYBRID_PAIRWISE_WEIGHT = 0.5
```

然后运行下面的命令，以相同权重组合绝对值损失与成对排序损失，结果保存到名称含 `a0.5_p0.5` 的独立目录。目录名仅用于区分实验，实际权重由脚本中的常量决定。

```bash
CUDA_VISIBLE_DEVICES=18 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_prob_multi_dim_causal_hybrid_a0.5_p0.5_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

**（4）将回归任务的混合损失权重改为 `0.2 / 0.8` 并训练**

等上一条训练命令运行完成后，在同一个 `..._kford.py` 文件中将两个常量改为以下数值并保存：

```python
HYBRID_ABSOLUTE_WEIGHT = 0.2
HYBRID_PAIRWISE_WEIGHT = 0.8
```

再运行下面的命令，提高成对排序损失的相对权重，结果保存到名称含 `a0.2_p0.8` 的独立目录，用于分析损失权重配比对训练效果的影响。

```bash
CUDA_VISIBLE_DEVICES=19 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_prob_multi_dim_causal_hybrid_a0.2_p0.8_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

**（5）恢复默认损失权重**

等上述消融实验运行完成后，将同一个回归脚本中的两个常量恢复为原来的数值并保存，避免下次训练误用本次消融设置：

```python
HYBRID_ABSOLUTE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2
```

四组实验的模型、指标和预测结果分别保存在各自 `--output_dir` 中，可查看 `metrics.json`、`cross_validation_metrics.csv` 和 `best_model.pt`。比较时注意二分类与回归任务的标签及损失定义不同，不能直接用不同训练目标下的损失数值判断哪种方式更好。

**（6）为四个 checkpoint 的评测复制可复用的中间结果**

完成训练后，先在服务器上准备好四个训练输出目录中的 `best_model.pt` 和 `metrics.json`，再从仓库上一级目录运行：

```bash
python internal_time_series/scripts/copy_prm_output_dir.py
```

这条命令从 11 个 `{数据集名}_0.12_500_16384` 目录下的 `Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1` 文件夹中，复制已有生成结果（含 token 置信度）和 token 熵缓存，供四个 checkpoint 复用同一批候选回答。运行前，这些源目录中需要已有完整的两类缓存；脚本只复制缓存，不下载或生成源文件。

目标目录与下面四份 Bash 中的 `--output_dir` 或 `--bon_output_dir` 一致，共 11 个数据集、每个数据集 4 个 checkpoint 目录。不同评测入口使用的缓存路径如下，脚本会自动识别源目录的布局，并保留相对路径：

| 评测入口 | 复制的生成缓存 | 复制的 token 熵缓存 |
| --- | --- | --- |
| AIME、MATH 独立评测 | `.generation_tmp.jsonl` | `.token_entropies.jsonl` |
| NaturalPlan（calendar、meeting、trip） | `.staging/.bon_generation.jsonl` | `.bon_token_entropies.jsonl` |
| GPQA、BBH 的 transformer_bon | `.bon_generation.jsonl` | `.bon_token_entropies.jsonl` |

每个目标目录复制两个文件，完整执行共复制 88 个文件。脚本会先检查全部源文件和目标文件，再开始复制；源缓存不完整或目标缓存文件已经存在时会报错，避免覆盖已有结果。已完成复制后，直接执行评测命令即可。prepared 缓存及旧评分结果不复制，由本次评测重新划分并使用对应 checkpoint 打分。

**（7）依次运行四个 checkpoint 的 Best-of-N 评测**

下面四条命令分别评测二分类头、标量二分类头、`0.5 / 0.5` 回归损失权重、`0.2 / 0.8` 回归损失权重的 checkpoint。每份 Bash 内部会并发运行 11 个数据集的评测，共使用 GPU `16`～`31` 的 16 张卡，所有任务均为 TP=1。
四份脚本使用相同的 GPU 分配，按下面顺序逐条执行，等上一条完成且成功后再执行下一条：
```bash
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_hard_label_classification_head_on_Qwen3-8B.sh
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_hard_label_scalar_head_on_Qwen3-8B.sh
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_hybrid_a0.5_p0.5_on_Qwen3-8B.sh
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_hybrid_a0.2_p0.8_on_Qwen3-8B.sh
```

这些评测使用 Qwen3-8B 生成候选回答；当前 Bash 中 GPQA Diamond 的生成长度和上下文长度上限均为 `16385`，其余任务均为 `16384`，以脚本中的实际参数为准。所有任务采用 `adaptive` 划分，`high_entropy_ratio=0.12`、`target_phase_tokens=500`。脚本已启用 `--resume` 或 `--bon_resume`，会读取上一步复制的可复用缓存，再用各自 checkpoint 完成打分和 Best-of-N 评测。

评测结果保存在各条命令指定的目录中：
```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_0.12_500_16384/{对应checkpoint目录名}/metrics.json
```
每次运行的各数据集日志保存在 `internal_time_series/results/eval/logs/{Bash文件名去掉.sh}/{时间戳与进程号}/{数据集名}.log`。若某个任务失败，Bash 会输出对应日志位置并返回非零退出码；修复后重跑该 Bash，复用已有缓存继续评测，无需再次执行复制命令。

#### 1.3.2 信息提取阶段的分析实验

本节复用 Qwen3-8B 已生成的同一批推理轨迹、自适应 phase 划分和 Monte Carlo 正确率标签，比较不同步骤信号以及低注意力 token 剪枝对训练效果的影响。先通过 forward 提取信号，再按类别合并数据，最后分别训练 12 组模型。名称中的“6000 条”实际为 **6048 条**，对应原始题库第 **1～5040、6049～7056** 题。下面在 Linux 服务器上使用 1.1 中的 Python 环境，所有命令都在 `internal_time_series` 仓库的上一级目录运行。

**（1）确认原始输入文件仍在原来的位置**

运行前，确保下表中的 14 个文件都已准备好，且每一行的 `summary.jsonl` 和 `steps_labeled.jsonl` 属于同一模型、同一 shard。`summary.jsonl` 提供已有的完整回答；forward 的 `--step_jsonl` 读取已经完成标注的 `steps_labeled.jsonl`，以保留 phase 信息和 `step_prospective_correctness` 标签。

| 生成模型 | shard | 原始题库样本范围 | 条数 | 完整回答文件 | 已标注步骤文件 |
| --- | --- | --- | ---: | --- | --- |
| Qwen3-8B | `shard0_total80` | 1～504 | 504 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard0_total80/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard0_total80/steps_labeled.jsonl` |
| Qwen3-8B | `shard1_total80` | 505～1008 | 504 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total80/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total80/steps_labeled.jsonl` |
| Qwen3-8B | `shard1_total40` | 1009～2016 | 1008 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40/steps_labeled.jsonl` |
| Qwen3-8B | `shard2_total40` | 2017～3024 | 1008 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard2_total40/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard2_total40/steps_labeled.jsonl` |
| Qwen3-8B | `shard3_total40` | 3025～4032 | 1008 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard3_total40/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard3_total40/steps_labeled.jsonl` |
| Qwen3-8B | `shard4_total40` | 4033～5040 | 1008 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard4_total40/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard4_total40/steps_labeled.jsonl` |
| Qwen3-8B | `shard6_total40` | 6049～7056 | 1008 | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard6_total40/summary.jsonl` | `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard6_total40/steps_labeled.jsonl` |

这些是原有数据的输入位置；若文件已迁移，请同步修改下面每条命令的 `--summary_jsonl` 和 `--step_jsonl`。同时确认 `/mnt/wangchenglong/models/Qwen3-8B` 是实际的 Qwen3-8B 模型目录，否则修改所有 forward 命令中的 `--model_path`。

**（2）对七个 shard 分别执行 forward，重新构造多信号数据**

下面七条命令使用 `build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py`，将保存的回答重新送入 Qwen3-8B，提取 token 信号并汇总到已有步骤；不会重新采样回答，也不会重新划分 phase 或重做 Monte Carlo 标注。`logit` 对应步骤内的平均 log 概率，`prob` 对应几何平均概率，`entropy` 对应平均预测熵。每个 shard 输出未剪枝版本，以及按 `</think>` 注意力从低到高剔除 5%、10%、20% token 后重新计算的版本，共 12 类步骤文件，另保存 `token_details.jsonl`。剪枝只改变信号汇总所用的 token，不删除步骤文本或正确率标签。

七条命令使用互不重叠的 GPU `16`～`31`，均为 TP=1、每张卡一个 DP，可分别在不同终端同时启动。`--gpus` 中的分号分开独立 worker；本次采用 BF16，信号计算参数固定为 `temperature=1.0`、`top_p=1.0`、`top_k=0`。

```bash
# GPU 16：forward 处理第 1～504 题，共 504 条，输出到 shard0_total80。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard0_total80/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard0_total80/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard0_total80 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "16" --tensor_parallel_size 1

# GPU 17：forward 处理第 505～1008 题，共 504 条，输出到 shard1_total80。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total80/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total80/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard1_total80 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "17" --tensor_parallel_size 1

# GPU 19、28：forward 处理第 1009～2016 题，共 1008 条，输出到 shard1_total40。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard1_total40/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard1_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "19;28" --tensor_parallel_size 1

# GPU 20、29：forward 处理第 2017～3024 题，共 1008 条，输出到 shard2_total40。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard2_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard2_total40/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard2_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "20;29" --tensor_parallel_size 1

# GPU 18、27：forward 处理第 3025～4032 题，共 1008 条，输出到 shard3_total40。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard3_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard3_total40/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard3_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "18;27" --tensor_parallel_size 1

# GPU 21、22、23、30：forward 处理第 4033～5040 题，共 1008 条，输出到 shard4_total40。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard4_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard4_total40/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard4_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "21;22;23;30" --tensor_parallel_size 1

# GPU 24、25、26、31：forward 处理第 6049～7056 题，共 1008 条，输出到 shard6_total40。
python internal_time_series/build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py --summary_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard6_total40/summary.jsonl --step_jsonl internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/shard6_total40/steps_labeled.jsonl --model_path /mnt/wangchenglong/models/Qwen3-8B --output_dir internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/shard6_total40 --prompt_format qwen --enable_thinking true --dtype bfloat16 --temperature 1.0 --top_p 1.0 --top_k 0 --attention_threshold "5,10,20" --gpus "24;25;26;31" --tensor_parallel_size 1
```

每条命令的结果保存在对应的 `internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/{shard}/` 下。原始分片中的概率类文件名仍为 `steps_labeled_prob*.jsonl`；下一步合并时统一将这类输出命名为 `gprob`，表示几何平均概率。若 forward 中断，可在同一条命令末尾加 `--resume`，复用该输出目录已有的 token 明细继续处理。

**（3）将七个 shard 按类别合并为 12 份训练数据**

等七条 forward 命令全部完成后，运行下面的合并命令。脚本会先检查七个 shard 的 84 个步骤文件是否存在、JSON 是否有效及条数是否符合预期，再按原始题库顺序合并。每个类别合并为 **6048 条**，保留原有训练标签；`token_details.jsonl` 不参与合并。

```bash
python internal_time_series/build_data/5_merge_qwen3_8b_adaptive_multi_signal_steps.py
```

脚本合并本节 `0.12_500_16384` 配置的七个 Qwen3-8B shard。合并后的 12 个文件均保存在 `internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/` 下，完整路径如下；已有同名输出会被替换：

```text
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_5pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_5pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_5pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_10pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_10pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_10pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_20pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_20pct.jsonl
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_20pct.jsonl
```

**（4）分别训练 12 组模型**

等数据构造与合并全部完成、forward 使用的 GPU 释放后，再启动下面的训练。十二条命令分别使用 GPU `16`～`27`，每条使用一张卡，可分别在不同终端同时运行。各组保持相同的模型规模、学习率、批大小与损失权重，均使用 5 折 GroupKFold，按验证损失选择 checkpoint，结果写入各自独立的 `--output_dir`。

如果先前做过 1.3.1 的损失权重消融，先确认 `scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py` 中的两个常量已恢复为以下值。目录名中的 `a0.8_p0.2` 不会自动设置实际训练权重：

```python
HYBRID_ABSOLUTE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2
```

下面每条命令分别使用对应信号及剪枝比例的数据，训练一个步骤正确率回归模型。

```bash
# GPU 16：使用 logit，未剪枝 的步骤信号训练。
CUDA_VISIBLE_DEVICES=16 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_logit_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 17：使用 entropy，未剪枝 的步骤信号训练。
CUDA_VISIBLE_DEVICES=17 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 18：使用 gprob，未剪枝 的步骤信号训练。
CUDA_VISIBLE_DEVICES=18 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_gprob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 19：使用 logit，剪枝 5% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=19 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_5pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_logit_5pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 20：使用 gprob，剪枝 5% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=20 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_5pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_gprob_5pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 21：使用 entropy，剪枝 5% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=21 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_5pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_5pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 22：使用 logit，剪枝 10% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=22 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_10pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_logit_10pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 23：使用 gprob，剪枝 10% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=23 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_10pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_gprob_10pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 24：使用 entropy，剪枝 10% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=24 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_10pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_10pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 25：使用 logit，剪枝 20% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=25 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_logit_pruned_20pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_logit_20pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 26：使用 gprob，剪枝 20% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=26 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_gprob_pruned_20pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_gprob_20pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4

# GPU 27：使用 entropy，剪枝 20% 的步骤信号训练。
CUDA_VISIBLE_DEVICES=27 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy_pruned_20pct.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_20pct_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

训练完成后，在各组 `--output_dir` 中查看 `metrics.json`、`cross_validation_metrics.csv` 和 `best_model.pt`，比较三种信号及不同剪枝比例的训练效果。

**（5）复制三组评测需要的中间结果**

下面先评测未剪枝的 entropy、gprob、logit 三组 checkpoint。确认对应训练目录中的 `best_model.pt` 和 `metrics.json` 已准备好，再从仓库上一级目录运行：

```bash
python internal_time_series/scripts/copy_prm_output_dir_entropy_gprob_logit.py
```

脚本会从 11 个 `{数据集名}_0.12_500_16384` 目录下的旧 5000 条训练数据 checkpoint 评测目录中，将生成结果和 token 熵缓存复制到这三组各自的评测文件夹，共复制 66 个文件。源文件缺失或目标文件已经存在时会停止；复制完成后，直接运行下面的评测命令，不需要重复复制。

**（6）依次运行三个Best-of-N评测脚本**

确保GPU的配置和当前服务器上可用的GPU编号一致，每个命令的DP和TP策略最好保持不变。这三个脚本使用相同的 GPU，请逐条运行，等上一条完成且成功后再执行下一条，**不要同时启动三个 Bash**。每份 Bash 内部会并发运行 11 个数据集的评测。

```bash
# 先评测 entropy。
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_0.12_500_16384_entropy_l8_h12_d384_dffn1536_r0.25_2e-6_b4_on_Qwen3-8B.sh

# entropy 完成后，再评测 gprob。
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_0.12_500_16384_gprob_l8_h12_d384_dffn1536_r0.25_2e-6_b4_on_Qwen3-8B.sh

# gprob 完成后，最后评测 logit。
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_0.12_500_16384_logit_l8_h12_d384_dffn1536_r0.25_2e-6_b4_on_Qwen3-8B.sh
```

三个脚本都已开启断点续跑，会复用刚才复制的候选回答，再提取对应信号并用各自的 checkpoint 打分。评测结果保存在：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_0.12_500_16384/{对应checkpoint目录名}/metrics.json
```

#### 1.3.3 分类任务标量头+纯BCE，0.12_500训练并测试

本节继续使用 Qwen3-8B、`0.12_500_16384` 配置的训练数据，将标量头二分类的训练目标改为纯 BCE，比较去掉成对排序损失后的效果。所有命令从 `internal_time_series` 仓库的上一级目录执行。

**（1）确认损失权重已经修改**

internal_time_series/scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py中的损失权重已设为：

```python
HYBRID_BCE_WEIGHT = 1.0
HYBRID_PAIRWISE_WEIGHT = 0.0
```

启动前确认服务器上的代码已更新。如果之后要复现 1.3.1 的混合损失标量头实验，需要将该文件的权重恢复为 `0.8 / 0.2`。

**（2）在 GPU 31 上训练纯 BCE 标量头**

确认原始训练数据 `internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl` 已在服务器上准备好，然后运行：

```bash
CUDA_VISIBLE_DEVICES=31 python internal_time_series/scripts/1_train_transformer_predict_hard_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_scalar_value_head.py --input_files internal_time_series/data/train/deepscaler_phases_0.12_500_16384/Qwen3-8B/steps_labeled_1-5040_6049-7056.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/transformer_prob_multi_dim_causal_bce_hard_label_scalar_head_l8_h12_d384_dffn1536_6000_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

**本节训练可以与 1.3.2 的训练同步执行。** 1.3.2 的十二组训练使用 GPU `16`～`27`，本节使用 GPU `31`，可以在不同终端同时启动；先完成相应的数据准备，再确认这些 GPU 可用。两节使用不同的训练 Python，本节的 BCE 权重设置不会改变 1.3.2 回归脚本中的混合损失权重。

**（3）复制本次评测可复用的中间结果**

先确认 internal_time_series/results/eval/best_of_n_prms/Qwen3-8B 下的所有 `{数据集名}_0.12_500_16384` 目录中已有旧实验的生成缓存和 token 熵缓存，源文件夹为 Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1

然后运行本节专用的复制脚本：
```bash
python internal_time_series/scripts/copy_prm_output_dir_bce_hard_label_scalar_head.py
```
该脚本从与 1.3.2 相同的源目录中，将可以复用的中间结果文件拷贝到本次评测的 11 个评测文件夹中。

**（4）训练完成并释放 GPU 后，依次运行评测**

**训练完成后，1.3.2 的测试与本节的测试必须依次执行。** 每份 Bash 完成且成功退出后，才能启动下一份。可以先按 1.3.2 的命令依次完成 entropy、gprob、logit 的测试，再运行下面的纯 BCE 测试：
```bash
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_bce_hard_label_scalar_head_on_Qwen3-8B.sh
```
运行前确认 `/mnt/wangchenglong/models/Qwen3-8B` 指向正确模型。脚本已启用 `--resume` / `--bon_resume`，可复用复制的缓存继续运行。结果保存在：
```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_0.12_500_16384/transformer_prob_multi_dim_causal_bce_hard_label_scalar_head_l8_h12_d384_dffn1536_6000_r0.25_2e-6_b4/metrics.json
```

#### 1.3.4 entropy数据上的标量头二分类：BCE＋ranking与纯BCE（最新）

本节复用 1.3.2 已合并的 **未剪枝 entropy 数据**，使用标量头 sigmoid 做步骤正确率二分类，比较两组损失：`0.8 × BCE + 0.2 × ranking_loss` 与纯 BCE（`1.0 × BCE + 0.0 × ranking_loss`）。两组共用数据和训练入口，使用不同的训练与评测目录。名称中的 6000 条实际为 **6048 条**，对应第 1～5040、6049～7056 题；phase 配置仍为 `adaptive`、`high_entropy_ratio=0.12`、`target_phase_tokens=500`，训练数据原始生成长度为 `16384`。下面在 Linux 服务器上使用 1.1 的环境，从仓库上一级目录执行，不在本地启动训练或评测。

**1.3.4、1.7、1.8、2.1 的 GPU 统筹（物理编号 0～31）**

以下按各脚本的并发峰值计算，不把五折交叉验证、依次评测的多个 checkpoint 或六个 PRM 重复累加。同一节内仍按原流程依次运行；复制、合并、只读检查及 `--dry-run` 不占 GPU。这里是启动配置，不是服务器实时进程记录；修改脚本不会迁移已经运行的进程。

| 实验及阶段 | 调整后的物理 GPU | 同时用卡数 |
| --- | --- | ---: |
| 1.3.4 混合损失训练 / 纯 BCE 训练，依次执行 | `31` | 1 |
| 1.3.4 任一 checkpoint 的 Best-of-N 评测，依次执行 | `0～15`，由原 `16～31` 平移 | 16 |
| 1.7 全部 16 组训练同时运行 | `0～15`，各组编号见 1.7 | 16 |
| 1.7 任一 checkpoint 的 Best-of-N 评测，16 份 Bash 依次执行 | `0～15` | 16 |
| 1.7 轨迹 forward，五个 shard 依次执行 | `0～3`，与本节训练、评测错峰 | 4 |
| 1.8 七个数据集 ReProbe 并行评测 | `16～22`，由原 `0～6` 平移 | 7 |
| 2.1.1 六个 PRM 依次评测 | `23～28`，三组双卡副本为 `23,24` / `25,26` / `27,28` | 6 |
| 2.1.2 / 2.1.3 Transformer 依次评测 | 可见 `23,24,25,26`；实际使用 `23,25,26`，`24` 不参与计算 | 3（保留 4 张可见） |

2.1 的三份 Bash 互相依次执行，因此该节峰值为 6 张，而不是 6＋3＋3。1.7 训练的 16 张是全部训练命令同时启动的上限，实际只启动其中几组时按对应组数计算。1.3.4 两种损失共用训练入口，按下文依次修改常量并训练，不按两个训练任务累加。

下面列出两节处于训练或评测时，另加 1.8 的 7 张与 2.1 用卡的全部组合：

| 1.3.4 状态 | 1.7 状态 | 2.1.1 PRM 阶段的总需求 | 2.1.2 / 2.1.3 阶段的实际总需求 | 32 卡安排 |
| --- | --- | ---: | ---: | --- |
| 训练（1 张） | 训练（最多 16 张） | 30 | 27（含保留可见卡共 28） | 可同时运行，无编号重叠。 |
| 训练（1 张） | 评测（16 张） | 30 | 27（含保留可见卡共 28） | 可同时运行，无编号重叠。 |
| 评测（16 张） | 训练（最多 16 张） | 45，超出 13 | 42，超出 10 | 无法全部并行；1.3.4 与 1.7 使用两个运行时段。 |
| 评测（16 张） | 评测（16 张） | 45，超出 13 | 42，超出 10 | 无法全部并行；1.3.4 与 1.7 使用两个运行时段。 |

**运行时段 A：** 1.7 训练或评测使用 `0～15`，1.8 使用 `16～22`，2.1 使用 `23～28`；1.3.4 可在 `31` 上训练。按 PRM 峰值，合计使用 `0～28、31` 共 30 张，`29、30` 空闲。1.7 的 forward 可在其训练或评测之前使用 `0～3`，此时其他三节仍可按上述配置运行，峰值为 18 张。

**运行时段 B：** 等 1.7 的 GPU 步骤全部退出，再在 `0～15` 上依次运行 1.3.4 的两份评测；1.8 与 2.1 继续使用各自的卡。按 PRM 峰值，合计使用 `0～28` 共 29 张，`29～31` 空闲。随后释放 `0～15`，再继续 1.7 的 GPU 步骤。CPU 合并、复制不受这个错峰限制。这里保留每个评测原有的用卡数量，不把 16 卡评测缩成小规模任务。

两种时段均将 `23～28` 留给 2.1 整节；Transformer 阶段虽然只计算于 `23、25、26`，也不要临时把这些保留卡分给其他节，以免切回 PRM 时冲突。2.1.3 需等对应的 1.7 模型训练完成才可运行。以上安排仅覆盖这四节，其他实验启动前仍须检查服务器实际空闲卡。1.3.4 与 1.7 的评测在两个时段共用 `0～15`，仅修改编号无法让总需求超过 32 张的组合同时运行。

**（1）准备已有 entropy 训练数据**

首次运行按 1.1 下载仓库；已有仓库时，先从仓库上一级目录更新 GitHub 的代码：

```bash
git -C internal_time_series pull --ff-only origin main
```

本节训练入口、底层标量头训练模块、两份独立评测 Bash、缓存复制脚本及多信号评测依赖均随仓库提供。更新后，确认以下数据文件已在服务器上准备好：

```text
internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl
```

该文件由 1.3.2 的 forward 和合并流程生成。本节直接复用，不需要重新采样回答、划分 phase 或进行 Monte Carlo 标注；如果文件尚未准备好，先完成 1.3.2 的数据提取与合并步骤。此次使用未剪枝版本，不使用文件名含 `pruned` 的数据。

其中 `token_avg_confidence` 存的是每个步骤的平均预测熵。训练使用该熵值、局部标准差、局部斜率和归一化位置四维特征；熵值不会被裁剪到 `[0,1]`。原有 `step_prospective_correctness` 标签保留，用于训练时将零正确率映射为 `0`、非零正确率映射为 `1`，不是按 `0.5` 二值化。

**（2）训练 entropy 标量二分类模型：混合损失组**

本节新建独立训练入口：

```text
internal_time_series/scripts/1_train_transformer_entropy_binary_bce_ranking_scalar_head.py
```

它复用已有标量头二分类训练流程，读取入口文件自身的 `HYBRID_BCE_WEIGHT` 和 `HYBRID_PAIRWISE_WEIGHT`，并在本次运行中覆盖底层模块的同名值。混合损失组运行前，确认入口文件中仍为 `HYBRID_BCE_WEIGHT = 0.8`、`HYBRID_PAIRWISE_WEIGHT = 0.2`；目录名不会自动设置权重。不需要修改 1.3.3 使用的底层标量头脚本。BCE 作用于原始 logits；ranking loss 使用同一轨迹内硬标签不同的正负 phase 对，比较 sigmoid 后的正类概率，沿用原实现的温度 `0.20`。没有有效正负标签对时，排序项为零。

运行下面的完整训练命令：

```bash
CUDA_VISIBLE_DEVICES=31 python internal_time_series/scripts/1_train_transformer_entropy_binary_bce_ranking_scalar_head.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce0.8_ranking0.2_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

命令使用 GPU `31`，启用 5 折 GroupKFold，按验证损失选择 checkpoint。模型配置为 8 层、12 个注意力头、`d_model=384`、`dim_feedforward=1536`，`max_len=4096` 表示步骤序列的位置编码长度，学习率为 `2e-6`、dropout 为 `0.25`、batch size 为 `4`。

也可以运行保存了同一条命令的 Bash，选择一种方式执行即可：

```bash
bash internal_time_series/scripts/bash/train_transformer_Qwen3-8B_deepscaler6000_entropy_bce_ranking_scalar_head.sh
```

本节默认 GPU `31` 与 1.3.2 的训练 GPU `16`～`27` 不重叠，可在 GPU 可用时同时训练；与 1.3.3 的 GPU `31` 训练需依次执行或改用不同 GPU。训练输出为：

```text
internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce0.8_ranking0.2_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4/
```

完成后确认该目录中的 `best_model.pt` 和 `metrics.json` 已生成。训练指标文件会记录实际的 `0.8 / 0.2` 损失权重和 sigmoid 输出头，评测时读取同一组文件及归一化参数。

**（3）手动修改入口常量，再训练纯 BCE 组**

先等混合损失组训练全部完成，再打开下面这个 **entropy 专用入口文件**：

```text
internal_time_series/scripts/1_train_transformer_entropy_binary_bce_ranking_scalar_head.py
```

找到文件顶部、`TRAINING_MODULE` 定义之后的两个常量：

```python
HYBRID_BCE_WEIGHT = 0.8
HYBRID_PAIRWISE_WEIGHT = 0.2
```

手动改成下面的数值并保存：

```python
HYBRID_BCE_WEIGHT = 1.0
HYBRID_PAIRWISE_WEIGHT = 0.0
```

必须修改这个入口文件；仅修改被它导入的长文件名标量头脚本不会生效，因为入口会覆盖底层模块的权重。此次无需增加或改写训练逻辑。

然后运行以下完整命令，输入数据和超参数保持相同，仅将 `--output_dir` 换成含 `bce1.0_ranking0.0` 的独立目录：

```bash
CUDA_VISIBLE_DEVICES=31 python internal_time_series/scripts/1_train_transformer_entropy_binary_bce_ranking_scalar_head.py --input_files internal_time_series/data/train/deepscaler_adaptive_phases_multi_signal/Qwen3-8B/steps_labeled_1-5040_6049-7056_entropy.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_adaptive_predict/0.12_500_16384/Qwen3-8B/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce1.0_ranking0.0_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4 --dropout 0.25 --lr 2e-6 --batch_size 4
```

这条命令同样使用 GPU `31`，应与混合损失组依次训练；若希望同时训练，需准备各自独立的入口文件和 GPU。本节给出的流程为依次训练。

纯 BCE 组请直接使用上面的命令。原来的训练 Bash 仍指向 `bce0.8_ranking0.2` 输出目录，修改常量后不要用它启动纯 BCE 组，以免混淆两组训练结果。纯 BCE 组完成后，将 entropy 入口中的常量手动恢复为 `0.8 / 0.2` 并保存，避免后续混合损失实验误用本次设置；进程退出后的模块变量恢复不会改写这个入口文件。

两组各自的训练目录中均应有 `best_model.pt` 和 `metrics.json`。检查指标中记录的实际损失权重，混合组应为 `0.8 / 0.2`，纯 BCE 组应为 `1.0 / 0.0`。

**（4）复制两组评测可复用的缓存**

确认 11 个 `{数据集名}_0.12_500_16384` 目录下已有以下旧实验源文件夹中的生成缓存和 token 熵缓存：

```text
Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1
```

然后执行本节独立的复制脚本：

```bash
python internal_time_series/scripts/copy_prm_output_dir_entropy_bce_ranking_scalar_head.py
```

默认将同一批生成缓存和 token 熵缓存复制到混合损失、纯 BCE 两组各自的目录，共 11 个数据集、22 个目标目录、44 个文件；两组目录名分别含 `bce0.8_ranking0.2` 和 `bce1.0_ranking0.0`。脚本自动识别三种缓存布局。它不会复制旧 prepared 文件、模型评分或最终指标。复制前先检查全部源文件和目标文件，缺少源文件或目标缓存已存在时会停止；成功复制后，直接评测或恢复评测即可，不必再次复制。

如果此前已经给混合损失组复制过缓存，只为新增加的纯 BCE 组复制即可，避免默认模式因混合组目标已存在而停止：

```bash
python internal_time_series/scripts/copy_prm_output_dir_entropy_bce_ranking_scalar_head.py --target pure_bce
```

也可用 `--target hybrid` 仅复制混合损失组；单组各复制 22 个文件。默认 `--target all` 适合两组目标缓存均尚不存在的情况，任何模式都不会覆盖已有目标文件。

**（5）依次进行两组 Best-of-N 评测**

先确认 `/mnt/wangchenglong/models/Qwen3-8B` 指向实际模型目录，且训练 checkpoint、训练 `metrics.json` 和上述缓存均已准备好。等 1.7 的 GPU 步骤及其他占用 GPU `0`～`15` 的任务结束，再运行：

```bash
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_entropy_bce_ranking_scalar_head_on_Qwen3-8B.sh
```

以上命令评测混合损失组。纯 BCE 组已有单独的评测 Bash，也已随仓库提供；无需在服务器手动复制或修改评测脚本。两份 Bash 分别指向各自的 checkpoint、训练 metrics 和评测 output_dir，目录标识分别为 `bce0.8_ranking0.2` 和 `bce1.0_ranking0.0`。

等混合损失组评测成功结束，再运行纯 BCE 评测副本：

```bash
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler6000_entropy_bce_scalar_head_on_Qwen3-8B.sh
```

两组都必须使用 entropy 多信号评测入口。11 个任务均显式设置 `--transformer_signal entropy` 或 `--bon_transformer_signal entropy`，并将 token 剪枝比例设为 `0`，保持训练与评测的输入信号一致。原来默认使用 token 概率的评测脚本不能直接替代本节脚本。

每份 Bash 内部并发运行 11 个数据集，使用 GPU `0`～`15`，前五个任务为 DP=2，其余六个任务为 DP=1，TP 均为 1。与 1.3.2、1.3.3 及其他使用相同 GPU 的评测必须逐份执行，等前一份成功退出后再运行下一份。生成长度和上下文长度均为 `16384`，使用 `adaptive + 0.12/500` 划分，比较 `N=1、2、4、8`。

脚本已启用 `--resume` / `--bon_resume`，复用候选回答缓存，并进行本次评测所需的 entropy 特征提取和分类模型打分。两组结果分别写入以下独立目录：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_0.12_500_16384/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce0.8_ranking0.2_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4/
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_0.12_500_16384/Qwen3-8B_6000_transformer_entropy_multi_dim_causal_bce1.0_ranking0.0_hard_label_scalar_head_l8_h12_d384_dffn1536_r0.25_2e-6_b4/
```

AIME、MATH 的指标文件为 `metrics_entropy.csv`，逐题明细为 `details_{N}_entropy.csv`；其他数据集查看各自入口在结果目录生成的指标文件。各任务日志位于 `internal_time_series/results/eval/logs/{Bash文件名去掉.sh}/{时间戳与进程号}/{数据集名}.log`。失败后先检查日志，修复后重新运行同一 Bash，复用缓存继续评测。

### 1.4 构造5000条12_0.8训练数据、训练并评测

本次使用 Qwen3-8B，采用 `12_0.8_8192` 配置构造训练数据：使用 `original` 划分，目标 phase 数为 `12`，熵阈值为 `0.8`；生成和 Monte Carlo 标注的 `max_tokens`、`max_model_len` 均为 `8192`。分五批构造，每批 1008 条，实际共 **5040 条**。下面的命令都在 `internal_time_series` 仓库的上一级目录运行。

#### 1.4.1 构造并合并训练数据

首次运行先按 1.1 下载代码；已有仓库时，在仓库上一级目录更新 GitHub 的 `main` 分支代码：

```bash
git -C internal_time_series pull --ff-only origin main
```

完整更新仓库后再执行下列命令，以同步五份数据构造 Bash、通用合并脚本、训练代码、缓存复制脚本、七份评测 Bash 及其本地依赖。模型、题库、训练数据和评测缓存的位置仍按下文配置。

**（1）构造五批训练数据**

运行前，先确认五份 Bash 中的 `/mnt/wangchenglong/models/Qwen3-8B` 指向实际模型目录，或者将生成和标注两处 `--model_path` 都改为实际路径。

再检查 GPU 配置：当前生成使用 GPU `0`～`5`，标注使用 GPU `0`～`15`，均为 TP=1、每张卡一个 DP。按服务器上可用的 GPU 编号修改生成命令的 `--gpus` 和标注命令的 `--gpu_groups`，每个分组的卡数应与 `--tensor_parallel_size` 一致。

准备好后，按顺序逐条运行，等上一批完成后再运行下一批：

```bash
# Qwen3-8B 生成第 1～1008 条，共 1008 条。
bash -e internal_time_series/scripts/bash/build_data_1-1008_samples_12_0.8_Qwen3-8B.sh

# Qwen3-8B 生成第 1009～2016 条，共 1008 条。
bash -e internal_time_series/scripts/bash/build_data_1009-2016_samples_12_0.8_Qwen3-8B.sh

# Qwen3-8B 生成第 2017～3024 条，共 1008 条。
bash -e internal_time_series/scripts/bash/build_data_2017-3024_samples_12_0.8_Qwen3-8B.sh

# Qwen3-8B 生成第 3025～4032 条，共 1008 条。
bash -e internal_time_series/scripts/bash/build_data_3025-4032_samples_12_0.8_Qwen3-8B.sh

# Qwen3-8B 生成第 4033～5040 条，共 1008 条。
bash -e internal_time_series/scripts/bash/build_data_4033-5040_samples_12_0.8_Qwen3-8B.sh
```

每个 Bash 会依次完成生成回答与 phase 划分、判题、Monte Carlo 标注。标注时，每个选中的 phase 终点续写 `8` 次。`bash -e` 会在命令报错时停止。

五批结果保存在 `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/` 下，依次对应 `shard0_total40`、`shard1_total40`、`shard2_total40`、`shard3_total40` 和 `shard4_total40`。每个目录中会生成 `summary.jsonl`、`steps.jsonl`、`steps_labeled.jsonl` 和 `steps_monte_carlo_details.jsonl`。

标注进度可以查看 `internal_time_series/log/deepscaler_phases_12_0.8_8192/mc_parallel_work_Qwen3-8B_shardX_total40/` 中的 `worker_shard*.log`，其中 `X` 对应本批的 0～4。中断后的续跑方法见 4.1。

**（2）合并标注好的训练数据**

五批全部构造完成后，合并这五份 `steps_labeled.jsonl`。根据文件现在的位置，选择下面一种方式。

**如果五个文件仍在原来的位置**

直接运行专用合并脚本：

```bash
python internal_time_series/build_data/5_merge_qwen3_8b_12_0.8_8192_steps.py
```

脚本会先检查五个文件是否都存在、每份是否为 1008 条，全部通过后按 `shard0_total40` 到 `shard4_total40` 的顺序合并，共 5040 条。输出文件为：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl
```

如果缺文件、条数不符或 JSON 内容有误，脚本会停止。

**如果五个文件已经不在原来的位置**

在任意位置新建一个 `merge` 文件夹，例如：

```bash
mkdir -p /srv/data/merge
```

把五份标注文件复制进去，保留它们现在各不相同的文件名，不用改成 `part_xx.jsonl`。文件夹里只放这次要合并的五个 JSONL 文件，不要混入 `summary.jsonl`、`steps.jsonl` 或其他结果文件。

复制好后，在仓库上一级目录运行下面的命令，把 `/srv/data/merge` 换成你的实际路径：

```bash
python internal_time_series/build_data/5_merge_step_labeled_jsonls.py --folder /srv/data/merge --output internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl
```

通用脚本会按文件名排序后合并，保留原有标注，运行时会打印合并顺序和总条数。完成后应为 **5040 条**。

两种方式都保存到上面的 `steps_labeled_1-5040.jsonl`，已有同名输出会被替换。

#### 1.4.2 使用合并后的数据训练七组模型

合并完成后，使用同一份 `steps_labeled_1-5040.jsonl` 训练七组 Transformer。第一组为原始配置，后六组分别调整学习率、dropout、step 序列长度设置或模型维度，其余参数按下面的命令保持一致。所有实验均使用 5 折 GroupKFold，并按验证损失选择 checkpoint。

训练前，确认下面这个实际运行的脚本中，混合损失权重已经恢复为 `HYBRID_ABSOLUTE_WEIGHT = 0.8`、`HYBRID_PAIRWISE_WEIGHT = 0.2`，避免沿用 1.3 的消融设置：

```text
internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py
```

下面七条命令分别使用 GPU `0`～`6`，每条命令使用一张卡。按服务器实际可用的 GPU 编号修改 `CUDA_VISIBLE_DEVICES`。可以逐条执行，也可以在不同终端分别启动；每组结果保存到各自的 `--output_dir`，待全部训练完成后再进行七组评测。

```bash
# GPU 0：原始配置
CUDA_VISIBLE_DEVICES=0 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1 --dropout 0.25 --lr 1e-6 --batch_size 1

# GPU 1：lr=2e-6
CUDA_VISIBLE_DEVICES=1 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_2e-6_b1 --dropout 0.25 --lr 2e-6 --batch_size 1

# GPU 2：lr=5e-6
CUDA_VISIBLE_DEVICES=2 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_5e-6_b1 --dropout 0.25 --lr 5e-6 --batch_size 1

# GPU 3：lr=5e-7
CUDA_VISIBLE_DEVICES=3 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_5e-7_b1 --dropout 0.25 --lr 5e-7 --batch_size 1

# GPU 4：dropout=0.3
CUDA_VISIBLE_DEVICES=4 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.3_1e-6_b1 --dropout 0.3 --lr 1e-6 --batch_size 1

# GPU 5：max_len=4096
CUDA_VISIBLE_DEVICES=5 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 4096 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1_maxlen4096 --dropout 0.25 --lr 1e-6 --batch_size 1

# GPU 6：d_model=512、nhead=8、num_layers=8、dim_feedforward=2048
CUDA_VISIBLE_DEVICES=6 python internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford.py --input_files internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 512 --nhead 8 --num_layers 8 --dim_feedforward 2048 --max_len 2048 --transformer_type causal --weight_decay 1e-3 --output_dir internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h8_d512_dffn2048_r0.25_1e-6_b1 --dropout 0.25 --lr 1e-6 --batch_size 1
```

训练数据构造阶段的生成长度和上下文长度上限是 `8192`；这里的 `--max_len 2048` / `4096` 是 Transformer 的 step 序列位置编码长度设置。评测时使用的 LLM 生成长度和上下文长度上限另设为 `40960`。

每组训练的 `best_model.pt`、`metrics.json` 等文件保存在对应的 `--output_dir` 中。七份评测 Bash 已分别指向上面七组训练目录的 checkpoint 和训练指标文件，无需手动改成同一个 checkpoint。

本次七组模型的训练目录和评测结果目录统一使用 `Qwen3-8B_5000_12_0.8_8192_transformer_...` 前缀，标明训练数据的划分及长度配置，区分此前使用其他训练数据的 checkpoint。若已按旧名 `Qwen3-8B_5000_transformer_...` 完成本次训练，请在 `results/train/phase_predict/12_0.8_8192/Qwen3-8B/` 下将对应七个模型文件夹改为新名前缀，保留各组超参数后缀和文件内容，再运行评测，无需重新训练。

#### 1.4.3 复制中间结果并进行七组 Best-of-N 评测

训练完成后，先准备旧评测的中间结果，再复制到七组模型各自的评测目录，最后依次运行七份 Bash。下面的命令仍在仓库上一级目录运行。

**（1）准备并复制可复用的中间结果**

如果还没有旧评测结果，先按 1.2.1 第（4）步下载。复制脚本从 11 个 `{数据集名}_12_0.8` 目录下的以下旧实验文件夹读取缓存：

```text
Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1
```

准备好后，运行：

```bash
python internal_time_series/scripts/copy_prm_output_dir.py
```

这条命令把旧实验的生成结果（含 token 置信度）和 token 熵缓存，复制到七份 Bash 的 `--output_dir` / `--bon_output_dir` 对应文件夹，共 11 个数据集、77 个目标目录、154 个缓存文件。复制脚本会自动识别独立评测、NaturalPlan 和 transformer_bon 的三种缓存布局，并保留相对路径。prepared 缓存及旧评分结果不复制，后续评测使用本次 checkpoint 重新打分。

脚本会先检查所有源缓存和目标文件，再开始复制；缺少源文件或目标缓存已存在时会报错并停止。复制成功后无需再次运行，直接启动或恢复评测即可。

**（2）检查模型路径和 GPU 分配**

确认 `/mnt/wangchenglong/models/Qwen3-8B` 指向本机的 Qwen3-8B 模型，设置方法可参考 1.2.1 第（6）步；也可以同步修改七份 Bash 中的模型路径。确认七组训练目录中均已有 `best_model.pt` 和 `metrics.json`。

每份 Bash 并发评测 11 个数据集，共使用 GPU `0`～`15`：AIME 使用 `0、1`，MATH 使用 `2、3`，GPQA Diamond 使用 `4、5`，calendar 使用 `6、7`，meeting 使用 `8、9`，其余六个任务依次使用 `10`～`15`。所有任务均为 TP=1，前五个任务为 DP=2，其余为 DP=1。需要调整时，同时修改 `run_on_gpu` 的可见 GPU 列表及对应的 `--gpus` / `--bon_gpus` 分组。

**（3）依次运行七份评测 Bash**

七份脚本使用相同的 GPU 分配，按下面顺序逐条运行，等上一份完成且成功后再启动下一份。每条命令会用对应的一个 checkpoint，完成 11 个数据集的 Best-of-N 评测。

```bash
# 评测原始配置
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.25_1e-6_b1_on_Qwen3-8B.sh

# 评测lr=2e-6
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.25_2e-6_b1_on_Qwen3-8B.sh

# 评测lr=5e-6
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.25_5e-6_b1_on_Qwen3-8B.sh

# 评测lr=5e-7
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.25_5e-7_b1_on_Qwen3-8B.sh

# 评测dropout=0.3
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.3_1e-6_b1_on_Qwen3-8B.sh

# 评测max_len=4096
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h12_d384_dffn1536_r0.25_1e-6_b1_maxlen4096_on_Qwen3-8B.sh

# 评测d_model=512、nhead=8、num_layers=8、dim_feedforward=2048
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_l8_h8_d512_dffn2048_r0.25_1e-6_b1_on_Qwen3-8B.sh
```

本次评测使用 `original` 划分，目标 phase 数为 `12`，熵阈值为 `0.8`；生成长度和上下文长度上限均为 `40960`。七份 Bash 均已启用 `--resume` 或 `--bon_resume`，会读取复制的缓存继续运行，并比较 `N=1、2、4、8` 的效果。

评测结果保存到以下目录中的 `metrics.json`：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/{对应训练目录名}/metrics.json
```

各数据集的日志保存在 `internal_time_series/results/eval/logs/{Bash文件名去掉.sh}/{时间戳与进程号}/{数据集名}.log`。任务失败时，Bash 会输出对应日志位置并返回非零退出码；修复后重跑该 Bash 即可复用已有缓存继续评测。

#### 1.4.4 12_0.8划分的跨模型Best-of-N评测

本节固定使用 1.4.2 第一组原始配置训练出的 Transformer 评分模型，将生成回答的模型分别换成 `DeepSeek-R1-Distill-Qwen-1.5B` 和 `DeepSeek-R1-Distill-Qwen-7B`，重新完成 1.4.3 中选定的 7 个数据集的 Best-of-N 评测。这样可以观察：在 Qwen3-8B 轨迹上训练的评分模型，能否用于选择两个 DeepSeek 模型生成的回答。

两组评测共用同一个 checkpoint 和训练时的特征归一化信息。训练数据仍是 1.4.1 构造的 5040 条 `12_0.8_8192` 轨迹；本节只更换生成模型，直接加载已训练好的评分模型。评测使用 `original` 划分，目标 phase 数为 `12`，熵阈值为 `0.8`，生成长度和上下文长度上限均为 `40960`，比较 `N=1、2、4、8` 的效果。

下面在 Linux 服务器上使用 1.1 中的 Python 环境，命令仍在 `internal_time_series` 仓库的上一级目录运行。

**（1）准备代码、生成模型和同一个Transformer checkpoint**

先更新代码，以同步本节的 Bash 和各数据集评测入口：

```bash
git -C internal_time_series pull --ff-only origin main
```

本节依赖的七份评测题库、BBH 任务提示词、通用评测入口和共享模块均随代码提供。已有 Python 环境还需安装数学判题使用的依赖；新建环境按 1.1 安装最新 `requirements.txt` 即可：

```bash
python -m pip install pylatexenc==2.10
```

确认下面两个本地目录分别保存对应的完整生成模型，或者修改 Bash 开头的 `DS_1_5B_MODEL_PATH` 和 `DS_7B_MODEL_PATH`：

```text
/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-1.5B
/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-7B
```

确认下面的训练目录中已有 `best_model.pt` 和 `metrics.json`：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

这对应 1.4.2 的原始配置：8 层、12 个注意力头、模型维度 384、前馈层维度 1536、dropout 为 0.25、学习率为 `1e-6`、batch size 为 1。若要改用另一组已训练模型，修改 Bash 开头的 `TRANSFORMER_DIR`，两组生成模型仍会共用该目录下的 checkpoint 和训练指标，结果目录的最后一级也会随之改变。

本次由两个 DeepSeek 模型分别重新生成候选回答，并计算各自的 token 置信度、熵和 phase 划分，直接运行下面的评测脚本即可。

**（2）检查GPU分配和评测入口**

两组生成模型同时评测，GPU 分配如下。每组内部按数据集顺序运行，当前数据集完成后才启动下一个数据集。

| 生成模型 | 结果目录别名 | 物理 GPU 编号 | 每个数据集的生成并行方式 |
| --- | --- | --- | --- |
| `DeepSeek-R1-Distill-Qwen-1.5B` | `DS-1.5B` | `0`～`15` | TP=1，DP=16，每张卡一个模型副本 |
| `DeepSeek-R1-Distill-Qwen-7B` | `DS-7B` | `16`～`31` | TP=1，DP=16，每张卡一个模型副本 |

两组的评测顺序均为：AIME、MATH、GPQA Diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement，共 7 个数据集。启动前确认 GPU `0`～`31` 均可供本次任务使用。

Bash 已按 DeepSeek 的入口方式配置：AIME 和 MATH 使用不带 `_qwen` 后缀的 `3_best_of_n_via_phases_scores.py`；GPQA 和 BBH 设置 `--bon_chat_template deepseek_r1_distill_qwen`；NaturalPlan 设置 `--qwen3_model false`。这些入口使用各自支持的 DeepSeek 或通用提示词方式。

**（3）开始评测并查看结果**

运行这一条命令，同时启动两组生成模型的评测：

```bash
bash internal_time_series/scripts/bash/test_transformer_best_of_n_Qwen3-8B_deepscaler5000_12_0.8_40960_cross_model_deepseek.sh
```

两组结果分别保存在下面目录中的 `metrics.csv`，候选回答和本次新计算的中间结果也保存在各自的评测目录中。GPQA 和 BBH 还会产生 `metrics.json`：

```text
internal_time_series/results/eval/best_of_n_prms/DS-1.5B/{数据集名}_12_0.8/{对应训练目录名}/metrics.csv
internal_time_series/results/eval/best_of_n_prms/DS-7B/{数据集名}_12_0.8/{对应训练目录名}/metrics.csv
```

默认的 `{对应训练目录名}` 为上面列出的 `Qwen3-8B_5000_12_0.8_8192_transformer_..._r0.25_1e-6_b1`。它记录评分模型的训练来源；路径中的 `DS-1.5B` 或 `DS-7B` 则记录本次实际生成回答的模型。

日志保存在 `internal_time_series/results/eval/logs/{Bash文件名去掉.sh}/{时间戳与进程号}/{DS-1.5B或DS-7B}/{数据集名}.log`。脚本已启用 `--resume` 或 `--bon_resume`：首次在新的 DeepSeek 结果目录中从头生成；中断后重跑同一条 Bash，则继续本次实验已完成的部分。某个数据集报错后，对应生成模型停止后续数据集，另一组继续运行，Bash 最终返回非零退出码并输出日志位置。

#### 1.4.4-新增 DS-7B生成结果上的六个PRM Baseline Best-of-N评测

1.4.4 已经用固定的 Transformer 评分模型评测了两个 DeepSeek 生成模型。本节补充六个 PRM baseline，范围限定为 `DeepSeek-R1-Distill-Qwen-7B` 生成的七个任务：AIME、MATH、GPQA Diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement。六个 PRM 和已有 Transformer 使用同一批 DS-7B 候选回答，比较谁更容易选出正确回答。

划分配置沿用 1.4.4：使用 `original` 算法，目标 phase 数为 `12`，熵阈值为 `0.8`，候选回答的生成长度和上下文长度上限均为 `40960`。每题已有 8 份候选，本节比较 `N=1、2、4、8` 的 Best-of-N 正确率，分别保留阶段分数相乘、最低分、平均分及最后一个阶段分数四种汇总方式，即 `product、min、mean、last`。六个 PRM、七个任务共 **42 组新增评测**。

下面在 Linux 服务器上使用 1.1 中的 Python 环境，命令仍在 `internal_time_series` 仓库的上一级目录运行。

**（1）准备代码和六个PRM模型**

新增入口及其共享配置、缓存检查代码为：

```text
internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh
internal_time_series/scripts/run_ds7b_prm_baselines.py
internal_time_series/scripts/run_phase_count_ablation.py
```

部署时需要同步这三个文件，以及原有的六份数学 PRM 评测 Python、GPQA/BBH 的 `run_prm_bon.py`、NaturalPlan 评测入口和 `scripts/transformer_bon` 共享模块。已有环境应安装数学判题依赖 `pylatexenc==2.10`。

模型默认从 `/mnt/wangchenglong/models` 读取。先按 1.2.1 准备下面六个 PRM 及 VersaPRM 的基座模型，并保留 1.4.4 使用的 DS-7B 模型目录：

| PRM baseline | 本地模型文件夹 | 结果文件夹 |
| --- | --- | --- |
| Qwen2.5-Math-PRM | `Qwen2.5-Math-PRM-7B` | `Qwen2.5-Math-PRM-7B_phases` |
| FoVer | `Qwen-2.5-7B-FoVer-PRM-2026` | `Qwen-2.5-7B-FoVer-PRM-2026_phases` |
| VersaPRM | `VersaPRM` | `VersaPRM_phases` |
| RLHFlow Deepseek | `RLHFlow-PRM-Deepseek-8B` | `RLHFlow-PRM-Deepseek-8B_phases` |
| RLHFlow Mistral | `RLHFlow-PRM-Mistral-8B` | `RLHFlow-PRM-Mistral-8B_phases` |
| Math-Shepherd | `math-shepherd-mistral-7b-prm` | `Math-Shepherd-PRM-7B_phases` |

`VersaPRM/adapter_config.json` 中的 `base_model_name_or_path` 应指向本机 `Llama-PRM800K` 目录。DS-7B 默认路径仍为 `/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-7B`，用于读取 tokenizer 和已有熵缓存对应的模型信息。本节直接加载 PRM 权重评分，已有 Transformer 的训练 checkpoint 不会被重新加载。

**（2）检查1.4.4已经生成的DS-7B中间结果**

先确认 1.4.4 中 DS-7B 对应的七个任务已经完成。默认从下面七个目录读取文件：

```text
internal_time_series/results/eval/best_of_n_prms/DS-7B/{数据集名}_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

文件夹最后一级表示 Transformer 的训练来源；路径中的 `DS-7B` 表示这些回答实际由 DS-7B 生成。所需文件如下，共 **14 个输入文件**：

| 数据集名 | 源目录中需要的文件 | 使用方式 |
| --- | --- | --- |
| `aime`、`math` | `summary.jsonl`、`steps.jsonl` | 六个数学 PRM 直接读取已有候选回答、正确性标签和 phase 范围，分别重新打分。 |
| `gpqa_diamond`、`logical_deduction_five_objects`、`causal_judgement` | `.bon_generation.jsonl`、`.bon_token_entropies.jsonl` | 复制到各 PRM 目录，继续使用相同候选和熵，以 `12_0.8` 构造 phase 并评分。 |
| `calendar`、`meeting` | `.staging/.bon_generation.jsonl`、`.bon_token_entropies.jsonl` | 保留 NaturalPlan 的相对路径，复制到各 PRM 目录后继续评测。 |

除此之外，最后的对比表还会读取七个源目录中的 `metrics.csv`，作为 1.4.4 已有的 Transformer 结果。AIME 和 MATH 读取 `summary.jsonl` 时使用其中的回答、判题结果及阶段范围，PRM 分数由本次重新计算。

先运行检查：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh --stage check
```

检查要求每题 8 份候选完整，并核对题目、标准答案、候选编号、生成 token 与熵之间的对应关系。AIME、MATH 会额外检查 `summary.jsonl` 和 `steps.jsonl` 是否成对完整，是否具有有效的 phase 范围和判题结果。若文件缺失或原评测尚未完成，应先完成 1.4.4 的 DS-7B 部分，再继续本节。当前本地工作区没有这七组 DS-7B 结果，实际输入完整性需在保存结果的服务器上检查。

若 1.4.4 当时改用了其他训练模型文件夹名，通过 `--source-folder` 指定实际文件夹名；如果整个结果根目录被移动，通过 `--source-root` 指向移动后的 `DS-7B` 目录。两个参数都应对应 DS-7B 的结果。

**（3）准备各PRM目录并检查GPU分配**

检查通过后，运行：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh --stage prepare
```

默认在原来七个 `{数据集名}_12_0.8` 目录下创建六个 PRM 结果文件夹，共 42 个。AIME 和 MATH 的六个 PRM 直接读取同一份源文件；其余五个任务共向 30 个 PRM 文件夹分发 60 个生成、熵缓存文件。复制采用独立副本，启动前会核对磁盘容量和目标目录来源。已有的 Transformer 目录保留其原有结果。

本节默认使用物理 GPU `0`～`31`，按七个任务的顺序运行；每个任务依次运行上表中的六个 PRM，当前评测结束后才启动下一个评测。TP 数保持原设置：AIME、MATH、GPQA Diamond、calendar 和 meeting 的 PRM 使用 TP=2、DP=16；两个 BBH 任务使用 TP=1、DP=32。用于读取缓存和构造 phase 的生成侧参数保持 TP=1，DP 增加为 32。本节与 1.4.5 使用同一批 32 张卡，两节应顺序运行。

PRM 评分批大小默认为 1，可按显存调整。PRM 输入长度上限沿用原流程的 `500000`，回答长度上限仍为 `40960`；模型的实际长度支持和显存需求需要在目标服务器验证。运行前确认所选 GPU 空闲，尤其避免与仍在运行的 1.4.4 DS-7B 任务使用同一批卡。

**（4）启动仅DS-7B的六个PRM评测**

先打印全部 42 条评测命令，查看模型路径、DeepSeek 入口参数和结果目录：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh --dry-run
```

确认后运行完整评测，命令会自动执行检查和缓存准备：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh
```

GPQA 和 BBH 使用 `--bon_chat_template deepseek_r1_distill_qwen`，NaturalPlan 使用 `--qwen3_model false`；相关入口的共享 runtime 显式指向不带 `_qwen` 后缀的 `3_best_of_n_via_phases_scores.py`。AIME 和 MATH 使用原有六份 PRM 评分程序，直接读取 DS-7B 的数学回答。所有 PRM 均配置各自对应的权重和阶段标记。

若模型目录不同，可在同一条命令后修改路径，并显式保留 GPU `0`～`31` 的配置，例如：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh --models-root /srv/models --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 --prm-tp 2
```

其他常用参数包括 `--model-path` 指定 DS-7B 模型路径、`--prm-batch-size` 调整评分批大小、`--output-root` 为六个 PRM 选择独立的新结果根目录。只评测某个任务时，可以添加 `--tasks aime` 等参数。

**（5）查看PRM结果、与已有Transformer对比及中断恢复**

每组 PRM 结果保存在：

```text
internal_time_series/results/eval/best_of_n_prms/DS-7B/{数据集名}_12_0.8/{PRM结果文件夹}/metrics.csv
```

GPQA 和 BBH 还会产生 `metrics.json`；统一汇总读取 `metrics.csv`。全部评测完成后，脚本自动写入以下汇总文件：

```text
internal_time_series/results/eval/best_of_n_prms/DS-7B/ds7b_prm_baselines_summary/ds7b_prm_best_of_n.csv
internal_time_series/results/eval/best_of_n_prms/DS-7B/ds7b_prm_baselines_summary/ds7b_transformer_vs_prms.csv
internal_time_series/results/eval/best_of_n_prms/DS-7B/ds7b_prm_baselines_summary/status.json
```

第一份表只包含本次六个 PRM，第二份表将它们与 1.4.4 已有 Transformer 的 DS-7B 结果放在一起，逐项记录任务、评分模型、N、阶段分数汇总方式和正确率。完整时分别为 672 行和 784 行结果。缺失或不完整的指标会在 `status.json` 中列出，命令返回非零退出码，缺失项不按零分计算。需要单独更新汇总时运行：

```bash
bash internal_time_series/scripts/bash/run_ds7b_prm_baselines_12_0.8_40960.sh --stage summarize
```

日志位于 `internal_time_series/results/eval/logs/ds7b_prm_baselines/{时间戳与进程号}/{数据集名}/{PRM结果文件夹}.log`。任一任务报错后会停止后续评测并输出日志位置。修复后重跑原命令，已有 PRM 入口会通过 `--resume` 或 `--bon_resume` 继续本次实验。重复准备会保留兼容的已有缓存；改变候选来源或模型路径时，使用新的 `--output-root`，避免混用旧评分结果。

#### 1.4.5 40960长度下的phase阶段数消融与Best-of-N评测

本节固定使用 1.4.2 第一组原始配置的 Transformer，比较它和六个 PRM baseline 在不同 phase 阶段数下选择回答的效果。评分模型仍由 Qwen3-8B 生成、按 `12_0.8_8192` 划分并标注的 5040 条轨迹训练得到，本节直接加载训练结果。评测回答仍是 Qwen3-8B 在长度上限 `40960` 下生成的同一批候选，每题 8 份，覆盖 AIME、MATH、GPQA Diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement 七个任务。

这次只调整评测回答的阶段数：在 `original` 算法和熵阈值 `0.8` 不变的条件下，将原来的目标阶段数 `12` 分别改为 `4、8、16、20`。例如，同一份回答可以被划成较少的长阶段，也可以被划成较多的短阶段，再由同一个评分模型打分，观察选择结果是否改变。这里改变的是评测时怎样划分回答，训练数据及其标签保持固定。

每组划分均比较 `N=1、2、4、8`，并保留 `product、min、mean、last` 四种阶段分数汇总方式。这四种方式分别把阶段分数相乘、取最低分、取平均分或取最后一个阶段的分数，再选择总分最高的候选。四组阶段数、七个任务、七个评分模型合计 **196 组评测**。阶段数是算法的目标值，token 边界映射到 step 后可能合并，实际阶段数应以新输出中的 `phase_ranges` 为准。

下面在 Linux 服务器上使用 1.1 中的环境，所有命令都在 `internal_time_series` 仓库的上一级目录运行。

**（1）准备固定的Transformer和六个PRM**

本节的统一入口为：

```text
internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh
internal_time_series/scripts/run_phase_count_ablation.py
```

Transformer 默认读取下面训练目录中的 `best_model.pt` 和 `metrics.json`，与 1.4.3 的第一组一致：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

生成模型及 PRM 默认从 `/mnt/wangchenglong/models` 读取。先按 1.2.1 准备模型，确认下面八个目录存在；其中 Llama-PRM800K 是 VersaPRM 的基座模型。

| 用途 | 模型文件夹 |
| --- | --- |
| 生成模型及 token 熵计算 | `Qwen3-8B` |
| 六个 PRM baseline | `Qwen2.5-Math-PRM-7B`、`Qwen-2.5-7B-FoVer-PRM-2026`、`VersaPRM`、`RLHFlow-PRM-Deepseek-8B`、`RLHFlow-PRM-Mistral-8B`、`math-shepherd-mistral-7b-prm` |
| VersaPRM 基座 | `Llama-PRM800K` |

`VersaPRM/adapter_config.json` 的 `base_model_name_or_path` 必须指向本机的 `Llama-PRM800K` 目录。已有环境也需按 1.4.4 安装数学判题依赖 `pylatexenc==2.10`。

**（2）准备七个任务可复用的生成结果和token熵**

本次沿用 1.4.3 的缓存来源。每个任务的源目录为：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/
```

这里的旧文件夹名仅表示候选回答和 token 信息的来源，评分时使用的是第（1）步列出的新训练 checkpoint。七个任务需要的缓存布局如下，共 **14 个源文件**：

| 数据集名 | 源目录内的生成缓存，包含回答 token 及其 logprob | 源目录内的 token 熵缓存 |
| --- | --- | --- |
| `aime`、`math` | `.generation_tmp.jsonl` | `.token_entropies.jsonl` |
| `gpqa_diamond`、`logical_deduction_five_objects`、`causal_judgement` | `.bon_generation.jsonl` | `.bon_token_entropies.jsonl` |
| `calendar`、`meeting` | `.staging/.bon_generation.jsonl` | `.bon_token_entropies.jsonl` |

若这些文件已按 1.2.1 下载到服务器，直接检查即可。还没有时，先登录 ModelScope，再执行下面的命令。先设置两个路径变量，用于缩短后面的下载命令：

```bash
CACHE_ROOT=results/eval/best_of_n_prms/Qwen3-8B
CACHE_FOLDER=Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1
for DATASET in aime math; do modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.generation_tmp.jsonl" "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.token_entropies.jsonl"; done
for DATASET in gpqa_diamond logical_deduction_five_objects causal_judgement; do modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.bon_generation.jsonl" "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.bon_token_entropies.jsonl"; done
for DATASET in calendar meeting; do modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.staging/.bon_generation.jsonl" "$CACHE_ROOT/${DATASET}_12_0.8/$CACHE_FOLDER/.bon_token_entropies.jsonl"; done
```

之后运行缓存检查：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --stage check
```

检查会逐条核对题目、标准答案、候选编号和 token 信息，要求每题的 8 份候选完整，并检查熵是否对应同一份 token 序列。文件缺失、候选不完整或题库版本不匹配时会停止并列出问题，先修复或完成原实验的缓存，再继续本节。当前本地工作区未备齐这些缓存，完整性需在保存实验结果的服务器上验证。

**（3）把生成结果和token熵复制到四组新实验目录**

缓存检查通过后运行：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --stage prepare
```

脚本只复制阶段划分前的生成和 token 熵缓存。新实验会根据 `4、8、16、20` 各自的参数重新构造 phase 边界并打分。新目录位于：

```text
internal_time_series/results/eval/phase_count_ablation/Qwen3-8B_5000_12_0.8_8192/{数据集名}_{阶段数}_0.8_40960/{评分模型目录名}/
```

AIME 和 MATH 先把缓存放到 Transformer 目录；后续六个 PRM 直接读取同一划分下由该 Transformer 生成的 `summary.jsonl`、`steps.jsonl`。其他五个任务分别向 Transformer 和六个 PRM 目录分发相同的生成和熵文件。默认共准备 148 个缓存目录、复制 296 个文件，复制前会打印所需磁盘空间并检查剩余容量。

重复执行准备命令会保留已完成的本次缓存。脚本会检查来源和实验参数是否一致，若目标目录属于其他实验或候选回答发生变化，则报错并要求使用新的结果目录。生成和熵缓存采用独立文件副本，原始缓存可继续用于其他实验。

**（4）检查GPU并开始四组评测**

默认使用物理 GPU `0`～`31`。四组阶段数按 `4、8、16、20` 顺序运行；每组按第一个段落列出的七个任务顺序运行，每个任务先评测 Transformer，再依次评测六个 PRM。一个评测进程成功结束后才启动下一个进程，因此当前进程使用整个已配置卡池。

TP 数保持原设置：Transformer 及熵计算使用 TP=1、DP=32；AIME、MATH、GPQA Diamond 和两个 NaturalPlan 任务的 PRM 使用 TP=2、DP=16；两个 BBH 任务的 PRM 使用 TP=1、DP=32。PRM 评分批大小默认是 1，可根据显存调整。PRM 输入长度上限沿用旧流程的 `500000`，评测回答本身的生成和上下文上限仍是 `40960`；具体模型是否支持相应长度及显存需求，需要在服务器上验证。

可以先打印全部 196 条命令，查看模型、缓存、输出位置及 GPU 参数：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --dry-run
```

确认所选 GPU 空闲后，运行完整评测：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh
```

该命令会自动执行缓存检查和准备，再开始打分。需要更改模型路径时，可在同一条命令后修改路径，并显式保留 GPU `0`～`31` 的配置，例如：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --models-root /srv/models --gpus 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31 --prm-tp 2
```

常用参数包括：`--source-root` 指向七个 `{数据集名}_12_0.8` 文件夹的上一级；`--source-folder` 指定共同的源模型文件夹名；`--train-dir` 指向本次固定评分模型的训练目录；`--output-root` 设置独立的新结果根目录；`--prm-batch-size` 调整 PRM 的评分批大小。改变评分模型或缓存来源时，使用新的结果根目录。

如果只想先运行其中一组或一个任务，可以使用：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --segments 4 --tasks aime
```

**（5）查看结果、补跑12阶段对照与中断恢复**

每个评分模型的 Best-of-N 正确率以其目录中的 **`metrics.csv`** 为准。GPQA 和 BBH 还会产生 `metrics.json`；AIME、MATH 和 NaturalPlan 的统一读取入口是 `metrics.csv`。七种评分模型的目录名分别是本次训练目录名，以及 `Qwen2.5-Math-PRM-7B_phases`、`Qwen-2.5-7B-FoVer-PRM-2026_phases`、`VersaPRM_phases`、`RLHFlow-PRM-Deepseek-8B_phases`、`RLHFlow-PRM-Mistral-8B_phases`、`Math-Shepherd-PRM-7B_phases`。

全部运行成功后，脚本自动将四种汇总方式下的 `N=1、2、4、8` 结果写入：

```text
internal_time_series/results/eval/phase_count_ablation/Qwen3-8B_5000_12_0.8_8192/phase_count_best_of_n.csv
internal_time_series/results/eval/phase_count_ablation/Qwen3-8B_5000_12_0.8_8192/phase_count_summary_status.json
```

汇总表逐行记录阶段数、任务、评分模型、N、汇总方式和正确率，不把不同任务合成一个总分。若单独汇总已有结果，运行：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --stage summarize
```

缺失或尚不完整的结果会在状态文件中列出，命令返回非零退出码；已有结果仍可查看，缺失部分不按零分计算。

原来的 12 阶段 Transformer 对照应使用 1.4.3 第一组、由 `12_0.8_8192` 训练数据得到的模型结果。旧缓存来源文件夹内的 Transformer 指标属于旧评分模型，不能直接作为本次训练模型的 12 阶段对照。若要将 12 阶段也放进本次相同流程和统一汇总中，可单独补跑：

```bash
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --segments 12
bash internal_time_series/scripts/bash/run_phase_count_ablation_40960.sh --stage summarize --segments 4 8 12 16 20
```

日志保存在 `internal_time_series/results/eval/logs/phase_count_ablation/{时间戳与进程号}/{数据集名}_{阶段数}/{评分模型目录名}.log`。任一评测失败后，脚本会停止后续任务并给出日志位置。修复后重跑原命令，既有评测入口会通过 `--resume` 或 `--bon_resume` 继续本次划分的中间结果。只改变 GPU 分配时可以继续原实验；改变阶段数时使用对应的新目录，改变缓存来源或评分模型时使用新的 `--output-root`。

#### 1.4.6 用DS-1.5B重新构造训练数据、训练并进行七个数据集的Best-of-N评测

本节将 1.4 的训练数据生成模型换成 `DeepSeek-R1-Distill-Qwen-1.5B`，再用它生成的轨迹重新训练 Transformer，最后在 DS-1.5B 已生成的候选回答上评测。与 1.4.4 的区别是：本节评分模型也由 DS-1.5B 数据训练，不再使用 Qwen3-8B 数据训练出的 checkpoint。数据与结果目录中统一用 `DS-1.5B` 表示这个模型。

运行前先在仓库上一级目录更新完整代码，以同步本节的数据构造 Bash、合并脚本、训练和评测入口，以及它们依赖的通用模块和提示词文件：

```bash
git -C internal_time_series pull --ff-only origin main
```

数据构造和训练参数沿用 1.4.1、1.4.2：同一份固定顺序题库的前 **5040 条**，分五批，每批 1008 条；使用 `original` 划分、目标 phase 数 `12`、熵阈值 `0.8`，训练数据生成与 Monte Carlo 标注的长度上限均为 `8192`，每个选中的 phase 终点续写 `8` 次。训练保留原始配置及六组参数变化，共七组。评测只处理 AIME、MATH、GPQA Diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement 七个任务，长度上限为 `40960`，每题 8 份候选，比较 `N=1、2、4、8`。

下面在 Linux 服务器上使用 1.1 的 Python 环境，所有命令都在 `internal_time_series` 仓库的上一级目录运行。

**（1）确认模型、代码和已有评测缓存**

训练数据生成与 Monte Carlo 标注分别使用 `build_data/1_generate_internal_time_series_with_phases_vllm.py`、`build_data/4_build_phase_prospective_correctness_label_via_monte_carlo.py`，两者均不带 `_qwen` 后缀。判题仍使用 `build_data/2_validate_answer_correctness.py`。

评测入口按模型架构选择，具体如下；这些参数已经写入本节的实验入口，不用手动给每个任务再添加：

| 数据集 | 评测 Python | DS-1.5B 的设置 |
| --- | --- | --- |
| AIME、MATH | `internal_time_series/scripts/3_best_of_n_via_phases_scores.py` | 使用不带 `_qwen` 的入口 |
| GPQA Diamond | `internal_time_series/GPQA/baselines/run_transformer_bon.py` | `--bon_chat_template deepseek_r1_distill_qwen` |
| calendar、meeting | `internal_time_series/NaturalPlan/evaluate_calendar_scheduling.py`、`internal_time_series/NaturalPlan/evaluate_meeting_planning.py` | `--qwen3_model false` |
| logical、causal | `internal_time_series/BBH/run_transformer_bon.py` | `--bon_chat_template deepseek_r1_distill_qwen`；任务全名分别为 `logical_deduction_five_objects`、`causal_judgement` |

GPQA、BBH 和 NaturalPlan 还显式指定不带 `_qwen` 的 `3_best_of_n_via_phases_scores.py` 作为底层运行代码。不会向 DeepSeek 入口传入 Qwen3 专用的 thinking 开关。

默认生成模型路径为 `/mnt/wangchenglong/models/DeepSeek-R1-Distill-Qwen-1.5B`。数据构造时，如需换成其他路径，先在当前终端设置：

```bash
export DS_1_5B_MODEL_PATH=/srv/models/DeepSeek-R1-Distill-Qwen-1.5B
```

后面评测命令的模型路径通过 `--model-path` 单独指定；若使用默认路径，两处都不用修改。已有 Python 环境还需包含数学判题依赖：

```bash
python -m pip install pylatexenc==2.10
```

旧评测缓存从下面七个数据集目录读取。它们应是 DS-1.5B 在 `12_0.8`、长度上限 `40960` 下生成的结果：

```text
internal_time_series/results/eval/best_of_n_prms/DS-1.5B/{数据集名}_12_0.8/
```

脚本支持缓存直接放在上述目录中，也支持保留 1.4.4 的以下原始 checkpoint 子文件夹；如果实际放在另一个共同子文件夹中，在 `check` 和 `prepare` 命令末尾增加 `--source-folder 实际子文件夹名`：

```text
Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1
```

这个旧文件夹名记录当时评分模型的来源，不表示候选由 Qwen3-8B 生成。本节只从 `DS-1.5B` 目录取缓存。先检查这些文件是否存在且非空，以及训练代码的损失权重是否符合本节设置：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage check
```

这一步只检查文件和损失权重，不代表已经核实每题 8 份候选全部完整。评测入口会继续按题目及候选编号读取缓存，缺失的生成或熵计算仍可能需要补跑。

**（2）依次构造五批DS-1.5B训练数据**

五份 Bash 依次完成生成及 phase 划分、判题和 Monte Carlo 标注。生成使用 GPU `0`～`5`，标注使用 GPU `0`～`15`，与 1.4.1 一致，均为 TP=1、每张卡一个 DP。先确认这些卡可用，再逐条运行，上一批成功后再启动下一批：

```bash
bash internal_time_series/scripts/bash/build_data_1-1008_samples_12_0.8_DS-1.5B.sh
bash internal_time_series/scripts/bash/build_data_1009-2016_samples_12_0.8_DS-1.5B.sh
bash internal_time_series/scripts/bash/build_data_2017-3024_samples_12_0.8_DS-1.5B.sh
bash internal_time_series/scripts/bash/build_data_3025-4032_samples_12_0.8_DS-1.5B.sh
bash internal_time_series/scripts/bash/build_data_4033-5040_samples_12_0.8_DS-1.5B.sh
```

每批的 `summary.jsonl`、`steps.jsonl`、`steps_labeled.jsonl` 和 `steps_monte_carlo_details.jsonl` 分别保存在下面根目录的 `shard0_total40`～`shard4_total40` 中：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192/DS-1.5B/
```

Monte Carlo 日志和工作文件保存在 `internal_time_series/log/deepscaler_phases_12_0.8_8192/mc_parallel_work_DS-1.5B_shardX_total40/`，其中 `X` 为 0～4。修改 GPU 时，分别修改 Bash 内的 `--gpus` 和 `--gpu_groups`；数据构造中断后的处理方法见 4.1。

**（3）合并五份已标注训练数据**

如果五份 `steps_labeled.jsonl` 仍在各自原始目录中，直接运行：

```bash
python internal_time_series/build_data/5_merge_ds_1_5b_12_0.8_8192_steps.py
```

脚本先检查五份文件，每份必须包含 1008 条有效 JSON，再按 shard 0～4 的顺序合并为 5040 条。缺文件、JSON 错误或条数不符时停止。合并文件为：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192/DS-1.5B/steps_labeled_1-5040.jsonl
```

如果五份文件已经移到别处，在任意位置新建 `merge` 文件夹，只放入这五份已标注文件，保留各不相同的文件名，然后调用通用合并脚本。将下面路径换成实际位置：

```bash
mkdir -p /srv/data/merge_ds_1_5b
python internal_time_series/build_data/5_merge_step_labeled_jsonls.py --folder /srv/data/merge_ds_1_5b --output internal_time_series/data/train/deepscaler_phases_12_0.8_8192/DS-1.5B/steps_labeled_1-5040.jsonl
```

通用脚本按文件名排序，完成后查看输出总数，应为 **5040 条**。这两种方式都合并 `steps_labeled.jsonl`，已有同名合并输出会被替换。

**（4）七组模型依次训练，每组五折分别放在GPU 0～4**

训练使用 `internal_time_series/scripts/1_train_transformer_regress_phase_correctness_on_multi_dim_multi_source_trajectories_with_hybrid_loss_kford_dpfold.py`。五折分别设置 `--fold_gpu_ids 0 1 2 3 4`，每折独占一张卡并行训练；五折完成后的最终完整数据训练和测试使用 `--refit_gpu_id 0`。七组之间依次执行，上一组完成后再启动下一组，避免多组争用同一批 GPU。

七组参数与 1.4.2 相同：

| 组名 | 相对原始配置的变化 |
| --- | --- |
| `original` | 8 层、12 个注意力头、模型维度 384、前馈维度 1536、max_len=2048、dropout=0.25、lr=1e-6、batch_size=1 |
| `lr2e-6` | lr=2e-6 |
| `lr5e-6` | lr=5e-6 |
| `lr5e-7` | lr=5e-7 |
| `dropout0.3` | dropout=0.3 |
| `maxlen4096` | max_len=4096 |
| `d512` | 模型维度 512、8 个注意力头、前馈维度 2048 |

各组均使用五折 GroupKFold、causal Transformer、weight_decay=1e-3、按验证 loss 选择模型；步骤正确率回归项和排序项权重为 `0.8 / 0.2`，其他新增损失项为零。入口会检查实际训练 Python 中的权重，防止沿用其他消融实验的设置。`--max_len` 是评分模型的 step 序列设置，训练数据生成长度上限仍为 `8192`。

先打印七条完整训练命令，确认路径和参数：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage train --dry-run
```

确认 GPU `0`～`4` 空闲、合并数据已准备好后启动：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage train
```

各组的 `best_model.pt`、`metrics.json` 和五折训练结果保存在独立目录：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/DS-1.5B/DS-1.5B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_{对应组超参数}/
```

如果训练中断，用同一配置恢复：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage train --resume
```

**（5）将已有DS-1.5B生成和熵缓存复制到新评测目录**

训练完成后运行：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage prepare
```

脚本为七组模型、七个任务准备 49 个结果目录，共复制 98 个文件。AIME、MATH 复制 `.generation_tmp.jsonl` 和 `.token_entropies.jsonl`；GPQA、logical、causal 复制 `.bon_generation.jsonl` 和 `.bon_token_entropies.jsonl`；calendar、meeting 复制 `.staging/.bon_generation.jsonl` 和 `.bon_token_entropies.jsonl`，保留各自的相对路径。

只复制生成和 token 熵文件，不复制旧 prepared、旧评分或 metrics。本节会重新构造 `12_0.8` phase 并用 DS-1.5B 数据训练的模型打分。复制前检查全部源文件、目标文件和可用磁盘空间；目标已存在时停止，避免覆盖已经开始的本次评测。复制成功后直接进入下一步，中断恢复评测时不用重复复制。

**（6）使用GPU 0～31，逐组、逐数据集串行评测**

先打印 49 条完整评测命令，确认模型路径、checkpoint、DeepSeek 提示词参数和输出位置：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage eval --dry-run
```

确认 GPU `0`～`31` 均可用，且所有训练进程已退出，再启动：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage eval
```

如果模型实际放在其他位置，将模型路径加到评测命令中，例如：

```bash
bash internal_time_series/scripts/bash/run_ds_1_5b_12_0_8_experiment.sh --stage eval --model-path /srv/models/DeepSeek-R1-Distill-Qwen-1.5B
```

执行顺序是：先评测 `original` 组的 AIME、MATH、GPQA Diamond、calendar、meeting、logical、causal，再按表中顺序评测下一组。一个数据集成功结束后才启动下一个。每项生成及熵计算配置 TP=1、DP=32，使用 GPU `0`～`31`；小 Transformer 打分沿用 1.4 的 `cuda:0`、scoring_batch_size=128。各项始终启用 `--resume` 或 `--bon_resume`。某项报错后停止后续任务，修复后重跑同一条命令即可继续已有进度。

若只想先验证原始配置，可以在 `train`、`prepare`、`eval` 命令末尾都加 `--configs original`；若只准备和评测一个任务，则在 `check`、`prepare`、`eval` 中都加相同的 `--tasks aime`。默认运行全部七组、七个任务。

每组每个任务的 Best-of-N 结果以其目录下的 `metrics.csv` 为准；GPQA 和 BBH 还会生成 `metrics.json`：

```text
internal_time_series/results/eval/best_of_n_prms/DS-1.5B/{数据集名}_12_0.8/{本次DS-1.5B训练目录名}/metrics.csv
```

新训练目录名以 `DS-1.5B_5000_12_0.8_8192_transformer_...` 开头，与旧 Qwen3-8B 评分模型的目录分开。训练和评测日志保存在 `internal_time_series/results/eval/logs/ds_1_5b_12_0_8/{时间戳与进程号}/`；终端会显示当前命令和对应日志路径。

### 1.5 使用ReProbe UHead进行phase级Best-of-N评测

本节使用 ReProbe 的 UHead 对已有 Qwen3-8B rollout 做 teacher-forcing Forward，为每个 step 计算不确定性分数，再只取 `phase_frontier == 2` 的 step 作为各 phase 的得分，分别使用 `product`、`min`、`mean`、`last` 聚合后进行 `N=1、2、4、8` 的 Best-of-N 评测。AIME 和 MATH 不在本次任务中下载或评测；下面只处理 `calendar`、`causal_judgement`、`gpqa_diamond`、`livecodebench_v6`、`logical_deduction_five_objects`、`meeting` 六个数据集。所有命令都在 `internal_time_series` 仓库的上一级目录运行。

**（1）安装 ReProbe 运行依赖**

完整的 ReProbe 代码已经放在仓库的 `internal_time_series/ReProbe/` 中。进入评测前，先安装该目录的依赖：

```bash
python -m pip install -r internal_time_series/ReProbe/requirements.txt
```

评测命令会从 `internal_time_series/ReProbe` 直接运行本地 `bestofn_optimized` 和 `luh` 模块，不需要另外克隆 ReProbe 官方仓库。

**（2）安装并登录 ModelScope**

如果还没有安装 ModelScope，先运行：

```bash
python -m pip install modelscope
```

登录 ModelScope 以访问数据仓库。不要把可用 token 写入 README 或提交到 Git；运行时把下面的占位符换成自己的 token：

```bash
modelscope login --token "你的ModelScope_token"
```

**（3）下载六个数据集可复用的中间结果**

下面的命令将中间结果下载到当前仓库的 `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/`。其中每个数据集目录内都包含本次 ReProbe 评测读取的 `summary.jsonl` 和 `steps.jsonl`。AIME 和 MATH 已明确排除，不需要下载。

```bash
modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "results/eval/best_of_n_prms/Qwen3-8B/calendar/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/causal_judgement/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/gpqa_diamond/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/logical_deduction_five_objects/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**" "results/eval/best_of_n_prms/Qwen3-8B/meeting/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/**"
```

下载完成后，每个数据集的输入文件位于：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/summary.jsonl
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/steps.jsonl
```

**（4）从 Hugging Face 下载 ReProbe UHead**

如果当前环境还没有 Hugging Face Hub CLI，先安装或更新 `huggingface_hub`：

```bash
python -m pip install -U huggingface_hub
```

然后把 `JingweiNi/ReProbe_Qwen3-8B_DeepSeek_anno` 下载到本机的 `{local_base_path}/models/ReProbe_Qwen3-8B_DeepSeek_anno`。其中 `{local_base_path}` 是本地 `models` 文件夹的上一级路径，例如填写 `/data/prm` 时，模型会保存到 `/data/prm/models/ReProbe_Qwen3-8B_DeepSeek_anno`：

```bash
hf download JingweiNi/ReProbe_Qwen3-8B_DeepSeek_anno --local-dir "{local_base_path}/models/ReProbe_Qwen3-8B_DeepSeek_anno"
```

下载完成后，该目录中应包含 ReProbe UHead 的 `config.yaml` 和 `weights.pth`。运行评测脚本时，需要通过 `UHEAD_PATH` 把这个实际目录传给脚本。

**（5）检查本地路径和 GPU 分配**

评测脚本为：

```text
internal_time_series/scripts/run_reprobe_phase_uhead_bon.sh
```

脚本启动后会先执行 `cd internal_time_series/ReProbe`，所以必须从 `internal_time_series` 的上一级目录运行。运行命令中的 `REPROBE_ROOT` 必须改为当前本机 `internal_time_series/ReProbe` 文件夹的真实绝对路径；脚本由此得到数据根目录，不依赖仓库外部目录名称。还要把 `MODEL_PATH` 改为本机 Qwen3-8B 的实际路径，并将 `UHEAD_PATH` 设为第（4）步使用的 `{local_base_path}/models/ReProbe_Qwen3-8B_DeepSeek_anno` 真实绝对路径。

脚本默认同时使用六张 GPU，每张 GPU 独立运行一个数据集：GPU `0`～`5` 依次对应 `calendar`、`causal_judgement`、`gpqa_diamond`、`livecodebench_v6`、`logical_deduction_five_objects`、`meeting`。每个任务均为 TP=1，六个任务同时启动，主脚本等待全部任务结束。若本机可用编号不同，修改运行命令中的 `GPU_IDS`，并提供恰好六个以空格分隔且互不重复的 GPU 编号。

**（6）并行运行六个数据集的评测**

先修改下面命令中的三个绝对路径，再从仓库上一级目录运行：

```bash
REPROBE_ROOT="/你的绝对路径/internal_time_series/ReProbe" MODEL_PATH="/你的模型路径/Qwen3-8B" UHEAD_PATH="{local_base_path}/models/ReProbe_Qwen3-8B_DeepSeek_anno" GPU_IDS="0 1 2 3 4 5" bash internal_time_series/scripts/run_reprobe_phase_uhead_bon.sh
```

脚本会在占用 GPU 前一次性检查六组 `summary.jsonl`、`steps.jsonl`、基础模型和 UHead 是否存在。每个任务都启用 `--resume`，Forward 特征和 UHead 分数以 rollout 为粒度保存在对应输出目录的 `_reprobe_cache/` 中；中断后重新运行同一条命令即可按 rollout 恢复。

每个数据集的最终结果保存在：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}/ReProbe_Qwen3-8B_DeepSeek_anno_phases/
```

其中包括 `summary.jsonl`、`steps.jsonl`、`phase_scores_checkpoint.jsonl`、`metrics.csv`、`details_1.csv`、`details_2.csv`、`details_4.csv`、`details_8.csv`、`metrics.png` 和 `errors.jsonl`。六个并行任务的终端输出分别保存在：

```text
internal_time_series/results/eval/logs/reprobe_phase_uhead_bon/{数据集名}.log
```

### 1.6 评测三组参数的LiveCodeBench结果

本节在 LiveCodeBench v6 上分别评测 `8_0.8`、`12_0.8`、`12_1.2` 三组 original phase 划分参数。每组都使用 Qwen3-8B 生成的同一批 `N=8` rollout，生成长度和上下文长度上限均为 `40960`，并分别运行训练得到的置信度 Transformer 和六个 PRM baseline。下面所有命令都在 `internal_time_series` 仓库的上一级目录运行。开始前，确保 1.2 中使用的 Qwen3-8B、六个 PRM、Transformer checkpoint 和 LiveCodeBench v6 数据集已经准备好，且脚本中的模型路径与当前服务器一致。

**（1）下载可复用的生成中间结果**

下面只下载 Transformer 目录中的 `.bon_generation.jsonl`。该文件包含 LiveCodeBench 每个样本已经生成的 rollout，三组实验都会复用它，不重新执行完整生成。

```bash
modelscope download --dataset andistance/internal_time_series --local_dir internal_time_series --include "results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/.bon_generation.jsonl"
```

下载完成后的文件位置为：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6/Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1/.bon_generation.jsonl
```

**（2）把生成中间结果复制到三组参数的各个 baseline 目录**

每组参数都先运行 `copy_transformer_output_dir`，把刚下载的 `.bon_generation.jsonl` 复制到该组的 Transformer 目录；然后运行对应的 `copy_prm_output_dir`，再从 Transformer 目录分发到六个 PRM 目录。必须保持下面的先后顺序：

```bash
# 8 segments、entropy threshold 0.8
python internal_time_series/scripts/copy_transformer_output_dir_8_0.8_40960_livecodebench.py
python internal_time_series/scripts/copy_prm_output_dir_8_0.8_40960_livecodebench.py

# 12 segments、entropy threshold 0.8
python internal_time_series/scripts/copy_transformer_output_dir_12_0.8_40960_livecodebench.py
python internal_time_series/scripts/copy_prm_output_dir_12_0.8_40960_livecodebench.py

# 12 segments、entropy threshold 1.2
python internal_time_series/scripts/copy_transformer_output_dir_12_1.2_40960_livecodebench.py
python internal_time_series/scripts/copy_prm_output_dir_12_1.2_40960_livecodebench.py
```

这六个复制脚本只复制 `.bon_generation.jsonl`，不会复制旧的 token entropy、phase 划分、评分或最终指标；这些内容由本次评测按照各自参数重新计算。脚本会在复制前检查源文件和全部目标文件，若目标已经存在则报错并停止，避免覆盖已有实验结果。

复制完成后，三组实验分别位于：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6_8_0.8_40960/
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6_12_0.8_40960/
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/livecodebench_v6_12_1.2_40960/
```

每个目录下均包含一个置信度 Transformer 目录和六个 PRM 目录。

**（3）并行运行三组 LiveCodeBench 评测**

运行前，先打开下面的评测脚本，并把脚本顶部涉及的所有绝对路径检查一遍，修改为当前服务器上的真实本地路径：

```text
internal_time_series/scripts/run_livecodebench_phase_grid_dp_tp.sh
```

需要检查的变量如下：

| 变量 | 必须指向的本地内容 |
| --- | --- |
| `PROJECT_ROOT` | 当前 `internal_time_series` 仓库的绝对路径 |
| `LCB_ROOT` | 当前仓库中的 `LiveCodeBench` 文件夹；默认由 `PROJECT_ROOT` 推导 |
| `PYTHON_BIN` | 运行评测的 Python；如果没有提前激活正确环境，改为该环境中 Python 的绝对路径 |
| `DATASET_PATH` | 本地 `livecodebench_v6.json` 的绝对路径 |
| `GENERATOR_MODEL` | 本地 Qwen3-8B 生成模型目录的绝对路径 |
| `VALUE_ROOT`、`VALUE_CHECKPOINT`、`VALUE_METRICS` | 置信度 Transformer 训练目录、`best_model.pt` 和 `metrics.json` 的绝对路径；默认由 `PROJECT_ROOT` 和 `VALUE_RUN` 推导 |
| `RESULT_ROOT` | 三组 LiveCodeBench 评测结果的本地保存根目录 |
| `QWEN_PRM_MODEL` | 本地 Qwen2.5-Math-PRM-7B 目录的绝对路径 |
| `FOVER_PRM_MODEL` | 本地 Qwen-2.5-7B-FoVer-PRM-2026 目录的绝对路径 |
| `VERSA_PRM_MODEL` | 本地 VersaPRM 目录的绝对路径 |
| `RLHFLOW_DEEPSEEK_MODEL` | 本地 RLHFlow-PRM-Deepseek-8B 目录的绝对路径 |
| `RLHFLOW_MISTRAL_MODEL` | 本地 RLHFlow-PRM-Mistral-8B 目录的绝对路径 |
| `MATH_SHEPHERD_MODEL` | 本地 math-shepherd-mistral-7b-prm 目录的绝对路径 |

如果仓库内目录结构与脚本默认结构一致，修改 `PROJECT_ROOT` 后，`LCB_ROOT`、`DATASET_PATH`、`VALUE_ROOT`、`VALUE_CHECKPOINT`、`VALUE_METRICS` 和 `RESULT_ROOT` 可以继续使用 `${PROJECT_ROOT}` 推导；仍需逐一确认生成模型与六个 PRM 的绝对路径。不要直接保留脚本中的 `/mnt/wangchenglong/...` 示例路径，除非当前服务器上的文件确实位于这些位置。所有路径确认存在后，再启动评测。

确认服务器可以使用 GPU `0`～`17`，然后运行：

```bash
bash internal_time_series/scripts/run_livecodebench_phase_grid_dp_tp.sh
```

脚本一次处理一个 baseline，并为该 baseline 同时启动三组参数。每组使用六张 GPU，组内采用 DP=3、TP=2；三组共使用 18 张 GPU：

| phase 参数 | GPU | 并行方式 |
| --- | --- | --- |
| `8_0.8` | `0,1;2,3;4,5` | DP=3、TP=2 |
| `12_0.8` | `6,7;8,9;10,11` | DP=3、TP=2 |
| `12_1.2` | `12,13;14,15;16,17` | DP=3、TP=2 |

三个参数组合全部完成后，脚本再进入下一个 baseline。评测顺序为置信度 Transformer、Qwen2.5-Math-PRM、FoVer、VersaPRM、RLHFlow-DeepSeek、RLHFlow-Mistral、Math-Shepherd，共执行 21 个任务。所有任务均启用 `--bon_resume` 和 `--continue_existing_with_eval`，会复用上一步复制的 rollout，再重新计算 token entropy、phase 划分、评分和 LiveCodeBench 代码执行结果。

每个任务的 BoN 中间结果和最终指标保存在对应参数与 baseline 目录中，其中包括 `metrics.csv`、`metrics.png` 和各个 `n` 的明细文件。独立运行日志保存在相同目录下的：

```text
run.log
```

若某个任务失败，脚本会继续等待同一批次的其他任务结束并输出失败项；修复后重新运行同一条 Bash 命令即可按 rollout 级断点继续。

### 1.7 在5000条12_0.8训练数据上分析训练方式与信息提取（最新）

本节在 1.4 已完成的 Qwen3-8B、`12_0.8_8192` 数据上，重复 1.3.1 和 1.3.2 的分析：四组训练方式，以及 logit、gprob、entropy 三种信号在不剪枝、剪枝 5%、10%、20% 下的十二组实验，共 **16 个 checkpoint**。“5000 条”实际为 **5040 条**，对应题库第 1～5040 题。训练和评测 Python 均复用已有实现，本节只增加任务启动、数据合并配置和缓存复制脚本。

共同训练配置沿用 **1.4 原始配置**：8 层、`d_model=384`、12 个注意力头、`dim_feedforward=1536`、`max_len=2048`、dropout `0.25`、学习率 `1e-6`、batch size `1`、weight decay `1e-3`，均使用 5 折 GroupKFold、按验证损失选择 checkpoint。训练数据原始生成长度为 `8192`；评测按 1.4 使用 `original` 划分、12 个目标 phase、熵阈值 `0.8`，生成与上下文长度上限均为 `40960`。不改为 1.3 的 adaptive 划分。

#### 1.7.1 路径、数据和GPU准备

服务器已有仓库时，先在仓库上一级目录更新代码，再执行本节命令：

```bash
git -C internal_time_series pull --ff-only origin main
```

本节的 16 份训练 Bash、16 份独立评测 Bash、5 份 forward Bash、合并配置入口和缓存复制脚本均随仓库提供；已有训练、评测实现保持不变。

下面在 Linux 服务器上使用 1.1 的 Python 环境，所有命令从 `internal_time_series` 仓库上一级目录运行。先把本节新增脚本和已有训练、评测代码完整同步到服务器。

**运行前必须修改自己的模型绝对路径和 GPU 配置。** 示例 `/srv/models/Qwen3-8B` 请替换为真实模型目录；默认 `/mnt/wangchenglong/models/Qwen3-8B` 也应检查。服务器可用卡号与示例不同时，按下表设置：

| 阶段 | 可设置变量 | 默认及含义 |
| --- | --- | --- |
| 已有轨迹 forward | `MODEL_PATH`、`FORWARD_GPUS` | 模型绝对路径；默认 `0;1;2;3`，四个单卡 DP worker，TP=1。 |
| 每组训练 | `TRAIN_GPU` | 每条命令使用一张卡；下面列出默认编号，可改成任意空闲物理卡号。 |
| 每组评测 | `MODEL_PATH`、`EVAL_GPUS` | 默认 `0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15`，需 16 个不重复的物理卡号；前五个任务各两卡 DP，其余六个各一卡，TP=1。 |

本节沿用默认 `0～15`，按 1.3.4 的 GPU 统筹与其 16 卡评测错峰；可与 1.3.4 的 GPU `31` 训练、1.8 的 `16～22`、2.1 的 `23～28` 同时运行。例如，`TRAIN_GPU=29 bash ...` 可将单组训练迁到统筹方案空闲的 GPU 29（仍需检查实际进程）；显式指定评测卡时可用 `MODEL_PATH=/实际模型绝对路径 EVAL_GPUS=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 bash ...`。脚本会同步设置父进程可见卡与 Python worker 分组，无需再逐行修改两套 GPU 编号。更换卡数或 DP/TP 策略需另行修改脚本，当前评测列表必须恰好 16 张卡。

原始训练文件必须已准备好：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl
```

1.7.3 的信号提取还需要 1.4 五个原始 shard 中各自的完整回答和已标注步骤文件：

| shard | 样本范围 | 输入目录（每个均需 `summary.jsonl` 与 `steps_labeled.jsonl`） |
| --- | --- | --- |
| `shard0_total40` | 1～1008 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard0_total40/` |
| `shard1_total40` | 1009～2016 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard1_total40/` |
| `shard2_total40` | 2017～3024 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard2_total40/` |
| `shard3_total40` | 3025～4032 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard3_total40/` |
| `shard4_total40` | 4033～5040 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/shard4_total40/` |

本节训练 Bash 只在当前进程中设置损失常量，再调用原训练模块。**不要修改共享训练文件中的常量**，也无需来回切换文件内容。进程内的设置会被原训练流程记录到 `metrics.json`，不会改变 1.3.3 的纯 BCE 默认配置；目录名本身也不控制实际损失。

#### 1.7.2 不同训练方式的四组实验

四组都直接使用原始 `steps_labeled_1-5040.jsonl` 的步骤概率信号，实验含义与 1.3.1 对应：

| 组标识 | 任务与损失 | 默认训练 GPU |
| --- | --- | ---: |
| `binary_head` | 双 logit 分类头，softmax 正类概率，BCE 0.8＋ranking 0.2。 | 0 |
| `scalar_head` | 标量分类头，sigmoid 正类概率，BCE 0.8＋ranking 0.2。 | 1 |
| `a0.5_p0.5` | 回归，绝对值 MSE 0.5＋ranking 0.5。 | 2 |
| `a0.2_p0.8` | 回归，绝对值 MSE 0.2＋ranking 0.8。 | 3 |

二分类仍将 Monte Carlo 正确率为零的位置映射为 `0`、非零位置映射为 `1`，回归保留原软标签。BCE 使用原始 logits，分类 ranking 使用硬标签不同的 phase 对；任务定义与 1.3.1 保持一致。

**（1）分别训练四组模型**

可以在不同终端用空闲且互不重叠的 GPU 同时运行，也可以逐条执行：

```bash
# 双 logit 二分类头，默认 GPU 0。
bash internal_time_series/scripts/bash/train_5000_12_0.8_binary_head.sh

# 标量头二分类，默认 GPU 1。
bash internal_time_series/scripts/bash/train_5000_12_0.8_scalar_head.sh

# 回归损失 0.5/0.5，默认 GPU 2。
bash internal_time_series/scripts/bash/train_5000_12_0.8_a0.5_p0.5.sh

# 回归损失 0.2/0.8，默认 GPU 3。
bash internal_time_series/scripts/bash/train_5000_12_0.8_a0.2_p0.8.sh

```

每条 Bash 都调用对应的原训练 Python，结果分别保存在 `results/train/phase_predict/12_0.8_8192/Qwen3-8B/` 下的新实验目录。目录统一包含 `Qwen3-8B_5000_12_0.8_8192_transformer_` 前缀、任务/信号标识和本节共同超参数，与 1.4 旧模型及 1.3 的 6000 条模型区分。评测 Bash 已绑定各自目录中的 `best_model.pt`、`metrics.json`，包括对应的模型配置与归一化参数。

**（2）复制本节所有实验可复用的中间结果**

先按 1.2.1 第（4）步准备 11 个数据集 `{数据集名}_12_0.8` 下的旧缓存源目录：

```text
Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1
```

第一次可一次性为本节全部 16 组模型创建缓存目标目录，包括还未训练的信息提取组：

```bash
python internal_time_series/scripts/copy_prm_output_dir_12_0.8_8192_analysis.py
```

该脚本只复制生成缓存（含 token 置信度）和 token 熵缓存，自动识别三种布局，保留相对路径；不复制旧 prepared、模型评分或最终指标。全部 16 组共 **176 个目标目录、352 个文件**。先检查全部源和目标，再开始复制；源文件缺失或指定目标文件已存在时会停止，不覆盖旧结果。

若已给部分组复制过，使用 `--experiment` 只补指定的一组，每组 11 个目录、22 个文件，例如：

```bash
python internal_time_series/scripts/copy_prm_output_dir_12_0.8_8192_analysis.py --experiment scalar_head
```

可选组标识为本节两张表中的 16 个标识，默认 `all`。复制成功后，后续恢复评测时无需再次复制。

**（3）依次评测四组 checkpoint**

等使用评测卡的训练或 forward 结束、对应模型均已训练好后，再按下面顺序逐条执行。**每份 Bash 使用相同的 16 张卡，必须等上一份成功结束后再运行下一份；不要与仍占用这些卡的训练、forward 或其他评测同时运行。** 每份内部并发评测 11 个数据集。

以下示例均应先修改自己的模型绝对路径；若示例 GPU 不适用，同时设置 `EVAL_GPUS`：

```bash
# 双 logit 二分类头。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_binary_head.sh

# 标量头二分类。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_scalar_head.sh

# 回归损失 0.5/0.5。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_a0.5_p0.5.sh

# 回归损失 0.2/0.8。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_a0.2_p0.8.sh

```

四组复用原来的概率信号评测入口。双 logit 分类头通过已有的 checkpoint 加载逻辑转换为正类概率，标量头通过 sigmoid 输出正类概率；不修改评测模型实现。

#### 1.7.3 信息提取信号与token剪枝的十二组实验

本节复用 1.4 已生成的原始回答、`original 12/0.8` phase 和 Monte Carlo 标签，先从同一批回答提取信号，再合并和训练。不要使用 1.3.2 已有的 6048 条 adaptive 数据。

**（1）对五个 shard 做 forward 提取**

下面每条命令读取对应 shard 的 `summary.jsonl` 和 `steps_labeled.jsonl`，调用原来的 `7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py`。不会重新采样回答、重新划分 phase 或重做标签，只计算步骤信号和按低注意力 token 剪枝后的信号。所有模型路径与 GPU 示例都要按自己的服务器修改：

```bash
# 第 1～1008 题；上一条完成后再运行下一条。
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard0.sh

# 第 1009～2016 题；上一条完成后再运行下一条。
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard1.sh

# 第 2017～3024 题；上一条完成后再运行下一条。
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard2.sh

# 第 3025～4032 题；上一条完成后再运行下一条。
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard3.sh

# 第 4033～5040 题；上一条完成后再运行下一条。
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard4.sh

```

每个 shard 含 1008 条。结果保存在 `data/train/deepscaler_phases_12_0.8_8192_multi_signal/Qwen3-8B/{shard}/`；每份有 logit、prob、entropy 与各自 5%、10%、20% 剪枝版本，共 12 个步骤文件，另存 token 明细。`logit` 是步骤平均 log 概率，`prob` 是几何平均概率，`entropy` 是平均预测熵；剪枝后重新计算信号，保留原步骤文本、phase 与标签。

若某一 shard 的 forward 中断，在同一条 Bash 后加 `--resume` 即可恢复，例如：

```bash
MODEL_PATH=/srv/models/Qwen3-8B FORWARD_GPUS="0;1;2;3" bash internal_time_series/scripts/bash/forward_5000_12_0.8_shard0.sh --resume
```

**（2）合并为十二份各5040条的数据**

五份 forward 全部完成后，运行新增的合并配置入口：

```bash
python internal_time_series/build_data/5_merge_qwen3_8b_12_0.8_8192_multi_signal_steps.py
```

它复用已有合并实现，只配置本节的五个 shard、每份 1008 条和输出范围 `1-5040`，不改变原合并代码。先检查 60 个输入步骤文件的存在性、JSON 和条数，再合并。输出位于：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192_multi_signal/Qwen3-8B/steps_labeled_1-5040_{组标识}.jsonl
```

其中原 `prob` 文件在合并输出中命名为 `gprob`。共有下面十二种组标识，每份 5040 条：

| 组标识 | 信号 | 低注意力 token 剪枝比例 | 默认训练 GPU |
| --- | --- | ---: | ---: |
| `logit` | logit | 0% | 4 |
| `gprob` | gprob | 0% | 5 |
| `entropy` | entropy | 0% | 6 |
| `logit_pruned_5pct` | logit | 5% | 7 |
| `gprob_pruned_5pct` | gprob | 5% | 8 |
| `entropy_pruned_5pct` | entropy | 5% | 9 |
| `logit_pruned_10pct` | logit | 10% | 10 |
| `gprob_pruned_10pct` | gprob | 10% | 11 |
| `entropy_pruned_10pct` | entropy | 10% | 12 |
| `logit_pruned_20pct` | logit | 20% | 13 |
| `gprob_pruned_20pct` | gprob | 20% | 14 |
| `entropy_pruned_20pct` | entropy | 20% | 15 |

**（3）分别训练十二组回归模型**

这些实验对应 1.3.2 的信息提取分析，仍是软标签回归任务，损失均为 `MSE 0.8＋ranking 0.2`，不是二分类任务。每份 Bash 在自己的进程中指定权重并调用原回归训练模块，超参数全部沿用本节 1.4 原始配置。等 forward 释放 GPU 后运行，可按实际空闲卡设置 `TRAIN_GPU`，不同终端使用不同 GPU 时可同时训练：

```bash
# logit，剪枝 0%，默认 GPU 4。
bash internal_time_series/scripts/bash/train_5000_12_0.8_logit.sh

# gprob，剪枝 0%，默认 GPU 5。
bash internal_time_series/scripts/bash/train_5000_12_0.8_gprob.sh

# entropy，剪枝 0%，默认 GPU 6。
bash internal_time_series/scripts/bash/train_5000_12_0.8_entropy.sh

# logit，剪枝 5%，默认 GPU 7。
bash internal_time_series/scripts/bash/train_5000_12_0.8_logit_pruned_5pct.sh

# gprob，剪枝 5%，默认 GPU 8。
bash internal_time_series/scripts/bash/train_5000_12_0.8_gprob_pruned_5pct.sh

# entropy，剪枝 5%，默认 GPU 9。
bash internal_time_series/scripts/bash/train_5000_12_0.8_entropy_pruned_5pct.sh

# logit，剪枝 10%，默认 GPU 10。
bash internal_time_series/scripts/bash/train_5000_12_0.8_logit_pruned_10pct.sh

# gprob，剪枝 10%，默认 GPU 11。
bash internal_time_series/scripts/bash/train_5000_12_0.8_gprob_pruned_10pct.sh

# entropy，剪枝 10%，默认 GPU 12。
bash internal_time_series/scripts/bash/train_5000_12_0.8_entropy_pruned_10pct.sh

# logit，剪枝 20%，默认 GPU 13。
bash internal_time_series/scripts/bash/train_5000_12_0.8_logit_pruned_20pct.sh

# gprob，剪枝 20%，默认 GPU 14。
bash internal_time_series/scripts/bash/train_5000_12_0.8_gprob_pruned_20pct.sh

# entropy，剪枝 20%，默认 GPU 15。
bash internal_time_series/scripts/bash/train_5000_12_0.8_entropy_pruned_20pct.sh

```

每组使用其对应的信号文件，并输出各自独立的训练目录、checkpoint 和训练指标。分类实验使用的是 1.7.2 的两组专用 Bash，请勿把这十二组回归误当成二分类。

**（4）确认缓存后，依次评测十二组模型**

若已在 1.7.2 一次复制全部 16 组缓存，本步直接运行评测。若只复制过部分组，按缺少的组标识单独复制，例如：

```bash
python internal_time_series/scripts/copy_prm_output_dir_12_0.8_8192_analysis.py --experiment entropy_pruned_10pct
```

先修改模型绝对路径和 GPU 配置，再等所有相关训练及 forward 完成，按顺序逐条测试：

```bash
# logit，剪枝 0%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_logit.sh

# gprob，剪枝 0%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_gprob.sh

# entropy，剪枝 0%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_entropy.sh

# logit，剪枝 5%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_logit_pruned_5pct.sh

# gprob，剪枝 5%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_gprob_pruned_5pct.sh

# entropy，剪枝 5%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_entropy_pruned_5pct.sh

# logit，剪枝 10%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_logit_pruned_10pct.sh

# gprob，剪枝 10%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_gprob_pruned_10pct.sh

# entropy，剪枝 10%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_entropy_pruned_10pct.sh

# logit，剪枝 20%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_logit_pruned_20pct.sh

# gprob，剪枝 20%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_gprob_pruned_20pct.sh

# entropy，剪枝 20%。
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_entropy_pruned_20pct.sh

```

这十二份使用已有多信号评测入口：AIME/MATH 的独立入口、GPQA、BBH 和 NaturalPlan 适配器均复用原代码。每份均指定对应 `transformer_signal` 和 `transformer_useless_token_percent`；gprob 对应 CLI 信号 `prob`，剪枝比例与训练数据保持一致。长度统一为 `40960`，phase 使用 `original 12/0.8`；不继承 1.3.2 模板中的 adaptive 划分或 16384 长度。

#### 1.7.4 结果、恢复与检查

16 组评测的输出统一为：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/{本节对应模型目录}/
```

每份 Bash 已开启 `--resume` / `--bon_resume`，复用已有候选缓存，重新计算对应信号、剪枝和模型评分，比较 `N=1、2、4、8`。指标文件以各入口实际生成文件为准：独立入口通常输出 `metrics.csv` 或带信号、剪枝后缀的 `metrics_*.csv`；其他数据集还可能生成 `metrics.json`。各组使用独立目录，不会把不同 checkpoint 的旧评分当成本次结果。

日志位于 `internal_time_series/results/eval/logs/{Bash文件名去掉.sh}/{时间戳与进程号}/{数据集名}.log`。某任务失败时，查看对应日志，修复路径、GPU 或环境后重跑同一 Bash；已完成缓存可继续使用。恢复原任务时保持输入、模型、信号、剪枝比例、phase、输出目录一致。新实验或更换上述设置时使用独立目录。

运行前再核对：训练数据为 5040 条 `12_0.8_8192`，checkpoint 与训练 `metrics.json` 来自同一组；评测使用对应任务/信号/剪枝配置，模型绝对路径和物理 GPU 号已改为本机实际值，且与其他任务不冲突。

#### 1.7.5 后补实验：标量头纯BCE与回归纯MSE，在已运行的3.3之间利用空闲GPU

本节在1.7.2的基础上再补两组实验，检查去掉ranking训练项以后，模型预测和选择答案的效果怎样变化。两组都保留完整的四维输入：当前置信度、局部标准差、局部斜率和归一化结束位置；这里不删除输入维度。

| 组标识 | 训练目标与损失 | 对照 |
| --- | --- | --- |
| `scalar_pure_bce` | 标量分类头输出一个logit，使用纯BCE；BCE权重1，ranking权重0。Monte Carlo正确率为0的标签转为0，非零标签转为1。 | 1.7.2的 `scalar_head`，BCE 0.8＋ranking 0.2。 |
| `regress_pure_mse` | sigmoid输出连续正确率，使用纯绝对值MSE；MSE权重1，ranking及其余混合损失项权重0，保留原Monte Carlo软标签。 | 1.4.2第一组原始回归模型，MSE 0.8＋ranking 0.2。 |

例如，同一个phase的Monte Carlo标签为0.25，在第一组中作为正类1训练，在第二组中仍以0.25作为回归目标。两组任务的标签含义不同，BCE训练损失和MSE训练损失不能直接比较高低；最终分别与各自对照比较同一批候选上的Best-of-N正确率。

**3.3已经在运行时，只另开一个终端启动本节，不重新启动3.3，也不用先停止3.3。** 本节只提交纯BCE和纯MSE两组模型，共10个fold和22项数据集评测；通过实时GPU状态寻找空闲卡，和已经运行的3.3同时推进。训练每折一张卡，优先从GPU 20往后排；评测使用当时能够领取的卡，保持原TP，并在本节内一次只跑一个数据集。

例如，3.3当前占用GPU 0～19，而20～31空闲，两组新模型的fold可以先用20～29。随后某折完成就释放自己的卡，其他等待任务重新检查空闲状态；不会因为整机还有忙卡，就要求本节一起等待。

**（1）已有数据、模型与中间结果**

在1.1的Linux服务器与Python环境中运行，所有命令仍从 `internal_time_series` 仓库上一级目录执行。完整同步新增代码及已有共享代码。训练数据和评测回答已经生成，本节不重新生成回答、不重做Monte Carlo标注、不重新forward提取概率或熵。

| 项目 | 默认位置与用途 |
| --- | --- |
| 已有5040条训练轨迹 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl`。两组均直接读取原始步骤概率信号。 |
| 共同问题划分 | 1.4.2原始模型目录的 `split_manifest.json`，复用其独立测试集与五折问题分组；不重新随机分组。 |
| 主实验目录 | `internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/`，需有根checkpoint、指标和划分清单，本节从这里核对主实验设置。 |
| Qwen3-8B与tokenizer | `/mnt/wangchenglong/models/Qwen3-8B`，可通过 `MODEL_PATH` 或 `--model_path` 修改；评测使用同一份tokenizer恢复原有步骤。 |
| 已有评测缓存 | `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/{缓存源目录}/`，优先读取1.4原始模型目录的缓存，也支持1.7.2所用的旧缓存目录。 |

旧缓存目录名仍是：

```text
Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1
```

本节评测沿用1.7.2的全部11个任务，所需缓存如下。每题必须已有8份候选，候选编号、题目、标准答案、token概率和熵须匹配。

| 任务 | 源目录中需要的文件 |
| --- | --- |
| `aime`、`math` | `.generation_tmp.jsonl`、`.token_entropies.jsonl`。 |
| `calendar`、`meeting`、`trip` | `.staging/.bon_generation.jsonl`、`.bon_token_entropies.jsonl`。 |
| `gpqa_diamond`及五个BBH任务：`logical_deduction_five_objects`、`causal_judgement`、`tracking_shuffled_objects_five_objects`、`web_of_lies`、`temporal_sequences` | `.bon_generation.jsonl`、`.bon_token_entropies.jsonl`。 |

只复制候选和熵，不复制旧模型评分、prepared或指标。两组共22个目标目录、44个缓存文件。新增runtime禁止补生成和大模型熵forward；缓存缺失时停止，已有本次缓存则在核对来源后继续使用。1.7.2的旧复制脚本仍只管理原来的16组，本节由新入口负责准备缓存，无需修改旧复制配置。

**（2）新增代码与保留的训练设置**

| 代码 | 用途与依赖 |
| --- | --- |
| `scripts/1_train_transformer_scalar_pure_bce.py` | 基于1.7.2的scalar训练实现，固定BCE=1、ranking=0，将原五折循环提取为独立fold函数以便分卡；保留硬标签、模型、优化器和评价定义。 |
| `scripts/1_train_transformer_regress_pure_mse.py` | 基于原回归 `dpfold` 实现，固定绝对值MSE=1，其余损失项为0。 |
| `scripts/gpu_training_dispatch.py` | CPU协调进程准备原数据与划分，将本节每个fold交给一张GPU上的进程，按原fold顺序汇总，再在一张卡上执行原最终重训、测试和特征重要性分析。不会启动3.3训练。 |
| `scripts/gpu_task_pool.py` | 通过 `nvidia-smi` 查询实时状态，占卡文件防止本节的任务重复领卡；运行期间发现同卡外部进程时，停止自己的任务、释放卡并重新排队。记录领取、等待、退让和释放事件。 |
| `scripts/run_loss_only_with_ablation4.py` | 只运行1.7.5，负责缓存准备、动态分卡与结果汇总；文件名沿用旧名称，只导入3.3的参数与缓存检查函数，不启动其流程。 |
| `scripts/3_best_of_n_pure_loss.py`、`scripts/transformer_bon/cache_only_runtime.py` | 四维模型的数学评测入口和禁止重新生成的runtime。GPQA、BBH、NaturalPlan继续使用原评测入口，通过legacy路径选择此runtime。 |

训练命令以1.7.2已有的 `train_5000_12_0.8_scalar_head.sh`、`train_5000_12_0.8_a0.5_p0.5.sh` 为模板；评测以 `test_5000_12_0.8_40960_scalar_head.sh` 的11个任务命令为模板。因此，这三份原Bash、`scripts/3_best_of_n_via_phases_scores_qwen.py`、通用预算runtime、`scripts/transformer_bon/`、GPQA、BBH和NaturalPlan均需完整同步，不能只复制新增Bash。

本节与3.3的完整源码和本地依赖清单见 `scripts/pure_loss_required_files.json`，包含新增入口、原模板、共享模块与验证代码；训练数据、候选缓存和模型权重不放进源码清单。

两组共同使用causal注意力、8层、12个头、内部维度384、前馈层1536、`max_len=2048`、dropout 0.25、学习率 `1e-6`、batch size 1和weight decay `1e-3`，五折按验证损失选轮数，再按原规则取最佳轮数中位数进行最终重训。其余默认值沿用对应原入口：scalar最多300轮，回归最多200轮，两者patience均为30。这里保留了1.7.2对应实现的默认轮数上限，没有为加速而增大batch size或改变损失。

**（3）先查看计划，再检查已有文件**

以下命令只打印本节两组模型的10个fold与22项评测，不启动GPU任务：

```bash
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --dry_run
```

计划中的评测GPU参数使用占位符，表示真实物理卡号与内部相对编号要等该数据集启动时才能确定。

检查训练数据、主实验划分，以及本节11个任务的已有候选和熵缓存：

```bash
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --stage preflight
```

路径变化可传 `--input_file`、`--reference_train_dir`、`--cache_root`、`--source_folder`、`--train_root`、`--eval_root`。后续各阶段保持相同覆盖参数。本节不准备、重训、评测或汇总3.3的输出。

**（4）保留正在运行的3.3，单独启动本节**

数据齐备后，保留3.3原终端，在另一个终端运行：

```bash
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh
```

| 本节操作 | GPU使用方式 | 卡不够时 |
| --- | --- | --- |
| 纯BCE的fold 1～5 | 分别优先20、21、22、23、24，每折一张卡。 | 先找20～31中其他空闲卡，再找允许卡池中其余空闲卡；能启动几折就先启动几折，其余等待。 |
| 纯MSE的fold 1～5 | 分别优先25、26、27、28、29，每折一张卡。 | 同上。 |
| 每组最终重训、测试与特征重要性 | 五折完成后重新申请一张空闲卡，优先20～31。 | 没有空闲卡就等待。 |
| 单项数据集评测 | 默认在0～31中领取当前空闲卡，最多32张；本节一次一项数据集。 | 使用较少的完整TP组；连一个原TP组都凑不齐时等待。 |
| 3.3 | 继续由已经运行的原进程控制。 | 本节不会向3.3发送停止、重启或重新分卡命令。 |

表中是优先顺序，实际卡号以 `[GPU START]` 日志为准。某折结束就释放自己的卡，不必等同组其他fold；某组完成最终训练后即可排队评测，同时另一组继续训练。

默认每5秒重新查询GPU，只有没有计算进程、显存占用不超过1024MiB且利用率不超过5%的卡才可领取。已有进程即使暂时显示0%利用率，也不会当作空闲卡。查询失败时停止本节任务，不按“全部空闲”继续。占卡目录默认是 `internal_time_series/results/gpu_scheduler/shared_1_7_5_3_3/`；沿用这个目录名是为了兼容已有本节记录，不要求已经运行的3.3参与新协议。

**领取后仍持续监测。** 如果3.3后来进入固定分卡评测，在本节已使用的卡上启动了外部进程，本节记录 `[GPU YIELD]`，只终止发生冲突的本节子任务，释放其卡后重新等待。外部PID仅用于识别，不会被发送终止信号。已完成fold保留；回归从已有epoch检查点恢复，scalar未完成fold或最终重训从该阶段开头重跑；评测沿用原resume逻辑重试当前数据集。因此这里的退让是停止后恢复，不是把GPU进程挂起后原地继续。

正在运行的3.3旧脚本不会读取本节占卡文件，仍可能在两次检查之间启动任务。轮询只能在发现后退让，**不能保证其启动瞬间完全没有显存竞争或OOM**；不能把本方案当作服务器统一资源调度器。如果要严格避免这种启动竞争，允许卡池应只填写3.3后续也不会使用的卡，或在其固定评测阶段等待；不要通过本节脚本停止3.3来解决。

若服务器少于32张卡，或只有部分卡允许使用，修改 `run_1_7_5_pure_losses.sh` 开头的 `AVAILABLE_GPUS`，或直接在命令前设置。例如，只允许使用20、22、25、30号卡，并限制单项评测最多四卡：

```bash
AVAILABLE_GPUS=20,22,25,30 EVAL_MAX_GPUS=4 bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh
```

`EVAL_MAX_GPUS`是上限，不是必须凑齐的数量。假设某项评测开始时只有23和27空闲，就用两卡；只有一张空闲时，当前TP=1也可以先跑。父进程的可见卡号、worker物理分组和评分模型内部相对编号同步改写，无需逐行修改Python参数。可以用 `POLL_SECONDS=2` 缩短监测间隔，但仍无法消除上述启动竞争。

旧名称 `run_1_7_5_and_3_3_dynamic.sh` 仅保留为兼容别名，现在也只启动1.7.5；`--sections both` 和 `--sections ablation4` 会直接报错，避免误启动3.3。推荐统一使用上面的 `run_1_7_5_pure_losses.sh`。

**（5）评测保持TP，本节一次只跑一个数据集**

本节沿用1.7.2全部11个任务，两组共22项评测；两组共用本节评测锁，一项数据集完成后再为下一项重新检查空闲卡。已经运行的3.3评测不受这个锁控制，可以同时存在；本节通过空闲检查和冲突退让与其共存。

当前各任务TP均为1，与原命令相同；可用卡数量改变只改变同时处理不同样本的份数，即DP。未来模板要求更大TP时，只有完整TP组才能启动，不会自动降低TP。任务启动后不为了使用新空出来的卡而中断扩卡；这些卡可先用于等待的训练fold，或留给下一项评测。只有检测到同卡外部进程时，才按上一段规则主动退让。

评测仍使用 `original`、12个目标phase、熵阈值0.8、长度上限40960、每题8份候选，比较 `N=1、2、4、8` 和 `product、min、mean、last`。不重新生成回答或计算熵，也不把旧模型分数当作新结果；各组复用原始候选与熵并重新评分。

也可以分阶段或分别运行：

```bash
# 两组训练，每折一张卡，优先从GPU 20往后排。
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --stage train

# 准备两组共44个已有缓存副本。
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --stage prepare

# 两组评测，逐个数据集重新检查空闲GPU。
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --stage eval

# 只训练或评测其中一组。
bash internal_time_series/scripts/bash/train_5000_12_0.8_scalar_pure_bce.sh
bash internal_time_series/scripts/bash/train_5000_12_0.8_regress_pure_mse.sh
bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_scalar_pure_bce.sh
bash internal_time_series/scripts/bash/test_5000_12_0.8_40960_regress_pure_mse.sh
```

**（6）结果、日志与中断恢复**

两组训练分别保存在：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_scalar_pure_bce/
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_regress_pure_mse/
```

保留原checkpoint、指标、预测CSV、曲线和特征重要性文件，并在 `metrics.json` 中记录纯损失权重。每折额外保存 `scheduled_fold_result.pt`，用于下次启动时核对数据、代码和参数并复用已完成fold；`scheduled_payload.pt`是交给worker的临时数据，成功完成后删除。

评测结果保存在 `internal_time_series/results/eval/loss_only_1_7_5/Qwen3-8B/{数据集名}_12_0.8/{两组目录名}/`，继续保留各任务原生 `metrics.csv`、`metrics.json` 等产物。3.3继续使用它原来的训练和评测输出目录。

单独汇总新增两组：

```bash
bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh --stage report
```

`pure_loss_comparison/best_of_n.csv`保存两组11任务、四个N值和四种合分方式，共352行原始正确率；`accuracy_comparison.csv`分别与scalar_head和主实验回归对照比较，核对相同候选后计算“纯损失组减对照组”的百分点差；`status.json`列出缺失结果，不补成0。对照结果缺失时仍保存已有新结果，但完整比较返回错误。

本节日志位于 `internal_time_series/results/eval/logs/loss_only_1_7_5/{时间戳与进程号}/{组标识}/`，其中 `coordinator.log`记录训练分卡与最终重训，`{数据集名}.log`记录单项评测；每折详细训练输出在对应fold目录的 `scheduled_train.log`。本节占卡记录在 `pool_dir` 的 `gpu_*.json`，不要在任务仍运行时手动删除这些文件。

即使当前所有任务都在计算、暂时没有新任务申请卡，本节入口也会每隔 `POLL_SECONDS` 刷新 `pool_dir/monitor_status.json`，记录允许卡池中的显存、利用率和计算进程。可另开终端用 `watch -n 5 nvidia-smi` 查看整机状态；这只是观察，不需要手动中断任务来扩卡。

中断后重跑相同命令即可。完整组先核对设置后跳过训练；已完成fold直接复用。本节回归继续使用原dpfold的epoch恢复；scalar沿用原训练函数，未完成fold会从该fold开头重训，最终重训中断也会重跑，不承诺scalar的epoch级恢复。评测继续使用原resume逻辑，保留已完成候选分数。修改数据、代码或训练参数后应使用新输出目录，不绕过缓存身份检查。

本节本地验证检查纯损失公式和梯度、scalar每折提取前后的数值一致性、本节占卡互斥、卡不足时排队、TP保留、只启动两组模型，以及外部进程冲突时只停止本节子任务并重新排队。模拟GPU状态与小样本CPU测试不能证明目标服务器的实际利用率、显存或耗时；正式10折训练和22项评测需以服务器日志为准。

**（7）从GitHub更新，并检查代码是否齐全、版本是否匹配**

在修改GPU配置前，先在仓库上一级目录运行：

```bash
git -C internal_time_series pull --ff-only origin main
python internal_time_series/scripts/verify_pure_loss_sources.py
```

核对脚本按 `scripts/pure_loss_required_files.json` 逐项检查新增训练、动态调度、评测入口、六份Bash、原模板以及共享Python是否存在，并核对文件内容版本，不加载模型或训练库。缺文件或版本不匹配时返回错误；不要只更新Bash后直接运行。该清单同时覆盖本节与3.3共用的代码，`ablation/ablation_4/`的完整源码也一并保留。

如果已经按3.3或本节说明主动修改了Bash中的可用GPU列表，内容版本检查会报告这些本地修改。此时可用 `python internal_time_series/scripts/verify_pure_loss_sources.py --paths_only` 只检查文件是否齐全，再核对自己的改动；这不替代对其他源码版本的检查。训练数据、评测候选、熵缓存、checkpoint和自动生成的 `.pyc` 不属于本次源码上传。

### 1.8 复用1.4的12_0.8中间结果进行ReProbe phase级Best-of-N评测（最新）

本节沿用 1.5 的 ReProbe UHead 评测实现，读取 1.4 已经评测完成的 Qwen3-8B 回答及 `original 12/0.8` phase 边界。只处理 **aime、math、gpqa_diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement** 七个数据集。所有命令从 `internal_time_series` 仓库的上一级目录运行，模型推理在 Linux GPU 服务器上进行。

ReProbe 不需要本项目训练出的 Transformer checkpoint，只需要同一 Qwen3-8B 基础模型、ReProbe UHead 和已有 rollout。1.4 的七组 Transformer 复用同一批候选回答，本节每个数据集做一次 ReProbe 评测即可。输入默认选择 1.4 原始配置（384 维、12 头、dropout=0.25、lr=1e-6、batch=1）的结果目录。

已有服务器仓库时，先更新本节的启动、只读检查脚本以及 ReProbe 本地依赖：

```bash
git -C internal_time_series pull --ff-only origin main
```

**（1）确认1.4已完成的输入文件**

七个数据集的输入位于：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/summary.jsonl
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/steps.jsonl
```

每个数据集都需要这两个最终文件，共 14 个文件。`summary.jsonl` 提供已有完整回答和正确性，`steps.jsonl` 提供步骤文本、位置与 `phase_frontier`。本节直接读取这些文件，不需要另做缓存复制，不需要重新生成候选回答，也不重新判题或训练模型。

**phase 参数来自已有输入，而不是通过 ReProbe 命令重新设置。** 本次输入必须来自 1.4 的 `original`、12 个目标 phase、熵阈值 `0.8`、生成及上下文上限 `40960` 的评测。复用的 ReProbe 入口没有 `--num_segments` 或 `--entropy_threshold` 参数；不要把它们加到命令中，也不要混入 adaptive 目录的 steps。

如果服务器将结果存放在其他绝对路径，可设置 `RESULTS_ROOT` 为实际的 `best_of_n_prms/Qwen3-8B` 根目录。若改用 1.4 其他配置的已完成结果，可设置 `SOURCE_RESULT_DIR` 为该模型的文件夹名；确认七个数据集都具有同名目录，且 rollout 和 phase 配置一致。只需要目录名，不是完整路径。

**（2）准备ReProbe依赖和UHead**

已按 1.5 安装依赖并下载 UHead 的服务器可以直接复用。否则先运行：

```bash
python -m pip install -r internal_time_series/ReProbe/requirements.txt
python -m pip install -U huggingface_hub
hf download JingweiNi/ReProbe_Qwen3-8B_DeepSeek_anno --local-dir "/你的模型绝对路径/ReProbe_Qwen3-8B_DeepSeek_anno"
```

将下载命令中的绝对路径换成自己的目录。下载后，UHead 目录应包含 `config.yaml` 和 `weights.pth`，基础模型目录应为 1.4 生成 rollout 时使用的 Qwen3-8B。评测直接调用仓库内已有的 `bestofn_optimized.run_phase_uhead_bon`、Forward、评分和 Best-of-N 实现，本节没有修改这些评测代码。

**（3）修改自己的绝对路径与GPU配置**

本节新增启动脚本和只读输入检查脚本：

```text
internal_time_series/scripts/run_reprobe_phase_uhead_bon_12_0.8.sh
internal_time_series/scripts/check_reprobe_12_0.8_inputs.py
```

运行前必须设置下列三个真实绝对路径，并按服务器实际空闲 GPU 修改 `GPU_IDS`：

| 变量 | 含义 |
| --- | --- |
| `REPROBE_ROOT` | 当前仓库内 `internal_time_series/ReProbe` 的真实绝对路径。必须与正在运行的脚本属于同一个仓库。 |
| `MODEL_PATH` | 本机 Qwen3-8B 模型目录的绝对路径。 |
| `UHEAD_PATH` | 第（2）步下载的 ReProbe UHead 目录绝对路径，包含 `config.yaml`、`weights.pth`。 |
| `GPU_IDS` | 恰好七个以空格分隔、不重复的物理 GPU 编号。默认 `16 17 18 19 20 21 22`。 |
| `RESULTS_ROOT` | 可选，已有结果根目录的真实绝对路径；默认使用当前仓库的 `results/eval/best_of_n_prms/Qwen3-8B`。 |
| `SOURCE_RESULT_DIR` | 可选，读取哪个 1.4 模型子目录，默认是第（1）步的原始配置文件夹名。 |
| `PYTHON_BIN` | 可选，默认 `python`；也可设为已安装依赖的 Conda 环境 Python 绝对路径。 |

默认每张卡独立运行一个数据集，七个任务并行，均为 TP=1：

| GPU_IDS中的位置 | 默认GPU | 数据集 |
| --- | ---: | --- |
| 第 1 个 | 16 | `aime` |
| 第 2 个 | 17 | `math` |
| 第 3 个 | 18 | `gpqa_diamond` |
| 第 4 个 | 19 | `calendar` |
| 第 5 个 | 20 | `meeting` |
| 第 6 个 | 21 | `logical_deduction_five_objects` |
| 第 7 个 | 22 | `causal_judgement` |

主脚本用 `CUDA_VISIBLE_DEVICES` 为每个任务指定物理 GPU，所以传给 ReProbe Python 的 `--gpus 0` 是任务内可见设备编号。只需统一修改 `GPU_IDS`，不要把内部的 `--gpus 0` 改成外部物理编号。本节已迁到物理 GPU `16～22`，与 1.3.4、1.7、2.1 的上述统筹配置不重叠。评测前先确认这七张卡已释放；若与 1.4、1.7 或其他实验使用同一批 GPU，应等前一任务结束后再启动。

**（4）先检查输入，再并行评测七个数据集**

先将下列路径占位符改为自己的真实路径，运行只读检查：

```bash
REPROBE_ROOT="/你的绝对路径/internal_time_series/ReProbe" MODEL_PATH="/你的模型路径/Qwen3-8B" UHEAD_PATH="/你的模型路径/ReProbe_Qwen3-8B_DeepSeek_anno" GPU_IDS="16 17 18 19 20 21 22" CHECK_ONLY=1 bash internal_time_series/scripts/run_reprobe_phase_uhead_bon_12_0.8.sh
```

脚本会检查基础模型、UHead、GPU 列表和全部 14 个输入文件，并复用原来的 rollout 解析逻辑检查候选键、步骤对应关系、文本和 `phase_frontier == 2`。检查本身不加载模型或启动 GPU 作业。JSON、候选键或某个数据集完全缺少有效输入时会停止；少量无效 rollout 会显示数量，并由原评测代码记录到输出错误文件。检查结构通过不等于重新验证了 phase 划分参数，仍需确认输入确实来自 1.4。

检查通过后，使用相同路径和 GPU 配置，去掉 `CHECK_ONLY=1` 正式运行：

```bash
REPROBE_ROOT="/你的绝对路径/internal_time_series/ReProbe" MODEL_PATH="/你的模型路径/Qwen3-8B" UHEAD_PATH="/你的模型路径/ReProbe_Qwen3-8B_DeepSeek_anno" GPU_IDS="16 17 18 19 20 21 22" bash internal_time_series/scripts/run_reprobe_phase_uhead_bon_12_0.8.sh
```

默认读取当前仓库内结果；如果输入不在该位置，在同一命令前增加 `RESULTS_ROOT="/你的实际结果绝对路径/best_of_n_prms/Qwen3-8B"`，如使用其他模型子目录，再增加 `SOURCE_RESULT_DIR="实际模型文件夹名"`。

该脚本会在占用 GPU 前一次性完成全部输入检查，再启动七个任务，等待全部结束并报告失败项。每个任务对已有文本做 teacher-forcing Forward，计算 UHead 步骤分数，只取 `phase_frontier == 2` 的步骤作为 phase 得分，再使用 `product`、`min`、`mean`、`last` 聚合，进行 `N=1、2、4、8`、`n_trials=1`、`eval_seed=42` 的 Best-of-N 评测。

与 1.5 一样，Forward 的 `--max_length` 默认保留 `500000`；它是对 prompt 与已有输出合计 token 数的检查上限，不是重新生成的长度，不会将已有 rollout 截断。实际候选仍来自 1.4 的 40960 长度评测。如需调整，可设置 `MAX_LENGTH`；低于实际 tokenized 长度时，原评测入口会报错，避免破坏步骤对齐。

**（5）查看同一12_0.8目录中的结果与断点恢复**

每个数据集的输出是原输入模型目录的同级 ReProbe 子目录：

```text
internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集名}_12_0.8/
  Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/                # 原输入，保留
  ReProbe_Qwen3-8B_DeepSeek_anno_phases/               # 本次ReProbe输出
```

结果包括 `summary.jsonl`、`steps.jsonl`、`phase_scores_checkpoint.jsonl`、`metrics.csv`、`details_1.csv`、`details_2.csv`、`details_4.csv`、`details_8.csv`、`metrics.png` 和 `errors.jsonl`。本节默认输出与 1.5 的无 phase 参数父目录分开。

脚本已启用 `--resume`，Forward 特征和 UHead 分数按 rollout 缓存在结果目录的 `_reprobe_cache/` 下。中断后，用相同输入、基础模型、UHead、输出目录重跑同一条命令即可；无需重新复制或生成候选回答。若更换模型、UHead 或数据配置，应设置新的 `OUTPUT_NAME` 使用独立输出目录，避免把其他实验结果当作本次缓存。输出目录不能与输入模型目录相同。

七个任务的日志按本次运行分别保存到：

```text
internal_time_series/results/eval/logs/reprobe_phase_uhead_bon_12_0.8/{时间戳与进程号}/{数据集名}.log
```

若某任务失败，主脚本会继续等待其余任务，并返回非零退出码；检查对应日志，修正路径、环境或 GPU 配置后重跑同一命令。

---

## 2 Benchmark评测

### 2.1 DeltaBench上的首次错误section检测

本节在 DeltaBench 已有的问题和长 CoT 上，分别评测 1.2.1 的六个 PRM、1.4 的原始 Transformer，以及 1.7 的 logit、gprob、entropy 三个未剪枝模型。使用原始 section 作为打分单元，不重新生成回答，也不重新划分 phase。四个子集 `math`、`code`、`Physics&Chemistry&Biology`、`general` 均取全部样本，共 1236 条；所有模型统一使用首次失败阈值 `0.3`。

下面在 Linux GPU 服务器上使用 1.1 的 Python 环境操作，命令均从 `internal_time_series` 仓库上一级目录执行。先同步完整仓库：

```bash
git -C internal_time_series pull --ff-only origin main
```

仓库包含完整 `DeltaBench/` 数据、图片、原始及新增评测入口和测试。新增入口还依赖 `Mr-Ben/script/discriminative.py`、`scripts/transformer_bon/`、`scripts/transformer_bon_multi_signal/`、两份原有 Transformer 评分运行时，以及 `build_data/7_forward_multi_signal_time_series_based_on_existing_phases_vllm_qwen.py` 等共享代码。请完整更新仓库，不要只下载三份 Bash。模型权重及训练的 checkpoint/metrics 仍需按 1.2.1、1.4 和 1.7 在服务器准备。

三个启动脚本均支持 `--dry-run`：只打印将执行的命令，不加载模型，也不启动评测。正式运行时去掉该参数。模型按顺序运行，一项失败即停止；该节统一使用物理 GPU `23～28`，与 1.8 的 `16～22`、1.3.4 / 1.7 的统筹配置分开。三份脚本在本节内部仍共用 GPU，应等上一份成功结束后再启动下一份；完整组合与错峰安排见 1.3.4 的 GPU 统筹表。

#### 2.1.1 评测1.2.1的六个PRM

**（1）准备模型及本地路径**

先按 1.2.1 下载六个 PRM 和 VersaPRM 的基座，确保默认模型根目录 `/mnt/wangchenglong/models` 指向实际的本地权重目录：

| 模型目录 | DeltaBench的PRM后端 |
| --- | --- |
| `Qwen2.5-Math-PRM-7B` | `qwen2.5-math-prm-7b` |
| `Qwen-2.5-7B-FoVer-PRM-2026` | `fover` |
| `VersaPRM` | `versa` |
| `RLHFlow-PRM-Deepseek-8B` | `rlhflow-deepseek` |
| `RLHFlow-PRM-Mistral-8B` | `rlhflow-mistral` |
| `math-shepherd-mistral-7b-prm` | `math-shepherd` |

VersaPRM 的 `adapter_config.json` 中，`base_model_name_or_path` 应指向本地 `Llama-PRM800K`，默认位置为 `/mnt/wangchenglong/models/Llama-PRM800K`。启动脚本不会自动改动权重或 adapter 配置。修改模型根目录时，可在命令前设置 `MODELS_ROOT=/实际模型根目录`。

**（2）检查参数并预览命令**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_prms.sh --dry-run
```

| 参数 | 本次配置 |
| --- | --- |
| `--eval_backend` | `prm`，本地判别式 PRM。 |
| `--dataset` | `Deltabench_v1`，读取 `DeltaBench/data/Deltabench_v1.jsonl`。 |
| `--call_modelname` | 各自的模型目录名，作为结果文件名。 |
| `--prm_name`、`--eval_model_name` | 上表后端及模型根目录下对应权重。 |
| `--samples_per_subset`、`--sample_seed` | `0`、`42`；0 表示所有子集全量评测，seed 不影响全量选择。 |
| `--step_threshold` | `0.3`；按 section 顺序取第一个分数小于等于该值的位置。 |
| `--scoring_device` | `"0,1;2,3;4,5"`，三个副本、每副本两卡分片加载，沿用 PRM 的 DP+TP 分组约定。编号相对父进程的可见 GPU 列表；默认物理分组为 `23,24;25,26;27,28`。 |
| `--dtype`、`--max_scoring_length` | `float16`、`500000`；长度参数是打分输入检查上限，不扩展模型实际上下文能力。 |
| `--trust_remote_code` | 开启；各 PRM 使用自己的输入构造和正向 token 默认定义。 |
| `--overwrite` | 不开启，复用配置匹配的已有结果。 |

脚本默认导出 `CUDA_VISIBLE_DEVICES=23,24,25,26,27,28`，可用 `EVAL_GPUS` 更换这六个物理编号；`SCORING_DEVICE="0,1;2,3;4,5"` 保持相对编号不变，三个双卡副本共用 6 张卡，六个 PRM 依次执行。若修改分组，也必须同步核对物理列表和相对编号。本脚本不需要 Transformer checkpoint，也不会调用生成或解释模型。

**（3）依次评测六个模型**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_prms.sh
```

六个模型均评测相同的完整数据集。每个模型保存：

```text
internal_time_series/DeltaBench/evaluation/Deltabench_v1_{模型目录名}.jsonl
internal_time_series/DeltaBench/evaluation/Deltabench_v1_{模型目录名}.csv
```

#### 2.1.2 评测1.4的原始Transformer模型

**（1）确认checkpoint、归一化元数据和信号模型**

本节只测试 1.4 的原始配置，不测试其余六组超参数变体。模型目录为：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

目录中需同时存在对应的 `best_model.pt` 和 `metrics.json`。使用目录下最终选出的 checkpoint 评测一次，不分别运行五个 fold。信号模型默认为 `/mnt/wangchenglong/models/Qwen3-8B`，通过 teacher forcing 对 DeltaBench 现有 section 文本计算概率置信度，再复用原有特征、归一化和小 Transformer 前向。

**（2）检查GPU及公共参数**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_transformers_1_4.sh --dry-run
```

| 参数 | 本次配置 |
| --- | --- |
| `--eval_backend` | `transformer`，原单信号处理方式。 |
| `--checkpoint_path`、`--training_metrics_json` | 上述模型目录中的 `best_model.pt`、`metrics.json`。 |
| `--confidence_model_path` | `/mnt/wangchenglong/models/Qwen3-8B`。 |
| `--transformer_type`、`--enable_thinking` | `causal`、`true`。 |
| `CUDA_VISIBLE_DEVICES` | 默认 `23,24,25,26`，可通过 `EVAL_GPUS` 更换物理 GPU 列表。 |
| `--scoring_device` | `cuda:0`，大信号模型在第一张可见卡；当前 Transformer 后端不支持 `"0,1"` 形式的打分模型分组。 |
| `--value_device` | `"2,3"`，小 Transformer 使用第三、第四张可见卡，DP=1、TP=2；第二张可见卡暂不使用。 |
| `--dtype`、`--max_scoring_length` | `bfloat16`、`40960`。 |
| `--confidence_chunk_size` | `256`，原单信号 teacher-forcing 分块大小。 |
| `--legacy_script_path` | 仓库内 `scripts/3_best_of_n_via_phases_scores_qwen.py`。 |
| `--dataset`、`--samples_per_subset`、`--sample_seed`、`--step_threshold` | `Deltabench_v1`、`0`、`42`、`0.3`。 |
| `--call_modelname` | 上述完整模型目录名，保持各实验结果独立。 |
| `--trust_remote_code`、`--overwrite`、`--fold_index` | 开启自定义代码；不覆盖已有兼容打分；fold 保持原加载器推断。 |

需要改路径时，使用 `CONFIDENCE_MODEL_PATH` 设置本地 Qwen3-8B，`TRAIN_ROOT` 设置训练模型目录的上一级，即 `.../12_0.8_8192/Qwen3-8B`。GPU 编号相对脚本导出的可见列表，`EVAL_GPUS` 至少提供四张可见卡，默认顺序下使用物理 GPU `23、25、26`，物理 GPU `24` 可见但不参与计算；本节仍整体保留 `23～28` 给 PRM 阶段。

**（3）运行原始模型评测**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_transformers_1_4.sh
```

输出仍为 `DeltaBench/evaluation/Deltabench_v1_{完整模型目录名}.jsonl` 及对应 CSV。不是 Best-of-N 实验，不传 `N`、生成 token 数或 phase 划分参数。

#### 2.1.3 评测1.7的logit、gprob和entropy模型

**（1）准备三个未剪枝模型**

本节仅测试 1.7.3 的 `logit`、`gprob`、`entropy` 三个未剪枝回归模型，不包含 5%、10%、20% 剪枝版本或 1.7.2 的四组训练方式实验。三组训练目录共同位于 `results/train/phase_predict/12_0.8_8192/Qwen3-8B/`，目录名为：

```text
Qwen3-8B_5000_12_0.8_8192_transformer_logit_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1
Qwen3-8B_5000_12_0.8_8192_transformer_gprob_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1
Qwen3-8B_5000_12_0.8_8192_transformer_entropy_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1
```

每个目录都需有其自己的 `best_model.pt` 和 `metrics.json`，不能将三个模型指向同一套 checkpoint/归一化参数。信号模型仍为本地 Qwen3-8B。

**（2）预览并核对多信号参数**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_multi_signal_1_7.sh --dry-run
```

| 模型 | `--transformer_signal` | `--transformer_useless_token_percent` |
| --- | --- | ---: |
| logit | `logit` | 0 |
| gprob | `prob`，与 `gprob` 别名等价 | 0 |
| entropy | `entropy` | 0 |

| 参数 | 本次配置 |
| --- | --- |
| 入口及后端 | `evaluation_multi_signal.py --eval_backend transformer_multi_signal`。 |
| `--checkpoint_path`、`--training_metrics_json`、`--call_modelname` | 分别使用上面三个模型各自的权重、元数据和完整目录名。 |
| `--forward_temperature`、`--forward_top_p`、`--forward_top_k` | `1.0`、`1.0`、`0`，与 1.7 已有信号提取配置一致，计算完整词表熵。 |
| `--legacy_script_path` | 仓库内 `scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py`。 |
| 公共参数 | 与 2.1.2 相同：Qwen3-8B、`causal`、thinking true、`bfloat16`、输入上限 `40960`、全部子集全部样本、阈值 `0.3`。 |
| GPU | 默认可见 `23,24,25,26`（实际使用物理 `23、25、26`）；`--scoring_device cuda:0 --value_device "2,3"`；模型依次运行。 |
| 分块与缓存 | 使用多信号参考实现的分块，不传单信号的 `--confidence_chunk_size`；不传 `--overwrite`，fold 保持默认推断，开启 `--trust_remote_code`。 |

logit 使用归一化后的选中 token log probability 的算术平均，gprob 使用 token 概率的几何平均，entropy 使用 token 熵的算术平均。每次运行一种信号及匹配的 checkpoint，然后比较小 Transformer 输出的质量分数是否首次小于等于 `0.3`；不直接将原始 entropy/logit 与阈值比较。全部原始 section 都参与打分，不按熵重划分，也不裁掉原文 `</think>` 后面的 section。

**（3）依次运行三个模型**

```bash
bash internal_time_series/scripts/bash/eval_deltabench_multi_signal_1_7.sh
```

三个模型分别保存到 `DeltaBench/evaluation/Deltabench_v1_{各自完整模型目录名}.jsonl` 和对应 CSV。

**结果与恢复说明：** 三组实验都沿用 DeltaBench 原来的 JSONL 字段、CSV 列和 macro/micro Precision、Recall、F1。判别式模型只提供首次失败 section，原标签仍为 `reason_unuseful_section_numbers` 与 `reason_error_section_numbers` 的并集；原解析器按最后一个目标 section 过滤预测的行为也保留。主指标仍衡量错误 section 集合的匹配，不是单独的首错准确率。原始 `critic` 模式仍可使用，不改变其评测实现。

相同配置中断后重跑原 Bash，可复用成功缓存；更换 checkpoint、阈值、信号、剪枝或其他打分配置时，旧缓存可能触发不兼容错误。保留旧结果时修改 `--call_modelname`；明确重算时将对应 Bash 的 `OVERWRITE` 改为 true。全量重跑会在原输出文件保存本次数据，不会改成其他输出目录。脚本运行时先检查全部所需模型/元数据文件；语法检查和 `--dry-run` 不验证服务器上的权重内容，也不代表已经完成真实 GPU 推理。

## 3 消融实验

### 3.1 状态建模粒度：token级与step级对比

原来的模型先把一个推理步骤内的 token 概率取平均，再根据这些步骤信号判断推理过程的质量。本节让模型直接读取每个 token 的概率，比较保留步骤内部的概率变化，能否帮助模型在多个候选回答中选出更好的答案。这里的 step 是以双换行分隔的推理步骤，phase 是原方法划分的一组步骤；本次改变模型读入序列的粒度，仍在原有 phase 终点学习和取分。

每条训练输入仍是一条完整回答。step 模型每个位置对应一个步骤，token 模型每个位置对应一个 token；四个输入通道分别是当前位置的概率、局部标准差、局部斜率和归一化结束位置。局部统计在本次 `causal` 配置下只使用当前及之前的 token，窗口为最近三个 token。训练仍使用原 Monte Carlo 续写正确率，只在已有标签对应的最后一个 token 计算损失。例如，假设某个 phase 终点的8次续写有6次答对，新模型仍在该终点学习 `0.75`，不向整个 phase 内的 token 复制这个标签。

本节复用 **1.4 的 Qwen3-8B、`original 12/0.8`、生成长度 `8192` 的训练数据**，名称中的“5000条”实际为 **5040条**。forward 一次构造并保留 prob、logit、entropy 三种 token 数据，本次只用 **prob** 训练和评测。训练目标仍是连续正确率回归，损失为 `MSE 0.8＋ranking 0.2`。评测使用 `12_0.8` 划分、最长 `40960` 的七个数据集，不使用 1.3 的 adaptive 训练数据。

#### 3.1.1 路径、数据和GPU准备

**（1）准备环境与已有文件**

在 1.1 所述的 Linux 服务器和 Python 环境中运行，完整同步本节新增代码及已有训练、评测代码。**所有命令从 `internal_time_series` 仓库上一级目录执行。** 默认模型目录为 `/mnt/wangchenglong/models/Qwen3-8B`，物理 GPU `0～31` 必须全部可见。本节 forward 和评测会使用全部32张卡，应等前面章节使用这些卡的任务结束后再启动。

服务器已有仓库时，先从仓库上一级目录更新代码：

```bash
git -C internal_time_series pull --ff-only origin main
```

整个 `ablation/` 源码目录、四个评测仓库中的消融入口及本节所需的共享代码均随仓库提供。正式运行仍需服务器上的 Qwen3-8B 权重、下面列出的原始训练分片和 step 基准 checkpoint；复用候选时还需原评测目录中的生成与熵缓存。这些实验资产沿用服务器已有文件，更新代码不会自动下载它们。

训练输入来自以下目录中的 `shard0_total40` 到 `shard4_total40`，每个分片均需自己的 `summary.jsonl` 与 **`steps_labeled.jsonl`**，各1008条，共5040条：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/
```

这一步直接使用已有回答、phase 边界和 Monte Carlo 标签，不重新生成训练回答或重新标注。step 对照使用 1.4 的原始配置，训练目录为：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

目录中需有 `best_model.pt` 和 `metrics.json`。启动程序会读取实际训练记录，核对模型尺寸、损失、学习率、每批样本数和五折设置；若有 `split_manifest.json`，还会沿用其中的问题分组。没有该文件时，使用原程序相同的分组方法和随机种子。token 数据构造后，训练前还会核对有效轨迹数和问题组数，避免两种粒度实际使用了不同数量的数据。原 step checkpoint 直接用于对照，不重新训练。

七份评测题库来自 `internal_time_series/deepscaler/data/test/` 中的 `aime.json`、`math.json`、`gpqa_diamond.json`、`calendar.json`、`meeting.json`、`logical_deduction_five_objects.json` 和 `causal_judgement.json`。

**（2）预览命令并检查服务器输入**

```bash
# 只打印各阶段命令与GPU分配，不加载模型。
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --dry_run

# 在服务器检查模型目录、基准训练记录、数据文件和GPU可见性。
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage preflight
```

模型路径不同时，可在下面任一命令前设置 `MODEL_PATH=/实际模型目录/Qwen3-8B`。统一入口也支持 `--model_path`、`--reference_train_dir`、`--input_root`、`--gpus` 等覆盖项；默认配置已按本节服务器及 `0～31` 号卡准备，无需手动修改各评测入口中的 GPU 编号。

#### 3.1.2 forward构造token级多信号训练数据

**（1）并发处理五个原始分片**

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage forward
```

本阶段并发调用原来的 `ablation/ablation_2/1_forward_token_multi_signal.py`，每张卡独立加载 Qwen3-8B，处理不同轨迹，TP 均为1。五个分片的分配如下：

| 原始分片 | 样本范围 | 物理 GPU |
| --- | --- | --- |
| `shard0_total40` | 1～1008 | 0～6 |
| `shard1_total40` | 1009～2016 | 7～13 |
| `shard2_total40` | 2017～3024 | 14～19 |
| `shard3_total40` | 3025～4032 | 20～25 |
| `shard4_total40` | 4033～5040 | 26～31 |

对已有完整回答重新前向时，每条轨迹的一次计算同时提取 prob、logit、entropy，计算方式沿用原脚本。提取参数为 `temperature=1.0`、`top_p=1.0`、`top_k=0`，不做 attention token 剪枝；使用 `bfloat16` 和 `logit_chunk_size=32`，按小块计算词表分数，避免常驻完整的“全部 token × 词表”矩阵。

**（2）检查三种合并后的数据**

每个输出分片分别保留 `tokens_labeled_prob.jsonl.gz`、`tokens_labeled_logit.jsonl.gz`、`tokens_labeled_entropy.jsonl.gz`。五个分片完成后按原始顺序分别合并，默认目录为：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192_token_prob/Qwen3-8B/
```

该目录下的三个合并文件为：

```text
tokens_labeled_1-5040_prob.jsonl.gz
tokens_labeled_1-5040_logit.jsonl.gz
tokens_labeled_1-5040_entropy.jsonl.gz
```

目录名中的 `token_prob` 沿用本次运行入口的默认路径，目录内实际保留全部三种信号。每行仍对应一条完整回答，包含 token 信号数组、原始步骤与标签位置；未标注 token 不作为零标签。文件使用 gzip 压缩，合并时直接连接同信号的压缩分片；后续训练只读取其中的 prob 文件。

#### 3.1.3 并行五折训练token级prob模型

**（1）核对与step基准相同的训练设置**

| 项目 | 本次配置 |
| --- | --- |
| 模型 | `causal` Transformer，8层，`d_model=384`，`nhead=12`，`dim_feedforward=1536`，dropout `0.25`。 |
| 输入 | prob及其局部统计、相对位置，共4通道；按训练部分的统计量标准化。 |
| 优化 | 学习率 `1e-6`，batch size `1`，weight decay `1e-3`，TP=1。 |
| 损失 | `0.8 × MSE + 0.2 × ranking_loss`，排序温度 `0.2`，只在已有标签的终点计算。 |
| 数据划分 | 按问题分组，五折 GroupKFold；测试比例、随机种子及已有分组记录沿用基准。 |
| 训练轮数与停止条件 | 从基准 `metrics.json` 读取训练上限、patience、min_delta、梯度裁剪和 warmup 设置。 |
| 位置容量 | token 模型显式使用 `max_len=40960`。 |

**位置容量是粒度改变后的必要调整：原模型的2048按 step 计数，新模型按 token 计数，设为40960。** 扩展的是固定位置编码，不增加可学习参数。训练回答仍来自原有 `8192` 数据，不把 token 轨迹截成2048；Best-of-N 阶段允许最长40960。

**（2）同时训练五个验证折，再完成最终重训**

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage train
```

入口为 `ablation/ablation_2/2_train_token_prob_parallel_cv.py`。五个独立的验证折分别在物理 GPU `0～4` 上同时训练，保留原各折随机种子和训练流程。五折完成后，沿用原方法，根据各折最佳轮数选择最终训练轮数、汇总学习率安排，再在 GPU `0` 上用非测试数据完成最终重训。

每批仍只有1条轨迹，因此本阶段利用五个折之间的独立性并行，不把训练 batch size 改为32；最终重训使用一张卡。本节的32卡配置主要用于前面的数据构造和后面的七任务评测，不表示训练阶段始终占满32张卡。

训练结果保存到以下独立目录，后续评测加载根目录最终重训的 `best_model.pt` 与 `metrics.json`：

```text
internal_time_series/results/train/ablation_2/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_token_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

各折权重和日志在 `fold_*/` 下保留。诊断 CSV 只记录有监督的终点，模型输入仍包含完整 token 序列，避免把每个 token 都展开成巨大的结果表。

#### 3.1.4 七个数据集的Best-of-N评测

**（1）复用原step模型的候选回答与熵缓存**

比较两种粒度时，应尽量让它们从同一批候选回答中选择。默认 `--cache_mode auto` 会在 `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集}_12_0.8/` 下查找 3.1.1 基准模型目录中的生成与熵缓存，也兼容前文使用的旧目录名 `Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1`。

复制的只有候选生成与熵文件，token 模型会重新构造自己的输入并评分。数学任务读取 `.generation_tmp.jsonl`、`.token_entropies.jsonl`，GPQA/BBH 读取 `.bon_generation.jsonl`、`.bon_token_entropies.jsonl`，NaturalPlan 的生成文件位于 `.staging/.bon_generation.jsonl`。候选及熵缓存完整时，直接使用已有 token 概率和熵，不再额外对回答执行 Qwen 前向。缺少记录时，默认按原参数补齐生成或熵计算。

本次缓存来源记录在运行日志目录中的 `candidate_cache_sources.json`。若补生成了候选，需要结合该记录判断比较范围；仅有相同随机种子不能证明候选完全相同。希望缺少任一任务的生成缓存就停止时，可使用 `--cache_mode required`，但已有缓存文件也应包含本次所需的完整候选。

**（2）并发评测七个任务**

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage eval
```

| 数据集 | 物理 GPU | 评测入口（均位于 `internal_time_series/` 下） |
| --- | --- | --- |
| `aime` | 0、1 | `ablation/ablation_2/3_best_of_n_token_prob.py` |
| `math` | 2～11 | 同上 |
| `gpqa_diamond` | 12～15 | `GPQA/baselines/run_transformer_bon_ablation_2_multi_signal.py` |
| `calendar` | 16～19 | `NaturalPlan/run_transformer_bon_ablation_2_multi_signal.py` |
| `meeting` | 20～25 | 同上 |
| `logical_deduction_five_objects` | 26～28 | `BBH/run_transformer_bon_ablation_2_multi_signal.py` |
| `causal_judgement` | 29～31 | 同上 |

每个任务内部均使用单卡完整模型副本处理不同候选，生成、必要的熵计算和小 Transformer 评分均为 TP=1。默认分配对应 `--eval_gpu_counts 2,10,4,4,6,3,3`；需要调整时，七项卡数之和须等于 `--gpus` 给出的总卡数。物理卡与进程内编号由统一入口自动对应。

| 公共参数 | 本次配置 |
| --- | --- |
| 生成模型与信号 | Qwen3-8B，thinking 开启，使用 token 级 prob checkpoint 及其训练 `metrics.json`。 |
| phase | `phase_partition_algorithm=original`、`num_segments=12`、`entropy_threshold=0.8`。 |
| 长度 | `max_tokens=40960`、`max_model_len=40960`。 |
| 候选与比较规模 | 每题最多8个候选，比较 `N=1、2、4、8`。 |
| 回答合分 | 取 phase 终点的 token 模型分数，沿用 `product`、`min`、`mean`、`last` 四种方法。 |
| 小模型评分批量 | `scoring_batch_size=1`，指每张 GPU 每次处理一条完整 token 轨迹。 |
| 判题与统计 | 沿用各数据集原有的正确性判断、候选抽样及结果格式。 |

长 token 序列的显存需求与 step 序列不同，默认先使用每卡评分批量1。服务器实测显存充足时，可用 `--scoring_batch_size` 调整，不改变训练的 batch size。最终 `summary/steps` 仍沿用原评测结构，不额外输出逐 token 的大评分表。

#### 3.1.5 一次运行、结果位置与中断恢复

**（1）一次完成整个流程**

希望依次完成检查、三信号数据构造、prob 训练、七任务评测和结果汇总时，直接运行以下命令；前面的 `--stage` 命令用于需要单独执行某一阶段的情况：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh
```

修改模型路径并要求已有候选缓存时，可使用：

```bash
MODEL_PATH=/实际模型目录/Qwen3-8B bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --cache_mode required
```

**（2）查看评测结果和对照汇总**

七组 token 评测分别保存到：

```text
internal_time_series/results/eval/ablation_2/Qwen3-8B/{数据集}_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_token_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

各任务保留自身的 `metrics.csv` 等原有产物。对照汇总位于 `internal_time_series/results/eval/ablation_2/Qwen3-8B/prob_12_0.8_comparison/`：

| 文件 | 内容 |
| --- | --- |
| `accuracy_comparison.csv` | 按数据集、N值和合分方法列出 step/token 准确率及 `token - step` 的百分点差。 |
| `comparison.csv` | 保留各评测程序原始指标列，同时注明数据集、状态粒度和指标文件来源。 |
| `结果说明.txt` | 解释列的含义、缺失结果和候选缓存对比较范围的影响。 |

缺少旧 step 评测结果的位置留空，不补成0。汇总只读取实际存在的结果，不重新运行 step 评测，也不自动挑选各任务最佳合分方法后宣称总体提升。完整流程及单独 `--stage eval` 成功后会生成汇总；需要单独刷新时运行：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage report
```

**（3）检查日志并恢复中断任务**

总日志在 `internal_time_series/results/eval/logs/ablation_2_prob_32gpu/{时间与进程号}/` 下，包括 `forward_shard0.log` 到 `forward_shard4.log`、`train.log` 和七份数据集日志；各折训练日志在训练目录的 `fold_*/parallel_train.log`。

相同配置中断后重新运行原命令。forward 沿用原脚本的 `--resume`，完整的三信号分片会跳过；若只生成了部分最终文件，或中间三种信号记录不一致，程序会停止并指出目录，应先按原 forward 脚本要求修复该分片。训练按完整 fold 恢复，已完成折不重训，未完成折从头训练；最终重训中断时，该重训阶段从头开始。评测沿用原程序的缓存恢复机制。修改输入或训练配置后，应先核对兼容性，必要时另设数据、训练和评测输出目录。

本地小样本检查用于核对标签位置、并行训练流程、七个入口和缓存路径，不能代替服务器上的完整实验。`--dry_run` 不读取权重，`--stage preflight` 也不代表已完成8192/40960长度的 GPU 运行；实际速度、显存和两种粒度的准确率差异以正式运行的日志和结果为准。更多入口说明见 [ablation_2 说明](ablation/ablation_2/README.md) 和 [32卡运行说明](ablation/ablation_2/RUN_PROB_32GPU.md)。

---

### 3.2 信息提取方式：token级文本、最后一层隐藏向量与置信度信号对比

3.1 比较的是模型按 token 还是按 step 读取推理过程。本节固定为 **token 级状态建模**，比较模型在每个 token 位置读取什么信息：原始文本、Qwen3-8B 最后一层的隐藏向量，或原来的置信度信号。隐藏向量是大模型读过问题和前面回答后，在当前位置形成的一组数值，可以理解为这个位置的上下文表示。

本节新运行文本与隐藏向量两组实验；置信度对照复用3.1的 **token prob** 模型及其评测结果。prob、logit、entropy 都属于置信度信号，但本节统一入口只新训练 `text` 和 `hidden_states`，自动汇总的置信度对照只有已存在的 token prob，不会额外训练 logit、entropy 模型。

两组均复用 **1.4中 Qwen3-8B 已生成的 `original 12/0.8`、生成长度8192的训练数据**，名称中的“5000条”实际为5040条。保留同一批回答、原 phase 边界、Monte Carlo 标签和问题分组，使用连续正确率回归与 `MSE 0.8＋ranking 0.2`。评测仍为 `original 12/0.8`、最长40960的七个数据集。本节的全部操作、GPU调整方法和恢复说明都写在下面，无需跳到其他实验说明文件。

#### 3.2.1 环境、已有数据和模型输入

**（1）准备服务器上的代码与实验资产**

在1.1所述的 Linux、Conda 和 CUDA 环境中运行。**所有命令均从 `internal_time_series` 仓库的上一级目录执行。** 默认模型目录为 `/mnt/wangchenglong/models/Qwen3-8B`，本节当前使用物理 GPU `0～37` 共38张卡。若部分卡正被其他实验占用，先按3.2.6调整可用卡列表，再启动本节实验。

服务器已有仓库时，先更新代码，并安装用于快速无损压缩的可选依赖：

```bash
git -C internal_time_series pull --ff-only origin main
python -m pip install zstandard
```

安装 `zstandard` 后，默认压缩策略会优先使用它；未安装时使用标准库 zlib。正式运行依赖服务器已有的模型权重、训练数据、参考 checkpoint，以及按需复用的评测候选缓存，更新代码不会自动下载这些资产。

| 资产 | 路径与要求 |
| --- | --- |
| 冻结的生成与特征模型 | `/mnt/wangchenglong/models/Qwen3-8B`；使用原生成数据对应的权重、tokenizer 和 Qwen thinking 提示词配置。 |
| 原始训练数据 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/`，包含 `shard0_total40`～`shard4_total40`。各分片需有同批次的 `summary.jsonl` 和 `steps_labeled.jsonl`，各1008条。 |
| 文本训练输入 | 上述目录中的 `steps_labeled_1-5040.jsonl`；缺失时入口调用已有合并程序生成，已有文件会逐条核对五个原始分片。 |
| 评测题库 | `internal_time_series/deepscaler/data/test/` 下的七份 JSON：`aime`、`math`、`gpqa_diamond`、`calendar`、`meeting`、`logical_deduction_five_objects`、`causal_judgement`。 |
| 旧候选与熵缓存 | 默认从 `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/{数据集}_12_0.8/` 中的原 step 基准模型目录读取，缺少缓存时按原评测参数补齐。 |

参考训练目录如下，需要其中的 `best_model.pt` 和 `metrics.json`；存在 `split_manifest.json` 时，两组也复用该问题分组记录：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

**（2）理解两组模型分别读取什么、在哪里学习标签**

设一条回答有 `T` 个 token，问题及提示词有 `P` 个 token，原 Qwen 模型的表示维度为 `D`。两组小 Transformer 的主干相同，输入适配方式如下：

| 分支 | 每条训练输入 | 输入适配与训练范围 |
| --- | --- | --- |
| 文本 `text` | 问题提示词与完整回答的 token ID，加响应内的相对进度，读取形状为 `[P+T, 2]`。 | 用 Qwen3-8B 已训练好的词嵌入表查出向量，冻结该表；输入 LayerNorm、向384维的投影、进度投影及小 Transformer 参与训练。无需提前构造文本向量文件。 |
| 隐藏向量 `hidden_states` | 每个回答 token 对应的最后一层向量，加相对进度，形状为 `[T, D+1]`。 | Qwen 在“提示词＋完整回答”上前向，保存每个回答 token **读入之后、词表输出层之前**的最后一层表示。小模型训练时只读取这些向量，训练自己的适配层和 Transformer，不加载 Qwen 做反向传播。 |
| 置信度对照 `prob` | 沿用3.1的每 token 概率、局部统计和相对位置，共4个通道。 | 复用3.1已训练的 token prob 模型，不读取本节隐藏向量文件。 |

文本分支把 prompt 放入小模型，使回答位置能看到题目上下文；隐藏向量本身已经由 Qwen 结合 prompt 计算，因此只保存回答部分。两组都保留完整 token 顺序。冻结词嵌入表不会重复写入每个 fold 的 checkpoint，评测仍需可访问原模型权重或一致的外部词嵌入文件。主干相同不表示总参数量完全相同，比较时应同时看 `metrics.json` 中的可训练参数和冻结词嵌入参数统计。

监督只放在原有 `step_prospective_correctness` 对应的终点，其余 token 用掩码排除，不当作正确率0。举一个假设例子：某个 phase 在回答的第100个 token 结束，8次 Monte Carlo 续写有6次答对，则隐藏向量分支在索引99处学习 `0.75`，文本分支在索引 `P+99` 处学习同一标签；不会给前100个 token 都复制 `0.75`。prompt 位置也没有训练标签。

#### 3.2.2 先检查，再启动两条并行流程

**（1）预览并检查输入**

```bash
# 只打印构造、训练和评测计划，不加载模型或占用GPU。
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --dry_run

# 在服务器检查原始分片、参考配置、题库、模型路径和GPU可见性。
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage preflight
```

模型放在其他位置时，可以在本节任一启动命令前设置 `MODEL_PATH=/实际模型目录/Qwen3-8B`，或使用 `--model_path`。其他路径通过 `--input_root`、`--reference_train_dir`、`--hidden_root`、`--train_root`、`--eval_root`、`--cache_root` 覆盖。原模型路径变化时，应确认仍是同一份权重与 tokenizer，已有表示数据和 checkpoint 会检查其一致性。

**（2）推荐使用完整Bash，让能独立进行的工作交错执行**

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh
```

文本训练所需的文本已经存在，可以与隐藏向量构造同时开始。Bash 会启动两条后台流程，各自满足依赖后立即进入下一阶段：文本训练完成后进行文本评测；隐藏向量构造完成后训练隐藏向量模型，再进行隐藏向量评测。运行期间，评测从共享卡池中领取可用 GPU。

| 工作 | 默认物理 GPU | 开始条件与后续工作 |
| --- | --- | --- |
| 文本五折训练及最终重训 | 0～4 | 输入检查完成即可开始；整组结束后提交文本评测。 |
| 隐藏向量构造 | 5～37，共33张 | 与文本训练同时开始；五个原始分片完成并合并索引后进入隐藏向量训练。 |
| 隐藏向量五折训练及最终重训 | 5～9 | 依赖隐藏向量数据完成；无需等待文本训练或文本评测结束。 |
| 文本评测 | 从0～37中领取空闲卡 | 依赖文本模型完成；可以与仍在进行的隐藏向量构造或训练重叠。 |
| 隐藏向量评测 | 与文本评测共享空闲卡 | 依赖隐藏向量模型完成，以及对应文本评测分片的候选、熵缓存准备好；无需等待全部文本评分完成。 |

例如，若文本模型先训练完成，文本评测可以先用0～4及已释放的其他卡；隐藏向量构造结束后，5～9号卡用于隐藏向量训练，其余可用卡继续评测。5～9号卡在隐藏向量模型训练完成前为其预留，防止一个长评测任务提前占用这些卡而拖延训练。隐藏向量模型完成后，预留解除，两组评测继续竞争领取空闲卡。

共享卡池通过进程锁防止本次实验的构造、训练、评测重复使用同一张卡。**这里的“动态”是已启动任务结束后，后续任务可以领取释放的卡。** 脚本不会自动发现其他实验占用的 GPU，也不会迁移正在运行的模型。启动前应只把本实验可用的卡放入列表，不同启动实例默认也不共享同一个锁目录。

当前锁的释放单位是一个原始分片的构造作业或一整组训练作业。某个构造 worker 或某一折提前结束时，其所在作业持有的卡不会逐张提前释放；最终重训只用一张卡时，训练组内其余卡仍被预留。因此这套安排减少了阶段之间的整体等待，但不保证38张卡从头到尾全部满载。数据依赖、任务尾部和最终重训期间仍可能出现空闲卡。

不带 `--stage` 的完整 Bash 才使用上述交错调度。3.2.3～3.2.5中的分阶段命令用于单独运行、排错或恢复，不需要在完整实验之外再全部执行一遍。直接运行历史名 `run_information_32gpu.py --stage all` 仍按 Python 阶段顺序执行；需要交错运行时使用本节 Bash。旧的 `32gpu.sh` 已转发到新的 `38gpu.sh`，当前默认同样使用38张卡。

#### 3.2.3 多GPU构造隐藏向量与无损保存

**（1）按回答分工，每张卡独立前向**

数据构造调用 `ablation/ablation_1_tokens/1_forward_token_hidden_states.py`。每张卡放一份冻结的 Qwen3-8B，处理不同训练轨迹；一条轨迹只由一个 worker 完成，不把同一条回答重复交给全部 GPU。完整Bash中五个原始分片并发执行，分配如下：

| 原始分片 | 轨迹范围 | 物理 GPU | GPU数（每卡1个副本） |
| --- | --- | --- | --- |
| `shard0_total40` | 1～1008 | 5～11 | 7 |
| `shard1_total40` | 1009～2016 | 12～18 | 7 |
| `shard2_total40` | 2017～3024 | 19～25 | 7 |
| `shard3_total40` | 3025～4032 | 26～31 | 6 |
| `shard4_total40` | 4033～5040 | 32～37 | 6 |

这就是本阶段的数据并行：每张卡上的模型权重相同，处理的数据不同。原始分片内部再按 worker 分配行，全部完成后恢复原始行序。GPU 数量变化时，Python 会把传入的构造卡池尽量平均分给五个分片，余数从前面的分片依次分配；无需手动改33条 worker 命令。

前向读取已有 `summary.jsonl` 与 `steps_labeled.jsonl`，核对题目和样本编号，优先使用已有token ID，并保留原提示词配置及步骤终点。缺少token ID时，用同一tokenizer对完整文本重新对齐，不逐个step分词后拼接。采用 BF16，关闭 KV cache、attention 输出和所有中间隐藏层输出，只取最后一层回答位置的向量。本阶段不生成新回答、不重新做 Monte Carlo 标注，也不计算用于采样的词表 logits。

需要只执行构造阶段时运行：

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage forward
```

单独执行 `--stage forward` 时没有同时进行的文本训练，默认可用0～37全部38张卡，五个分片分别得到8、8、8、7、7张。上表的33卡分配对应完整Bash中同时训练文本模型的情况。

**（2）查看索引与压缩块**

默认输出根目录如下：

```text
internal_time_series/data/train/deepscaler_phases_12_0.8_8192_token_hidden_states/Qwen3-8B/
```

各原始分片保留自己的 `manifest.json`、`samples.jsonl`、worker索引和 `.hsc` 压缩块。五个分片全部完成后，根目录生成合并后的 `manifest.json` 与 `samples.jsonl`；合并只改索引中的相对路径，不重复复制向量文件。**迁移数据时应连同子目录和压缩块一起迁移，只有根索引不足以训练。**

`samples.jsonl` 每行仍对应一条完整回答，保留原样本信息、prompt/response token ID、步骤终点及稀疏标签。大向量保存在独立二进制块中，JSON里的 `hidden` 描述其dtype、token数、维度、块路径、偏移和校验值，不把每个浮点数转成JSON文本。原生BF16按字节保存，位重排和压缩可逆，不做量化、投影、池化或token丢弃。

原始向量大小约为“回答token总数 × D × 2字节”，预检查会按实际token数估算。以 `D=4096`、5040条回答每条恰好8192个token为假设例子，未压缩向量约315 GiB；这不是本批数据的实测大小，实际取决于回答长度和压缩率。训练只按当前样本解压，不把全部向量装入内存。

**（3）减少CPU压缩与磁盘等待**

默认 `--compression balanced --compression_workers 2`，每张构造卡对应的进程使用有界的后台保存任务和压缩线程。GPU计算下一条轨迹时，CPU可以压缩并保存上一条轨迹，最多保留前后两条CPU向量。输入行按文件偏移分配，各worker只解析自己负责的记录；压缩器与文件句柄复用，完整写入一条向量后再提交该行索引。

38卡完整流程初始有33个构造进程，默认最多同时使用66个块压缩线程，此外还有前向、tokenizer和I/O相关工作。CPU核数或存储带宽不足时，可以降低为 `--compression_workers 1`；CPU充足且日志确实显示保存等待时，再试更大的值。线程数越大不一定越快。`--compression smallest` 会尝试更耗时的压缩搜索，适合空间优先、能够接受更长构造时间的场景。

每个worker会打印 `processing_wall_seconds`、`forward_wall_seconds`、`save_wall_seconds`、`io_wait_seconds`、新增行数和保存字节数。重点观察 `io_wait_seconds` 是否较大，并结合总处理耗时、CPU和磁盘使用率判断；后台保存与前向重叠，不能把各项耗时直接相加当成总时间。训练解压直接填入输入数组的向量区域，评测也减少完整FP32中间数组的复制。

#### 3.2.4 两组token模型的并行五折训练

**（1）核对与原基准一致的训练设置**

| 项目 | 本次配置 |
| --- | --- |
| 两个训练入口 | `ablation/ablation_1_tokens/2_train_text_regress_phase_correctness_with_hybrid_loss_kfold_tp.py`、`2_train_hidden_states_regress_phase_correctness_with_hybrid_loss_kfold_tp.py`。 |
| 小模型主干 | causal Transformer，8层、12头、维度384、前馈维度1536、dropout `0.25`。 |
| 训练输入 | 文本读取原合并JSONL；隐藏向量读取合并后的 `samples.jsonl` 及其压缩块，训练期间不再运行Qwen。 |
| 优化 | 学习率 `1e-6`，每折batch size `1`，weight decay `1e-3`，默认TP=1。 |
| 损失 | `0.8 × MSE + 0.2 × ranking_loss`，排序温度 `0.2`，只在已有标签的token终点计算。 |
| 数据划分 | 按问题分组，五折GroupKFold；测试比例、随机种子及可用的split manifest沿用基准，并核对有效轨迹数和问题组数。 |
| 训练上限与早停 | 读取基准 `metrics.json` 中的训练上限、patience、min_delta、梯度裁剪和warmup设置。 |
| 输入归一化 | 文本和隐藏向量用各自输入适配层的LayerNorm，不对全数据集向量做置信度通道式的标准化。 |
| 位置与容量 | 相对响应进度，`max_len=65536`；该值是固定位置编码容量，不是把8192训练回答扩充成65536。文本容量还需覆盖prompt。 |

**（2）五个折各训练一个完整模型**

文本组把五个折分别放到物理GPU0～4，隐藏向量组放到5～9。每折是独立训练进程，使用自己的训练/验证问题组与随机种子。它们不交换梯度，也不共同更新一个模型；因此这是独立折之间的任务并行。每折内部仍用一张卡训练完整小Transformer，保留batch size为1的原优化行为。

各折结束后按原折序汇总验证预测、最佳轮数及学习率安排，再确定最终训练轮数，在非测试数据上重新训练一个模型。文本最终重训默认用物理GPU0，隐藏向量最终重训用GPU5。评测加载训练目录根部这个最终 `best_model.pt`，不对五个fold模型做集成。

单独训练一组时可使用：

```bash
# 文本输入已存在，可独立启动。
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage train --signals text --gpus 0,1,2,3,4

# 隐藏向量合并完成后，在另一组卡上训练。
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage train --signals hidden_states --gpus 5,6,7,8,9
```

单独 `--stage train` 且保留两种signal时，会同时训练两组；此时隐藏向量数据必须已经构造完成。完整Bash则分别等待各组自己的输入。统一入口为每组分配五张卡，自动设置可见卡编号 `--fold_gpu_ids 0 1 2 3 4`；例如隐藏组的可见编号0实际对应物理GPU5，不要把子进程中的编号直接改成物理编号。

底层两个回归入口也支持重复的 `--fold_gpu_ids`，可让多折同时放在同一张卡上，但各折的模型、优化器和激活都占显存。本节默认维持一折一卡；显存充足且确实需要腾出训练卡时，可参考 `--dry_run` 打印的完整训练命令，直接调用底层入口并改折到卡的映射。仅给统一Bash少传几张训练卡不会自动变成同卡五折。batch size为1时，也不能通过给最终重训增加很多独立模型副本，让一次更新有效使用全部38张卡。

**（3）训练输出位置**

两组分别保存到以下根目录下的独立模型目录：

```text
internal_time_series/results/train/ablation_1_tokens/12_0.8_8192/Qwen3-8B/
```

| 分支 | 完整模型目录名 |
| --- | --- |
| 文本 | `Qwen3-8B_5000_12_0.8_8192_transformer_token_text_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1` |
| 隐藏向量 | `Qwen3-8B_5000_12_0.8_8192_transformer_token_hidden_states_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1` |

保留根目录的 `best_model.pt`、`metrics.json`，以及各 `fold_*/` 权重、曲线和 `parallel_train.log`。诊断CSV只展开有监督的终点，模型实际输入仍是完整token序列，避免额外生成巨大的逐token表。

#### 3.2.5 七个数据集的Best-of-N评测

**（1）每组拆成38个单卡任务，按空闲卡调度**

| 数据集 | 每组分片数 | 两组评测入口，均位于 `internal_time_series/` 下 |
| --- | --- | --- |
| `aime` | 2 | `ablation/ablation_1_tokens/3_best_of_n_text_tokens.py`、`3_best_of_n_hidden_states_tokens.py`。 |
| `math` | 12 | 同上。 |
| `gpqa_diamond` | 5 | `GPQA/baselines/run_text_transformer_bon_ablation_1_tokens.py`、`run_hidden_states_transformer_bon_ablation_1_tokens.py`。 |
| `calendar` | 5 | `NaturalPlan/run_text_transformer_bon_ablation_1_tokens.py`、`run_hidden_states_transformer_bon_ablation_1_tokens.py`。 |
| `meeting` | 7 | 同上。 |
| `logical_deduction_five_objects` | 4 | `BBH/run_text_transformer_bon_ablation_1_tokens.py`、`run_hidden_states_transformer_bon_ablation_1_tokens.py`。 |
| `causal_judgement` | 3 | 同上。 |

每组38个任务，两组合计76个；一个任务负责该数据集的一段题目及其候选，每个任务只领取一张GPU，在该卡上完成需要的生成、熵计算和小模型评分。题目之间没有评分依赖，可以由不同模型副本处理，这是评测阶段的数据并行。共享卡池不足时，未启动任务排队；一个任务释放卡后，其他满足依赖的任务可以接着运行。任务只领取一张卡，不把38个分片同时塞到一张卡上。

表中的数字表示题目分片数，不是完整Bash中永久绑定的数据集GPU编号。单独执行 `--stage eval` 且未设置共享协调目录时，使用原有的静态分配：按 `--gpus` 的顺序，把前2张分给aime、接着12张分给math，依此类推，再每卡运行一个分片。

**（2）两组使用相同候选，隐藏向量现场计算**

默认 `--cache_mode auto` 先查找原step基准的生成与熵缓存，也兼容旧的 `Qwen3-8B_deepscaler5000_...` 模型目录名。数学任务读取 `.generation_tmp.jsonl`、`.token_entropies.jsonl`；GPQA/BBH读取 `.bon_generation.jsonl`、`.bon_token_entropies.jsonl`；NaturalPlan的生成文件在 `.staging/.bon_generation.jsonl`。这些是候选与熵，不是旧PRM分数，各新模型都会重新评分。

缓存不全时，文本分支按原参数补齐。对应题目分片的候选和熵缓存写完后，就通知隐藏向量分支可以使用；通知发生在文本小模型评分之前。隐藏向量评测仍需自己的模型训练完成，满足两项条件后即可启动，无需等待其他文本分片。复制时会核对候选token，遇到已有隐藏分支候选冲突会停止，避免两组实际选择的是不同回答。

| 缓存选项 | 行为与比较范围 |
| --- | --- |
| `--cache_mode auto` | 优先复用原step候选，缺少记录时补齐。文本与隐藏向量仍共享本次候选；与旧prob比较时要核对其候选是否也一致。 |
| `--cache_mode required` | 要求存在可复用的生成缓存；文件存在不等于全部候选记录完整，仍需检查来源及完整性。 |
| `--cache_mode off` | 不导入原step候选，文本分支重新准备本次候选，隐藏向量分支共享；不会因此自动更新旧prob结果。 |

文本模型评分只需词嵌入表和小Transformer；如果没有熵缓存，为保留原phase算法仍需计算熵。隐藏向量模型则在当前GPU上用同一Qwen模型对候选做前向，得到向量、评分后释放，不保存评测隐藏向量文件。缺少熵时，熵提取与最后一层表示提取可能各有一次前向，不能把“复用候选”理解成无需任何大模型计算。

**（3）公共评测参数与单独执行命令**

| 参数 | 本次配置 |
| --- | --- |
| 生成与表示模型 | Qwen3-8B，thinking开启；权重、tokenizer、表示dtype及提取定义与训练一致。 |
| phase | `phase_partition_algorithm=original`、`num_segments=12`、`entropy_threshold=0.8`。 |
| 评测长度 | `max_tokens=40960`、`max_model_len=40960`；文本小模型的位置容量为65536，另外覆盖prompt。 |
| 候选与N值 | 每题8个候选，比较 `N=1、2、4、8`，`n_trials=1`、评测种子42。 |
| 取分与合分 | 读取原phase终点对应的token分数，沿用 `product`、`min`、`mean`、`last`。 |
| 小模型评分 | `scoring_batch_size=1`；隐藏向量现场提取窗口默认1，避免同时常驻多条长回答向量。 |
| 并行与判题 | 每个评测分片TP=1，保留原数据集的判题、候选抽样和结果格式。 |

只评测某一组时使用下列命令，需要所选分支的最终 `best_model.pt`、`metrics.json` 及一致的源模型资产。隐藏向量评测现场前向，不读取训练用的隐藏向量压缩块；单独评测隐藏组时，可以复用此前文本评测留下的同布局候选，也可按缓存策略读取原基准候选。

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage eval --signals text
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage eval --signals hidden_states
```

这些单独命令默认都可用0～37，不应在两个终端用同一批卡直接同时启动。需要自动共享卡和交错执行时，使用3.2.2的完整Bash。全部分片完成后，程序恢复全局题目编号、合并候选输出，再由原评测程序重新计算完整数据集指标，不对各分片准确率简单取平均。

#### 3.2.6 GPU数量变化时怎样调整并行与减少等待

**（1）先确定可用卡池，再确定七个任务的分片数**

`--gpus` 使用逗号分隔的物理GPU编号，编号可以不连续，但不能重复。完整双流程需要至少10张卡：列表前5张训练文本，剩余卡构造隐藏向量，列表第6～10张在构造完成后训练隐藏向量模型。两个训练组各保持五张卡，新增GPU优先增加构造与评测的数据并行副本。

`--eval_gpu_counts` 按 `aime、math、gpqa_diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement` 的顺序给出七个正整数，**其和必须等于 `--gpus` 的卡数**。下面是可以直接使用的分配起点，之后可根据各任务实际耗时调整；分片数不等于已经测得的最优负载比例。

| 本次可用卡数 | 文本训练 | 同时构造隐藏向量 | 隐藏向量训练 | `--eval_gpu_counts` |
| --- | --- | --- | --- | --- |
| 38 | 前5张 | 其余33张 | 第6～10张 | `2,12,5,5,7,4,3` |
| 32 | 前5张 | 其余27张 | 第6～10张 | `2,10,4,4,6,3,3` |
| 24 | 前5张 | 其余19张 | 第6～10张 | `2,7,3,3,4,3,2` |
| 16 | 前5张 | 其余11张 | 第6～10张 | `1,5,2,2,3,2,1` |
| 10 | 前5张 | 其余5张 | 第6～10张 | `1,3,1,1,2,1,1` |

例如只有0～23可用时，从命令行覆盖即可，预览与正式运行使用同一组参数：

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --gpus "$(seq -s, 0 23)" --eval_gpu_counts 2,7,3,3,4,3,2 --dry_run
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --gpus "$(seq -s, 0 23)" --eval_gpu_counts 2,7,3,3,4,3,2
```

若可用卡为0～7和16～23，共16张，填写 `--gpus 0,1,2,3,4,5,6,7,16,17,18,19,20,21,22,23 --eval_gpu_counts 1,5,2,2,3,2,1`。此时文本用0～4，构造用5～7及16～23，隐藏向量训练用5、6、7、16、17。需要让其他卡承担文本训练时，改变列表顺序即可；例如把20～24放在最前面，并保证整个列表仍无重复。子进程可见编号由程序自动转换。

不足10张卡时，完整Bash会回退到Python的阶段顺序，不再按上面的两条流程交错运行。此时应按可用卡数单独安排构造、训练与评测；统一训练入口仍要求至少五张不同的卡，七任务完整评测也要求七个正的分片数。同卡五折属于底层训练入口的能力，需按3.2.4显式配置。

**（2）希望直接在Bash里维护配置时，修改这一处**

打开 `internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh`，将开头现有的 `ARGS=("$@")` 一行替换为下面三行。其余调度代码保留：

```bash
GPU_IDS="$(seq -s, 0 37)"
EVAL_GPU_COUNTS="2,12,5,5,7,4,3"
ARGS=(--gpus "$GPU_IDS" --eval_gpu_counts "$EVAL_GPU_COUNTS" "$@")
```

之后按当时可用情况修改 `GPU_IDS` 与 `EVAL_GPU_COUNTS`，例如24卡改为 `0～23` 和 `2,7,3,3,4,3,2`。`"$@"` 保留在最后，使临时命令行参数仍可覆盖Bash默认值。这些配置会一起进入预览、预检查、两个后台流程和评测，不要只改中途的 `ALL_GPUS` 或某一个子命令，否则预检查与实际分配可能不一致。

脚本根据这份列表生成 `TEXT_GPUS`、`FORWARD_GPUS`、`HIDDEN_GPUS`，并用 `ALL_GPUS` 作为两组评测的共享池。调卡前先确认目标GPU确实空闲；运行中可以在另一个终端查看 `watch -n 5 nvidia-smi` 及两条总日志，判断是仍有工作排队、等待隐藏训练预留卡，还是所有可运行任务已启动。

修改Bash不会改变已经运行的进程。需要改变当前运行的卡池时，先中断本次完整Bash，确认其子进程退出，再按新配置启动。构造可沿用已有分区继续处理，已完成训练结果可复用；未完成训练与评测分片的恢复限制见3.2.7。评测尚未开始时，调整七项分片数最方便；已开始后改变题目分片布局，应使用新的 `--eval_root`。

**（3）数据并行优先，只有单卡确实放不下时才拆模型**

多张卡各放一份完整模型、分别处理不同回答，称为数据并行（DP）；多张卡共同承担一个模型的计算，称为模型并行，其中按张量拆分计算的是张量并行（TP）。本节默认构造和评测都采用单卡副本，`TP=1`；五折训练采用五个独立单卡任务。GPU增多时，优先分配更多不同轨迹、题目或独立训练任务，不为“用满卡”提高TP。

发生显存不足（OOM）时，先根据失败日志确定是Qwen前向、候选生成、隐藏向量现场提取还是小Transformer训练/评分。确认没有无关进程占卡，保持训练batch size和评分batch size为1，降低需要的生成候选批量或使用已有完整候选缓存。不要通过截断回答、丢token、改变监督点或减小主干，悄悄改变这次消融的实验条件。单条完整轨迹在一张卡上仍放不下时，再考虑让两张或更多卡共同承担该模型。

| OOM所在环节 | 现有底层能力与需要注意的边界 |
| --- | --- |
| 提前构造隐藏向量 | 底层forward支持多卡可见组，例如 `--gpus "0,1;2,3" --tensor_parallel_size 2`。每组处理不同轨迹；组内的隐藏提取器实际通过 `device_map="auto"` 按层自动放置权重，属于模型分片，不能仅凭参数名称为严格的张量并行。 |
| 小Transformer训练 | 两个底层回归入口保留 `--gpu_groups "0,1;2,3" --tensor_parallel_size 2`。但 `--fold_gpu_ids` 的并行折worker固定单卡；需要每折TP时，应移除该折并行选项，按原训练器的分组/TP流程运行，重新安排训练卡和作业依赖。 |
| 候选生成或在线评分 | 原评测底层有自己的GPU分组及生成/评分设备配置，需要针对实际OOM环节调整。当前统一分片启动器会给每个任务只暴露一张卡，不会因传入总卡数增加而自动把一个任务变成多卡。 |

统一Bash/Python入口目前没有通用的 `--tensor_parallel_size` 覆盖项，也不会在OOM后自动重试TP。需要上述特殊安排时，以 `--dry_run` 输出的底层命令为起点，单独运行对应已有Python入口，并把同组卡从其他工作的卡池中排除。这里说明的是现有能力与调整位置，不表示默认38卡脚本已经自动支持任意DP/TP混合调度。

#### 3.2.7 结果查看、运行日志与中断恢复

**（1）查看七任务结果与三类信息的汇总**

每组七个数据集的评测结果保存在以下目录，`{模型名}` 使用3.2.4列出的文本或隐藏向量完整目录名：

```text
internal_time_series/results/eval/ablation_1_tokens/Qwen3-8B/{数据集}_12_0.8/{模型名}/
```

目录内保留各任务原生的 `summary.jsonl`、`steps.jsonl`、`metrics.csv` 和逐N明细，单卡题目分片在 `.parts/partXX/` 下。结果包含候选文本、步骤与评分，不额外输出全部token的隐藏向量或大评分矩阵。

文本、隐藏向量和已存在的3.1 token prob结果汇总到：

```text
internal_time_series/results/eval/ablation_1_tokens/Qwen3-8B/information_12_0.8_comparison/comparison.csv
```

汇总保留原指标列，并增加数据集、signal与指标来源文件。prob来源固定为3.1默认的 `results/eval/ablation_2/Qwen3-8B/`；若该位置没有结果，不会补造一组prob观测。本表不自动计算显著性，也不自动判定哪种信号更好。比较准确率时应对齐同一数据集、N值、合分方式和候选集合；若文本分支补生成过候选，应结合 `candidate_cache_sources.json` 核对其与旧prob结果的可比范围。

需要单独刷新汇总时运行：

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage report
```

**（2）按日志定位等待与失败原因**

| 日志位置，相对于 `internal_time_series/` | 内容 |
| --- | --- |
| `results/eval/logs/ablation_1_tokens_pipeline/{时间与进程号}/text_pipeline.log` | 文本训练、文本评测的阶段日志及实际GPU领取记录。 |
| 同目录的 `hidden_pipeline.log` | 隐藏向量构造、训练、评测的阶段日志。 |
| `results/eval/logs/ablation_1_tokens_information_32gpu/{时间与进程号}/` | 每个Python阶段的详细作业日志，包括 `forward_shard*.log`、`train_text.log`、`train_hidden_states.log`、各评测分片日志及候选来源记录；不同阶段会创建各自目录。 |
| 各模型训练目录中的 `fold_*/parallel_train.log` | 每折实际设备、训练曲线、早停与失败信息。 |

`32gpu` 是Python模块和详细日志路径保留的历史名称，实际卡数以启动参数和日志为准。任一后台流程失败，完整Bash会中止另一条流程；Python阶段进程负责清理自己的工作进程并释放锁。中断后先查看失败分片的日志，再恢复，避免反复启动同一个OOM配置。

**（3）恢复时保持数据身份和评测布局一致**

| 中断位置或调整内容 | 恢复方式 |
| --- | --- |
| 隐藏向量构造中断 | 重跑同一完整Bash或 `--stage forward`。已提交样本保留，恢复时继续原worker分区；即使可用GPU数变化，也可以用新卡池调度剩余分区。完整 `samples.jsonl` 存在的分片会跳过。 |
| 某组模型已完成最终训练 | 入口核对 `metrics.json`、配置及根checkpoint后跳过该组训练；原模型资产仍需可访问。 |
| 交叉验证或最终重训未完成 | 当前文本/隐藏向量组在缺少最终 `metrics.json` 时，会重新执行该组交叉验证与最终重训；不承诺从某折的中间epoch继续。 |
| 相同评测分片布局中断 | 重跑原配置，沿用原入口resume和已完成候选。实际物理卡编号可以变化，题目范围、模型和评测参数应保持一致。 |
| 从旧32卡布局改为38卡，或修改七项评测分片数 | 训练数据与已完成模型可继续使用；为新评测指定新的 `--eval_root`，保留旧 `.parts`，避免将不同题目范围的同名分片混用。 |
| 更换轨迹、tokenizer、特征模型或训练设置 | 使用与新配置对应的数据、训练和评测目录；程序的一致性检查报错时，先核对差异，不直接删除校验记录继续写旧结果。 |

只改变CPU压缩线程数或可用卡池，不改变隐藏向量的计算定义。默认按块校验原生向量字节，旧格式数据仍可读取；训练源数据、问题分组及监督端点也保持一致。本节本地检查验证了参数解析、GPU计划、两条Bash依赖、候选共享和无损存取，未完成目标服务器上8192/40960长度的38卡实测。实际速度、CPU等待、内存/显存、压缩率与准确率差异，以正式运行日志和结果为准。

### 3.3 Transformer四个输入维度的逐维消融

本节检查主实验中四个输入维度各自提供了多少额外帮助。完整模型在每个推理步骤读取当前置信度、局部置信度标准差、局部置信度斜率和归一化结束位置。本次分别删除其中一列，训练四个三维输入模型，再与1.4.2第一组四维完整模型比较。

四组均复用 **Qwen3-8B、`original 12/0.8`、构造长度8192的5040条训练轨迹**，保留原回答、phase边界、Monte Carlo正确率标签和问题分组。训练超参数、损失、五折模型选择与最终重训规则沿用主实验，唯一的模型结构变化是输入投影由 `Linear(4, 384)` 改为 `Linear(3, 384)`。每组减少384个输入连接权重，后续Transformer和输出头不变。

评测复用已经生成的候选回答与token熵缓存，使用 `original 12/0.8`、长度上限40960的七个任务，不重新生成回答、不重新运行大模型提取熵，也不重新构造训练数据。缓存不完整时程序停止。评测仍会从已有token和熵恢复原算法的phase边界，并用各组新checkpoint重新评分。

#### 3.3.1 环境、已有数据与四组输入

在1.1所述的Linux服务器和Python环境中运行，**所有命令都从 `internal_time_series` 仓库上一级目录执行**。完整同步本节新增的 `ablation/ablation_4/`，以及仓库已有的 `scripts/transformer_bon/`、主实验评测代码、GPQA、BBH和NaturalPlan代码。启动入口还复用 `scripts/run_phase_count_ablation.py` 的缓存核对函数和 `ablation/ablation_2/run_prob_32gpu.py` 的主实验参数检查，因此请完整更新仓库。

本节使用的文件如下。模型、训练数据、主实验checkpoint和评测缓存需在服务器已有；更新代码不会下载或生成这些资产。

| 项目 | 默认位置与用途 |
| --- | --- |
| 已有训练数据 | `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/steps_labeled_1-5040.jsonl`，实际5040条。 |
| 四维主实验训练目录 | `internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/`。需有 `best_model.pt`、`metrics.json` 和 `split_manifest.json`。 |
| 主实验可恢复配置 | 上述目录的 `resume_config.json` 若存在，会读取其中记录的训练设置；没有时，读取 `metrics.json` 并沿用原训练入口默认值。 |
| Qwen3-8B目录 | `/mnt/wangchenglong/models/Qwen3-8B`；评测读取同一份tokenizer恢复步骤与phase，不运行生成或熵模型。 |
| 已有评测缓存根目录 | `internal_time_series/results/eval/best_of_n_prms/Qwen3-8B/`，包含七个 `{数据集名}_12_0.8` 目录。 |

四份训练代码均为独立入口，保留原 `dpfold` 训练代码的命令行参数与默认值，支持每折分卡和断点恢复。

| 删除的维度 | 模型实际接收的三列，顺序如下 | 训练Python |
| --- | --- | --- |
| 当前置信度 `conf` | 局部标准差、局部斜率、结束位置 | `ablation/ablation_4/1_train_transformer_without_conf.py` |
| 局部标准差 `local_conf_std` | 当前置信度、局部斜率、结束位置 | `ablation/ablation_4/1_train_transformer_without_local_conf_std.py` |
| 局部斜率 `local_conf_slope` | 当前置信度、局部标准差、结束位置 | `ablation/ablation_4/1_train_transformer_without_local_conf_slope.py` |
| 结束位置 `normalized_position` | 当前置信度、局部标准差、局部斜率 | `ablation/ablation_4/1_train_transformer_without_normalized_position.py` |

删除某一列只改变送入模型的输入。例如，删除当前置信度时，标准差和斜率仍由原始置信度计算；删除结束位置时，Transformer内部的步骤序号正弦位置编码仍保留。CSV中的原辅助信息列也保留。因此，本节衡量的是一列在另外三列存在时的额外贡献。

#### 3.3.2 先检查已有数据和运行计划

先打印训练和评测命令，不加载模型、不复制文件、不启动GPU任务：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --dry_run
```

再核对训练数据、主实验配置与五折划分，以及七个任务的全部候选和熵缓存：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --stage preflight
```

检查要求每道评测题已有8份候选，问题、标准答案、候选编号、token概率和熵能够一一对应。默认先查找1.4.2原始配置模型目录中的缓存；没有完整的两类文件时，再查找旧缓存目录 `Qwen3-8B_deepscaler5000_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_5000_r0.25_1e-6_b1`。已有文件内容不完整或与题库不匹配时会报错，不自动更换候选或补生成。

| 任务 | 每个缓存源目录中需要的文件 |
| --- | --- |
| `aime`、`math` | `.generation_tmp.jsonl`、`.token_entropies.jsonl` |
| `gpqa_diamond`、`logical_deduction_five_objects`、`causal_judgement` | `.bon_generation.jsonl`、`.bon_token_entropies.jsonl` |
| `calendar`、`meeting` | `.staging/.bon_generation.jsonl`、`.bon_token_entropies.jsonl` |

路径不同时，可以在下面任一命令后使用 `--input_file`、`--reference_train_dir`、`--cache_root`、`--train_root`、`--eval_root` 覆盖。`--reference_train_dir` 指向含主实验checkpoint和指标的完整目录；`--cache_root` 指向七个数据集目录的上一级。模型目录通过 `MODEL_PATH=/实际路径/Qwen3-8B` 或 `--model_path` 修改。若缓存最后一级名称不同，使用 `--source_folder 实际缓存文件夹名`。

例如，先检查另一处缓存和模型：

```bash
MODEL_PATH=/srv/models/Qwen3-8B bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --stage preflight --cache_root /srv/results/best_of_n_prms/Qwen3-8B
```

自定义路径后，后续各阶段使用同样的覆盖参数。`preflight`只核对已有文件和配置，不测量实际GPU显存或吞吐。

#### 3.3.3 四组并行五折训练：每折一张GPU

训练使用物理GPU `0～19`，四组同时启动，每组五折并行，每折独占一张卡。各组五折结束后，按原代码取最佳轮数的中位数，在该组完整训练/验证数据池上重新训练一次；最终重训使用该组第一张卡。

| 删除的维度 | fold 1 | fold 2 | fold 3 | fold 4 | fold 5 | 最终重训与独立测试 |
| --- | --- | --- | --- | --- | --- | --- |
| 当前置信度 | 0 | 1 | 2 | 3 | 4 | 0 |
| 局部标准差 | 5 | 6 | 7 | 8 | 9 | 5 |
| 局部斜率 | 10 | 11 | 12 | 13 | 14 | 10 |
| 结束位置 | 15 | 16 | 17 | 18 | 19 | 15 |

启动四组训练：

```bash
bash internal_time_series/ablation/ablation_4/train_feature_ablation.sh
```

等价的分阶段命令为：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --stage train
```

四组使用同一份训练JSONL，并强制复用主实验 `split_manifest.json` 中的独立测试集和五折问题分组。其余主要设置为：

| 参数 | 本节设置 |
| --- | --- |
| 模型 | `causal`，8层、12个注意力头、内部维度384、前馈层1536。 |
| 步骤序列位置编码长度 | `max_len=2048`，与1.4.2第一组一致；这里不是大模型生成长度。 |
| 优化 | 学习率 `1e-6`、batch size 1、dropout 0.25、weight decay `1e-3`。 |
| 损失 | 正确率数值的MSE权重0.8，步骤间ranking权重0.2，其余混合损失项权重0。 |
| 模型选择 | 五折验证损失选各折最佳轮数，再按原规则最终重训；各组不强制使用同一个停止轮数。 |
| 其余参数 | 从主实验已记录的训练配置与指标继承；未记录项保留原入口默认值，包括默认最多200轮、patience 30和随机种子42。 |

每个训练进程只看见分给它的五张卡，因此命令中的 `--fold_gpu_ids 0 1 2 3 4` 是该组内部编号。例如，第二组对应物理GPU `5、6、7、8、9`，最终重训内部GPU 0对应物理GPU 5。

四组结果共同保存在：

```text
internal_time_series/results/train/ablation_4/12_0.8_8192/Qwen3-8B/
```

其下四个目录分别为：

```text
Qwen3-8B_5000_12_0.8_8192_transformer_without_conf/
Qwen3-8B_5000_12_0.8_8192_transformer_without_local_conf_std/
Qwen3-8B_5000_12_0.8_8192_transformer_without_local_conf_slope/
Qwen3-8B_5000_12_0.8_8192_transformer_without_normalized_position/
```

每个目录保留原来的 `fold_1/`～`fold_5/`、`best_model.pt`、`metrics.json`、`test_predictions.csv`、`feature_importance.csv`、曲线和恢复状态文件。后续Best-of-N加载各组根目录最终重训的checkpoint，不分别评测五个fold。

当前使用固定分卡，不是动态任务队列。五折训练最多同时使用20张卡，GPU `20～31`在这一阶段没有安排任务；某折先结束后，其GPU不会自动接手其他任务。各组可以独立进入自己的最终重训，但完整入口仍等待四组训练、测试全部完成后才开始Best-of-N评测。若四组都处于最终重训阶段，主要计算卡为GPU `0、5、10、15`。

#### 3.3.4 复用已有候选，使用GPU 0～31评测

四组训练完成后，先把相同候选和熵缓存复制到各组独立评测目录：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --stage prepare
```

默认共28个评测目录、56个缓存文件。这里只复制候选与熵，不复制旧模型的分数和指标；复制前检查磁盘容量，已有本次缓存会核对来源后保留。原文件始终保留在源目录。

然后开始评测：

```bash
bash internal_time_series/ablation/ablation_4/eval_feature_ablation.sh
```

评测入口本身也会完成缓存核对和复制，因此无需重复手动准备。四个模型按“删除当前置信度、删除标准差、删除斜率、删除结束位置”的顺序运行；每组同时评测七个任务，全部成功后才启动下一组。每组使用物理GPU `0～31`：

| 任务 | 物理GPU | DP份数 | TP |
| --- | --- | --- | --- |
| AIME | 0～1 | 2 | 1 |
| MATH | 2～11 | 10 | 1 |
| GPQA Diamond | 12～15 | 4 | 1 |
| calendar | 16～19 | 4 | 1 |
| meeting | 20～25 | 6 | 1 |
| logical_deduction_five_objects | 26～28 | 3 | 1 |
| causal_judgement | 29～31 | 3 | 1 |

各任务TP均沿用主实验的1，单卡复制评分模型以分摊候选打分，不将多个GPU合成一个更大的评分模型。每卡评分batch上限128，其余生成侧参数仅用于读取和核对既有缓存；新增runtime禁止补生成和大模型熵计算。

| 评测项目 | 本节设置 |
| --- | --- |
| 候选模型与数量 | 已有Qwen3-8B thinking回答，每题8份。 |
| 划分 | `original`，目标12个phase，熵阈值0.8。 |
| 长度 | 沿用主实验的 `max_tokens=40960`、`max_model_len=40960`。 |
| Best-of-N | `N=1、2、4、8`。 |
| 阶段分数汇总 | 保留 `product、min、mean、last` 四种方式，各组逐项比较。 |
| 判题 | 数学、GPQA、BBH和NaturalPlan分别沿用原入口的答案解析、判题和指标格式。 |

数学任务使用新增 `ablation/ablation_4/3_best_of_n_feature_ablation.py`；其余任务复用原GPQA、BBH、NaturalPlan入口，通过 `--bon_legacy_script_path` 或 `--legacy_script_path` 指向 `ablation/ablation_4/runtime.py`。该runtime根据各组训练指标里的三个特征名选择对应输入，并严格加载该组checkpoint和归一化参数，不改变判题、phase合分或候选选择规则。

#### 3.3.5 一次运行全部流程与恢复

如果3.3已经在运行，需要补跑1.7.5，保持本节原进程继续运行，另开终端执行 `bash internal_time_series/scripts/bash/run_1_7_5_pure_losses.sh`。该入口只启动1.7.5，实时寻找空闲GPU，并在发现同卡外部进程时停止自己的任务后重新排队；无需联合启动或重启3.3。原固定分卡进程不会读取1.7.5占卡记录，启动瞬间仍可能发生显存竞争，适用范围与恢复方式见1.7.5。

确认GPU `0～31`均可供本节使用后，也可以直接依次完成“检查→四组并行训练→复制缓存→四组评测→汇总”：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh
```

训练全部完成后才进入评测，因此不会让评测任务与尚未结束的训练争用GPU。四组训练中的任何一组失败，入口会停止同批其他训练任务并返回错误；评测中任何任务失败，也会停止该组其余任务，保留已写出的恢复状态和结果。

中断后重跑同一命令即可。已有完整checkpoint和指标的训练组在核对维度、超参数和问题划分后跳过；未完成的组自动传入原训练代码的 `--resume`，复用已完成fold并继续epoch或最终重训。评测继续使用原入口的resume行为，保留已完成的候选分数。

只运行其中一组时，使用 `--variants` 指定删除的特征名；GPU编号仍按3.3.3和3.3.4的固定表分配，不把后面的组重新排到GPU 0。例如：

```bash
bash internal_time_series/ablation/ablation_4/train_feature_ablation.sh --variants local_conf_std
bash internal_time_series/ablation/ablation_4/eval_feature_ablation.sh --variants local_conf_std
```

只评测一个任务时，可以在评测命令末尾加 `--tasks aime` 等参数。更换训练数据、划分清单、模型或缓存来源时，使用对应的新训练和评测输出目录，避免将不同实验的恢复状态混用。

#### 3.3.6 结果、对照汇总与日志

各任务的原生结果保存在：

```text
internal_time_series/results/eval/ablation_4/Qwen3-8B/{数据集名}_12_0.8/{对应三维模型目录名}/
```

查看目录中的 `metrics.csv`；GPQA和BBH等任务还会保留自己的 `metrics.json` 及其他原有产物。全部评测后自动汇总，也可单独执行：

```bash
bash internal_time_series/ablation/ablation_4/run_feature_ablation_12_0.8_8192_40960_32gpu.sh --stage report
```

汇总目录为：

```text
internal_time_series/results/eval/ablation_4/Qwen3-8B/feature_ablation_comparison/
```

| 文件 | 怎样查看 |
| --- | --- |
| `training_comparison.csv` | 完整模型与四个消融模型在独立测试集上的RMSE、MAE、相关性和排序准确率，直接读取各自训练指标。 |
| `best_of_n.csv` | 各任务、N值、汇总方式下的原始正确率。完整七任务、五种模型时为560行。 |
| `accuracy_comparison.csv` | 四组分别对完整模型的比较，共448行；最后一列为“消融组正确率减完整模型正确率”，单位为百分点，负数表示去掉该维度后本次效果下降。 |
| `status.json` | 汇总是否完整，以及缺失的训练指标或评测结果。缺失项不补成0，汇总不完整时命令返回错误。 |

完整模型对照只读取 `1.4.2` 第一组原始配置对应的新目录，即 `{数据集名}_12_0.8/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/metrics.csv`。使用其指标前会检查该目录的候选与本次共同来源一致。旧目录可以作为候选和熵的来源，但旧评分模型的指标不会被当作本次完整模型对照。

先比较同一个任务、N值和汇总方式下的结果；不要给不同消融组分别挑选最有利的汇总方式。`N=1`时各组只有同一份候选可选，其答案正确率应一致。某个维度去掉后差异很小，只能说明它在其余输入存在时额外贡献有限；本节汇总不自动计算统计显著性。

日志保存在 `internal_time_series/results/eval/logs/ablation_4/{时间戳与进程号}/`：四组训练总日志分别为 `conf.log`、`local_conf_std.log`、`local_conf_slope.log`、`normalized_position.log`，其中包含带 `Fold` 编号的各折训练输出；每折单独的曲线与恢复文件位于各训练目录的 `fold_*/`；评测日志位于本次日志目录的 `{删除的特征名}/{数据集名}.log`。

本节代码在本地核对训练入口保留范围、GPU分配、候选缓存复用、三维checkpoint加载、评分与结果汇总。小样本CPU检查不代表已完成正式5040条训练或32卡40960长度评测；实际显存、耗时和消融结论以目标服务器运行结果为准。

评测同样使用固定任务分区：某任务先结束后，空出的GPU不会自动帮助其他任务或提前运行下一组模型。因此，表中GPU编号表示分配范围，不表示这些卡在整个阶段都持续高利用率。当前代码没有改变batch size、训练损失或TP来提高占用。

#### 3.3.7 更新代码与核对完整性

服务器在仓库上一级目录更新本节代码：

```bash
git -C internal_time_series pull --ff-only origin main
```

`ablation/ablation_4/`包含四份独立训练Python、三维评分runtime、数学评测入口、统一运行Python、三个Bash入口和代码依赖清单 `required_files.json`。清单同时列出本节依赖的共享Python、测试和根README；不要只下载三个Bash或四份训练代码。`__pycache__`和 `.pyc`属于Python运行时自动生成的缓存，不作为实验源码发布。

更新后，先执行3.3.2的 `--dry_run` 和 `--stage preflight`，再按顺序启动训练、评测或完整流程。已有训练数据、评测候选、熵缓存和模型权重继续使用服务器上的文件，本次代码更新不会重新生成它们。

> **实验运行顺序到此结束。以下内容用于按需理解、修改或恢复命令，不是需要接着执行的任务。**

## 4 构造训练数据代码的参数说明

### 4.1 命令修改与断点续跑

#### Bash的三条命令各做什么

一个Bash包含三条命令：先生成回答，判断每个回答的正确性，再对推理前缀做 Monte Carlo 标注。恢复前先分清自己停在哪一条命令；修改实验时，也只改对应的那条命令。普通 Bash 的三步如下，拆分与合并在 4.3 介绍。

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
| `--model_path` | 本机模型绝对路径 | 生成模型和 tokenizer 来源，标注阶段也须改为同一模型；跨系列切换见 4.2。 |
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

### 4.2 更换模型系列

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

### 4.3 sharded：人工把标注分给多台服务器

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

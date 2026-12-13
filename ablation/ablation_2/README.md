# 状态建模粒度消融：token vs step

只运行 prob、复用 Qwen3-8B 的 `12_0.8_8192` 训练数据，并使用32张 GPU 评测七个 `40960` 长度任务时，请先阅读 [对应的运行说明](RUN_PROB_32GPU.md)。它提供一条完整启动命令，也说明为什么 batch size 为1的训练不能直接占满32张卡。

这是一条独立的 token 状态建模分支。原有 `build_data`、`scripts` 及四个评测仓库的旧入口均不修改。训练、数据构造及数学评测从 `internal_time_series` 根目录执行；服务器依赖沿用原实验环境。

## 实验约定

- 一条训练样本仍是一条完整响应。输入从 `[num_steps,4]` 改为 `[num_tokens,4]`：逐 token 信号、最近三个 token 的标准差、同窗口斜率、归一化 token 结束位置。同时保留原 `bidirectional` 选项及其中心窗口定义；主消融应显式指定 `--transformer_type causal`。
- 保留原 `steps_labeled.jsonl` 中已有的 Monte Carlo 标签。仅在对应 step 前缀的最后一个 token 监督；没有标签的位置由 mask 排除，不能把未标注位置当作零标签。不会把 phase 标签广播到所有 tokens。
- prob 使用原始未截断 softmax 下实际生成 token 的概率。logit 使用当前 `build_data/7_...py` 的归一化 log probability 定义（不是原始 pre-softmax logit）；entropy 使用同一参考函数的温度、top-p 和 top-k 定义。默认提取参数为 `1.0 / 1.0 / 0`，与现有多信号 forward 默认值相同。历史旧定义数据不能混用。
- 不重划已有训练 phase，不进行 attention token 剪枝，不补充密集标签。监督端点通过整段文本的 token offsets 精确映射，排除端点后的双换行；不采用最后一个 step 的单词数近似。
- 评测仍按原算法划分 phase，取 phase 端点的 token 分数，再计算原有 product/min/mean/last。step 结构及 benchmark 的评分、候选抽样和报告逻辑继续复用。
- 三个训练入口分别复用用户指定的三个原始 trainer。优化器、硬标签规则（MC 为零/非零）、各入口损失常量、多来源采样、分组划分、交叉验证、最终重训、指标和 checkpoint 键保持其原始行为。相同 signal/不同来源可以混合；不同信号分别训练。

## 文件与入口

| 用途 | 文件 |
|---|---|
| 构造三种 token 数据 | `1_forward_token_multi_signal.py` |
| 连续值回归，保留原 DP+TP 参数 | `2_train_transformer_token_regress_phase_correctness_with_hybrid_loss_kfold_tp.py` |
| 硬标签，单 logit 标量头 | `2_train_transformer_token_predict_hard_phase_correctness_scalar_value_head.py` |
| 硬标签，双 logit 分类头 | `2_train_transformer_token_predict_hard_phase_correctness_binary_classification_head.py` |
| 数学，原始 prob 路径 | `3_best_of_n_token_prob.py` |
| 数学，选择 prob/logit/entropy | `3_best_of_n_token_multi_signal.py` |
| 公共评测模块 | `transformer_bon_ablation_2/` |

四个新 benchmark 入口：

```text
GPQA/baselines/run_transformer_bon_ablation_2_multi_signal.py
LiveCodeBench/run_transformer_bon_ablation_2_multi_signal.py
BBH/run_transformer_bon_ablation_2_multi_signal.py
NaturalPlan/run_transformer_bon_ablation_2_multi_signal.py
```

这四个入口沿用各自 `run_transformer_bon_multi_signal.py` 的全部参数和输出约定，只注入 token 服务。GPQA、BBH、LiveCodeBench 用 `--bon_transformer_signal prob|logit|entropy`；NaturalPlan 支持 `--transformer_signal` 及其 `--bon_` 别名，`--benchmark calendar|meeting|trip` 不变。指定 token checkpoint 及其训练 metrics，使用独立评测输出目录。若旧命令显式传了旧的 `legacy_script_path`，应去掉该覆盖，让新入口自动选择 token runtime。

## 1. 数据构造

传入同一生成分片的原始 `summary.jsonl` 和**带标签的** `steps_labeled.jsonl`。二者必须按行对应，脚本还会核对题目与 sample_idx。不要仅传没有标签的 `steps.jsonl` 后直接开始训练。

```bash
python ablation/ablation_2/1_forward_token_multi_signal.py --summary_jsonl data/train/deepscaler_phases/Qwen3-8B/shard0_total40/summary.jsonl --step_jsonl data/train/deepscaler_phases/Qwen3-8B/shard0_total40/steps_labeled.jsonl --model_path /path/to/Qwen3-8B --output_dir /path/to/token_data/shard0 --gpus '0,1;2,3' --tensor_parallel_size 2 --temperature 1.0 --top_p 1.0 --top_k 0 --gzip
```

DP 分组用分号，组内多 GPU 使用单进程 Transformers device-map 模型分片，与参考脚本的非分布式 fallback 一致；并非 torchrun/NCCL TP。每条轨迹只运行一次 backbone，三种信号共用其结果。词表投影按 `--logit_chunk_size`（默认32）分块，无 `[T,V]` 常驻 logits、attention 矩阵或额外 attention 剪枝 forward。

输出仅三份数据：`tokens_labeled_prob.jsonl[.gz]`、`tokens_labeled_logit.jsonl[.gz]`、`tokens_labeled_entropy.jsonl[.gz]`，以及一个运行 manifest。每行示意：

```json
{
  "schema": "token_phase_v1",
  "signal": "prob",
  "sample_idx": 0,
  "problem": "...",
  "gold_answer": "...",
  "token_offset": 0,
  "token_values": [0.8, 0.9, 0.7, 0.6],
  "step_token_ends": [2, 4],
  "labels": [{"token_index": 3, "step_idx": 1, "value": 0.875}],
  "steps": [{"step": "..."}, {"step": "...", "step_prospective_correctness": 0.875}]
}
```

token_index 和 step_idx 从0开始，step_token_ends 是 exclusive end。原轨迹其他元数据、steps 字段也保留；signal_parameters 记录提取口径。只存所选单一信号的 float32 数组，不保存每个 token 的字典/文本、不重复保存三种信号数组。原数据的哈希用于保持 source split 的样本身份，允许三个信号复用同一 split manifest。

中断后以相同参数加 `--resume`。每个 worker 保留三份分片并按记录恢复；如果中断恰好造成三份分片记录数不同或 JSON 尾行损坏，脚本报错而不静默错位，可删除对应 worker 的 `.part{rank}_*` 三个文件后继续。成功后按输入顺序流式合并并清理 worker 分片。final 文件已存在时不覆盖。

多个原始分片可以分别 forward 后作为训练 `--input_files`；同一来源的多个分片应先合并为一个信号文件，再指定一个 source_name。直接按行连接同一种信号的 JSONL 即可；gzip 支持连接的 gzip members。

## 2. 训练

示例是 prob 回归；训练 logit/entropy 时更换输入文件和独立输出目录。保留与 step 对照相同的模型尺寸、学习率、损失、数据划分等配置。

```bash
python ablation/ablation_2/2_train_transformer_token_regress_phase_correctness_with_hybrid_loss_kfold_tp.py --input_files /path/to/token_data/tokens_labeled_prob.jsonl.gz --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 65536 --transformer_type causal --weight_decay 1e-3 --dropout 0.25 --lr 1e-6 --batch_size 1 --output_dir /path/to/train/token_prob
```

回归入口保留 `--gpu_groups '0,1;2,3' --tensor_parallel_size 2`，全局 batch_size 语义与原 TP trainer 相同。分类入口分别换为上表两个 `2_train_` 文件，沿用各自原分类 trainer 的 CLI，不额外引入 TP 参数。

训练参数默认值沿用原入口；唯一容量调整：未传 `--max_len` 时为65536，避免把 step 长度上限误用于 token。显式传入的值保持原意；它是位置编码容量，不是截断开关。不要用裁剪轨迹或删除后续标签来解决长度问题。

原有训练输出文件名和指标字段保留，metrics 另记 `state_granularity=token`、signal、signal_parameters、position_mode。`step_idx/num_steps` 在 token 诊断行中代表 token 状态索引/数量，附加 `token_index/original_step_idx` 说明原始监督 step。`window_dataset.csv` **仅写监督端点**，避免完整 token 表膨胀为数千万行；模型输入依然含全部 tokens。标准化统计采用逐轨迹合并，不拼接全部特征；元数据只在读取时生成，避免每个 token 一个 Python 字典。默认不启用原有 step 删除过滤器，该选项在 token 消融中会明确报错；零标签占比等轨迹级过滤仍沿用原逻辑。

默认相对位置仍使用完整响应长度作为分母，与离线 step 模式一致；因而不宣称它可以无分布变化地在线使用。

## 3. Best-of-N

数学原始 prob 路径保持 `scripts/3_best_of_n_via_phases_scores_qwen.py` 的参数和结果文件名：

```bash
python ablation/ablation_2/3_best_of_n_token_prob.py --input_json /path/to/math.json --model_path /path/to/Qwen3-8B --checkpoint_path /path/to/train/token_prob/best_model.pt --training_metrics_json /path/to/train/token_prob/metrics.json --output_dir /path/to/eval/token_prob --N 8 --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 1
```

数学多信号路径对应仓库实际的 `scripts/3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py`，可选择三个信号：

```bash
python ablation/ablation_2/3_best_of_n_token_multi_signal.py --input_json /path/to/math.json --model_path /path/to/Qwen3-8B --checkpoint_path /path/to/train/token_entropy/best_model.pt --training_metrics_json /path/to/train/token_entropy/metrics.json --output_dir /path/to/eval/token_entropy --N 8 --transformer_signal entropy --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 1
```

数学多信号的后缀文件名沿用原实现：`summary_entropy.jsonl`、`steps_entropy.jsonl`、`metrics_entropy.csv` 等；单 checkpoint 只评分选择的信号，不生成其他信号的重复 prepared 文件。四仓库共享服务同样只准备选中信号。checkpoint 信号/状态粒度/提取参数不一致、误用旧 step prepared 缓存时明确报错。需要多个信号或不同生成长度评测时各用独立目录，可复制原始 generation 缓存，不能复制 step prepared/旧评分；不同长度的 token prepared 也不能直接混用。

三个训练头都能评测：标量头输出 sigmoid，双类别头通过最终仿射层差值精确等价地计算 softmax 正类概率。final summary/steps 保持原 step 级结构和各 benchmark 原输出协议，不写逐 token 分数大表；逐 token 数值只留在中间 prepared 缓存。

长轨迹首先用 batch_size/scoring_batch_size=1，再按显存增加。小 Transformer 使用 SDPA 与 implicit causal attention，不创建显式 `[T,T]` 掩码；全局注意力计算量仍随长度平方增长，没有通过降采样、滑窗或截断改变消融含义。实际 CUDA kernel、GPU 显存和速度需在目标环境测量，本机没有 CUDA/vLLM，未宣称已验证完整大模型生成或多 GPU 性能。

## 检查

```bash
python ablation/ablation_2/tests/run_smoke.py
python -m unittest discover -s ablation/ablation_2/tests -v
```

测试覆盖局部特征、分隔符和跨边界 token 对齐、零标签与未标注区分、参考信号数值、一次 backbone forward、SDPA 输出和梯度一致性。真实小模型 checkpoint 重载和 BoN 服务评分测试使用 `tmp/ablation2_smoke/{regression,scalar,binary}` 中的 smoke 训练结果；没有这些结果时对应测试明确 skip。vLLM 缺失时只为离线 helper 导入使用测试 stub，不代表验证了 vLLM 生成。

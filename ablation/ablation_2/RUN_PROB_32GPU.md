# 在原服务器运行 prob 的 token 与 step 对比

已有的 step 模型先把一个推理步骤内的 token 概率取平均，再判断推理是否还有希望得到正确答案。本次让模型直接观察每个 token 的概率，比较这种更细的输入能否帮助它选出更好的回答。原来的题目、phase 划分、续写标注和训练损失保持一致。例如，一个 phase 的最后一步原来标为“8次续写中有6次答对”，新模型仍然只在这个位置学习0.75，不给 phase 内所有 token 复制这个标签。

数据构造恢复使用原来的 `1_forward_token_multi_signal.py`：一次 forward 同时保留 prob、logit、entropy 三种 token 数据。本次只取其中的 prob 数据训练和评测，另外两份数据也保留下来。默认使用 README 中的 Linux 环境，以及 `/mnt/wangchenglong/models/Qwen3-8B`。本机只做了小规模 CPU 检查；32张卡上的实际速度和显存占用需要在服务器运行后测量。

## 先运行哪条命令

激活原来的 `internal_time_series` Python 环境，完整同步代码，终端停在 **internal_time_series 文件夹的上一级**。默认需要物理编号0～31的32张 GPU 都可见。执行：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh
```

这一条命令会依次检查文件、用原脚本构造三种 token 信号数据、只取 prob 训练模型，然后并发评测七个数据集，最后汇总已有的 step 结果和新的 token 结果。启动脚本会自动定位仓库，不依赖手动修改代码中的路径。

如果希望先看清楚会启动什么任务，而不真正加载模型，可以执行：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --dry_run
```

如果模型实际保存在另一个目录，只覆盖模型路径即可：

```bash
MODEL_PATH=/实际模型目录/Qwen3-8B bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh
```

## 它会读取哪些已有文件

训练数据来自 `data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/` 下的 `shard0_total40` 到 `shard4_total40`。每份需要一对 `summary.jsonl` 和 `steps_labeled.jsonl`，每份1008条，总计5040条。这里沿用实验名称中的“5000”，不会擅自删掉40条。

基准训练目录默认是：

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/
Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

上面两行表示一个完整路径。目录中需要 `best_model.pt` 和 `metrics.json`。启动前会读取真实的训练记录，检查模型尺寸、学习率、每批样本数和五折设置，避免仅凭目录名认定参数相同。如果该目录保存了 `split_manifest.json`，还会直接沿用其中的问题分组；没有时使用原程序相同的分组方法和随机种子。构造完成后还会检查两种模型使用的有效轨迹数和问题组数是否一致，不一致会在开始长时间训练前停止。

评测题目来自 `internal_time_series/deepscaler/data/test/` 下对应的七份 JSON。BBH 的任务名沿用仓库拼写 `causal_judgement`。

## GPU 如何分配

数据构造时，五个原始分片并发调用原来的多信号 forward 脚本，依次分配7、7、6、6、6张 GPU，共使用0～31号卡，TP=1。每张卡独立加载 Qwen3-8B，按原脚本的方式处理不同轨迹。每条轨迹的一次大模型前向同时提取 prob、logit、entropy；不改变原脚本的信号计算方式。构造后按原始分片顺序分别合并三种文件，训练命令只读取 prob 文件。

训练时需要保持原来的“每批只有1条轨迹”。如果把这一条轨迹分给32份模型副本，大部分卡没有数据可算；如果为了占满32张卡而把每批改为32条，又会改变本次对照的训练设置。因此五个独立的验证折同时放在 GPU 0～4上训练，各折使用原来的随机种子。五折完成后，仍按原方法选择训练轮数和学习率安排，在 GPU 0上完成最终重训。不会为了让显卡看起来忙碌而重复训练同一个模型，也不会把轨迹切短。

评测时，七个数据集并发运行，默认分配如下。每个任务内部的大模型生成、必要的熵计算和小 Transformer 评分均使用完整模型副本处理不同回答，不拆分模型参数；也就是 TP=1。

| 数据集 | 物理 GPU |
| --- | --- |
| aime | 0、1 |
| math | 2～11 |
| gpqa_diamond | 12～15 |
| calendar | 16～19 |
| meeting | 20～25 |
| logical_deduction_five_objects | 26～28 |
| causal_judgement | 29～31 |

这是一份初始分配，不保证七个任务同时结束。可用 `--eval_gpu_counts 2,10,4,4,6,3,3` 调整七组各占多少卡，但总数必须等于 `--gpus` 给出的卡数。每张卡一次默认评分一条完整 token 轨迹，先控制40960长度下的显存；这个评分批量不改变训练的 batch size。确认目标机器显存充足后，可通过 `--scoring_batch_size 2` 增加每卡评分批量。

## 哪些训练参数保持一致

模型仍为8层、隐藏维度384、12个注意力头、前馈维度1536、dropout 0.25；学习率1e-6、weight decay 1e-3、每批1条轨迹，损失为0.8倍分值误差加0.2倍排序损失。训练上限、提前停止、梯度裁剪、随机种子等读取基准的 `metrics.json`。训练时会先把输入各通道按训练部分的均值和标准差变换，验证和测试不参与这些统计。

**位置容量是必要的例外：原来的2048按 step 数计数，新模型按 token 数计数，改成40960。** 这只扩展固定的位置编码，不增加可学习参数。训练轨迹仍然来自原来8192长度的数据，评测允许最长40960；不会把 token 轨迹截成2048来冒充相同设置。

最终评测保持 `original` phase 算法、12个目标 phase、熵阈值0.8，生成与上下文上限均为40960。每题最多8个候选，沿用原程序比较 N=1、2、4、8，并分别保留 product、min、mean、last 四种合分方法。

## 如何复用原来的回答，避免重新生成

对比两个模型时，最好让它们从同一批候选中选答案。脚本先查找七个 `{数据集}_12_0.8` 目录下，基准 checkpoint 的生成和熵缓存；也兼容 README 过去复用的旧生成目录。只复制生成与熵文件，不复制旧 step 特征或旧评分。Linux 文件系统支持时使用可独立修改的快速复制，不会用可能连带改动源文件的硬链接。

如果候选和熵缓存完整，新评测直接读取候选中的 token 概率与缓存熵，不再对回答执行一遍 Qwen 前向。没有缓存时，默认会按原参数补齐生成或熵计算，并在日志中记录缓存是否可用。若希望严格要求已有候选，缺少任何任务的生成缓存就停止，执行：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --cache_mode required
```

同样的随机种子并不能单独证明两次生成的候选完全相同。若发生了重新生成，应结合日志中的缓存来源判断是否属于严格的同候选比较。

## 中断后怎么继续

重复原命令即可。forward 沿用原多信号脚本的 `--resume`，已完整生成三种文件的分片会跳过，最后按原始分片顺序合并。若某个分片只生成了部分最终文件，或三种信号的中间记录不一致，程序会停止并指出目录，需要先按原脚本的要求修复该分片，不能把它当作完整数据继续训练。训练按完整的 fold 恢复，已完成的 fold 不重训；中断在某个 fold 中间时，该 fold 从头开始。五折最终重训中断时，重训阶段也从头开始，不把半成品当成最终 checkpoint。评测使用原程序的缓存恢复机制。

若输入文件、训练参数或 GPU 分配发生变化，不能盲目沿用旧的中间文件；相关检查会报出不匹配项。修正后继续原实验，或通过 `--token_data`、`--train_dir`、`--eval_root` 指定新的输出位置。

也可分阶段运行：

```bash
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage preflight
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage forward
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage train
bash internal_time_series/ablation/ablation_2/run_prob_12_0.8_8192_40960_32gpu.sh --stage eval
```

## 结果保存在哪里

- token 数据：在 `data/train/deepscaler_phases_12_0.8_8192_token_prob/Qwen3-8B/` 中保留各原始分片的三种信号文件，并分别合并为 `tokens_labeled_1-5040_prob.jsonl.gz`、`tokens_labeled_1-5040_logit.jsonl.gz`、`tokens_labeled_1-5040_entropy.jsonl.gz`。目录名和 prob 文件路径沿用上一版，后续训练仍只读取 prob 文件。
- 训练结果：`results/train/ablation_2/12_0.8_8192/Qwen3-8B/` 下名称含 `transformer_token_prob` 的目录。
- 七组评测：`results/eval/ablation_2/Qwen3-8B/{数据集}_12_0.8/` 下相应模型目录。
- 总运行日志：`results/eval/logs/ablation_2_prob_32gpu/{时间与进程号}/`，包含数据构造、训练及七份数据集日志。各折还分别有 `fold_*/parallel_train.log`。
- 对比汇总：`results/eval/ablation_2/Qwen3-8B/prob_12_0.8_comparison/`。`accuracy_comparison.csv` 按数据集、N值和合分方法列出 step、token 准确率及百分点差；缺少的旧 step 结果留空，不补成0。`结果说明.txt` 解释这些列的意义和比较范围。原始结果的列也保存在 `comparison.csv`。

这些默认路径都位于 `internal_time_series` 内。脚本不会覆盖或重训已有的 step 基准 checkpoint；只有 token 结果准备完成后，才从实际存在的旧结果中读取对照数值。

## 本地检查与服务器检查的区别

代码自带 CPU 小样本检查，用于验证 token 与标签位置、七个评测入口的参数、并发任务分配、缓存路径和训练流程。它们不能证明真实8192/40960长度在目标 GPU 上的显存和速度。正式运行前可先用 `--dry_run` 和 `--stage preflight` 核对路径；正式运行中的日志才是判断实际性能和实验结果的依据。

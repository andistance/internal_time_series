# 在38张卡上运行 token 级信息来源对比

本次让小 Transformer 分别读取文本 token 的词嵌入和 Qwen3-8B 最后一层的隐藏向量，比较两种信息对回答选择的影响。两组按 token 顺序建模，使用已有 phase 终点的 Monte Carlo 正确率监督。

训练沿用 Qwen3-8B 已生成的 `original 12/0.8`、长度上限8192的五个分片，共5040条。评测覆盖 aime、math、gpqa_diamond、calendar、meeting、logical_deduction_five_objects、causal_judgement，采用 `original 12/0.8`、长度上限40960、每题8个候选，比较 N 为1、2、4、8。

## 启动完整实验

使用项目根 README 1.1 中的 Linux、Conda 和 CUDA 环境。激活环境，将终端停在 `internal_time_series` 的上一级目录，执行以下命令。

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh
```

默认使用物理 GPU 0～37，模型路径为 `/mnt/wangchenglong/models/Qwen3-8B`。入口检查输入与参考训练配置后，同时启动文本训练与隐藏向量构造。各模型训练完成即可开始对应评测。旧的 `32gpu.sh` 入口会转发到新的 `38gpu.sh`，同样默认使用38张卡；Python 模块、日志目录和本文的历史文件名保留，以兼容已有引用。模型放在其他位置时可以指定以下环境变量。

```bash
MODEL_PATH=/实际模型目录/Qwen3-8B bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh
```

查看实际命令和 GPU 分配可以使用 `--dry_run`，该选项直接打印计划。

## 已有文件与训练设置

原始训练数据位于 `internal_time_series/data/train/deepscaler_phases_12_0.8_8192/Qwen3-8B/`，包含 `shard0_total40` 到 `shard4_total40`。各分片需有同批次的 `summary.jsonl` 和 `steps_labeled.jsonl`，每份1008条。文本训练读取同目录的 `steps_labeled_1-5040.jsonl`。文件缺失时会调用已有合并脚本，已有文件会逐条核对来源。

参考 checkpoint 目录如下，其中需要 `best_model.pt` 和 `metrics.json`。存在 `split_manifest.json` 时，两组训练均复用它。

```text
internal_time_series/results/train/phase_predict/12_0.8_8192/Qwen3-8B/Qwen3-8B_5000_12_0.8_8192_transformer_prob_multi_dim_causal_hybrid_a0.8_p0.2_l8_h12_d384_dffn1536_r0.25_1e-6_b1/
```

训练器从其记录读取训练上限、早停条件、梯度裁剪、warmup、随机种子与划分设置。主要配置为 causal、8层、12头、维度384、前馈维度1536、dropout 0.25、学习率1e-6、batch size 1、weight decay 1e-3，以及 `0.8 × MSE + 0.2 × ranking_loss`。

两组位置编码容量均设为65536，以覆盖40960长度和文本分支的 prompt。训练回答仍来自8192数据，这一容量对应固定的正弦位置编码。

## GPU 分配与并行方式

启动时，GPU 0～4训练文本模型，其余33张卡同时构造五个分片的隐藏向量。各卡加载完整模型，处理不同轨迹，TP为1。

| 分片 | 物理 GPU |
|---|---|
| shard0 | 5～11 |
| shard1 | 12～18 |
| shard2 | 19～25 |
| shard3 | 26～31 |
| shard4 | 32～37 |

隐藏向量构造完成后，在5～9号卡训练隐藏向量模型。文本模型完成训练后进入文本评测，隐藏向量模型完成训练后进入隐藏向量评测。各组先完成五折交叉验证，再分别在0号卡和5号卡最终重训，每次更新的 batch size 为1。

评测时，每个进程负责一个题目分片，从共享的 GPU 池领取一张空闲卡。训练和构造进程持有的卡由进程锁保护。5～9号卡在隐藏向量模型训练完成前为其预留。生成、熵计算、现场隐藏向量提取和小模型评分均为单卡，TP为1。

| 数据集 | 每组模型的题目分片数 |
|---|---|
| aime | 2 |
| math | 12 |
| gpqa_diamond | 5 |
| calendar | 5 |
| meeting | 7 |
| logical_deduction_five_objects | 4 |
| causal_judgement | 3 |

文本与隐藏向量评测分别提交各自的38个分片，共76个单卡任务，空闲卡可以继续领取下一项工作。隐藏向量评测使用同一题目分片的文本候选与熵缓存，缓存准备完成即可开始。全部分片完成后，合并逐候选结果，再由原评测代码重新计算完整数据集的候选抽样和 Best-of-N 指标。

可使用 `--eval_gpu_counts 2,12,5,5,7,4,3` 调整七任务的分片数量，七项之和应等于 `--gpus` 给出的卡数。完整 Bash 流程动态分配实际 GPU。单独执行 eval 阶段时，保留原先按数据集分配 GPU 的方式。`--scoring_batch_size` 默认1，控制每张卡的小模型评分批量。

Bash 启动两条后台流程，分别推进文本训练到评测，以及隐藏向量构造到训练再到评测。任一流程失败会中止另一条流程，Python 阶段进程负责清理自己的工作进程并释放 GPU 锁。完整运行的两条总日志位于 `results/eval/logs/ablation_1_tokens_pipeline/{时间与进程号}/` 下的 `text_pipeline.log` 和 `hidden_pipeline.log`。

## 候选与存储

默认 `--cache_mode auto` 优先读取原 step 基准七个 `{数据集}_12_0.8` 目录中的生成、熵缓存，也兼容旧的 `Qwen3-8B_deepscaler5000_...` 目录名。缓存会按题目分配给单卡进程。GPQA、BBH保留原编号，数学任务在分片内使用局部编号，合并时恢复全局编号。

旧缓存缺少候选时，文本分支按原入口补齐，隐藏向量分支共享补齐后的候选。`--cache_mode required` 要求存在基准候选缓存，`--cache_mode off` 跳过基准缓存，两组仍共享本次文本分支生成的候选。已有隐藏向量候选与文本发生冲突时，会指出冲突文件。缓存来源记入当次日志目录的 `candidate_cache_sources.json`。

训练隐藏向量使用原生 BF16 和无损压缩块。默认 `balanced` 优先使用已有的 zstandard 包，否则使用标准库 zlib。服务器可按需执行 `python -m pip install zstandard`。`--compression smallest` 启用已有脚本中更耗时的压缩搜索。实际压缩比需要测量，预检查会根据 token 数估计原始 BF16 大小。

合并只修改索引的相对路径，压缩向量保留在原分片文件中。评测时向量在各卡上现场计算，评分后释放，结果目录保存文本、token ID、phase结构和原评测结果。

隐藏向量存取采用以下优化。

- GPU 进程只解析自己负责的原始行，通过文件偏移读取，避免重复解析整份输入。
- 前一条轨迹在后台压缩和保存时，主线程可以计算下一条轨迹。队列最多保留前后两条 CPU 向量，压缩线程默认每卡2个，可用 `--compression_workers` 调整。
- 位重排使用8×8位矩阵运算，避免展开成8倍大小的位数组，旧压缩块可继续读取。
- 压缩块复用编解码器和文件句柄，张量内容写入完成后再提交该样本的索引行。
- 训练直接解压到输入数组的向量区域，在线评测直接完成原生向量到 FP32 输入区域的转换，减少完整大数组的临时复制。

每个构造工作进程会打印 `forward_wall_seconds`、`save_wall_seconds` 和 `io_wait_seconds`。它们分别记录前向、后台保存以及主线程等待保存的时间。后台工作与前向可能重叠，三项时间应结合总处理耗时阅读。`io_wait_seconds` 可以用于观察保存是否拖慢了前向进度。

## 分阶段运行与恢复

以下命令均从仓库上一级目录执行。

```bash
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage preflight
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage forward
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage train
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage eval
bash internal_time_series/ablation/ablation_1_tokens/run_information_12_0.8_8192_40960_38gpu.sh --stage report
```

`--signals text` 或 `--signals hidden_states` 可选择单组训练或评测。显式指定阶段时，执行该阶段。默认的两组完整运行使用上述 Bash 流水线。隐藏向量构造沿用 resume，已有数据可以继续读取，恢复时保留原数据分区并适配当前的 GPU 池。已完成最终训练的模型通过配置核对后跳过，最终结果产生前中断的训练组在重跑 train 时重新开始交叉验证。评测沿用各入口的 resume，复用已完成候选。分片记录了输入和模型校验，更换模型或题目后应使用相应的新结果目录。

已有隐藏向量数据与训练结果可以在38卡配置下复用。评测的分片数量已从32调整为38；如果旧32卡评测已产生 `.parts` 目录，使用 `--eval_root` 指定新的评测根目录，再运行38卡评测，避免把不同题目范围的分片混合。训练数据、checkpoint 和旧评测结果仍保留在原位置。

## 输出

以下路径相对于 `internal_time_series`。

```text
data/train/deepscaler_phases_12_0.8_8192_token_hidden_states/Qwen3-8B/
results/train/ablation_1_tokens/12_0.8_8192/Qwen3-8B/{模型名}/
results/eval/ablation_1_tokens/Qwen3-8B/{数据集}_12_0.8/{模型名}/
results/eval/ablation_1_tokens/Qwen3-8B/information_12_0.8_comparison/comparison.csv
results/eval/logs/ablation_1_tokens_information_32gpu/{运行时间与进程号}/
```

每个评测目录保留原生 `summary.jsonl`、`steps.jsonl`、`metrics.csv` 和逐 N 明细，单卡分片在 `.parts/partXX/` 下。汇总表收集文本、隐藏向量及已存在的 token prob 结果，保留原指标列。缺少某组结果时，该组尚无可比较的观测。

本地检查覆盖命令参数、38卡分配、缓存编号转换、压缩索引合并和七个数据集的原生指标汇总。真实8192/40960长度的速度、显存和压缩比以服务器运行结果为准。

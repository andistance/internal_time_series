# 信息提取消融：文本、最后一层 hidden states 与置信度

本次5040条 `12_0.8_8192` 数据、两组 token 模型训练及七数据集40960长度评测的完整运行入口见 [38卡运行说明](RUN_INFORMATION_32GPU.md)。新的 Bash 入口以 `38gpu.sh` 结尾，旧 `32gpu.sh` 入口继续兼容，默认 GPU 均为0～37。

本目录新增文本与 hidden-state 两个 token 级模型分支，原有 `scripts`、`build_data`、`ablation/ablation_2` 和四个 benchmark 的旧入口不修改。代码复用原有训练损失、来源采样、按题目分组、CV/最终重训，以及 benchmark 的候选生成、答案判分和报告逻辑。

## 模型与监督

- 文本：直接读取原 `steps_labeled*.jsonl`。使用原生成模型的 tokenizer 构造题目 prompt 和响应 IDs；冻结预训练 token embedding，经过可训练 LayerNorm/投影后进入原有小型 Transformer。不会加载大模型进行文本训练 forward；只按需读取 embedding 的 safetensors 张量。额外保留同样的相对响应进度，prompt 位置的进度为0。
- Hidden：冻结原生成模型，保存 backbone 最终输出、`lm_head` 之前、**处理完当前响应 token 后**的表示。训练时按当前样本解压并读取全部响应 token，LayerNorm/投影后进入同一 Transformer，附加相对响应进度。只加载当前 batch 的高维数组。
- 文本含 prompt 的上下文位置，hidden 向量已经条件化于 prompt。两者都保持 token 粒度；hidden 状态不再手工计算置信度的标准差/斜率。
- 监督复用原 MC 标签；文本端点索引为 `prompt_length + response_endpoint - 1`，hidden 为 `response_endpoint - 1`。未标注 token 和全部 prompt token 不参与损失，不向 phase 内所有 tokens 广播标签。
- 每个分支分别提供回归、标量头硬分类、双类别头硬分类三入口。硬标签仍为 MC 零/非零；损失常量沿用各自原 trainer，没有统一改写成某个新权重。
- Transformer 层数、宽度、头数等原参数均保留。输入适配层参数不同，metrics 单独记录可训练参数、冻结 embedding 参数及包含外部 embedding 的 PRM 参数总数。冻结的特征提取大模型资源仍需另行报告。

## 入口清单

```text
1_forward_token_hidden_states.py
2_train_text_regress_phase_correctness_with_hybrid_loss_kfold_tp.py
2_train_text_predict_hard_phase_correctness_scalar_value_head.py
2_train_text_predict_hard_phase_correctness_binary_classification_head.py
2_train_hidden_states_regress_phase_correctness_with_hybrid_loss_kfold_tp.py
2_train_hidden_states_predict_hard_phase_correctness_scalar_value_head.py
2_train_hidden_states_predict_hard_phase_correctness_binary_classification_head.py
3_best_of_n_text_tokens.py
3_best_of_n_hidden_states_tokens.py
transformer_bon_ablation_1_tokens/
    text/                  # 独立 runtime、配置与 CLI
    hidden_states/         # 独立 runtime、配置与 CLI
```

四个仓库各新增两个入口，统一使用 `_ablation_1_tokens.py` 后缀：

```text
GPQA/baselines/run_text_transformer_bon_ablation_1_tokens.py
GPQA/baselines/run_hidden_states_transformer_bon_ablation_1_tokens.py
LiveCodeBench/run_text_transformer_bon_ablation_1_tokens.py
LiveCodeBench/run_hidden_states_transformer_bon_ablation_1_tokens.py
BBH/run_text_transformer_bon_ablation_1_tokens.py
BBH/run_hidden_states_transformer_bon_ablation_1_tokens.py
NaturalPlan/run_text_transformer_bon_ablation_1_tokens.py
NaturalPlan/run_hidden_states_transformer_bon_ablation_1_tokens.py
```

除8个薄入口外，新增实现全部位于本目录；共享的数值 attention/文本 token 对齐工具从已有 ablation_2 导入，未修改它们。迁移到服务器时请同时携带原 scripts、build_data 和 ablation_2 依赖。

## 1. 提前提取并无损保存 hidden

从仓库根目录运行，依赖原实验的 PyTorch、Transformers、safetensors、NumPy；压缩默认只需 Python 标准库，安装 `zstandard` 后自动增加 Zstd 支持。

```bash
python ablation/ablation_1_tokens/1_forward_token_hidden_states.py --summary_jsonl data/train/deepscaler_phases/Qwen3-8B/shard0_total40/summary.jsonl --step_jsonl data/train/deepscaler_phases/Qwen3-8B/shard0_total40/steps_labeled.jsonl --model_path /models/Qwen3-8B --output_dir /data/hidden/shard0 --gpus '0,1;2,3' --tensor_parallel_size 2 --dtype bfloat16 --compression smallest
```

summary 和带标签的 steps 必须是同一分片，按行匹配题目与 sample_idx。脚本不采样新文本、不生成新 MC 标签、不计算 attention 剪枝、不补写 synthetic `</think>`。若有保存的原始 prompt/response IDs，则直接使用；否则按参考脚本重建 prompt 并对完整响应 tokenize。响应的全体 token 参与状态建模。

DP 分组用分号。组内使用 Transformers `device_map=auto` 分片，与参考 forward 的非分布式 fallback 一致，不能当作 torchrun/NCCL TP。大模型使用 AutoModel backbone，不计算词表 logits，不返回所有层或 attention 矩阵。每条响应一次 backbone forward。

### 压缩格式

```text
hidden/shard0/
    manifest.json
    samples.jsonl
    samples_worker0.jsonl
    worker0_00000.hsc
    worker0_00001.hsc
    ...
```

`manifest.json` 保存模型权重 SHA256、config/tokenizer/template 校验、输入文件身份、提取配置与 hidden 定义。权重按块计算强校验，首次读取有额外 I/O，进程内复用校验结果。

`samples.jsonl` 每行保存原题目/steps/标签、原始 token IDs、精确 step token end，以及一个小型 hidden 描述符：

```json
{
  "sample_idx": 0,
  "prompt_token_ids": [1, 2],
  "response_token_ids": [3, 4, 5],
  "labels": [{"token_index": 2, "step_idx": 1, "value": 0.875}],
  "hidden": {
    "schema": "hidden_native_chunks_v1",
    "dtype": "bfloat16",
    "dim": 4096,
    "tokens": 3,
    "chunks": [{"file": "worker0_00000.hsc", "offset": 0, "length": 1234, "codec": "lzma", "transform": "bitshuffle", "rows": 3, "sha256": "..."}]
  }
}
```

`.hsc` 保存独立压缩块，不保存 JSON 浮点列表。默认压缩块约2 MiB原始字节，分片目标1 GiB，可通过 `--chunk_mib/--shard_mib` 调整。分片很小而单块较大时，单块可超过分片目标。

- `balanced`（默认）：bitshuffle 后使用 Zstd level3；没有 zstandard 时用 zlib level3，同时与裸块比较，避免不可压缩块膨胀。
- `smallest`：每块比较 byte shuffle、bitshuffle、逐 token 位模式 XOR+shuffle，再分别尝试 Zstd level19（或 zlib9）、LZMA6 extreme，并保留实际最小的一种及裸块候选。写入明显更慢；不保证所有可能编码中的理论最小体积。
- 所有转换都可逆。直接保存 native FP16/BF16/FP32/FP64 字节，没有 FP32→FP16 转换、量化、PCA、池化或丢 token。每块解压后核对原始字节 SHA256，BF16、NaN、Inf 和负零的位模式也保留。
- 训练按索引独立解压当前样本的块，不需要将全部 hsc 解压到磁盘或放入内存。存储比率必须在真实 hidden 样本上测量；小型测试模型的比率不能代表 Qwen3-8B。

构造时会重叠下一条前向和上一条向量的压缩保存，默认每个 GPU 进程使用2个压缩线程，最多保留前后两条 CPU 向量。`--compression_workers` 可调整线程数。训练按块直接解压到输入数组，在线评测也减少了完整 FP32 中间数组的复制。压缩格式及其位重排布局与已有数据兼容。

中断后使用相同模型和输入加 `--resume`。恢复时保留原数据分区，GPU池和压缩线程数可调整。完整样本以索引行提交，损坏的末尾索引行可修复，之前的坏行不会被忽略。未提交的压缩块可能成为孤立数据，因此频繁强杀可能留下少量额外磁盘占用。最终 `samples.jsonl` 用临时文件合并后原子提交。

## 2. 文本训练：直接读取原 JSONL

```bash
python ablation/ablation_1_tokens/2_train_text_regress_phase_correctness_with_hybrid_loss_kfold_tp.py --input_files data/train/deepscaler_phases/Qwen3-8B/steps_labeled_5000.jsonl --source_names Qwen3-8B --representation_model_path /models/Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 65536 --transformer_type causal --dropout 0.25 --lr 1e-6 --weight_decay 1e-3 --batch_size 1 --output_dir /results/text_regression
```

原 JSONL 不需要改写，没有 full_output 时按 `\n\n` 拼接原 steps，和 MC 前缀的构造一致。使用原完整轨迹中的 token offsets 对齐，不能将每个 step 单独 tokenize 后拼接。新模型相关参数为：

- `--representation_model_path`：文本必须提供，指向原生成模型/tokenizer；只从 safetensors 加载 embedding 张量，不实例化整个 LLM。
- `--embedding_path`：可选，提供只含 `weight` 的外部 safetensors。tensor 必须与所选 tokenizer 对应。保存其 SHA256，评测时检查一致性。
- `--embedding_residency cpu|gpu`：默认CPU，避免复制整个大词表 embedding 到每个 GPU；按当前 batch 查表后转入小模型。GPU模式更快但每个 DP replica 可能额外常驻完整 embedding 表。
- `--prompt_format qwen|plain`、`--enable_thinking`、`--representation_trust_remote_code`：按原数据生成配置设置。

冻结 embedding 不写入每个 fold 的 checkpoint，源模型文件或外部 embedding 是评测依赖。输入 LayerNorm、投影和进度投影参与训练，Transformer 主干和输出头沿用原结构。

## 3. Hidden 训练：读取压缩数据索引

```bash
python ablation/ablation_1_tokens/2_train_hidden_states_regress_phase_correctness_with_hybrid_loss_kfold_tp.py --input_files /data/hidden/shard0/samples.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 65536 --transformer_type causal --dropout 0.25 --lr 1e-6 --weight_decay 1e-3 --batch_size 1 --output_dir /results/hidden_regression
```

模型路径、native dtype 和维度从 manifest/样本描述符读取。训练不加载大模型，也不进行大模型 forward。多个来源保留原 `--input_files/--source_names` 行为；同次训练的 hidden 来源必须使用相同的特征模型和提取定义。数据读取是 lazy 的，创建 DataLoader 不会提前解压整个数据集。

两个分支各换成相应 scalar/binary 文件即可训练分类版本。回归入口保留原 `--gpu_groups '0,1;2,3' --tensor_parallel_size 2` 及全局 batch_size 语义；分类入口沿用原分类代码的单模型参数，不额外宣称支持训练 TP。

两个回归入口支持与原 `kford_dpfold.py` 相同的 `--fold_gpu_ids` 参数。它按折的顺序接收可见 GPU 编号，每折启动一个独立进程。重复编号会让这些折在同一张卡上同时训练。例如，在原训练命令中加入以下参数，即可选择对应的五折运行方式。

```bash
# 五折分别使用五张可见卡。
--use_group_kfold --num_folds 5 --fold_gpu_ids 0 1 2 3 4

# 第一、二折共用可见卡0，第三、四、五折共用可见卡1。
--use_group_kfold --num_folds 5 --fold_gpu_ids 0 0 1 1 1

# 五折都在同一张可见卡上同时训练。
--use_group_kfold --num_folds 5 --fold_gpu_ids 0 0 0 0 0
```

编号遵循 `CUDA_VISIBLE_DEVICES` 的顺序。例如，设置 `CUDA_VISIBLE_DEVICES=6,7` 后，参数中的 `0` 对应物理卡6，`1` 对应物理卡7。省略 `--fold_gpu_ids` 时，沿用串行交叉验证。并行时每折在指定单卡上训练完整模型，每折的 batch size、随机种子、分组和训练设置沿用原流程。原 `--gpu_groups` 与 `--tensor_parallel_size` 控制最终重训阶段的布局，默认在第一张可见卡上重训。

各折完成后，按原折序汇总验证预测、最佳轮数和学习率安排，再执行最终重训和独立测试。每折的过程日志保存在 `fold_*/parallel_train.log`。同卡并行时，各进程的模型、优化器与当前批次共同占用该卡显存，实际可并行的折数取决于模型和序列长度。隐藏向量仍按当前样本读取，进程之间仅传递样本标识和配置。

原训练文件名和指标协议保留，metrics 附加 adapter、signal、state_granularity 和参数统计。两条分支默认使用相同的相对响应进度；回归入口的原 `--position_mode absolute` 仍保留，以8192为分母并裁剪到[0,1]，评测自动跟随训练元数据。分类入口沿用原相对进度设定。不做跨全数据集的向量标准化，归一化由输入 LayerNorm 学习。`window_dataset.csv` 只输出监督端点；`step_idx/num_steps` 在这些诊断行里表示 token 状态索引/数量，并附加 original_step_idx。`conf/local_conf_std/local_conf_slope` 保留原列名但为空，避免误称向量信号为置信度。

permutation feature importance 仍输出原文件/指标列，分组改为 content 与 normalized_position；content 对每条轨迹的响应向量/token 顺序整体置乱，prompt 保持不变。原“删除短低置信度 step”没有文本/hidden 定义，因此显式报错；轨迹级零标签过滤仍保留。

没有显式传 `--max_len` 时容量默认65536；这是位置编码容量，不是截断。文本长度包含 prompt。数据 split 身份使用原记录哈希，可在三类信息之间复用同一 split manifest；请保持来源命名及轨迹集合一致。

## 4. 数学 Best-of-N

```bash
python ablation/ablation_1_tokens/3_best_of_n_text_tokens.py --input_json /data/math.json --model_path /models/Qwen3-8B --checkpoint_path /results/text_regression/best_model.pt --training_metrics_json /results/text_regression/metrics.json --output_dir /results/eval/text_math --N 8 --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 4
```

```bash
python ablation/ablation_1_tokens/3_best_of_n_hidden_states_tokens.py --input_json /data/math.json --model_path /models/Qwen3-8B --checkpoint_path /results/hidden_regression/best_model.pt --training_metrics_json /results/hidden_regression/metrics.json --output_dir /results/eval/hidden_math --N 8 --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 4 --hidden_forward_batch_size 1
```

数学入口保留原 `3_best_of_n_via_phases_scores_qwen.py` 的生成、phase 参数、候选抽样、答案判分及 summary/steps/metrics.csv/details_N.csv 格式。hidden 评分的窗口额外受 `--hidden_forward_batch_size`（默认1）限制，只保留当前窗口的 hidden 数组；模型按冻结源权重 teacher forcing，评分后释放数组，不产生评测 hidden 文件。使用较大窗口前应测量内存/显存。

文本评分不运行大模型来提取输入；但为保持原熵划 phase 算法，若没有现成熵/phase 缓存，仍需要原来的熵计算阶段。hidden 评测的 phase 熵提取和最终表示提取属于不同阶段，可能各有一次 backbone forward；大模型分别释放，不同时常驻两份。hidden 现场提取只使用 AutoModel backbone，不计算词表 logits。

## 5. 四个 benchmark 入口

把原 benchmark 命令的入口换成上表对应 text/hidden_states 文件，并指定相应 token checkpoint/metrics 及独立输出目录即可。参数名和原 benchmark 判分/报告不变：

- GPQA、BBH、LiveCodeBench：`--bon_transformer_signal text` 或 `hidden_states` 可省略，所选入口已有对应默认值。
- NaturalPlan：`--benchmark calendar|meeting|trip`，支持 `--transformer_signal` 和 `--bon_transformer_signal` 别名。
- 原生成、TP/DP、phase、缓存恢复参数保留。不要启用 confidence token 剪枝。
- 模型搬到其他路径时，可传 `--bon_representation_model_path`（NaturalPlan也支持不带bon前缀）和可选 `--bon_embedding_path`。数学入口使用不带bon前缀的同名选项。
- 同一候选池可复用 generation 文本/token缓存；不要复制旧 step/confidence prepared 或旧评分。不要显式覆盖成旧 `legacy_script_path`。

共用服务仍由原 engine 调度。磁盘 prepared 仅保存 token IDs、文本和 phase 结构，不保存 hidden；hidden 评分逐候选提取并立即评分，批次结束或服务关闭时释放大模型。三种训练头均可评测，双类别头通过最后一层仿射差值精确转换为正类概率。

特征模型配置/权重、tokenizer/template、embedding 和 hidden native dtype 均检查与训练一致。强校验首次加载会增加 I/O，但不会将整个权重文件读入内存。小模型仍使用全局 token attention 与隐式 causal mask；计算量随序列长度平方增长，压缩存储不会消除长序列训练的显存/算力需求。

## 本地验证

```bash
python ablation/ablation_1_tokens/tests/run_smoke.py
python -m unittest discover -s ablation/ablation_1_tokens/tests -v
```

smoke 在 `tmp/ablation1_smoke` 创建一个本地小型真实 Llama 模型和24条合成轨迹，执行真实 hidden forward/压缩，然后跑六个 trainer 的两折CV、重训和测试。单测覆盖 native BF16/FP16/FP32/FP64 字节往返、向量提取位置、冻结embedding、lazy读取、跨模态split一致性、六个 checkpoint 和 BoN 服务评分。

本机仅CPU，无CUDA/vLLM；大规模Qwen数据压缩率、完整vLLM生成、GPU显存/速度与多GPU路径需要在目标服务器测量。测试中的小模型不用于代表真实实验效果或资源消耗。

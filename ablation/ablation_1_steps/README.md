这个实验比较文本、最后一层 hidden states 和置信度三种信息来源，并把小型 Transformer 看到的每个状态统一为一个 step。本目录补充文本和 hidden states 两个分支。原来的置信度实验、token 实验和四个评测仓库的旧入口都保持原样。

训练直接复用已有文件：文本读取原来的 `steps_labeled*.jsonl`，hidden states 读取 token 实验已经保存的 `samples.jsonl`、`manifest.json` 和 `.hsc` 分片。本目录没有新增 forward 数据构造脚本。

假设一条回答有三个 step，分别包含 20、30、10 个 token。文本分支先查冻结的预训练词向量表，把这三组向量分别取均值；hidden 分支对保存的三组最后一层向量分别取均值。两者都先取均值，再经过可训练的 LayerNorm、维度投影和原有 Transformer。这里的均值会丢掉 step 内部的细节，这是本次状态粒度实验的定义；原始 token 文件不会被改写。

文本分支还把题目 prompt 的词向量取均值，作为序列开头的一个上下文状态。因此，每条文本输入是 `[1+step数, D+1]`，hidden 输入是 `[step数, D+1]`。D 是原模型表示的宽度，最后一列保存该 step 末尾在完整响应中的 token 进度。文本中的上下文状态进度为 0，不参与监督。hidden 向量本身已包含题目上下文，因此不用再加入这个状态。

token 到 step 的归属沿用原置信度代码的字符重叠规则：一个 token 跨越多个 step 时，只分配给重叠最多的 step，相同时分给较早的 step。只包含分隔符或没有字符宽度的 token 不进入均值。某个 step 完全没有可对齐 token 时明确报错，避免悄悄删除 step。

监督仍来自原来的 phase 端点标签。继续上面的假设例子，如果只有 step 1 和 step 3 带 MC 标签，就只在这两个 step 的输出上计算损失；step 2 和文本的 prompt 状态不参与损失。回归沿用原软标签，两个硬分类入口仍按原来的 MC 零/非零规则生成标签。损失、按题目划分数据、来源采样、交叉验证和最终重训都复用对应原 trainer。相同来源命名、轨迹集合下，样本身份和划分可与 token 实验对应。

输入适配层保留 token 实验的参数结构；改变的是进入该层的序列及其长度。文本词向量继续冻结，不写入每个 fold 的 checkpoint。每个分支都有以下三个训练入口：

| 训练目标 | 文本入口 | Hidden 入口 |
| --- | --- | --- |
| 软标签回归 | `2_train_text_regress_phase_correctness_with_hybrid_loss_kfold_tp.py` | `2_train_hidden_states_regress_phase_correctness_with_hybrid_loss_kfold_tp.py` |
| 标量头硬分类 | `2_train_text_predict_hard_phase_correctness_scalar_value_head.py` | `2_train_hidden_states_predict_hard_phase_correctness_scalar_value_head.py` |
| 双类别头硬分类 | `2_train_text_predict_hard_phase_correctness_binary_classification_head.py` | `2_train_hidden_states_predict_hard_phase_correctness_binary_classification_head.py` |

在仓库根目录运行。下面的路径、模型规模和超参数只是运行示例，请替换成实际实验配置：

```bash
python ablation/ablation_1_steps/2_train_text_regress_phase_correctness_with_hybrid_loss_kfold_tp.py --input_files data/train/deepscaler_phases/Qwen3-8B/steps_labeled_5000.jsonl --source_names Qwen3-8B --representation_model_path /models/Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 65536 --transformer_type causal --dropout 0.25 --lr 1e-6 --weight_decay 1e-3 --batch_size 1 --pool_cache_dir /cache/step_text --output_dir /results/step_text_regression
```

```bash
python ablation/ablation_1_steps/2_train_hidden_states_regress_phase_correctness_with_hybrid_loss_kfold_tp.py --input_files /data/hidden/shard0/samples.jsonl --source_names Qwen3-8B --sampling_strategy proportional --selection_metric loss --loss_aggregation original --use_group_kfold --num_folds 5 --d_model 384 --nhead 12 --num_layers 8 --dim_feedforward 1536 --max_len 65536 --transformer_type causal --dropout 0.25 --lr 1e-6 --weight_decay 1e-3 --batch_size 1 --pool_cache_dir /cache/step_hidden --output_dir /results/step_hidden_regression
```

训练其他头时，替换成表中的相应入口，并使用独立输出目录。原训练参数仍由原 trainer 解析。回归保留原训练 TP/DP 参数和 batch 语义；分类沿用原分类代码支持的设备参数。没有显式指定时，`max_len` 仍沿用 token 版本的 65536；现在表示小模型的 step 状态容量，文本需多计一个 prompt 状态，不是原大模型的 token 上下文容量，也不会自动截断数据。

文本的 `--representation_model_path` 必须提供，只加载对应 tokenizer 和冻结词向量，不实例化大模型进行训练 forward。原有 `--embedding_path`、`--enable_thinking`、`--prompt_format` 等选项保留。`--embedding_residency` 仍接受原来的 `cpu|gpu` 值；本分支的均值在 CPU 上按块计算，选择 gpu 不会使完整词表常驻 GPU。

hidden 的模型路径、提取定义和 native dtype 从原 manifest 读取；可通过 `--representation_model_path` 指向同一模型的新位置。训练只需要 tokenizer 来还原 token 与 step 的对齐，不加载该大模型的参数做 forward。不同 hidden 来源必须使用相同的表示模型和提取定义。

为避免每轮训练都重新解压长序列，默认把首次算出的 FP32 step 均值写到 `output_dir/.step_pool_cache`，后续训练、交叉验证和特征重要性计算直接读取这些小文件。它们是均值缓存，不改变原始数据格式，也不包含标签、进度置乱或模型训练结果。同一信息分支的三种训练头可指定相同的 `--pool_cache_dir`，共享这些缓存；模型身份、原始 token 归属和 hidden 描述符都参与缓存键。使用 `--no_pool_cache` 可以完全关闭缓存，代价是重复查词表或解压。

首次 hidden 读取逐块解压并核验原始字节校验值，直接累计 step 均值，不在 CPU 上拼出完整 `[token数,D]` 数组。常驻的高维数据主要是当前解压块、累计均值和当前训练 batch。缓存的原始数组大小约为 `4 × step数 × D` 字节，文本再多一个 prompt 向量，另有少量文件头。例如，假设 D=4096、100 个 step，一条 hidden 轨迹缓存约 1.56 MiB；这个例子不是实际数据集的测量结果。原 `.hsc` 的实际压缩率和缓存总体积仍取决于数据。

`best_model.pt`、`metrics.json`、预测 CSV 等原训练产物命名保留。metrics 补充 `state_granularity=step`、信息来源和池化定义，评测会拒绝误用 token checkpoint。`window_dataset.csv` 继续只写带标签的端点；`state_index` 是小模型的状态下标，文本比原响应 step 下标多 1，`step_idx/num_steps` 现在表示原响应的 step 下标和数量，并保存原 token 区间。置信度专用的 CSV 列保留但为空。特征重要性仍分成内容和进度两组，只置乱响应 step，文本上下文保持不变。原来“删除短低置信度 step”的选项在这两个信息分支仍没有定义，会明确报错。

数学 Best-of-N 使用以下两个入口。候选生成、按熵划 phase、答案判分、phase 分数汇总和最终 summary/steps/metrics/details 文件沿用原数学脚本。小模型先给每个 step 打分，再按原 phase 端点取得分，之后使用原来的候选选择规则。

```bash
python ablation/ablation_1_steps/3_best_of_n_text_steps.py --input_json /data/math.json --model_path /models/Qwen3-8B --checkpoint_path /results/step_text_regression/best_model.pt --training_metrics_json /results/step_text_regression/metrics.json --output_dir /results/eval/step_text_math --N 8 --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 4
```

```bash
python ablation/ablation_1_steps/3_best_of_n_hidden_states_steps.py --input_json /data/math.json --model_path /models/Qwen3-8B --checkpoint_path /results/step_hidden_regression/best_model.pt --training_metrics_json /results/step_hidden_regression/metrics.json --output_dir /results/eval/step_hidden_math --N 8 --transformer_type causal --num_segments 8 --entropy_threshold 1.2 --max_tokens 8192 --max_model_len 10240 --value_device cuda:0 --scoring_batch_size 4 --hidden_forward_batch_size 1
```

hidden 评测读取候选文本和原 token IDs，现场调用同一冻结 backbone，提取处理完当前响应 token 后、lm_head 之前的最终向量，随即取 step 均值并评分。完成后释放临时表示，不保存评测 hidden 文件。大模型本身仍需要一次完整序列 forward 的内存/显存；step 池化减少的是小型 PRM 的序列长度，以及传到 CPU 的高维数据量。数学评分默认同时处理一个 hidden 候选，可通过 `--hidden_forward_batch_size` 控制评分窗口。

文本分支提取输入不需要大模型 forward。不过原来的按熵划 phase 流程仍保留；没有可复用熵缓存时，两个分支都还需要原来的熵计算阶段。hidden 的熵提取与最终表示提取分属不同阶段，可能各有一次 backbone forward。

四个评测仓库各新增两个入口，均以 `_ablation_1_steps.py` 结尾：

```text
GPQA/baselines/run_text_transformer_bon_ablation_1_steps.py
GPQA/baselines/run_hidden_states_transformer_bon_ablation_1_steps.py
LiveCodeBench/run_text_transformer_bon_ablation_1_steps.py
LiveCodeBench/run_hidden_states_transformer_bon_ablation_1_steps.py
BBH/run_text_transformer_bon_ablation_1_steps.py
BBH/run_hidden_states_transformer_bon_ablation_1_steps.py
NaturalPlan/run_text_transformer_bon_ablation_1_steps.py
NaturalPlan/run_hidden_states_transformer_bon_ablation_1_steps.py
```

把此前 token 实验的入口换成对应 step 文件，再指定新训练的 step checkpoint、metrics 和独立输出目录即可。GPQA、LiveCodeBench、BBH 的参数仍带 `bon_` 前缀；NaturalPlan 保留 `--benchmark calendar|meeting|trip` 以及原无前缀参数，并兼容新增参数的 `bon_` 别名。每个信息来源的三个训练头均可评测，双类别头仍通过最终仿射层两类输出的差值取得正类概率。

两条分支的服务代码位于 `transformer_bon_ablation_1_steps/text` 和 `transformer_bon_ablation_1_steps/hidden_states`。模型权重、tokenizer、模板、词向量和 hidden dtype 检查与 token 实验相同。可复用同一批候选的 generation 文本/token 缓存；请使用独立的 step prepared/结果目录，避免将 token 模型的旧评分当成新实验结果。保留原来的注意力剪枝参数接口，但这两个信息分支与此前 token 实验一样仅接受 0，使用全部响应 token 来计算 step 表示。

部署时请一并保留原 `scripts`、`build_data`、`ablation/ablation_2` 和 `ablation/ablation_1_tokens`；本目录复用其中的原训练流程、对齐工具、冻结表示读取和压缩格式。依赖沿用原实验的 PyTorch、Transformers、safetensors、NumPy、pandas、scikit-learn 等；读取 Zstd 压缩块还需安装 `zstandard`。

本地验证可运行：

```bash
python ablation/ablation_1_steps/tests/run_smoke.py
python -m unittest discover -s ablation/ablation_1_steps/tests -v
```

smoke 复用 `tmp/ablation1_smoke` 中 token 实验的本地小型真实 Llama 和 24 条合成轨迹，不重新构造 hidden 数据。执行六种 step 训练的两折交叉验证、重训和测试，再检查 step 归属、跨压缩块均值、缓存、稀疏监督、划分一致性、六种模型的 BoN/数学评分及并行前向一致性。首次使用测试夹具时，可先运行 token 目录的 `tests/run_smoke.py`。

这些检查验证代码和格式能衔接，不代表真实实验效果。本机没有 CUDA/vLLM，完整候选生成、大规模 Qwen 训练、多 GPU 运行和实际速度、内存、显存占用需在实验服务器上测量。

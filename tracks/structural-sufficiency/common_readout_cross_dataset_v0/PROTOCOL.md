# PROTOCOL — L-COMMON 跨数据集快速性能筛选 v0

- Round：`tracks/structural-sufficiency/common_readout_cross_dataset_v0/`
- 协议 id：`l-common-cross-dataset-v0`
- 参考 commit：`4441e9ecde3c2c56c725fc2da99852719e4b3659`
- 机器常量：`configs/experiment.json`（与本文件同时冻结；训练开始前提交）
- 角色：执行轮。只回答一个问题，不追加实验、不改架构、不搜索超参、不加 seed。

**唯一问题：** 在 MolLipo 上取得明显改善的 L-COMMON 共同非线性读出，能否在 PCBA 和 ZINC
上获得良好的预测性能？

## 1. 两个正式单元

| 单元 | 数据集 | 官方划分 | 指标 | 设备 |
|---|---|---|---|---|
| `PCBA-COMMON-s0` | `ogbg-molpcba` | Train 350,343 / Valid 43,793 / Test 43,793，128 任务 | OGB macro AP | `res-gpu0` |
| `ZINC-COMMON-s0` | PyG ZINC `subset=True` | Train 10,000 / Valid 1,000 / Test 1,000 | raw-y MAE | `res-gpu1` |

两个任务并行、独立进程、独立 CUDA 设备、独立输出目录与随机数状态。不重训历史基线，不追加
seed，不做超参搜索，不根据中途结果改架构。

## 2. 共同读出（唯一改变的部分）

严格继承 `common_readout_confirmation_v1/code/crc_models.py::CommonReader`：

```text
q  = SiLU(Linear(128, 128)(h))            # 带 bias
s1 = graph_sum(h)
m1 = s1 / n
m2 = graph_sum(h * h) / n
sq = graph_sum(q)
z  = concat([s1, m1, m2, sq, g, n, log1p(n)])
y  = Linear(192, n_out)(Dropout(SiLU(Linear(z_dim, 192)(z))))
```

固定：common width 128、predictor hidden 192、四个聚合通道完整保留、`n` 为真实原子数、
`g` 为各数据集历史模型使用的全部 Train-only 标准化全局描述符。读出用独立 seed-0 RNG 流
（`torch.manual_seed(0)` + `nn.Linear` 默认初始化）构造，不扰动全局 RNG。

| | PCBA | ZINC |
|---|---|---|
| local width | 128 | 64（末尾补零至 128，无学习投影） |
| global_dim | 42 | 33 |
| z_dim | 556 | 547 |
| n_out | 128（raw logits） | 1（原始尺度） |
| reader dropout | 0.10 | 0.0 |
| 读出参数量 | 148,160 | 121,921 |

不允许：原 `f`、`rho`、attention prediction head、任何性质预测旁路、消息传递、结构关系模块、
额外监督。原局部编码器全部端到端训练，不冻结。

## 3. PCBA-COMMON-s0

**局部编码器**：`lcrc_pcba_backbone_scaling_v1/code/bs_model.py::BSModel`，用
`build_model("W2", spec, norm, 128, seed=0)` 生成，随后删除 `f`、`rho`、`readout`。
宽度 atom 256 / atom_out 192 / bond 320 / bond_out 192 / stat_rank 64 / local_hidden 384 /
local 输出 128；输入 atom_feat 51、bond_feat 13、atom_scalar 9、global 42、nbr_codes 80、
path_codes 400。保留 `encode_h()` 中既有 dropout，不额外添加。不加载任何历史监督 checkpoint。

**数据**：复用 `lcrc_pcba_backbone_scaling_v1` 的数据、特征缓存、Train-only 标准化、collate、
batch order 与训练基础设施（完整官方 Train，无子采样）。冻结 seed-0 40 epoch plan
`global_plan_sha256 = 06f437299fa451e449202a990d28f3b8d101e7aec709bcd72a878c8de864b6f6`，
本轮执行其前 25 epoch。

**配方**（完整继承 W2 scratch recipe）：

| 项 | 值 |
|---|---|
| seed | 0 |
| epochs | 25 |
| batch_size | 128 |
| steps_per_epoch | 2738 |
| executed updates | 68,450 |
| schedule horizon | **40 epoch / 109,520 updates（不压缩到 25 epoch）** |
| optimizer | AdamW，betas (0.9, 0.999)，eps 1e-8 |
| peak LR / start LR / min LR | 3e-4 / 3e-5 / 1e-5 |
| warmup | 1 epoch 线性 |
| weight_decay | 1e-3 |
| gradient_clip | 5.0 |
| precision | FP32 |
| dropout | 0.10 |
| loss | observed-entry masked BCE with logits（不提前 sigmoid、不填补缺失标签） |

**评价与选择**：每 epoch 全量 Official Valid AP；按最高 Valid AP 保存 best（平局取更早
epoch）；保存 epoch 25 checkpoint。每 epoch 记录实际训练 masked BCE（online batch AP 不作
Train AP）；仅对 best 与 final 完整计算 Train AP。

## 4. ZINC-COMMON-s0

**局部编码器**：`zinc_local_relation_composition_v1/code/lc_models.py::LCRC`，用
`build_model("A", norm, seed=0)` 生成，保留 `_encode(batch)` 的 64 维 h；继承 atom108 特征、
真实物理键特征、S1 joint、S2 typed paths、原 bond mean、原原子描述符、原 Train-only
normalization、原 atom/bond masked-SSL 初始化（仅加载 `atom_encoder`/`bond_encoder`，正常微调）。
删除 `f`、`rho`，不构造 relation head，不加载历史监督权重。**不改**为 MolLipo 的 C1 特征定义，
不删除 bond mean。

**数据**：官方 PyG ZINC `subset=True` Train/Valid；重建/复用冻结 `lc_train.pt`、`lc_valid.pt`、
`lc_test.pt`（label-free）。沿用原 Train normalization，不重新拟合。

**配方**（完整继承 `lc_train.py::RECIPE`）：

| 项 | 值 |
|---|---|
| seed | 0 |
| epochs | 600 |
| batch_size | 128（valid 256） |
| steps_per_epoch | 79 |
| total updates | 47,400 |
| optimizer | AdamW，peak 1e-3，min 1e-5 |
| weight_decay | 1e-5 |
| warmup | 500 updates 线性 |
| scheduler | 历史 per-step cosine |
| gradient_clip | 5.0 |
| dropout | 0.0 |
| loss | raw-y L1 |
| 数据顺序 | `torch.Generator().manual_seed(seed + 101)`，每 epoch randperm，保留末批 |

不使用 SCS、SFD 或其他特殊训练规则。每 epoch 全量 Official Valid MAE；按最小 Valid MAE 保存
best（平局取更早 epoch）；保存 epoch 600 checkpoint；记录 best / final / last20 mean Valid MAE
以及 best / final 的完整 Train MAE。

## 5. Official Test（`EXPOSED_TEST_ENGINEERING_COMPARISON_SET`）

Test 仅用于预测性能的描述性评价。禁止用于：训练或反向传播、标准化与结构词表构建、checkpoint
选择、模型配置选择、训练轮数与后续实验决策。

执行顺序（代码强制）：

1. 训练结束，`run.json` 状态为 `COMPLETED`；
2. 用冻结的 best/final checkpoint 在 **label-free** 特征上生成 Test 预测并逐步记录 sha256；
3. 写 `analysis/selection.json` 与 `analysis/test_freeze.json`（含 checkpoint/预测哈希、
   `test_labels_read: false`、seal）；
4. 从磁盘重新校验 seal 与预测哈希，**之后**才读取官方标签；
5. best 与 final 分别报告完整 Official Test 指标。

**PCBA 标签**：复用 `lcrc_pcba_continuation_recipe_v1/code/cc_data.py::read_official_test_labels`
（官方 `raw/graph-label.csv.gz`）。必须验证：完整标签矩阵 `[437929, 128]`；原始 Train/Valid
与冻结标签缓存逐元素一致（含 NaN mask）；Test 行严格对应官方 `test_rows`；Test 有效标签为
0/1。AP 用官方 OGB Evaluator，并独立用 sklearn 逐任务 AP 复核（差值 >1e-9 视为失败）。
若标签缺失/对齐失败，明确报告阻塞，不得用其他数据或虚构指标代替。

**ZINC 标签**：复用 `zinc_local_relation_composition_v1/code/lc_test_reporting.py` 的数据路径
（`lc_test.pt` label-free 缓存 + 官方 PyG Test 标签），沿用原 Train normalization，预测冻结
后从官方 PyG ZINC Test 读取真实标签并核对顺序（预测 row 必须等于 `arange(1000)`）。

## 6. 训练前最小正确性检查

必须全部通过后才允许正式训练（`cd_checks.py`，写入 `analysis/checks_<dataset>.json`）：

1. 官方划分数目、标签、输入特征宽度；
2. 新模型局部编码器初态与各自历史 builder 逐张量一致（差异张量数必须为 0，且删除的键恰好是
   历史预测头）；
3. 相同输入、eval 模式下新旧模型进入读出前的局部状态一致；
4. `CommonReader` 与独立逐图（Python 循环、`F.linear`）参考实现一致；
5. 仅存在一个性质预测读出，不存在 `f`/`rho`/`readout` 参数，无 relation head；
6. batch 反序、原子重新编号、单图/多图计算在给定容差内一致（atol 5e-5 / rtol 2e-4）；
7. 前向、loss、反向梯度有限，优化器覆盖全部可训练参数；
8. 真实 Train batch smoke steps 后重新初始化可复现初始状态（smoke 不计入正式训练）；
9. 正式训练的 batch order（plan/plan sha）、LR schedule（40 epoch horizon / 600 epoch
   per-step cosine）与数据规模正确。

检查失败只允许修复实现错误，不允许更改研究设计。记录实际参数量与 encoder/reader 分解，
不通过增删模块凑参数。

## 7. 预算与调度

- 目标总成本 ≤ 2.2 A100 GPU-hours；硬上限 3.0；正式 GPU 阶段墙钟硬上限 2 小时
  （含预检、训练、最终评价与故障恢复）。
- 每 epoch 保存可恢复状态（optimizer、scheduler、RNG、进度）。
- 单任务提前完成时，另一块 GPU 不用于追加训练或其他实验。
- 触及上限时保留已完成 checkpoint，明确报告实际完成的 epoch/update，并按相同选择规则评价；
  截断训练不得称为完整结果。
- 不因性能差提前停止，也不因性能好延长训练。

## 8. 历史参照（只读，不重训）

PCBA（`direct_structural_computation_recurrence_v0/REPORT.md`，25 epoch prefix，seed 0）：

| 模型 | Best Valid AP | 对应 Test AP |
|---|---:|---:|
| W2（本轮主比较对象） | 0.265273 | 0.253616 |
| FIXED1 | 0.275847 | 0.257001 |
| DYNAMIC | 0.275064 | 0.262226 |

ZINC（`zinc_local_relation_composition_v1/REPORT.md` 与近期 SCS/DCC-L 结果）：

| 模型 | Seed | Best Valid MAE |
|---|---|---:|
| LCRC-A（历史） | 0 | 0.076582（对应 Test 0.066782） |
| LCRC-A（近期 SCS BASE） | 0 | 0.078903 |
| DCC-L | 0 | 0.078537 |
| DCC-L | 四 seed 均值 | 0.075990 |

本轮改变了读出结构与参数量，因此**不能**把差异单独归因于某一计算形式；历史数字与严格匹配
消融必须明确区分。不得混淆 W2 的 25 epoch prefix 与 40 epoch endpoint。

## 9. 判断标准（仅作结果整理的描述性参照）

- PCBA：Best Valid AP ≥ 0.2703 值得关注；≥ 0.2758 较强；未超过历史 W2 则没有观察到共同
  读出的正向性能信号。
- ZINC：Best Valid MAE ≤ 0.073 值得关注；≤ 0.070 较强；未优于历史 LCRC-A 则没有观察到
  共同读出的明确性能收益。
- Test 指标无论好坏完整报告，但不用于晋级决定。单 seed 结果不得宣称跨数据集泛化优势、
  结构知识复用能力或机制有效性。

## 10. 交付物

```text
PROTOCOL.md
configs/experiment.json
code/
analysis/checks.json
analysis/main_metrics.csv
analysis/summary.json
analysis/test_freeze.json
results/
REPORT.md
```

每 epoch 训练/验证曲线、best/final checkpoint、best/final 的 Train/Valid/Test 指标、PCBA
逐任务 AP 与有效任务数、ZINC 逐分子预测与绝对误差、参数量与 GPU 时间、实际执行 commit/
环境/数据/初始化 provenance 均需保存并记录 SHA256 与恢复方式。本轮结束只交付结果，不自动
追加实验。

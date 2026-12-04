# PROTOCOL — gx-ego2-output-rank-diagnostic-v0

冻结于正式训练之前（同一 commit 包含本文件、`configs/experiment.yaml`、代码与
训练前检查结果）。任务由研究者给定，本轮只做实现、正确性检查、运行与汇总；不设计新
结构编码器、不搜索超参数、不追加 seed/维度/数据集。

## 0. 问题

GX-EGO2 从每个 radius-2 局部结构提取一个 128 维根节点表示 `h_v`。本轮只问：

1. 在保留原 `CommonReader`（Sum/Mean/Second-moment/Learned nonlinear pooling + 42 维
   全图特征 + 图大小项）的条件下，局部表示可压缩到什么程度？
2. 如果删除额外全图特征与复杂聚合，只用「局部低维向量求和 + 单隐层 MLP」，能否维持
   预测性能？

本轮只测试**已有表示的低维可提取性**，不研究端到端低维表示的可学习性。

## 1. 冻结编码器与共享缓存

* 编码器：`tracks/structural-sufficiency/structural_encoder_bottleneck_v0/results/GX_EGO2_s0/checkpoint_final.pt`
  （final，不用 best，避免继承 Valid-best 的选择偏差）。
* `eval()` + `requires_grad=False` + `torch.no_grad()`；不会更新 BatchNorm running
  statistics；不会重新训练编码器。
* 对每个真实根原子 `v` 缓存 `h_v ∈ R^128`（原原子顺序），以及 atom→graph 映射、
  每图 42 维 global 特征、图大小、标签、row id、评测顺序。
* Family B 额外缓存每图 `sum_v h_v`（float64 累加）。训练可用「先求和再投影」
  （线性映射与求和可交换），但**报告用的预测一律由逐节点投影再求和的路径产生**，
  并对两条路径做数值一致性检查。
* 所有实验共享同一份缓存；缓存 sha256 写入 `analysis/cache/manifest.json`。
* 数据：Official Train 3360 / Official Valid 420，只读继承的物理隔离缓存
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  （sha256 `f737da46…`）。Official Test 从不构造、读取或评价。

**训练前必须复现**：用缓存 `h_v` + 原 checkpoint 的 reader 计算 Valid 预测，Final
Valid RMSE 必须与历史 0.6057809881 相差 ≤ 1e-6，并与 checkpoint 的
`final_predictions.npz` 逐行一致（≤1e-5）。这一条是「缓存的确实是原模型真实根状态」的
证据。

## 2. 结构

统一的无偏置可学习线性瓶颈

```
z_v = W_K h_v,   W_K ∈ R^{K×128},   K ∈ {1,4,16,128}
```

* 初始化：一个确定性正交矩阵 `O ∈ R^{128×128}`（seed `20261202`，QR + diag(R)≥0 符号
  规范化），所有 K 用 `O[:K]`；因此初始化在 K 之间是嵌套的、方式一致。
* 投影前后不加局部 MLP、激活函数或隐藏表示旁路。

### Family A（A0/A1/A4/A16/A128）：保留原 CommonReader

```
tilde_z_v = [z_v, 0, ..., 0] ∈ R^128
y_hat = CommonReader({tilde_z_v}, g_G)
```

保留 Sum / Mean / Second moment / Learned nonlinear pooling、42 维全图特征与两个图大小
项。`CommonReader` 每个 arm 都用冻结 seed-0 流**重新初始化**（同族各 arm 的 reader 初态
逐位一致），随后与 `W_K` 一起训练。

`A0`：`K=0`，所有局部表示置零（`tilde_z_v = 0`）。用于判断低维性能是否主要来自额外全图
特征；A0 没有任何瓶颈参数，预测只依赖 global 特征与图大小。

### Family B（B1/B4/B16/B128）：纯局部低维求和

```
y_hat = phi( pad_128( sum_{v∈G} z_v ) )
```

`phi` 为单隐藏层 MLP：`128 → 192 → SiLU → Dropout(0.10) → 192 → 1`，与
`CommonReader.predictor` 的隐藏宽度、激活与 dropout 一致。四个 B arm 共享同一 seed-0
初始化流（结构相同、初态逐位一致）。

禁止输入：global 特征、图大小、mean pooling、二阶矩、attention pooling、原始 128 维旁路。

**注意（写入结论）**：Family B 中线性局部投影与图级 sum pooling 可交换，因此它测量的是
pooled representation 的低秩预测能力，不是「每个局部结构具有 K 维内在语义」的独立证明。

## 3. 训练协议（9 个训练单元）

| 项目 | 值 |
|---|---|
| seed | 0（初始化流 + batch order） |
| batch size | 128（27 step/epoch） |
| epochs | 120（3240 step） |
| optimizer | AdamW，betas (0.9, 0.999)，eps 1e-8 |
| lr | 3e-4，per-step cosine 衰减至 1e-5（无 warmup） |
| weight decay | 1e-3 |
| gradient clipping | 5.0 |
| loss | 标准化目标上的 MSE |
| 评价 | 每 epoch 全量 Train/Valid；raw-target RMSE |
| 选择 | 无 early stopping、不按 Valid 调配方；Best Valid 仅描述性 |
| 训练参数 | 仅瓶颈投影 + reader/MLP |
| batch order | `np.random.default_rng(0).permutation`，复现继承流的 360-epoch sha256 `85582e73…` |

主要指标：**Final Valid RMSE** 与 **Last20 Valid RMSE**；Best Valid 只作描述性补充
（同时单独报告是否 ≤ 0.600 的历史关注坐标，不作为判定依据）。

**同族 K=128 对照**才是本轮瓶颈比较的基准；历史数字只作参照。

## 4. 正确性检查（训练前全部 PASS 才允许训练）

`python code/gord_run.py checks` → `analysis/checks_pretrain.json`

1. **cache**：换 chunk（97）整段重算两份 split，根状态最大绝对差 ≤1e-5（float32
   reassociation）、pooled 和一致；用缓存 + 原 reader 复现历史 Final Valid RMSE
   （≤1e-6）并与 checkpoint 预测逐行对齐。
2. **data**：isolated cache sha256、Train/Valid 3360/420、row id、标签、标准化、
   global 特征、无 Test 键；seed-0 batch order 复现继承的 360-epoch 哈希。
3. **encoder**：编码器参数/buffers 与 checkpoint 逐位一致，全部 `requires_grad=False`，
   处于 eval 模式；缓存与全部训练前后哈希不变。
4. **bottleneck**：每个 arm 的 `z` 恰为 `(N,K)`；Family A 的 reader 输入前 K 列等于
   `W_K h`、尾部精确为 0；Family B 的 MLP 输入等于 `pad(sum_v z_v)`、尾部精确为 0；
   在 `W_K` 零空间内的大幅扰动（scale 10）不改变预测（≤1e-4）且不改变 `z`（≤1e-5）。
5. **family_b_no_globals**：把 global 特征整块替换为 NaN 后 B 的预测逐位不变；MLP 输入
   宽度为 128；模型不含任何 global 参数/buffer。
6. **a0_independence**：把根状态替换为随机张量后 A0 的预测逐位不变，reader 输入精确为 0。
7. **gradients**：每个 arm 在真实 batch 上一步反传，所有梯度有限；K>0 时瓶颈梯度非零，
   reader 梯度非零张量数 > 0。
8. **pooled_consistency**：Family B 逐节点投影求和与「先求和再投影」在 Train/Valid 全部
   图上预测差 ≤1e-5。

失败即修实现错误后重跑，不通过改实验设计绕过。

## 5. 预算、停止与执行顺序

* 目标 0.20 A100·h，硬上限 0.30 A100·h；目标墙钟 25 分钟，硬上限 30 分钟。
* 正式训练前：A128 与 B128 各跑 3 个截断 epoch 做计时预检，外推 9×120 epoch；
  若超硬上限 → `COMPUTE_BLOCKED`，不缩短 horizon。
* 优先级：`A128, B128, A0` → `A1, A4, B1, B4` → `A16, B16`。
  每个 arm 完成即落盘；预算不足时按此顺序停止并记录未完成单元。
* 不补 seed，不追加维度/数据集，不做端到端训练，不改训练配方。

全部 9 个 arm 在**同一个进程**中按上述顺序执行（共享缓存与冻结编码器），这既缩短墙钟
也保证编码器只加载一次。

## 6. 分析

* 主表：Arm / K / Train RMSE@final / Best Valid / Final Valid / Last20 Valid /
  ΔFinal vs 同族 K=128 / GPU time。
* Family A、B 的 K–RMSE 曲线（Best/Final/Last20）与全部训练曲线。
* 相对于同族 K=128 的 Final Valid 差值 + 配对 bootstrap（2000 次，seed 1703，
  对 420 个 Valid 行重采样）；CI 只表示验证集样本重采样不确定性，不是 seed 稳定性。
* A0 vs 其他 Family A；A128 vs B128；A128 vs 历史 GX-EGO2 final。

## 7. 固定判读规则

对每个非零 K：若 **Final 与 Last20 都不比同族 K128 差超过 0.020**，标记
`LOW_DIMENSION_SIGNAL`，否则 `COMPRESSION_LOSS`。0.020 是本轮预设的探索性实用容差，
**不是统计等价阈值**。

按以下规则描述观察（不额外发挥）：

* A0 接近 A1/A4 → 低维性能可能主要来自额外全图特征。
* A4 接近 A128 而 B4 明显落后 B128 → 保留复杂读出时可低维压缩，简单求和条件下未获得
  相同信号。
* B4 接近 B128 且 B128 本身有竞争力 → 少数局部输出通道具有预测充分性的初步证据。
* B128 明显落后 A128 → 简化读出本身存在性能损失，不能把全部退化归因于局部瓶颈。
* A128 明显落后历史 GX-EGO2 final → 本轮冻结表示 + 重训读出没有充分恢复原性能，
  限制压缩结果的解释。
* 全部低维模型明显退化 → 当前冻结表示未建立低维可提取性，但不能排除端到端低维训练成功。

不得宣称：找到真正最小充分结构维度；低维通道具有结构语义/物理意义；K 维对应 K 种基本
结构；压缩失败意味着低维模型不可能成功；单 seed 证明普遍规律；线性瓶颈增加了原表示的
表达能力。

## 8. 交付

`code/`、`configs/`、`analysis/`（检查、主表、曲线、bootstrap、判定）、`results/<arm>/`
（checkpoint、对齐预测、曲线、trajectory、run）、`REPORT.md`。不修改历史实验记录。

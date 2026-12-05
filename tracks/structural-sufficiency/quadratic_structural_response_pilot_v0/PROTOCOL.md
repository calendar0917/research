# 全图二阶结构响应计算可行性实验（`quadratic-structural-response-pilot-v0`）

本文件在**任何正式训练之前**冻结。它记录唯一的科学问题、复用的冻结资产、数据与
训练协议、两个正式 arm 的精确形式、计算账目与响应检查的定义、11 项正确性检查的
容差、预算与判定规则。协议冻结后只允许修复实现错误（并记入
`analysis/deviations.json`），不允许修改模型设计、horizon、数据或判定阈值。

## 0. 唯一问题

在保持强非递归局部结构编码器（SENTENCE_BASE）和输入信息不变的条件下，**显式的
二阶任务响应函数**能否替代自由非线性图级读出，同时保留预测能力，并建立精确的
结构交互计算账目？

本轮不是性能搜索、不是字典学习、不是注意力架构探索、不是教师蒸馏、不是标签效率
实验。不追加 seed，不扫超参，不换 rank/宽度/正则。

## 1. 冻结资产（只读复用）

| 资产 | 用途 | 身份 |
| --- | --- | --- |
| `graph_word_incidence_composition_pilot_v0/code` | `SENTENCE_BASE` 局部编码器、结构张量、数据/IO 约定；逐字节导入 | `gwic_code_sha256 = a58f942e…94a1` |
| `r2_sentence_replication_v1` | R2-SENTENCE 训练与数据协议（D0，`atom_scalar_mode=fit`） | D0 pins 见 §2 |
| `structure_route_resolution_8h_v1` | 冻结 D0 划分的历史参照（不作为本轮数据源） | `60ac13c0…559e` |
| `structural_response_route_clarification_8h_v0` | 真实结构替换目录的端点身份校验口径与响应指标口径 | `support.json sha256 992526cc…af0f` |
| `response_dictionary_task_transfer_s0_v1/analysis/structure` | 冻结真实编辑目录本体 | `catalogue_pairs.csv = 64186ac5…4bcc` |

历史性能参照（只作为"强 R2 水平"的量纲，不作为本轮 arm）：

* GWIC-v0 `SENTENCE_BASE` D0/s0：Dev RMSE `0.5505589869874905`（416,177 参数）。
* R2-SENTENCE D0/s1：Dev RMSE `0.5463899567341153`。

历史代码与产物一律不改写；本轮的代码在 `code/` 下重新实现，但对 GWIC-v0 模块
`gwic_model` / `gwic_structure` / `gwic_tensor` / `gwic_data` / `gwic_common` 与
`r2_data` / `r2_common` 只做 `sys.path` 导入，并在运行时校验 pin 的 sha256。

## 2. 数据与训练协议

数据集：`ogbg-mollipo`，只使用官方 Train 内的冻结 D0 划分（Fit 2856 / Dev 504）。
运行时核验：行数、`split_sha256`（`60ac13c0…`）、`fit_rows_sha256`
（`7edd3c68…`）、`eval_rows_sha256`（`eacce8ac…`）、Fit/Dev 无交集、并集恰为官方
Train、Dev 侧 scaffold 与 Fit 侧隔离（D0 冻结文件自带 1354/231 个 Bemis–Murcko
scaffold，运行时重新读取并记录）。

物理隔离的允许数据缓存：`tracks/structural-query-learning/data/ogbg_mollipo_sq-pilot-cache-v1.npz`
（sha256 `fe002287…3c7c`），其成员白名单不含 `labels` 与 `test_idx`；Fit 标签来自
`structural_path_composition_route_v1/data/labels_official_train.npz`
（sha256 `a44d29de…14c2`，只覆盖官方 Train 行）。官方 Valid/Test 标签从不读取，
官方 Valid 行在本轮对象里标签恒为 NaN（运行时断言）。

统计量与归一化全部只用 Fit：

* 目标标准化：Fit 标签 z-score（ddof=0）。
* 图级描述符 `g8`：Fit z-score，退化尺度置 1。
* 原子标量（degree / min_ring / in_cycle / log1p(degree) / is_isolated）：Fit-only
  （`r2_data.load_bundle("D0", atom_scalar_mode="fit")`，与 R2 正式运行一致）。
* 类别支撑：Fit-only；未见类别在训练前被零化。
* `mean_fit_atom_count = 76713 / 2856 = 26.860294117647058`（Fit 真实平均原子数，
  训练前冻结，作为常量参与状态构造）。

两臂共享：同一 Fit 行序、同一 `default_rng(seed+101)` 每 epoch 置换、同一 collate
结果、同一目标 scaler、同一类别支撑、同一局部编码器初值、同一 dropout 掩码流。
seed = 0。

## 3. 共同局部编码与 440 维矩状态

局部编码器严格继承 SENTENCE_BASE，不增加任何局部传播、关系编码或注意力模块：

* atom embedding `a`：48 维（9 个 OGB 原子列的和式嵌入 + LayerNorm）；
* 真实物理键编码 `b`：24 维（`bond_encoder`，输入为端点 `a` 的和/差/积与 3 列键特征）；
* R2 rooted sentence 编码 `h`：96 维（`backbone_mlp` + `backbone_norm`，输入为该根
  atom 半径 2 内的全部诱导键、按距离分桶的键和、精确距离 1/2 的原子和、typed 2-path、
  原子标量与 R2 规模标量）。

本轮把这些编码器视为**唯一**的局部结构计算源，并保留原读出所使用的全部信息，但把
`std` 块改写为原始二阶矩（信息等价的矩表示变换，不新增任何结构信息）：

```text
U = concat(
    sum(h) / mean_fit_atom_count,   # 96
    mean(h),                        # 96
    mean(h*h),                      # 96
    mean(a),                        # 48
    mean(a*a),                      # 48
    mean(b),                        # 24
    mean(b*b),                      # 24
    g                               # 8
)                                   # 440
```

`mean(·)` 是**真实原子数 n / 真实物理键数 m** 上的均值；空边图的两个 bond 块恒为零。

矩等价核验：原实现的 `h_std = sqrt(max(0, mean(h*h) - mean(h)^2) + 1e-8)`，且
`count <= 1` 时置零。因此本轮核验的是
`std_orig^2 - max(0, m2 - m1^2) ∈ {0（单原子分子）, 1e-8（其余）}`，并把实测的最大
偏差记录在 checks 里（不允许把它当成"可复算到 0"）。

## 4. 仅允许的两个 arm

两臂共享同一个编码器实例化路径与初值（模块哈希核验），读出输入 dropout 都是
`p=0.1`（作用在 U 上，训练期生效），MLP 不额外使用 hidden dropout。

### Arm A — `MLP`（自由读出对照）

```text
U -> Dropout(0.1) -> Linear(440,192) -> SiLU -> Linear(192,96) -> SiLU -> Linear(96,1)
```

最后一层 weight 与 bias 初始化为零；没有额外预测分支；没有独立 `beta`
（最后一层 bias 即截距）。读出参数 103,297。

### Arm B — `QUAD`（唯一允许的二阶形式）

```text
d = 440
y = beta + dot(w_raw, U)/sqrt(d) + U^T B_sym U / d
```

`B_sym` 是全对称矩阵，用上三角独立参数化（`d(d+1)/2 = 97,020` 个参数），
off-diagonal 在二次型中按两倍计入。`beta`、`w_raw`、`B` 初值全为零。等价有效参数
`w = w_raw/sqrt(d)`、`Q = B_sym/d`，即 `y = beta + w^T U + U^T Q U`。无 hidden MLP、
门控、softmax、低秩搜索、三阶项或任何读出旁路。读出参数 97,461。

两臂都不通过闲置参数做虚假参数匹配。

## 5. 训练配方与产物

继承 GWIC 原始配方：AdamW，peak LR `3e-4`，min LR `1e-5`，weight decay `1e-4`，
gradient clip `5`，batch 64 分子，5 epochs warmup + 240 epochs cosine，Fit-only
标准化 MSE，FP32，无 AMP，无辅助监督、无特征、无预训练、无 teacher、无残差旁路。

两臂都**完整训练 240 epochs，不 early stop**。每 epoch 记录 dev/fit RMSE/MAE、
LR、梯度范数、耗时；保存最小 Dev RMSE checkpoint（`state_best.pt`）与最终
checkpoint（`state_final.pt`），并输出 `best`、`final`、`last20`
（epoch 221–240 的 Dev RMSE 均值）三个读数。

## 6. 精确结构计算账目

eval mode 下，对每个实际 Dev 分子构造如下记录（float64 参考路径 + FP32 生产路径）：

每个真实根原子 v（真实 atom id）：

```text
r_v = concat(h_v/mean_fit_atom_count, h_v/n, h_v*h_v/n, a_v/n, a_v*a_v/n,
             zeros(24), zeros(24), zeros(8))
```

每条真实无向物理键 e（真实 bond id、真实端点）：

```text
r_e = concat(zeros(384), b_e/m, b_e*b_e/m, zeros(8))
```

全图描述符是单独一条显式命名的 global record（只填最后 8 维），不伪装成局部贡献。

核验与分解：

```text
U = sum(all records)
C_i  = w^T r_i + r_i^T Q r_i
C_ij = 2 * r_i^T Q r_j, i < j
y = beta + sum(C_i) + sum(C_ij)
```

记录携带真实 atom/bond id、端点、以及根的 R2 节点/边范围（`dist1/dist2/path/R2 bond`
的指针区间长度与计数），并按 `root-root`、`root-bond`、`bond-bond`、`root-global`、
`bond-global` 分类汇总 `C_ij`。报告重叠局部范围（每个 h_v 覆盖整个 R2(v) 球，多个
根之间存在重叠），**不**把 `C_ij` 解释为真实化学键或唯一化学因果作用。贡献值乘以
目标 scaler 的 std 转换回原始目标单位（delta 中 mean 自动抵消）。

## 7. 真实任务响应检查

复用冻结真实编辑目录：`response_dictionary_task_transfer_s0_v1/analysis/structure/catalogue_pairs.csv`
（2597 对，其中两端都在官方 Train 的 2133 对）。本轮取**两个端点都在 D0 Dev** 的
子集（历史冻结计数 276 对 / 62 个独立分量），方向沿用目录的 canonical 方向
（`s_key_a < s_key_b`，`delta = y(G_b) - y(G_a)`，orientation sign 恒为 +1）。

端点身份核验（不读标签即可完成，且不构造任何新化学标签）：

1. `pair_id` 唯一、`row_a != row_b`、两者都在官方 Train 与 D0 Dev；
2. `transform_id` 的前两段与 `s_key_a`/`s_key_b` 一致且方向严格有序；
3. `cut_edge_a/b` 在该行的真实键数组中存在，且三列键属性与 `cut_bond_type/stereo/
   conjugated` 一致；
4. 断开该键后得到的**核心片段大小等于 `core_size`**、取代基片段大小等于
   `s_size_a/b`，且 `n_atoms = core_size + s_size`；
5. 用本轮的 exact coloured canonical key（原子 9 列 + 键 3 列 + port 标记，
   individualisation–refinement，blake2b 定长颜色）核验两端**带 port 的核心片段
   同构**，且两端**带 port 的取代基片段不同构**；
6. 重新计算 pair 图的连通分量数，与历史 `support.json` 的 276/62 一致。

两臂都计算 `delta_true = y(G_b) - y(G_a)`、`delta_pred = pred(G_b) - pred(G_a)`，
报告 component-equal delta MAE（先对每个 component 内部取 pair 均值，再等权平均）、
普通 delta MAE、方向准确率、配对 component bootstrap（2000 次，seed 1703，
对 `|err_QUAD| - |err_MLP|` 与 RMSE 差都给出 95% 区间）。

QUAD 额外核验：

```text
delta = U_b - U_a
delta_pred = w^T delta + delta^T Q delta + 2 * U_a^T Q delta
```

并与实际完整图预测差逐对比较。同时记录 `n_a/m_a/n_b/m_b` 的变化，把 `delta` 按 8 个
状态块分解（一阶项与二次型按块对分解），明确 `n/m` 改变带来的归一化变化，不把
所有 delta 归因于被替换的局部结构。

若 Dev-Dev 配对 < 100 或独立分量 < 30，标记 `INSUFFICIENT_RESPONSE_SUPPORT`，不作
任务响应泛化结论。

## 8. 必要正确性检查（GPU 正式训练前，同一 commit 在 `res` 上执行）

1. 数据身份、划分隔离、Fit-only 归一化（含 Fit/Dev scaffold 隔离与 NaN Valid 标签）。
2. 两臂局部编码器初值逐张量相同（模块哈希）＋完整 batch plan 哈希相同。
3. 两臂初始预测恒为零（含随机 collate 与两种 dropout 状态）。
4. 原子重编号、键端点交换、batch 组成/顺序不变性（同一分子单独 vs 混批）。
5. 真实物理键不重复计数（记录数 = n + m + 1，端点唯一，R2 球内的重复出现不计入）。
6. 新旧统计量的信息等价（§3 的矩重构，容差按 epsilon 约定记录）。
7. `U` 的逐记录加和闭合（float64 相对误差 ≤ 1e-9）。
8. 二次型直接计算与独立逐对枚举一致（float64 相对误差 ≤ 1e-9）。
9. 真实结构变化的 delta 公式一致（float64 ≤ 1e-9；FP32 生产路径记录实测偏差）。
10. 对称矩阵梯度正确（上三角参数梯度 vs 独立全矩阵参考/有限差分）；训练数步后
    所有有效编码与读出参数获得有限梯度（并记录非零比例）。
11. checkpoint 保存/加载/预测复算一致（RMSE 与逐分子预测差）。

失败时只修实现，不改设计。

## 9. 预算

`res` 上两块 A100-40GB，通过 `rr` 部署：GPU0 = MLP，GPU1 = QUAD，共两条正式轨迹。
GPU 阶段目标 ≤ 20 分钟，硬上限 30 分钟；总 GPU·h 硬上限 0.9（含预检与失败运行，
含 2 个 arm 的短吞吐预检）。正式训练必须从原始初值重新开始，预检不得复用。

若预计不能完成两条固定 horizon 轨迹，报告 `RESOURCE_BLOCKED`，不缩短 horizon。

## 10. 冻结判定规则

所有判定都是单 seed 探索性判定，不是统计等价或最终 benchmark 结论。

* **A. `BASELINE_NOT_RECOVERED`**：MLP best Dev RMSE > 0.570 → 停止，不得用弱 MLP
  证明 QUAD 有竞争力。
* **B. `QUADRATIC_RESPONSE_PROMISING`**：MLP 通过基线门槛，且 QUAD best ≤ 0.570、
  `QUAD_best − MLP_best ≤ 0.015`、`final` 与 `last20` 相对 MLP 的差 ≤ 0.025、结构账目
  与 delta 代数检查全部通过；若真实响应支持充分（pairs ≥ 100 且 components ≥ 30），
  还要求 QUAD 的 component-equal delta MAE 不比 MLP 差超过 0.030。响应支持不足但其他
  条件通过时，只标记 `PREDICTIVE_AND_TRACE_PILOT_PASS`，不宣称响应规律泛化。
* **C. `QUADRATIC_RESTRICTION_LOSS`**：MLP 通过但 QUAD 未通过性能或真实任务响应门槛
  → 停止本方案，不自动追加更高阶读出。
* **D. `INVALID` / `RESOURCE_BLOCKED`**：工程、资产身份或预算门禁失败 → 不给科学
  路线输赢结论。

## 11. 交付

`PROTOCOL.md`、冻结配置、实现与最小测试、完整曲线/逐分子预测/checkpoint、计算预算与
provenance、精确结构账目与响应复算、`REPORT.md`。主表含 best/final/last20/Train RMSE/
真实响应指标/参数量/GPU·h。给出固定 hash 选出的 ≥5 个 Dev 分子与 ≥5 个真实编辑案例
（含具体结构、正负计算项），不只挑成功案例。第 3 问（交互项作用）用冻结模型分别关闭
线性项/二次项描述依赖，不作为重新训练后的必要性证据。

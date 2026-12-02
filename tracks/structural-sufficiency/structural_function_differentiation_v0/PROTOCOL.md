# PROTOCOL — structural-function-differentiation-v0 (SFD-v0)

**冻结时间**：2026-12-02，正式训练之前。本文件与 `configs/experiment.json`、
`code/` 一起提交后才允许第一次 formal 运行。机器可读常量以 config 为准；本文件
是研究协议。

---

## 0. 命题与边界

检验：能否用预测监督发现值得保留的真实结构区别，并据此改变共享结构函数的参数
共享方式，从而提高独立结构模型的预测与泛化性能？

本轮只做 **一次** 函数分化。不是结构向量字典、不是特征筛选、不是 GNN 替代、
不是通用 MoE 搜索、不是额外预测残差。没有第二个规则、第二个 seed、不同分化时刻
或不同矩阵秩。

---

## 1. 继承的身份与历史核对

只读继承：

* `zinc_dual_channel_composer_v1/code/dcc_models.py` 的原生 DCC-L
  （`DualChannel(organized_local=True)`）；
* `zinc_arch_discovery_v1` 的 ad-v1 缓存、`ad_train.collate/evaluate`、
  seed0 P3 初始化流和 train-only masked SSL 编码器；
* `zinc_performance_search_v1` 的 B-R0 配方；
* `zinc_arch_discovery_v1/analysis/norm.json` 的 Train-only 归一化参数。

正式配方（R0）：

```
AdamW, lr 1e-3 -> 1e-5 per-step cosine, warmup 500,
wd 1e-5, dropout 0, clip 5, raw-y L1,
batch 128, 79 steps/epoch, 600 epochs = 47400 updates,
Valid batch 256, selection argmin(Valid MAE), ties keep earlier epoch.
```

历史 B-R0 seed0 的核对值（`dcc-L_s0`，提交产物重算）：

| item | value |
|---|---:|
| parameters | 494,193 |
| initial state sha256 | `f5c34c28…166e33` |
| best Valid MAE | 0.0785371496 @ epoch 489 |
| final Valid MAE | 0.0790764166 |
| best train MAE (eval mode) | 0.0055099416 |
| final train MAE (eval mode) | 0.0004938589 |
| 4-seed mean best | 0.075990 |

四 seed 值：0.078537 / 0.073837 / 0.074677 / 0.076911（seed 1–3 来自
`zinc_performance_search_v1` 的 B-R0）。`prepare` 阶段从历史 `train.json` /
`curve.csv` 重算并核对，不读取任何 test 产物。

数据：Official Train 10,000 / Valid 1,000，独立缓存；**Official Test 在任何阶段
都不构造、不打开、不评价**。

不加载任何历史监督训练 checkpoint。prefix 从 seed0 初态重新训练。

---

## 2. 唯一改变的计算函数

原生 DCC-L local composer：

```
x_b = concat(b_b, Wl_b, Vl_b, log1p(n_b), bond_feat_b)
z_b = SiLU(local_composer.lins[0](x_b))      # 80
c_b = B z_b + bias                           # 96
```

SFD：

```
q_b = real_structural_predicate(S_b)
t_b = (q_b - p) / sqrt(p (1-p))
c_b = B z_b + bias + t_b * (D z_b)
```

* `D`：96×80，严格零初始化；`p`：Train 全部物理键实例的 q_b 均值，冻结；
* 总参数 501,873（+7,680）；其余编码器、local/global grouping、全部读出、
  损失与配方逐位继承；
* 实现为 `F.linear(z, B) + bias + t * F.linear(z, D)`，是 **一个** 结构条件
  共享函数，不是独立性质预测残差，也没有额外输出头；
* `D=0` 时前向与原 DCC-L 逐位相同，原参数梯度逐位相同；`D` 自身在 `D=0`
  的梯度一般非零（这正是规则发现的信号）。

---

## 3. 真实结构规则库

### 3.1 结构对象

`S_b` = 中心物理键及其全部真实入射 junction 覆盖的局部带属性结构。它是
**中心键锚定的真实局部构件**；本轮不宣称已发现最优子图边界。

真实 typed junction（J2）的 canonical 记录：

```
(sorted raw bond-type pair, raw centre atom type,
 sorted raw atom types of the two non-centre endpoints)
```

J1 去掉非中心端点原子类型；J3 只保留 junction 另一条键的 raw 键型；J3c 是
（中心原子 raw 类型, 另一条键 raw 类型）。全部使用原始类别，不引入 label、
prediction、error、molecule id、embedding cluster 或 graph hidden state。

### 3.2 候选谓词族

只允许：

1. `bond_type`：中心键 raw 类型等于 t；
2. `endpoint_pair`：中心键无序端点 raw 原子类型等于 {a,b}；
3. `junction_exists_j1/j2/j3/j3c`：中心键拥有某种真实 typed junction；
4. `junction_count_ge`：真实入射 junction 数量 ≥ k。

### 3.3 冻结规则（Train-only，Valid 不参与）

1. 枚举上述全族；按 canonical key 排序；
2. 精确重复（bond mask sha256 相同）保留 canonical key 较小者；
3. 互补谓词 `{q, 1-q}` 同时存在时保留 canonical key 较小者；
4. 支持过滤：正/负两侧 bond 实例占比均 ≥ 15%，且正/负两侧各有 ≥ 500 个
   不同 Train 分子支持；
5. 超过 32 个时按 `min(正侧分子数, 负侧分子数)` 降序、canonical key 升序
   取前 32；
6. 写出 `analysis/ruleset_train_frozen.json`（含每条规则的 mask sha256、
   Train 支持、文件与库 sha256）。**在该文件写盘之后才计算任何梯度。**

预期的族数量由数据决定，不人为补齐；本轮实际库大小记录在 `rules_stage.json`。

---

## 4. 共同训练前缀

* 从头训练原生 DCC-L，完整 Train，seed 0；
* 使用完整 600-epoch LR 计划（`total_updates=47400`），固定训练到 **epoch 60
  完成** 后停止；该时刻不根据 Valid 曲线调整；
* 批序由显式 600-epoch batch plan 给出，生成方式与历史 `ad_train.train`
  完全相同（`torch.Generator().manual_seed(101)`，逐 epoch `randperm(10000)`）；
* 保存：完整 model state、AdamW state、batch plan（seed + 每 epoch sha256 +
  plan sha256）、CPU/CUDA RNG、epoch、global_step、last_lr、前 60 epoch 曲线、
  初始状态 hash、epoch-60 Valid 预测；
* 前缀阶段只机械记录常规 Valid 指标；规则选择程序不读取这些指标。

所有后续单元从这一 prefix 继续；原参数的 AdamW 一阶/二阶矩、step、参数组超参
按参数 **名字** 继承，不重置。

`prefix-identity` 检查：prefix 的 epoch 1–60 曲线必须与历史 `L_s0` 曲线一致
（exact 为先；若只有浮点级差异，记录 max diff）。BASE 最终应复核历史
B-R0 的 600-epoch 曲线；若不一致，先查数据/初始化/批序身份，不解释性能。

---

## 5. 规则发现

### 5.1 A/B/C

固定 seed `20261202`，label-blind 分子级 permutation：

```
A = perm[0:4000], B = perm[4000:8000], C = perm[8000:10000]
```

只用于规则发现分析；prefix 已用完整 Train，故 A/B/C **不是** 独立 held-out。
Valid 不参与任何选择。

### 5.2 解析梯度

在 epoch-60 前缀、eval mode、真实 raw-y L1 下，对候选 q：

```
G_A(q) = grad_D mean(loss on A) |_{D=0}
G_B(q) = grad_D mean(loss on B) |_{D=0}
```

实现：一次 forward/backward 得到每个 bond 的 `u_b = dL/dc_b`，捕获
`z_b = SiLU(lins[0](x_b))`，按

```
G(q) = (1/N) Σ_b t_b · u_b ⊗ z_b
```

聚合，避免每个候选重复完整 forward/backward。必须用 autograd 在真实 batch 上
验证（相对 Frobenius 误差 < 1e-6，记录到 `rule_discovery.json`）。

`p` 取候选自身的 Train 正例键占比；`t_b=(q_b-p)/sqrt(p(1-p))`。分数：

```
score(q) = dot(G_A, G_B) / (max(||G_A||, ||G_B||) + 1e-12)
```

取分数最大者 q*；平局按 canonical key 升序。不得用 Valid、梯度方向或分化位置
做选择。

### 5.3 C probe 门控

固定 Frobenius 范数的临时更新：

```
G_AB = (|A|G_A + |B|G_B)/(|A|+|B|)
D_probe = -0.01 * ||B||_F * G_AB / ||G_AB||_F
```

在 **不改变实际训练状态** 的临时副本上，用 q* 在完整 C 组（2000 分子）上实际
计算 raw L1。若：

* 所有候选分数 ≤ 0，或
* C 的 L1 不严格下降，

则报告 `NO_SPLIT_PROPOSAL_SIGNAL` 并停止；不换候选、不扩大搜索。该门控只用于
低成本排除不值得购买的候选，不能证明函数分化在一般情况下无效。

---

## 6. 匹配规则冻结

正式继续训练前，从 **同一冻结库** 为 q* 选择 q_ctrl，不使用任何梯度或 label
分数：

* 硬条件：不是 q*、不是 q* 的补集、Jaccard(q*, q_ctrl) < 0.95、
  `|正例键占比差| ≤ 0.05`；
* 排序：正例键占比差 → 两侧分子支持 L1 → 规则族是否不同 → 每图正例命中数
  分布 L1 → canonical key 升序；
* 记录实际不平衡（占比差、支持差、Jaccard、命中分布 L1、族是否不同）。

禁止随机 molecule id 或随机逐键 mask 替代。没有合格规则 → 报告
`CONTROL_BLOCKER`，不运行 CTRL。

---

## 7. 正式训练单元

| 单元 | 定义 |
|---|---|
| BASE | prefix 后继续原生 DCC-L 到 epoch 600 |
| SFD | prefix 后使用 q*；D 严格零初始化；共享参数/优化器状态继承 |
| CTRL | prefix 后使用 q_ctrl；结构、参数、初始化、分化时刻和计划与 SFD 相同 |

* 先运行 BASE 与 SFD（两块 A100 并行）。
* 仅当 `BASE.best - SFD.best ≥ 0.004` 且 `BASE.final - SFD.final ≥ 0.003`
  且 `BASE.last20 - SFD.last20 ≥ 0.003` 时运行 CTRL。
* CTRL 必须从 **原 epoch-60 prefix** 继续，不读取 SFD 训练后的权重。
* 所有完成单元跑满 600 epoch，完整 Train；不缩数据、不延长时间。
* `last20` = 最后 20 个 epoch 的 Valid MAE 均值（epoch 581–600）。
* 预算：第一阶段 GPU 目标 0.75 A100·h；若触发 CTRL，整轮硬上限
  1.2 A100·h（含预检、规则发现、失败运行）。计时预检必须显式限制最大
  optimizer steps 并记录。

---

## 8. 关键正确性（不含额外正式训练单元）

1. 数据/缓存/标签/初始化/SSL/配方身份；
2. `q*` 对原子重编号、键方向、junction 端点顺序、batch 重组不变；
3. `D=0` 前向与原 DCC-L 逐位一致，原参数梯度逐位一致；
4. 解析规则梯度与 autograd 一致；
5. prefix 的 model/optimizer/batch plan/RNG 身份；两次独立 resume 的
   state hash 与 loss 逐位一致；
6. 分化后两个分支确实使用不同的函数参数（`B+t_pos D` 与 `B+t_neg D` 不同，
   D 末范数 > 0）；
7. 训练后 replay：重载 best checkpoint 的 Valid 预测与 MAE 与记录一致；
8. 评价 batch isolation：Valid 以 64/256/1000 三种 batch 评价，预测最大差
   < 1e-6；
9. 无 Official Test 访问；无隐式新增模型输入（state dict 只多 `D`，
   collate 只多真实规则给出的 `t_bond`）。

---

## 9. 评价

主要报告：best / final / last20 Valid MAE；Train 拟合；与 BASE、历史 B-R0、
条件触发 CTRL 的配对差值和 10,000 次分子级 paired bootstrap（seed 0，
percentile 95% CI）；GPU 成本。

机制评价（冻结 q* 后）：

* Train 两支的独立分子支持、细粒度 canonical identity 数量；
* `S_b` 的细粒度 identity：

```
(raw centre bond type, unordered raw endpoint atom types,
 sorted multiset of incident J2 junction records)
```

* Valid 预定义分组（Train 支持，标签只用于历史 k2 组的既有定义）：
  1. `fully_seen`：分子内所有 identity 在 Train 中至少出现于 3 个分子；
  2. `low_support`：所有 identity 已见，且至少一个只出现于 1–2 个 Train 分子；
  3. `unseen_structure_function_seen`：至少一个 identity 在 Train 中未见；
     其所属 q* 分支在 Train 中已被支持（候选过滤保证）；
  4. `k2_unseen_ordinary`：历史 radius-2 k2-unseen 且 `y > -3`（analysis-only）。

明确：新的细粒度键 identity 与历史 k2 **不是同一身份定义**；k2 是原子锚定的
radius-2 嵌套邻域内容，S_b 是键锚定的入射 junction 多重集。

报告各组整体误差和绝对改善。不得删除尾部样本后重新做主要性能判定。给出少量
真实结构案例，只命名 raw atom/bond/junction 类别，不为隐藏维度编造化学语义。

---

## 10. 结果决定

* SFD 未达到 BASE 门槛 → `NO_MATERIAL_FUNCTION_SPLIT_GAIN`，停止，不跑 CTRL。
* SFD 有整体收益但不优于 CTRL（best < 0.003 或 final/last20 不同向）→
  `GENERIC_FUNCTION_SPECIALIZATION_ONLY`。
* SFD 有持续整体收益、相对 CTRL 实用改善（best ≥ 0.003 且 final/last20 同向）、
  且未见/低支持结构组均改善 →
  `PREDICTIVE_STRUCTURAL_DIFFERENTIATION_SIGNAL`。

最后一项也只表示单 seed 的有前景信号，不宣称已验证结构知识迁移。不自动生长
第二个规则、不增加 seed、不调整分化时间或矩阵秩。

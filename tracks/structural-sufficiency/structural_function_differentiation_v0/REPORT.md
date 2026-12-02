# STRUCTURAL FUNCTION DIFFERENTIATION — SFD-v0

**Track**: `tracks/structural-sufficiency/structural_function_differentiation_v0/`
**Protocol**: `PROTOCOL.md` (frozen before the first formal run)
**Amendment**: `AMENDMENT.md` (gate float tolerance; control prevalence band;
CUDA nondeterminism)
**Data**: official PyG ZINC `subset=True`, Train 10,000 / Valid 1,000.
**Official Test was never constructed, loaded or evaluated.**
**Metric**: raw-y MAE on Valid; best/final/last20; paired molecular bootstrap
(10,000 draws, seed 0).

---

## 0. 结论

| 问题 | 回答 |
|---|---|
| SFD 是否通过预注册的 BASE 性能门槛？ | **没有。** best 改善 **0.001941**（要求 ≥0.004），final **0.002124**（≥0.003），last20 **0.002173**（≥0.003）。 |
| 是否运行 CTRL？ | **没有。** 门槛三项均未通过，按协议停止；CTRL 未训练、未读取 SFD 后权重。 |
| 最终标签 | **`NO_MATERIAL_FUNCTION_SPLIT_GAIN`**。 |
| 是否有任何正信号？ | 有，但只作为描述性观察：SFD 在 best/final/last20 上一致优于匹配 BASE 约 **0.0019–0.0022**；方向在所有预定义结构组一致，未见/低支持组更大（+0.0114 / +0.0042），但总体效应不到预注册材料性阈值，且 bootstrap 95% CI 刚跨 0（`[-0.000045, 0.003913]`）。 |
| 是否能声称结构知识迁移？ | **不能。** 单 seed、单轨迹、总体门槛未过、CTRL 未运行。 |

一句话：**预测监督确实选出了一个可解释的真实结构划分（C/C 键 vs 非 C/C 键），
SFD 也一致地小幅改善匹配 BASE，但改善幅度约为预注册材料性阈值的一半；按协议
不晋级、不跑 CTRL。**

---

## 1. 继承身份与核对

| item | value |
|---|---|
| base | `dcc_models.DualChannel(organized_local=True)` 原生 DCC-L |
| seed | 0 |
| initial state sha256 | `f5c34c28…166e33`（与历史 B-R0 逐位一致） |
| base parameters | 494,193 |
| recipe | AdamW, lr 1e-3→1e-5 per-step cosine, warmup 500, wd 1e-5, dropout 0, clip 5, raw-y L1, batch 128, 79 steps/epoch, 600 epochs |
| historical seed0 | best **0.0785371496** @489, final **0.0790764166** |
| 4-seed mean best | **0.075990**（0.078537 / 0.073837 / 0.074677 / 0.076911） |
| cache labels | train `f0222d20…`, valid `72a9cfc3…` |
| train-only SSL | `006fabc1…` |

`prepare`、`checks`、`prefix_identity` 的重算值与历史产物一致；详细哈希见
`analysis/prepare.json` 与 `analysis/checks.json`。

---

## 2. 唯一改变的计算函数

```
x_b = concat(b, Wl, Vl, log1p(n_b), bond_feat)
z_b = SiLU(local_composer.lins[0](x_b))              # 80
c_b = B z_b + bias + t_b * (D z_b)                   # 96
t_b = (q_b - p) / sqrt(p (1-p))
```

* `D`: 96×80，严格零初始化；`p`: Train 正例键占比，冻结；
* 总参数 **501,873** = 494,193 + **7,680**；无其他新增参数、无新读出、
  无额外预测头、无残差；
* `D=0` 时前向与原 DCC-L **逐位相同**（max abs diff 0.0），原参数梯度
  **逐位相同**（max abs diff 0.0）；
* 实测：`||D||_F` 从 0.0 训练到 2.9287；两个分支的有效矩阵差
  `||(B+t₊D)-(B+t₋D)||_F = 5.8599`，确实使用了不同的函数参数。

---

## 3. 真实结构规则库

Train-only，Valid 不参与。族只有：中心键 raw 类型、无序端点 raw 原子类型、
真实 typed-junction 是否存在（J1/J2/J3/J3c 四种粒度）、真实入射 junction
数量阈值。

| 阶段 | 数量 |
|---|---:|
| raw candidates | 386 |
| exact dedupe 后 | 372 |
| complement reduction 后 | 372 |
| 15% / 500-molecule 支持过滤后 | **16** |
| 冻结库 | **16**（未触发 32 上限） |

库哈希：`59265feb1b3b9fcd…`（`analysis/ruleset_train_frozen.json`）。
关键统计：正/负两侧均 ≥500 个不同 Train 分子；最大候选正例占比 0.8298，
最小 0.1612。

### 3.1 选中的 q*

```
q* = ep:0-0   "中心键的无序端点原子都是 C（raw category 0）"
p* = 0.5143955167   (128,228 / 249,279 条 Train 物理键)
Train 正/负分子支持 = 9,994 / 9,999
score(q*) = 0.2453595357
```

C probe（固定范数、临时副本、完整 C=2000）：

```
||B||_F = 5.000018
||G_AB||_F = 0.253494
||D_probe||_F = 0.050000
C MAE: 0.1032282035 -> 0.0939977414   (Δ = -0.0092304653)
```

解析梯度与 autograd 在真实 batch 上一致（相对 Frobenius 误差
`8.4e-8 / 9.6e-8 / 8.9e-8`，3 个候选）。门控结果
`SPLIT_PROPOSAL_SIGNAL`。

前 8 个候选分数（完整 16 个见 `analysis/rule_discovery.json`）：

| rank | key | p | score |
|---:|---|---:|---:|
| 1 | `ep:0-0` | 0.5144 | **0.24536** |
| 2 | `bt:2` | 0.2549 | 0.23426 |
| 3 | `bt:1` | 0.7424 | 0.23276 |
| 4 | `jx2:tp1-2:c0:e0-0` | 0.3782 | 0.22469 |
| 5 | `jx1:tp1-1:c0` | 0.5844 | 0.21924 |
| 6 | `jc:ge3` | 0.6295 | 0.21844 |
| 7 | `jx3c:c0:o2` | 0.4267 | 0.20735 |
| 8 | `jx3:o2` | 0.4561 | 0.20362 |

### 3.2 匹配对照（已冻结，未使用）

同一候选库、无梯度/标签参与；按 `AMENDMENT.md A2`，优先 ±0.05，硬回退 ±0.10。
选中：

```
q_ctrl = jx3:o2   "中心键拥有一个 partner 键为 DOUBLE 的 junction"
p_ctrl = 0.4561194485
Δ positive bond fraction = 0.058276  (extended_0.10 带)
support L1 = 122
Jaccard(q*, q_ctrl) = 0.326896
per-molecule hit-count L1 = 0.2234
family mismatch = True (endpoint_pair vs junction_exists_j3)
```

由于 BASE vs SFD 门槛未过，**CTRL 没有训练**；该冻结对照只作为下一轮的可用
预注册对象。

---

## 4. 共同前缀与发现

* 原生 DCC-L，完整 Train，seed 0，epoch 1–60，使用完整 600-epoch LR 计划；
* 保存 model、AdamW、batch plan（seed+600 epoch hashes）、RNG、global step、
  last lr；prefix sha256 记录在 `analysis/prefix.json`；
* epoch 60：global step 4,740，last lr `0.000980169227`，Valid MAE
  **0.1423242433**；
* batch-plan sha256 `16727cdc8a554d9a…`，每 epoch 顺序哈希与历史计划一致；
* 发现：A/B/C = 4,000 / 4,000 / 2,000，seed 20261202，label-blind；
  A/B 只产生 G_A/G_B，C 只用于一次固定范数 probe。

**重要更正（`AMENDMENT.md A3`）**：这台主机的 CUDA `index_add` 归约顺序
不可复现。两次同代码、同数据、同初始化、同 batch plan 的 3-epoch 运行：
Valid = `0.6693413 / 0.6663797 / 0.4601192` vs
`0.6693407 / 0.6542835 / 0.4222858`。因此历史 B-R0 曲线是**另一个独立样本**，
不是逐位复现目标；本轮的正确性口径是数据/初始化/配方/优化器状态/batch plan/
LR 身份（全部通过），不是逐位轨迹。完整 deterministic 模式实测 1.54× 成本，
三单元 + prefix 约 1.67 A100·h，超过 1.2 h 硬上限，故未启用。

---

## 5. 正式训练

只运行 BASE 与 SFD；均从同一 epoch-60 prefix、同一 optimizer/RNG/batch plan
继续到 epoch 600。CTRL 未运行。

| model | params | best Valid | ep | final | last20 | best Train (eval) | final Train (eval) | run-level A100·h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BASE | 494,193 | 0.0793012415 | 476 | 0.0800274318 | 0.0800446792 | 0.0064118837 | 0.0009958210 | 0.2919 |
| SFD | 501,873 | **0.0773599417** | 473 | **0.0779031980** | **0.0778713866** | 0.0053141022 | 0.0005285343 | 0.3054 |
| B-R0 historical (reference) | 494,193 | 0.0785371496 | 489 | 0.0790764166 | 0.0791006903 | 0.0055099416 | 0.0004938589 | 0.3452 |

配对差值（正 = SFD 更好）：

| comparison | best | final | last20 | bootstrap 95% CI (mean AE diff) |
|---|---:|---:|---:|---|
| SFD − BASE | **+0.001941** | **+0.002124** | **+0.002173** | `[-0.000045, +0.003913]` |
| SFD − historical B-R0 | +0.001177 | +0.001173 | +0.001229 | `[-0.002103, +0.004389]` |

预注册门槛：best ≥0.004、final ≥0.003、last20 ≥0.003。三项均**未通过**，
因此不运行 CTRL，标签 `NO_MATERIAL_FUNCTION_SPLIT_GAIN`。

说明：BASE 本身比历史 seed0 差 0.00076（best），这是同一配方在不同
CUDA 轨迹上的参考差异量级；SFD 对 BASE 的 +0.0019 约为此差异的 2.5 倍，
但未达到预注册材料性阈值。

---

## 6. 机制评价（描述性）

### 6.1 两支支持

| branch | Train bonds | fraction | Train molecules | distinct S_b identities |
|---|---:|---:|---:|---:|
| q*=1 (C/C) | 128,228 | 0.5144 | 9,994 | 851 |
| q*=0 | 121,051 | 0.4856 | 9,999 | 1,812 |

Train 共 2,663 个细粒度 `S_b` identity。q*=0 支更分散；q*=1 支更集中。

### 6.2 细粒度 identity 与历史 k2 的区别

```
S_b = (raw centre bond type,
       unordered raw endpoint atom types,
       sorted multiset of incident J2 junction records)

J2 = (sorted raw bond-type pair, raw centre atom type,
      sorted raw non-centre endpoint atom types)
```

这是**键锚定**的入射 junction 多重集；历史 k2 是**原子锚定**的 radius-2
嵌套邻居内容。两者不是同一身份定义，数值也不可互换。

Valid：24,846 条键，1,292 个 identity；其中 **77 个 identity / 87 条键**
在 Train 中未见（q*=1 支 17 条，q*=0 支 70 条），涉及 **47 个分子**。
未见结构仍通过真实的 q* 值调用已见分支函数。

### 6.3 预定义组（按 Train 支持）

| group | n | BASE MAE | SFD MAE | BASE−SFD | bootstrap 95% CI |
|---|---:|---:|---:|---:|---|
| fully_seen | 881 | 0.067708 | 0.066451 | +0.001257 | `[-0.000361, +0.002908]` |
| low_support | 72 | 0.128062 | 0.123888 | +0.004174 | `[-0.005351, +0.014220]` |
| unseen_structure_function_seen | 47 | 0.221911 | 0.210560 | **+0.011351** | `[-0.012050, +0.035114]` |
| k2_unseen_ordinary | 225 | 0.128475 | 0.126181 | +0.002294 | `[-0.003795, +0.008678]` |
| all | 1000 | 0.079301 | 0.077360 | +0.001941 | `[-0.000045, +0.003913]` |

方向在所有组一致，未见/低支持组的绝对改善更大；但 n=47 的 CI 很宽，且总体
材料性门槛未过。这是**有方向的描述性信号**，不是已验证的迁移结论。

### 6.4 真实结构案例

* **Valid row 935**（y=−9.448）：BASE AE 0.3736 → SFD AE 0.1717。
  21 条 q*=1 键，全部 identity 在 Train 中已见。典型中心键是 C/C 单键或双键，
  入射 junction 为 `SINGLE+SINGLE at C (ends C/C)` 与
  `SINGLE+DOUBLE at C (ends C/C)`；SFD 的 C/C 分支在这些高频局部环境上
  拟合得更紧。
* **Valid row 917**（y=−0.997）：BASE AE 2.105 → SFD AE 1.879。
  22 条 q*=1 键；包含 1 条未见 identity，位于 **q*=0** 支
  （`SINGLE bond C/C H1` + 5 个 junction）。未见结构通过其真实 q*=0 值调用
  已见的 q*=0 函数；该分子整体改善。
* **Valid row 447**（y=−2.161）：BASE AE 0.493 → SFD AE 0.688。
  3 条未见 identity，列出的中心键全部 q*=0（C/O、O/N、C/N 单键）。
  这是 SFD 在非 C/C 支上的退化案例，说明分化并非对所有局部环境都更好。

不对 `D` 的 96×80 维做任何化学语义解释。

---

## 7. 正确性检查

`analysis/checks.json`（训练前，remote f4e55e6a）：

* 数据/标签/缓存/初始化/SSL/配方身份：通过；initial hash `f5c34c28…`；
* 参数 494,193 → 501,873，新增键仅有 `D`（7,680），readout 未改；
* `D=0` 前向 max abs diff **0.0**；原参数梯度 max abs diff **0.0**；
* 解析 `G(q)` vs autograd 相对误差 **0.0**（check batch）；发现阶段真实
  128-molecule batch 为 8.4e-8 / 9.6e-8 / 8.9e-8；
* 原子重编号 + 键置换/方向翻转 + junction 端点交换：16 条规则 q 值与
  `S_b` identity 全部 0 mismatch；
* batch 重组/单分子 vs 批：≤7.5e-7；
* A/B/C 分子级互斥且覆盖全部 10,000；label-blind；
* 无 test 访问；无隐式新输入（state dict 只多 `D`，batch 只多真实 `t_bond`）。

`analysis/checks_post.json`（训练后，CPU 复算）：

* prefix replay：MAE 差 2.4e-8，预测 max diff 1.9e-6；
* BASE/SFD best replay：MAE 差 ≤2.3e-8（CPU），预测 max diff ≤3.8e-6；
* 评价 batch isolation（64/256/1000）：max diff ≤4.8e-7；
* optimizer 继承：26/26 共享参数 state 完全相等（max diff 0.0）；
* batch order：prefix epoch-60 hash 与 plan 一致；BASE/SFD epoch-61 hash
  相同且等于 plan[60]；
* CPU 两次独立 3-step resume：state hash、loss、LR、global step **逐位一致**；
* `D` 初始 0.0，末范数 2.9287，两个分支参数确实不同。

GPU 上的 resume 会因 CUDA 归约顺序产生偏差；这一事实已在 `AMENDMENT.md A3`
记录，并作为本轮的解释边界，而不是状态错误。

---

## 8. 成本

| item | A100·h (run-level/job occupancy) |
|---|---:|
| timing precheck (200 steps cap) | 0.0039 |
| prefix 60 epochs | 0.0350 (126 s) |
| rule discovery + C probe | 0.0033 (12 s) |
| BASE 540 epochs | 0.2947 (1,061 s) |
| SFD 540 epochs | 0.3086 (1,111 s) |
| GPU diagnostics / determinism probes | ~0.042 |
| **total** | **≈0.69 A100·h** |

第一阶段目标 0.75、含 CTRL 的硬上限 1.2；CTRL 未运行。CPU preflight 不计
A100·h。明细见 `analysis/cost.json`。

---

## 9. 决定与边界

**`NO_MATERIAL_FUNCTION_SPLIT_GAIN`**。

* 不运行 CTRL；
* 不增加 seed、第二规则、不同分化时刻或矩阵秩；
* 不删除尾部样本后重做主要判定；
* 不宣称结构知识迁移或最优子图边界。

**解释边界**：

1. 单 seed、单轨迹；BASE/SFD 共享精确 prefix，但 CUDA 归约顺序使历史
   B-R0 与 BASE 的 best 相差约 0.0008；配对 bootstrap 只反映 Valid 分子
   抽样不确定性，不包含训练随机性。
2. SFD 的 +0.0019–0.0022 是方向一致的**低于材料性阈值**的小效应；在所有
   结构组方向一致，未见/低支持组更大，但 CIs 跨 0。
3. 冻结 q_ctrl=`jx3:o2`（Δ=0.0583）未被使用；若下一轮继续，必须从**新的
   共同 prefix**重新开始，不能把本轮的 BASE/SFD 当作 prefix。
4. 官方 Test 从未访问；本轮没有任何 test 数字。

---

## 10. 交付物

| item | path |
|---|---|
| protocol | `PROTOCOL.md` |
| amendment | `AMENDMENT.md` |
| config | `configs/experiment.json` |
| code | `code/sfd_*.py` |
| pre-checks | `analysis/checks.json` |
| post-checks | `analysis/checks_post.json` |
| rule library (16) | `analysis/ruleset_train_frozen.json` |
| frozen selected/control | `analysis/ruleset_frozen.json` |
| discovery scores/gradients | `analysis/rule_discovery.json`, `analysis/discovery_gradients.npz` |
| first gate-tolerance run (audit) | `analysis/rule_discovery_first_gate_tolerance.json` |
| prefix | `runs/prefix_ep60/prefix.pt`, `prefix.json` |
| BASE | `runs/base/{best.pt,final.pt,predictions/}` |
| SFD | `runs/sfd/{best.pt,final.pt,predictions/}` |
| curves | `analysis/curves.csv`, `analysis/curves.png` |
| metrics/bootstrap/groups/cases | `analysis/main_metrics.csv`, `bootstrap.json`, `groups.json`, `cases.json`, `mechanism.json` |
| decision/summary/cost | `analysis/decision.json`, `summary.json`, `cost.json` |

**Code commit**: `0dee4276` (initial) / `f4e55e6a` (amendment + formal prefix).
**Results commit**: recorded in the delivery message.

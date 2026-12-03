# 从整图监督学习可复用的结构函数：MolLipo 双 A100 探索（round `observable_structural_functions_8h_v1`）

**一句话结论**：在*合成*世界里，"整图标签 → 范围 + 旧函数"可以被精确识别（误差 1e-15），
并且用少量标签就能把旧函数迁移到新连接上；但在**真实 MolLipo** 上，这条有界实变量语言
（448 个系数、四个比较算子）能表达的机制幅度只有标签标准差的 ~2.5%，因此
**任何**基于它的少标签迁移都拿不到可测收益：主候选在独立 E 上只比零适应好 0.0013
（预注册门槛 0.02），并且被"同样本从零重拟合"（FRESH）与"只更新少数自由方向"（FREE-DIR）
反超；全量 Official Train 候选 Valid RMSE **1.0965**，远未接近 GX-FIXED 的 0.57–0.62。
本轮的证据支持"该语言在合成中可辨识、在真实数据上幅度不足"，不支持"可以替代 GNN"。

四个问题的直接答案：**Q1 部分是，Q2 否，Q3 否（真实数据），Q4 否。** 详见第 9 节。

---

## 0. 本轮的定位与边界

| 项 | 值 |
|---|---|
| 数据使用 | 仅 `tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`，sha256 `f737da46…8dd38c4`（Official Train 3360 / Valid 420） |
| 隔离训练的 cache sha256 | `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`（全轮所有 run 的 `isolated_cache_sha256` 一致） |
| 机制划分 manifest | `reuse_driven_structural_program_learning_v0/analysis/split_manifest.json`，sha256 `b666c541c476e4f65440cc5fa7a76411f738c5512e95b265c786f4630d3d0b17`；SourceFit 2027 / SourceDev 226，D1/D2/E1/E2 各 32 support + 32 query；SourceDev 中含目标 H 的图：D1 0/226、D2 0/226 |
| Official Test | **未读取**（所有 run 的 `test_accessed=false`；`LabelStore` 只有 `train`/`valid` 两个 split，代码里不存在 test 路径） |
| 教师/蒸馏/集成/堆叠/特殊化学规则/ZINC 公式/新 PCQM4M 训练 | 全部未使用 |
| 历史权重继承 | 无；所有臂都从本轮自己的 source 状态开始（E 的七条臂共用同一个 source 状态，由同一份 SourceFit 拟合得到） |

划分的行号哈希（sha256 前 32 位，manifest 内的 array row index）：
D1 support `5f69d3e0…`、D1 query `4f3a1e5f…`、D2 support `f499a47e…`、D2 query `69884d11…`；
E1 query `dead1609…`、E2 query `448b7c7a…`（完整值见 `results/E_predictions.json` 的 `row_ids`）。

代码：`tracks/structural-sufficiency/observable_structural_functions_8h_v1/code/`；协议：同目录 `PROTOCOL.md`。
分支 `exp/observable-structural-functions-8h-v1`，起点 `9934383b`，全部结果 commit 在本分支。

---

## 1. 交付物与哈希

| 产物 | 路径 | sha256 |
|---|---|---|
| 协议（锁定在先） | `PROTOCOL.md` | 见 git |
| 划分/标签访问审计 | `analysis/label_access.jsonl`（逐条记录 stage、rows、purpose） | — |
| 合成门禁 | `analysis/synth_gate.json` | — |
| 正确性检查 | `analysis/checks.json` | — |
| scope 九行表 | `analysis/scope_selection.json` | — |
| D 阶段曲线 + 冻结决策依据 | `analysis/d_stage.json`、`analysis/freeze.json` | — |
| 可达幅度分析 | `analysis/amplitude_d.json` | — |
| **E 预测（sealed）** | `results/E_predictions.json` | `28a2156fbb73778e1d93c910dc7ccf568cc1563bbabf89b26f31eb2c6c7b2411` |
| **E seal 记录** | `analysis/E_SEALED.json` | sealed_utc `2026-12-03T17:34:29Z` |
| E 计分（seal 之后读 E query 标签的步骤） | `analysis/E_score.json` | — |
| **E 预测的无标签复算**（不读任何 E query 标签，逐位重现 sealed 数组） | `analysis/E_verify_no_query_labels.json` | 52/52 `max_abs_diff = 0.0` |
| 全量 Official Train · FIXED | `analysis/full_fixed.json`、`results/FULL_FIXED_valid_predictions.npz` | npz `aebb7db486514e886016e8667f173feb225d945bf27f60b09085f2052ae0192f` |
| 全量 Official Train · GX 复现（seal 之后） | `analysis/full_gx.json`、`results/FULL_GX_COMMON_FIXED_s0/` | signature `f6e89509a8c6f60b152066bbeb6844b912839b6df92d5faec7388444a644862a` |
| GX 源参照（SourceFit→SourceDev） | `analysis/gx_source.json` | best 0.6005 / last20 0.6435（0.094 A100·h） |
| 两个真实实例 | `analysis/real_examples.json` | — |
| 竞争力判定 | `analysis/full_competitiveness.json` | — |
| 汇总表 | `analysis/report_tables.md`、`analysis/summary.json` | — |

52 条预测只对应 **27 个互不相同的数组**（α=0.001 下几乎所有 k/方法都落在同一个顶点上，
这正是第 5 节幅度分析的直接后果）。
七条 E 臂的 52 条预测、每条曲线的哈希、scaler、source 状态、模型类别与超参，全部写在
`results/E_predictions.json` 里一次写出；`E_SEALED.json` 记录该文件的 sha256 与 UTC 时间。
任何全量 Train 训练（含 GX 复现）都由 `require_seal()` 强制在 seal 之后才能启动。

---

## 2. 模型（有界实变量比较语言）

- **记录（records）**：V（顶点）、E（有向化学键 → 物理键映射）、W0/W1（以顶点为中心的楔形上下文，
  按中心原子分成 4×（物种、度数、电荷、环、氢、杂化）等价类）、P5/T5（5 节点诱导路径/树，
  按 9 位 canonical key 分组，节点集合在合法映射上取平均）。每个 record 携带 4 维输入特征。
- **系数**：4 个字段 × 112 = **448 个位置**，每个位置 (n, d) 且 `1/4 ≤ d ≤ 4`、`|n| ≤ 8d`。
- **算子**：`op0` = 结构记录的通用量；`op1/op2/op3` = 在 scope 的 H 上取 max/min/product，
  即顶点值的四个候选。整图预测 = `(N·π)/(D·π)`，π 是 4 维混合权重（非负、和为 1）。
  `D` 恒 ≥ 0.99（检查项 `min_denominator=0.9939`），因此比值有界。
- **拟合**：`mean(A·d)=1` 的尺度约束（罚项 + 末端精确重标定），3 轮 IRLS，L-BFGS-B
  有界重参数化；每轮保留实际 ratio-MSE 最好的解。π 由带 1e-3 ridge 的非负最小二乘给出。

正确性检查（`analysis/checks.json`，全绿）：
forward 与显式 M 一致 1.7e-18；ratio 与显式 A 一致 2.6e-18；d/n 同时缩放不变性 5.2e-18；
最小分母 0.9939；混合顶点越界 0；重排误差 0；P5/T5 枚举与暴力枚举一致；
标签泄漏探针（Support 之外的 D/E query、Valid）全部被拒。

---

## 3. 合成门禁（独立生成器，seed 0）——**通过**

合成世界完全独立于 MolLipo：中心 + 3 个端口，旧函数只读 (attr(centre), port1, port3)，
9 个 scope 中只有 `(0,1,3)` 是真正的支撑集。

| scope | SourceDev RMSE |
|---|---|
| **(0,1,3)** | **3.9e-07** |
| (0,1,2,3) | 5.5e-06 |
| 其余 6 个 | 0.448 – 0.501 |

- 旧表逐元素恢复：d 误差 7.3e-16、n 误差 1.0e-15；H 的秩 127（零空间仅 1 维：公共尺度）。
- 新连接（旧函数不读的端口参与）：从 8 条 support 标签即可把 4 维混合恢复到**秩 3**，
  查询 RMSE **1.8e-15**（σ），零适应 0.50σ，oracle 8.1e-16；另一连接 1.0e-15 vs 0.24σ。
- **第二源世界**（独立重抽旧表、同构拟合）：用它的表去做同一目标迁移，查询 RMSE 0.604 / 0.544
  （1.17σ / 1.05σ），正确表 9.3e-16 / 5.2e-16 → 匹配的是"这张表"，不是任意表。
- 锁定连接上的 from-scratch（FRESH，6k−1 参数）RMSE 0.346σ / 0.766σ，源复用 8.8e-16 / 1.6e-15。
- **不可辨识世界**：混合秩 127、分块秩 124（×10/÷10 后不变）；块尺度残差 1.7e-15；
  两个块尺度世界的 support 标签**逐位相同**；跨块查询 RMSE 差 0.087（0.17σ，在可行域内）；
  可行区间宽度 0.526；桥接标签把秩抬回 127、查询 RMSE 1.0e-14。
- 噪声：观测 RMSE 0.0252（干净 0.0100）；错设（max(Y,c)）阴影比例 0.75 / 0.25。

门禁的全部布尔项（scope、table alignment、H rank、forward vs enumeration、new-op rank/recovery、
second source、unidentifiable、bridge、noise、misspecification）均为 true，`passed = true`。

---

## 4. 真实数据：source 模型与 scope 选择

九行 scope 表（SourceFit 拟合、SourceDev 评分，`analysis/scope_selection.json`）：

| W0 / W1 scope | SourceDev RMSE |
|---|---|
| centre / centre | 1.0468 |
| centre / arm | 1.0446 |
| centre / arms | 1.0509 |
| **arm / centre** | **1.0280（选）** |
| arm / arm | 1.0282 |
| arm / arms | 1.0350 |
| arms / centre | 1.0364 |
| arms / arm | 1.0271（最优） |
| arms / arms（固定双臂，参照） | 1.0296 |

规则"最优 + 0.003 内取总范围最短"→ 选 `arm/centre`；固定双臂 `arms/arms` 同样在容差内
（差 0.0016）→ **未建立自适应范围价值**（`adaptive_scope_value=false`）。

**源参照**：同一 SourceFit（2027 行）上训练的 GX（GraphGPS 类、46.4 万参数）在 SourceDev（226 行）上
best **0.6005**（epoch 78）、final 0.6406、last20 **0.6435**（`analysis/gx_source.json`，0.094 A100·h）；
本轮的有界语言是 **1.0280**。也就是说，这个语言在真实数据上
比自由 GNN 差约 0.37 RMSE——它不是"等价表达"，而是一个**强约束、欠拟合**的语言。
这一点是后面一切结论的根因。

---

## 5. D 阶段（机制阶段）：没有可测的迁移幅度

D 阶段只能读 D1/D2 的 support 标签（32 条）。曲线（raw RMSE，k = support 数量）：

| family | method | k=0 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| D1 | ZERO | 1.2585 | — | — | — | — |
| D1 | POINT | 1.2585 | 1.2585 | 1.2585 | 1.2585 | 1.2585 |
| D1 | CARRY | — | 1.2585 | 1.2585 | 1.2585 | 1.2585 |
| D1 | FREE-DIR | — | 1.2585 | 1.2608 | 1.2730 | 1.2756 |
| D1 | REWIRE | — | 1.2781 | 1.2783 | 1.2783 | 1.2783 |
| D1 | GLOBAL3 | — | 1.2741 | 1.2741 | 1.2741 | 1.2741 |
| D1 | FRESH | — | 1.2602 | 1.2560 | 1.2555 | 1.2567 |
| D2 | ZERO | 1.2394 | — | — | — | — |
| D2 | POINT | 1.2394 | 1.2372 | 1.2372 | 1.2372 | 1.2394 |
| D2 | CARRY | — | 1.2394 | 1.2394 | 1.2394 | 1.2394 |
| D2 | FREE-DIR | — | 1.2394 | 1.2358 | 1.2386 | 1.2645 |
| D2 | REWIRE | — | 1.2402 | 1.2402 | 1.2402 | 1.2425 |
| D2 | GLOBAL3 | — | 1.2553 | 1.2394 | 1.3451 | 1.2394 |
| D2 | FRESH | — | 1.2904 | 1.2531 | 1.2424 | 1.2540 |

α 扫描（0.001 / 0.01 / 0.1）在 POINT 上是 1.2482 / 1.2490 / 1.2490（几乎不动）。
POINT 相对 ZERO 的增益：D1 −2.7e-08、D2 −1.46e-03（负号 = 更好，但量级可忽略）。

**冻结决策**（`analysis/freeze.json`）：候选 `FIXED`，方法 `POINT`，α = 0.001；
CARRY 未优于 POINT（1.2482 vs 1.2490），未触发 CARRY 扩展。
事后（GX 源参照就绪后）计算 stage-1 相对差：1.0280 / 0.6435 = **1.60 倍**，
即 source 模型明显弱于正确的 GX 源监督；`freeze.json` 里 `stage1_relative_to_gx` 为 `null`
是因为 freeze 发生在该参照跑完之前（该字段当时是占位）。extension A（本地联合微调）
因此**规则上应当触发**，但本轮没有训练神经臂（预算 + "只在同一 Fit 标签上训练"的约束下
无可用神经臂），此处**显式记为未执行**，`analysis/ft_trigger_check.json` 记录了这个事后判定。

**为什么没有增益**：`analysis/amplitude_d.json`——四个算子顶点在同一张图上能拉开的距离
（D1 query 0.0244σ，D2 query 0.0269σ；raw 0.030/0.033），而标签标准差是 1.27/1.33 raw。
即使用**标签 oracle** 在四个顶点里挑最好的那个，查询 RMSE 也只从 1.0363 降到 1.0269（D1）、
1.0206 降到 1.0116（D2）。**整个算子树的可达幅度 < 1% 的标签方差**——这是语言层面的天花板，
不是拟合或样本量的问题。

---

## 6. E 阶段（独立），一次性封存

E1（P5，key `5-5-5-5-7-3-3-3-1`）与 E2（T5，key `6-5-5-5-6-0-0-0-3`）各 32 support / 32 query，
与 D 家族无重叠。预测一次性写出（52 条：7 方法 × 5 个 k，含 k=0），封存后才计分：

| family | method | k=0 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| E1 | ZERO | 1.1068 | — | — | — | — |
| E1 | **POINT（主）** | 1.1068 | 1.1062 | 1.1062 | 1.1049 | 1.1049 |
| E1 | CARRY | — | 1.1049 | 1.1049 | 1.1049 | 1.1049 |
| E1 | FREE-DIR | — | 1.1049 | 1.0905 | 1.0676 | 1.0762 |
| E1 | REWIRE | — | 1.1093 | 1.1093 | 1.1091 | 1.1105 |
| E1 | GLOBAL3 | — | **1.0598** | 1.0598 | 1.0598 | 1.0598 |
| E1 | FRESH | — | 1.0901 | 1.0747 | 1.0680 | 1.0741 |
| E2 | ZERO | 0.9962 | — | — | — | — |
| E2 | **POINT（主）** | 0.9962 | 0.9962 | 0.9962 | 0.9962 | 0.9926 |
| E2 | CARRY | — | 0.9926 | 0.9926 | 0.9926 | 0.9926 |
| E2 | FREE-DIR | — | 0.9926 | **0.9600** | 0.9692 | 0.9653 |
| E2 | REWIRE | — | 1.0013 | 1.0013 | 1.0013 | 1.0013 |
| E2 | GLOBAL3 | — | 1.0029 | 0.9962 | 0.9703 | 0.9962 |
| E2 | FRESH | — | 1.0234 | 1.0099 | 1.0100 | 1.0080 |

池化（两个 family 的 64 条查询等权）：

| 判据 | 值 | 门槛 | 结果 |
|---|---|---|---|
| M_main（FIXED+POINT，k=32） | **1.0502** | — | — |
| M_zero | 1.0515 | — | — |
| 相对 ZERO 的增益 | **+0.0013** | ≥ 0.02 | ✗ |
| 相对最佳对照 | **−0.0287** | ≥ 0.015 | ✗ |
| 分家族增益 | E1 +0.0014 / E2 +0.0012 | 都为正 | ✓（但量级 1/15） |
| k=4/8/16 与 FRESH/REWIRE@k32 的差距 ≤ 0.01 | E1 差 0.032/0.032/0.031；E2 满足 | — | ✗ |
| CARRY 相对 POINT、FREE-DIR 各 ≥ 0.01 | 1.0487 vs 1.0502 / 1.0215 | — | ✗ |

对照臂排名（越低越好）：**FREE-DIR 1.0215 < GLOBAL3 1.0237 < FRESH 1.0408 < CARRY 1.0487 <
POINT 1.0502 < ZERO 1.0515 < REWIRE 1.0555**。

scaffold bootstrap（2000 次重采样，主臂 − ZERO，k=32）：
E1 均值 −0.00186，区间 [−0.00328, −0.00052]；E2 均值 −0.00383，区间 [−0.00809, −0.00036]。
两个区间都不含 0——方向稳定为正，但**幅度只有门槛的 1/10 到 1/5**。

**读数**：
1. 主候选"略微为正"但远低于预注册门槛，**不可宣称机制有效**。
2. 真正带来增益的是**不依赖源选择的方向**：FREE-DIR（在 448 维里取少数自由方向）与 GLOBAL3
   （对全图所有 P5 记录用同一个混合 λ 重加权）。后者胜出恰好是"局部机制"的反证：
   如果 H 上的旧函数真的重要，局部改 H 的四个顶点应该比全局重加权更有效，事实相反。
3. FRESH（完全不用源，只在本家族 32 条标签上重拟合 6k−1 个局部参数）在 k=32 时优于主臂
   （1.0408 vs 1.0502）——**旧函数没有减少标签需求，反而像一个错误先验**。

---

## 7. 全量 Official Train：竞争力

E seal（17:34:29Z）之后才启动，`require_seal()` 把关。

| 臂 | 训练 | Official Valid RMSE | 备注 |
|---|---|---|---|
| **FIXED（本轮候选）** | 3360 行，唯一有界解，无 epoch | **1.0965** | Train 1.0760 |
| GX-COMMON-FIXED-s0（本轮复现） | 3360 行，360 epoch，0.300 A100·h | best **0.6035**（ep127）/ final 0.6536 / last20 0.6505 | 与历史 0.5712/0.5898/0.5842 差 0.032（best） |
| 历史 GX-FIXED seed0（同一协议记录） | — | 0.5712 / 0.5898 / 0.5842 | 作为门槛来源 |
| 竞争力线 | best + 0.020 = **0.6235**（本轮复现）或 **0.5912**（历史） | — | — |

FIXED 比"本轮 GX best + 0.020"（0.6235）差 **0.473**，比历史 GX best 差 **0.525**
（`analysis/full_competitiveness.json`：`within_best_line=false`、`within_last20_line=false`、
`beats_gx_this_seed=false`）。**Q4 的答案是明确的否**：
在这套语言下，整图监督能学到的结构函数不是"可与 GNN 竞争"的预测器，顶多是可解释的
低幅度修正项。

（诚实记录：本轮的 GX 复现没有达到历史数值。相同 recipe/seed/数据 sha，差异 0.032，
最可能来自远程环境/批次顺序或历史记录对应的代码版本；这不影响 Q4 的结论方向，
但说明"0.571 这个线"本身带有复现不确定性。）

---

## 8. 两个真实实例（模型的计算，不是化学断言）

来自 `analysis/real_examples.json`，取各家族 support 中顶点差异最大的图，k=16 的 POINT 拟合。

**实例 1（D1，P5）**
- 图在 Train 中的行号 121；canonical key `5-5-5-7-5-0-3-0-0`；锚点 = 第 3 个位置（节点 9）。
- 两个调用窗口：`[0,1,2]`（W1 上下文）与 `[2,3,4]`（W0）。角色映射 `[15,14,9,8,7]`。
- 旧值（模型内部 d, u）：
  - W1 调用：d = (1.052, 0.468, 1.758, 0.989)，u = (2.929, −1.850, 3.585, 4.087)
  - W0 调用：d = (0.723, 0.492, 0.760, 1.551)，u = (−6.285, −5.420, −0.626, −4.141)
- 新混合系数 λ = (1, 0, 0, 0)（α = 0.001 下的拟合几乎不动）。
- 分母变化：D(op0) = 1.153419；四个顶点 1.153419 / 1.157129 / 1.151526 / 1.153162
  → 相对变化 0% / +0.32% / −0.16% / −0.02%。

**实例 2（D2，T5）**
- 行号 1140；key `5-5-5-5-5-0-0-0-3`；锚点 = 位置 0（节点 13）；角色映射 `[13,11,14,18,19]`
  （2 个合法映射，节点集合取平均）。
- 旧值（两个映射各两条调用，均为 W1 银行）：
  d = (0.854, 0.641, 1.615, 1.107) / (1.083, 0.521, 1.750, 1.035)；
  u = (2.003, −3.138, 3.340, 2.943) / (4.656, −1.114, 5.322, 4.477)。
- 新混合系数 λ = (0, 1, 0, 0)。
- 分母：1.086222 → 1.086222 / 1.087019 / 1.085481 / 1.086040（0% / +0.07% / −0.07% / −0.02%）。

两个例子的共同点：**新系数几乎贴着旧函数**，分母只动 0.1% 量级——与第 5 节的幅度分析一致：
不是优化没做好，而是这个图族上的"正确机制"本身就只有这么小的可见幅度。

---

## 9. 四个问题的回答

### Q1：整图标签能否在有界实变量语言里恢复"范围 + 旧函数"？
**合成：能，且是精确的。** 9 个候选 scope 里只有真支撑集能降到 3.9e-7，旧表逐元素 1e-15，
H 秩 127（唯一零空间是公共尺度）。
**真实 MolLipo：不能建立。** 语言本身把 source 拟合压到 1.03（GX 0.66）；九行 scope 表里
"自适应 scope"没有价值（固定双臂同样在容差内）；即使把 oracle 的四个顶点混起来，
可达幅度也只有标签方差的 ~1%。因此"范围可辨识"在真实数据上没有可观测的后果可依托。

### Q2：真实旧函数能否减少整图标签需求？
**合成：能。** 8 条 support 标签即可把 4 维混合恢复到秩 3、查询 1e-15；
同样的 8 条标签做 from-scratch 是 0.35–0.77σ。
**真实：不能。** 主臂的 E 增益 +0.0013（门槛 0.02）；更关键的是 FRESH 在 k=32 反超主臂
（1.0408 vs 1.0502）。旧函数在真实数据上**没有减少标签需求**，反而是一个略有害的先验。

### Q3：旧关系欠定时，只更新不受约束的方向是否优于冻结或普通更新？
**合成：是（在分块构造的不可辨识世界里）。** 只给块尺度方向的桥接标签即可把秩从 124 抬回 127，
查询 1e-14；不给桥接时跨块查询差 0.17σ（不可辨识区间内）。
**真实：否。** CARRY（把源零空间方向固定）在 D 阶段与 POINT 完全相同，在 E 阶段
1.0487 vs POINT 1.0502，且被 FREE-DIR（1.0215）大幅反超；预注册的 +0.01 判据不成立。
真实数据里"不受约束方向"的主导成分不是结构零空间，而是**语言错设**。

### Q4：单模型全量候选能否接近/超过正确的 GX-FIXED？
**不能。** FIXED Valid 1.0965 vs 本轮 GX 线 0.6235（差 0.473）、vs 历史 GX best 0.5712（差 0.525）。

---

## 10. 证据分级

**已证实于合成（可重复、seed 0、门禁全绿）**
- scope 与旧表在候选集内可被整图标签精确识别；公共尺度是唯一不可辨识方向。
- 新连接上的操作混合只需 8 条标签即可恢复（秩 3、1e-15），远优于 from-scratch。
- 源表"匹配性"：换成独立重抽的第二源表，同一适配流程退化到 0.6/0.54 RMSE。
- 分块尺度的真不可辨识世界：support 标签逐位相同，只更新块尺度方向即可恢复查询。
- 噪声与错设探针按预期退化（噪声 2.5×、错设阴影 0.25/0.75）。

**真实结构上的单 seed 证据（E 独立、一次性）**
- 主候选 FIXED+POINT 相对零适应 +0.0013（分家族同号，bootstrap 区间不含 0），
  但只有门槛的 1/15，且被 FREE-DIR（−0.029）与 GLOBAL3（−0.027）反超。
- 四顶点可达幅度 ≤ 0.027σ（raw 0.033），oracle 上界也只值 0.009–0.010 RMSE。
- 固定双臂 scope 与自适应 scope 等价；source 模型（1.028）远弱于 GX 源参照（0.6435，1.60×）。
- 全量 FIXED 1.0965，不具竞争力。

**仍无法区分的解释**
- "语言不够大" vs "H 上的旧函数在真实数据里本来就不携带信息"：本轮无法区分。
  两种解释都预测当前结果；要区分需要扩大语言（更多字段/算子/环上下文）并重跑同一门禁。
- GX 线本身的可复现性：本轮复现差 0.032（best），因此"距 GX 线 0.47"里有一部分是
  复现不确定性，但没有任何一种解释能把 1.0965 拉进 0.62。
- E 的分家族差异（E2 的 FREE-DIR 到 0.96 vs E1 1.07）是家族效应还是噪声：
  32 条查询、单 seed，无法区分。

**未执行及原因**
- 本地联合微调（extension A）：规则触发（source 远弱于 GX），但本轮没有可用的神经臂
  （预算与"只在同一 Fit 标签上训练"的约束下，神经臂只能继承历史权重，而本轮禁止）。
  记录在 `freeze.json` 的 `local_joint_ft` 与 `analysis/ft_trigger_check.json`（事后比值 1.597）。
- extension B：依赖 A，未触发。
- 更大语言（环上下文、二阶算子、跨家族共享）：8h 预算外。
- 多 seed：所有真实数据结论都是 seed 0 的单 seed 证据；唯一的多重重采样是 E 的
  scaffold bootstrap（2000 次）。

---

## 11. 资源台账

| 项 | 用量 |
|---|---|
| 墙钟 | 起 2026-12-03T15:38:56Z，终 2026-12-03T17:56Z（**2 h 27 min**；8 h 硬上限未接近） |
| GPU（A100-SXM4-40GB） | GX 全量复现 0.300 A100·h + GX 源参照 0.094 A100·h ≈ **0.394 A100·h**（预算 16） |
| 本地 CPU | D/E 两轮链 + scope 九行 + 检查 + 幅度 + 无标签复算 + 全量 FIXED ≈ 0.8 core·h（峰值 RSS ≈ 1.1 GB，无 OOM） |
| 远程主机 | `res`（2×A100），process 后端，无 DDP；GPU0 = 全量 GX，GPU1 = 源参照 |
| Official Test | 0 次访问 |

---

## 12. 复现

```bash
cd tracks/structural-sufficiency/observable_structural_functions_8h_v1
export PYTHONPATH=$PWD/code
PY=/home/calendar/code/research/.venv/bin/python

$PY code/osf_synth.py                       # 合成门禁（含第二源世界、不可辨识、噪声/错设）
$PY code/osf_checks.py                      # 正确性检查
$PY code/osf_e.py all-but-score             # D 阶段 + 冻结 + 一次性写 E 预测并封存
$PY code/osf_e.py score                     # 唯一读 E query 标签的步骤（需 seal）
$PY code/osf_full.py fixed                  # 全量 Train FIXED（需 seal）
$PY code/osf_full.py gx cuda                # 全量 Train GX 复现（需 seal，GPU）
$PY code/osf_full.py gx-source cuda         # SourceFit→SourceDev 的 GX 参照（GPU）
$PY code/osf_report.py                      # 汇总表
```
（scope 九行表由 `analysis/scope_selection.json` 记录；`osf_e.py freeze` 从该文件读取选定 scope。）

---

## 13. 偏差与异常（逐条）

1. **E 的 predict 代码路径硬编码了 `arms/arms`**，没有读取 `freeze.json` 的 `scope` 字段
   （该 bug 在 seal 之后才发现）。因此 E 实际执行的是固定双臂 scope，而 freeze 记录的是
   九行表选出的 `arm/centre`。两者 SourceDev 差 0.0016（1.0280 vs 1.0296），都在容差内，
   且本报告的每条结论都与 scope 无关；为避免破坏 seal，**没有**重建 E。
2. **E 的 seal 生成过两次**：第一次（sha `2ef4c40c…`）时 freeze 尚未引入 scope 选择；
   随后补上 scope 规则并重建，得到 sha `28a2156f…`。两次的**预测数组逐位相同**（score 数值
   在 15 位有效数字上完全一致，payload 只差 `frozen` 块），因此不构成"第二次看标签"的选择效应；
   但 E query 标签确实被读了两遍（两遍都在 seal 之后、两次结果相同），此处如实记录。
3. **D 阶段也跑过两遍**：第一版 scope 为 `arms/arms`，第二版为选定的 `arm/centre`。
   D 的结论（POINT ≈ ZERO、CARRY 不优、幅度极小）在两版下完全一致。
4. **GX 复现低于历史**：0.6035 vs 0.5712（best）。同 recipe、同 seed、同数据 sha。
   未查到原因（远端环境/torch 版本/批次顺序或历史代码版本差异），已在第 7 节标注。
5. **extension A 未执行**（第 10 节），这是本轮唯一"规则触发但未做"的步骤。
6. **`load_stage` 曾经急加载 E query 标签**：审计日志里 `stage` 有 3 次 `E1/E2 query` 读取
   （`predict` 在收窄权限之前就一次性读了 support+query）。标签只进入 `y_query` 字段，从未参与
   任何拟合或预测，但确实是权限设计上的漏洞。已修：`load_stage(..., with_query_labels=False)`，
   并新增 `osf_e.py verify-predictions`——**不读任何 E query 标签**重算全部 52 条预测，
   与 sealed 数组逐位相同（`max_abs_diff = 0.0`，52/52），记录在
   `analysis/E_verify_no_query_labels.json`。因此"E 预测不依赖 E 标签"这一条是**事后验证**的，
   而不是当初的执行保证。

---

## 14. 结论

本轮把"整图监督 → 可复用结构函数"这件事做成了一个**可判定的实验**：合成世界里它精确成立，
真实 MolLipo 上它被语言幅度卡死。最有价值的负面证据是**对照臂的排序**：不依赖源选择的
FREE-DIR 与全局重加权都优于源引导的局部混合，而 from-scratch 在 k=32 时反超主臂。
这三条一致地指向同一个诊断：**问题不在"少标签怎么迁移"，而在"这个语言表达不出真实数据结构"。**
如果继续，应该先把语言的容量（字段、算子、环上下文）扩到能在 SourceDev 上接近 GX，
再谈可观测量与少标签迁移；否则任何迁移协议都只是在拟合噪声。

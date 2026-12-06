# 真实结构功能耦合与预测计算缺口审计 — REPORT

Round: `task_grounded_structural_coupling_audit_v0`
Base: `27d14c36`（执行前与 `origin/main` 一致）
Status: **PASS（20/20 工程门控）／主分析资格 `INSUFFICIENT_TWO_SITE_SUPPORT`**
CPU only，无 GPU，无神经网络训练，Official Test 未读取。
Decision: **`DATA_SUPPORT_INSUFFICIENT`**，同时成立
`NO_TRANSFERABLE_RELATION_EVIDENCE`、`RELATION_SIGNAL_WITHOUT_ESTABLISHED_MODEL_GAP`、
`READOUT_MEDIATED_INTERACTION_EVIDENCE`；**不成立** `TARGETED_COMPUTATION_RESEARCH_JUSTIFIED`。

---

## 0. 首页：七个问题

### Q1 是否有足够严格的真实观测？

**有，但“同一对编辑跨核心重复”这一条几乎不存在。**

| 数据集 | 严格双位置矩形 | exact 核心 | 完整分子 | edit-pair types | 重复类型（≥3 Fit 核心 & ≥2 Check 核心） | 判定 |
|---|---:|---:|---:|---:|---:|---|
| PCQM Train1M | **4,933** | 3,425 | 19,732 | 4,606 | **2** | `INSUFFICIENT_TWO_SITE_SUPPORT` |
| PCQM Official Valid | 333 | 202 | 1,332 | 333 | 0 | 仅用于冻结模型外部诊断 |
| MolLipo Train | 140 | 140 | 560 | 140 | 0 | `INSUFFICIENT_TWO_SITE_SUPPORT` |
| ZINC Train10000 | — | — | — | — | — | `RESOURCE_BLOCKED` |

PCQM 的 4,933 个矩形全部通过“四分子独立重组 == 原始完整图（含立体）”、
四端点分子身份两两不同、端口不同、编辑区域不重叠、Fit/Check 核心隔离、
分子不跨角色等检查。矩形数量远超门槛（Fit 3,710 / 2,541 核心；Check 1,223 / 884 核心），
但 **4,606 个 edit-pair types 中只有 2 个在 ≥3 个 Fit 核心和 ≥2 个 Check 核心中出现**，
满足该条件的 Check 矩形只有 5 个（门槛 50）。

限制的来源是可解析的：64 个冻结 primary64 片段类型给出一对编辑
`(S0→S1, T0→T1)`，其类型空间是“单轴编辑对 × 单轴编辑对”的笛卡尔积。
在 exact-core 观测里，每个核心通常只贡献 1–3 个 S 轴与 1–3 个 T 轴配对，
所以同一对编辑几乎不会在第二个 exact core 上再次出现。
这不是采样不足导致的：合格 exact context 有 419,290 个，本轮按 hash 顺序用满
100,000 个上限；把上限放大只是线性增加矩形，不能把 4,606 个类型压缩。

ZINC 未构建目录：Official Train10000 的 raw 图只保留整数 atom/bond type 编码，
本轮规则禁止从编码反推化学属性；重建带端口颜色证书（`pynauty`）在剩余预算内
会挤掉 PCQM 的标签与模型审计。因此标记 `RESOURCE_BLOCKED`，只报告冻结的一次切割事实
（66,494 cells、61,796 contexts、64 primary S types），**不**把它解释为“ZINC 没有耦合”。

### Q2 结构功能耦合是否存在可复用规律？

**存在大量真实非加性，但没有可复用的简单编辑身份规律。**

在 4,933 个 Train 矩形上（`scale_I = 0.2293 eV`，由 Fit 的 `mean|I|` 定义）：

| 量 | 值 |
|---|---:|
| mean(I) | +0.0113 eV |
| median(I) | −0.0027 eV |
| sd(I) | 0.3663 eV |
| mean(\|I\|) | 0.2293 eV |
| \|I\| q90 / q95 / q99 | 0.577 / 0.814 / 1.360 eV |
| mean(\|I\|) / mean(单次编辑幅度) | 0.672 |
| 两个编辑轴的作用方向反转比例 | S 轴 30.1%，T 轴 27.3% |

非加性不是个别异常：`|I|` 的中位数 0.125 eV，而单次结构编辑的中位幅度约 0.17 eV。
也就是说 **约 2/3 的单次编辑幅度在双差里不能相加**。

但把这一现象变成“可复用规律”失败了。B1（按 edit-pair type 的 Fit 中位数 + 支持收缩
`n/(n+5)`）在 Check 上的 core-equal MAE 0.2241，**比零交互 B0 的 0.2233 更差**；
配对核心 bootstrap 的 ΔMAE = +0.0008，95% CI [−0.00003, +0.00165]。
这与 Q1 的稀疏性一致：B1 在 Check 的 1,223 个矩形里几乎全部落到“未见类型 → 0”，
本质退化成 B0。

### Q3 真实结构关系是否比单独局部内容更有价值？

**没有。REL 没有稳定优于 LOCAL，REL-NULL 对照本身没有功效。**

| Check（n=1,223，884 核心） | MAE | core-equal MAE | pair-macro MAE | Pearson | 方向准确率 |
|---|---:|---:|---:|---:|---:|
| B0 | 0.2240 | 0.2233 | 0.2251 | — | — |
| B1 | 0.2245 | 0.2241 | 0.2256 | 0.073 | 0.06 |
| LOCAL | 0.2310 | 0.2308 | 0.2323 | −0.009 | 0.50 |
| REL | 0.2324 | 0.2327 | 0.2337 | −0.022 | 0.51 |
| REL-NULL | 0.2323 | 0.2320 | 0.2335 | −0.013 | 0.50 |

- REL − LOCAL 的配对核心 ΔMAE = **+0.0019**（95% CI [+0.0003, +0.0036]），方向是 **REL 更差**。
- REL − B1 = +0.0086 [+0.0054, +0.0118]，同样更差。
- 五个方法在同一 Check 集合上评价，Ridge 配方、标准化、词表全部 Fit-only。
- 收益不来自组成/核心大小：LOCAL 已经包含这些量且本身不优于 B0。
- **NULL 无功效**：关系块按 `(edit_pair, core-size bin)` 分层置换，但 edit-pair 近乎唯一，
  Fit 只有 88/3,585 个分层 ≥2 行，Check 只有 11/1,212 个；
  实际非零变化覆盖 Fit 5.6%、Check 1.6%，因此标记 `LOW_RELATION_NULL_POWER`，
  **不能**用 REL-NULL 比较宣称或否认关系优势。

### Q4 现有强模型已经学到了什么？

**冻结 W3 明显学到了双编辑联合响应，远超任何简单规则。**

PCQM Official Valid 的 333 个严格矩形（202 核心，1,332 个真实分子；全部通过重组核验）：

| 方法 | I MAE (eV) | core-equal MAE | Pearson | 方向准确率 |
|---|---:|---:|---:|---:|
| ZERO | 0.2740 | 0.2534 | — | 0 |
| B1（Train 迁移） | 0.2739 | 0.2531 | 0.024 | 0.03 |
| LOCAL（Train 迁移） | 0.2805 | 0.2601 | 0.077 | 0.50 |
| REL（Train 迁移） | 0.2817 | 0.2622 | 0.060 | 0.48 |
| **W3 冻结** | **0.1332** | **0.1389** | **0.900** | **0.717** |

- W3 端点正常绝对误差：均值 0.0817 eV，中位 0.0581 eV（checkpoint Valid MAE 0.1278 eV）。
- 双差误差 0.1332 eV **不是**“端点误差叠加”的算术结果：一个双差含四个端点误差，
  端点 MAE 0.082 与双差 MAE 0.133 同量级，说明联合响应本身被正确追踪了一部分，
  但也保留了约 0.13 eV 的残差。
- W3 − REL 的配对核心 ΔMAE = **+0.1234**（95% CI [+0.0861, +0.1665]），差距不是个别核心。
- Official Valid 历史研发中已被使用，**不是严格盲测**。

### Q5 有没有识别出真实、可利用的模型缺口？

**没有达到“可利用缺口”的证据门槛。**

预注册的 `RELATION_ALIGNED_MODEL_GAP` 需要 REL 本身先成立（§10.4）。REL 没有优于 LOCAL，
`d_rel = I_REL − I_LOCAL` 不构成“由真实关系学到的增量”，因此该诊断**未执行**，
`model_gap.json` 记为 `NOT_APPLICABLE_NO_RELATION_SIGNAL`。

直接比较也给出同一方向：在 W3 的评价集合上，REL core-equal MAE 0.2622，W3 0.1389；
把 REL 的增量加到 W3 上没有任何预注册理由。**现有冻结模型的双差预测已经远好于本轮所有
CPU 规则**，且残差与“关系特征”没有可验证的对应。

### Q6 这种功能交互一定需要联合结构编码吗？

**不需要——至少在本轮可审计的子集上，非线性读出已经能表达联合响应。**

W3 的等价重写 `f(G)=H(U(G),g(G))`、`U(G)=Σ_v φ(h_v)` 在 1,332 个真实分子上复算通过，
`H(U,g)` 重建的最大误差 **8.43e-7 eV**（容差 1e-5）。按标签盲状态分类：

| 类 | 定义 | 矩形 / 核心 | mean(\|I_true\|) | I_model MAE | 端口距离均值 |
|---|---|---:|---:|---:|---:|
| R0 | 局部记录精确可加，g 也可加 | 15 / 14 | 0.139 | 0.083 | 4.33 |
| R1 | 局部记录精确可加，g 不可加 | **198 / 125** | 0.247 | 0.127 | 4.21 |
| R2 | 局部记录不可加 | 120 / 74 | 0.336 | 0.150 | 1.56 |

- **R1 占 59%**：两次编辑的局部根记录多重集满足 `E12 = R11−R10−R01+R00 = 0`，
  但全局描述符 `g` 不可加。也就是说模型输入侧“局部结构独立、全局读出联合”已经
  携带了真实非加性所需的信息，且 W3 在这些矩形上把 I 预测到 0.127 eV（相对 ZERO 0.247 有改善）。
- **R0 只有 15 个矩形（14 核心，< 30 的预注册描述门槛）**：只能作描述性证据。
  在这个子集里局部记录与 g 都精确可加，非加性只能来自非线性读出 `H`；
  W3 的 I MAE 0.083 eV 与 mean|I| 0.139 eV 相当，说明 H 的非线性承担了这部分响应。
  但 15 个矩形不足以宣称稳定。
- **R2 的端口距离均值 1.56**（R0/R1 约 4.2）：局部记录不可加的矩形集中在两个编辑端口
  很近的情况，此时两个片段共享一个根记录邻域，`E12` 非零是局部重叠的必然结果。
  这是“联合结构编码”唯一在证据上站得住的场景，但它同时是**距离很近**的场景，
  与“远距离片段需要跨结构消息传递”的假设方向相反。

因此不能把全部非加性解释为“缺少跨结构隐状态传播”。R1 与 R0 合计 213/333（64%）
的矩形在局部记录层面已经精确可加。

### Q7 这对科研路线意味着什么？

按预注册决策列表：

- **情况 A `DATA_SUPPORT_INSUFFICIENT`（主结论）**：严格双位置矩形充足，
  但“同一对编辑跨 exact core 重复”的支持严重不足（2 个类型、5 个 Check 矩形），
  因此**以“可复用编辑组合规律”为核心的规律发现路线在当前严格双位置观测下无法完成**。
  这不是“真实功能规律不存在”；PCQM 上 4,933 个真实矩形的非加性是明确的。
- **情况 B `NO_TRANSFERABLE_RELATION_EVIDENCE`**：在可比的 Check 集合上，
  编辑身份（B1）、局部内容（LOCAL）、真实关系描述（REL）都没有超过零交互；
  因此不应依据当前描述符施加新的结构组合约束。
- **情况 C `RELATION_SIGNAL_WITHOUT_ESTABLISHED_MODEL_GAP`** 与
  **情况 E `READOUT_MEDIATED_INTERACTION_EVIDENCE`** 同时成立：
  W3 已经能表达相当一部分联合响应（I MAE 0.133 vs 0.274），
  且 64% 的可审计矩形落在局部记录精确可加的状态类里。
  因此**当前最值得投入的不是增加跨结构交互模块，而是理解并表达已有有效计算**。
- **不成立** `TARGETED_COMPUTATION_RESEARCH_JUSTIFIED`：没有观察到由真实关系描述
  带来的、已有模型之外的稳定残差增量。

本轮不设计、不启动下一轮模型；结论交由研究者讨论。

---

## 1. 资产、身份与防重复

| 项 | 值 |
|---|---|
| 起点 commit | `27d14c36`（= `origin/main`） |
| MolLipo 数据 | `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`，SHA-256 `f737da46…38c4`（与任务给定值一致） |
| PCQM 标签 | `structural_functional_equivalence_followup_v1/data/pcqm_labels.npy`（3,746,620 行 train+valid），只按 mol→row_id allowlist 读 |
| PCQM 一次切割缓存 | `structural_functional_equivalence_v0/data/cells_pcqm_{train_1m,valid}.*`（只读） |
| W3 checkpoint | `lcrc_pcqm4mv2_efficiency_width_v1/runs/PCQM_W3_1M/checkpoint_best_valid.pt`，SHA-256 `f4175f14…b5ac` |
| 结构重放 | `structural_state_action_v0/code/ssa_{data,state,records}.py` 原样继承 |
| Test | 0 行进入任何结构、标签、模型或指标 |

防重复对应关系见 `analysis/historical_nonduplication.json`：

- SSTA（59,214 个单替换 × 环境矩形）与本轮的区别是**第二次变化必须是另一个真实可核验的
  局部结构替换**，而不是任意两个环境。本轮不重跑 SSTA 的查表或响应学习。
- SFEC v0/v1 已给出 exact C/S 切割与真实交叉观测；本轮只在既有一次切割缓存上做二次切割，
  不复核查表。
- `fgcr_joint_response_increment_audit_v0` 做的是另一个冻结模型的通道拆分（MolLipo），
  与本轮的双位置矩形对象不同。
- 仓库内未发现已有的严格三片段双位置等价分析；本轮结果为首次。

---

## 2. 方法（执行摘要）

1. **目录**：PCQM 在 frozen `primary64` 单元上取“≥2 个不同 S 类型”的 exact context，
   按 `hash64` 固定顺序处理 100,000 个（共 419,290 个合格）；对每个 context 的真实
   带属性图做第二次单桥切割，pendant T 必须落在 primary64，剩余双端口核心 C0 用
   RDKit atom-map 1/2 的 canonical isomeric SMILES 作为 key（节点重编号不变，端口对调不同键）。
2. **矩形**：按 C0 分组，枚举 T 对 × S 对；要求四个完整分子身份两两不同、
   每个 `(C,S,T)` 单元唯一对应一个分子；按固定 hash 每核心最多 16 个，
   按核心 hash 顺序贪心保证一个分子不进入两个核心统计组。
3. **重组核验**：用 `C0 + S + T` 三片段独立组装（端口键类型来自真实 cut bond），
   与原始数据集 canonical isomeric SMILES 精确比较；仅接受完全相等者。
4. **冻结**：`rectangle_manifest.csv` 在任何标签读取之前写出；
   之后才打开 `pcqm_labels.npy` 生成 `rectangle_labeled.csv`。
5. **探针**：B0 / B1 / LOCAL / REL / REL-NULL，Ridge λ=0.01，target `I/scale_I`，
   每核心等总权重，Fit-only 标准化与词表，Check 未见类别为全零，截距不惩罚。
6. **模型**：对 Official Valid 的 333 个冻结矩形跑一次 W3 前向，计算四端点预测与
   `I_model`；Train 拟合的 B1/LOCAL/REL 直接迁移。
7. **状态**：对同 1,332 个分子做一次前向，`U(G)=Σφ(h_v)`、`H(U,g)` 重建，
   局部根记录多重集整数双差 `E12`、`δ12U`、`δ12g`，按标签盲规则分 R0/R1/R2。

---

## 3. 关键负结果与它们的边界

1. **B1 不比 B0 好**：不能读成“编辑组合没有规律”。B1 是强身份查表，在
   edit-pair 几乎唯一时必然退化；它只说明“以本轮 64×64 片段类型为字母表的简单复用
   在当前 exact-core 数据上不可估计”。
2. **LOCAL/REL 都不比 B0 好**：不能读成“结构关系无用”。探针的输入是有限统计摘要，
   且训练集 Fit 只有 3,710 个矩形、9,320 个特征维度，容量/支持都不足以否定关系本身。
3. **REL-NULL 无功效**：不能把 REL ≈ REL-NULL 读成“关系没有作用”。
   置换覆盖率 1.6%–5.6%，已标记 `LOW_RELATION_NULL_POWER`。
4. **W3 端点误差 0.082 eV / 双差误差 0.133 eV**：不能把双差误差直接解释为“缺少交互模块”。
   双差含四个端点误差，且 R2 子集（端口距离近）的双差误差更大是结构重叠的预期结果。
5. **MolLipo 140 个矩形**：不能读成“Lipi 没有双位置耦合”。它只有 3,360 个分子，
   严格 exact-core 双位置观测天然稀少。

---

## 4. 图表

| 文件 | 内容 |
|---|---|
| `figures/fig1_rectangle.png` | 一个真实矩形：相同核心灰、S 编辑蓝、T 编辑橙，四个真实标签 |
| `figures/fig2_reuse.png` | 同一 edit-pair type 的 I 分布（top 10）+ 五种探针的 Check core-equal MAE |
| `figures/fig3_model.png` | `I_true` vs `I_model` 散点（W3）+ 规则/模型 MAE |
| `figures/fig4_mechanism.png` | R0/R1/R2 支持量与各自 `I_true` 分布 |

案例（`analysis/cases.json`）：2 个固定 hash 的普通案例、2 个模型最准确、
2 个模型失败最大；选择规则写在文件里，不是叙事挑选。

---

## 5. 资源与停止

- 实际墙钟：结构目录与核验约 4 min（PCQM Train 2 min、Valid 15 s、MolLipo 9 s），
  标签与探针约 40 s，W3 前向与状态重放 8 s，其余为报告与核查。
  峰值 RSS **1.18 GB**，16 CPU 线程上限，GPU 0 h，训练 0 次，bootstrap 2,000 次。
- 未执行分支：ZINC 双位置目录（`RESOURCE_BLOCKED`）、`d_rel` 模型缺口诊断
  （`NOT_APPLICABLE_NO_RELATION_SIGNAL`）、leave-one-edit-pair-type-out 敏感性
  （重复类型不足，无法构成有意义的留一）。
- 本轮到此停止：不训练新模型、不扩大结构词表、不放松 exact core、不追加 seed/rank/架构，
  不自动启动下一轮。

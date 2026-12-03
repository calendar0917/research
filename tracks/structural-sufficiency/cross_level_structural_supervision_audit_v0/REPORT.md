# CLSS-v0 — Cross-Level Structural Supervision Audit

**参考 commit**: `a182c06f`  
**分析 commit**: `3743700b833fadcb58cff20bf50209f787e1614f`  
**协议**: `PROTOCOL.md`，sha256 `433cafece9307cbe84633af6a98c0f7d5895a0a635a48bbd1a32d86286ecc358`  
**冻结配置**: `configs/frozen.json`，文件 sha256 `91ce6c0c5c1a36ce732917dbd8fca7cda44ef768cecfbd0cc0017cddbdcda17f`；canonical config sha256 `18adee0fcbd24178b76223afd54201ee75212c34a08afa51878c16a72fd43c5b`  
**日期**: 2026-12-03  
**最终判定**: MolLipo = `INSUFFICIENT_CROSS_LEVEL_SUPPORT`；PCQM4Mv2 = `COMPOSITION_CONFOUND_UNRESOLVED`

> 一句话结论：PCQM4Mv2 1M 前缀上存在稳健的**一般跨层秩关联**（独立对象标签差 vs 父图标签差，PANEL-DISJOINT Spearman = 0.591，95% bootstrap CI 0.489–0.683），但严格组成匹配子集只有 **27** 个 PANEL-DISJOINT 观测（低于预注册的 30），且更宽松的卤素分组敏感性仅 **0.097**；因此不能确认独立对象标签的增量信息，组成混杂未解决。MolLipo 结构支持不足，未读取其标签。

---

## 0. 首屏：Q1–Q5

### Q1. 一个真实结构作为独立带标签分子时，其性质知识能否在它作为组件出现在其他完整图中时，为父图性质计算提供信息？

**答：一般关联存在，但不能确认“独立对象标签增量”。**

- PCQM4Mv2 1M：PANEL-DISJOINT（n = 193）上 `d0`（两个 Anchor 的独立分子标签差）与 `dC`（同一父图内换掉该组件后的父图标签差）的 Spearman = **0.591**，Pearson = **0.590**，方向一致率 = **0.728**；bootstrap 95% CI = **0.489–0.683**。
- 但严格 exact-element 组成匹配的 PANEL-DISJOINT 只有 **27** 个观测（n < 30），Spearman = 0.439，方向一致率 = 0.593；更宽松的 halogen-grouped 敏感性 n = 5,692，Spearman 仅 **0.097**。
- 因此不能把一般关联归因于“独立对象标签”本身；最终判定 `COMPOSITION_CONFOUND_UNRESOLVED`，而不是 `CROSS_LEVEL_SIGNAL`。
- MolLipo 支持不足（6 个 Anchor 对、2 个 PANEL-DISJOINT），未进入 Phase B，未读取 `labels_train`。

### Q2. 这种信息是否呈现单调/分级关系？

**答：秩层面单调/分级，但幅度未校准。**

- PANEL-ALL pair-equal：n = 40,576，Spearman = **0.709**，Pearson = **0.648**，方向一致率 = **0.785**。
- PANEL-DISJOINT：n = 193，Spearman = **0.591**，方向一致率 = **0.728**。
- 但直接把 `d0` 当作 `dC` 的预测值（`ANCHOR` 预测器）时，PANEL-DISJOINT MAE = **1.296**，比 `ZERO` 预测器的 **0.536** 更差；说明只有方向/秩的信息，没有可用的绝对幅度校准。

### Q3. 这种关系是否连续/分级地跨环境成立？

**答：方向在环境中稳健，但幅度强烈依赖环境，不是常数偏移。**

- 每个 Anchor 对只取一个哈希环境：n = 40,576，Spearman = **0.636**，方向一致率 = **0.733**。
- 去掉重复身份：n = 66,173，Spearman = **0.565**，方向一致率 = **0.704**。
- 去掉出现最多的 Anchor `CCC`（占 10.27% 观测）：PANEL-DISJOINT 剩余 n = 192，Spearman = **0.593**，方向一致率 = **0.726**；leave-one-pair-out 的 193 个 Spearman 全部为正（0.584–0.605）。
- 环境异质性：24,481 个至少有 2 个环境的 Anchor 对中，**63.96%** 在不同环境下出现两种 `dC` 符号；`dC` range 中位数 **1.083 eV**，71.73% 的 pair range 超过全局 `dC` 标准差；pair-level `eta² = 0.355`，最大 range 6.218 eV。方向可迁移，幅度不可当作固定加性效应。

### Q4. 排除简单结构组成差异后，独立对象标签是否仍然具有跨层次预测价值？

**答：不能确认；组成混杂未解决。**

- 严格 exact-element `MATCHED-DISJOINT`：n = **27**（< 30），Pearson = **0.604**，Spearman = **0.439**，方向一致率 = **0.593**；方向与主分析一致，但方向一致率低于 0.60，支持量低于 30。
- 同一 strict 子集的 permutation：matched Spearman 的 REAL 位于 1000 次零分布的 **98.1 百分位**，但置换实际改动的观测比例均值只有 **14.95%**（< 预注册 20%），`permutation_support_ok = false`。
- 更宽松的 halogen-grouped 敏感性：n = **5,692**，Spearman = **0.097**，Pearson = 0.144，方向一致率 = 0.553；接近零关联。该敏感性只作报告，不用于判定（因为它没有控制卤素身份）。
- 因此 Q4 的答案是：**在预注册的严格匹配与置换支持线下无法确认**；不能声称独立对象标签在组成之外仍有稳定的跨层预测价值。

### Q5. 覆盖/支持是否足够支撑这些结论？

**答：PCQM 一般分析足够；严格组成匹配不足；MolLipo 与 PCQM 100k 不足。**

| 数据集 / 前缀 | 主支持（Anchor 对 / PANEL-DISJOINT） | 严格 matched disjoint | 判定 |
|---|---:|---:|---|
| MolLipo Official Train | 6 / 2 | 1 | `INSUFFICIENT_CROSS_LEVEL_SUPPORT` |
| PCQM4Mv2 100k 前缀 | 379 / 19 | 0 | `INSUFFICIENT_CROSS_LEVEL_SUPPORT`（前缀审计） |
| PCQM4Mv2 1M 前缀 | **40,576 / 193** | **27** | `COMPOSITION_CONFOUND_UNRESOLVED` |

- PCQM 1M 的一般覆盖包括 611 个 Anchor、293,817 个 exact environments、439,277 个 parent molecules、31,579 个 parent scaffolds。
- **有效 Anchor 范围是 1–8 heavy atoms**（SFEC 冻结限制 `max_s_heavy=8`、`min_c_heavy=6`、`nC >= 2*nS`），不是完整的 1–12 普查；报告与判定均按此范围表述。
- 100k 的支持不足触发预注册扩展规则（`main_pairs < 100` 或 `PANEL-DISJOINT < 30`），扩展只看 label-free 统计；1M 是冻结的历史前缀，未超过 1M，未重建 cut 缓存。

---

## 1. 任务与约束

本审计问的是：**一个真实结构作为“独立带标签分子”时，它的性质知识能否在它作为组件出现在其他完整图中时，为父图性质计算提供信息。** 审计不训练 GNN/MLP/回归器，不做模型预测、教师、蒸馏、伪标签，不使用外部数据，不写性质公式；只使用结构身份、切割、标签差和秩/方向统计。

硬约束执行情况：

- CPU-only；`CUDA_VISIBLE_DEVICES=""`；GPU 使用 0；线程环境为 8。
- 随机种子 0；bootstrap 2,000 次；permutation 1,000 次。
- 目标 30–45 分钟，硬上限 90 分钟；正式运行总墙钟约 **16.6 分钟**（不含开发/探索）。
- MolLipo 只使用 Official Train 的 3,360 行；结构支持不足，未读 `labels_train`，未执行 Phase B/C。
- PCQM4Mv2 只使用 Official Train 的固定 100k、随后固定 1M 前缀；未访问 Official Valid/Test 的结构或标签；未重建 cut 缓存。
- 未使用任何性质公式；PCQM 标签只在 Phase B 从冻结的隔离标签工件中读取被选中的 Train gid。

---

## 2. 数据与隔离

### 2.1 数据 A：MolLipo Official Train

- 文件：`tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
- Phase A 只读取结构成员：`row_ids_train`、`raw_train_smiles`、`raw_train_n_components`、`raw_train_atom_ptr`、`raw_train_edge_ptr`、`raw_train_atom_class`、`raw_train_edge_class`。
- 3,360 行；3,360 个唯一 identity；0 个 parse failure；0 个 multi-component；0 个 duplicate identity。
- 未读取 `labels_train`；`labels_valid` 未读取；Official Valid/Test 未读取。
- Phase B/C 未执行（结构支持不足）。

### 2.2 数据 B：PCQM4Mv2 历史固定前缀

| 项目 | 100k 前缀 | 1M 前缀 |
|---|---:|---:|
| 行数 | 100,000 | 1,000,000 |
| 唯一 identity | 99,849 | 987,596 |
| parse failure | 1 | 11 |
| 未映射到 M 表 | 19 | 132 |
| 重复 identity | 127 | 11,100 |
| `split_id == 0`（Official Train） | 100,000 / 100,000 | 1,000,000 / 1,000,000 |
| row→identity mismatch | 0 | 0 |

- 1M 行全部来自 `split_dict.pt` 的 `train` split；`M` 表 `split_id` 检查为 Official Train；未访问 valid/test。
- 11 个 Si-cage 类 SMILES 解析失败、132 行未映射到 M 表；这些行不进入结构库，不进入标签读取集合。
- 1M 中 11,100 个 identity 有重复行；Phase B 的 `no_duplicate_identity` 稳健性检查单独报告。
- 1M 的 cut 缓存为冻结资产：`cells_pcqm_train_1m.npz`、`...M.parquet`、`...S.parquet`、`...C.parquet`；未重建。

### 2.3 隔离检查

`identity_checks.json` 中三套 Phase A 均为：

- `forbidden_access_found = []`；
- `gids_in_official_train == n_rows`（PCQM）；
- `row_identity_mismatch = 0`；
- `role_disjoint = 0`（Anchor 与 Parent 身份集合不相交）；
- `checks_passed = true`。

PCQM 标签工件：

- 路径：`tracks/structural-sufficiency/lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_labels_trainvalid.npy`
- sha256：`97837a4f5b24ce7866248ffc7b869876ec697f3a4f263d2b899442b9ae1cebc2`
- 只对 Phase B 选中的 439,888 个分子（611 Anchor + 439,277 Parent 的唯一并集）按 gid 读取；hidden rows 保持 NaN 且从未读取/写入/用于任何指标。
- 每个分子取重复标签行的 median；`label_by_lib` 中未选中分子保持 NaN。

---

## 3. 结构支持与覆盖

### 3.1 定义

- `cap(S*)`：把切出的 `S*` 用氢终止，形成**独立分子身份**；必须存在于许可结构库中，且有真实标签（Phase B 才读取）。
- Anchor：`cap(S*)` 的 heavy atom 数在 1–12；Parent：heavy atom 数 ≥ 13。由于 SFEC 冻结限制，实际进入切割的 `S` 只到 8 个 heavy atoms，因此 **PCQM 的有效 Anchor 范围是 1–8，而不是 1–12 全普查**。
- Anchor 与 Parent 的角色严格不相交；绝不把 Parent 标签赋给 Anchor。
- 每个 four-object observation 固定保存：`C_key`、`bond_type`、`A`、`B`、`S_A`、`S_B`；方向由 canonical SMILES 的字典序决定，绝不由标签决定。
- 观测 key 为 `(C_key, bond_type, A, B, S_A, S_B)`；同一观测键在 Phase A 去重。
- PANEL-DISJOINT 用固定盐 `clss-v0` 的 blake2b-8byte 哈希排序 + 贪心选择；约束为：不共享 Anchor identity、不共享 Parent identity、不共享 exact context、每个 unordered Anchor pair 至多 1 条。

### 3.2 支持表

| 指标 | MolLipo | PCQM 100k | PCQM 1M |
|---|---:|---:|---:|
| 结构 identity 总数 | 3,360 | 99,849 | 987,596 |
| Anchor library | 78 | 23,244 | 227,458 |
| Parent library | 3,282 | 76,605 | 760,138 |
| Oriented legal cuts | 26,311 | 389,185 | 3,896,922 |
| Anchored cuts | 123 | 103,252 | 3,436,941 |
| Anchored fraction (unique anchored cells / unique legal cells) | 0.467% | 28.40% | 88.35% |
| Parents with anchor | 109 | 51,789 | 730,463 |
| Parents with anchor fraction | 3.33% | 69.05% | 98.17% |
| Raw observations | 6 | 2,496 | 2,052,018 |
| Stereo-ok observations | 6 | 2,325 | 1,886,205 |
| Anchor pairs | 6 | 379 | 40,576 |
| Rooted replacement types | — | — | 109,378 |
| Exact environments | 4 | 1,960 | 293,817 |
| Parent molecules in observations | — | — | 439,277 |
| Parent scaffolds in observations | — | — | 31,579 |
| PANEL-DISJOINT | 2 | 19 | 193 |
| MATCHED-ALL | 1 | 0 | 5,310 |
| MATCHED-DISJOINT | 1 | 0 | 27 |
| 支持判定 | `INSUFFICIENT_CROSS_LEVEL_SUPPORT` | `INSUFFICIENT_CROSS_LEVEL_SUPPORT` | `INSUFFICIENT_MATCHED_SUPPORT` |

PCQM 1M 的 `both_sides_cap_in_library = 402,025`（占 legal cells 的 11.39%）；`both_sides_anchor_fraction_of_legal = 0.04684`。表中 Anchored fraction 是 unique-cell 口径；按 raw anchored cuts / raw legal cuts 计，100k 为 26.53%，1M 为 88.20%。

### 3.3 重建/立体化学

PCQM 1M 的 multi-context 重建（只对进入多环境的 cell）：

- 需要重建的 cell：978,262；
- exact reconstruction：922,014；
- graph-only（立体未精确，但图一致）：56,248；
- 最终 stereo-ok：921,249；
- 因 SFEC `reasm_stereo` 标志排除：765；
- 因独立重建立体不一致但 SFEC 标志通过而排除：305；
- reconstruction error：0；graph failure：0。

`reasm` 标志一致性抽查：57,873 个 cell 中 stereo 通过 52,745、失败 5,128；graph 通过 57,873、失败 0。最终采用“SFEC stereo 标志 + 独立重建”的保守组合；这是对协议中 stereo 处理的透明化执行，不是放宽。

---

## 4. 方法

### 4.1 四个对象与标签差

一条 observation 固定一个完整的父图 `G_A`（含组件 `S_A`）和 `G_B`（把 `S_A` 替换成 `S_B`，其余部分相同）：

- `A = cap(S_A)`，`B = cap(S_B)`：独立、H 终止、带真实标签的分子；
- `G_A = cap(C + S_A)`，`G_B = cap(C + S_B)`：完整父图；
- `d0 = label(B) - label(A)`：独立对象标签差；
- `dC = label(G_B) - label(G_A)`：父图标签差。

标签单位：PCQM4Mv2 为 eV（HOMO-LUMO gap）；MolLipo 未进入 Phase B。

### 4.2 面板与去重

- PANEL-ALL：所有合法 observation，pair-equal 与 observation-equal 两种口径都报告；主推断以 pair-equal 为准，observation-equal 只作敏感性。
- PANEL-DISJOINT：主分析面板，满足上述四个“不共享”约束；是唯一进入主判定的面板。
- MATCHED-ALL：`Signature(A) == Signature(B)` 的严格子集，独立去重、固定哈希贪心；不从 PANEL-ALL 或 PANEL-DISJOINT 中挑。
- MATCHED-DISJOINT：在 MATCHED-ALL 上执行同样的去重和贪心，不从其他面板挑。
- 主支持线：至少 100 个 Anchor 对，且 PANEL-DISJOINT 至少 30 个观测。
- 组成匹配线：MATCHED-DISJOINT 至少 30 个观测，否则 `INSUFFICIENT_MATCHED_SUPPORT`。
- 低于门槛时只报告结构支持和描述性结果，不据此声称规律不存在。

### 4.3 组成签名

**主签名（判定用）**：heavy atom 数、各元素精确计数、各 formal charge 精确计数、aromatic/nonaromatic 原子数、H 数分箱（0/1/2/3/4+）、各 bond type 计数。

**敏感性签名（只报告，不判定）**：把卤素合并为 `HAL` 后的同一组计数。它没有控制卤素身份，因此不能替代主签名。

### 4.4 统计

- Pearson / Spearman：`d0` vs `dC`。
- 方向一致率：`d0 * dC > 0` 的比例（忽略零）。
- `ZERO` 预测器：直接用 0 预测 `dC`。
- `ANCHOR` 预测器：直接用 `d0` 预测 `dC`（不是训练模型，只是标签差的 identity 映射）。
- MAE / RMSE；`ANCHOR` 相对 `ZERO` 的 MAE 改善 = `MAE(ZERO) - MAE(ANCHOR)`，负值表示更差。
- Bootstrap：2,000 次，seed 0，pair-level 重采样。
- LOO：PANEL-DISJOINT 的 exact leave-one-pair-out Spearman；PANEL-ALL pair-equal 的 exact Pearson LOO 与 2,000-pair sampled Spearman LOO。
- Permutation：1,000 次，seed 0；在 `Signature(A) == Signature(B)` 的 primary group 内置换 Anchor 标签，保持每个 group 的标签多重集、Parent 标签和结构面板不变；统计量包括 panel/pair/matched 的 Spearman、方向一致率、MAE 改善。

---

## 5. 主分析结果（PCQM4Mv2 1M）

### 5.1 一般面板

| 面板 | n | Pearson | Spearman | 方向一致率 | ZERO MAE | ANCHOR MAE | MAE 改善 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PANEL-ALL observation-equal | 1,886,205 | 0.410 | 0.385 | 0.635 | 0.3193 | 1.5935 | **-1.2742** |
| PANEL-ALL pair-equal | 40,576 | 0.648 | 0.709 | 0.785 | 0.5110 | 1.5404 | **-1.0294** |
| **PANEL-DISJOINT** | **193** | **0.590** | **0.591** | **0.728** | **0.5355** | **1.2965** | **-0.7610** |

PANEL-DISJOINT 的 bootstrap Spearman：q025 = **0.4893**，q50 = 0.5915，q975 = **0.6835**。

解读：

- 秩相关强且稳定，方向一致率 0.728。
- `ANCHOR` 的 MAE 比 `ZERO` 差很多，说明 `d0` 不能直接当 `dC` 的幅度预测器；它携带的是方向/秩信息，不是校准过的数值。
- pair-equal 与 observation-equal 的差异说明高频 pair 会放大 observation-level 关联；主判定用 pair-equal + PANEL-DISJOINT。

### 5.2 稳健性

| 检查 | n | Spearman | 方向一致率 | 说明 |
|---|---:|---:|---:|---|
| 每个 pair 只取一个哈希环境 | 40,576 | 0.636 | 0.733 | 不是同一 pair 的重复环境在驱动 |
| 去掉重复 identity | 66,173 | 0.565 | 0.704 | 排除同一 SMILES 重复行的影响 |
| 去掉 top Anchor `CCC` | 192 | 0.593 | 0.726 | 去掉占 10.27% 观测的 `CCC` 后仍为正 |
| PANEL-DISJOINT LOO | 193 | 0.584–0.605 | — | 193/193 个 LOO Spearman 全为正 |
| pair-equal exact Pearson LOO | 40,576 | 0.64765–0.64797 | — | 全为正 |
| pair-equal sampled Spearman LOO | 2,000 | 0.7456–0.7476 | — | 全为正 |

环境异质性：24,481 个 ≥2 环境的 pair 中，63.96% 出现两种 `dC` 符号；range 中位数 1.083 eV；71.73% 的 range > 全局 `dC` 标准差；`eta² = 0.355`；最大 range 6.218 eV。方向关系跨环境存在，但幅度强烈 context-dependent。

### 5.3 案例（只作解释，不替代统计）

冻结的 10 条 main cases 从 PANEL-DISJOINT 按哈希顺序取，**恰好 0 条**落在 strict matched 子集；10 条都是 multi-port。另取 5 条 consistent、5 条 opposite、5 个环境变化 pair；strict matched 的 5 条例子是**事后补充描述**，不参与判定。

| 类型 | A（标签） | B（标签） | d0 | dC | 说明 |
|---|---|---:|---:|---:|---:|---|
| main obs 0 | `CC(=O)O` (7.668) | `CCCN` (8.539) | +0.871 | **-0.503** | 方向相反；context `*c1ccc(C)cc1OC`，multi-port |
| main obs 79 | `CN` (8.523) | `O=CO` (7.823) | -0.699 | **-0.634** | 方向一致；context `*C(C)(C)CCSCCCOC`，multi-port |
| matched 补充 | `N/N=C/O` (6.395) | `N=C(N)O` (8.006) | +1.611 | **+1.067** | strict matched 且方向一致 |
| matched 补充 | `NC(=O)O` (8.242) | `NOC=O` (7.870) | -0.373 | **+0.008** | strict matched 但父图几乎不变，说明“组成相同”不等于“父图响应相同” |

这些案例只用于展示真实结构，不声称化学机制。

---

## 6. 组成匹配结果

| 面板 | n | Pearson | Spearman | 方向一致率 | ZERO MAE | ANCHOR MAE | MAE 改善 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MATCHED-ALL pair-equal | 36 | 0.716 | 0.684 | 0.771 | 0.2425 | 0.3880 | -0.1455 |
| **MATCHED-DISJOINT（strict）** | **27** | **0.604** | **0.439** | **0.593** | **0.2953** | **0.4021** | **-0.1068** |
| MATCHED halogen-grouped（敏感性） | 5,692 | 0.144 | **0.097** | 0.553 | 0.2072 | 0.3603 | -0.1531 |

MATCHED-DISJOINT：

- n = 27 < 30，按预注册规则只能标记 `INSUFFICIENT_MATCHED_SUPPORT`。
- Spearman 0.439，bootstrap q025 = 0.020、q50 = 0.454、q975 = 0.751；方向一致率 0.593 < 0.60。
- LOO Spearman 0.372–0.519，27/27 为正；但支持量与方向一致率都不足。
- strict matched 的 positive Spearman 与一般面板方向一致，但样本太小，不能据此确认。

halogen-grouped 敏感性：

- n = 5,692，Spearman 0.097，方向一致率 0.553，接近零。
- 它只控制“卤素合并后的元素签名”，没有控制卤素身份；因此不能作为“组成已被完全控制”的证据，也不能替代 strict matched。
- 但它是一个重要的反向信号：当匹配放宽到卤素分组时，关联几乎消失。这与“strict matched 的 0.439 只来自 27 个观测、不足以代表整体”一致。

---

## 7. Permutation 诊断

- 1,000 次，seed 0；在 primary exact signature group 内置换 Anchor 标签；Parent 标签和结构面板不变；每个 group 的标签多重集保持不变。
- 611 个 Anchor 中，66 个 group 有 ≥2 个 Anchor，共 144 个 Anchor；467 个 Anchor 是 singleton group。
- 静态覆盖：至少一侧在 multi-anchor group 的观测占 **26.68%**；halogen group 为 **33.13%**。
- 实际改动：平均每个 permutation 改动 **77.7** 个 Anchor（min 52，max 104）；实际被改动的观测比例均值 **14.95%**（min 3.56%，max 24.59%），低于预注册的 **20%** 支持线，`permutation_support_ok = false`。
- 原因：primary group 大多是 2 个 Anchor；随机置换有 1/2 概率是 identity，均值上只改变一半的静态覆盖观测；因此 26.68% 的静态覆盖只实现 14.95% 的实际改动。
- 统计量：

| 统计量 | REAL | 置换百分位 | p_upper |
|---|---:|---:|---:|
| pair-equal Spearman | 0.709 | 100.0 | 0.0010 |
| PANEL-DISJOINT Spearman | 0.591 | 95.0 | 0.0510 |
| MATCHED-DISJOINT Spearman | 0.439 | **98.1** | 0.0200 |
| MATCHED-DISJOINT 方向一致率 | 0.593 | 76.5 | 0.2358 |
| MATCHED-DISJOINT MAE 改善 | -0.1068 | 96.8 | 0.0330 |

结论：即使 matched Spearman 的 REAL 位于 98.1 百分位，置换 **支持条件** 不满足（14.95% < 20%），因此不能把该百分位当作可用的显著性证据；判定中 `permutation_condition_ok = false`。

---

## 8. 判定

### 8.1 规则

按 `configs/frozen.json` 的 `decision` 规则，逐数据集独立判定，不做跨数据集平均：

- `CROSS_LEVEL_SIGNAL`：主支持 + PANEL-DISJOINT Spearman ≥ 0.25 + bootstrap 2.5% > 0 + 方向一致率 ≥ 0.60 + matched 支持 + matched 方向同号 + matched permutation 百分位 ≥ 95 且 permutation 支持 + remove-top-anchor Spearman ≥ 0.20 同号 + exact LOO 全同号。
- `COMPOSITION_CONFOUND_UNRESOLVED`：一般面板通过 positive screen，但 matched/permutation/独立性门槛未全部满足。
- `INSUFFICIENT_CROSS_LEVEL_SUPPORT`：主支持线未达到。
- `NO_SUPPORTED_CROSS_LEVEL_SIGNAL`：主支持足够，但一般面板未通过 positive screen。
- `INVALID_OR_BLOCKED`：身份/隔离/重建检查失败。

### 8.2 PCQM4Mv2 门控

| 门控 | 结果 |
|---|---|
| `main_support_ok` | true（40,576 / 193） |
| `matched_support_ok` | **false**（27 < 30） |
| PANEL-DISJOINT Spearman ≥ 0.25 | true（0.591） |
| bootstrap lower > 0 | true（0.489） |
| 方向一致率 ≥ 0.60 | true（0.728） |
| matched 方向与主分析一致 | true（0.439 正号） |
| matched permutation 百分位 ≥ 95 | true（98.1） |
| `permutation_support_ok` | **false**（14.95% < 20%） |
| `permutation_condition_ok` | **false** |
| remove-top-anchor ≥ 0.20 同号 | true（0.593） |
| exact LOO 全同号 | true（193/193） |
| `positive_screen` | true |

**最终**：`COMPOSITION_CONFOUND_UNRESOLVED`。

- 不是 `CROSS_LEVEL_SIGNAL`：matched 支持不足 + permutation 支持不足。
- 不是 `NO_SUPPORTED_CROSS_LEVEL_SIGNAL`：一般面板明确通过 positive screen。
- 不是 `INVALID_OR_BLOCKED`：三套 Phase A 的 `checks_passed` 全为 true，未发现 forbidden access。
- 不是 `CROSS_LEVEL_SIGNAL` 的另一个原因：halogen-grouped 敏感性接近零（0.097），与 strict matched 的 0.439 方向不一致；这进一步说明 strict 结果不能外推到更宽的组成控制。

### 8.3 MolLipo

- 3,360 个 identity；78 个 Anchor、3,282 个 Parent；26,311 个 oriented legal cuts；123 个 anchored cuts（0.467%）；109 个 Parent 有 Anchor（3.33%）。
- 只有 6 条 observations、6 个 Anchor 对、2 条 PANEL-DISJOINT、1 条 MATCHED-DISJOINT。
- 远低于主支持线（100 pairs / 30 disjoint）；不进入 Phase B/C；未读取 `labels_train`。
- **最终**：`INSUFFICIENT_CROSS_LEVEL_SUPPORT`。

### 8.4 PCQM 100k 前缀

- 379 个 Anchor 对、19 条 PANEL-DISJOINT、0 条 matched；低于主支持线。
- 按预注册扩展规则，只用 label-free 统计扩展到固定 1M 前缀；100k 不作为最终判定数据集。
- 最终判定以 `pcqm_1m` 为准。

---

## 9. 交付物

| 文件 | 内容 |
|---|---|
| `PROTOCOL.md` | 冻结协议 |
| `configs/frozen.json` | 冻结配置 |
| `code/` | Phase A/B/C、判定、组装代码 |
| `analysis/support.json` | MolLipo / 100k / 1M 结构支持 |
| `analysis/identity_checks.json` | 身份、隔离、重建、面板约束检查 |
| `analysis/panel_manifest.json` | 1M 面板与 Anchor 表（含 100k 前缀摘要） |
| `analysis/cross_level_metrics.json` | 一般/matched 指标、bootstrap、稳健性 |
| `analysis/permutation_metrics.json` | 1,000 次置换诊断 |
| `analysis/cases.json` | 10 条 main cases、描述性案例、5 条事后 matched 例子 |
| `analysis/provenance.json` | commit、哈希、访问日志、命令、环境 |
| `analysis/compute.json` | 墙钟、CPU、峰值 RSS、线程/GPU |
| `analysis/decision.json` | 两个数据集的最终判定与门控 |

`analysis/observations_*.npz` 与 `analysis/logs/*.log` 是本地中间文件；仓库 `.gitignore` 忽略 `*.npz` 与 `*.log`，因此未提交，但 `provenance.json` 记录了哈希，且可用 `run_all.sh` 重新生成。

---

## 10. 复现与资源

### 10.1 命令

从 `tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/code/` 运行：

```bash
export PYTHONPATH="$(pwd)"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
export CUDA_VISIBLE_DEVICES=""
PY=/home/calendar/code/research/.venv/bin/python
OUT=/home/calendar/code/research/tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis

$PY clss_phase_a.py --dataset mollipo --out "$OUT"
$PY clss_phase_a.py --dataset pcqm --tag pcqm_100k --out "$OUT"
$PY clss_phase_a.py --dataset pcqm --tag pcqm_1m --out "$OUT"
$PY clss_phase_b.py --tag pcqm_1m --out "$OUT" --cases
$PY clss_permutation.py --tag pcqm_1m --out "$OUT"
$PY clss_decision.py --out "$OUT"
$PY clss_assemble.py --out "$OUT"
```

或：

```bash
OUT=/home/calendar/code/research/tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis \
  ./run_all.sh
```

注意：`clss_common.resolve()` 把相对路径解释为**仓库根目录相对**，所以 `--out` 请用绝对路径或仓库根相对路径；不要用 `../analysis`（会解析到仓库外）。

### 10.2 资源

| 阶段 | 墙钟 | CPU | 峰值 RSS |
|---|---:|---:|---:|
| Phase A MolLipo | 27.8 s | 27.6 s | 264 MB |
| Phase A PCQM 100k | 27.0 s | 26.9 s | 777 MB |
| Phase A PCQM 1M | 800.7 s（外部计时 806.0 s） | 790.6 s | 4,991 MB |
| Phase B PCQM 1M | 21.3 s | 21.2 s | 1,365 MB |
| Permutation | 117.8 s | 117.2 s | 952 MB |
| **合计** | **~994.6 s ≈ 16.6 min** | — | — |

- CPU-only；GPU 0；`CUDA_VISIBLE_DEVICES=""`；8 threads。
- 1M Phase A 的 C-side 评估 2,455,968 / 3,166,455 个 C types（77.56%），耗时 452.2 s；只评估进入 anchored cells 的 C 类型，是运行时优化，不改变支持或观测集合。
- 重建耗时 176.6 s；graph failure 0。
- 正式运行总墙钟约 16.6 分钟，低于 30–45 分钟目标；硬上限 90 分钟未接近。

### 10.3 环境

- Python 3.12.15；numpy 2.1.3；RDKit 2026.09.1；pyarrow 25.0.1。
- Linux x86_64；16 cores；约 27 GB RAM。
- `git` 分析 commit：`3743700b833fadcb58cff20bf50209f787e1614f`。
- 协议/配置哈希见首屏；标签工件哈希见 `provenance.json`。

---

## 11. 偏差、限制与诚实披露

1. **事后补充 matched 案例**：`cases.json` 的 10 条 main cases 是协议冻结的哈希选择，恰好 0 条 matched；另加了 5 条 `supplementary_matched_examples`，明确标注为 post-hoc、只作描述、不参与判定。这是对协议的补充，不是修改判定规则。
2. **1M Phase A 时间字段**：1M Phase A 在时间戳补丁之前启动，JSON 中没有 `cpu_seconds` / `peak_rss_mb`；`compute.json` 使用外部 `/usr/bin/time -v` 的 790.6 s / 4,991 MB。`elapsed_seconds` 是进程内计时 800.7 s，外部墙钟 806.0 s。
3. **C-side 只评估需要的类型**：1M 的 C.parquet 有 3,166,455 个类型，实际评估 2,455,968 个（77.56%），只覆盖进入 anchored cells 的 C 类型；这是运行时优化，不改变支持/观测集合。100k 同策略。
4. **立体化学保守组合**：最终 stereo-ok 同时使用 SFEC `reasm_stereo` 标志与独立重建；765 个 cell 因 SFEC 标志排除，305 个因重建立体不一致排除；0 个 graph failure。这比单纯使用 SFEC 标志更保守，可能减少支持量。
5. **11 个 parse failure / 132 个 unmapped（1M）**：Si-cage 类 SMILES 无法解析，132 行无法映射到 M 表；这些行不进入结构库和标签读取。100k 为 1 / 19。MolLipo 为 0 / 0。
6. **重复 identity**：1M 有 11,100 个 identity 对应多行；96.49% 的观测涉及至少一个重复 identity。`no_duplicate_identity` 稳健性检查 n = 66,173，Spearman 0.565，方向 0.704；主结果不是只由重复行驱动，但重复结构确实放大了 observation-equal 的权重。
7. **有效 Anchor 范围 1–8**：SFEC 冻结限制导致 PCQM 只切到 8 个 heavy atoms 的 `S`；这不是 1–12 全普查。所有“Anchor 覆盖”表述均按 1–8 解释。
8. **严格 matched 支持不足**：exact-element strict matched 只有 27 条 disjoint（< 30），且方向一致率 0.593（< 0.60）。因此 Q4 只能回答“未解决”，不能回答“是”或“否”。
9. **halogen-grouped 敏感性接近零**：n = 5,692，Spearman 0.097。它没有控制卤素身份，不能替代 strict matched；但它是重要的反向证据，说明 strict matched 的 0.439 不能外推到更宽的组成控制。
10. **单 seed**：面板哈希、bootstrap、permutation 均为 seed 0；这是预注册设置。没有做多 seed 稳定性扫描，因为任务禁止把调参/选择带入判定。
11. **无模型训练/无性质公式**：没有 GNN/MLP/回归器，没有教师/蒸馏/伪标签，没有外部数据，没有性质公式；`ANCHOR` 只是 `d0` 的 identity 映射，不是训练出的模型。
12. **未访问 Official Valid/Test**：所有 PCQM 行均来自 Official Train 的固定前缀；`split_id == 0` 检查通过；MolLipo 只使用 Train 结构，未读标签。

---

## 12. 结论

- **MolLipo**：结构支持远不足，`INSUFFICIENT_CROSS_LEVEL_SUPPORT`；未读标签，不能对其回答 Q1–Q4。
- **PCQM4Mv2 100k**：支持不足，按冻结规则扩展到 1M；100k 仅作前缀审计。
- **PCQM4Mv2 1M**：一般跨层秩关联稳健存在（PANEL-DISJOINT Spearman 0.591，95% CI 0.489–0.683；方向 0.728；remove-top、no-dup、one-env、LOO 均稳健）。但严格组成匹配只有 27 条 disjoint，低于 30；halogen-grouped 敏感性仅 0.097；permutation 实际改动观测比例 14.95%，低于 20% 支持线。因此不能确认独立对象标签在组成之外的增量预测价值，最终判定 `COMPOSITION_CONFOUND_UNRESOLVED`。

**这不是“没有信号”**：一般跨层关联是真实且稳健的。**这也不是“独立监督信号已被证明”**：严格组成控制与置换支持都不足，且更宽的卤素分组敏感性接近零。当前证据支持的是：**父图性质差与组件独立标签差存在稳健的秩关联，但该关联在组成控制后是否仍由独立对象标签贡献，尚未解决。**

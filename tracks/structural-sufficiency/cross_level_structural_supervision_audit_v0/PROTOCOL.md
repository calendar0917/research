# CLSS-v0 — Cross-Level Structural Supervision Audit

本文件在读取任何性质标签之前冻结。正式 Phase A 结构审计、Phase B 标签关联、
Phase C 组成/置换控制与最终判定均以本文件和 `configs/frozen.json` 为准。
协议冻结后不再根据标签结果修改结构、面板、签名或判据。

## 0. 定位与非目标

研究问题：

> 一个真实结构作为独立有标签对象时获得的性质知识，是否能够为它作为其他完整图
> 组成部分时的性质计算提供有效信息？

本轮只做真实观测支持审计与跨层次计算关系审计。明确不做：

- 不设计或训练新神经网络、GNN、MLP、性质回归器；
- 不使用任何模型预测、教师、蒸馏、伪标签；
- 不计算人工生成片段的性质；
- 不把 Parent 标签赋给 Anchor；
- 不使用已知性质生成公式或任务特定化学贡献规则；
- 不引入外部数据集；
- 不使用 Official Valid / Official Test 的结构或标签；
- 不为了统一范围重建百万级全部切割缓存。

本轮即使得到正面结果，也只能建立：真实结构对应、真实标签支持、跨层次预测关联；
不能直接证明结构知识迁移算法优于普通神经网络。

## 1. 数据与隔离

### 1.1 MolLipo

唯一许可数据：`tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
中的 **Official Train 3360 行**。

Phase A 只读取以下结构成员：

- `row_ids_train`
- `raw_train_smiles`
- `raw_train_n_components`
- `raw_train_atom_ptr`, `raw_train_edge_ptr`, `raw_train_atom_class`,
  `raw_train_edge_class`（仅用于与 SMILES 的原子/键数一致性检查）

不读取 `labels_train`、任何 `*_valid` 成员。Official Valid 的 420 行不进入本轮。
必须记录实际访问成员及 npz sha256。

### 1.2 PCQM4Mv2

许可数据：历史固定 1M Train 前缀，以及历史 SFEC Train-only 结构记录。

- 行身份：`lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_train1m/gids.npy`
- 原始 SMILES：同目录 `smiles.jsonl`（与 gids 前 1M 行一一对齐）
- SFEC 结构资产：
  - `structural_functional_equivalence_v0/data/cells_pcqm_train_100k.{npz,C.parquet,S.parquet,M.parquet}`
  - `structural_functional_equivalence_v0/data/cells_pcqm_train_1m.{npz,C.parquet,S.parquet,M.parquet}`
- 真实标签：`lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_labels_trainvalid.npy`
  （物理隔离 artifact；test 行已置 NaN，且本轮不访问 test 行）

先分析 100k 固定前缀。只有 100k 的 label-free 结构支持不足（见 3.9）时，才扩展到
历史固定 1M 前缀。扩展决定只能由结构支持统计触发，不得依据性质关联结果。
1M 已是本轮上限；不扩展到全 Train，不重建切割缓存。

数据隔离检查：

- 1M gids 必须全部属于 `split_dict.pt` 的 `train` 索引；
- 所有 cells、M 表的 `split_id` 必须为 0；
- 所有 cells、M 表的 `row_id` 必须属于已许可的 1M gids 集合；
- 标签数组只按已许可 gids 索引读取；不得读取 valid/test 行；
- 不打开 `cells_pcqm_valid.*`、`cache/pcqm_valid/`、任何 test 文件。

### 1.3 角色隔离

- Asset / Anchor：重原子数 `1..12` 的真实完整单组件分子。
- Parent：重原子数 `>=13` 的真实完整单组件分子。

由于重原子数范围不相交，Anchor 与 Parent 身份集合天然不重叠；仍显式检查。

## 2. 精确身份与真实切割

### 2.1 完整分子身份

对每个原始 row 的 SMILES：

- 用 RDKit `MolFromSmiles` 解析；
- 用 `MolToSmiles(isomericSmiles=True, canonical=True)` 得到 canonical isomeric SMILES；
- 该字符串是完整分子精确身份；
- 保留元素、键类型、形式电荷、同位素、有效立体化学；
- 不做质子化调整、盐剥离、最大组分替换；
- 多组件图单独计数并排除主分析；
- 相同完整身份的多行保留全部 row ID，不作为独立结构重复计数；
- WL hash、指纹不作为身份。

### 2.2 真实切割

Parent 中枚举“真实单键桥”：

- 键类型为 SINGLE；
- 键不在任何环中（等价于连通图中的 bridge）；
- 对每个 cut 得到两侧真实片段。

候选 oriented decomposition `(S*, C*)` 满足：

- `|S*| in [1, max_s_heavy]`；
- `|C*| >= min_env_heavy`；
- 两侧都由原始图切割得到；
- 保留精确 rooted S key、rooted C key、切割键类型、连接位置（cut bond 的原图键）。

MolLipo 使用本轮实现：`max_s_heavy=12`, `min_env_heavy=4`。
PCQM 复用 SFEC 历史记录，实际限制为 `|S*| <= 8`, `|C*| >= 6`, `|C*| >= 2|S*|`。
必须在报告中如实写“PCQM 有效 Anchor 范围为 1–8 重原子，不是 1–12 的普查”。

### 2.3 Rooted key 与 cap

对 SFEC PCQM，`S_key` / `C_key` 是带单个 attachment dummy 的 canonical isomeric
SMILES；dummy 的唯一邻居是连接 root。对 MolLipo，本轮按同一规则构造：

- 保留 S 侧原子 + 另一侧的 cut neighbor；
- 把 cut neighbor 变成 dummy（原子序数 0，电荷 0，非芳香，无手性，无隐式 H，
  无显式 H，无自由基，无同位素，无 atom map）；
- sanitize 后取 canonical isomeric SMILES。

`rooted replacement type` 定义为 `(S_key, bond_type)`。同一个 capped anchor 在不同
rooted S key 出现时，保留为不同 replacement identity，不合并。

`cap(S*)`：把 dummy 原子改为 H（保持其在图中的位置与键），sanitize；若 dummy 是
唯一 attachment 且合法，则用 `RemoveHs` 后 canonical isomeric SMILES 作为独立分子
身份 `A`。验证：

- S_key 中恰好一个 dummy，且 dummy 恰好一个邻居；
- 除 dummy→H 外，原子元素、形式电荷、芳香性、同位素、手性标记、键类型不变；
- cap 后分子合法、单组件；
- cap 的完整身份必须在许可独立分子库中真实存在；
- 若 S_key 或 C_key 的 root 有 defined tetrahedral chirality，或其立体化学在
  Parent 精确重建中不能保持，则该 occurrence 标记 `AMBIGUOUS_STEREO` 并排除主分析。

### 2.4 Parent 精确重建

对进入四对象观测的每个 cell，必须由原始 rooted S/C key 和连接信息重建 Parent：

1. 解析 S_key、C_key；
2. 去掉两个 dummy；
3. 将 S root 与 C root 以原切割键类型连接；
4. sanitize；
5. canonical isomeric SMILES 必须等于原始 Parent 身份。

- 精确相等：`RECON_OK`；
- 仅非立体 canonical SMILES 相等：`AMBIGUOUS_STEREO`，排除主分析；
- 图也不等：`RECON_FAIL`，停止对应数据集的分析并报告 `INVALID_OR_BLOCKED`。

## 3. Phase A — 无标签真实支持审计

Phase A 不读取任何性质标签。所有结构、身份、切割、匹配、面板、签名和案例选择
必须在标签挂接前写入磁盘并提交。

### 3.1 独立对象库

- 对许可数据全部原始 row 建立 `canonical isomeric SMILES -> row_ids` 索引；
- 单组件、可解析、身份一致的分子进入主分析；
- 多组件、解析失败、身份不一致的 row 单独计数并排除；
- Anchor 库 = 单组件、可解析、重原子数 1–12 的唯一身份；
- Parent 库 = 单组件、可解析、重原子数 >=13 的唯一身份；
- 重复身份保留多行，标签中位数在 Phase B 计算。

### 3.2 切割与 anchored occurrence

对每个 Parent 的每个合法 cut：

- 记录 `(parent_id, cut_id, bond_type, S_key, C_key, nS, nC, cap_S, cap_C)`；
- 只有 `cap_S` 在独立对象库中存在且具有真实原始标签记录时，才是一条
  `anchored occurrence`；
- 同一 Parent 中因对称性产生相同 `(parent_id, S_key, C_key, bond_type)` 的多个
  cut 只保留一条 occurrence（记录代表 cut_id 和重复 cut 数）；
- 不得把 Parent 标签赋给 cap_S。

“双侧真实独立标签对应”统计：

- S cap 在独立库中存在；
- C cap 也在独立库中存在；
- 再单独统计 S cap 和 C cap 都属于 Anchor 库（<=12）的比例。

### 3.3 四对象观测

在同一精确 rooted context `(C_key, bond_type)` 下，取两条 anchored occurrences：

- Parent 身份不同；
- rooted S key 不同；
- capped 身份 A、B 不同；
- A、B 都在独立库中且有真实标签记录；
- 四个完整身份 `A, B, G_A, G_B` 互不相同。

形成 `(A, B, G_A, G_B)`。按 canonical identity 字典序统一方向：

- `A < B`（字符串字典序）；
- 同步交换 `S_A/S_B`、`G_A/G_B`、parent row 记录；
- 绝不按标签大小排序。

保留全部满足条件的观测；不按化学合理性、响应强弱或标签筛选。

### 3.4 同 cap 不同 rooted 组合对

另统计 `cap(S_i) == cap(S_j)` 但 `S_i != S_j` 的组合对：

- 不进入主 Anchor 标签差异分析（因为 `d0=0`）；
- 单独报告数量、涉及 Anchor 数、环境数；
- 说明独立分子标签不能区分所有连接功能。

### 3.5 支持统计

至少报告：

- Anchor 库大小、Parent 库大小；
- 合法切割数、anchored 切割数及比例；
- 至少一个 Anchor 的 Parent 数及比例；
- 双侧 S/C cap 都有独立身份的切割比例；
- 四对象观测原始数、去重后数、stereo-ok 后数；
- 不同 Anchor 对数量、不同 rooted replacement type 数量、不同精确环境数；
- 独立 Parent 身份数、Parent Murcko scaffold 数；
- 每个 Anchor 对的不同环境数分布；
- Anchor 频率、top anchors、覆盖 50% 观测所需 Anchor 数；
- 多重端口 Anchor 数、每 Anchor rooted S 数分布；
- 重复身份 row 数、标签差异、涉及观测比例；
- context 频率、top contexts。

### 3.6 组成匹配严格子集

对每个 Anchor 计算纯图结构签名，不看标签：

- 重原子数；
- 元素类别计数（主签名：精确元素符号 C/N/O/S/P/卤素分别计数/其他元素）；
- 形式电荷类别计数（主签名：精确整数电荷 -2,-1,0,+1,+2,... 的原子数）；
- 芳香属性计数：芳香原子数、非芳香原子数；
- 氢数类别计数：每个重原子的总氢数落入 `0,1,2,3,4+` 的原子数；
- 键类型计数：SINGLE/DOUBLE/TRIPLE/AROMATIC 及其他（仅重原子间键）。

主签名：

```
Signature(A) == Signature(B)
```

即上述所有统计量完全相同，但 canonical identity 不同。

预先登记的敏感性签名（只报告，不用于判定）：把 F/Cl/Br/I 合并为 `HAL` 一类，
其他元素仍精确。该宽松签名只用于说明主严格子集支持不足时结果如何变化。

签名规则在看到标签前冻结；看到标签后不得改动。

### 3.7 面板

原始观测大量共享 Anchor、Parent、环境，不得当独立样本。

**PANEL-ALL**：

- 全部合法四对象观测；
- 去重键：`(A, B, S_A, S_B, C_key, bond_type)`；
- 去重后每条记录权重相同；
- 主统计：同一 Anchor 对内环境等权（median dC），不同 Anchor 对等权；
- 另报普通观测等权结果，不作为主结论。

**PANEL-DISJOINT**：

- 在全部合法观测上，按固定哈希顺序贪心选择；
- 哈希：`blake2b(b"clss-v0|" + packed(C,b,A,B,S_A,S_B), digest_size=8)`，
  以完整列字典序 tie-break；
- 所选观测之间不得共享 Anchor 完整身份、Parent 完整身份、精确环境 key；
- 最多每个 unordered Anchor pair 一个观测（由 Anchor 不共享自动满足）；
- 不根据标签重选。

**MATCHED-ALL / MATCHED-DISJOINT**：

- 在 `Signature(A)==Signature(B)` 的严格子集上独立执行同样去重和固定哈希贪心；
- 不从 PANEL-ALL 或 PANEL-DISJOINT 中挑选。

支持参考线（筛查用，不是显著性保证）：

- 主分析：至少 100 个不同 Anchor 对，且 PANEL-DISJOINT 至少 30 个观测；
- 组成匹配：MATCHED-DISJOINT 至少 30 个观测，否则
  `INSUFFICIENT_MATCHED_SUPPORT`；
- 低于门槛时只报告结构支持和描述性结果，不得据此声称规律不存在。

### 3.8 案例的 label-free 选择

从 PANEL-DISJOINT 中按固定哈希顺序取前 10 条作为“最重要真实案例”候选；
若不足 10 条，从 PANEL-ALL 固定哈希顺序补足。只冻结索引和结构字段，不读标签。
Phase B 再挂接标签；标签不参与这 10 条的选择。

另三种描述性案例的选择规则在 Phase B 冻结：

1. 方向一致：PANEL-DISJOINT 中 `d0*dC>0`，按哈希顺序取前 5；
2. 方向相反：PANEL-DISJOINT 中 `d0*dC<0`，按哈希顺序取前 5；
3. 环境变化：PANEL-ALL 中具有 >=2 个环境的 Anchor 对，按
   `range(dC)` 降序、哈希升序取前 5 对，并列出该对 min/max dC 的环境。

描述性案例只解释整体结果，不代替整体统计。

### 3.9 PCQM 规模扩展规则

1. 先在 100k 前缀上完成 Phase A；
2. 若 100k 的 `main_pairs < 100` 或 `PANEL-DISJOINT < 30`，判定结构支持不足；
3. 结构支持不足时，使用历史固定 1M 前缀重跑同一 Phase A 代码；
4. 扩展只看 label-free 支持统计，不看任何标签、相关性、案例或响应；
5. 1M 是上限；不再扩展；
6. 报告中同时给出 100k 和 1M 的支持统计，并说明扩展触发原因。

## 4. Phase B — 真实跨层次响应

只有 Phase A 文件写盘并提交后，才允许挂接原始标签。

### 4.1 标签

- 同一完整身份多个原始 row：主统计用真实标签中位数；
- 报告重复 row 数、标签 min/max/spread、NaN 数；
- 不因标签差异大而事后删除；
- 单独报告“四对象均无重复身份”的敏感性结果；
- PCQM 只读取已许可 1M gids 对应的 train 标签；
- MolLipo 若支持不足，不进入 Phase B，不读取 `labels_train`。

### 4.2 响应

对每个四对象观测：

```
d0 = y(B) - y(A)
dC = y(G_B) - y(G_A)
```

不预设二者同尺度、同符号或固定比例；不估计化学因果效应。

### 4.3 指标

1. `d0, dC` 的 Pearson、Spearman；
2. 非零响应符号一致率；
3. d0/dC 正负比例及 2x2 符号表；
4. Anchor 对等权（每对 median dC）与观测等权结果；
5. PANEL-DISJOINT 结果；
6. 每个 Anchor 对在不同环境中的 dC 分布：median/IQR/min/max/符号反转比例；
7. 独立响应大而组合响应接近零的比例，及相反情况：
   - `sd0 = std(d0 over unique anchor pairs)`
   - `sdC = std(dC over observations)`
   - large d0: `|d0| >= 0.5*sd0`；near-zero dC: `|dC| <= 0.1*sdC`
   - 同样定义 large dC / near-zero d0；
8. 环境内变化：`eta^2 = 1 - sum((dC-pair_median)^2)/sum((dC-global_mean)^2)`；
9. 对多环境 Anchor 对，先 `median_C dC(A,B)` 再与 d0 比较。

### 4.4 固定数值复用参照

不训练任何预测器：

```
dC_hat_ZERO   = 0
dC_hat_ANCHOR = d0
```

报告 MAE、RMSE（观测级和 Anchor 对级）、median absolute error、ANCHOR 相对 ZERO 的
MAE 改善。若 ANCHOR 不优于 ZERO，不得据此否定所有跨层次规律；也不得增加事后
尺度系数、非线性映射、条件回归器来补救。

## 5. Phase C — 排除组成与随机对应

### 5.1 组成匹配严格分析

在 MATCHED-ALL / MATCHED-DISJOINT 上重复 Phase B 主要指标。

- 若 MATCHED-DISJOINT < 30：`INSUFFICIENT_MATCHED_SUPPORT`；
- 若一般面板正面关联但严格子集支持不足或方向不一致：
  `COMPOSITION_CONFOUND_UNRESOLVED`；
- 不能把一般子集的正结果归因于结构计算知识。

### 5.2 匹配 Anchor 标签置换

- 按主签名分组；
- 每组至少 2 个不同 Anchor 身份才置换；
- 每次置换在 Anchor 身份层执行：同一 Anchor 在全部观测中标签一致；
- Parent 标签不变；结构、端口、环境、面板不变；
- 每组保持标签多重集；单例组不变并单独披露；
- 1000 次，seed 0；
- 统计：Anchor 对等权 Spearman、符号一致率、ANCHOR vs ZERO MAE 改善、
  MATCHED-DISJOINT 指标；
- 报告实际变化 Anchor 数、受影响观测覆盖率、REAL 的置换百分位；
- `permutation_support_ok` 要求：变化 Anchor 数 >=20 且受影响观测比例 >=20%；
  否则不得把 REAL 优于弱置换当成结构特异性证据。

### 5.3 稳健性

- PANEL-DISJOINT 观测级 bootstrap 2000 次，2.5/50/97.5 百分位；
- PANEL-ALL Anchor 对聚合统计；
- 去除最高频单个 Anchor 身份后的结果；
- 去除任意一个 Anchor 对后的结果范围：
  - PANEL-DISJOINT / MATCHED-DISJOINT：精确 leave-one-pair-out；
  - PANEL-ALL：Pearson 精确 leave-one-out；Spearman 在固定哈希抽样的 2000 个
    Anchor 对上做 leave-one-out（若总对数更少则全做），报告为抽样范围；
- 每个 Anchor 对只保留一个固定哈希环境；
- 无重复完整分子身份的敏感性结果；
- 不把共享 Anchor 对的普通 bootstrap 当独立样本置信区间；
- 低支持或依赖性强的结果标记探索性。

## 6. 判定

两个数据集分别判定，不合并不同性质单位，不跨数据集平均相关性。

### 6.1 支持门槛

```
main_support_ok    = main_pairs >= 100 and panel_disjoint >= 30
matched_support_ok = matched_disjoint >= 30
permutation_support_ok = changed_anchors >= 20 and affected_obs_fraction >= 0.20
```

### 6.2 CROSS_LEVEL_SIGNAL

全部满足：

- `main_support_ok`；
- PANEL-DISJOINT Spearman 点估计 >= 0.25；
- PANEL-DISJOINT bootstrap 2.5% 下界 > 0；
- PANEL-DISJOINT 非零符号一致率 >= 0.60；
- `matched_support_ok`，且 MATCHED-DISJOINT Spearman 与主面板同号；
- MATCHED-DISJOINT 上 REAL 的主要关联指标 >= 匹配置换的 95 百分位；
- `permutation_support_ok`；
- 去除最高频 Anchor 后主面板 Spearman >= 0.20 且同号；
- PANEL-DISJOINT 精确 leave-one-pair-out 的所有 Spearman 同号（不要求都 >=0.25）。

该标签只说明独立对象标签具有值得进一步研究的跨层次关联；不要求 ANCHOR 数值
复用优于 ZERO，但必须单独报告。若数值复用失败，不能宣称已获得有效数值组合规则。

### 6.3 COMPOSITION_CONFOUND_UNRESOLVED

主面板支持充分且一般关联达到正面筛查线（Spearman>=0.25 且 bootstrap 下界>0），
但组成匹配、置换控制或独立性不足，无法判断关联来源。

### 6.4 INSUFFICIENT_CROSS_LEVEL_SUPPORT

真实四对象观测太少（`main_support_ok=False`），无法可靠检验核心命题。
这是数据支持不足，不是计算规律被证伪。

### 6.5 NO_SUPPORTED_CROSS_LEVEL_SIGNAL

主面板支持充分、组成匹配/置换控制完成到可判定程度，但一般关联未达到正面筛查线。
披露实际区间，不把未通过判据解释为严格等价或零相关证明。

### 6.6 INVALID_OR_BLOCKED

核心工程检查、数据身份、隔离、Parent 重建或预算问题导致无法判断。

### 6.7 MolLipo 的特殊处理

若 MolLipo `main_support_ok=False`：

- 判定 `INSUFFICIENT_CROSS_LEVEL_SUPPORT`；
- 只交付实际完成的结构审计；
- 不读取 `labels_train`，不执行 Phase B/C，不生成标签案例；
- 在报告中明确未执行阶段。

## 7. 正确性检查

至少完成：

1. 参与标签分析的四个分子都真实存在于许可数据；
2. 所有标签都是原始数据标签；
3. 原子重编号后精确身份、切割 key、Anchor 匹配不变；
4. 同 cap 不同 rooted identity 不被错误合并；
5. 真实 Parent 可由 rooted S/C 和连接信息精确重建；图不等即停止；
6. Anchor/Parent 角色无身份重叠；
7. 主分析观测满足精确共同环境；
8. PANEL-DISJOINT 三个不共享约束全部通过；
9. 置换保持签名分组、Anchor 身份级一致性和组内标签多重集；
10. Phase A 选择与性质数值无关（输入文件清单不含标签文件）；
11. 主要指标用 numpy 公式与 scipy 独立实现复算；
12. 无 Official Valid/Test 访问。

核心身份或隔离检查失败：停止对应数据集，报告 `INVALID_OR_BLOCKED`。

## 8. 资源与预算

- CPU-only；8 threads；GPU 0；`CUDA_VISIBLE_DEVICES=""`；
- seed 0；
- 目标墙钟 30–45 分钟，硬上限 90 分钟；
- 预留至少 10 分钟核验、报告、提交；
- 不训练任何模型；
- 记录各阶段 wall/CPU/peak RSS、线程、GPU 使用、数据访问清单。

## 9. 预先登记的 label-free 探索说明

在冻结本协议前，已做过不读取任何标签的结构规模探索，用于选择可执行的资产路径：

- 100k PCQM 的 PANEL-DISJOINT 约为 18，低于 30，因此按 3.9 扩展 1M；
- 1M PCQM 的 Anchor 对约 4.2 万，PANEL-DISJOINT 约 195；
- 1M 主签名严格子集的 MATCHED-DISJOINT 约 28（低于 30）；
- MolLipo 的四对象观测约 6，明显不足。

这些数字只来自结构记录、canonical identity、cap 匹配和面板约束，不含任何原始
性质值。正式运行会重新计算并写入 JSON；若与探索数字略有差异，以正式运行为准。
该探索不改变协议中的角色、切割、匹配、签名或判据定义。

## 10. 冻结配置

所有数值、路径、阈值、哈希 salt、随机种子见 `configs/frozen.json`。
`configs/frozen.json` 的 sha256 写入所有 Phase A 产物和最终 provenance。

# R2-MOMENT-MLP 跨数据集试点 v0 — 冻结协议

Round: `r2-moment-cross-dataset-pilot-v0`
本文件在**任何正式训练之前**冻结。冻结后只允许修复实现错误（记入
`analysis/deviations.json`），不允许修改模型、horizon、学习率日程、数据选择或判定阈值。

## 0. 唯一问题

在 Lipo 上表现较强的**非递归**局部结构计算模型（显式 R2 局部编码 + 440 维矩状态 +
自由非线性 MLP 读出），能否在 **ZINC** 与 **ogbg-molpcba** 上取得具有竞争力的预测性能？

本轮只做迁移验证：不搜索模型、不做消融、不引入解释模块、不刷新 SOTA、不做内容混杂研究。

## 1. 冻结资产（只读复用，运行时校验 sha256）

| 资产 | 用途 | sha256 |
| --- | --- | --- |
| `quadratic_structural_response_pilot_v0/code/qsr_model.py` | 440 维状态定义 `readout_state` + `MLPHead` | `12ae3da4…9d30` |
| `quadratic_structural_response_pilot_v0/code/qsr_common.py` | 状态维度/块定义、C.BLOCK_NAMES | `dd43c39a…e2d0` |
| `graph_word_incidence_composition_pilot_v0/code/gwic_model.py` | `SENTENCE_BASE` 编码器（S1/S2/R2） | `66926fac…87e73` |
| `…/gwic_structure.py` | 冻结 R2 结构定义（校验基准） | `97e2e35b…cb56` |
| `…/gwic_common.py`, `…/configs/gwic.json` | IO 约定、编码器维度 | `6d081769…a97cb`, `9ed13ab7…7e090` |
| `r2_sentence_replication_v1/code/r2_common.py` | GWIC 导入链与 pin 口径 | `6d0e0a5f…100c5` |
| `lcrc_cross_task_preparation_v1/code/molecular_graph.py` | degree / min-ring / ring 原子的确定性图算法 | `59a49724…46db` |
| `lcrc_pcba_scale_pilot_v1/code/pc_metrics.py` | masked BCE + 官方 OGB Evaluator | `1faaf09b…db5f` |

模型来源：HEAD `5ef8ee2e` 的 QSR MLP arm（参数量 416,176，Lipo D0 best Dev RMSE
0.5279，final 0.5736）。**只迁移 MLP arm**，不迁移 QUAD，不用 Lipo checkpoint 初始化。
0.5279 是单 seed 的最佳检查点成绩，不作为稳定性能水平。

## 2. 计算核心（逐字节不变）

`r2m_model.R2MModel` = 冻结 `GM.build_model(use_words=False)` 编码器 +
冻结 `QM.readout_state` 440 维状态 + 冻结 `QM.MLPHead`。

保持不变的部分：

* S1 typed neighbour encoding（neighbour atom type × bond type 联合嵌入）；
* S2 typed rooted path encoding（`path_cat = atom_type × 25 + bt1 × 5 + bt2`，rooted
  non-backtracking 2-path，含 closure 标志与末端原子内容）；
* R2 诱导子图的原子与键统计（dist-1/dist-2 原子和/均值、R2 全集键和/均值/距离桶、
  R2 规模标量）；
* per-root 非线性编码（`backbone_mlp` 552/752→192→96 + LayerNorm，依数据集输入维度）；
* sum / mean / second-moment 池化（`h_sum_scaled, h_mean, h_moment2, a_mean, a_moment2,
  b_mean, b_moment2`）；
* 8 维图级标量块与 MLP 图级读出（440→192→96→out，SiLU，末层严格置零）。

一致性证据：`r2m_checks.check_lipo_forward_parity` 把冻结 QSR MLP best checkpoint
载入本轮实现，在 Lipo Dev 分子上与原 `QsrModel` 前向逐元素比较（状态与预测差为 0），
并与 `results/mlp/predictions_best_dev.csv` 复算一致。

禁止项（已由检查强制）：递归隐状态消息传播、teacher、SSL、外部预训练、数据集专属
计算模块（DCC-L / FIXED1 / GINE / Transformer 等）。

## 3. 数据集与适配

### ZINC（PyG `ZINC(subset=True)`，官方 Train 10,000 / Valid 1,000）

可用属性（官方发布仅此两类离散属性）：

* 原子：原子类型索引 `x[:,0]`，vocabulary 0..20 → `atom_dims=[21]`；
* 键：键类型索引 `edge_attr` ∈ {1,2,3,4} = single/double/triple/aromatic →
  `bond_dims=[5]`（宽度 5 保留 0 号占位，使 `path_cat` 编码布局与 OGB 一致）。

**缺失且不伪造**的 OGB 原子/键列：chirality、formal charge、total H、radical electrons、
hybridization、aromatic atom flag、in-ring atom flag、bond stereo、bond conjugation。
这些列被**删除**，不是补零、不是用常数冒充。

从原始键表确定性计算（`molecular_graph`，与 Lipo cache 完全相同的算法）：
`degree`、`min_ring`、`in_cycle`（原子标量 5 列中的 3 列），以及图级标量
`[log1p(n_atoms), log1p(n_bonds), cycle_rank, n_components, mean_deg, max_deg,
mean_in_cycle, slot8]`。ZINC 的 slot8 定义为「与芳香型键相连的原子比例」（由真实键类型
导出），因为它没有 OGB 的原子芳香标志，语义差异已记录。

最终状态维度：440（8 块宽度不变）。参数量：编码器 173,533 + 读出 103,297 = **276,830**。

### PCBA（官方 `ogbg-molpcba` scaffold split，Train 350,343 / Valid 43,793）

九列 OGB 原子特征 + 三列 OGB 键特征全部可用（`atom_dims=[119,5,12,12,10,6,6,2,2]`
来自安装版 OGB `get_atom_feature_dims()`，运行时校验；`bond_dims=[5,6,2]`）。
官方 SMILES 用 OGB 自己的 `atom_to_feature_vector` / `bond_to_feature_vector` 生成，
在抽样分子上与官方 `processed` 张量逐元素一致。

437,929 条官方 SMILES 中有 **2 条**（Al 氢化物络合物）在当前 RDKit 版本下常规
sanitize 失败；对这两行改用 `sanitize=False` + 除 valence 外的完整 sanitize，
其原子/键特征与官方 processed 张量逐元素一致（`r2m_checks` 覆盖）。逐行 `parse_mode`
写入 cache，正式 cache 中 `{'0': 394134, '1': 2}`。没有任何行被丢弃。

最终状态维度：440。参数量：编码器 312,879 + 读出 115,616 = **428,495**
（读出末层宽度 96→128，这是唯一的结构性差异）。

### 标签隔离

* ZINC：只使用官方 Train/Valid 标签（PyG 官方划分）。
* PCBA：标签来自官方行序 `graph-label.csv.gz`，**只取官方 Train/Valid 行**，
  官方 Test 行从不索引、从不进入 cache；cache 内没有任何官方 Test 行。
* 本轮**不读取 Official Test 标签，不做 Test 推理或评分**。

### 结构 cache

R2 句子（dist1/dist2 原子、typed 2-path、R2 诱导键表及距离桶）由本轮的
`r2m_struct.build_fast` 在**去掉 candidate-word 枚举**（模型不使用任何 word 字段）后
构建，逐字段与冻结 `gwic_structure.build_molecule_struct` 相同（抽查 120 分子/数据集）。
cache 为扁平 `.npy` 目录（memmap 读取），每成员 sha256 写入 `meta.json` 并在训练启动时重算校验。

| cache | 行 | 原子 | 键 | 2-path | R2 键条目 | 大小 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| zinc | 11,000 | 254,747 | 274,125 | 761,756 | 1,355,778 | ~50 MB |
| pcba | 394,136 | 10,186,607 | 11,005,665 | 30,703,754 | 54,216,634 | 1.8 GB |

## 4. 训练配方（两个训练单元，seed 0，从头训练）

### ZINC — R0（`zinc_performance_search_v1/PLAN.md` 冻结配方）

AdamW（β=0.9/0.999, eps 1e-8），peak lr 1e-3 → min 1e-5，wd 1e-5，500 步线性 warm-up
后逐步 cosine；dropout 0；grad clip 5.0；batch 128 分子；**L1 on raw y**；指标 raw-y MAE；
600 epochs；每 epoch 全量 Valid（1,000）。选择：严格 best Valid MAE（并列取更早 epoch），
无 early stop。

### PCBA — W2/FIXED1 从头配方（`lcrc_pcba_structural_gain_sprint_v1`）

AdamW（β=0.9/0.999, eps 1e-8），1 epoch 线性 warm-up 3e-5 → 3e-4，随后逐步 cosine
到 1e-5，**分母固定为冻结的 40-epoch 日程**（109,520 updates，绝不压缩）；wd 1e-3；
dropout 0.10（施加在 440 维状态 U 上，位置与 QSR 一致）；grad clip 5.0；batch 128 分子；
masked BCEWithLogits（只看观测条目）；指标为官方 OGB macro AP；
**目标 horizon 25 epochs = 68,450 updates（40-epoch 日程的前缀）**；每 epoch 全量 Valid（43,793）。
选择：严格 best Valid AP（并列取更早 epoch），无 early stop。

两个数据集共享：`default_rng(seed+101)` 每 epoch 一次置换；归一化统计只用各自 Train
（atom scalars、graph scalars）；类别支撑只用 Train，未见类别在训练前零化。

## 5. 预算与 horizon 冻结规则

* 目标墙钟 90 分钟，硬上限 2 小时；GPU 硬预算 4 A100·h；两张 A100 分别跑 ZINC / PCBA。
* 正式训练前先跑**短程计时**（每数据集 2 epochs，写入独立目录，不参与任何选择）。
* 若按计时外推完整 horizon 超出预算，则在正式训练前冻结可执行 horizon
  （保持上述日程定义，取前缀/截断），保留**完整官方 Train**，并在 manifest 与报告中标记
  `HORIZON_LIMITED`。训练中不因中途性能改变配方、不延长、不追加实验。

## 6. 必要检查（`code/r2m_checks.py`，CPU 本地运行，结果提交）

1. `split_isolation` — 官方划分成员、Fit/Valid 无交集、Train 全量使用；
2. `label_isolation` — PCBA cache 无官方 Test 行、无 Test 标签；ZINC 标签有限；
3. `structure_builder_parity` — 快速 R2 构建器 == 冻结 GWIC 构建器（非 word 字段全等）；
4. `collate_parity` — 向量化组批 == 显式循环组批（逐张量相等）；
5. `graph_scalar_audit` — cache 的 8 维图标量 == 独立复算；
6. `pcba_feature_parity` — 适配特征 == 官方 OGB processed 张量（抽样）；
7. `atom_renumbering` — 原子重编号后 440 维状态不变（<1e-5）；
8. `batch_isolation` — 单分子与同批其它分子无关（状态/预测差 <1e-5）；
9. `missing_labels` — masked BCE 严格忽略 NaN；
10. `parameters_and_gradients` — 参数量 pin、loss/梯度有限且非零；
11. `no_recursive_state` — 无递归模块，`encode_h` 不读取任何 `h`；
12. `lipo_forward_parity` — 迁移实现复现冻结 QSR checkpoint 的 Lipo 前向。

## 7. 结果判定（预先设定，探索性筛选门槛）

ZINC（Valid MAE，越低越好）：

| 区间 | 判定 |
| --- | --- |
| ≤ 0.078537 | 强竞争力 |
| ≤ 0.083537 | 接近历史强参照 |
| > 0.083537 | 明显落后 |

PCBA（Valid AP，越高越好）：

| 区间 | 判定 |
| --- | --- |
| ≥ 0.275847 | 强竞争力 |
| ≥ 0.270847 | 接近历史强参照 |
| 0.265273 ≤ AP < 0.270847 | 一般水平 |
| < 0.265273 | 落后历史 W2 |

历史参照（仅描述性，不重训）：ZINC DCC-L 4-seed mean 0.075990 / seed0 0.078537、
LCRC-A seed0 0.076582、L-COMMON 0.080527（**DCC-L 使用 train-only SSL 初始化，本轮从头训练**）；
PCBA W2 0.265273、FIXED1 s0 0.275847 / s1 0.273104、DYNAMIC s0 0.275067、L-COMMON 0.259657
（**FIXED1 与当前 R2 并非相同架构，不是严格匹配对照**）。

最终分类：

* `BOTH_COMPETITIVE`：两数据集均达到「接近历史强参照」门槛；
* `DATASET_DEPENDENT`：只有一个达到；
* `BOTH_BELOW_REFERENCE`：两个完整训练均未达到；
* `INCONCLUSIVE_BUDGET`：预算或实现限制导致无法判断。

单 seed 结果只作初筛，不宣称跨数据集泛化已经成立。

## 8. 偏离记录

任何实现修复、horizon 冻结、cache 重建都写入 `analysis/deviations.json`，
不会静默并入协议。

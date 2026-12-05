# 可靠性能与机制参照索引

本文件只收录“能回到报告/协议/代码”的坐标。每个坐标必须带：split、指标语义、参数量、seed、Test 暴露状态、可比性类型。**不同协议的数字不得放在同一列里比较**；表中并列仅为了定位，不代表可直接做差。

## 1. 可比性类型

| 类型 | 含义 | 允许的结论 |
|---|---|---|
| `STRICT_MECHANISM` | 同数据、同 split、同初始化/预算/参数量，只改机制 | 机制因果的强候选 |
| `SAME_SPLIT` | 同数据/同 split/同指标，但容量、读出或配方不完全匹配 | 描述性排序，不能单独归因 |
| `CROSS_PROTOCOL` | 历史坐标、不同预算/特征/划分 | 只能作为“历史参照”，不能做显著性主张 |
| `SYNTHETIC` | 合成任务/已知真值 | 机制存在性，不外推到真实分子 |
| `EXTERNAL_PAPER` | 外部论文数字，本仓未复现 | 只能作背景；本索引不把外部数字混入本仓坐标 |

## 2. Test 暴露状态

- `NOT_READ`：报告明确 official Test 从未读取/加载/评分；只有 Valid/Dev。
- `DEV_TEST`：Test 在开发过程中被评分（含 best-Valid 选点、逐 epoch Test、train+valid refit 后终端评估）；不是盲测。
- `PUBLIC_ONCE`：一次性公开 Test/leaderboard 评估，已消耗。
- `NOT_MENTIONED`：报告没有说明；不能推断未读。
- `SYNTHETIC_CV`：合成数据的交叉验证，不涉及 official Test。

> “Test 未读”是报告声明，不是本索引的独立审计；索引保留原声明并把不确定性写明。

## 3. 坐标表

### 3.1 MolLipo（Lipo）

D0/D1 是 official Train 内的 Fit/Dev 划分（2856/504），不是 official Valid；`Valid 420` 才是官方 Valid。参数列 `—` 表示报告未给出或索引未核到，不猜。

| # | 坐标 | 数据/划分 | 指标 | 参数 | seed | Dev/Valid | Test | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | GINE | Lipo D0 | RMSE | — | 3 | 0.5266 | — | NOT_READ | SAME_SPLIT | `r2_sentence_replication_v1` |
| L2 | GINE | Lipo D1 | RMSE | — | 2 | 0.5534 | — | NOT_READ | SAME_SPLIT | 同上 |
| L3 | R2-SENTENCE | Lipo D0 | RMSE | 416,177 | s0/s1 | 0.5506 / 0.5464 | — | NOT_READ | SAME_SPLIT | 同上 |
| L4 | R2-SENTENCE | Lipo D1 | RMSE | 416,177 | s0 | 0.5644 | — | NOT_READ | SAME_SPLIT | 同上 |
| L5 | L-COMMON | Lipo D0/D1 | RMSE | — | 1 | 0.6296 / 0.6148 | — | NOT_READ | SAME_SPLIT | `structural_encoder_bottleneck_v0` |
| L6 | LCRC-A / C1 | Lipo official Valid | RMSE | 294,135 | 1 | 0.7086–0.7267 | — | NOT_READ | CROSS_PROTOCOL | `lcrc_encoder_boundary_reference_v0`; `context_conditioned...` |
| L7 | L-WIDE | Lipo official Valid | RMSE | ~464k total | 1 | 0.6704 | — | NOT_READ | STRICT_MECHANISM（容量匹配） | `structural_encoder_bottleneck_v0` |
| L8 | GX-FIXED | Lipo official Valid | RMSE | ~464k total | 1 | 0.5712 | — | NOT_READ | STRICT_MECHANISM | 同上 |
| L9 | GX-EGO2 | Lipo official Valid | RMSE | ~464k total | 1 | 0.5880 | — | NOT_READ | STRICT_MECHANISM（半径限制） | 同上 |
| L10 | GINE encoder | Lipo official Valid | RMSE | 332,731 | 1 | 0.6781 | — | NOT_READ | STRICT_MECHANISM（共享读出，预算 +13.1%） | `lcrc_encoder_boundary_reference_v0` |
| L11 | FIXED1 encoder | Lipo official Valid | RMSE | 294,135 | 1 | 0.7267 | — | NOT_READ | 同上 | 同上 |
| L12 | MLP readout | Lipo D0 | RMSE | 416,176 | s0 | 0.5279 | — | NOT_READ | STRICT_MECHANISM（同 encoder/init） | `quadratic_structural_response_pilot_v0` |
| L13 | QUAD readout | Lipo D0 | RMSE | 410,340 | s0 | 0.5513 | — | NOT_READ | STRICT_MECHANISM | 同上 |
| L14 | COUNT | Lipo D_check | RMSE | — | 1 | 0.7232 | — | NOT_READ | SAME_SPLIT（冻结实现） | `structural_predictive_bottleneck_audit_v0` |
| L15 | GINE2 | Lipo D_check | RMSE | — | 1 | 0.6423 | — | NOT_READ | SAME_SPLIT | 同上 |
| L16 | GINE5 | Lipo D_check | RMSE | — | 1 | 0.6344 | — | NOT_READ | SAME_SPLIT | 同上 |
| L17 | COUNT+GINE5 blend | Lipo D_check | RMSE | 3 参数 | 1 | 0.616 | — | NOT_READ | SAME_SPLIT（3 参数校准） | 同上 |
| L18 | RICE-CUM | Lipo D0 | RMSE | — | 1 | 0.5994 | — | NOT_READ | SAME_SPLIT | `rooted_interaction_cumulant_encoder_pilot_v0` |
| L19 | WORD_PREFIX | Lipo D0/D1 | RMSE | — | 1 | 0.6991 / 0.6891 | — | NOT_READ | SAME_SPLIT | `structural_word_functions_s0_v1` |
| L20 | GINE_RAW_REF | Lipo D0/D1 | RMSE | — | 1 | 0.6101 / 0.6722 | — | NOT_READ | SAME_SPLIT | 同上 |
| L21 | ALL/SHARE-LIN-REAL（legacy init） | Lipo D0/D1 | RMSE | 11,717 | s0（s1 见报告） | 0.5936 / 0.6305 | — | NOT_READ | SAME_SPLIT（共享生成器；free ALL 容量不匹配） | `structural_role_sharing_route_8h_v0`; `structure_preserving_shared_computation_v0` |
| L22 | OSFI FULL（round ENC） | Lipo D0 | RMSE | 226,657 | s0 | 0.5835 | — | NOT_READ | SAME_SPLIT（同轮参照） | `observable_structural_function_interface_8h_v0` |
| L23 | OSFI CUT-DENSE-BIND | Lipo D0 | RMSE | 235,970 | s0 | 0.7167 | — | NOT_READ | STRICT_MECHANISM（唯一固定切口；vs MEAN 同张量） | 同上 |
| L24 | OSFI CUT-DENSE-MEAN | Lipo D0 | RMSE | 235,970 | s0 | 0.9604 | — | NOT_READ | STRICT_MECHANISM（源绑定被消除） | 同上 |

### 3.2 PCBA（ogbg-molpcba）

| # | 坐标 | 数据/划分 | 指标 | 参数 | seed | Valid AP | Test AP | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| P1 | W2 | official scaffold | AP | 994,324 | 1 | 0.265273 | 0.253616 | DEV_TEST | CROSS_PROTOCOL / 历史基线 | `lcrc_pcba_dynamic_v1` |
| P2 | DYNAMIC | official scaffold | AP | 1,128,468 | 1 | 0.275067 | 0.262226 | DEV_TEST | STRICT_MECHANISM（vs W2） | 同上 |
| P3 | FIXED1 s0 | official scaffold | AP | 1,128,468 | 1 | 0.275847 | 0.257001 | DEV_TEST | STRICT_MECHANISM（vs DYNAMIC） | `direct_structural_computation_recurrence_v0` |
| P4 | FIXED1 s1 | official scaffold | AP | 1,128,468 | 1 | 0.273104 | 0.260301 | DEV_TEST | 同上 | 同上 |
| P5 | S3 | official scaffold | AP | 1,018,532 | 1 | 0.271489 | 0.250633 | DEV_TEST（后续轮评分） | STRICT_MECHANISM（vs F） | `lcrc_pcba_s3_v1`; `lcrc_pcba_s3_selective_v1` |
| P6 | S3-SP | official scaffold | AP | 1,036,420 | 1 | 0.266722 | 0.252549 | DEV_TEST | STRICT_MECHANISM（vs S3） | `lcrc_pcba_s3_selective_v1` |
| P7 | BOC FULL | official scaffold | AP | ~1.35M | 1 | 0.2660 | 0.254142 | DEV_TEST | SAME_SPLIT（vs W2） | `lcrc_pcba_boc_v1` |
| P8 | V（键 MP） | official scaffold | AP | ~245–288k | 2 | 0.258362 | — | NOT_READ | SAME_SPLIT | `lcrc_pcba_structural_gain_sprint_v1` |
| P9 | C（对照） | official scaffold | AP | ~245–288k | 2 | 0.229426 | — | NOT_READ | STRICT_MECHANISM（同配方） | 同上 |
| P10 | G（无 MP 图上下文） | official scaffold | AP | ~245–288k | 2 | 0.248040 | — | NOT_READ | SAME_SPLIT | `lcrc_pcba_no_mp_sprint_v1` |
| P11 | A（无 MP 注意力） | official scaffold | AP | ~245–288k | 2 | 0.245279 | — | NOT_READ | SAME_SPLIT | 同上 |
| P12 | S（静态 FFN） | official scaffold | AP | ~245–288k | 2 | 0.238654 | — | NOT_READ | SAME_SPLIT | 同上 |
| P13 | R2-MOMENT（from scratch） | official scaffold | AP | 428,495 | 1 | 0.24472 | — | NOT_READ | CROSS_PROTOCOL（架构迁移；非冻结函数迁移） | `r2_moment_cross_dataset_pilot_v0` |

> PCBA 的 Test 数字大多来自开发期评分（逐 epoch 或 best-Valid），不是一次性盲测；P1/P2/P3/P4/P5/P6/P7 的 Test 差值只能作为“是否值得继续”的弱证据。`0.003` 是多个 sprint 的候选门槛，不是统计显著性。

### 3.3 ZINC

| # | 坐标 | 数据/划分 | 指标 | 参数 | seed | Valid MAE | Test MAE | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| Z1 | DCC-L B-R0 | official 10k/1k/1k | MAE | 494,193 | 4 | 0.075990 ± 0.002137 | 0.067319 ± 0.000709 | DEV_TEST（一次性） | SAME_SPLIT（架构族内） | `zinc_performance_search_v1` |
| Z2 | DCC-L best single | 同上 | MAE | 494,193 | 1 | — | 0.066267 | DEV_TEST | 同上 | 同上 |
| Z3 | P3Null A | 同上 | MAE | 494,193 | 4 | — | 0.070879 | DEV_TEST | SAME_SPLIT | 同上 |
| Z4 | S（KSVD 显式统计） | official 10k/1k/1k，train+valid refit | MAE | 62 维 + XGB | 1 | 0.559099 | 0.592362 | DEV_TEST | CROSS_PROTOCOL（不同特征族） | `ksvd/results/luyin16/EXPERIMENT_ROUTE_SUMMARY...` |
| Z5 | S+direct-marginal | 同上 | MAE | 395 维 | 1 | 0.460278 | 0.445707 | DEV_TEST | SAME_SPLIT（特征族） | 同上 |
| Z6 | S+binding | 同上 | MAE | 411 维 | 1 | 0.440913 | 0.413400 | DEV_TEST | SAME_SPLIT（单 seed） | 同上 |
| Z7 | S+cross_cov | 同上 | MAE | 411 维 | 1 | 0.441877 | 0.435351 | DEV_TEST | SAME_SPLIT（单 seed） | 同上 |
| Z8 | 精确 patch path | ZINC，单 seed | MAE | — | 1 | 0.1872 | 0.1381 | DEV_TEST | CROSS_PROTOCOL | KSVD 路线总结 |
| Z9 | 层级关系上下文 | ZINC，单 seed | MAE | — | 1 | — | 0.1346 | DEV_TEST | CROSS_PROTOCOL | 同上 |
| Z10 | R2-MOMENT（from scratch） | official 10k/1k/1k | MAE | 276,830 | 1 | 0.11995 | — | NOT_READ | CROSS_PROTOCOL（架构迁移；非冻结函数迁移） | `r2_moment_cross_dataset_pilot_v0` |
| Z11 | OSFI FULL（round ENC） | official 10k/1k | MAE | 226,657 | s0 | 0.1871 | — | NOT_READ | SAME_SPLIT（同轮参照） | `observable_structural_function_interface_8h_v0` |
| Z12 | OSFI CUT-DENSE-BIND | official 10k/1k | MAE | 235,970 | s0 | 0.2145 | — | NOT_READ | STRICT_MECHANISM（唯一固定切口；vs MEAN 同张量） | 同上 |
| Z13 | OSFI CUT-DENSE-MEAN | official 10k/1k | MAE | 235,970 | s0 | 0.4381 | — | NOT_READ | STRICT_MECHANISM（源绑定被消除） | 同上 |

> ZINC 的 0.060 是历史目标，不是已达成坐标；DCC-L 的最好单点 0.066267，4-seed 均值 0.067319。Z4–Z10 不是 DCC-L 的匹配对照，不能直接说“字典/统计优于 DCC-L”。
> Z11–Z13 是本轮 600-epoch、AdamW 1e-3、L1、无 SSL 初始化的小宽度（96）参照，明显弱于 DCC-L 族；它们只用于同轮三臂相互比较，不可与 Z1–Z3 直接并列排名。

### 3.4 PCQM4Mv2

| # | 坐标 | 数据/划分 | 指标 | 参数 | seed | Valid | Test-dev | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| Q1 | W2 300K | PCQM4Mv2 300K prefix | MAE (eV) | 939,079 | 1 | 0.1496 | — | NOT_READ（Test-dev 未评分） | CROSS_PROTOCOL | `lcrc_pcqm4mv2_transfer_pilot_v1` |
| Q2 | W2 1M | PCQM4Mv2 1M prefix | MAE (eV) | 939,079 | 1 | 0.1323 | — | NOT_READ | CROSS_PROTOCOL | 同上 |
| Q3 | W3 1M | PCQM4Mv2 1M prefix | MAE (eV) | 2,038,167 | 1 | 0.12787 | — | NOT_READ | SAME_SPLIT（宽度） | `lcrc_pcqm4mv2_efficiency_width_v1` |
| Q4 | 常数基线 | 同上 | MAE (eV) | 0 | — | 0.9816 | — | — | 参照 | `lcrc_pcqm4mv2_transfer_pilot_v1` |

### 3.5 MolHIV（KSVD 轨显式统计）

| # | 坐标 | 数据/划分 | 指标 | 特征 | seed | Valid AUC | Test AUC | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|---|---|
| H1 | S（拓扑+化学组成） | MolHIV official | ROC-AUC | 205 维 + XGB | 1 | 0.7817 | — | NOT_READ | SAME_SPLIT（强基线） | KSVD 路线总结 |
| H2 | mean only | 同上 | ROC-AUC | 154 维 | 1 | 0.7936 | — | NOT_READ | SAME_SPLIT | 同上 |
| H3 | mean+std | 同上 | ROC-AUC | 308 维 | 1 | 0.8187 | — | NOT_READ | SAME_SPLIT | 同上 |
| H4 | S+mean+std | 同上 | ROC-AUC | 513 维 | 1 | 0.8266 | 0.7723 | DEV_TEST（train+valid refit） | SAME_SPLIT | 同上 |
| H5 | S+全部 12 块 | 同上 | ROC-AUC | 1998 维 | 1 | 0.8341 | 0.7779 | DEV_TEST | SAME_SPLIT | 同上 |

> MolHIV valid 正样本约 81，0.01–0.02 AUC 不应过度解释；Test 是冻结后的受控终端评估，不是未接触的盲测。

### 3.6 合成与内部划分（只作机制证据）

| # | 坐标 | 数据 | 指标 | seed | 结果 | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|---|
| S1 | B0 strict 1-hop | C4 vs C8 合成 | Acc | 5-fold | 0.842 | SYNTHETIC_CV | SYNTHETIC | `ksvd/results/C4_SUMMARY.md` |
| S2 | B0 m=4 | 同上 | Acc | 5-fold | 0.854 ± 0.03 | SYNTHETIC_CV | SYNTHETIC | 同上 |
| S3 | B1_L4_m6（RW+共享 KSVD） | 同上 | Acc | 5-fold | 1.000 | SYNTHETIC_CV | SYNTHETIC | 同上 |
| S4 | simple graph stats | U1A 合成 | BA | 5 | 0.935 | SYNTHETIC_CV | SYNTHETIC | `KSVD_FROM_SCRATCH_ROUTE_STATUS...` |
| S5 | FINAL KSVD | U1A 合成 | BA | 5 | 0.750 | SYNTHETIC_CV | SYNTHETIC | 同上 |
| S6 | INIT KSVD | U1A 合成 | BA | 5 | 0.713 | SYNTHETIC_CV | SYNTHETIC | 同上 |
| S7 | CSCl B（关系） | ZINC internal 8000/2000 | MAE | 2 | 0.46733 | NOT_READ | STRICT_MECHANISM（内部） | `cscl_v0_gpu` |
| S8 | CSCl A（加性） | 同上 | MAE | 2 | 0.42549 | NOT_READ | STRICT_MECHANISM | 同上 |
| S9 | CSCl C（关系打乱） | 同上 | MAE | 2 | 0.43108 | NOT_READ | STRICT_MECHANISM | 同上 |
| S10 | CSCl D（不透明） | 同上 | MAE | 2 | 0.40429 | NOT_READ | STRICT_MECHANISM | 同上 |
| S11 | CSCl v1 O-unit | 同上 | MAE | 1 | 0.3571 | NOT_READ | SAME_SPLIT | `cscl_v1_gpu` |
| S12 | CSCl v1 O-rich | 同上 | MAE | 1 | 0.3321 | NOT_READ | SAME_SPLIT | 同上 |

### 3.7 Tree-statistics boundary（Lipo，三种 random split）

| # | 特征 | 维度 | Valid RMSE 均值 | Test RMSE 均值 | 暴露 | 可比性 | 来源 |
|---|---|---|---|---|---|---|---|
| T1 | G0 | 76 | 0.8583 ± 0.0221 | 0.8432 ± 0.0189 | PUBLIC_ONCE | SAME_SPLIT（特征族） | `tree-statistics-boundary/REPORT.md` |
| T2 | WL2_BIN | 1152 | 0.7046 ± 0.0228 | 0.6637 ± 0.0283 | PUBLIC_ONCE | 同上 | 同上 |
| T3 | WL2_COUNT | 1152 | 0.7054 ± 0.0247 | 0.6717 ± 0.0335 | PUBLIC_ONCE | 同上 | 同上 |
| T4 | WL3_COUNT | 1665 | 0.7015 ± 0.0225 | 0.6752 ± 0.0360 | PUBLIC_ONCE | 同上 | 同上 |
| T5 | MORGAN_COUNT | 2124 | 0.7273 ± 0.0095 | 0.7099 ± 0.0285 | PUBLIC_ONCE | 同上 | 同上 |

> T1–T5 是 XGBoost 表格模型，不是 GNN；Test 是一次性公开评估，不能再用于模型选择。

## 4. 不能这样比较

1. **把 Lipo D0/D1 的 Dev 与 official Valid 420 混用**：D0/D1 是 Train 内划分，难度/协议不同。
2. **把 PCBA 的 Valid 与 Test 直接相减当因果**：Test 是开发期评分，且 best-Valid 选点。
3. **把 ZINC DCC-L 与 KSVD 统计模型的 MAE 直接比较**：特征族、输入、目标分解、训练预算都不同。
4. **把 MolHIV AUC 与 PCBA AP 混排**：指标语义不同（AUC vs AP），数据集不同。
5. **把合成 C4/U1A 的准确率当成真实分子结论**：合成只证明机制存在性。
6. **把 CSCl 内部 8000/2000 的 MAE 与 ZINC official 10k 比较**：划分与容量不同。
7. **把 `Test 未读` 当作 `Test 不存在`**：只说明本轮没有访问，不代表历史上从未访问。
8. **把外部论文数字放进本表**：本表只收本仓可追溯坐标；外部 SOTA 仅作背景，需单独标注论文与版本。

## 5. 关键参照的选择规则

- 机制判断优先用 `STRICT_MECHANISM`；没有严格对照时，明确写“描述性”。
- 性能判断优先用多 seed、同 split、同预算的坐标；单 seed 只能作方向。
- 解释判断优先用有干预/消融的坐标；仅有相关性不够。
- 任何 Test 数字必须带暴露状态；`DEV_TEST` 不得写成“泛化”。

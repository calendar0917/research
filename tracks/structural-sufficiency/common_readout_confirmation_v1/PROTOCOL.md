# PROTOCOL — common-readout-confirmation-v1

冻结于正式训练之前（`analysis/checks.json` 与本文件同一 commit）。机器可读常量在
`configs/experiment.yaml`；隔离输入缓存的构造与访问记录在 `analysis/prepare.json`、
`analysis/prepare_crosscheck.json` 与 `data/manifest.json`。

## 0. 两个问题

1. 上一轮 `L-COMMON` 相对 `L-native` 的较大收益（best +0.077313）能否在独立 seed1 复现？
2. 修复键特征错配后的 `GX-COMMON-FIXED`（seed0）能达到什么预测水平？

不设计新架构，不开展额外机制研究，不新增 seed/数据集/容量控制/超参搜索。

## 1. 三个正式训练单元与复用

| Unit | 编码器 | 读出 | seed（初始化 / batch order / 训练流） |
|---|---|---|---|
| `L-native-s1` | LCRC-C1 `LocalTrunk`（64 维） | 原始 `f`/`rho`（`cr_models.ArmA`，未改） | 1 / 1 / 1 |
| `L-COMMON-s1` | 同一 `LocalTrunk`（初态与上一行逐位相同） | 统一共同读出（上一轮定义） | 1 / 1 / 1；reader 初始化 seed1 |
| `GX-COMMON-FIXED-s0` | 原始 `GineTrunk('Gx')`（5×GINE+BN+残差+dropout） | 统一共同读出（同上） | 0 / 0 / 0；沿用上一轮 seed0 初态与训练计划 |

复用的历史结果（不重训）：`L-COMMON-s0`（上一轮结果，正确）、`L-native-s0`、
`Gx-native-s0`（历史 `Rf` stage1 表）、`GX-COMMON-s0`（上一轮错误 Gx 对照，仅作修复影响描述）。
不加载任何监督训练权重；不加载错误 Gx 的监督权重。

## 2. 初始化：最小 seed 参数化

历史构造在 `set_global_seeds(0)` 后一次性构造（`cr_common.canonical_c1_state`、
`gr_models.ModelSet._build_gx_state`、共同 reader）。本轮把它参数化为 `seed`：

* `canonical_c1_state(spec, norm, seed)`：同一构造代码，`set_global_seeds(seed)`；
* `historical_gx_states(spec, norm, counts, seed)`：G0/Gx 两条流都只用 `seed`；
* `build_reader(norm, seed)`：`set_global_seeds(seed)` 后构造同一个 `CommonReader`。

`seed=0` 逐位复现上一轮初态（`analysis/checks.json.init`，与上一轮自己的构造函数逐张量
比较）：

```
c1 seed0 full          7da553949f0b5f9b284ea6b209aca9c19027f8197cd5b670d3dc0650a9770f6b
g0 seed0 full          a5882e1c1436a5905099921f924cfbe54a985b7240d3781d718cb552ead96486
gx seed0 full          34f24eefa00e11d5c0a1cfcd3d5ca836c8b6389a6ccc4cdf0becd33ee4529aaa
L-COMMON encoder seed0 ed0afdfaea50d4cd5568e7a2aca8ec9164cff12d9383dbad54a93e17817d9ae9
GX encoder seed0       c95e551d18446fe989f5ed4a9debedcf46fe29119cd3158658f48b29de514e6d
reader seed0           2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3
batch order seed0      85582e73fe41b9e3c8fa24a3ce13afb4de63f570ae5e7ec4e4055d889ebc39c6
```

`seed=1`：同构造、同形状、同分布；所有随机张量与 seed0 不同，3 个确定性常量张量
（`local.path_gate.weight`=0、`local.norm.weight`=1、`local.norm.bias`=0）与 norm buffers
按构造不变（用 seed2 交叉验证其 seed 无关性）。`L-native-s1` 与 `L-COMMON-s1` 的编码器
27 个键逐位相同（同一 c1 seed1 状态）。记录值：

```
c1 seed1 full          a480196df9f7538d7ef64bcfbce8c5a462ca81bb5147c261288b04afef4045c3
L encoder seed1        da2a8fcf88653513a2464617ef3aac4396d619f28861f5719b8d0398ec0766ec
reader seed1           6e41ecaff3d343765bc8814c362638a787550ea82d060071542899e6c811a4e8
batch order seed1      359c135511da62a7149850ad0669c4653a02396faf265b3b5809351e21dfddf1
```

`GX-COMMON-FIXED-s0` 的整模型初态哈希 `75fec2bc…`（encoder `c95e551d…` + reader `2d15bc42…`），
与上一轮 `GX-COMMON` 初态完全相同；两者的唯一差别是下一节的边特征装配。

## 3. Gx 边特征修复（本轮唯一模型改动）

历史 `GineTrunk.encode_edges` 对 `Gx` 用 `cat([bond_feat, bond_feat])`。真实 collate 顺序是
**逐分子** `[u→v 块, v→u 块]`，物理键特征按分子连续存放。单分子 batch 精确；多分子 batch
时第二块取到其它分子的键特征（复算：eval chunk 256 下 99.2–99.7% 的有向边来源分子错，
`analysis/checks.json.edge_mapping`；上一轮记录 99.47%）。

修复：显示映射 `directed_to_physical(batch)`，对每条有向边返回其真实物理键在
`bond_feat` 中的行号（纯 gather、无参数、无新算子）：

* 每个分子 c 个物理键 → 有向位置 `[0,c)` 映射到该分子的 c 个键（正向），
  `[c,2c)` 映射到同一批 c 个键（反向）；
* 映射与显式 Python 循环参考实现逐元素相同；
* 不改任何其它 Gx 计算、参数量、层数、归一化、dropout、读出或初始化。

动工前必须通过（`analysis/checks.json.edge_mapping`）：

* 全部 3780 个许可分子的**每一条**有向边：端点对与真实物理键 `bond_index` 一致、
  方向与 fwd/rev 块一致、完整 13 维键特征行与物理键一致；
* 每条边的来源分子 == 两个端点所属分子 == 物理键所属分子；
* 34 个 batch 组合（27 个 Train batch、2 个 Valid eval chunk、4 个随机组合、1 个
  “最小 7 原子 + 最大 115 原子”组合）全部通过；映射与循环参考一致；
* 合成“单原子、零键”分子 + 真实分子混合 batch：边数 = 2×物理键数，映射正确，
  固定模型 eval 预测与各自单分子预测一致；
* 单分子 batch 上新旧装配逐位相同（证明修复只影响多分子组合），多分子上旧装配错配。

## 4. 数据隔离（物理隔离缓存）

训练进程只读一个文件：`data/mollipo_train_valid_v1.npz`
（SHA-256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`）。它只包含：

* Train 3360 + Valid 420 行的 lipo 原始属性（原子/键/smiles/组分，键端点保留分子内编号）；
* 同两 split 的官方图属性列（原子/键类别、degree、min-ring，分子内键端点）；
* 只含许可行的 target（3360+420 个浮点）；split 索引与 row id；结构 digest。

不包含任何 Test row id、Test target 或全量 label 数组；训练进程从不打开冻结的公共缓存。
`crc_prepare.py` 是唯一打开公共容器的步骤，其访问记录（容器 key、读取的成员、许可行数、
被丢弃的非许可行数、未读取 `test_idx`）冻结在 `analysis/prepare.json`。

等价性证据（`analysis/prepare_crosscheck.json`）：对 Train/Valid，隔离缓存重建的 LCRC
cache digest、官方图张量 digest、targets、scaler、norm fingerprint、spec hash 与上一轮
独立构造的 bundle 逐位一致；1/7/64 行 batch 的 collate 张量逐键相等。类别维度使用冻结
配置（`CATEGORY_COUNTS`），并验证 Train∪Valid 已覆盖每个冻结类别（因此该配置不依赖任何
Test 行），Gx seed0 初态哈希与历史逐位相同进一步闭环。

## 5. 训练（严格复用 `Rf`）

360 epoch，batch 128（27 step/epoch，9720 step），eval batch 256 且每 epoch 全量 Train/Valid；
标准化目标 MSE；AdamW peak 1e-3 / min 1e-5，wd 1e-5，betas (0.9,0.999)，eps 1e-8；
5 epoch 线性 warmup 后逐 step cosine（`gr_common.lr_at('Rf')`）；clip 5；
batch order `np.random.default_rng(seed).permutation`；严格最低 Valid raw RMSE 选 best
（平局取更早 epoch）；保存 best/final checkpoint 与对齐 Valid 预测。

`seed` 只进入三处：初始化、batch order、训练随机流（`set_global_seeds(seed)`）。
两 L 臂的 seed1 batch order 完全相同（同一 numpy 流）；`GX-COMMON-FIXED-s0` 与上一轮
`GX-COMMON` 的 batch order 相同。

## 6. 正确性检查（训练前必须全部 PASS）

`python crc_run.py checks` → `analysis/checks.json`（另见 `checks_summary.json`）：

1. **data**：隔离缓存 SHA、split 大小/互斥、row id 范围、target 行数、scaler、norm、spec、
   类别覆盖、特征宽度（51/9/13/42）、原子/键序与官方张量一致、上一轮 crosscheck 记录；
2. **init**：seed0 六个历史哈希 + batch order；seed1 独立性与分布；两 L 臂编码器逐位一致；
   与上一轮构造函数逐张量一致；
3. **units**：参数量（228,674 / 337,025 / 464,134）、全参数梯度有限非零、
   GX-FIXED 初态 == 历史 seed0；
4. **edge_mapping**：第 3 节全部内容；
5. **isolation**：三个单元在 eval mode 下，同一分子的预测与 batch 同伴、batch 顺序、
   chunk size（256 / 7 / 1）无关（容差 1e-5 相对）；共同读出与分子分组无关；
   并记录“旧装配在同一初态下不满足隔离”的对照证据（预期失败）；
6. **plan**：360/128/256/27/9720/135，LR/wd/clip 与 `Rf` 一致。

训练启动时还会断言：隔离缓存 SHA 匹配；`GX-COMMON-FIXED-s0` 的 encoder/reader 初态哈希
等于历史 seed0 值。

## 7. 结果分析

主表 7 行（历史 L-native-s0、Gx-native-s0、L-COMMON-s0、GX-COMMON-s0 + 本轮三个单元），
列：Model、Seed、Best Valid RMSE、Final Valid RMSE、Last20 Valid RMSE、Train RMSE@best、GPU-h。

```
A. seed1 配对：D_L(seed1) = RMSE(L-native-s1) − RMSE(L-COMMON-s1)   (best / final / last20)
B. 两个 seed 的 LCRC 读出收益：seed0（上一轮 L-COMMON 对历史 L-native）、seed1（本轮）
C. GX-COMMON-FIXED-s0 与 L-COMMON-s0 的差距（best / final / last20）
D. GX-COMMON-FIXED-s0 与错误 GX-COMMON-s0 的变化（仅描述修复影响）
```

配对 bootstrap：对齐 Valid 预测（按 row id），Bemis-Murcko scaffold 为簇，2000 次重采样，
seed 1703，只用于数据重采样不确定性；**不以分子重采样代替 seed 变异**。seed 变异以两个
seed 的点估计范围如实报告（2 个 seed 不构成区间估计）。历史 `L-native-s0`/`Gx-native-s0`
没有提交 Valid 预测，不做与其的配对分析。

## 8. 决策

`READOUT_GAIN_REPLICATED` 当且仅当 seed1 上：

* best 改善 `RMSE(L-native-s1) − RMSE(L-COMMON-s1) ≥ 0.03`；
* final 改善 `≥ 0.02`；
* last20 改善 `≥ 0.02`；
* 上述所有正确性检查（含训练后 checkpoint 隔离）通过。

否则报告实际效应与 `UNCONFIRMED_OR_MIXED_READOUT_GAIN`，不自动补 seed2。

独立报告与正确 GNN 的差距（研发尺度，非统计等价检验）：

* `gap = RMSE(L-COMMON) − RMSE(GX-COMMON-FIXED)`，主报告 seed0（与 GX-FIXED 同 init/计划），
  seed1 作参考；`≤0.02`：值得继续发展独立结构状态架构；`>0.04`：仍有明显性能缺口，
  下一轮需针对性设计；中间：保留不确定性。

不把上一轮“72% 差距缩小”当作干净参照下的结论；本轮不训练修复后的 Gx-native，因此也
不重新估计完整的 Gx 读出增益。

## 9. 预算与停止条件

GPU 目标 0.50 A100·h、硬上限 0.70 A100·h；GPU 阶段墙钟硬截止 25 分钟。只有 3 个正式
训练单元；不追加 seed、数据集、容量控制或超参搜索。时间预检只截断长度，不改 recipe。
本轮到交付为止，不自动开始下一代架构设计。

## 10. 交付与 ERRATA

`REPORT.md`、`PROTOCOL.md`、修复代码、`configs/`、正确性检查、预测、checkpoint、曲线、
主指标表、成本与最终 commit SHA。并在上一轮 `REPORT.md` **追加**简短 ERRATA（不改原始
数字）：原始 Gx 对照不满足图级 batch isolation，不能以“两臂共享同一错误”为由认为机制
比较不受影响。

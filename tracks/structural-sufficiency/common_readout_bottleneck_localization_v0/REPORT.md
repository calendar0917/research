# REPORT — common-readout-bottleneck-localization-v0

- Round：`tracks/structural-sufficiency/common_readout_bottleneck_localization_v0/`
- 协议：`PROTOCOL.md`（训练前冻结）；机器常量 `configs/experiment.yaml`
- 训练 commit：`173759d4c6bae89d0b6bf3f1711326febbd3cd81`（L-COMMON / GX-COMMON 两臂）
- 计时预检 commit：`fbad2fb98114`；rr run：`cbrl-v0-timing-20261202-122752-6acdf079`
- 正式运行 rr run：`cbrl-v0-l-20261202-123158-bc30241d`（`res-gpu0`）、
  `cbrl-v0-gx-20261202-123206-7d664bac`（`res-gpu1`）
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB ×2（一臂一卡），driver 550.163.01，
  torch 2.5.1+cu124，process backend
- 数据：`ogbg-mollipo` Official Train 3360 / Official Valid 420（完整）；Official Test
  **从未构造、评价或读取**（两阶段与两臂记录均为 `test_accessed=false`）
- 判定：**`READOUT_RELEVANT`**（规则 A）
- 实际 GPU 成本：**0.298 A100·h**（L 0.1337 + GX 0.1574 + 预检 0.0069；目标 0.45、硬上限
  0.65），GPU 阶段墙钟 9.8 分钟（硬截止 25 分钟）

**一句话结论：** 统一共同读出下，独立结构模型 LCRC 从 0.706885 提升到 0.629572
（+0.077313），强 GNN 从 0.630671 提升到 0.608422（+0.022249，无退步），两者差距由
0.076214 缩小到 0.021149（−72%，final/last20 同向）。读出侧确实是本轮之前的主要瓶颈之一；
但单 seed 且配对 bootstrap CI 跨零，不能把剩余 0.021 差距归因到某个具体编码机制。

---

## 1. 四行主表

| Model | Encoder params | Reader params | Best Valid RMSE | Best epoch | Final Valid RMSE | Train RMSE@best | GPU-h |
|---|---|---|---|---|---|---|---|
| 历史 L-native (`Rf`) | 213,376 | 15,298 | 0.7068848410 | 124 | 0.7334328805 | 0.2390721087 | 0.157 |
| 历史 Gx-native (`Rf`) | 340,485 | 38,529 | 0.6306711243 | 128 | 0.6507610446 | 0.2663507194 | 0.145 |
| **L-COMMON** | 213,376 | 123,649 | **0.6295718323** | 85 | 0.6553327185 | 0.2607135985 | 0.1337 |
| **GX-COMMON** | 340,485 | 123,649 | **0.6084224786** | 156 | 0.6390926778 | 0.2426754651 | 0.1574 |

末 20 epoch 平均 Valid RMSE：L-native 0.7325749630、Gx-native 0.6502918410、
L-COMMON 0.6557871707、GX-COMMON 0.6365494333。

机器可读版本：`analysis/main_metrics.csv`（同表 + Last20 列 + 来源列）。

主要量：

```
D_old    = 0.7068848410 - 0.6306711243 = 0.0762137167
D_common = 0.6295718323 - 0.6084224786 = 0.0211493537     (0.278 * D_old)
gain_L   = 0.7068848410 - 0.6295718323 = 0.0773130087     (相对 10.9%)
gain_G   = 0.6306711243 - 0.6084224786 = 0.0222486457     (相对 3.5%)

final   : D_old 0.0826718359 -> D_common 0.0162400407 (0.196 * D_old)
last20  : D_old 0.0822831220 -> D_common 0.0192377375 (0.234 * D_old)
```

新训练两臂的配对 scaffold-cluster bootstrap（Valid 420 行，各臂自己的 best checkpoint，
平方误差逐分子配对，Bemis-Murcko scaffold 为簇，2000 次重采样，seed 1703）：

| 量 | 点估计 | 95% CI | P(Δ>0) |
|---|---|---|---|
| RMSE(L-COMMON) | 0.629572 | [0.563929, 0.697463] | — |
| RMSE(GX-COMMON) | 0.608422 | [0.552740, 0.672808] | — |
| Δ = L − GX | 0.021149 | **[−0.024135, +0.069038]** | 0.812 |

**这个 CI 跨零。** 420 个 Valid 行的 Bemis-Murcko scaffold 恰好全部互不相同（420 个单元素簇，
`analysis/scaffold_check.json`），所以 scaffold-cluster bootstrap 在这里退化为逐分子的配对
bootstrap；它只反映数据重采样的不确定性，不含 seed 间变异。判定用的是协议里预先声明的
工程阈值，不是统计等价/显著性检验。

历史参照取自 `gnn_route_clarification_8h_v1/analysis/tables/stage1.csv`（mollipo / `Rf` /
L 与 Gx），读数在 `analysis/prepare.json` 里与 CSV 逐字段核对过（`stage1_csv_consistent`）。
历史没有提交 per-epoch 曲线或 Valid 预测，因此本轮**不做**历史/新运行的配对分析，也不
宣称两者构成完全同轮的随机性控制。

## 2. 方法要点（与协议一致）

* **编码器只读继承、逐位一致**：`L` 用原始 `cr_models.LocalTrunk`（64 维），`Gx` 用原始
  `gr_models.GineTrunk`（128 维，5×GINE + BN + 残差 + dropout）。两者都从头独立训练，
  不加载历史监督权重、不冻结、不蒸馏。初始化哈希与历史 `prepare.json` 逐位相同：
  `c1 7da55394…`、`g0 a5882e1c…`、`gx 34f24eef…`。
* **统一读出**（唯一新组件）：`q_i = SiLU(Linear(128,128)h_i)`，
  `z = [Σh, mean h, mean h², Σq, global42_norm, n, log1p n]`（556 维），
  `Linear(556,192) → SiLU → Dropout(0.1) → Linear(192,1)`，123,649 参数。
  LCRC 以补 64 个精确零进入 128 维公共接口（检查断言整列为 0）。两臂读出 state dict 逐位
  一致（同一独立 seed0 流生成一次后复制）。
* **global42** 使用原始 LCRC Train-only 标准化；两臂 reader buffer 与各自编码器 buffer
  逐位相同，两臂 `z_global` 输出差为 0。
* **训练**：严格 `Rf`（360 epoch、batch 128 = 27 step/epoch、标准目标 MSE、
  `set_global_seeds(0)` + `default_rng(0).permutation`、per-step warmup+cosine、clip 5、
  每 epoch 全量 Train/Valid、严格最低 Valid 选 best、平局取更早）。两臂 batch order
  SHA256 完全相同（`85582e73fe41…`）。360/360 epoch 全部完成，无 NaN/Inf。

## 3. 读出能力正对照（问题 1 的答案）

在 eval mode 下用随机 native head 做等价的数值 witness（`analysis/checks.json`）：

| witness | 构造 | 需要隐藏单元 | 结果 |
|---|---|---|---|
| 原始 Gx `DenseHead` | s1/m1/global42/log1p n 权重直接拷入，m2 与 sq 权重置零，其余单元置零 | 128 | **PASS**，max rel diff `4.8e-07` |
| 原始 LCRC `f`+`rho` | f 的隐藏层放进 q；`Σ_v f(h_v) = w2f·sq + b2f·n` 这个**线性泛函**用两个 ± 单元实现（`SiLU(x)−SiLU(−x)=x`）；rho 的 64 个隐藏单元读取 m1/m2/global42/log1p n 的全部 171 个输入；rho 输出 bias 保留 | 130 | **PASS**，max rel diff `4.9e-07` |

恒等式本身的 float32 残差 `4.8e-07`。因此**共同读出在 eval 函数族上确实包含两种原始读出**，
且不是靠额外可训练 adapter。构造参数只用于这个 witness，从未用于正式训练初始化。
声明边界：只证明函数族包含关系，不声明优化难度、梯度可达性或样本效率相同。

## 4. 最小正确性检查

全部通过（`analysis/checks.json`，`checks_summary.json` 5/5）：

| # | 检查 | 结果 |
|---|---|---|
| 1 | Train/Valid 行身份、标签、scaler、cache/spec 哈希 | PASS：3360/420，Train∩Valid=∅，target 逐位等于官方表对应行；scaler mean `2.1621607144740187` / std `1.211539840098397`（Train-only，与历史逐位一致）；spec `a65c67f9…`、norm fingerprint `3c87249a…` 与历史一致 |
| 1b | 原子/键序与 GINE 张量身份 | PASS：LCRC cache 与官方图缓存的原子序、键序一致；限定 Train/Valid 的 GINE 张量与历史 `gr_data.GineCache` 逐张量相等 |
| 2 | 两臂编码器初始化 = 历史构造 | PASS：c1/g0/gx 三个 state hash 逐位相同，逐张量 `torch.equal` |
| 3 | 共同读出初态逐位一致 | PASS：两臂 reader state hash 相同（含 buffer） |
| 4 | 参数清点 / 有效输入维度 / z / 梯度流 | PASS：337,025 = 213,376+123,649；464,134 = 340,485+123,649；两臂输入都 128 维（L 后 64 列精确零）；z=556；两臂每个编码器与读出参数都拿到有限非零梯度 |
| 5 | 原子重编号 / 边序 | PASS：L 走 raw→cache 重建，Gx 走张量置换；两臂 `max abs diff ≤ 3e-7`，L 边序为 0 |
| 6 | native readout witness | PASS（见第 3 节） |

**继承性质的如实记录（不是本轮引入的 bug）**：历史 `GineTrunk.encode_edges` 用
`cat([bond_feat, bond_feat])` 生成有向边特征，而消息图边序是"每图 `[u→v 块, v→u 块]`"。
单分子 batch 精确；多分子 batch 时后一半边会取到别的分子的键特征——协议 eval chunk=256 下
**99.47%** 的有向边如此（`checks.json.invariance.edge_feature_alignment`）。这属于历史 Gx
编码器本身，历史 Gx-native 与 GX-COMMON 用完全相同的 collate、batch 顺序与 eval 分块共享它，
所以读出比较不受影响。按协议保留原样、不修复。它的实测影响也已量化
（`analysis/eval_chunk_sensitivity.json`）：GX-COMMON 的 Valid RMSE 随 eval chunk 变化
0.0031（chunk 256 = 0.60842 为本轮协议值；chunk 7 = 0.61157；单分子 = 0.60966），
L-COMMON 完全不变（0.62957）。

## 5. 判定（规则 A：`READOUT_RELEVANT`）

| 条件 | 阈值 | best | final | last20 |
|---|---|---|---|---|
| GX 相对历史 Gx 退步 | ≤ 0.02 | −0.022249（改进） | −0.011669（改进） | −0.013742（改进） |
| L 相对历史 L 改善 | ≥ 0.03 | 0.077313 | 0.078100 | 0.076788 |
| D_common 相对 D_old | ≤ 0.5× | 0.278 | 0.196 | 0.234 |

三条在 best / final / 末 20 epoch 上全部同向成立 → **A**。B 不成立（L-COMMON 只比
GX-COMMON 差 0.0211，低于 0.04 门限）；C 未触发（GX-COMMON 没有退步，反而比历史好 0.0222）。

竞争性（独立报告）：GX-COMMON 的 0.608422 优于历史 stage-1 `Rf` 全部单元（L 0.706885、
G0 0.616077、Gx 0.630671）；L-COMMON 的 0.629572 与历史 Gx-native（0.630671）基本持平，
并显著优于历史 L-native。也就是说，"两个都变好但差距仍在"的情形并未出现：差距本身也缩小
了约 72%。

## 6. 五个问题的直接回答

1. **统一读出是否保留两种原始读出的表达能力？** 是。Gx `DenseHead` 与 LCRC `f`+`rho` 都在
   eval mode 下被精确表达（max rel diff ~5e-7），所需隐藏单元 128 / 130 ≤ 192，无额外 adapter。
2. **独立结构模型获得了多大实际性能收益？** `gain_L = +0.077313`（0.706885 → 0.629572，
   相对 10.9%）。LCRC 从"比 Gx 差 0.076"变成"与历史 Gx 持平"。
3. **强 GNN 的性能是否被保住？** 保住了并且略有提升：`gain_G = +0.022249`
   （0.630671 → 0.608422），final / last20 同向，未触发 C。
4. **两者差距是否明显缩小？** 是：`D_common = 0.021149` vs `D_old = 0.076214`（−72%），
   final 0.0162 vs 0.0827、last20 0.0192 vs 0.0823 同向。但配对 bootstrap 95% CI 跨零
   （[−0.024, +0.069]，P=0.81），单 seed，因此这是**方向明确但不确定性未消除**的结论。
5. **下一代架构应优先修改哪一侧？目前还不能排除什么？** 读出侧是此前的主要约束之一，共同
   读出值得作为下一代独立结构模型的性能设计基础（规则 A 的语义）；剩余的 0.021 差距不足以
   支持"差距仍主要在编码器侧"（B 未成立）。目前**不能排除**：(a) 编码器容量/计算差
   （213k vs 340k 参数、64 vs 128 维有效状态）仍是剩余差距的来源；(b) 单 seed 的运行间变异——
   本轮 GX-COMMON 相对历史也提升了 0.022，说明历史参照并非同轮对照；(c) 收益来自读出**容量**
   （123,649 参数，约为 LCRC 原生读出的 8 倍）而非"统一接口"这一设计本身；(d) 继承的 Gx 边特征
   批组合依赖（~0.003 量级）与 eval 分块的交互；(e) 训练动态——L-COMMON 的 best 出现在 epoch 85，
   之后 Valid 反而变差 0.0258，本轮不改 recipe，故无法判断更长/不同 schedule 下差距如何移动。
   不能进一步宣称某一种具体编码机制已被证明是原因。

## 7. 未做 / 边界

- 未做：多 seed、超参搜索、其他数据集、其他模型、读出分块归因（sum/moment/q-pooling）、
  分组误差分析、结构删除实验、对 Official Test 的任何访问。均按协议不开展。
- 未做历史 Valid 预测的配对分析（历史该单元没有提交曲线/预测，口径无法核对）。
- 未启动下一阶段实验。

## 8. 产物

```
PROTOCOL.md                     冻结协议
configs/experiment.yaml         机器可读常量与决策阈值
code/                           cbr_common/data/models/train/checks/run/analyze
tests/test_cbr_witness.py       两个 witness + 初始化身份（3 passed）
runs.json (analysis/)           rr run id / commit / regime / GPU-h 台账
analysis/prepare.json           冻结文件与行身份、历史参照核对
analysis/checks.json            全部最小正确性检查（含继承的 batch 依赖诊断）
analysis/checks_summary.json    5 项 PASS
analysis/timing.json            计时预检（0.329 GPU-h 外推，recipe 未改）
analysis/main_metrics.csv       四行主表（+Last20）
analysis/prediction_check.json  对齐 Valid 预测 + checkpoint 独立 CPU 复算
analysis/eval_chunk_sensitivity.json  eval chunk 敏感性（继承性质影响量化）
analysis/bootstrap.json         配对 scaffold-cluster bootstrap
analysis/scaffold_check.json    scaffold 簇结构（420 单元素簇，9 个与 Train 重合）
analysis/curves.csv, curves.png 两臂逐 epoch Train/Valid 曲线
analysis/summary.json, decision.json  汇总与判定
results/L_COMMON/, results/GX_COMMON/  best/final checkpoint、对齐 Valid 预测、
                                curve.csv、trajectory.json、run.json
```

---

## ERRATA（由 `common_readout_confirmation_v1` 追加；原始数字与正文不改）

**原始 Gx 的边特征错配不是“对比较无影响”的可接受继承性质。** 第 4 节记录的继承性质
（`GineTrunk.encode_edges` 用 `cat([bond_feat, bond_feat])`，eval chunk=256 下 99.47% 的
有向边取到其它分子的键特征）说明：历史 Gx-native 与本报告中的 GX-COMMON 的预测依赖
batch 组成，**不满足图级 batch isolation**。因此：

1. 不能以“两臂共享同一 collate/同一错误”为由认为读出比较不受影响：该错误只作用于
   Gx 一侧，并且已被证明会明显改变干净参照的性能（见第 4 条）。
2. 本报告的 `GX-COMMON` 数值（best 0.6084224786）以及据此得到的“D_old → D_common 缩小
   72%”**不是干净 GNN 参照下的结论**。按仓库规则，原始数字保留不改；更正结果记录在
   `tracks/structural-sufficiency/common_readout_confirmation_v1/`。
3. 第 4 节末“实测影响约 0.003 量级”只描述 eval 分块敏感性，不能当作该错误对训练与
   预测影响的上界。
4. 更正的 GNN 参照（同一 seed0 初态与训练计划，仅修复 directed-edge→physical-bond 映射）
   best 0.5711874563 / final 0.5898375460 / last20 0.5841787277，比原 GX-COMMON 好
   0.037235 / 0.049255 / 0.052371。正确参照下，L-COMMON（seed0）的 best 差距为
   **0.058384**，而非本报告的 0.021149。
5. 本报告的 L 侧数值、统一读出定义、训练配方、数据身份与历史 L 参照不受该错误影响；
   L-COMMON seed0 结果按协议原样复用，不重训。

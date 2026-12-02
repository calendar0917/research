# PROTOCOL — structural-encoder-bottleneck-v0

冻结于正式训练之前（同一 commit 包含本文件、`configs/experiment.yaml`、代码与
`analysis/checks.json`）。机器可读常量见 `configs/experiment.yaml`；历史参照的实际产物
核对记录见 `analysis/checks.json.inherited`。

## 0. 研究问题与两阶段结构

共同读出的收益已跨两个 seed 复现（`common_readout_confirmation_v1`：
`READOUT_GAIN_REPLICATED`）。在正确 GNN 参照下，独立结构模型仍落后
（`GX-COMMON-FIXED-s0` best 0.571187 vs `L-COMMON-s0` best 0.629572，差 0.058384）。
本轮只回答：

1. **Stage A — 容量**：把 LCRC 编码器容量补齐到与正确 GNN 近似相等（464,153 vs 464,134
   参数），剩余差距能被消除多少？
2. **Stage B — 计算范围（条件触发）**：若容量不能解释差距，把正确 GNN 的可学习传播范围
   限制到每个根原子的 radius-2 诱导 ego 图后，差距是否仍然存在？

不设计新架构，不做架构搜索，不补 seed，不加 radius-3，不改训练配方。Stage B 只作科学
诊断参照，不作为最终独立结构模型。

## 1. 冻结参照（先核对实际产物，再使用）

只读继承：

* `common_readout_confirmation_v1`：隔离缓存、seed0 初态、共同读出、修复后的边装配、
  `Rf` 训练循环与判定记录；
* `common_readout_bottleneck_localization_v0`：`L-COMMON-s0` 结果与历史表；
* `lcrc_readout_context_pilot_small_v1`：`cr_models.LocalTrunk` / C1 构造；
* `gnn_route_clarification_8h_v1`：`gr_models.GineTrunk`、`Rf` 常量。

历史正确参照（**从实际提交产物重新推导**，不直接信任任务转录）：

| 单元 | best | final | last20 | 来源 |
|---|---|---|---|---|
| L-COMMON-s0 | 0.6295718323116319 | 0.6553327184614035 | 0.6557871707363987 | `common_readout_bottleneck_localization_v0/results/L_COMMON` |
| GX-COMMON-FIXED-s0 | 0.5711874563427662 | 0.5898375459940420 | 0.5841787276946000 | `common_readout_confirmation_v1/results/GX_COMMON_FIXED_s0` |

核对方式（`analysis/checks.json.inherited`）：逐 epoch 曲线重算 best/final/last20；用
`best_predictions.npz` 的对齐 Valid 预测重算 best RMSE；与
`common_readout_confirmation_v1/analysis/main_metrics.csv` 逐字段比对；记录每个产物的
sha256。任务转录值与此一致。错误 Gx 的性能不作为晋级标准，也不进入本轮比较。

## 2. 数据、训练、预算

* MolLipo 完整 Official Train 3360 / Valid 420。训练进程只读
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  （sha256 `f737da46…`），不打开公共原始缓存，不构造/读取/评价 Official Test。
* seed0：初始化、batch order、训练随机流都由 seed0 驱动；batch order 必须复现历史
  `85582e73…`。
* `Rf` recipe：360 epoch，batch 128（27 step/epoch，9720 step），eval batch 256，每 epoch
  全量 Train/Valid 评价；标准化目标 MSE；AdamW peak 1e-3 / min 1e-5，wd 1e-5，betas
  (0.9, 0.999)，eps 1e-8；5 epoch 线性 warmup 后逐 step cosine；clip 5；严格最低 Valid
  raw RMSE 选 best（平局取更早 epoch），同时保存 final checkpoint。
* 预算：GPU 总目标 0.45 A100·h，硬上限 0.65 A100·h；GPU 阶段墙钟硬上限 30 分钟。
* 计时预检：两个单元各跑 **3 个截断 epoch**（只看长度，不修改 recipe / 数据 / horizon），
  用 epoch 时间中位数外推 360 epoch。若外推超硬上限或墙钟上限 → 报告 `COMPUTE_BLOCKED`，
  不缩减数据、不缩短训练 horizon。Stage B 虽为条件触发，其预算可行性在预检中一并确认，
  以免 Stage A 结束后才发现不可行。

## 3. Stage A — L-WIDE

基于 L-COMMON，唯一架构变化：

```
LocalMLP   433 -> 192 -> 64      =>   433 -> 396 -> 128
输出 LayerNorm   64              =>   128
共同读出输入   64 维 + 64 个精确零  =>  真实 128 维状态（不补零）
```

保持全部原有局部输入（433 列）、atom encoder、bond encoder、S1/S2 统计、特征计算、
LayerNorm 语义、dropout（0.10）、共同读出定义与训练机制不变。

参数算术（代码断言）：

* atom encoder 51→128→96：19,040
* bond encoder 301→160→96：63,776
* S1/S2 嵌入与 joint_proj、close_emb、path_gate：3,806
* LocalMLP 433→396→128：222,680
* LayerNorm(128)：256
* encoder 合计 **340,504**；reader **123,649**；total **464,153**
* 正确 GX-COMMON-FIXED：encoder 340,485 + reader 123,649 = **464,134**（差 19，0.004%）

初始化：

* 所有形状不变的编码器参数从历史 C1 seed0 状态**逐位复制**（21 个张量，检查逐位相等）；
* 扩大后的 MLP（4 个张量）与 128 维 LayerNorm（2 个常量张量）由**独立的确定性 seed0
  随机流**构造（同 `nn.Linear` / `nn.LayerNorm` 默认分布；该流只构造这 6 个张量，
  与历史构造无关）；
* reader 初态与历史 seed0 逐位一致；不加载任何监督训练后的权重；
* 冻结哈希：encoder `b2584f5b…`、widened modules `bb75ae89…`、full `14058bf0…`、
  reader `2d15bc42…`。

**归因边界**：本实验同时增加编码器容量并激活原先补零导致的 64 列读出权重，不能宣称
“只改变了编码器参数量”。

### Stage A 决策

与 `GX-COMMON-FIXED-s0` 比较，三条全部成立（阈值 0.020）则
`CAPACITY_ROUTE_PROMISING`，停止本轮，不运行 Stage B：

* `best(L-WIDE) ≤ best(GX-FIXED) + 0.020`；
* `final(L-WIDE) ≤ final(GX-FIXED) + 0.020`；
* `last20(L-WIDE) ≤ last20(GX-FIXED) + 0.020`。

否则，在全部正确性检查通过的前提下进入 Stage B。另行单独报告 L-WIDE 相对 L-COMMON 的
绝对收益；中等程度的改善不判为“无效”。

## 4. Stage B — GX-EGO2（仅条件触发）

对每个真实根原子 `v`：

* 构造**完整诱导 radius-2 ego 图**：所有与 `v` 图距离 ≤ 2 的原子，以及两端都在该原子集内
  的**全部真实物理键**；
* 在独立 ego 内执行原 5 层 GINE（参数、各层 MLP、eps、BN、残差、dropout、读出、初始化
  全部保留）；
* 只取根原子的最终状态进入原 `CommonReader`（每个原图原子一行，顺序与原图一致）；
* 所有原始原子/键描述符保留并直接复用；不重新计算截断图描述符；
* 显式 directed-edge → physical-bond 映射；禁止继承错误的 `cat([bond_feat, bond_feat])`
  装配；ego 内每条有向边都必须对应真实物理键、正确端点与方向、完整原始 13 维键属性。

### BN 的训练统计控制

不能对全部重复 ego 节点做普通 BatchNorm（会改变样本权重）。本轮的固定实现：

* 每层 BN 的 batch mean / biased variance 与 running statistics 更新**只由每个原图原子
  对应的唯一根状态计算**（每 batch 的样本集 = 该 batch 的全部原图原子，与全图模型相同）；
* ego 中非根复制状态使用相同 batch 统计量与相同可训练 BN affine 参数归一化；
* 训练时 mean/variance 参与正常梯度；eval 使用原 running statistics，不依赖同 batch 的
  其他分子；
* 该项实现用自定义 `root_batch_norm`，检查中与 `F.batch_norm` 的 train/eval 数值、
  running buffers 与梯度逐一对照。

### dropout

每层 mask 按**原始物理原子**生成（每 batch `(n_atoms, 128)`，inverted dropout），同一物理
原子在不同 ego 内的复制共享该层 mask；概率 0.10 不变。自由选择时与全图模型的“每行一个
mask”在原子层面一致；正对照中向全图模型注入同一显式 mask。

### 必要正对照（训练前，全部 PASS 才允许训练）

1. ego 扩大到完整分子时（`radius=None`），冻结权重的 eval 根状态与预测**恢复原
   GX-FIXED**（全部 420 Valid）；
2. 相同权重、相同显式 dropout mask 下，R2 ego 与完整图**前两层**根状态等价（正常数值
   精度），BN 根统计一致；
3. R2 之外的输入原子特征或键特征改变（保持 ego 内原始输入不变）不影响该根的 eval
   编码结果；
4. 全部边映射、根映射、重编号与 eval batch isolation（chunk 256/7/1、反序、子集）正确；
5. 参数量与 GX-FIXED 完全相同（464,134）。

正对照失败则停止，不以其他 GNN 变体替代。

## 5. 分析

报告：best、final、last20、Train RMSE@best、完整训练曲线、GPU 成本；对 L-WIDE、GX-EGO2
与现有单元的对齐 Valid 预测做配对 scaffold-cluster bootstrap（2000 次，seed 1703；只反映
数据重采样不确定性，不是 seed 变异）。

主要回答：

* **A. 容量补齐消除了多少性能缺口？**
  `gap_common = L-COMMON − GX-FIXED`，`gap_wide = L-WIDE − GX-FIXED`（best/final/last20），
  以及 L-WIDE 相对 L-COMMON 的绝对收益。
* **B. 限制传播范围后损失了多少性能？**（若执行）
  `GX-EGO2 − GX-FIXED`（正 = 退步），best/final/last20。
* **C. 在相同共同读出、近似容量下，独立结构模型与局部 GNN 还差多少？**
  `L-WIDE − GX-EGO2`（正 = L-WIDE 更差）。

判读（研发决策尺度，不是统计等价检验）：

* L-WIDE 接近 GX-FIXED（Stage A 三条阈值）→ 优先发展现有结构架构，暂不购买更复杂的
  编码机制；停止。
* GX-EGO2 相对 GX-FIXED：best 退步 ≤ 0.015、final/last20 退步 ≤ 0.020，且仍明显优于
  L-WIDE（best 至少好 0.020，研发尺度）→ 优先研究局部结构内部的**学习函数**。
* GX-EGO2 出现**持续的 ≥ 0.030 退步**（best/final/last20 同向）→ 局部范围限制可能是重要
  因素，需要重新考虑直接结构计算的**覆盖范围**。
* 其他 → `MIXED_OR_UNRESOLVED`。

边界：不能因为局部 GNN 表现较差就证明长程信息不可替代；也不能因为 L-WIDE 没有改善就
排除所有容量解释。

## 6. 正确性检查（训练前必须全部 PASS）

`python code/seb_run.py checks` → `analysis/checks.json`、`analysis/checks_summary.json`：

1. **inherited**：隔离缓存 sha256 / split 大小 / 无 Test 键；历史产物重算与主表比对；
2. **init**：L-WIDE 的 21 个继承张量逐位一致、6 个扩大张量来自独立 seed0 流且可复现、
   reader 逐位一致、参数量 340,504/123,649/464,153；GX-EGO2 初态 == 正确 GNN seed0
   （encoder `c95e551d…`、reader `2d15bc42…`、full `75fec2bc…`），参数名集合与总数相同；
   两单元全参数梯度有限非零；seed0 batch order `85582e73…`；
3. **ego_mapping**：全部 3780 个分子与独立 scipy 参考逐分子比对（球、诱导键、方向、根
   映射、节点顺序）；真实 batch 上验证根行、边端点↔物理键、每 ego 内每键恰好出现两次、
   每个原子至少出现在自己的 ego 中；
4. **controls**：第 4 节五个正对照；
5. **plan**：360/128/256/27/9720/135、LR/wd/clip 与 `Rf` 一致。

训练启动时再次断言隔离缓存 SHA 与两个单元的初态哈希。训练后 `checkpoints` 复核 best/final
checkpoint 的对齐 Valid 预测、独立 CPU replay、RMSE 一致性与 chunk 隔离。

## 7. 预算、停止与交付

只有两个单元（Stage B 条件触发）。不补 seed，不加 radius-3，不改配方，不做新架构。预检
超预算即 `COMPUTE_BLOCKED`。交付：`REPORT.md`、`PROTOCOL.md`、代码、配置、检查、
主指标表、训练曲线、checkpoint、对齐 Valid 预测、实际成本与最终 commit SHA。

最终必须明确回答：下一步应优先改变结构模型的**容量**、**内部学习函数**，还是**计算范围**。
本轮到此停止。

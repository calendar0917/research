# REPORT — structural-encoder-bottleneck-v0

- Round：`tracks/structural-sufficiency/structural_encoder_bottleneck_v0/`
- 协议：`PROTOCOL.md`（训练前冻结；机器常量 `configs/experiment.yaml`）
- 协议/代码/训练前检查 commit：`11389896`（`seb-v0: frozen protocol, L-WIDE and GX-EGO2, pre-training checks`）
- 正式训练 commit：`5d29d1bb90ae`（与 `11389896` 的训练代码完全相同；两 commit 之间只改了
  **计时报告辅助函数**的一处字段名）。远端工作树在训练时唯一未跟踪项是本轮自己写出的
  `analysis/timing_*` 与 `results/`，没有任何被修改的跟踪文件（`git status --porcelain`
  只有 `??`）。
- rr runs：`seb-v0-timing-20261202-144025-07ad0fd0`（预检）、
  `seb-v0-l-wide-20261202-144355-ac1e27f8`（Stage A）、
  `seb-v0-gx-ego2-20261202-145423-f8a2e097`（Stage B）
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB ×2（所有运行使用 GPU 0），driver
  550.163.01，torch 2.5.1+cu124，process backend
- 数据：MolLipo 完整 Official Train 3360 / Valid 420；训练进程只读上一轮物理隔离缓存
  `mollipo_train_valid_v1.npz`（sha256 `f737da46…`）。Official Test 从未构造、读取或评价
  （所有记录 `test_accessed=false`）
- 判定：**`MIXED_OR_UNRESOLVED`**（按冻结判据）
- 实际 GPU 成本：正式单元 **0.3514 A100·h**（L-WIDE 0.1357 + GX-EGO2 0.2157；目标 0.45、
  硬上限 0.65）；含预检与一次报告 bug 失败启动的总上界 **0.3672 A100·h**。正式 GPU 阶段
  墙钟 **23.8 分钟**（硬上限 30）；含完成的计时预检 **27.3 分钟**。

**一句话结论：** 把 LCRC 编码器补齐到与正确 GNN 近似相等（464,153 vs 464,134 参数）**没有
缩小差距**：L-WIDE 的 Valid 反而比 L-COMMON 更差（best 0.67045，+0.04088），与正确 GNN
的差距由 0.05838 扩大到 0.09926，因此容量不是当前的主要约束。把同一正确 GNN 的可学习传播
范围限制到每个根原子的 radius-2 ego 后，只损失 best **+0.01681** / final **+0.01594** /
last20 **+0.01914**，且在相同共同读出、近似容量下仍比 L-WIDE 好 **0.08245**（best）。正式
决策按冻结规则落在 `MIXED_OR_UNRESOLVED`（best 退步 0.01681 比“优先内部学习函数”的 0.015
阈值高 0.0018）；但证据排序明确指向**局部结构内部的学习函数**，而不是容量或计算范围。

---

## 1. 六行主表

| Model | Seed | Encoder params | Reader params | Best Valid RMSE | Best epoch | Final Valid RMSE | Last20 Valid RMSE | Train RMSE@best | GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| L-native-s0（历史） | 0 | 213,376 | 15,298 | 0.7068848410 | 124 | 0.7334328805 | 0.7325749630 | 0.2390721087 | — |
| Gx-native-s0（历史） | 0 | 340,485 | 38,529 | 0.6306711243 | 128 | 0.6507610446 | 0.6502918410 | 0.2663507194 | — |
| L-COMMON-s0（复用） | 0 | 213,376 | 123,649 | 0.6295718323 | 85 | 0.6553327185 | 0.6557871707 | 0.2607135985 | 0.1337 |
| **GX-COMMON-FIXED-s0（复用）** | 0 | 340,485 | 123,649 | **0.5711874563** | 252 | 0.5898375460 | 0.5841787277 | 0.1405433396 | 0.1387 |
| **L-WIDE-s0（Stage A）** | 0 | **340,504** | 123,649 | **0.6704486129** | 127 | 0.6918471691 | 0.6916416277 | 0.2167878723 | 0.1357 |
| **GX-EGO2-s0（Stage B，条件触发）** | 0 | 340,485 | 123,649 | **0.5880013408** | 147 | 0.6057809881 | 0.6033203543 | 0.2435665902 | 0.2157 |

机器可读：`analysis/main_metrics.csv` / `.json`；曲线：`analysis/curves.csv`、`curves.png`。
L-WIDE 的 encoder/reader/total = 340,504 / 123,649 / **464,153**；GX-EGO2 =
340,485 / 123,649 / **464,134**（差 19，0.004%）。

## 2. 三个问题的直接回答

**A. 容量补齐消除了多少性能缺口？——没有消除，反而扩大了。**

```
gap_before = L-COMMON-s0 - GX-FIXED-s0     best +0.058384  final +0.065495  last20 +0.071608
gap_after  = L-WIDE-s0   - GX-FIXED-s0     best +0.099261  final +0.102010  last20 +0.107463
absolute_reduction (正 = 缩小)             best -0.040877  final -0.036514  last20 -0.035854
fraction_of_gap_closed                     best -0.700     final -0.558     last20 -0.501
```

L-WIDE 相对 L-COMMON 的绝对变化（正 = 更差）：best **+0.040877**、final **+0.036514**、
last20 **+0.035854**。训练集上 L-WIDE 在 best epoch 拟合得更好（Train RMSE 0.2168 vs
L-COMMON 0.2607），但 Valid 更差；这是“更多容量被用于拟合”而非“容量不足”的模式。注意本轮
同时扩大了编码器并激活了原先补零的 64 列读出权重，不能把结果单独归因于编码器参数量；但
无论机制如何，**这条容量路线没有产生竞争性模型**。

**B. 限制传播范围后损失了多少性能？——很少。**

```
GX-EGO2-s0 - GX-FIXED-s0     best +0.016814   final +0.015943   last20 +0.019142
```

半径 2 的截断只损失约 0.016–0.019，且没有出现“持续 ≥0.03 的退步”。配对 bootstrap（逐分子，
Bemis-Murcko scaffold 在 Valid 上恰为 420 个单元素簇）best 差 +0.016814
[−0.023994, +0.054887]、P(Δ>0)=0.807；final +0.015943 [−0.017949, +0.047944]、
P(Δ>0)=0.834。也就是说，这个损失与“没有损失”在数据重采样尺度上并不能分开；它明显小于
L-WIDE 与正确 GNN 的 0.099 差距。

**C. 相同共同读出、近似容量下，独立结构模型与局部 GNN 还差多少？——0.082 左右。**

```
L-WIDE-s0 - GX-EGO2-s0     best +0.082447   final +0.086066   last20 +0.088321
```

配对 bootstrap best +0.082447 [+0.018948, +0.154277]、P(Δ>0)=0.995；final +0.086066
[+0.027521, +0.147619]、P(Δ>0)=0.997。**GX-EGO2 的计算范围严格更小（radius-2）、参数几乎
相同、读出完全相同、初始化同为 seed0，却仍然大幅领先 L-WIDE。** 这把差距从“容量/传播
范围”推向了“局部结构内部如何学习”。

## 3. 主要比较与配对 bootstrap

配对 scaffold-cluster bootstrap：对齐 Valid 420 行，2000 次重采样，seed 1703；Bemis-Murcko
scaffold 在 Valid 上恰好 420 个单元素簇（`analysis/scaffold_check.json`），因此退化为逐分子
配对。**它只反映数据重采样不确定性，不是 seed 变异**（本轮只有 seed0）。

| 比较 | 量 | 点估计 | 95% CI | P(Δ>0) |
|---|---|---|---|---|
| L-WIDE − GX-FIXED | best | +0.099261 | [+0.049030, +0.148891] | 1.000 |
| L-WIDE − GX-FIXED | final | +0.102010 | [+0.048668, +0.155727] | 1.000 |
| L-WIDE − L-COMMON | best | +0.040877 | [−0.012197, +0.096889] | 0.932 |
| L-WIDE − L-COMMON | final | +0.036514 | [−0.009846, +0.082725] | 0.931 |
| L-COMMON − GX-FIXED（参考） | best | +0.058384 | [+0.009176, +0.108707] | 0.992 |
| L-COMMON − GX-FIXED（参考） | final | +0.065495 | [+0.017840, +0.113044] | 0.997 |
| GX-EGO2 − GX-FIXED | best | +0.016814 | [−0.023994, +0.054887] | 0.807 |
| GX-EGO2 − GX-FIXED | final | +0.015943 | [−0.017949, +0.047944] | 0.834 |
| GX-EGO2 − L-WIDE | best | −0.082447 | [−0.154277, −0.018948] | 0.005 |
| GX-EGO2 − L-WIDE | final | −0.086066 | [−0.147619, −0.027521] | 0.003 |

`last20` 没有逐分子预测产物，只报告曲线均值；所有 `last20` 数字由 `curve.csv` 重算。
L-WIDE 相对 L-COMMON 的退步点估计为 +0.036–0.041，但 CI 跨零（P≈0.93），因此只能报告
“点估计更差”，不能声称统计上分离。

## 4. 训练动态（完整曲线见 `analysis/curves.png`）

| 单元 | best epoch | Train RMSE@best | Final Train RMSE | Final Valid RMSE | Last20 Valid RMSE |
|---|---|---|---|---|---|
| L-COMMON-s0 | 85 | 0.2607 | 0.0939 | 0.6553 | 0.6558 |
| GX-FIXED-s0 | 252 | 0.1405 | 0.1216 | 0.5898 | 0.5842 |
| L-WIDE-s0 | 127 | 0.2168 | 0.1055 | 0.6918 | 0.6916 |
| GX-EGO2-s0 | 147 | 0.2436 | 0.1277 | 0.6058 | 0.6033 |

L-WIDE 的 Valid 曲线在中后段一直高于 L-COMMON（约 0.69 vs 0.655），而 Train 曲线不差于
L-COMMON；GX-EGO2 的 Valid 曲线稳定地介于 GX-FIXED 与 L-WIDE 之间，最终与 GX-FIXED 的
距离明显小于与 L-WIDE 的距离。

## 5. 正确性检查

**训练前**（`analysis/checks.json`、`checks_summary.json`；5/5 组 PASS，20.3 s）。说明：该
文件在训练后以**同一冻结代码**重跑过一次，只为修正 control 1 里一个“把标准化预测当原始
预测算 RMSE”的**报告单位** bug；五个正对照的通过/失败结论与所有模型构造均未改变（重跑时
`git` 字段记录的是当时的 HEAD）。训练前首次运行的结论与这里完全一致，原始记录保留在
`analysis/timing_*` 与 rr 日志中。

**inherited（先核对实际产物）**
- 隔离缓存 sha256 `f737da46…`、Train/Valid 3360/420、无任何 Test-like 键；spec hash、
  norm fingerprint、Train-only scaler 与冻结值一致。
- 从实际提交的逐 epoch 曲线与 `best_predictions.npz` 重算四个历史数字，与任务转录及
  `common_readout_confirmation_v1/analysis/main_metrics.csv` 逐字段一致；记录每件产物 sha256。
  `L-COMMON-s0` 0.6295718323 / 0.6553327185 / 0.6557871707；
  `GX-COMMON-FIXED-s0` 0.5711874563 / 0.5898375460 / 0.5841787277。

**init / 参数算术**
- L-WIDE：21 个形状不变的编码器张量与历史 C1 seed0 **逐位相同**；6 个扩大张量
  （MLP 4 + LN 2）来自独立确定性 seed0 流且可复现；reader 与历史 seed0 逐位相同。
  encoder `b2584f5b…`、widened `bb75ae89…`、full `14058bf0…`、reader `2d15bc42…`。
  参数量 340,504 / 123,649 / 464,153，与公式和配置一致。
- GX-EGO2：encoder `c95e551d…`、reader `2d15bc42…`、full `75fec2bc…`，与
  `GX-COMMON-FIXED-s0` 初态完全相同；参数名集合与总数 464,134 完全相同。
- 两单元全参数梯度有限且非零；seed0 batch order `85582e73…` 复现。

**ego_mapping（独立 scipy 参考，全部 3780 个分子）**
- Train：3,360 分子 / 90,514 原子 / 90,514 egos / 563,826 ego 节点 / 968,846 有向边，
  平均球 6.229、最大 13；Valid：420 / 11,467 / 11,467 / 71,955 / 124,568，平均 6.275、
  最大 12。ego 节点/原子 = **6.234×**。
- 球、诱导物理键、方向、根映射、节点顺序与独立实现逐分子一致（0 mismatch）；LCRC
  `bond_index` 与官方 `(bond_u,bond_v)` 0 mismatch。
- 30 个真实 batch（27 个 Train batch、2 个 Valid eval chunk、1 个 7 原子+115 原子极端
  batch）：根行恰为每原子一行且按原子序、每条有向边的端点与物理键一致、每个 ego 内每条
  诱导键恰好出现两次、每个原子至少出现在自己的 ego 中。全部 PASS。

**controls（五个正对照，全部 PASS）**
1. 完整分子 ego（全部 420 Valid，冻结 seed0 权重，eval）：最大根状态差 **0.0**、最大预测差
   **0.0**、Valid RMSE 完全相同。
2. R2 ego vs 完整图前两层（128 Train 分子）：eval 根状态最大差 **0.0**；相同显式 dropout
   mask、train-mode BN 根统计下根状态最大差 **0.0**、BN running buffers 最大差 **0.0**。
3. 16 个分子、128 个原子特征扰动 + 128 个 ego 外键特征扰动：所有根状态改变 **0.0**，且至少
   一个其他根的状态确实改变（证明扰动有效）。
4. eval batch isolation（全部 420 Valid）：chunk 256/7/1、反序、子集相对 chunk 256 的最大
   绝对差 ≤ **1.2e-6**（容差 1e-5）；映射正确性见 ego_mapping。
5. 参数量 464,134，与 GX-FIXED 完全相同（参数张量逐项相同）。

**训练后**（`analysis/checks_post.json`，PASS）：两个 checkpoint 的对齐 Valid 预测、独立
CPU replay（最大 pred_std 差 9.2e-7 / 8.9e-7，RMSE 差 1.4e-8 / 1.5e-8）、chunk 1/7 隔离
（≤6.0e-7）、best epoch/RMSE 一致性全部通过。`analysis/prediction_check.json` PASS。

## 6. 判定与最终回答

冻结判据（`PROTOCOL.md` §3–4）：

| 条件 | 阈值 | 实测 | 结果 |
|---|---|---|---|
| Stage A：best ≤ GX-FIXED + 0.020 | ≤0.591187 | 0.670449 | FAIL |
| Stage A：final ≤ GX-FIXED + 0.020 | ≤0.609838 | 0.691847 | FAIL |
| Stage A：last20 ≤ GX-FIXED + 0.020 | ≤0.604179 | 0.691642 | FAIL |
| → Stage B 触发 | — | 是 | 已执行 |
| Stage B：best 退步 ≤ 0.015 | ≤0.015 | **0.016814** | FAIL（差 0.0018） |
| Stage B：final 退步 ≤ 0.020 | ≤0.020 | 0.015943 | PASS |
| Stage B：last20 退步 ≤ 0.020 | ≤0.020 | 0.019142 | PASS |
| Stage B：best 优于 L-WIDE ≥ 0.020 | ≥0.020 | 0.082447 | PASS |
| Stage B：持续 ≥0.03 退步 | — | 0.0168/0.0159/0.0191 | 不成立 |

→ 按冻结规则：**`MIXED_OR_UNRESOLVED`**。不把“内部学习函数”晋级；也不把差距归因于
计算范围（radius-2 只损失约 0.016–0.019，远低于 0.03），更不能归因于容量（补容量后更差）。

**最终回答（按证据排序，明确）：** 下一步应优先改变**局部结构内部的学习函数**，而不是
容量或计算范围。理由：

* 容量：加宽到与正确 GNN 近似同参数量后，Valid 点估计反而差 0.041（差距从 0.058 扩到
  0.099），Train 拟合更好而 Valid 更差——不是容量不足的迹象；
* 计算范围：同一正确 GNN 限制到 radius-2 只损失 0.0168/0.0159/0.0191，仍远优于 L-WIDE；
  不存在 0.03 量级的覆盖范围损失；
* 内部学习函数：在读出相同、参数近似相同、容量更大的条件下，L-WIDE 比 *计算范围更小* 的
  GX-EGO2 还差 0.082（best），说明独立结构模型缺的是“如何在局部结构内学习”，不是宽度或
  传播距离。

这个优先级是**证据排序**，不是晋级：冻结的单 seed 判据要求 best 退步 ≤0.015，实际 0.016814
超出 0.0018，因此正式结论保持 `MIXED_OR_UNRESOLVED`。bootstrap 只反映数据重采样，不能把
0.0018 的越界解释为等价或显著。

## 7. 边界与归因强度

- 单 seed（seed0），没有 seed 变异估计；bootstrap 的 CI 只覆盖 Valid 行重采样。
- L-WIDE 同时扩大编码器并激活原先被补零的读出列；不能声称“只改变编码器参数量”。它的
  Valid 退步点估计 +0.041，但 CI 跨零（P≈0.93），因此只报告点估计方向与“未产生竞争性
  模型”这一明确结论。
- GX-EGO2 只改变可学习传播范围，参数/层/BN/dropout/读出/初始化全部保留；它是**科学诊断
  参照**，不是最终独立结构模型，且只在 radius-2 上评估，没有 radius-3。
- 每层 BN 的 batch 统计只由唯一根状态计算，这与普通全图 BatchNorm 的样本集相同（一个原子
  一次），但层 3–5 的根状态因截断而与全图不同；正对照只覆盖前两层的精确等价。
- 不补 seed、不改配方、不加 radius-3、不做架构搜索。`MIXED_OR_UNRESOLVED` 不是统计等价
  检验；不能因为局部 GNN 表现接近就证明长程信息不可替代，也不能因为 L-WIDE 没有改善就
  排除所有容量解释（例如不同初始化/归一化位置/优化路径下的容量使用方式）。

## 8. 产物与成本

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml
code/seb_common.py  seb_data.py  seb_models.py  seb_ego.py
     seb_train.py   seb_checks.py  seb_run.py  seb_analyze.py
tests/test_seb_ego.py                         8 passed（无数据依赖）
analysis/prepare.json                         继承输入与初态身份记录
analysis/checks.json, checks_summary.json     训练前 5/5 PASS
analysis/checks_post.json                     训练后 checkpoint 复核 PASS
analysis/timing.json, timing_L-WIDE-s0/, timing_GX-EGO2-s0/
analysis/main_metrics.csv / .json             六行主表
analysis/prediction_check.json                对齐 Valid 预测 + checkpoint 独立复算
analysis/bootstrap.json                       配对 scaffold bootstrap
analysis/scaffold_check.json                  Valid 420 个单元素 scaffold 簇
analysis/curves.csv, curves.png               四条曲线
analysis/decision.json, summary.json          判定与汇总
analysis/runs.json                            rr 台账、regime、成本、墙钟
results/L_WIDE_s0/, GX_EGO2_s0/
    checkpoint_best_val.pt, checkpoint_final.pt,
    best_predictions.npz, final_predictions.npz, curve.csv, trajectory.json, run.json
```

成本：L-WIDE 0.135669 + GX-EGO2 0.215741 = **0.351410 A100·h**（目标 0.45、硬上限 0.65）；
含完成的计时预检（30 s）与一次报告 bug 失败启动（27 s，上界）合计 ≤**0.3672 A100·h**。
正式 GPU 阶段墙钟 14:43:57 → 15:07:43 = **23.8 分钟**（硬上限 30）；含完成的计时预检为
**27.3 分钟**。预检外推 0.2997 A100·h / 18.0 分钟，与实测同一量级。

交付 commit 为本轮 HEAD（提交哈希无法在文件内自引用；见最终答复）。

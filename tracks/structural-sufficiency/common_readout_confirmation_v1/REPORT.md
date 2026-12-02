# REPORT — common-readout-confirmation-v1

- Round：`tracks/structural-sufficiency/common_readout_confirmation_v1/`
- 协议：`PROTOCOL.md`（训练前冻结）；机器常量 `configs/experiment.yaml`
- 正式训练 commit：`d59fe6ab2a0a`（同时冻结隔离输入缓存、协议与训练前检查）
- rr runs：`crc-v1-l-native-20261202-132040-add68c40`（`res-gpu0`）、
  `crc-v1-l-common2-20261202-132225-e4465ecc`（`res-gpu1`）、
  `crc-v1-gx-fixed-20261202-133251-672293f7`（`res-gpu0`）
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB ×2，driver 550.163.01，
  torch 2.5.1+cu124，process backend
- 数据：`ogbg-mollipo` Official Train 3360 / Official Valid 420（完整），
  训练进程只读物理隔离的 Train/Valid 缓存（`data/mollipo_train_valid_v1.npz`，
  sha256 `f737da46…`）。Official Test 从未构造、读取或评价（所有记录 `test_accessed=false`）
- 判定：**`READOUT_GAIN_REPLICATED`**（seed1 三条阈值全部满足）
- 实际 GPU 成本：**0.4128 A100·h**（目标 0.50、硬上限 0.70）；GPU 阶段墙钟
  **20.87 分钟**（硬截止 25 分钟）

**一句话结论：** seed1 上 LCRC 共同读出相对原生读出的收益为 best **+0.103296**、
final **+0.082388**、last20 **+0.081660**（seed0 为 +0.077313 / +0.078100 / +0.076788），
方向与量级都复现。修复边特征映射后的正确 GNN 达到 best **0.571187** / final 0.589838 /
last20 0.584179，比错误版 GX-COMMON 好 0.0372 / 0.0493 / 0.0524——错误不是“无影响”。
在此干净参照下，独立结构模型（L-COMMON seed0，同 init/计划）仍落后 **0.058384**（best），
属于“超过 0.04 的明显性能缺口”，下一轮需要针对性设计。

---

## 1. 七行主表

| Model | Seed | Encoder params | Reader params | Best Valid RMSE | Best epoch | Final Valid RMSE | Last20 Valid RMSE | Train RMSE@best | GPU-h |
|---|---|---|---|---|---|---|---|---|---|
| L-native-s0（历史） | 0 | 213,376 | 15,298 | 0.7068848410 | 124 | 0.7334328805 | 0.7325749630 | 0.2390721087 | 0.1574 |
| Gx-native-s0（历史） | 0 | 340,485 | 38,529 | 0.6306711243 | 128 | 0.6507610446 | 0.6502918410 | 0.2663507194 | 0.1445 |
| L-COMMON-s0（复用） | 0 | 213,376 | 123,649 | 0.6295718323 | 85 | 0.6553327185 | 0.6557871707 | 0.2607135985 | 0.1337 |
| GX-COMMON-s0（错误，已被取代） | 0 | 340,485 | 123,649 | 0.6084224786 | 156 | 0.6390926778 | 0.6365494333 | 0.2426754651 | 0.1574 |
| **L-native-s1** | 1 | 213,376 | 15,298 | **0.7180457465** | 79 | 0.7298846605 | 0.7304095234 | 0.3226948326 | 0.1347 |
| **L-COMMON-s1** | 1 | 213,376 | 123,649 | **0.6147501060** | 143 | 0.6474962317 | 0.6487490861 | 0.1880108638 | 0.1394 |
| **GX-COMMON-FIXED-s0** | 0 | 340,485 | 123,649 | **0.5711874563** | 252 | 0.5898375460 | 0.5841787277 | 0.1405433396 | 0.1387 |

机器可读：`analysis/main_metrics.csv` / `.json`。曲线：`analysis/curves.csv`、`curves.png`。

## 2. 四个问题的直接回答

1. **LCRC 的正面性能结果是否复现？** 是。seed1 的读出收益 best +0.103296、final +0.082388、
   last20 +0.081660，全部超过 0.03 / 0.02 / 0.02 阈值；seed0 为 +0.077313 / +0.078100 /
   +0.076788。两个 seed 的 best 收益都在 0.077–0.103，方向一致、量级同阶（2 个 seed 只是
   两个点估计，不构成区间估计）。
2. **Gx 的错误是否真正修复？** 是。`cat([bond_feat, bond_feat])` 被替换为显式的
   directed-edge → physical-bond 索引 gather，参数/层数/归一化/dropout/读出/初始化均未变。
   全部 3780 个许可分子的 222,292 条有向边逐条验证：真实物理键、完整 13 维键属性、
   端点同分子、方向正确；34 个 batch 组合与合成“零键分子”混合 batch 全部通过；训练后
   checkpoint 的 eval 预测在 chunk 256/7/1、batch 反序与子集下最大相对差 ~1e-6。
   同一初态下旧装配的同一测试最大差 0.56（不满足隔离）。
3. **正确 GNN 的性能是多少？** `GX-COMMON-FIXED-s0`：best **0.571187**、final **0.589838**、
   last20 **0.584179**（seed0 初态与训练计划与上一轮 `GX-COMMON` 逐位相同，只修复边特征）。
   相对错误版 `GX-COMMON-s0` 改善：best **0.037235**、final **0.049255**、last20 **0.052371**。
4. **独立结构模型目前处于什么水平？** L-COMMON（最好 one = seed1）best 0.614750，明显优于
   两个 L-native（0.7180 / 0.7069）与历史错误版 Gx-native（0.6307）；但与正确 GNN 参照
   （0.571187）仍有 **0.058384**（seed0 匹配比较）的 best 差距，final 0.065495、last20 0.071608，
   超过 0.04 的“明显缺口”门限。seed1 的参考差距为 0.043563（不同 seed 的 L-COMMON 对
   seed0 的 GX-FIXED，仅作参考），也在 >0.04 侧。

## 3. 主要比较

```
A. seed1 配对读出收益 (L-native-s1 − L-COMMON-s1, 正值 = LCRC 更好)
   best   +0.1032956405
   final  +0.0823884287
   last20 +0.0816604373

B. 两个 seed 的 LCRC 读出收益
   seed0: best +0.0773130087 | final +0.0781001620 | last20 +0.0767877923
   seed1: best +0.1032956405 | final +0.0823884287 | last20 +0.0816604373

C. GX-COMMON-FIXED-s0 vs L-COMMON-s0（正 = LCRC 更差）
   best   +0.0583843760
   final  +0.0654951725
   last20 +0.0716084430
   （参考，不同 seed）L-COMMON-s1 − GX-FIXED-s0: best +0.0435626496

D. 修复影响 (GX-COMMON-FIXED-s0 − GX-COMMON-s0，负 = 修复后更好)
   best   −0.0372350222
   final  −0.0492551318
   last20 −0.0523707056
```

对齐 Valid 预测的配对 scaffold-cluster bootstrap（420 行，2000 次，seed 1703；
Bemis-Murcko scaffold 在 Valid 上恰好是 420 个单元素簇，因此退化为逐分子配对；
**它只反映数据重采样不确定性，不是 seed 变异**）：

| 比较 | 量 | 点估计 | 95% CI | P(Δ>0) |
|---|---|---|---|---|
| L-native-s1 vs L-COMMON-s1 | best | 0.103296 | [0.039246, 0.169508] | 1.000 |
| L-native-s1 vs L-COMMON-s1 | final | 0.082388 | [0.028023, 0.136426] | 0.998 |
| L-COMMON-s0 vs GX-FIXED-s0 | best | 0.058384 | [0.009176, 0.108707] | 0.992 |
| L-COMMON-s0 vs GX-FIXED-s0 | final | 0.065495 | [0.017840, 0.113044] | 0.997 |
| GX-COMMON-s0 vs GX-FIXED-s0（修复） | best | 0.037235 | [−0.004017, 0.078542] | 0.964 |
| GX-COMMON-s0 vs GX-FIXED-s0（修复） | final | 0.049255 | [0.011232, 0.091970] | 0.996 |
| L-COMMON-s1 vs GX-FIXED-s0（参考） | best | 0.043563 | [−0.004928, 0.090373] | 0.965 |

`last20` 没有逐分子预测产物，只报告曲线均值；历史 `L-native-s0`/`Gx-native-s0` 未提交
Valid 预测，不做与它们的配对分析。

## 4. 正确性检查

训练前（`analysis/checks.json`，6/6 PASS，另见 `checks_summary.json`）：

**数据隔离与身份**
- 训练进程只读 `data/mollipo_train_valid_v1.npz`（sha256 冻结，逐一断言）；文件不含任何
  Test row id、Test target 或全量 label 数组（row/target 计数 3360/420；无 Test 键）。
- 与上一轮独立构造的 bundle 逐位一致（`analysis/prepare_crosscheck.json`）：LCRC cache
  digest、官方图张量 digest、targets（max abs diff 0）、scaler、norm fingerprint、spec hash，
  以及 1/7/64 行 batch 的 collate 张量全部相等。
- 类别配置用冻结常量；Train∪Valid 覆盖每个冻结类别（因此不依赖 Test 行）；Gx seed0
  完整初态哈希与历史逐位相同，闭环证明配置正确。
- 原子/键序：51/9/13/42 维宽度、全部 3780 个分子的 degree 序与 `bond_index`↔官方
  `(bond_u,bond_v)` 逐分子一致；无零键分子（最小 7 原子、最大 115 原子）。

**初始化**
- seed0 逐位复现：c1 `7da55394…`、g0 `a5882e1c…`、gx `34f24eef…`、L encoder `ed0afdfa…`、
  Gx encoder `c95e551d…`、reader `2d15bc42…`、batch order `85582e73…`；并与上一轮自己的
  构造函数逐张量比较相等。
- seed1：同构造、同形状；28 个随机张量全部不同，3 个确定性常量张量（`path_gate`=0、
  `local.norm`=1/0）与 norm buffers 按构造不变（用 seed2 验证其 seed 无关性）。
  两 L 臂编码器初始化逐位相同（`da2a8fcf…`），batch order 相同（`359c1355…`）。
- `GX-COMMON-FIXED-s0` 整模型初态 `75fec2bc…` = 上一轮 `GX-COMMON` 初态；batch order 相同。
- 参数量：228,674 / 337,025 / 464,134；全参数梯度有限非零。

**边特征映射（修复）**
- 单分子扫描（全部 3780 个分子）：端点错配 0、方向错配 0、完整特征行错配 0；
  单分子上新旧装配逐位相同（证明修复只在多分子时起作用）。
- 34 个 batch 组合（27 Train、2 Valid eval chunk、4 随机、1 个 7 原子+115 原子极端组合）：
  `E = 2F`、映射=显式循环参考、端点同分子、来源分子=边缘分子=物理键分子、方向正确。
- 旧装配的“来源分子错误”比例：eval chunk 256 下 99.65% / 99.19%（与上一轮 99.47% 同源）；
  特征行不同的比例为 67.5% / 69.2%（其它分子的键类型有时恰好相同）。
- 合成单原子零键分子 + 真实分子：40 条边 = 2×20 个物理键，映射与隔离均通过。

**eval 级 batch 隔离（训练前 + 训练后 `checks_post.json`）**
- 三个单元在 eval mode 下 chunk 1 vs 256 的最大绝对差：L-native 4.5e-7、L-COMMON 2.6e-6、
  GX-FIXED 8.8e-7；chunk 7、batch 反序、子集同样在 1e-5 容差内。
- 训练后 checkpoint 复核：与存储预测最大差 ≤1.1e-6；存储的对齐预测重算 RMSE 与记录值
  相差 <1e-12；checkpoint 独立 CPU replay 的 RMSE 相差 ≤1.4e-8；chunk 7/1、batch 反序、
  子集的最大差分别 ≤1.1e-6 / 1.2e-7 / 3.0e-8（三个单元全部 PASS）。
- 对照证据：同一初态、只把边装配换回 `cat([bond_feat,bond_feat])` 的模型不满足隔离
  （chunk 1 vs 256 最大差 0.562）。上一轮已记录其训练后 chunk 敏感性 0.0031。

## 5. 判定

| 条件（seed1） | 阈值 | 实测 | 结果 |
|---|---|---|---|
| best 改善 | ≥ 0.03 | +0.103296 | PASS |
| final 改善 | ≥ 0.02 | +0.082388 | PASS |
| last20 改善 | ≥ 0.02 | +0.081660 | PASS |
| 所有正确性检查（含训练后） | 全部通过 | 6/6 + post PASS | PASS |

→ **`READOUT_GAIN_REPLICATED`**。不自动补 seed2。

与正确 GNN 的差距（seed0 匹配比较，best）：**0.058384 > 0.04** → `clear_gap_targeted_design`：
仍有明显性能缺口，下一轮需要针对独立结构模型的设计，而不是继续把差距归因于读出。

## 6. 边界与归因强度

- 未做：seed2、其他数据集、容量匹配、超参搜索、修复后的 Gx-native、任何 Test 访问、
  机制归因（读出分块、编码器容量、训练动态）。本轮到此停止，不自动开始下一代架构设计。
- BN 在 train mode 下的批统计依赖是正常的训练行为，不属于本次边特征错配问题，也不在
  隔离判定范围内；隔离判定全部在 eval mode 下进行。
- seed 变异用两个点估计报告；bootstrap 只反映 Valid 行重采样，不能替代 seed 变异。
  `L-native-s0` 使用历史 stage1 行（没有同轮曲线/预测），因此 seed0 的“收益”是历史
  轨迹比较，不是本轮配对；seed1 是真正的同轮配对。
- 修复的 Gx 参照使用 seed0（与上一轮 `GX-COMMON` 完全同 init/计划）；seed1 的 L-COMMON
  与它不同 seed，只能作为参考，不作为配对结论。
- 独立结构模型的差距仍有多种可能来源（编码器容量 213k vs 340k、64 vs 128 维有效状态、
  单 seed 变异、读出容量 123,649 参数等），本轮不区分这些机制。
- 上一轮“72% 差距缩小”的表述在干净参照下不再成立（见上一轮 REPORT 新增 ERRATA）：
  正确 GNN 参照下差距为 0.0584，而不是 0.0211。

## 7. 产物与成本

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml
code/crc_common.py  crc_data.py  crc_models.py  crc_train.py  crc_checks.py
     crc_prepare.py crc_run.py   crc_analyze.py
tests/test_crc_mapping.py                 10 passed（无数据依赖）
data/mollipo_train_valid_v1.npz           物理隔离 Train/Valid 输入（631 KB）
data/manifest.json                        sha256 与成员清单
analysis/prepare.json                     公共容器的访问记录（行级 vs 容器级）
analysis/prepare_crosscheck.json          与上一轮数据的逐位等价
analysis/checks.json, checks_summary.json 训练前 6/6 PASS
analysis/checks_post.json                 训练后 checkpoint 隔离复核 PASS
analysis/main_metrics.csv / .json         七行主表
analysis/prediction_check.json            对齐 Valid 预测 + checkpoint 独立复算
analysis/bootstrap.json                   配对 scaffold bootstrap
analysis/scaffold_check.json              Valid 420 个 scaffold 簇（全部单元素）
analysis/curves.csv, curves.png           五条曲线（含复用的 seed0）
analysis/runs.json                        rr run 台账、regime、成本、墙钟
analysis/summary.json, decision.json      汇总与判定
results/L_native_s1/, L_COMMON_s1/, GX_COMMON_FIXED_s0/
    checkpoint_best_val.pt, checkpoint_final.pt,
    best_predictions.npz, final_predictions.npz, curve.csv, trajectory.json, run.json
```

成本：三个正式单元 0.1347 + 0.1394 + 0.1387 = **0.4128 A100·h**（目标 0.50，硬上限 0.70）；
GPU 阶段墙钟 13:20:40 → 13:41:32 = **20.87 分钟**（硬截止 25）。复用的 seed0 运行
（0.1337 + 0.1574）不计入本轮新成本。一次启动脚本路径变量为空的失败 launch 未执行任何
训练步（0 GPU-h），记录在 `analysis/runs.json`。

正式训练 commit：`d59fe6ab2a0a`（协议、隔离缓存与训练前检查同 commit）。本报告与产物的
交付 commit 为仓库 HEAD（提交哈希无法在文件内自引用；见最终答复）。

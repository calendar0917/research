# REPORT — gx_ego2_output_rank_diagnostic_v0

- Round：`tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/`
- 协议：`PROTOCOL.md`（训练前冻结；机器常量 `configs/experiment.yaml`）
- 协议 + 代码 commit：`ed86ec96`（frozen protocol、共享根状态缓存、9 个 arm、8 组正确性检查）
- 正式训练 commit：**`9b9feac46c0e`**（rr run `gord-v0-all-20261204-102612-78d8e7e6`）。
  该 commit 之后只有 `code/gord_run.py` 的 **post-check 调用点与回放容差** 改动（`git diff
  9b9feac4..HEAD -- code/` = 1 file, +5/−2）；缓存/模型/训练/检查代码没有任何变化。
  最终分析与检查记录由 commit `70f006857c2a`（rr run `gord-v0-post2-…-f71ed79f`，
  arm 全部 `already completed, skipping`）重跑得到。
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB ×2（所有运行固定 `CUDA_VISIBLE_DEVICES=0`），
  driver 550.163.01，torch 2.5.1+cu124，process backend（`analysis/runs.json`）
- 数据：MolLipo Official Train 3360 / Valid 420，只读继承的物理隔离缓存
  `mollipo_train_valid_v1.npz`（sha256 `f737da46…`）。Official Test 从未构造/读取/评价
  （所有记录 `test_accessed=false`）
- 冻结编码器：`structural_encoder_bottleneck_v0/results/GX_EGO2_s0/checkpoint_final.pt`
  （sha256 `3d6a4d2b…`，epoch 360），encoder state sha256 `234c93b7…`，464,134 参数全部冻结、
  eval 模式，缓存与 9 个 arm 训练前后哈希不变
- 实际 GPU 成本：9 个正式单元 **0.169648 A100·h**（目标 0.20、硬上限 0.30）；含当次
  setup 的整轮 0.1853 A100·h；含 3 次中止迭代与 post/analyze 重跑的**全部 6 次** rr run
  **0.2453 A100·h / 14.7 分钟**（硬上限 0.30 h / 30 min）。计时预检 0.1681 A100·h → `PASS`。

**一句话结论：** 在本轮冻结表示 + 重训读出的协议下，K=4 与 K=16 的局部瓶颈在 Family A 与
Family B 内都能落在相对同族 K=128 的 0.020 探索性容差内（A4 final 0.6230 / last20 0.6224；
B4 final 0.6935 / last20 0.6929），K=1 则两个 family 都超出容差（+0.031 / +0.053）；但
A0（局部状态全零）退化到 1.1118，说明低维性能几乎全部来自局部状态而非额外全图特征；同时
A128 本身比历史 GX-EGO2 final 差 **+0.0214**，B128 又比 A128 差 **+0.0497**，且没有任何
arm 达到 Best ≤ 0.600 —— 因此本轮只能说「在较弱的同族 K=128 参照下低维可提取」，不能宣称
找到了最小充分维度，也不能把 Family B 的族内压缩当作低维充分性的独立证据。

---

## 1. 主表（9 个正式单元，seed 0，120 epoch，同 batch order）

| Arm | K | Train RMSE@final | Best Valid | Final Valid | Last20 Valid | Δ Final vs 同族 K128 | 95% CI（配对 bootstrap） | GPU time | 参数量 |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **A0** | 0 | 1.032113 | 1.108858 | 1.111759 | 1.111408 | （对照，非压缩臂） | [+0.401270, +0.566371] | 1.24 min | 123,649 |
| **A1** | 1 | 0.349344 | 0.653983 | 0.658455 | 0.658499 | **+0.031253** | [−0.010815, +0.075459] | 1.31 min | 123,777 |
| **A4** | 4 | 0.252820 | 0.617037 | 0.623016 | 0.622350 | **−0.004186** | [−0.035059, +0.027209] | 1.27 min | 124,161 |
| **A16** | 16 | 0.151544 | 0.621786 | 0.623281 | 0.623411 | **−0.003921** | [−0.027587, +0.018719] | 1.29 min | 125,697 |
| **A128** | 128 | 0.085335 | 0.624080 | 0.627202 | 0.625929 | 0 (参照) | — | 1.26 min | 140,033 |
| **B1** | 1 | 0.414201 | 0.727493 | 0.730131 | 0.729925 | **+0.053269** | [+0.006674, +0.097124] | 0.97 min | 25,089 |
| **B4** | 4 | 0.356460 | 0.691444 | 0.693484 | 0.692929 | **+0.016621** | [−0.017341, +0.051330] | 0.96 min | 25,473 |
| **B16** | 16 | 0.238425 | 0.678916 | 0.683915 | 0.683800 | **+0.007053** | [−0.025658, +0.038557] | 0.94 min | 27,009 |
| **B128** | 128 | 0.122236 | 0.664651 | 0.676863 | 0.677990 | 0 (参照) | — | 0.94 min | 41,345 |

机器可读：`analysis/main_metrics.csv` / `.json`；Δ 与 CI：`analysis/bootstrap.csv` /
`bootstrap.json`；判定：`analysis/decision.json`；汇总：`analysis/summary.json`。

按冻结规则（Final 与 Last20 都不比同族 K128 差超过 0.020）：

| Arm | Δ Final | Δ Last20 | 标记 |
|---|---:|---:|---|
| A1 | +0.031253 | +0.032570 | `COMPRESSION_LOSS` |
| A4 | −0.004186 | −0.003579 | `LOW_DIMENSION_SIGNAL` |
| A16 | −0.003921 | −0.002519 | `LOW_DIMENSION_SIGNAL` |
| B1 | +0.053269 | +0.051935 | `COMPRESSION_LOSS` |
| B4 | +0.016621 | +0.014939 | `LOW_DIMENSION_SIGNAL` |
| B16 | +0.007053 | +0.005810 | `LOW_DIMENSION_SIGNAL` |

**没有任何 arm 达到 Best Valid ≤ 0.600**（最好的是 A4 的 0.617037）。0.020 是本轮预设的
探索性实用容差，不是统计等价阈值；bootstrap CI 只反映 420 个 Valid 行重采样不确定性，
不反映 seed 稳定性（只有 seed 0）。

## 2. 两个问题的直接回答

**（1）保留原 CommonReader 时，局部表示能压缩到什么程度？——K=4。**

A1 → A4 之间有一次大跳变：Final 0.65846 → 0.62302（−0.0354），Last20 0.65850 → 0.62235。
A4 与 A128 的差是 −0.004186（Last20 −0.003579），bootstrap CI 完全跨零；A16 同样如此
（−0.003921）。也就是说在 128 维根状态的**线性低秩投影 + 原 CommonReader** 条件下，
4 维已经没有可测的损失，K=1 则有 +0.031 的损失。注意 A4 的 Train RMSE 0.2528 远高于
A128 的 0.0853：瓶颈明显欠拟合训练集而 Valid 不更差，这与「4 维瓶颈起正则作用」一致，
但本轮**不能**由此推断 4 是内在维度（仅此一个 seed、一个读出、120 epoch）。

**（2）只用「局部低维向量求和 + 单隐层 MLP」能否维持？——相对 B128 可以，绝对水平不行。**

B4 的 Final 比 B128 高 +0.016621（在 0.020 容差内），B16 高 +0.007053；B1 高 +0.053269
（超出容差，且 CI [+0.0067, +0.0971] 基本不含 0）。族内呈现单调的 K 依赖：
0.7301 (K1) → 0.6935 (K4) → 0.6839 (K16) → 0.6769 (K128)。但整个 Family B 都比 Family A
低一个档次（B128 − A128 = +0.049660；B4 − A4 = +0.070467），B128 本身也不具竞争力
（0.6769 vs 历史 0.6058 = +0.0711，vs A128 = +0.0497）。因此 Family B 的族内压缩很便宜，
但它是在一个明显更弱的读出基线上测得的，不能据此宣称「少数局部输出通道具有预测充分性」。

## 3. 曲线

* `analysis/curves_A.png`、`analysis/curves_B.png`：K–RMSE 曲线（Best / Final / Last20），
  横轴为 K 的类别位置（0/1/4/16/128），并标出历史 GX-EGO2 final 0.6058 与 0.600 坐标。
* `analysis/training_curves.png`：9 个 arm 的完整 120-epoch 训练曲线（实线 Valid，点线
  Train），左 Family A、右 Family B。

Family A 的形状：K=0 在 1.11 附近，K=1 掉到 0.658，K=4 与 K=16、K=128 挤在 0.622–0.627。
Family B 的形状：随 K 单调改善但整族停在 0.68–0.73。A0 的 Valid 曲线自第 30 epoch 起
基本平坦（Train 也停在 1.03），说明全图特征 + 图大小本身几乎不携带 MolLipo 标签信息。

## 4. 配对 bootstrap（Final Valid，2000 次，seed 1703）

| 比较 | 点估计 | 95% CI | P(Δ>0) |
|---|---:|---|---:|
| A0 − A128 | +0.484557 | [+0.401270, +0.566371] | 1.000 |
| A1 − A128 | +0.031253 | [−0.010815, +0.075459] | 0.911 |
| A4 − A128 | −0.004186 | [−0.035059, +0.027209] | 0.404 |
| A16 − A128 | −0.003921 | [−0.027587, +0.018719] | 0.391 |
| B1 − B128 | +0.053269 | [+0.006674, +0.097124] | 0.987 |
| B4 − B128 | +0.016621 | [−0.017341, +0.051330] | 0.833 |
| B16 − B128 | +0.007053 | [−0.025658, +0.038557] | 0.660 |

逐 Valid 行配对（对齐 `row_id`）。只用 Final 预测计算；Last20 没有逐行产物，只报曲线均值。
CI 是验证集样本重采样不确定性，不是 seed 变异性。

## 5. 三个对照比较

**A0 是否有较强预测能力？——没有。** A0 只保留 42 维全图特征与两个图大小项，
Best/Final/Last20 = 1.1089 / 1.1118 / 1.1114，约等于目标标准差的 0.918 倍
（1.1118 / 1.21154）；比 A1 差 +0.453、比 A4 差 +0.489、比 A128 差 +0.485
（CI [+0.401, +0.566]）。训练集 RMSE 也停在 1.03 → 不是过拟合，而是信息不足。
因此 **Family A 的低维性能不是来自额外全图特征**；把局部状态全部置零会让模型基本失效。

**A128 vs B128。** 0.627202 vs 0.676863（Final，B 更差 +0.049660），Best 0.624080 vs
0.664651（+0.040571）。两族差异只有读出结构：A 保留 Sum/Mean/二阶矩/学习非线性池化 +
global + 图大小，B 只有「求和 + 单隐层 MLP」。因此在相同冻结表示上，**简化读出本身存在
约 0.05 的性能损失**，不能把 Family B 的退化全部归因于局部瓶颈。

**A128 vs 历史 GX-EGO2 final。** Final 0.627202 vs 0.605781（+0.021421），Best 0.624080
vs 0.588001（+0.036078）。历史模型用的是同一个编码器 checkpoint 但**原始训练好的
CommonReader**；本轮 A128 用的是同一定义、重新初始化并只训练 120 epoch 的 reader（外加一个
可训练的 128×128 投影）。所以 **A128 损失了约 0.021（final）/0.036（best）**，这一数量级与
「K=128 → K=4」的差（0.004）相比更大 —— 本轮冻结表示 + 重训读出的协议没有完全恢复原性能，
这是压缩结论的主要解释边界。

## 6. 正确性检查（全部 PASS）

训练前 `analysis/checks_pretrain.json`、`analysis/checks_summary_pretrain.json`：
**9/9 组 PASS，10.9 s**（run f71ed79f，commit `70f006857c2a`）。训练后
`analysis/checks_post.json`：**PASS**。

| # | 检查 | 结果 |
|---|---|---|
| 1 | 缓存 = 原 GX-EGO2 前向 | 换 chunk（97）整段重算两份 split：根状态相对差 **1.7e-7 / 1.8e-7**，pooled 和 **7.6e-8 / 1.3e-7**；缓存 + 原 reader 复现 Final Valid **0.6057809844**（与历史 0.6057809881 差 **3.7e-9**），与 checkpoint `final_predictions.npz` 逐行最大差 **4.3e-7** |
| 2 | 数据身份 / 标准化 / 无 Test | isolated sha256 `f737da46…`、3360/420、row id、标签、Train-only scaler 一致；无任何 Test-like 键；seed-0 batch order 复现继承 360-epoch 哈希 `85582e73…`（120-epoch 调度 `c7c3c973…`） |
| 3 | 编码器不变 | 与 checkpoint 逐位一致（encoder `234c93b7…`，BN buffers `93602d7b…`）；全部 `requires_grad=False`、eval；缓存、9 个 arm 训练中与训练后哈希均不变 |
| 4 | 每个瓶颈只输出 K 维、无旁路 | 9 个 arm 的 `z` 宽度 = K；Family A reader 输入前 K 列 = `W_K h`（差 0.0）、尾部**精确零**；Family B MLP 输入 = `pad(sum_v z_v)`（相对差 ≤1e-7）、尾部精确零；`W_K` 零空间内 scale-10 扰动下 `z` 变化 ≤5.0e-6、预测变化 ≤3.3e-6 |
| 5 | Family B 不读额外描述符 | global 特征整块替换为 NaN 后预测变化 ≤2.4e-6（等于重复调用的噪声底），预测有限；MLP 输入宽度恰为 128；模型无任何 global 参数/buffer |
| 6 | A0 不依赖局部状态 | 根状态换成随机张量后预测**逐位相同**（差 0.0），reader 输入精确为 0，瓶颈参数 0 |
| 7 | 梯度有限正常 | 每个 arm 一步反传：全部梯度有限；瓶颈梯度非零（A1 0.53 / A4 1.14 / A16 2.95 / A128 88.98；B1 0.39 / B4 3.02 / B16 10.09 / B128 204.0）；reader 梯度非零张量数 > 0；120-epoch 曲线记录的全部 `grad_norm_max` 有限（A128 462.8、B128 770.8 为初始化后早期最大值，clip 5.0 正常生效） |
| 8 | 逐节点投影求和 = 先求和再投影 | Family B 全部 Train/Valid 图：最大预测差 **6.7e-6**（B128），预测尺度 15.9 → 相对 4.2e-7，容差 `1e-5 + 1e-6·scale` |
| post | checkpoint 回放 / 编码器不变 | 9 个 checkpoint 的 Valid 回放与保存的 `final_predictions.npz` 最大差 **1.2e-6**（raw），RMSE 差 ≤**1.9e-8**；编码器哈希不变；曲线全部 finite |

说明（不改设计、只修实现/容差）：GPU 上 edge aggregation 的 fp32/atomic 求和顺序不可复现，
换 batch 分组会让根状态出现 ~1e-7 相对差、两次相同调用会有 ~1e-6 的预测噪声，因此第 1、4、
5、8 组用**相对容差 / 重复调用噪声底**而不是逐位相等。决定性证据仍是第 1 组的
历史读出复现（3.7e-9）与第 3 组的编码器哈希不变。

## 7. 解释边界（明确限制）

- 单 seed（seed 0），没有 seed 变异估计；bootstrap CI 只覆盖 Valid 行重采样。
- **A128 落后历史 GX-EGO2 final +0.021**（best +0.036）：本轮冻结表示 + 重新初始化并只训练
  120 epoch 的 reader（A128 还多一个可训练 128×128 投影），并未恢复原模型的读出水平。
  因此「K=4 与 K=128 无差别」是在**较弱的同族基线**上成立的，不能读成「原模型的 128 维
  局部状态只有 4 维有用」。
- Family B 中线性局部投影与图级 sum pooling 可交换：B 的 K 实验测的是 **pooled
  representation 的低秩预测能力**，不是每个局部结构具有 K 维内在语义。
- Family B 整体比 Family A 差 ~0.05：简化读出本身有代价，B 的族内压缩结果不能外推为
  「局部低维表示的预测充分性」。
- 0.020 是预设的探索性实用容差，不是统计等价检验；A4/A16 的点估计虽然略优于 A128，
  但 CI 跨零（P≈0.39–0.40），只能报告「没有可测损失」，不能声称等或更好。
- 本轮**没有**：新结构编码器、超参搜索、端到端低维训练、额外 seed/维度/数据集、Official Test。
- 不得宣称：找到真正的最小充分结构维度；低维通道具有结构语义或物理意义；K 维对应 K 种
  基本结构；压缩失败意味着低维模型不可能成功；单 seed 结论具有普遍性；线性瓶颈增加了原
  表示的表达能力。

## 8. 产物与成本

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml
code/gord_common.py   frozen constants, paths, orthogonal initialiser, cosine schedule
     gord_data.py     inherited isolated Train/Valid flat arrays (read-only)
     gord_cache.py    frozen-encoder root-state cache + per-graph sums
     gord_models.py   Bottleneck, FamilyA (CommonReader), FamilyB (sum + MLP)
     gord_checks.py   the eight required checks (+ projection init)
     gord_train.py    frozen 120-epoch loop, evaluation, checkpoints
     gord_run.py      cache/checks/timing/train/post/analyze/all CLI (resumable)
     gord_analyze.py  main table, K curves, training curves, paired bootstrap, flags
tests/test_gord_models.py                       14 passed (data-free)
run_remote.sh
analysis/cache_identity.json                    cache identity (copy of the run manifest; the 46 MB
                                                npz and the live manifest are git-ignored)
analysis/checks_pretrain.json, checks_summary_pretrain.json   pretrain 9/9 PASS
analysis/checks_post.json                       post-training PASS
analysis/timing.json                            precheck 0.1681 A100-h / 10.1 min -> PASS
analysis/timing_A128/, timing_B128/             3-epoch precheck curves (no checkpoints, no fitting)
analysis/runs.json                              run ledger, regime, cost
analysis/progress.json                          per-arm status of the analysis rerun (all skipped)
analysis/main_metrics.csv / .json               nine rows
analysis/bootstrap.csv / .json                  paired Final-Valid deltas
analysis/decision.json, summary.json            frozen flags + totals
analysis/curves_A.png, curves_B.png, training_curves.png
results/<arm>/                                  checkpoint_final.pt, checkpoint_best_val.pt,
                                                best/final_predictions.npz, curve.csv,
                                                trajectory.json, run.json
```

成本：

* 9 个正式单元 `sum(seconds_total)` = **0.169648 A100·h**（A 族 5×≈0.021 h，B 族 4×≈0.016 h），
  目标 0.20、硬上限 0.30；
* 正式 run（`78d8e7e6`）墙钟 667 s = 11.1 min；含当次 cache/checks/timing 的整轮
  **0.1853 A100·h**；
* 全部 6 次 rr run（含 3 次因检查容差/调用点 bug 中止的迭代与 2 次 post/analyze 重跑）
  合计 **883 s = 14.7 min = 0.2453 A100·h**，仍在 0.30 A100·h / 30 min 硬上限内；
* 计时预检外推 0.1681 A100·h / 10.1 min，与实测 0.1696 A100·h 一致（误差 <1%）。

交付 commit 为本轮 HEAD（提交哈希无法在文件内自引用；见最终答复）。

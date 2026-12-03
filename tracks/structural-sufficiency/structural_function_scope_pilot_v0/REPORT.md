# REPORT — Structural Function Scope Learning, Quick Pilot v0

**Round:** `structural_function_scope_pilot_v0` · **Protocol:** `PROTOCOL.md` (frozen before the runs) ·
**Seed:** 0 · **Splits:** official Train/Valid only (Official Test never constructed; one probe
incident recorded in `ANOMALY.md`) · **Host:** `res` (2× A100-40GB, driver 550.163.01,
torch 2.5.1+cu124) · **Code commits:** whole-run lineage in §8.

---

## 1. 先回答三个问题

**1) 这种约束改善了完整图预测吗？—— 没有稳定改善。**
ZINC 上 REAL 在三个 horizon（best / final / last20）都比 BASE 差（+0.0013 / +0.0015 / +0.0015 MAE）。
MolLipo 上 REAL 在 best 比 BASE 差（+0.0012 RMSE），但在 final / last20 比 BASE 好
（−0.0090 / −0.0087 RMSE），方向不一致，且小于预注册参考幅度 0.02。

**2) 收益是否依赖真实结构输入分组？—— 没有建立。**
ZINC：REAL 只在 best 上比 NULL 好 0.00012（低于可分辨噪声），final / last20 反而比 NULL 差
0.0002–0.0003；最后 100 个 epoch 里 REAL 有 99 个比 NULL 差。
MolLipo：final / last20 上 REAL 比 NULL 好 0.0095 / 0.0092（100/100 epoch 同向），best 上只
好 0.0007。即"真实分组是否比同规模任意分组更有价值"在 MolLipo 的收敛段有一个
**低于阈值、单 seed、与 best 不一致**的正面方向，在 ZINC 上完全没有。

**3) 是否实际形成了依赖范围不同的计算函数？—— 结构上是，动态上不是。**
结构上确实不是"同一批 144 个单元吃全部输入 + 48 个闲置"的退化宽度缩减：ZINC REAL 的 192 个
隐藏单元中 119 个读全部三组、27 个读两组、21 个读一组、25 个一组都不读（MolLipo REAL：
102 / 48 / 30 / 12）。但 mask 从 fork 那一刻起就是**静态**的：整个 discovery 阶段每 epoch 的
活动集合变动率恒为 0，`n_reselects = 1`，因此 50 % 处的"冻结"在效果上是 no-op，
"发现"实际只发生在 fork 的一次 top-norm 选择上（机制解释见 §6.3）。

按预注册判据（REAL 必须同时优于 BASE 与 NULL，参考幅度 0.003 / 0.02）：**没有达到实用改善的
证据**，因此执行预注册的停止规则——停止当前 scope projection 实现，不增加稀疏率、分组方式或
seed。MolLipo 收敛段的 −0.009 记录为未决观察，不作为信号。

---

## 2. 实际做了什么（与被试对象）

唯一改动的是局部 MLP 第一层的有效连接范围：

```
z = SiLU(W x + b),  h = LayerNorm(B z + c),  W ∈ R^{192 × in_dim}
```

| 组 | ZINC（529 列） | MolLipo C1（433 列） | 尺寸 |
|---|---|---|---|
| A | atom 编码 `[0:96]` + atom scalars `[520:529]` | `[0:96]` + `[424:433]` | 105 / 105 |
| B | `b_sum` + **存在的** `b_mean` + `nbr` | `b_sum` + `nbr`（C1 无 b_mean，未添加） | 224 / 128 |
| C | `path_agg` + `content_agg` | 同 | 200 / 200 |

规则：每个组保留 `‖W[r, cols_j]‖₂` 最大的 144 个行块，其余 48 个行块精确置零；fork 时执行
一次，此后每次 AdamW update 后重新选择并投影；发现阶段用正常 dense forward（零权重仍收梯度、
可重新进入），保留 AdamW moments；在 horizon 的 50 %（ZINC 300 / MolLipo 180）冻结 mask，
此后每步强零 mask 外权重与其 moments。BASE 不投影。

REAL / NULL 各精确移除 W 的 **25 %** 槽位：ZINC 25 392 / 101 568，MolLipo 20 784 / 83 136。
NULL 用 `default_rng(20261203).permutation` 后按 REAL 的三个组大小切分，输入本身不变。

两任务的原生配方、初始化、归一化、batch plan、读出全部只读继承（ZINC：600 ep / raw-y L1 /
500-update warm-up；MolLipo：360 ep / 标准化 MSE / 5-epoch warm-up / dropout 0.10）。
未加载任何监督 checkpoint、未使用 Official Test、未加结构特征、辅助监督、GNN、教师、修正器或融合。

计时：启动决定用的是继承轮次已记录的 epoch 时间（ZINC `lcrcA_s0` 2.14 s/epoch、MolLipo
`L-native-s1` 1.39 s/epoch），据此预计共享前缀方案 ~1.5 GPU·h、双卡 <1 h 墙钟，所以两任务都做。
本轮自己的 timing probe（`results/gates/timing.json`，2 epoch/配置）实测 ZINC 2.08–2.37 s/epoch、
MolLipo 1.20–1.25 s/epoch，投影 1.45 GPU·h / 双卡 0.73 h，与预期一致。**偏离记录**：协议写"计时在
正式臂之前"，实际首次门禁的 timing probe 因一个 plan 汇总 bug 崩掉，最终数值来自跑完后的
`--only G10` 合并 pass；正式训练的首轮失败（epilogue 容差，见 §8.1）也说明这个偏离有代价。

---

## 3. 训练前门禁：10/10 PASS

`results/gates/gates.json`（每次 run 都写在 commit 上；`results/gates/G*.json` 为逐条证据）。

| gate | 关键证据 |
|---|---|
| **G1** BASE == 历史模型 | ZINC 初始 state sha256 = 历史记录 `11c698ae…`；参数量 237 519 / 228 674 一致；CPU 上 forward 逐位相等，GPU 上 max abs diff 2.4e-7 / 4.8e-7（见 §6.2） |
| **G2** 列来源 | 7 个 / 6 个源块在 CPU 上与真实 concat **逐位相等**（max abs diff 0.0），A/B/C 无重叠地覆盖全部 529 / 433 列；标记扰动（nbr / path type / end / joint / closure / content gate / scalars）全部落在声明块内，四个 path 子块并集恰好覆盖 `path_agg` |
| **G3** REAL vs NULL | 初始 state hash 相同、投影前 forward 相同；两组尺寸相同、覆盖列集合相同、mask 不同、活动槽位数相同 |
| **G4** 每组 144 行块 | 四个 task/arm 组合：每组 `active_row_blocks = 144`，无部分行块 |
| **G5** 槽位 25 % | 76 176 / 101 568 与 62 352 / 83 136，REAL 与 NULL 移除数严格相同 |
| **G6** 发现阶段可学习 | 25 392 / 20 784 个 inactive 槽位**全部**在一步 backward 中得到非零梯度；人为放大某个被排除行块后它能重新进入活动集 |
| **G7** 冻结阶段 | 10 步内 inactive 权重、`exp_avg`、`exp_avg_sq` 的最大非零计数恒为 0，controller 违规计数 0 |
| **G8** 冻结单元不变性 | 每个组 48 个被排除单元对"只改该组输入"**逐位不变**（max abs change 0.0），144 个保留单元全部有变化 |
| **G9** 重编号 / batch / replay | 原子重编号 |Δ| = 0.0（ZINC）/ 1.2e-7（MolLipo）；batch 组合 7.2e-7 / 4.8e-7；model/optimizer state 回放**逐位相等**；独立进程 replay 差异 3.1e-7（ZINC）/ 8.2e-7（MolLipo） |
| **G10** Test 隔离 | 全流程只读 `lc_train.pt`、`lc_valid.pt`、`mollipo_train_valid_v1.npz`、SSL encoder；test cache 存在但被 guard 拒绝打开（历史 probe 路径见 `ANOMALY.md`） |

`gates.json` 是两次 pass 的合并（`--only` 机制）：G1–G9 来自 `sfs-gates6`
（commit `5df056b9`），G10 与 timing 来自 `sfs-gates9`（commit `d8e0fc75`）；两次之间
`gate9_replay`、训练循环与投影代码逐字节未变，逐条证据各自记录在自己的 `G*.json` 里。

`results/gates_attempt1_too_strict/` 保留了第一次门禁（G1/G2/G3/G9 因**要求逐位相等**而失败）的
原始记录与诊断：CUDA float32 的 `index_add`（重复索引 scatter）不是逐位可复现的。修复只改了
比较容差与测量方式（CPU 逐位 + GPU ≤1e-6），没有改动任何科学量、阈值或 mask 规则。

---

## 4. 主结果

原生完整 horizon，每 epoch 全量 Valid。主指标加粗。

### ZINC（raw MAE，越低越好）

| arm | **best** | best@ | **final** | **last20** | train@best | train final | train last20（online） |
|---|---|---|---|---|---|---|---|
| BASE | **0.074676** | 452 | **0.075173** | **0.075175** | 0.007785 | 0.001426 | 0.001526 |
| REAL | 0.075966 | 430 | 0.076637 | 0.076661 | 0.008314 | 0.001613 | 0.001722 |
| NULL | 0.076083 | 421 | 0.076440 | 0.076380 | 0.009203 | 0.001676 | 0.001734 |

* REAL−BASE = **+0.00129 / +0.00146 / +0.00149**（越界方向：REAL 更差）
* REAL−NULL = −0.00012 / +0.00020 / +0.00028
* 最后 100 个 epoch：REAL 比 BASE 差 **100/100** 个 epoch（均值 +0.00158），比 NULL 差 99/100 个
* 但 REAL 的 valid **RMSE** 明显更低：0.2100 vs BASE 0.2364 / NULL 0.2373（MAE 更差、RMSE 更好，
  即尾部更好、典型分子更差——只作观察）

### MolLipo（raw RMSE，越低越好）

| arm | **best** | best@ | **final** | **last20** | train@best | train final | train last20 |
|---|---|---|---|---|---|---|---|
| BASE | **0.716592** | 112 | 0.753539 | 0.753431 | 0.264013 | 0.125884 | 0.126530 |
| REAL | 0.717811 | 165 | **0.744570** | **0.744750** | 0.200609 | 0.132910 | 0.133977 |
| NULL | 0.718535 | 121 | 0.754104 | 0.753944 | 0.255959 | 0.130377 | 0.130450 |

* REAL−BASE = **+0.00122 / −0.00897 / −0.00868**
* REAL−NULL = −0.00072 / −0.00953 / −0.00919
* 最后 100 个 epoch：REAL 比 BASE 好 **100/100**（均值 −0.00862），比 NULL 好 **100/100**（−0.00816）
* 三个 arm 的 Train 指标都远低于 Valid（0.13 vs 0.75 RMSE），约束未改变过拟合结构

曲线（valid 主指标，抽取 epoch）：ZINC BASE 0.0821@300 → 0.0779@400 → 0.0752@500 → 0.0752@600；
REAL 0.0801 → 0.0783 → 0.0770 → 0.0766；NULL 0.0819 → 0.0800 → 0.0764 → 0.0764。
MolLipo BASE 0.7318@240 → 0.7544@300 → 0.7535@360；REAL 0.7268 → 0.7401 → 0.7446；
NULL 0.7324 → 0.7519 → 0.7541。逐 epoch 曲线：`results/<task>/<arm>/curve.csv`。

### 逐分子配对（best checkpoint，valid 全量）

`analysis/paired_deltas_{zinc,mollipo}.json`：配对 bootstrap（2000 次）的 95 % CI 全部跨 0
（ZINC REAL−BASE mean +0.00129，CI [−0.00319, +0.00502]；MolLipo REAL−BASE mean +0.00175，
CI [−0.04734, +0.05090]）。逐分子预测：`results/<task>/<arm>/valid_best.npz`、
`valid_final.npz`、`train_best.npz`。

---

## 5. 噪声下限（判读任何差值时必须看）

1. **同配置重复**（`results/determinism_probe.json`）：ZINC 原生 60-epoch 前缀在同一张卡上跑两次，
   epoch 60 的 valid MAE 为 0.124717 vs 0.152624（|Δ| = 0.0279），60 个 epoch 内最大 |Δ| = 0.105。
   门禁内部另外两次 prefix 复算得到 0.129631 与 0.204535。→ **早期前缀轨迹几乎不可比**。
2. **Horizon 级**：历史 ZINC `lcrcA_s0` 与本轮 BASE 是同一配方、同一 seed 的两次运行，600 epoch
   上最后 100 epoch 的平均 |Δ(valid MAE)| = 0.00225，final 差 0.00220（0.07737 vs 0.07517）。
   → 训练收敛后同配置的可分辨尺度约 **0.002 MAE（ZINC）**。
3. **评估级**：同一权重重复评估的指标差 ~1e-8（每个 arm 的 `eval_repeat_noise`）。
4. 原因：CUDA float32 的 scatter/index_add 使用 atomicAdd（重复索引），同进程、同权重、同 batch
   两次 forward 也有 ~1e-7 差异，经数千步放大。

后果：单 seed、三条独立轨迹的对比中，**best checkpoint 级别的 <0.002 差异不可分辨**；本轮的
ZINC REAL−NULL（–0.0001 … +0.0003）与 MolLipo best 级差值（±0.0012）都落在该尺度内。MolLipo
收敛段的 −0.009 大于 horizon 级噪声估计，但只有一个 seed、且与 best 级方向相反。

---

## 6. Scope 记录

### 6.1 冻结时 / 最终的实际依赖范围（192 个隐藏单元）

| 组合 | 读 3 组 | 读 2 组 | 读 1 组 | 读 0 组 |
|---|---|---|---|---|
| ZINC REAL（fork = freeze = final） | 119 | 27 | 21 | 25 |
| ZINC NULL | 128 | 18 | 12 | 34 |
| MolLipo REAL | 102 | 48 | 30 | 12 |
| MolLipo NULL | 120 | 24 | 24 | 24 |

退化的"宽度缩减"形态是 144 / 0 / 0 / 48——四个组合都**没有**退化。无输入单元数
（ZINC 25、MolLipo 12）属于少数，不是"大量无输入单元"。最终从权重重新推导的 mask 与冻结
mask 完全一致（`final_equals_frozen = true`）。

### 6.2 mask 变动比例

每个 epoch 对之间的活动集合变动率 **恒为 0.0**（`churn.mean = max = last = 0`，
`n_reselects = 1`，覆盖 ZINC 61–300 / MolLipo 37–180 的全部 discovery epoch）。
门禁 G6 的 12 步探测同样是 0。→ 50 % 冻结（epoch 300 / 180）在实际效果上是 no-op：mask 在
fork 之后从未变化。

### 6.3 为什么是静态的（机制，不是实现缺陷）

规则要求每次 update 后立刻重新投影。一个被排除的行块在两次投影之间最多只积累 **一步** AdamW
位移（每元素 ~lr≈1e-3，块范数 ~1e-2），而保留下来的 144 个行块范数在 0.3–1.0 量级；权重衰减
（1e-5）不足以让它们掉到 1e-2。因此重新选择在数学上被允许、在动力学上基本无效——G6 证明
"零权重有梯度、被放大就能重新进入"，但自然训练里不会发生。这直接决定了本轮结论的性质：
**scope 是 fork 时刻的一次性 top-norm 选择，而不是训练中协同适应的发现过程。**

### 6.4 实际预测参与度

参与度定义：`‖B[:,r]‖ · mean_atom |z_r|`（对 LocalMLP 输入 h 的贡献范数，valid 全量），
按依赖组数分组，`share` 为其占总贡献的比例：

| 组合 | 3 组 | 2 组 | 1 组 | 0 组 |
|---|---|---|---|---|
| ZINC REAL | 83.5 % | 10.4 % | 6.1 % | 0.0 % |
| ZINC NULL | 89.3 % | 7.0 % | 3.7 % | 0.0 % |
| MolLipo REAL | 66.1 % | 25.3 % | 8.4 % | 0.1 % |
| MolLipo NULL | 79.6 % | 11.6 % | 8.5 % | 0.3 % |

全输入单元承担主要计算，partial-scope 单元贡献 4–34 %，无输入单元只承担常数项（约 0）。
激活恰为 0 的"死单元"数量为 0。隐藏单元**不被解释**为任何官能团。

---

## 7. 判断

预注册判据：只有 REAL 同时优于 BASE 和 NULL 才算探索信号；参考幅度 ZINC 0.003 MAE、
MolLipo 0.02 RMSE；用 final / last20 判断是否只是 best checkpoint 的偶然波动。

| 任务 | REAL vs BASE（best/final/last20） | REAL vs NULL | 结论 |
|---|---|---|---|
| ZINC | 更差 +0.0013 / +0.0015 / +0.0015 | 好 0.0001 / 差 0.0002 / 差 0.0003 | 无信号；两个投影臂都略差于不投影 |
| MolLipo | 差 0.0012 / 好 0.0090 / 好 0.0087 | 好 0.0007 / 好 0.0095 / 好 0.0092 | best 级无信号；收敛段方向为正但低于 0.02 |

对应预注册读法：
* **ZINC：REAL 优于 NULL 但不优于 BASE → 真实分组至多"减少约束损害"，没有推进预测**（best 级）；
  final / last20 上连这一点也不成立。
* **MolLipo：收敛段 REAL 同时优于二者，但幅度（0.009）低于参考阈值 0.02，且 best 级相反** →
  不足以认定为"值得进一步研究"，只记录为未决方向。
* 没有出现"REAL、NULL 均优于 BASE"的一般性稀疏收益；也没有出现"mask 退化为宽度缩减"。
* 两任务合计**没有达到实用改善** → 停止当前 scope projection 实现。

单 seed、且受 §5 的噪声下限限制，这些结论只用于路线筛选，不构成统计结论。不提出后续架构，
不追加实验。

---

## 8. 资源与交付

### 8.1 GPU 台账（`analysis/resource_ledger.json`，来源 `rr jobs`）

| 类别 | GPU·h |
|---|---|
| 正式训练（2 prefix + 6 arm，含首轮失败的尾部） | 1.784 |
| 门禁与 timing probe | 0.331 |
| 探针 / 状态查询 / 调试 | 0.021 |
| **合计** | **2.136** |

* 目标 2 h、硬上限 3 h → **GPU 2.14 h（超目标 0.14 h，硬上限内）**。
* 墙钟（首个到最后一个 `sfs-*` job）**2.09 h**，即**超出 2 h 硬上限约 5 分钟**；超出部分全部
  来自门禁容差/G10/CLI 的修复重跑。正式训练本身 09:58–11:03，约 1.09 h。
* 单臂实测（timing probe 投影）：ZINC 540 epoch ≈ 1 281 s；MolLipo 324 epoch ≈ 406 s。
  scope 开销（每步选择 + 置零）实测 ZINC 0.15 s/epoch（≈6 %，全臂 ~80 s）、
  MolLipo 0.014 s/epoch（≈1 %），未降低 dense FLOPs。

### 8.2 交付物

| 内容 | 路径 |
|---|---|
| 协议（事前冻结） | `PROTOCOL.md` |
| 配置（含派生组大小/槽位） | `configs/pilot_v0.json` |
| 门禁 | `results/gates/{gates.json,timing.json,G1..G10.json}`、`results/gates_attempt1_too_strict/` |
| 学习曲线 | `results/<task>/<arm>/curve.csv`（含 lr / grad norm / epoch 秒） |
| 逐分子预测 | `results/<task>/<arm>/{valid_best,valid_final,train_best}.npz` |
| mask / scope 记录 | `results/<task>/{real,null}/scope_keep_rows.npz`（逐 epoch keep_rows + 冻结 mask + 最终重推 mask）、`arm.json::scope_summary` |
| checkpoint provenance | `results/<task>/prefix/prefix.pt`、`<arm>/checkpoint_{best,final}.pt`；sha256 在 `arm.json::checkpoints` |
| 分析表 | `analysis/{main_metrics.csv,summary.json,scope_analysis.json,paired_deltas_*.json,base_vs_history.json,resource_ledger.json}` |
| 事故记录 | `ANOMALY.md`（G10 探针越界读取 test cache 的完整交代与修复） |
| 单元测试 | `tests/test_scope_rule.py`（12 项，CPU，无数据） |

### 8.3 代码与运行 provenance

| 阶段 | commit | 说明 |
|---|---|---|
| 协议 + 实现 | `7bd50ff9` | 协议、投影、门禁、训练、分析 |
| 门禁容差修复 | `48f3a7a9` → `1bdcb637` | 仅比较容差 / 调试开关 / replay 容差 |
| prefix + 首轮 arms | `1bdcb637` | ZINC 60 ep prefix、MolLipo 36 ep prefix、六臂前段 |
| 尾部 + epilogue | `3285534329` | `_epochs` 训练循环与 `1bdcb637` **逐字节相同**（diff 仅 epilogue / resume / 记录字段） |
| 最终门禁 | `d8e0fc75` | 10/10 PASS 的那次 run |

两任务的 prefix checkpoint sha256：ZINC `617a045e9489…`、MolLipo `7fca51b6a6b4…`（完整值在
`arm.json::init.prefix_checkpoint_sha256`）；三臂 fork 时 state hash 与 prefix 完全一致（六个臂都
验证 `fork_state_sha256 == prefix_state_sha256`，ZINC `4076cb155945…`、MolLipo `24f05554c30f…`），
因此三臂的唯一差别就是投影。

**产物冻结 commit：`8eeb9c58`**（本行由紧随其后的 doc-only 提交加入；完整序列
`git log --oneline -- tracks/structural-sufficiency/structural_function_scope_pilot_v0`）。

---

## 9. 不做的事

不提出后续架构，不追加实验，不在本轮基础上搜索稀疏率、分组方式、宽或 seed；不把本轮任何
隐藏单元解读为官能团或化学计算规律。

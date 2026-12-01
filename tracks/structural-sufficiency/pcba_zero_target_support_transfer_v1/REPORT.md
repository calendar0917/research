# REPORT — PCBA Zero-Target-Support Structural Transfer v1

Round: `pcba-zero-target-support-transfer-v1` · track `structural-sufficiency`
前序实验：`pcba_structural_identity_transfer_pilot_v0`（最终 commit `fb58098c673c`）
本轮协议/代码 commit：`f7bacb12557a` · 选择/资产 commit 与正式训练执行 commit：
`6098ff36e21c`（`zst-v1: fixed S2 bucket-14 block-2 holdout, zero-H target mask and asset identity`）
执行主机：`res`（`a100-2`，2×A100-SXM4-40GB，driver 550.163.01，torch 2.5.1+cu124）
数据：`ogbg-molpcba` 官方 Train 350,343 / Valid 43,793；Seed 0；Official Test 未访问。
本文件数字全部来自 `analysis/{valid_eval,analysis,checks,run_manifest}.json`、
`analysis/main_metrics.csv`、`analysis/per_task_metrics.csv`。

> **判定：`NO_CLEAR_ZERO_SUPPORT_TRANSFER`。**
> 干预、零目标支持、冻结和等价性 gate 全部通过；但在含 H 的 Valid 分子上，
> H-REAL 相对 H-NULL 的 macro AP 为 **−0.000063**，相对 H-ZERO 为 **−0.000264**。
> 真实来源结构知识没有产生可检测的额外预测增量。该结论只针对本轮的来源表示、
> 这一个 H block 和这个 16 任务面板。

---

## 0. 核心结果：四组 AP 与三个预定义对比

**PRIMARY set = 至少含一个 H 类型的 Official Valid 分子**（9,163 个，占 Valid 20.92%；
15 个可评分任务，task 116 因正例 15 < 20 被固定规则排除）：

| 模型（epoch 15） | PRIMARY macro AP | PRIMARY masked BCE | FULL Valid macro AP（16 任务） | FULL Valid macro AP（同 15 任务子集） |
|---|---:|---:|---:|---:|
| **H-REAL**（E_source 初始化，冻结 H 行） | **0.087266** | 0.096992 | **0.095658** | 0.100202 |
| **H-NULL**（H 行 = E_source[π]） | **0.087329** | 0.097002 | **0.095684** | 0.100256 |
| **H-ZERO**（H 行 = 0） | **0.087530** | 0.096914 | **0.095175** | 0.099716 |
| **H-TARGET**（E_init 初始化，冻结 H 行） | **0.085528** | 0.097163 | **0.091846** | 0.096133 |

三组零额外训练对照只替换 H 的 8 行 E；其余 708 行和读出层逐位相同。
H-REAL/H-NULL/H-ZERO 在整个目标训练 pool 和所有不含 H 的 Valid 分子上输出逐位相同。

**预定义对比（PRIMARY）**

| Contrast | macro AP Δ | 逐任务中位数 Δ | 改善 / 退化 / 持平 | leave-one-task-out macro 范围 |
|---|---:|---:|---:|---|
| H-REAL − H-NULL | **−0.000063** | +0.000062 | 9 / 6 / 0 | [−0.000194, +0.000066] |
| H-REAL − H-ZERO | **−0.000264** | +0.000298 | 10 / 5 / 0 | [−0.000546, +0.000436] |
| H-REAL − H-TARGET | **+0.001738** | +0.000698 | 10 / 5 / 0 | [+0.000893, +0.002408] |

判定门槛（预先固定）：两个对照 macro Δ ≥ 0.005、逐任务中位数 > 0、移除任一任务后
macro 仍 > 0。实际两个双对照 macro Δ 均为负/近零，LOTO 范围跨 0，因此不满足
`ZERO_SUPPORT_TRANSFER_PROMISING`；又因为 H-REAL 不优于 H-NULL，也不满足
`CORRECT_ALIGNMENT_WITHOUT_INCREMENT`。

H-REAL − H-TARGET 的正号来自 **非 H 行**的来源初始化：在不含 H 的 Valid 分子上
H-REAL = H-NULL = H-ZERO，而 H-TARGET 更低（0.097792 vs 0.101214，Δ=+0.003422）。
所以 +0.001738/+0.003813 是整体来源初始化的迁移，不是本轮要检验的
“零目标支持结构知识”的增量。

---

## 1. H 的选择（只用 Train 结构与原始 10% 预算）

候选 = 前序 S2 置换的 **全部完整多元素 block**，共 **76 个**（大小 3–9），不从 block
内挑结构、不新建置换。五个预定义条件全部满足的候选只有 **3 个**：

| bucket | block | |H| | M_H / Train | H mass 中位数（Train） | 条件4任务数 | 每类型最小 source support |
|---:|---:|---:|---:|---:|---:|---:|
| 13 | 4 | 7 | 0.136364 | 0.0526 | 13 | 10,084 |
| **14** | **2** | **8** | **0.187488** | **0.0536** | **15** | **19,337** |
| 15 | 5 | 4 | 0.248848 | 0.0625 | 16 | 39,825 |

选择规则：`|frac−0.20|` 最小。`14/2` 的距离为 0.012512，优于 0.048848 与 0.063636，
因此固定 **H = S2 bucket 14, block_index 2**，地址
`[205, 289, 319, 323, 428, 473, 485, 654]`（canonical keys
`[156070, 206480, 224516, 226430, 476020, 524516, 526520, 780566]`）。

全部 76 个候选的支持度、条件与选择结果保存在 `analysis/holdout_selection.json`
（含未通过候选）。21 个 block 的 `frac` ≥ 10%，其中 11 个因 `frac > 30%` 被淘汰；
在 10%–30% 区间的 10 个候选里，7 个因 H mass 中位数 < 5% 被淘汰，其余 3 个
通过全部条件。

### H 的可读结构定义与支持

`M_H` = 65,685 个 Train 分子（18.749%），Valid 中 9,163 个（20.923%）；
H 的 S2 occurrence mass 占分子的记录 S2 mass 的 Train 中位数 = **5.357%**，
Valid 中位数 = **4.918%**。

| S2 定义（root–bond–middle–bond–end:closure） | key | Train DF | Train source support | 新 mask 下 target support | 原预算 target support | Valid 含该类型分子 |
|---|---:|---:|---:|---:|---:|---:|
| `C-[SINGLE]-N-[SINGLE]-N:open` | 156070 | 20,549 | 20,535 | 0 | 14,203 | 3,589 |
| `C_aromatic-[AROMATIC]-C_aromatic-[SINGLE]-N_aromatic:open` | 206480 | 19,354 | 19,337 | 0 | 12,628 | 2,290 |
| `C_aromatic-[SINGLE]-N_aromatic-[AROMATIC]-C_aromatic:open` | 224516 | 19,746 | 19,729 | 0 | 12,800 | 2,478 |
| `C_aromatic-[AROMATIC]-N_aromatic-[SINGLE]-C_aromatic:open` | 226430 | 19,746 | 19,729 | 0 | 12,800 | 2,478 |
| `N-[SINGLE]-N-[SINGLE]-C:open` | 476020 | 20,549 | 20,535 | 0 | 14,203 | 3,589 |
| `N_aromatic-[SINGLE]-C_aromatic-[AROMATIC]-C_aromatic:open` | 524516 | 19,354 | 19,337 | 0 | 12,628 | 2,290 |
| `N_aromatic-[AROMATIC]-C_aromatic-[SINGLE]-S:open` | 526520 | 30,459 | 30,451 | 0 | 20,762 | 3,788 |
| `S-[SINGLE]-C_aromatic-[AROMATIC]-N_aromatic:open` | 780566 | 30,459 | 30,451 | 0 | 20,762 | 3,788 |

这 8 个有向 2 键路径实际上对应 4 个无向局部基序（C–N–N / N–N–C 及其芳香
C–N–C、N–C–S 变体）；它们是芳香/杂原子 2-hop 局部环境，source support 高，
但在新 mask 下 target support 严格为 0。

---

## 2. 零目标支持 mask 与训练 pool

从原始 10% 预算 `y`（373,828 个 observed cells）出发，对全部 65,685 个 `M_H`
Train 分子屏蔽 **全部 16 个任务标签**：

* 移除 **74,261** 个预算 cells（19.86%）；
* 新监督 **299,567** cells；
* target pool = **181,388** 个分子（至少一个剩余标签）；
* pool 中 H feature 出现次数：**0**（总量 0，最大值 0；含 H 分子数 0）；
* 每个 H 类型的“pool 中带目标监督的分子”支持数：**0**；
* 新 mask 下 pool 内 H occurrence 总数 0，`pool ⊆ Train`（Valid 行 0 个）；
* 全部目标实验共用同一个 `supervision_target_h.npz`，SHA256
  `cdab8ef4…`（见 `analysis/holdout_mask.json`）。

逐任务剩余正/负例（全部 ≥25 / ≥500）：

| task | 4 | 5 | 7 | 18 | 24 | 29 | 49 | 56 | 60 | 66 | 67 | 81 | 84 | 86 | 98 | 116 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| new pos | 33 | 356 | 127 | 169 | 544 | 62 | 1055 | 198 | 1569 | 77 | 303 | 552 | 227 | 90 | 78 | 118 |
| new neg | 11859 | 11392 | 11987 | 10905 | 16957 | 23261 | 22423 | 24862 | 19844 | 24698 | 22877 | 18268 | 22455 | 22969 | 21954 | 7298 |

mask 前 `M_H` 内的原预算支持（用于条件 4/5，不用于模型或 Valid 选择）：
task 66 内正例 9 个（因此条件 4 记为 15 个任务通过），其余 15 个任务内正例 18–429、
内负例 1,890–6,134。

---

## 3. 机制与资产核验（全部通过）

* 资产身份：21/21 gate 通过。CSR identity `b4434bf0…`、E_source `7743bdd3…`、
  E_init `97fe30b3…`、π `826894a5…`、E_null = E_source[π] `d605cba6…`、
  head init `0d98e31d…`、原始预算 rows `9f28c144…` 全部与前一 round manifest 一致。
* 冻结：`E_eff = E_frozen(buffer) + E_free(param)`；`E_free[H]` 初始化 0、
  每步梯度 0、每步后仍为 0；每个 epoch 和最终 checkpoint 的 `E_eff[H]` 与
  `E_source[H]`（H-REAL）或 `E_init[H]`（H-TARGET）逐位相同。
  `max_abs_frozen_grad = 0.0`，`max_abs_frozen_free_row = 0.0`。
* H 从未进入任何训练 batch（`h_feature_hits_in_batches = 0`）。
* H-REAL/H-NULL/H-ZERO：非 H 行与读出层逐位相同；H 行向量多重集 REAL = NULL；
  H 行 REAL = E_source[H]；ZERO 行精确为 0；π 在 H 上为无固定点双射。
* 训练函数等价：三者在 **181,388 个训练 pool 分子**上 logits 逐位相同；
  在 **34,630 个不含 H 的 Valid 分子**上 logits 逐位相同。
* 8 个代表性含 H 分子的 sparse EmbeddingBag 与 dense `X @ E` 独立核对：
  四个模型最大绝对差 1.43e−6–1.91e−6（< 1e−5）。
* 两条正式轨迹：相同 mask、相同 batch order（`382287cc…`）、相同 head init、
  相同 updates（2,670）、相同 pool（181,388）。
* 含 H 的 Valid 分子上，REAL 与 NULL 的预测确有实质差异：
  最大 |Δlogit| 0.613，平均 0.069，146,575 / 146,608 个 cells 不同。
  因此“无增量”不是干预没生效，而是干预后 AP 几乎不变。

`analysis/selftest.json`（GPU）与 `analysis/checks.json` 的 24 项 gate 全部为 true。

---

## 4. PRIMARY 逐任务结果

AP 与支持（PRIMARY，15 个任务进入 macro）：

| task | pos | neg | H-REAL | H-NULL | H-ZERO | H-TARGET | ΔREAL−NULL | ΔREAL−ZERO | ΔREAL−TARGET |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 25 | 5,920 | 0.0045 | 0.0044 | 0.0044 | 0.0043 | +0.0001 | +0.0001 | +0.0002 |
| 5 | 145 | 5,200 | 0.0840 | 0.0859 | 0.0825 | 0.0900 | −0.0019 | +0.0015 | −0.0060 |
| 7 | 83 | 6,410 | 0.0294 | 0.0308 | 0.0291 | 0.0270 | −0.0013 | +0.0003 | +0.0024 |
| 18 | 161 | 5,801 | 0.1065 | 0.1064 | 0.1082 | 0.0971 | +0.0001 | −0.0017 | +0.0094 |
| 24 | 433 | 6,430 | 0.2142 | 0.2142 | 0.2105 | 0.2218 | +0.0000 | +0.0037 | −0.0076 |
| 29 | 36 | 7,951 | 0.0063 | 0.0061 | 0.0060 | 0.0068 | +0.0001 | +0.0002 | −0.0006 |
| 49 | 486 | 6,998 | 0.1809 | 0.1815 | 0.1830 | 0.1744 | −0.0005 | −0.0020 | +0.0065 |
| 56 | 63 | 7,953 | 0.0568 | 0.0550 | 0.0545 | 0.0432 | +0.0018 | +0.0023 | +0.0136 |
| 60 | 704 | 6,330 | 0.3152 | 0.3148 | 0.3131 | 0.3103 | +0.0004 | +0.0021 | +0.0049 |
| 66 | 34 | 8,148 | 0.0673 | 0.0682 | 0.0774 | 0.0726 | −0.0008 | −0.0101 | −0.0052 |
| 67 | 99 | 7,404 | 0.0411 | 0.0403 | 0.0416 | 0.0368 | +0.0009 | −0.0005 | +0.0043 |
| 81 | 315 | 6,660 | 0.1326 | 0.1331 | 0.1323 | 0.1319 | −0.0005 | +0.0003 | +0.0007 |
| 84 | 90 | 7,515 | 0.0312 | 0.0310 | 0.0305 | 0.0308 | +0.0002 | +0.0006 | +0.0003 |
| 86 | 52 | 8,236 | 0.0291 | 0.0294 | 0.0303 | 0.0303 | −0.0003 | −0.0012 | −0.0012 |
| 98 | 34 | 8,196 | 0.0098 | 0.0090 | 0.0095 | 0.0054 | +0.0008 | +0.0003 | +0.0044 |
| 116* | 15 | 2,181 | 0.0143 | 0.0130 | 0.0142 | 0.0193 | +0.0014 | +0.0001 | −0.0050 |

\* task 116 因 PRIMARY 正例 15 < 20 未进入 macro，仅作支持不足的逐任务记录。

逐分子-任务配对 BCE（PRIMARY，observed cells；负值 = H-REAL 更好）：

| contrast | 正例 cells | 正例 mean / median ΔBCE | REAL 更好的正例比例 | 负例 cells | 负例 mean / median ΔBCE | REAL 更好的负例比例 |
|---|---:|---:|---:|---:|---:|---:|
| REAL − NULL | 2,775 | +0.004081 / +0.004089 | 44.97% | 107,333 | −0.000116 / −0.000058 | 57.74% |
| REAL − ZERO | 2,775 | +0.101857 / +0.084576 | 4.90% | 107,333 | −0.002553 / −0.000578 | 89.30% |
| REAL − TARGET | 2,775 | +0.135098 / +0.129660 | 25.80% | 107,333 | −0.003668 / −0.001044 | 73.95% |

正例上 H-REAL 的 BCE 反而更高（更差），负例上略低；AP 的排序层面几乎不变。
这与 macro AP 的“无增量”一致，说明不是少数正例被显著改善。

### 预定义 H mass 分层

| stratum | molecules | pos cells | neg cells | scorable tasks | H-REAL | H-NULL | H-ZERO | H-TARGET |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (0, 5%) | 4,589 | 1,512 | 52,810 | 13 | 0.114503 | 0.114273 | 0.114423 | 0.111838 |
| [5%, 10%) | 3,633 | 980 | 42,777 | 9 | 0.105278 | 0.105150 | 0.105474 | 0.102993 |
| ≥ 10% | 941 | 283 | 11,746 | 4 | SUPPORT_INSUFFICIENT（不报告 macro AP） | — | — | — |

`（0,5%）` 内 REAL−NULL = +0.000230（8 改善 / 5 退化）、REAL−ZERO = +0.000080
（5/8）；`[5%,10%)` 内 REAL−NULL = +0.000128（6/3）、REAL−ZERO = −0.000196（5/4）。
`≥10%` 只有 4 个任务达到 ≥20/≥20，按预先规则不估计 macro AP；未改变阈值或分组。

---

## 5. FULL Valid 与 NO-H Valid

| group | n mol | arm | macro AP（全部可评分任务） | macro AP（PRIMARY 15 任务子集） | masked BCE |
|---|---:|---|---:|---:|---:|
| FULL | 43,793 | H-REAL | 0.095658 (16) | 0.100202 | 0.087614 |
| FULL | 43,793 | H-NULL | 0.095684 (16) | 0.100256 | 0.087616 |
| FULL | 43,793 | H-ZERO | 0.095175 (16) | 0.099716 | 0.087596 |
| FULL | 43,793 | H-TARGET | 0.091846 (16) | 0.096133 | 0.088061 |
| NO-H | 34,630 | H-REAL | 0.101214 (16) | 0.105886 | 0.084802 |
| NO-H | 34,630 | H-NULL | 0.101214 (16) | 0.105886 | 0.084802 |
| NO-H | 34,630 | H-ZERO | 0.101214 (16) | 0.105886 | 0.084802 |
| NO-H | 34,630 | H-TARGET | 0.097792 (16) | 0.102263 | 0.085332 |

* FULL 上 REAL−NULL = −0.000026，REAL−ZERO = +0.000483，REAL−TARGET = +0.003813。
* NO-H 上 REAL/NULL/ZERO 完全相同（0 差异），REAL−TARGET = +0.003422。
* FULL 的 REAL−ZERO 正号只可能来自含 H 分子（NO-H 上两者逐位相同）。FULL 的
  15 任务子集为 0.100202 vs 0.099716（Δ = +0.000486），因为该 macro 的分母是
  全部 43,793 个 Valid 分子；而 PRIMARY（9,163 个含 H 分子）上同一对比为
  −0.000264。主判定使用 PRIMARY，结论不变；task 116（PRIMARY 支持不足）只影响
  FULL 的 16 任务数字。

---

## 6. 六个问题的回答

### Q1. 是否真实实现“目标结构支持为零”？

**是。** 65,685 个 `M_H` Train 分子的全部 16 任务标签被移除（74,261 cells）；
181,388 个 pool 分子中 H feature 出现总次数 = 0；8 个 H 类型在 pool 中的
target-supervised support 均为 0；Valid 行不在任何训练 tensor 中。
冻结机制在每步、每 epoch 和最终 checkpoint 上都逐位成立（`max_abs_frozen_grad=0`、
`max_abs_frozen_free_row=0`）。

### Q2. 正确来源知识是否优于错误对应？

**没有。** PRIMARY macro AP：H-REAL 0.087266 vs H-NULL 0.087329，
Δ = **−0.000063**；中位数 +0.000062；9/15 任务改善、6 退化；LOTO 跨 0
[−0.000194, +0.000066]。在含 H 的分子上，真实身份对应没有带来比“同一 block
内的来源行随机重排”更好的排序。

### Q3. 正确来源知识是否优于不使用这些知识（置零）？

**没有。** H-REAL 0.087266 vs H-ZERO 0.087530，Δ = **−0.000264**；
中位数 +0.000298；10/15 改善、5 退化；LOTO [−0.000546, +0.000436]。
置零在正例 BCE 上还明显更好（ΔBCE +0.1019），说明来源 H 行在这个读出层下
更像噪声/偏移而不是可用的结构知识。

### Q4. 是否改善了独立目标模型预测？

**整体迁移有正号，但不是零目标支持结构的贡献。**
H-REAL − H-TARGET（PRIMARY）= +0.001738（median +0.000698，10/15 改善，
LOTO [+0.000893, +0.002408]）；FULL = +0.003813。可是在不含 H 的 Valid 上
H-REAL/NULL/ZERO 完全相同，而 H-TARGET 低 0.003422——正号来自其余 708 行
（以及 H 行之外的初始化轨迹），不是 H 行。H-REAL − H-NULL ≈ 0 说明本轮
“零目标支持结构知识”的增量不可检测。

### Q5. 收益覆盖多少任务和分子？

* PRIMARY 覆盖 9,163 个含 H 分子（Valid 的 20.92%）、2,775 个正例 cells、
  107,333 个负例 cells、15 个可评分任务。
* 相对 NULL：9/15 任务改善，逐任务中位数 +0.000062，macro −0.000063。
* 相对 ZERO：10/15 改善，中位数 +0.000298，macro −0.000264。
* 相对 TARGET：10/15 改善，中位数 +0.000698，macro +0.001738。
* 分层：`(0,5%)` 与 `[5%,10%)` 的 REAL−NULL/REAL−ZERO 都在 ±0.0003 内；
  `≥10%` 组支持不足（4 个任务），无法给出 AP。
* 逐任务最大负项：REAL−ZERO 的 task 66（−0.0101）、49（−0.0020）、18（−0.0017）；
  最大正项：24（+0.0037）、56（+0.0023）、60（+0.0021）。没有任何单任务主导
  双对照的正结果。

### Q6. 存在什么执行偏差和科学限制？

* **单 seed、单模型、单 H**：没有重复 seed 或置信区间；16 个任务上的 AP 差异
  在 1e−4 量级，不能做显著性主张。
* **零目标支持是“冻结行 + 零-shot 读出”**：目标 head 从未在含 H 的特征上训练过。
  因此本轮检验的是“来源学到的 H 行能否被一个只见过非 H 结构的目标读出层直接使用”，
  不是“如果 H 有目标监督，模型能学到什么”。这是协议要求的设计，但限制了外推。
* **来源表示本身很弱**：前序 SOURCE 仅 8 epochs、90 个任务、单一 716-d 线性结构层；
  前序 source macro AP 0.076（自身 panel，constant prevalence 0.026）。H 行冻结
  自这个表示，不能代表更强的来源模型。
* **H 是 1 个 S2 block（8 个有向 2-hop 路径 ≈ 4 个无向局部基序）**，不是全部结构知识；
  结论只针对该 block 和 16 任务面板。
* **H 选择用到了原始 10% 预算标签**（条件 4/5 的 in/out 正负例计数）；这是协议允许且
  预先固定的，选择不使用 Valid、不使用模型误差/预测/历史增益。但它确实让 H 的
  可行性依赖预算标签分布，而不是纯结构统计。
* **PRIMARY 排除 task 116**（正例 15 < 20）；这是模型无关的支持规则，FULL 仍报告
  全部 16 任务。若把 116 纳入会改变 macro 数值（FULL REAL−ZERO 转正），但不会
  改变双对照结论。
* **执行顺序披露**：协议和代码在 `f7bacb12557a` 冻结提交；随后在本地 CPU 上完整
  跑过一次相同 pipeline 作为机械校验（结果与 GPU 正式运行到小数点后 6 位一致），
  本地输出在远程运行后被覆盖。没有据此修改任何阈值、H、代码或评分规则。
* **部署细节**：`rr deploy` 首次因远端未跟踪的 `analysis/` 文件与新增已跟踪文件冲突
  而中止；清理的仅是远端生成的未跟踪 analysis 文件（内容与随后提交的选择文件一致，
  cache 未动），随后从 `f7bacb` 增量部署到 `6098ff36`。`run.json`/manifest 中
  `git_dirty: true` 是远端 checkout 里 cache/analysis 未跟踪文件造成的；被跟踪的
  代码树在部署时是干净的（`rr` 强制该条件）。
* **正式轨迹只有两条**：H-REAL 与 H-TARGET；H-NULL/H-ZERO 是从 H-REAL epoch15
  确定性派生，未训练。没有 ensemble、teacher、distillation 或残差模型。
* 主评价 macro AP 只在 15 个 ≥20/≥20 任务上；`≥10%` stratum 的支持不足，按规则
  不报告 macro AP。

---

## 7. 执行资源与墙钟

| 项目 | 值 |
|---|---|
| 正式训练 | H-REAL 21.64 s（GPU0） / H-TARGET 21.27 s（GPU1），各 2,670 updates |
| 评价（含变体构建与分析） | 1.94 s（GPU0） |
| GPU 总秒数 | 44.84 s |
| **A100 GPU-hours** | **0.01246**（预算 0.5） |
| 实验墙钟（prep 完成到 analysis 完成） | 497 s ≈ 8.3 min（目标 30–45 min，上限 60 min） |
| 远端 prep | 26.7 s，40 workers |
| 峰值 GPU 显存 | 24,656,896 bytes ≈ 23.5 MiB |
| 执行 regime | `res` / `a100-2` / driver 550.163.01 / torch 2.5.1+cu124 / CUDA 12.4 |
| 正式训练 commit | `6098ff36e21c5693e15c8c684ced41b2aeabe62c` |

训练曲线（masked BCE，epoch 1 → 15）：
H-REAL 0.209699 → 0.067224；H-TARGET 0.258516 → 0.067822。
非 H 行相对变化：H-REAL `‖ΔE_free‖/‖E_free,0‖ = 0.757`，
H-TARGET `= 1.647`。两条轨迹都实际更新了 708 个自由行和读出层。

---

## 8. 判读

**`NO_CLEAR_ZERO_SUPPORT_TRANSFER`**。

支持足够（15/15 个主任务可评分）、干预有效（H 行确实不同）、机制 gate 全过，
但 H-REAL 相对 H-NULL 和 H-ZERO 都没有正向 macro 增量；逐任务中位数虽略正，
macro 为负且 leave-one-task-out 跨 0。按预先固定的 0.005 双对照门槛，不能称为
正迁移，也不能称为“正确对应但没有增量”（因为 REAL 也不优于 NULL）。

本轮**不能**推断：
* 所有结构知识都不可迁移；
* 来源任务监督对目标预测无用（H-REAL 确实优于 H-TARGET，但增益来自非 H 行）；
* 换一个更强的来源表示、更多 epochs、不同结构 block 或允许 H 参与目标训练会得到
  同样结论。

它只说明：在当前这个 8-epoch 来源表示、这个 8 类型 S2 block、这个冻结行零-shot
读出协议和 16 任务面板下，真实来源结构身份没有产生可检测的额外 AP 增量。

---

## 9. 交付与复现

保留文件：

* `PROTOCOL.md`, `REPORT.md`
* `analysis/holdout_selection.json`（76 候选 + 固定选择）、`holdout_mask.json`、
  `holdout_mask.npz`、`asset_identity.json`、`prep_identity.json`、
  `permutation_identity.json`
* `analysis/valid_eval.json`、`analysis/analysis.json`、`analysis/checks.json`、
  `analysis/run_manifest.json`、`analysis/main_metrics.csv`、
  `analysis/per_task_metrics.csv`、`analysis/variant_audit.json`、`selftest.json`
* `analysis/pred_{H_REAL,H_NULL,H_ZERO,H_TARGET}_valid_aligned.npz`
* `runs/H_REAL/{ckpt_epoch01,05,10,15,final}.pt`、`run.json`
* `runs/H_TARGET/{...}`、`runs/H_NULL/final.pt`、`runs/H_ZERO/final.pt`、
  `runs/variants.json`
* `code/*.py`、`tests/test_zst_core.py`

复现命令（在提交 `6098ff36` 的 checkout 上）：

```bash
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_prep.py --workers 40
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_train.py --mode selftest --device cuda:0
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_train.py --mode train --arm H_REAL   --device cuda:0
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_train.py --mode train --arm H_TARGET --device cuda:0
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_train.py --mode variants
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_evaluate.py --device cuda:0
python tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/code/zst_analyze.py
```

本地测试：`python -m pytest -q tracks/structural-sufficiency/pcba_zero_target_support_transfer_v1/tests`
（7 passed）。

**最终 commit SHA**：正式产物与报告 commit = `58d1a5da9ccda9088371687a37dbd2df409c1988`。紧随其后的
元数据 commit（HEAD）更新本行并修正一处候选计数表述，不改变任何实验数字、
判读或结论；交付消息中同时给出该 HEAD 的 SHA。

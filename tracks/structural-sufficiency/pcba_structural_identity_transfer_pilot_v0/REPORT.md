# REPORT — PCBA Structural Identity Transfer Pilot v0

Round: `pcba-structural-identity-transfer-pilot-v0` · track `structural-sufficiency`
训练执行 commit：`5181c99d75a4`（正式四组训练）· 分析/报告 commit：`bfa5c8489ae8`
执行主机：`res`（`a100-2`，2×A100-SXM4-40GB，driver 550.163.01，torch 2.5.1+cu124）
数据：`ogbg-molpcba` 官方 Train 350,343 / Valid 43,793；Seed 0；Official Test 未访问。
本文件所有数字均由 `analysis/valid_eval.json`、`analysis/analysis.json`、
`analysis/main_metrics.csv`、`analysis/per_task_metrics.csv` 直接产生。

---

## 0. 核心结果表

| Arm | Params | Epochs | Train labels used | Valid macro AP | High-support AP | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| SOURCE | 103,708 | 8 | 18,918,239 | 0.07648 | n/a¹ | 0.0064 |
| TARGET | 93,792 | 15 | 373,828 | 0.10283 | 0.10283 | 0.0072 |
| REAL | 93,792 | 15 | 373,828 | 0.10643 | 0.10643 | 0.0071 |
| NULL | 93,792 | 15 | 373,828 | 0.10306 | 0.10306 | 0.0068 |

¹ SOURCE 只在它自己的 90 任务 source panel 上评价（macro AP 0.07648，constant-prevalence
0.02582），目标面板的 high-support 子集定义不适用于它。三组目标臂在 16 个目标任务上的
constant-prevalence AP 为 0.02312。high-support 子集 = Valid 正例 ≥ 20 且负例 ≥ 20，
本轮 16 个任务全部满足，因此 high-support AP 与全 panel macro AP 相同（TARGET/REAL/NULL：
0.10283 / 0.10643 / 0.10306）。GPU-hours 为四个正式组的实际训练秒数之和（98.94 s）。

**预定义对比**

| Contrast | macro AP Δ | per-task median Δ | 改善/退化任务数 | leave-one-task-out macro 范围 |
|---|---:|---:|---:|---:|
| REAL − TARGET | **+0.003595** | +0.002174 | 12 / 4 | [+0.002918, +0.003978] |
| REAL − NULL | **+0.003370** | +0.001083 | 10 / 6 | [+0.002655, +0.003774] |
| NULL − TARGET | +0.000225 | +0.001099 | 10 / 6 | [−0.000083, +0.000761] |

任务重采样区间（仅任务间变异，不是独立 seed 置信区间）：REAL−TARGET [0.00145, 0.00587]，
REAL−NULL [0.00093, 0.00598]。

**Decision label：`INCONCLUSIVE`**（机械 first-match 级联给出 `NO_USEFUL_TRANSFER_SIGNAL`；
见 §8）。核心事实：REAL 在 8 项"排序/稳健性"条件上全部为正，但两个 macro Δ 都低于预先固定的
0.005 实用阈值。

---

## 1. 七个问题

### Q1 来源任务是否确实学到了具有预测价值的表示？

**Observation.** SOURCE（90 个来源任务、19.0 M 个真实 observed 标签、8 epochs、2,736 updates）
在自己的 Valid source panel 上 macro AP = **0.07648**，同 panel constant-prevalence AP =
0.02582，**margin +0.05066**（门槛 ≥ 0.02 通过）；89/90 个任务可打分。训练 BCE 由 0.1946 降至
0.0412；`E` 从初始到最终 `‖ΔE‖/‖E0‖ = 2.00`。`analysis/selftest.json` 与
`analysis/analysis.json.provenance_checks` 显示 E 与读出层都实际被更新。

**Interpretation.** 在本轮这个刻意极小的模型与 8 epochs 预算下，来源任务监督确实产生了可预测的
结构读出；"来源监督有效"这一前提成立，后续的 NULL/TARGET 对比不是建立在未训练的噪声矩阵上。

**Limitation.** 该门槛只用于排除"明显没学到"，不证明 `E` 学到的是可迁移的化学结构知识；source
macro AP 的绝对水平很低，且**不能**与历史 128 任务全标签 AP 作性能排名（任务子集、
标签量、模型、配方都不同）。

### Q2 REAL 是否超过 TARGET？

**Observation.** macro AP 0.10643 vs 0.10283，Δ = **+0.003595**；逐任务中位数 +0.002174；
12/16 任务改善、4 退化；leave-one-task-out 的 macro Δ 全部为正
[+0.002918, +0.003978]；高支持子集 Δ = +0.003595（16/16 任务入选）。任务重采样区间
[+0.00145, +0.00587]（仅任务间变异诊断）。

**Interpretation.** 真实结构身份对齐的初始化与目标 AP 之间存在**方向一致、跨任务稳健但幅度小**的
正相关；幅度低于本轮预设的 0.005 实用阈值，因此不能称为"有实用价值的迁移"。

**Limitation.** 单 seed；0.003 量级的差异、16 个任务、Valid 正例 82–2,537；没有任何统计显著性
主张。区间只是任务间重采样，不能解释为对独立任务总体的推断。

### Q3 REAL 是否超过 NULL？

**Observation.** macro AP 0.10643 vs 0.10306，Δ = **+0.003370**；中位数 +0.001083；10/16 改善、
6 退化；leave-one-task-out 全部为正 [+0.002655, +0.003774]；high-support Δ 同为 +0.003370。
作为对照，NULL − TARGET = +0.000225，其 leave-one-task-out 区间跨 0
[−0.000083, +0.000761]。NULL 干预强度：**99.16% 的类型地址被移动（710/716）**，
**99.01% 的已收录 Train occurrence mass**、**100% 的已收录 S2 occurrence mass** 被移动
（门槛 70%/50% 均通过），DF 桶、family、row-norm 多重集、Frobenius norm 全部保持，
同步列重排后 source forward 输出一致。

**Interpretation.** 在匹配的随机结构对应（同样的来源知识、同样的地址统计、同样的干预强度）下，
收益基本消失（+0.0002，跨 0），而真实对应保持 +0.0034。这说明"结构地址与化学身份的真实对应"
本身承担了这部分增量，而不是来源任务的标签统计或一般的预训练式初始化。

**Limitation.** NULL 只破坏"地址—身份对应"；REAL 与 NULL 仍然共享来源标签带来的通用收益
（例如 `E` 的行空间整体被推向更可用的尺度）。本轮没有把"通用收益"和"身份特异性收益"完全
正交化，也没有机制层面的证据。

### Q4 收益是否由少数任务、低支持任务或近重复任务驱动？

**Observation.**
- 逐任务：REAL−TARGET 在 12/16 任务为正，最大提升在 task 66 (+0.01375)、56 (+0.01092)、
  49 (+0.00922)、60 (+0.00767)、5 (+0.00762)；4 个任务退化为 29 (−0.00216)、116 (−0.00187)、
  84 (−0.00147)、4 (−0.00004)。移除任意单一任务后的 macro Δ 仍在 [+0.00292, +0.00398]，
  即没有单任务主导。
- 低支持任务：目标面板的入选门槛（Train 正例 ≥500、负例 ≥5,000）与 Valid high-support 门槛
  （≥20/≥20）使得 16/16 任务都是高支持任务（Valid 正例最少 82、负例最少 11,304）；
  低支持任务根本不在面板内，因此不存在"低支持驱动"的通道。
- 近重复：来源面板先用 10% 目标预算标签做近重复筛除，**排除 7 个来源任务**
  （26、35、36、48、51、118、122，理由为 joint positive ≥20 且 Jaccard ≥0.5 或 |φ| ≥0.8；
  例如 task 26 对 target 24：joint positive 623、Jaccard 0.710、|φ| 0.829）。task94 在目标
  与来源两侧都被排除；16 个目标任务不含 93/94。1,552 个 target–source 对全部记录，
  其中 247 对为"joint positive <20 或共同观测过少"的不可判定对（保留在来源面板中并记录）。

**Interpretation.** 这是一个宽基、幅度小的整体位移，而不是单任务或近重复任务伪影；任务间异质性
（±0.014）远大于 macro 位移本身。

**Limitation.** 4 个任务退化，说明该信号在任务层面并不普遍；单 seed 无法判断任务排序是否稳定。
近重复筛除只针对"正例集合高度重合"，不是生物学独立性证明。

### Q5 REAL 在 TARGET-RARE 分子上的表现如何？

**Observation.** 预定义"来源充分支持、目标稀有"的 S2 类型（source-support ≥20 且
target-support <5）每个目标任务有 **78–166** 个（16 个目标全部共有的有 46 个）。首个示例
（task 5）为 `C-[SINGLE]-C-[SINGLE]-O:closure`（source-support 193，target-support 4）。
Valid 分子中"稀有类型 S2 occurrence mass 占比 ≥10%"的分子每任务 **38–122** 个，
16 任务合计 **1,131 个分子、10 个正例、591 个负例**（单任务最多 2 个正例）。按预先固定的
"该组至少 20 正例且 20 负例才进入 macro 平均"规则，**0/16 个任务可打分**，因此预定义子组
AP 宏平均不可估计。作为参照，`OTHER` 组（占比 <10%，含 0）覆盖 699,557 个任务-分子对、
16/16 任务可打分，其 REAL−TARGET = +0.003662、REAL−NULL = +0.003392，与全 panel 几乎相同。
没有已收录 S2 occurrence 的分子数为 0。

**Interpretation.** 在固定的 10% 标签预算下，"目标监督不足但来源有支持"的分子在 Valid 上只有
约 2.6%，正例只有 10 个，**本轮无法回答 Q5**——这是预算/设计层面的功效不足，不是"没有效果"的
证据。

**Limitation.** 阈值（20 / 5 / 10%）按要求冻结，未作任何事后调整；因此本轮不给出该子组的
AP 结论，也不据此推断"未见复杂结构组合上的泛化"。

### Q6 是否存在影响科研结论的执行问题？

**Observation.** 全部身份与真实性 gate 通过（详见 §5）。发现并处理的问题：
1) 初次 NULL 审计里"同步列重排应复现 source forward"这一**检查公式**写成了逆置换
   （`X_perm[:, π] = X`），返回 false；修正为 `X_perm = X[:, π]` 后为 true，
   且 π 与 `E_null` 的 SHA256 **未改变**（`826894a5…`、`d605cba6…`），说明只是审计代码错误，
   训练用的干预矩阵完全没变。
2) 第一次 GPU1 smoke 以 `cuda:1` 启动失败（`invalid device ordinal`）：`rr` 的 `res-gpu1` pool
   用 `CUDA_VISIBLE_DEVICES` 只暴露 1 张卡，进程内可见索引是 0。改用 `cuda:0` 重跑 smoke 成功；
   正式训练也是各自 pool 内的 `cuda:0`（两个进程、两张物理卡，`analysis/run_manifest.json`
   记录 `device: cuda:0` 属正常）。
3) 训练完成后为落实协议 §13 末段的"介于判读之间时使用 `INCONCLUSIVE`"规则，改动并重跑了
   **分析脚本**（不重训、不改阈值）；`analysis.json` 同时保留 `mechanical_cascade_label`。
4) `git_dirty: true` 出现在 `prep_identity.json` / `run_manifest.json`：远端 checkout 里只有
   生成的 `analysis/` 未跟踪目录（`git status --porcelain` 仅 1 行），跟踪文件干净；
   `rr deploy` 本身拒绝对 dirty 的 tracked 树部署。
5) 结构词表远低于容量上限（A 16、S1 131、S2 569，D=716），因此**不存在"已见但被截断"的类型**
   （`n_truncated = 0`）；未收录类型全部走 unrecorded occurrence 辅助统计
   （Train：S1 202 次、S2 1,210 次；Valid：S1 86 次、S2 574 次）。
6) 没有 scaffold 身份资产：`mapping/mol.csv.gz` 对 `ogbg-molpcba` 直接包含任务标签列，按边界
   规定**未打开**；因此只做了官方 SMILES 的 canonical 分子身份核验（Train/Valid 内部与跨划分
   重复均为 **0**），**未完成独立 scaffold 审计**，报告中不作此宣称。

**Interpretation.** 没有发现会推翻主对比的执行/数值问题；主结论的不确定性来自统计功效
（单 seed、效应量低于阈值、稀有子组不可估计），而不是缓存、标签对齐或训练真实性。

**Limitation.** 结构身份是"相对历史缓存离散属性规范无碰撞"（EXACT），不是包含全部 OGB 属性的
FULL identity。

### Q7 本轮支持哪个预定义 decision label？

**`INCONCLUSIVE`。** 10 项预定义条件中 8 项为真、2 项（两个 0.005 幅度阈值）为假：

| 条件 | 结果 |
|---|---|
| REAL−TARGET macro AP ≥ 0.005 | **false** (+0.003595) |
| REAL−NULL macro AP ≥ 0.005 | **false** (+0.003370) |
| REAL−TARGET high-support Δ > 0 | true (+0.003595) |
| REAL−NULL high-support Δ > 0 | true (+0.003370) |
| REAL−TARGET per-task median > 0 | true (+0.002174) |
| REAL−NULL per-task median > 0 | true (+0.001083) |
| REAL−TARGET leave-one-task-out 全正 | true [+0.002918, +0.003978] |
| REAL−NULL leave-one-task-out 全正 | true [+0.002655, +0.003774] |
| 来源学习有效性 | true（margin +0.05066） |
| NULL 干预有效性 | true（mass 99.01%，S2 mass 100%） |

机械 first-match 级联（先判 `REAL−TARGET ≥0.005`）会给出 `NO_USEFUL_TRANSFER_SIGNAL`；但协议
§13 明确要求"结果介于判读之间时报告完整数值并使用 `INCONCLUSIVE`，不要强行选择正面结论"。
本轮处于"A 的全部排序条件成立、但幅度不达 0.005"的中间态，故取 `INCONCLUSIVE`。

**Observation.** REAL 同时优于 TARGET 与 NULL，且这种排序在 high-support、逐任务中位数、
leave-one-task-out 三种稳健性视角下都成立；但两个 macro Δ 都约为 0.0035，低于预先固定的实用阈值。

**Interpretation.** 不能宣称 `IDENTITY_TRANSFER_PROMISING`（幅度不足、单 seed）；也不能宣称
`NO_USEFUL_TRANSFER_SIGNAL`（这等于说没有信号，与 8 项一致性条件不符）。
**Limitation.** 0.005 是资源决策阈值而非统计显著性标准；本轮无法区分"真实但很小的效应"与
"单 seed 波动"。

---

## 2. 逐任务与学习曲线

逐任务 AP、三组差值、以及 TARGET-RARE / OTHER 子组计数见
`analysis/per_task_metrics.csv`。要点：

| task | Valid pos/neg | AP TARGET | AP REAL | AP NULL | REAL−TARGET | REAL−NULL |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 82 / 25,338 | 0.00784 | 0.00780 | 0.00690 | −0.00004 | +0.00090 |
| 5 | 629 / 21,486 | 0.13494 | 0.14255 | 0.13966 | +0.00762 | +0.00289 |
| 7 | 360 / 25,760 | 0.04495 | 0.04559 | 0.04626 | +0.00064 | −0.00067 |
| 18 | 513 / 23,504 | 0.12730 | 0.12850 | 0.11947 | +0.00119 | +0.00902 |
| 24 | 1,277 / 28,973 | 0.21704 | 0.21837 | 0.21983 | +0.00132 | −0.00146 |
| 29 | 86 / 33,215 | 0.00856 | 0.00640 | 0.00650 | −0.00216 | −0.00010 |
| 49 | 1,976 / 30,638 | 0.22840 | 0.23762 | 0.22352 | +0.00922 | +0.01410 |
| 56 | 418 / 35,231 | 0.07641 | 0.08733 | 0.07696 | +0.01092 | +0.01037 |
| 60 | 2,537 / 27,534 | 0.36360 | 0.37127 | 0.36756 | +0.00767 | +0.00372 |
| 66 | 204 / 35,150 | 0.07199 | 0.08574 | 0.07322 | +0.01375 | +0.01252 |
| 67 | 537 / 32,933 | 0.05846 | 0.06056 | 0.06150 | +0.00210 | −0.00094 |
| 81 | 1,291 / 28,789 | 0.14787 | 0.15012 | 0.14885 | +0.00224 | +0.00127 |
| 84 | 475 / 33,541 | 0.06865 | 0.06718 | 0.06987 | −0.00147 | −0.00270 |
| 86 | 277 / 37,438 | 0.05547 | 0.05798 | 0.05243 | +0.00251 | +0.00555 |
| 98 | 172 / 35,621 | 0.00743 | 0.01129 | 0.01109 | +0.00386 | +0.00020 |
| 116 | 123 / 11,304 | 0.02638 | 0.02451 | 0.02526 | −0.00187 | −0.00074 |

学习曲线（Validity macro AP，只为诊断，不做 checkpoint 选择）：

| arm | epoch 1 | epoch 5 | epoch 10 | epoch 15（固定主结果） |
|---|---:|---:|---:|---:|
| TARGET | 0.04181 | 0.08497 | 0.09913 | 0.10283 |
| REAL | 0.04871 | 0.08963 | 0.10326 | 0.10643 |
| NULL | 0.04338 | 0.08657 | 0.09985 | 0.10306 |

REAL 的优势从 epoch 1 就存在（+0.0069 vs TARGET），此后逐步收窄到 +0.0036；NULL 相对 TARGET
在整个过程中都只有 +0.001 量级。三组 Train masked BCE（最终）：TARGET 0.06943 / REAL 0.06877 /
NULL 0.06929。

---

## 3. 结构与资产身份（摘要）

* 官方划分逐 split 重算 SHA256 与历史 `pcba_split.json` 一致；437,929 行互不重叠、覆盖全集；
  Train/Valid 行重叠 **0**。
* 标签工件 SHA256 = `5c3b5fbe…d5027d01`（与历史记录一致）；Test 行全 NaN（仅检查 NaN），
  Train observed 27,162,842 格、Valid 3,477,656 格；取值仅 {0,1}。
* 缓存 `gids == arange(437929)`（cache row == OGB row），指针/形状自洽；`labels_present=false`；
  feature spec hash `7270f767…a515ee` 匹配历史 `lipo_v1`。
* 结构预检（仅 Train+Valid 行）：S1 总量 = 2×bonds；S2 逐原子 `Σ_{w∈N(v)}(deg(w)−1)` 恒等式
  0 个失配；code 取值域合法（`nbr_code<80`、`path_cat<400`、`path_end63<80`、closure∈{0,1}）；
  `path_end63//5` 与 `path_end` 原子类一致；100 个 Train 分子用 **独立重枚举**（仅用
  `bond_index/bond_type/atom_type`，不读历史记录数组）得到完全相同的 A/S1/S2 多重集与逐根计数；
  记录顺序置换不改变计数容器。历史轮已对 64 行做过上游 SMILES 重枚举对照
  （`feature_cache_audit.json`），本轮引用其哈希。
* 词表（Train DF）：A 16/16；S1 DF≥10 保留 131/176（45 个未见类型）；
  S2 DF≥10 保留 569/810（241 个未见类型）；**无截断**。Train occurrence mass 覆盖：
  A 1.000000、S1 0.999990、S2 0.999955；Valid 覆盖：A 1.0、S1 0.999967、S2 0.999842。
  D = 716，`E: [716,128]`。
* 辅助 5 维按 Train 拟合标准化；`unrecorded_A` 为 Train 零方差列，按规则使用 scale 1。
* 目标标签预算：每任务 `floor(0.1·n_pos)` + `floor(0.1·n_neg)`，行号与 SHA256 记录在
  `analysis/label_budget.json` 与 `analysis/label_budget_rows.npz`；16 任务合计 373,828 格
  （7,166 正 / 366,662 负），涉及 225,616 个不同 Train 分子。三组目标臂的 mask/输入/
  batch order（`aa2f408a…`）/更新步数（3,315）逐项相同。

---

## 4. 预定义结构支持分析（数值）

| group | 任务覆盖 | 分子（任务-分子对） | 正例 | 负例 | REAL−TARGET | REAL−NULL |
|---|---:|---:|---:|---:|---:|---:|
| TARGET-RARE（ratio ≥10%） | 0 / 16 | 1,131 | 10 | 591 | 不可估计 | 不可估计 |
| OTHER（ratio <10%） | 16 / 16 | 699,557 | — | — | +0.003662 | +0.003392 |
| 无已收录 S2 occurrence | — | 0 | — | — | — | — |

`OTHER` 的 REAL−TARGET 中位数 +0.002252、10/16 改善；与全 panel 的 +0.003595 同量级——
这是预期的，因为全 panel 99.7% 的分子落在 OTHER。TARGET-RARE 子组由于每任务最多 2 个正例，
按冻结规则不产生任何子组 AP。该负结果（不可估计）**不**能解释为"稀有结构上没有收益"。

---

## 5. 训练真实性核验

| # | 检查 | 结果 |
|---|---|---|
| 1 | SOURCE 的 supervision 不含任何 target 任务列；task94 两侧均无 | true |
| 2 | T/R/N 共用同一 supervision 文件（mask 完全一致），`target_budget_per_task_matches` | true |
| 3 | T/R/N 共用同一结构 CSR（`struct_csr.npz` 一个文件，SHA256 记录在 prep manifest） | true |
| 4 | 目标读出初始张量逐 tensor 一致（xavier seed0） | true |
| 5 | REAL 载入最终 `E_source`（`7743bdd3…` = SOURCE final E）；NULL 载入 `E_source[π]`（`d605cba6…`，π=`826894a5…`） | true |
| 6 | NULL 只重排地址：bijection/无固定点（除 6 个单例）/family 不混/DF 桶保持/行多重集与 Frobenius 一致/同步列重排复现 forward | true |
| 7 | 训练器实际更新 E 与读出层（首步 Δmax≈1.03e-4 = warm-up LR 量级；E 相对变化 0.87–2.00） | true |
| 8 | 缺失标签不进 BCE（对照独立参考实现；NaN 单元格改动不改变损失；空 mask 不产生监督） | true |
| 9 | 相同权重下 train/eval forward 逐位一致；EmbeddingBag 与 dense matmul 相对差 1.4e-7 | true |
| 10 | checkpoint 保存/重载后 Valid 预测逐位复现（T/R/N 三组均为 true） | true |
| 11 | 评价协议交叉核对：OGB `Evaluator('ogbg-molpcba')` 与 sklearn 逐任务 AP 宏平均差 0–1.4e-17 | true |

其余已记录事实：模型只有 `E` 与 `Linear(133→n_task)`（无 hidden/attention/gate/GNN/dropout/norm）；
优化器每组新建（初始 state 为空）；only `E_source` 被迁移，来源输出头/optimizer/scheduler 未迁移；
GPU 峰值显存 25 MB；64 位 SHA256 见 `analysis/run_manifest.json`。

---

## 6. 执行事实、时间与 GPU

| 阶段 | 时间（本地） | 用时 | 备注 |
|---|---|---:|---|
| prepare（asset verify / panel / vocab / CSR / supervision） | 14:01:33–14:02:01 | 28 s | 40 workers，只读历史缓存 |
| selftest + smoke（GPU0）、smoke（GPU1） | 14:04:44–14:04:58 | 14 s | smoke 不进正式轨迹；14.7 ms/step |
| SOURCE（GPU0） | 14:10:34–14:11:06 | 23.1 s | 2,736 updates |
| TARGET（GPU1） | 14:10:42–14:11:18 | 25.9 s | 3,315 updates |
| NULL permutation build | 14:13:25–14:13:32 | 7 s | CPU |
| REAL（GPU0） | 14:14:40–14:15:15 | 25.6 s | 3,315 updates |
| NULL（GPU1） | 14:14:49–14:15:21 | 24.4 s | 3,315 updates |
| Valid 评价 + 预定义分析 | 14:17:26–14:17:44 | 18 s | 43,793 Valid 行 × 16 任务 |
| 审计修正后重算分析/报告数据 | 14:25:16–14:25:28 | 12 s | 不重训 |

* 正式训练 GPU 时间合计 **98.94 s = 0.0275 A100 GPU-hour**（预算 2 GPU-hour）。
* 从 prepare 启动到最终分析 = **约 24 分钟**；本次任务端到端（含实现、测试、部署）约 50 分钟，
  在 75 分钟硬上限内。
* 正常日程（SOURCE 8 / 目标 15 epochs）在预检吞吐下即可完成，**未使用**短日程。

---

## 7. 协议偏差与异常（完整清单）

1. **分析脚本在训练后修改两次**：(a) NULL 审计中"同步列重排复现 forward"的检查公式写成逆置换，
   修正后通过；π 与 `E_null` 的 SHA256 未变，正式 NULL 训练使用的是同一矩阵。
   `analysis/checkpoints/E_null.pt` 为确定性重建后的文件副本：其**张量**哈希 `d605cba6…`
   与 NULL checkpoint provenance 中记录的完全一致（重建只改变文件内的时间戳）。
   (b) 落实协议 §13 末段的 `INCONCLUSIVE` 兜底规则（新增条件向量与 tie-break），
   同时保留机械级联标签。两次改动都**不涉及重新训练、不改变任何阈值**。
2. **两次不同 commit**：正式训练在 `5181c99d75a4`，分析与报告在 `bfa5c8489ae8`。
   `analysis/prep_identity.json` 与 `analysis/run_manifest.json` 记录了各自执行时的 git 状态。
3. **GPU1 smoke 首次失败**（`invalid device ordinal`）：`rr` pool 用 `CUDA_VISIBLE_DEVICES` 暴露
   单卡，进程内索引应为 `cuda:0`。此后所有 jobs 使用 `cuda:0`，物理卡由 pool 决定。
4. **`e_init_sha256` 语义**：`runs/*/run.json` 的 `e_init_sha256` 是规范的随机初始化
   （`97fe30b3…`），对 REAL/NULL 而言实际起始矩阵是 `provenance.e_source_sha256` /
   `provenance.e_null_sha256`。
5. **`git_dirty: true`**：远端只有生成的未跟踪 `analysis/` 目录；tracked 树在部署 commit 上干净
   （`rr deploy` 拒绝 dirty tracked 树）。
6. **没有 scaffold 审计**：`mapping/mol.csv.gz` 含标签，按边界未打开；仅做官方 SMILES 精确重复
   核验（0 重复）。不宣称完成独立 scaffold 审计。
7. **TARGET-RARE 子组功效不足**（10 个正例/16 任务），按冻结规则不进入宏平均；未调整阈值。
8. **词表远小于上限**（D=716，无截断）：因此"已见但被截断"类型为 0，NULL 干预作用在 716 个
   地址上（移动 710 个，剩余 6 个 A-family 单例保持不动，占 A occurrence mass 的 6.1%）。
9. **SOURCE 的 high-support AP 不适用**（任务面板不同），表中标 `n/a` 并给出其自身 panel 的
   macro AP 与 constant-prevalence 基线。
10. 历史负面证据文件 `tracks/ksvd/docs/MOLPCBA_LOCAL_CHANGE_ROUTE_RESULT_20260820.md` 仅作背景
    阅读，本轮设计不由它推断；task93/94 的近重复风险通过排除 task94 处理，不声称二者之间存在
    独立任务知识复用。

---

## 8. 判读

* `IDENTITY_TRANSFER_PROMISING`：**不成立**——两个 0.005 幅度阈值都不满足。
* `GENERIC_TRANSFER_OR_UNRESOLVED`：**不成立**——REAL 相对 NULL 有稳定（LOO 全正）的额外正增量，
  不是"未形成额外优势"。
* `ALIGNMENT_WITHOUT_PRACTICAL_GAIN`：**不成立**——REAL 同时优于 TARGET。
* `NO_USEFUL_TRANSFER_SIGNAL`：机械级联会给出该标签，但它断言"没有有实际价值的正迁移"，
  与 8 项一致的排序条件不符，属于过强结论。
* **`INCONCLUSIVE`：本轮采用。** 真实结构身份对齐在本轮模型中表现为
  **一致、跨任务稳健、但低于预先固定实用阈值的小幅正增量**；单 seed 无法区分"真实小效应"与
  "抽样波动"。

**本轮明确不作出的结论**：不宣称结构知识不可迁移；不宣称所有结构表示/模型/预算下都如此；
不把 REAL−TARGET=+0.0036 当作性能提升；不把 TARGET-RARE 的"不可估计"当作阴性证据；
不把本轮的 16 任务 macro AP 与历史 128 任务完整 AP 作排名。

---

## 9. 复现与产物

```
# 1) 数据/面板/词表/计数矩阵/监督（只读历史缓存，不触碰 Test）
python code/pit_prep.py --workers 40
# 2) 真实性自检 + 吞吐 smoke
python code/pit_train.py --mode selftest --device cuda:0
python code/pit_train.py --mode smoke --device cuda:0 --steps 50
# 3) 四组
python code/pit_train.py --mode train --arm SOURCE --device cuda:0
python code/pit_train.py --mode train --arm TARGET --device cuda:0
python code/pit_transfer.py --build          # 需要 SOURCE/E_source.pt
python code/pit_train.py --mode train --arm REAL --device cuda:0
python code/pit_train.py --mode train --arm NULL --device cuda:0
# 4) 统一 Valid 评价 + 预定义分析
python code/pit_evaluate.py --device cuda:0
python code/pit_analyze.py
```

| 产物 | 说明 |
|---|---|
| `PROTOCOL.md` | 训练前冻结的设计与实现映射 |
| `analysis/main_metrics.csv` | 四组 + 三个对比的总表 |
| `analysis/per_task_metrics.csv` | 逐任务 AP、三组差值、子组计数 |
| `analysis/analysis.json` | 对比、LOO、重采样区间、学习曲线、条件向量、decision |
| `analysis/valid_eval.json` | 统一 Valid 评价（逐 epoch 曲线、OGB 交叉核对、reload 复现） |
| `analysis/task_panel.json` | 目标/来源面板、全部 1,552 个近重复对、排除理由 |
| `analysis/label_budget.json` + `.npz` | 每任务 10% 预算行号与哈希 |
| `analysis/vocab.json` / `scaler.json` / `prep_identity.json` | 词表、标准化、资产哈希 |
| `analysis/permutation_audit.json` | π 的构造、干预强度、全部结构/数值核验 |
| `analysis/structure_support.json` | 稀有类型、逐任务计数、真实结构示例 |
| `analysis/checks.json` / `selftest.json` / `structure_precheck.json` / `data_audit.json` | 全部核验记录 |
| `analysis/run_manifest.json` | 执行 commit、环境、arms、GPU 秒数、所有 sha256 |
| `analysis/checkpoints/*.pt`, `permutation.npy` | 四组最终 checkpoint、`E_source`、`E_null`、π |
| `analysis/predictions/*_valid_aligned.npz` | T/R/N 对齐后的 43,793×16 Valid logits（float32） |

`cache/`、`runs/` 与逐 epoch checkpoint 按仓库规则不入 Git（仍保留在 `res` 的部署目录）；
`analysis/checkpoints/` 中只提交体积很小的最终 checkpoint（每个 0.37–1.25 MB）。

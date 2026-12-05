# 全图二阶结构响应计算可行性实验（`quadratic-structural-response-pilot-v0`）

轮次 `quadratic-structural-response-pilot-v0`；仓库 `calendar0917/research`；目录
`tracks/structural-sufficiency/quadratic_structural_response_pilot_v0/`。
seed 0，D0（Fit 2856 / Dev 504），`ogbg-mollipo`，两块 A100-40GB（`res` / `a100-2`，
GPU0 = MLP、GPU1 = QUAD，两条轨迹并行）。协议在训练前冻结（`PROTOCOL.md`，
commit `b7f76fe6`），11 项正确性检查在同一 commit 上先跑（`analysis/checks.json`，
11/11 PASS）。

---

## 0. 结论

**判定：`QUADRATIC_RESTRICTION_LOSS`（冻结规则 C）。**

自由 MLP 读出在共享的 440 维埃尔米特矩状态下**确实恢复了强 R2 水平**：best Dev RMSE
`0.5279`，比 GWIC-v0 `SENTENCE_BASE` 的 D0/s0 `0.5506` 和 R2-SENTENCE D0/s1
`0.5464` 都低。QUAD 也留在基线门槛内（best `0.5513` ≤ 0.570），`final`、`last20`
两臂几乎相同（QUAD 略好 `0.0023` / `0.0003`），真实编辑响应的 component-equal delta
MAE 差距 `+0.0093 ≤ 0.030`（bootstrap CI 跨 0），精确结构账目与 delta 代数全部通过
（float64 残差 `5e-15`，U 闭合 `5e-16`）。

但冻结门槛 `QUAD_best − MLP_best ≤ 0.015` 未通过：实测 **`0.0234`**。按协议 C，本方
案停止，不自动追加更高阶读出。需要同时说明这个差距的形态：MLP 的 best 来自第 70
epoch 的单点低谷（`0.5279`，相邻 epoch `0.5458`/`0.5688`），而两臂在 epoch 121–240
的逐 epoch 平均分别是 `0.5715`（MLP）与 `0.5701`（QUAD）；也就是说，**这个失败是
"最佳 checkpoint 尖峰"的失败，不是尾部平台或响应能力的失败**。判定仍按冻结规则执行，
不因事后观察改判。

第二个稳定的发现是：**在这个状态上，二阶形式几乎完全依赖二次项**。冻结 QUAD 关闭二次项
后 Dev RMSE 从 `0.5513` 退化到 `1.1602`（线性部分标准差只有 `0.0296`，几乎等于常数），
只保留二次项则 `0.5822`；结构账目里 `mean|Σ C_ij| / mean|Σ C_i| = 4.44`；真实编辑
delta 的分解中 `2 U_aᵀQΔ`（交叉项）均值绝对值 `0.365`，`ΔᵀQΔ` 只有 `0.017`，
`w·Δ` 只有 `0.012`。预测与响应能力都写在二阶项里，而**响应的载体是"基础状态 × 结构
变化"的交叉项，而不是变化本身的自二次项**。

---

## 1. 执行与合规

| 项目 | 结果 |
| --- | --- |
| 协议冻结 | `PROTOCOL.md` + `configs/qsr.json` 于 commit `b7f76fe6` 冻结，先于任何正式训练 |
| 数据 | 只读复用 R2-SENTENCE D0 协议（`r2_data.load_bundle("D0","fit")`），Fit 2856 / Dev 504，并集恰为官方 Train |
| 划分身份 | `split_sha256 = 60ac13c0…559e`、`fit_rows = 7edd3c68…86c0`、`eval_rows = eacce8ac…7193` 运行时重算一致；Fit/Dev Bemis–Murcko scaffold 0 重叠（1354 / 231） |
| 标签范围 | 官方 Valid 行标签恒为 NaN（断言）；官方 Test 从未读取；Fit-only 目标/图标量/原子标量/类别支撑 |
| 冻结输入 | 原始缓存 `fe002287…`、Train 标签 `a44d29de…`、GWIC-v0 代码 `a58f942e…`、GWIC 配置 `9ed13ab7…` 全部 sha256 校验 |
| 真实编辑目录 | `catalogue_pairs.csv = 64186ac5…4bcc`；Dev-Dev 子集 276 对 / 62 分量，与历史 `support.json`（`992526cc…`）一致 |
| 端点身份 | 276/276 通过：cut 键属性一致、断键后核心片段大小 = `core_size`、`n_atoms = core+s`、两端**带 port 的彩色核心同构**、两端**带 port 的取代基不同构** |
| 正确性检查 | 11/11 PASS（`analysis/checks.json`，commit `86c3604`，host `a100-2`，CPU） |
| 正式训练 | 两臂各 240 epochs，`smoke=false`，无 early stop，从原始初值开始；同编码器初值哈希、同 batch plan 哈希 |
| 复算 | `analysis/replay.json`：CPU 重放 checkpoint，Dev RMSE 复现到 `≤2.6e-8`，逐分子预测差 `≤1.3e-6`（cuda→cpu float32），账目 float64 残差完全一致 |
| 未改动历史 | 历史代码与产物只读；`analysis/deviations.json` 记录两处**记录性**偏差（pin 更正、账目列名重命名），均不影响模型/checkpoint/预测 |

代码与配置的可追溯性：两臂 manifest 的 `code_sha256 = 92ad7ac0…`、`config_sha256 =
8e9ec729…` 可由 commit `86c3604` 逐字节复算（`analysis/provenance_check.json`）。
manifest 的 `dirty=true` 只反映当时工作树里有一个未跟踪文件 `analysis/checks.json`
（`rr` 允许未跟踪文件，禁止已跟踪文件的修改）；实际执行的就是该 commit。

---

## 2. 主表

原始标签单位（`ogbg-mollipo` 的 lipophilicity），Dev = 504 个分子，真实响应 = 276 对
Dev-Dev 编辑。`Train RMSE@best` 是 best-Dev checkpoint 上的 Fit 误差。

| arm | 参数量（编码器+读出） | best Dev RMSE（epoch） | final Dev RMSE | last20 Dev RMSE | Train RMSE@best | Train RMSE last20 | Δcomponent-equal MAE | Δ delta MAE | 方向准确率 | GPU·h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MLP（自由读出） | 312,879 + 103,297 = **416,176** | **0.5279**（70） | 0.5736 | 0.5731 | 0.3529 | 0.1592 | **0.3817** | 0.4230 | 78.26 % | 0.2113 |
| QUAD（二阶响应） | 312,879 + 97,461 = **410,340** | 0.5513（107） | 0.5714 | 0.5728 | 0.3045 | 0.1996 | 0.3910 | 0.4410 | 76.81 % | 0.2078 |
| 历史参照 GWIC-v0 `SENTENCE_BASE` D0/s0 | 416,177 | 0.5506 | — | — | 0.2795 | — | — | — | — | — |
| 历史参照 R2-SENTENCE D0/s1 | 416,177 | 0.5464 | — | — | 0.2267 | — | — | — | — | — |

读数细节（`results/*/curves.csv`，完整 240 行）：

* MLP：`1.1998`（ep1）→ `0.5797`（40）→ `0.5688`（60）→ **`0.5279`（70）**→
  `0.5458`（80）→ `0.5520`（100–120）→ `0.5736`（240）；epoch 121–240 逐 epoch
  均值 `0.5715`、标准差 `0.0064`。
* QUAD：`1.1993`（ep1）→ `0.6203`（40）→ `0.5907`（60）→ `0.5701`（80）→
  **`0.5513`（107）**→ `0.5584`（120）→ `0.5714`（240）；epoch 121–240 均值
  `0.5701`、标准差 `0.0080`。

也就是说：**best 差距来自 MLP 的中段单点尖峰；尾部两臂不可区分**
（epoch 121–240 的逐 epoch 差值 `QUAD − MLP = −0.0014 ± 0.0087`）。冻结规则只在
`best` 上设了 `0.015` 的门槛，因此本轮判 C；这并不等价于"二阶读出尾部更差"。

---

## 3. 精确结构计算账目（eval mode，504 个 Dev 分子）

每个真实根原子一条 record、每条真实无向物理键一条 record、外加一条显式命名的 global
record（只填 `g8`）。逐分子在 float64 下计算 `C_i = w·r_i + r_iᵀQr_i`、
`C_ij = 2r_iᵀQr_j (i<j)`，`y = β + Σ C_i + Σ C_ij`。

训练路径**不**构造任何 N×N 的结构对矩阵：二次型直接在 440 维状态上通过 440×440 的
参数矩阵 `B_sym` 计算（`(U B) ⊙ U` 求和）；`R×R` 的 record Gram 矩阵只出现在 eval 的
账目代码里（每个分子 R ≈ 58 条 record）。

| 核对项 | 实测 |
| --- | --- |
| `U = Σ records`（float64） | 最大相对误差 `4.8e-16`，最大绝对误差 `1.4e-14` |
| FP32 生产状态 vs float64 状态 | 最大相对误差 `2.0e-7` |
| `y = β+ΣC_i+ΣC_ij`（float64 vs 独立 float64 评估） | 最大绝对残差 `5.3e-15`（标准化单位） |
| `y`（float64 账目 vs FP32 前向） | 最大绝对残差 `2.5e-7`（标准化单位；首写为 GPU 端 `9.1e-7`） |
| records 规模 | 平均 `58.2`、中位 `60`、最大 `99` 条/分子 |
| 单项量级 | `max|C_ij|` 的逐分子中位数 `0.0083`，全体最大 `0.0618`；`max|Σ C_i| = 0.447` |
| 局部重叠 | 每分子 R2 原子质量 / n 平均 **6.22**（最大 6.80）；每条真实物理键平均出现在 `4.86` 个 R2 球内 |

分类汇总（504 个 Dev 分子上的均值，标准化单位；乘以 `std=1.21397` 转回原始单位）：

| 类别 | 均值 |
| --- | --- |
| `Σ C_i`（root / bond / global） | `−0.1459`（root `−0.1131`，bond `−0.0290`，global `−0.0037`） |
| `Σ C_ij` 总计 | `+0.0420` |
| `root–root` | `+0.3114` |
| `root–bond` | `−0.2377` |
| `bond–bond` | `−0.0257` |
| `root–global` | `−0.0061` |
| `bond–global` | `+0.00013` |
| `mean|Σ C_i|` / `mean|Σ C_ij|` | `0.1459` / `0.6471` → 比值 **4.44** |

记录携带真实 id 与范围：根 record 带 `atom_local/atom_global`、该根 R2 球的
`r2_atoms/r2_bonds`、精确 `dist1/dist2` 计数与 rooted 2-path 数；bond record 带
`bond_local/bond_global` 与端点 `u_local/v_local`。`globals` 只有一条，其自项
`C_global` 归入 `Σ C_i` 的 global 项，`root–global`、`bond–global` 是它与局部 record
的交叉项。

**重要限制（不是化学结论）**：每条 `h_v` 已经是整个 R2(v) 球的编码，多个根的支撑
互相重叠（原子质量 6.22 倍），所以 `C_ij` 既不是化学键，也不是唯一的结构因果作用；
`root–global`/`bond–global` 把数据集级描述符混进了"结构交互"。账目精确的是**状态到
预测的分配**，不是分子内的真实作用机制。

---

## 4. 真实任务响应（276 对 Dev-Dev，62 个独立分量）

方向沿用目录的 canonical 方向（`s_key_a < s_key_b`，orientation sign 恒 +1），
`delta_true = y(G_b) − y(G_a)`；两端都是真实分子、真实标签，没有构造任何新化学标签，
配对未参与训练。

| 指标 | MLP | QUAD | 差（QUAD−MLP） |
| --- | --- | --- | --- |
| component-equal delta MAE | 0.3817 | 0.3910 | **+0.0093** |
| delta MAE | 0.4230 | 0.4410 | +0.0180 |
| delta RMSE | 0.5838 | 0.5939 | +0.0102 |
| 方向准确率 | 78.26 % | 76.81 % | −1.45 pt |
| corr(Δ_true, Δ_pred) | 0.8401 | 0.8473 | +0.0072 |
| `mean|Δ_pred|` / `mean|Δ_true|` | 0.476 / 0.700 | 0.456 / 0.700 | 两臂都欠估计 |

配对 component bootstrap（2000 次，seed 1703，对 `|err_QUAD| − |err_MLP|`）：
`+0.0091`，95 % CI `[−0.0280, +0.0457]`，QUAD 更好的重采样比例 `31.7 %`；RMSE 差
`+0.0073`，CI `[−0.0222, +0.0368]`。**两臂的真实响应能力不可区分**，门槛
`QUAD ≤ MLP + 0.030` 通过。支持量 276 ≥ 100 且 62 ≥ 30，因此没有触发
`INSUFFICIENT_RESPONSE_SUPPORT`。

QUAD 的 delta 代数逐对核验：

```text
delta = U_b − U_a
delta_pred = w·Δ + ΔᵀQΔ + 2 U_aᵀ Q Δ
```

与完整图预测差的最大偏差 `2.2e-7`（标准化单位，FP32 生产路径）。分量（276 对上的
平均绝对值）：`w·Δ = 0.0120`，`ΔᵀQΔ = 0.0168`，`2U_aᵀQΔ = 0.3653`；99.6 % 的配对
`|cross| > |w·Δ|`，98.9 % 的配对 `|cross| > |ΔᵀQΔ|`。响应几乎完全由"基础状态 ×
结构变化"的交叉项承载。

**n/m 归一化变化必须单列**：276 对里有 `75.4 %` 的配对改变了真实原子数 n
（`mean|Δn| = 1.29`，`⟨n_a⟩=31.00 → ⟨n_b⟩=31.13`），`75.4 %` 改变了物理键数 m
（`mean|Δm| = 1.31`）。因为 `mean(h)`、`mean(h²)`、`mean(a)`… 都以 n（或 m）为分母，
一个纯局部替换会同时改变所有 mean 块。逐块 delta 范数（276 对均值）：

| 块 | `h_sum_scaled` | `h_mean` | `h_moment2` | `a_mean` | `a_moment2` | `b_mean` | `b_moment2` | `g8` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `mean‖Δ_block‖` | 1.143 | 0.985 | **3.889** | 0.445 | 0.680 | 0.250 | 0.640 | 0.403 |

交叉/自二次项按块对的均值（绝对值最大的几项）：`h_moment2 × h_mean −0.0029`、
`h_moment2 × b_moment2 −0.0019`、`a_moment2 × h_mean −0.0019`、`a_moment2 ×
h_sum_scaled −0.0017`、`b_moment2 × h_sum_scaled −0.0015`；`ΔᵀQΔ` 最大项是
`h_moment2 × h_moment2 −0.00088`。全部是 1e-3 量级，**逐对符号由交叉项决定**。
因此不能把 delta 全部归因于被替换的局部结构：它至少同时包含（i）真实的局部结构变化、
（ii）n/m 归一化变化、（iii）h 的 R2 球重叠带来的非局部重新加权。

---

## 5. 固定 hash 选取的案例（不作挑选）

### 5.1 五个 Dev 分子（`sha256("0|dev|row")` 最小五个；标准化单位）

| row | n/m | 真实标签 | MLP | QUAD | β | `ΣC_i` | `ΣC_ij` | float64 残差 | R2 重叠 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1239 | 27/30 | 2.380 | 1.959 | 1.919 | −0.025 | −0.193 | −0.049 | −2.8e-16 | 6.48 |
| 3144 | 32/35 | 4.300 | 3.536 | 3.763 | −0.025 | −0.093 | **+1.695** | 0.0 | 6.31 |
| 3022 | 31/34 | 2.320 | 2.365 | 2.509 | −0.025 | −0.146 | +0.494 | 3.9e-16 | 6.35 |
| 218 | 24/26 | 1.730 | 2.436 | 2.376 | −0.025 | −0.151 | +0.366 | −5.6e-16 | 6.17 |
| 3895 | 38/42 | 3.500 | 3.119 | 3.169 | −0.025 | −0.155 | **+1.164** | −7.8e-16 | 6.16 |

（`ΣC_i`、`ΣC_ij` 为原始单位；标准化值除以 `std=1.21397`。这五个分子两臂都有明显
误差，没有一个是"成功案例"。）

逐项细节（标准化单位）：

* **row 1239**（`C[C@H]1COCCN1c2cc(CS(=O)(=O)C)nc(n2)c3cc…`）：最大单 record
  `root atom12`（R2 5 原子/4 键）`C_i = −0.0149`（其中 `w·r=−0.0093`、
  `rᵀQr=−0.0056`）；最大 pair `root–root (0,24) C_ij = +0.0139`；
  类别 `root–root +0.1222`、`root–bond −0.1820`。
* **row 3144**：`ΣC_ij = +1.695` 主要来自 `root–root +1.3591`；最大单 record
  `root atom10 C_i=−0.0134`；最大 pair `root–root (14,17) = +0.0090`。
* **row 3022**：`root–root +0.6000`、`root–bond −0.2189`；最大单 record
  `root atom30 C_i = −0.0189`（`w·r=−0.0135`）；最大 pair `root–root (29,30)
  = −0.0141`（**负**交互）。
* **row 218**：`root–root +0.6418`、`root–bond −0.2705`、`bond–bond −0.0541`；
  最大 pair `root–root (5,12) = −0.0110` 与 `(0,21) = +0.0109` 符号相反。
* **row 3895**：`root–root +0.9612`，且出现 `root–global` 交叉项 `+0.1488`
  （最大单对 `root31–global = +0.0088`）——这一项来自 `g8` 描述符，**不是**局部结构。

### 5.2 五个真实编辑案例（`sha256("0|pair|pair_id")` 最小五个）

| pair | n_a→n_b | m_a→m_b | core / s_a→s_b | Δ_true | Δ_MLP | Δ_QUAD | `w·Δ` | `ΔᵀQΔ` | `2U_aᵀQΔ` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `nt01120_03631` | 33→31 | 37→35 | 30 / 3→1 | +3.580 | +2.077 | +1.621 | +0.038 | +0.019 | **+1.279** |
| `nt01215_03570` | 33→30 | 34→31 | 27 / 6→3 | +0.050 | +0.073 | −0.091 | −0.007 | −0.002 | **−0.067** |
| `nt00072_02635` | 36→36 | 41→41 | 34 / 2→2 | +0.460 | +0.038 | +0.093 | +0.004 | +0.001 | +0.071 |
| `nt01773_02091` | 26→26 | 29→29 | 25 / 1→1 | −0.770 | −0.409 | −0.367 | −0.012 | −0.006 | **−0.284** |
| `nt03166_03219` | 20→22 | 22→24 | 19 / 1→3 | +1.270 | −0.173 | +0.010 | +0.009 | −0.007 | +0.006 |

（Δ 为原始单位；三个分解项是标准化单位，乘以 1.21397 即原始单位。）

结构（真实 SMILES，a→b）：

1. `nt01120_03631`（core 30，s 3→1；`CC(=O)Nc1ccc2c(c1)c(cn2CCC(=O)O)…` →
   `…c(cn2CCO)…`）：真值 `+3.58`，两臂都严重低估（`+2.08`/`+1.62`），交叉项
   `+1.279` 是同号但不够大；逐块最大变化在 `h_moment2`（3.18）。
2. `nt01215_03570`（core 27，s 6→3，n 33→30）：真值几乎为 0（`+0.05`），两臂给出
   `+0.07`/`−0.09`，**符号错误**；`h_moment2` 块变化最大（4.67），说明大改写主要
   体现在 R2 矩的重新归一化上。
3. `nt00072_02635`（core 34，s 2→2，`CC#C` → `CC=C`，n/m 不变）：真值 `+0.46`，
   两臂都只给 `+0.04`/`+0.09`——**三键→双键这类局部电子变化在本状态上几乎不可见**。
4. `nt01773_02091`（core 25，Cl→F，n/m 不变）：真值 `−0.77`，两臂 `−0.41`/`−0.37`，
   方向正确、幅度减半；交叉项 `−0.284` 贡献了主要部分。
5. `nt03166_03219`（core 19，乙基→丁基，n 20→22、m 22→24）：真值 `+1.27`，
   MLP `−0.17`、QUAD `+0.01`，**两臂都失败**，且 `n` 改变使 `h_mean`/`h_sum_scaled`
   两块（1.24 / 0.92）与局部结构变化混淆。

逐对看方向：MLP 在 1、2、3、4 号正确、5 号错；QUAD 在 1、3、4、5 号符号正确（5 号
几乎为零）、2 号符号错。**没有任何一对被两臂同时准确预测**，也没有只挑成功案例。

---

## 6. 五个问题的直接回答

### Q1 自由 MLP 参照是否恢复？

**是。** best Dev RMSE `0.5279`，低于 GWIC-v0 `SENTENCE_BASE`（`0.5506`）和
R2-SENTENCE D0/s1（`0.5464`），也远低于门槛 `0.570`。共同统计输入（440 维矩状态 +
Fit-only 归一化 + 同一编码器/配方）没有削弱 R2 水平。需要如实附注：这个 best 是第 70
epoch 的单点低谷，其后平台在 `0.552–0.574`；按冻结规则这里只报 best，不做二次挑选。

### Q2 二阶计算是否保留预测能力？

**部分保留，但未通过冻结的性能门槛。** QUAD best `0.5513`（≤0.570，距历史参照
`0.5506` 仅 `0.0008`），final `0.5714`、last20 `0.5728` 与 MLP 的差分别是
`−0.0023`、`−0.0003`，但 `best − best = +0.0234 > 0.015`。按协议判定
`QUADRATIC_RESTRICTION_LOSS`。结构账目（`5e-15`）、U 闭合（`5e-16`）、二次型枚举
一致性（`1.7e-16`）、delta 代数（`2.2e-7` FP32）、对称梯度（有限差分 `9.5e-9`）
全部通过，因此这个失败**不是**账目或实现失败，而是"二阶读出在最佳 checkpoint 上落后
0.023"这一性能事实。

### Q3 交互项在模型中有多大作用？

**几乎是全部作用。** 用冻结 QUAD 分别关闭线性项/二次项（不重新训练）：

| 冻结读出 | Dev RMSE |
| --- | --- |
| 完整 `β + w·U + UᵀQU` | 0.5513 |
| 仅线性 `β + w·U` | 1.1602（线性部分 std `0.0296`，几乎常数） |
| 仅二次 `β + UᵀQU` | 0.5822 |
| `corr(full, linear)` | 0.934（因为二次项与线性项都随分子规模变化） |

结构账目里 `mean|Σ C_ij| / mean|Σ C_i| = 4.44`，85.5 % 的 Dev 分子
`|Σ C_ij| > |Σ C_i|`；真实编辑 delta 的 99 % 以上由交叉项 `2U_aᵀQΔ` 主导
（`0.365` vs `0.017` / `0.012`）。也就是说：**二阶项不是装饰，它承担了预测；但
"Δ 的自二次项"很小，响应来自"基础状态与变化的耦合"**。这同时说明为什么"仅用
ΔᵀQΔ 解释结构响应"是错的。

### Q4 真实结构响应是否被保留？

**在统计上不可区分，且两臂都弱。** component-equal delta MAE `0.3910` vs `0.3817`
（差 `+0.0093`，CI `[−0.028, +0.046]`，QUAD 更好重采样 31.7 %），方向准确率
`76.8 %` vs `78.3 %`，相关系数 `0.847` vs `0.840`。冻结门槛（差 ≤ 0.030）通过，
但两臂都显著欠估计（`mean|Δ_pred| ≈ 0.46–0.48` vs `mean|Δ_true| = 0.70`），且案例
显示三键→双键、乙基→丁基这类编辑几乎不被捕捉。支持量充分（276 对 / 62 分量），
所以不标 `INSUFFICIENT_RESPONSE_SUPPORT`；但也**不能**据此宣称二阶读出在真实响应上
更强。

### Q5 结构映射和计算账目有哪些局限？

1. **重叠而非分解**：`h_v` 是整个 R2(v) 球的编码，原子质量是 n 的 6.22 倍，一条物理
   键平均被 4.86 个根覆盖。`C_ij` 是"两个重叠球之间的双线性项"，不是化学键或唯一
   因果作用。
2. **归一化混淆**：75 % 的编辑对改变了 n 或 m，mean 块同时反映"局部替换"与
   "分母变化"；本轮的逐块 delta 台账只把两者分开列出，不能自动分解。
3. **global record 是全局项**：`g8` 只有 8 维但通过 `root–global`/`bond–global`
   参与二次型（案例 row 3895 的 `+0.1488`），它不是结构交互。
4. **状态非单射**：矩池化（mean/二阶矩 + 按 n 归一化和）丢弃了原子/键的对应关系与
   高阶联合统计；三阶及以上交互、成环/电子效应（如案例 3）无法在本状态上表达。
5. **参数不可辨识**：`B_sym` 在 440 维上稠密（97,020 个参数），单个 `C_ij` 的大小
   依赖基底选择；账目精确但"哪一对结构贡献了多少"没有唯一化学解释。
6. **`std → 二阶矩` 的等价是带 epsilon 的**：原实现 `std = sqrt(max(0, m²−m₁²)+1e-8)`，
   count≤1 时置零；实测重构差 `≤5.3e-8`，不是数学上的严格等价。
7. **单 seed、D0 Dev 上的探索性判定**：不是 benchmark，也不是统计等价结论；`best`
   是单点读数（Q2 的失败正是这种单点读数），`last20`/`final` 只是补充描述。
8. **账目只覆盖 Dev**（504 个分子）与 276 对 Dev-Dev 编辑；Fit 侧只用于训练，
   official Valid/Test 未参与任何评分。

---

## 7. 判定与停止

| 门槛（冻结） | 实测 | 通过 |
| --- | --- | --- |
| MLP best ≤ 0.570 | 0.5279 | ✅ |
| QUAD best ≤ 0.570 | 0.5513 | ✅ |
| QUAD best − MLP best ≤ 0.015 | **+0.0234** | ❌ |
| QUAD final − MLP final ≤ 0.025 | −0.0023 | ✅ |
| QUAD last20 − MLP last20 ≤ 0.025 | −0.0003 | ✅ |
| 结构账目 + delta 代数通过 | 残差 `5e-15` / `2.2e-7` | ✅ |
| 响应支持充分（≥100 对，≥30 分量） | 276 / 62 | ✅ |
| QUAD ce-MAE ≤ MLP + 0.030 | +0.0093（CI 跨 0） | ✅ |

唯一未过的门槛是 `best − best`，因此 **`QUADRATIC_RESTRICTION_LOSS`**。按协议：停止
本方案，不自动追加更高阶读出、不追加 seed、不扫超参。本报告不提出新模块。

---

## 8. 预算与 provenance

| 项目 | 值 |
| --- | --- |
| 正式训练 | MLP `760.6 s` / QUAD `748.3 s`（并行，GPU 阶段墙钟 ≈ 12.8 min，含 60 s 结构准备） |
| GPU 阶段目标 / 硬上限 | 20 min / 30 min → **12.8 min** |
| GPU·h（正式） | 0.2113 + 0.2078 = **0.4191** |
| GPU·h（吞吐预检 2×3 epoch） | 0.0197 + 0.0202 = 0.0399 |
| GPU·h（检查、重放，CPU） | 0 |
| GPU·h 总计（ledger） | **0.4590** ≤ 0.9 |
| 峰值显存 | 119.5 MB（MLP）/ 121.0 MB（QUAD） |
| 环境 | host `a100-2`，driver `550.163.01`，torch `2.5.1+cu124`，CUDA 12.4，Python 3.12.14，FP32（无 AMP） |
| 代码 / 配置 | `86c3604`（正式训练与检查同 commit）；`code_sha256 92ad7ac0…`，`config_sha256 8e9ec729…`（可由该 commit 复算） |
| 运行 id | `qsr-mlp-20261205-183024-fc3226f7`、`qsr-quad-20261205-183036-f253e387`；检查 `qsr-checks-20261205-182419-b6c575b2`；重放 `qsr-replay4` |
| 正式轨迹数 | 2（严格两臂，无追加） |

产物位置：

```
results/mlp/  results/quad/       curves.csv, predictions_best_{dev,fit}.csv, state_{best,final}.pt,
                                  manifest.json, response.json, response_pairs.npz
results/quad/                     accounting_dev.csv, accounting_details.json,
                                  response_decomposition.npz, readout_ablation.json
results/resource_ledger.json      GPU·h 账本（含预检）
analysis/checks.json              11 项正确性检查（commit 86c3604，11/11 PASS）
analysis/replay.json              CPU 重放 checkpoint 的复算记录（all_ok=true）
analysis/main_table.{csv,json}    主表
analysis/response_contrast.json   配对 component bootstrap
analysis/accounting_summary.json  账目汇总
analysis/verdict.json             冻结规则逐项判定
analysis/cases.json               固定 hash 案例（5 分子 + 5 编辑）
analysis/deviations.json          两处记录性偏差
analysis/provenance_check.json    code/config 哈希复算
```

仓库策略：`*.npz` 由 `.gitignore` 全局忽略（与历史轮次一致），其余结果（`curves.csv`、
预测 CSV、`manifest.json`、`state_*.pt`、账目 CSV/JSON）均入库，因此 `response_pairs.npz`、`response_decomposition.npz`、
`dev_state.npz` 只存在于运行目录的本地副本，可随时由 `code/qsr_train.py` 与
`code/qsr_replay.py` 从 `state_best.pt` 重算（`analysis/replay.json` 已核验该复算）。

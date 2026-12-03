# REPORT — RSPL-v0（reuse_driven_structural_program_learning_v0）

**判定：`SYNTHETIC_REUSE_NOT_ESTABLISHED`**

Phase A（固定合成机制检验）未通过晋级条件，因此**未执行 Phase B（真实 MolLipo 新结构
学习）与 Phase C（正常完整图预测）**。没有访问 Official Test，也没有使用 Official
Valid 训练或选择任何模型。本判定是单 seed、固定架构/预算下的探索性结果。

---

## 0. 首页直接回答

1. **是否学到了能够复用的结构计算？**
   在“生成机制确实包含可复用计算”的合成任务中，正确的计算程序可以被完整图监督学到
   （K-WL SourceDev RMSE 0.0326，约 0.042 个目标标准差；生成机制 Oracle 查询 RMSE
   为 0），但**没有证据表明它被成功用于新结构学习**。新结构适应后的查询误差没有低于
   零适应源模型。

2. **旧计算是否实际成为新结构计算的组成部分？**
   机制上是的：C_H 的 23 个输入中 10 个来自源模型冻结 W/B 在 H 内部的真实调用
   （P5：6 个 W、4 个 B；T5：8 个 W、4 个 B），且真实变量映射被记录在
   `analysis/program_asts.json`。但这没有转化为新结构学习收益。

3. **旧计算是否减少了新结构的监督需求？**
   没有。`M_REUSE = 1.3088`，零适应源模型 `M_ZERO = 1.3056`，复用反而略差
   （`M_ZERO - M_REUSE = -0.0032`）。

4. **复用是否优于普通冻结表示迁移？**
   相对 REP 更好（1.3088 vs 1.4290），但相对 DIRECT（1.3113）没有优势，且明显差于
   FRESH（1.2561，重新学习 H 内 W/B）。`gain_reuse = -0.0527`。

5. **真实变量绑定是否具有价值？**
   在本合成机制内没有正面信号。丢失位置绑定的 UNBOUND（1.2826）优于保留绑定的
   REUSE（1.3088），`gain_binding = -0.0262`。

6. **根据复用效果选择程序是否优于根据预测性能选择？**
   无法判断。`K_PRED = K_REUSE = K-WL`，且只有 K-WL 通过源性能资格线；两者相同，
   不宣称复用导向选择产生独立收益。

7. **正常完整图预测达到了什么水平？**
   未执行（Phase C 被 gate）。本轮没有真实 MolLipo 预测结果；不得用历史参照替代。

8. **失败发生于哪一个具体环节？**
   不在数据、程序绑定或源程序学习：独立枚举/不变性/适应检查全部 PASS，Oracle 精确
   恢复 gamma。失败位于**新结构适应**：在固定 150 次更新、8 维共享 C_H 表示与冻结
   B 槽位接入下，support 标签上的误差明显下降（k=32 support RMSE 从 1.23/1.35 降到
   约 0.44–0.52），但 query 误差没有改善（1.07–1.40）；同时 FRESH（重训 W/B）和
   UNBOUND（去掉位置绑定）都优于 REUSE。这是“正确程序有源预测能力，但少监督适应
   未建立收益”的具体失败。

---

## 1. 执行范围与顺序

| Step | 内容 | 状态 |
|---|---|---|
| 1 | 模型、程序执行器、五种适应机制 | 完成（commit `42e8ac93`） |
| 2 | CPU 正确性检查；冻结真实结构族划分 | 完成（7 项检查全 PASS） |
| 3 | GPU 计时预检 | 完成（估计 0.173 A100·h，通过） |
| 4 | Phase A 合成机制检验 | 完成；**未晋级** |
| 5 | Phase B 真实 MolLipo | 未执行（gate） |
| 6 | Phase C 完整图预测 | 未执行（gate） |
| 7 | 核验/报告/提交 | 本文件与产物 |

不进行 DDP；独立任务在 res 的两张 A100 上并行。单 seed 0，不追加 seed/数据集/
候选库/容量/超参数。

---

## 2. 数据与冻结身份

### 2.1 真实数据（只读）

```
common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz
sha256 f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4
Official Train 3360 / Official Valid 420 / 无 Test 行或标签
```

原子 9 字段 → 174 维 one-hot（OGB `get_atom_feature_dims()`），键 3 字段 → 13 维
one-hot。真实结构族在 CPU 阶段按协议冻结：

| Role | Template | canonical key | df | exclusive support | exclusive scaffolds |
|---|---|---|---:|---:|---:|
| D1 | P5 | [5,5,5,7,5,0,3,0,0] | 326 | 300 | 149 |
| D2 | T5 | [5,5,5,5,5,0,0,0,3] | 269 | 245 | 148 |
| E1 | P5 | [5,5,5,5,7,3,3,3,1] | 289 | 271 | 146 |
| E2 | T5 | [6,5,5,5,6,0,0,0,3] | 266 | 248 | 134 |

`source_pool` 2253 图；SourceFit 2027，SourceDev 226；每族 support 32 / query 32
（support 与 query scaffold 不重叠）。这些划分身份只用于冻结协议；由于 Phase A
未晋级，**没有真实数据训练或适应**。

### 2.2 合成数据（Phase A）

seed 0；SourceFit 3000 / SourceDev 300；四族各 support 32 / query 128；树节点数
8–12、最大度 4；精确图去重。数据文件 `data/synthetic_v1.npz`，sha256
`fce2a922a698…`（完整值见 `analysis/synthetic_manifest.json`）。生成身份在标签前
固定，标签由生成器机制计算，不进入模型输入。

---

## 3. 源程序学习（Phase A）

三个候选独立训练 200 epochs（SourceFit），按 SourceDev raw RMSE 选择 checkpoint。
合成模型参数 356,247（三候选相同）。

| Candidate | SourceDev RMSE | Discovery reuse score | Selected |
|---|---:|---:|---|
| K-WW | 0.320960 | 1.176251 | |
| K-WL | **0.032577** | 1.112479 | **K_PRED / K_REUSE** |
| K-WF | 0.130010 | 1.089717 | 不合格（源误差超出 0.03·std 资格线） |

资格线：`source_dev ≤ 0.032577 + 0.03×0.778872 = 0.055943`。只有 K-WL 合格；
`K_REUSE = K_PRED = K-WL`，因此本轮**不能**检验复用导向选择相对预测导向选择的
独立价值。K-WF 的 reuse score 更低但源预测不合格，按冻结规则不得入选。

训练时间（单卡）：K-WW 318.0 s，K-WL 151.3 s，K-WF 320.6 s。

### 生成机制 Oracle

| Role | k | 选中 gamma | gamma 真值 | Support MSE | Query RMSE |
|---|---:|---:|---:|---:|---:|
| E1 | 8 | 1.40 | 1.40 | 0.0 | 0.0 |
| E1 | 32 | 1.40 | 1.40 | 0.0 | 0.0 |
| E2 | 8 | −1.40 | −1.40 | 0.0 | 0.0 |
| E2 | 32 | −1.40 | −1.40 | 0.0 | 0.0 |

Oracle 平均 query RMSE 0.0，阈值 0.015577（0.02×std）。这说明该合成机制下少量
完整图标签原则上能够约束新计算；失败不是标签信息量或 Oracle 定义的问题。

---

## 4. E1/E2 新结构适应结果

所有方式共享同一源 checkpoint、同一 support/query 与预算。k=0 时五种方式使用完全
相同的源预测。RMSE 为原始单位。

### 4.1 E1（P5 独立评价族）

| Method | RMSE@0 | RMSE@8 | RMSE@32 |
|---|---:|---:|---:|
| REUSE | 1.3705 | 1.3677 | 1.2994 |
| DIRECT | 1.3705 | 1.3765 | 1.3414 |
| REP | 1.3705 | 1.4137 | 1.5461 |
| FRESH | 1.3705 | 1.3730 | **1.1963** |
| UNBOUND | 1.3705 | **1.3340** | 1.2012 |

### 4.2 E2（T5 独立评价族）

| Method | RMSE@0 | RMSE@8 | RMSE@32 |
|---|---:|---:|---:|
| REUSE | 1.2406 | **1.1632** | 1.4049 |
| DIRECT | 1.2406 | 1.1896 | 1.3376 |
| REP | 1.2406 | 1.2790 | 1.4770 |
| FRESH | 1.2406 | 1.1927 | 1.2624 |
| UNBOUND | 1.2406 | 1.1715 | 1.4237 |

### 4.3 跨结构族机制指标

```
M_arm = mean(RMSE(E1,k=8), RMSE(E1,k=32), RMSE(E2,k=8), RMSE(E2,k=32))
```

| Quantity | Value |
|---|---:|
| M_ZERO | 1.305580 |
| M_REUSE | 1.308797 |
| M_DIRECT | 1.311261 |
| M_REP | 1.428977 |
| M_FRESH | 1.256077 |
| M_UNBOUND | 1.282606 |
| gain_reuse = min(DIRECT,REP,FRESH) − REUSE | **−0.052720** |
| gain_binding = UNBOUND − REUSE | **−0.026190** |
| M_ZERO − M_REUSE | **−0.003217** |

E1/E2 各自对 k=8,32 平均后，REUSE 均不差于该族最好 DIRECT/REP/FRESH：

| Role | REUSE mean | best baseline | best baseline mean | REUSE − best |
|---|---:|---|---:|---:|
| E1 | 1.333548 | FRESH | 1.284613 | +0.048936 |
| E2 | 1.284045 | FRESH | 1.227541 | +0.056504 |

配对 bootstrap（同族 query 分子，1000 次，seed 1703；统计量为
`best_baseline_rmse − reuse_rmse`，正值表示复用更好）：

| Role | k | mean | 95% CI |
|---|---:|---:|---|
| E1 | 8 | −0.0135 | [−0.1011, +0.0554] |
| E1 | 32 | −0.1002 | [−0.1660, −0.0401] |
| E2 | 8 | +0.0165 | [−0.0231, +0.0551] |
| E2 | 32 | −0.1411 | [−0.2282, −0.0599] |

区间只反映查询样本不确定性，不是训练 seed 或结构类型总体变异。

### 4.4 Support 学习曲线（k=32，正式协议内）

| Role | Method | support RMSE 起点 | support RMSE 终点 | query RMSE |
|---|---|---:|---:|---:|
| E1 | REUSE | 1.2343 | 0.4743 | 1.2994 |
| E1 | DIRECT | 1.2343 | 0.5173 | 1.3414 |
| E1 | REP | 1.2343 | 0.4373 | 1.5461 |
| E1 | FRESH | 1.2343 | 0.4475 | 1.1963 |
| E1 | UNBOUND | 1.2343 | 0.5033 | 1.2012 |
| E2 | REUSE | 1.3505 | 0.4674 | 1.4049 |
| E2 | DIRECT | 1.3505 | 0.5021 | 1.3376 |
| E2 | REP | 1.3505 | 0.3723 | 1.4770 |
| E2 | FRESH | 1.3505 | 0.3803 | 1.2624 |
| E2 | UNBOUND | 1.3505 | 0.4814 | 1.4237 |

所有方式都能明显降低 support 误差，但 query 误差没有相应下降。REUSE 的 support
拟合并非最好，query 也并非最好；FRESH/UNBOUND 更好。

### 4.5 新增可训练参数量

| Method | 可训练参数 |
|---|---:|
| REUSE / DIRECT / REP / UNBOUND | 8,336（仅 C_H） |
| FRESH | 57,872（C_H 8,336 + 新 W/B 副本 49,536） |

真实调用次数（K-WL，合成）：SourceFit 70,676 W / 70,358 B；SourceDev 7,134 /
7,018；D1 support 666/626，query 2,742/2,636；D2 772/764，3,056/3,018；E1
718/690，2,928/2,838；E2 744/734，3,138/3,240。目标 occurrence 数：E1 support 45、
query 186；E2 support 44、query 194。

---

## 5. 晋级条件与判定

| 条件 | 结果 | 值 |
|---|---|---|
| 1. Oracle query RMSE ≤ 0.02·std | PASS | 0.0 ≤ 0.015577 |
| 2. K_REUSE SourceDev ≤ 0.35·std | PASS | 0.032577 ≤ 0.272605 |
| 3. M_REUSE ≤ 0.90·M_ZERO | FAIL | 1.308797 > 1.175022 |
| 4. M_REUSE ≤ 0.90·min(baselines) | FAIL | 1.308797 > 1.130469 |
| 5. E1/E2 分别 REUSE ≤ 最好 baseline | FAIL | +0.0489 / +0.0565 |

因此判定 `SYNTHETIC_REUSE_NOT_ESTABLISHED`。按协议：

- 不进入 Phase B；
- 不调整宽度、学习率、生成函数、阈值、适应预算或候选空间；
- 不追加 seed；
- 报告失败归因（见第 0.8 与第 6 节）。

---

## 6. 机制解释（限定在正式结果内）

本轮正式证据支持以下分解：

1. **源程序学习成立**：正确候选 K-WL 学到源性质，SourceDev 误差约为目标标准差的
   4.2%；生成机制 Oracle 精确恢复 gamma 且 query 误差为 0。
2. **旧计算确实被调用，但没有形成有效归纳偏置**：REUSE 的 10 个高级槽位来自冻结
   W/B 的 H 内真实调用；若这些调用提供可迁移的新结构信息，REUSE 应优于从基础量
   重新学习的 DIRECT，且优于丢失位置绑定的 UNBOUND。实际：
   - REUSE ≈ DIRECT（1.3088 vs 1.3113），差异不支持复用优势；
   - UNBOUND < REUSE（1.2826 vs 1.3088），位置绑定反而更差；
   - FRESH < REUSE（1.2561 vs 1.3088），重新学习 H 内 W/B 比调用已训练函数更好。
3. **失败位于少监督适应**：support 误差从 1.23/1.35 明显下降至约 0.44–0.52，而
   query 不改善，说明 C_H 在 32 个 support 图上拟合到的变化没有迁移到同族查询图。
   在固定 150 次更新、8 维共享表示、冻结 B 槽位接入的协议下，这不能被修正。
4. **选择规则无可检验差异**：K_REUSE = K_PRED，且只有 K-WL 合格。不能声称复用
   导向选择优于预测导向选择；也不能声称真实数据上复用失败。

这是该合成机制下“正确程序有源预测能力，但少监督适应未建立收益”的结果；不是
“程序无法前向运行”，也不是“生成机制没有可复用计算”。

---

## 7. 正确性检查与标签冻结

`analysis/checks.json` 全部 7 项 PASS（CPU，commit `42e8ac93` 的干净 worktree）：

| Check | 内容 |
|---|---|
| data | 缓存 SHA-256、3360/420、键端点、有向边↔物理键、源图无四族完整结构、support/query scaffold 不重叠 |
| program_enumeration | 独立置换枚举 vs 生产执行器（12 随机小图 + 100 真实小图，三候选逐项一致） |
| h_internal_calls | H 内部 W/B 绑定集合与生产绑定一致；调用不读取 H 外变量 |
| invariance | 随机重编号后源预测、canonical key、occurrence 数、适应后预测不变（≤1e-5） |
| batch_invariance | 边顺序、batch 顺序、单图/多图 batch 一致（≤1e-5） |
| adaptation | k=0 五方式逐位一致；C_H 零初始化恒等（0.0）；两次更新非零有限梯度；FRESH 独立副本；参数 8,336 一致；冻结源 SHA 不变；非目标 delta=0；删除 C_H 恢复原预测 |
| synthetic | 目标族包含/互斥、精确去重、树约束、Oracle gamma 恢复 |

标签冻结：`analysis/freeze_phase_a.json` 在读取任何 E1/E2 query 标签前记录了全部
受测预测（含 Oracle）的 SHA-256；`phase_a_finalize` 先校验哈希再读取标签。
Phase A 没有使用 Official Valid；Official Test 从未访问。

---

## 8. 计时、预算与执行事实

计时预检（GPU，commit `7cba8a59`，`analysis/timing.json`）：

- 估计总量 0.173 A100·h；预算 4 A100·h，`budget_feasible = true`。
- 单 batch 训练峰值显存：K-WF 114.8 MB、K-WW 121.4 MB、K-WL 126.9 MB（调用数
  116k/162k/209k B calls），说明等参数量不等计算成本。
- 计时估计：real source 1.7 min、full train 2.5 min、adaptation 150 步 3.6 s。

实际 GPU 作业时长（`res-gpu0/1`，两次并行）：

| Job | 秒 | GPU |
|---|---:|---|
| timing | 20 | gpu0 |
| phase_a_source K-WW | 325 | gpu0 |
| phase_a_source K-WL | 159 | gpu1 |
| phase_a_source K-WF | 328 | gpu0 |
| discovery K-WW / K-WL / K-WF | 20 / 16 / 19 | gpu0/gpu1/gpu0 |
| eval E1 / E2 | 43 / 31 | gpu0/gpu1 |
| 合计 | **961 s ≈ 0.267 A100·h** | |

CPU 阶段（prepare/checks/select/freeze/finalize）不计入 GPU 预算。实际使用远低于
4 A100·h 硬预算；未因预算触发 `BUDGET_INFEASIBLE`。

---

## 9. 实际计算程序展示

完整 AST 与三个 occurrence 示例见 `analysis/program_asts.json`。选定程序为 `K-WL`：

```
P(i,j) = EdgeMLP(concat(a_i, a_j, e_ij))
W(i,j,k) = MLP_W(concat(P(i,j), P(j,k)))
B(i,j,k,l) = MLP_B(concat(W(i,j,k), P(k,l)))
E_v = mean P(i,v);  A_v = mean W with anchor j=v;  B_v = mean B with anchor j=v
h_v = LayerNorm(NodeMLP(concat(a_v,E_v,A_v,B_v,log1p(n_E),log1p(n_A),log1p(n_B))))
u = one 2-head full-graph attention (distance bias);  y = GraphMLP(readout(u))
C_H: 23×64 → shared 64→8 → 184→32→40 → per-position 8→64, zero-init output
```

E1 示例（support 图）：原子类别 [1,2,3,2,1]，四条键类型均为 0；canonical mapping
决定 6 个 W 调用与 4 个 B 调用，C_H 的五个输出 scatter 到该映射的五个真实节点。
E2 示例：原子类别 [1,3,0,2,1]，8 个 W / 4 个 B 调用。所有 W/B 调用只使用 H 内部
节点与边；同一程序的所有实例共享同一组参数。

干预（query 图，标准化预测）：

| Role | adapted vs source mean\|Δ\| | 移除高级 10 槽 | 用重新初始化 W/B 替换 |
|---|---:|---:|---:|
| E1 | 0.8341 | 0.3704 | 0.3725 |
| E2 | 0.7939 | 0.1617 | 0.1601 |

这些是内部计算变化，不是真实性质贡献；也不改变“复用未建立收益”的判定。

---

## 10. 结果如何解释、如何不解释

**可以说的：**

- 在固定合成机制中，三个候选里只有 K-WL 学到了足够好的源程序（源误差约 0.042 std）。
- 生成机制 Oracle 证明 8/32 个 support 标签足以约束新的 gamma 计算。
- 在本协议固定 C_H 与 150 步适应预算下，REUSE 没有把源程序能力转化为新结构查询
  收益；FRESH 与 UNBOUND 都优于 REUSE。
- 因此在本轮定义下，真实数据阶段的前置机制条件不成立；Phase B/C 不执行是协议
  要求，不是预算或环境问题。

**不能说的：**

- 不能说“真实分子上新结构复用失败”：Phase B 未执行。
- 不能说“真实变量绑定在真实数据上没有价值”：本轮的负信号来自合成机制。
- 不能把 support 拟合改善当作收益；query 未改善。
- 不能把 K-WF 更低的 discovery reuse score 当作可选证据：它不满足源性能资格线。
- 不能把单 seed、合成固定预算的结果当作确认性结论；也不能外推到其他宽度、
  步数或 C_H 容量。
- 未访问 Official Test；Official Valid 未参与任何训练或选择。

---

## 11. 交付物与可复现性

主要产物：

```
PROTOCOL.md                          冻结协议
configs/frozen.json                  机器可读冻结配置
code/rspl_{common,data,programs,model,adapt,synthetic,train,prepare,run,verify}.py
tests/test_rspl.py                   7 项测试（全部通过）
analysis/structure_families.json     候选池、beam、四族、子结构支持
analysis/split_manifest.json         源/支持/查询身份与 mask
analysis/checks.json                 训练前正确性检查
analysis/timing.json                 GPU 计时预检
analysis/synthetic_manifest.json     合成数据身份
analysis/selection.json              K_PRED/K_REUSE（phase_a）
analysis/freeze_phase_a.json         标签读取前的预测冻结
analysis/metrics_phase_a.json        E1/E2 与 bootstrap
analysis/metrics.json                汇总与本轮判定
analysis/program_asts.json           AST 与 occurrence/干预示例
analysis/promotion_phase_a.json      晋级条件与失败归因
analysis/run_manifest.json           全部阶段运行记录
results/phase_a/...                  源 checkpoint、曲线、逐图预测、adapter
data/synthetic_v1.npz                合成数据
data/structure_index.npz             真实子结构 bitmask
```

关键 commit：

- `42e8ac93`：协议、结构族、CPU 检查、冻结配置（正式训练前）；
- `b91ba3a0`：干净 worktree 的检查记录；
- `7cba8a59`：计时预检代码（峰值显存）；
- `60267569`：GPU 计时结果；
- `1e044c6f`：Phase A 源训练与 discovery；
- 结果/报告 commit 见最终答复（文件无法自引用自身哈希）。

远端运行记录可通过 `rr jobs` / `rr status <experiment>` 复核；每个 run 的 commit、
驱动、GPU、退出码记录在 `analysis/run_manifest.json` 与 rr meta 中。

---

## 12. 最终标签

```
SYNTHETIC_REUSE_NOT_ESTABLISHED
```

独立证据维度：

| 维度 | 状态 |
|---|---|
| 真实结构支持 | 充分（四族冻结成功；未进入真实训练） |
| 源程序学习（合成） | 成立（K-WL 0.0326 ≈ 0.042 std） |
| 生成机制可学习性（Oracle） | 成立（query RMSE 0） |
| 新结构少监督适应 | 未建立（M_REUSE ≈ M_ZERO，且差于 FRESH） |
| 已训练计算复用价值 | 未建立（REUSE 未优于 DIRECT/FRESH） |
| 真实变量位置绑定价值 | 未建立（UNBOUND 优于 REUSE） |
| 复用导向程序选择 | 无法识别（K_REUSE = K_PRED，仅一个合格候选） |
| 真实完整图性能 | 未测量（Phase B/C 未执行） |

# PROTOCOL — RSPL-v0（reuse_driven_structural_program_learning_v0）

本轮是一个**新的独立学习机制实验**，不是 DCC-L/LCRC 的改进轮。本文件在正式 GPU
训练前冻结；机器可读常量在 `configs/frozen.json`，结构族与划分身份在
`analysis/structure_families.json` 与 `analysis/split_manifest.json`，正确性检查在
`analysis/checks.json`。

核心问题：**能否仅通过完整图性质监督学习具有真实结构对应关系的计算程序，并利用
已有计算程序降低新结构计算的学习难度？**

不进行文献调研、不重新设计模型、不增加 seed/数据集/候选库/容量、不根据中间结果
调整实验。Official Test 从不访问。

---

## 1. 数据与访问边界

唯一真实输入：

```
tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz
sha256 = f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4
```

内容：Official Train 3360、Official Valid 420；无 Test 行、无 Test 标签、无全数据
标签数组。读取字段：

- `gine_{split}_atom_feat`（9 个类别字段）、`gine_{split}_bond_feat`（3 个类别字段）；
- `gine_{split}_node_ptr`、`gine_{split}_bond_ptr`、`gine_{split}_bond_u`、
  `gine_{split}_bond_v`；
- `raw_{split}_smiles`、`row_ids_{split}`、`labels_{split}`。

类别空间由 `ogb.graphproppred.mol_encoder.get_atom_feature_dims()`（本环境
`[119,5,12,12,10,6,6,2,2]`，共 174）与 `get_bond_feature_dims()`（`[5,6,2]`，共 13）
确定，逐字段 one-hot 后拼接。不构造 OGB dataset 对象，不打开含 Test 的公共缓存。

标签访问规则：

| 数据 | 允许用途 |
|---|---|
| SourceFit 标签 | 源训练、源标准化 |
| SourceDev 标签 | 源 checkpoint 选择 |
| D1/D2 查询标签 | 计算库选择（仅发现阶段） |
| E1/E2 查询标签 | **在全部独立评价预测冻结之后**才读取 |
| Official Valid 标签 | 仅 Phase C 的 checkpoint 选择与评估；不参与计算库选择 |

历史性能坐标只读核对（best Valid RMSE）：L-COMMON-s0 0.6295718323、L-COMMON-s1
0.6147501060、GX-EGO2-s0 0.5880013408、GX-FIXED-s0 0.5711874563、HSFE-s0 ≈0.63484、
L-WIDE-s0 0.6704486129。只复用数据隔离/rr 执行基础设施，不复用任何历史模型计算主体或
监督权重。

---

## 2. 计算程序库（三个固定候选）

宽度 `d = 64`；所有 MLP 为 `Linear → SiLU → Linear`，无 BatchNorm。

共享基础（三库逐位相同）：

```
a_i   = AtomMLP(x_i)                       # atom_dim -> 128 -> 64
P(i,j)= EdgeMLP(concat(a_i,a_j,e_ij))      # 128+bond_dim -> 128 -> 64
```

`P` 只读取节点 i、节点 j、物理键 i–j；每个物理键计算两个方向（同参数、角色顺序不同）。

第一级：

```
W(i,j,k) = MLP_W(concat(P(i,j),P(j,k))),   i,j,k 互异, edge(i,j), edge(j,k)
```

不要求 i、k 不相邻。

第二级（候选唯一差异，均 `128 → 128 → 64`，anchor = j）：

| 候选 | 绑定 | 表达式 |
|---|---|---|
| K-WW | i,j,k 互异；edge(i,j), edge(j,k) | `B = MLP_B(concat(W(i,j,k), P(i,j)))` |
| K-WL | i,j,k,l 互异；edge(i,j), edge(j,k), edge(k,l) | `B = MLP_B(concat(W(i,j,k), P(k,l)))` |
| K-WF | i,j,k,l 互异；edge(i,j), edge(j,k), edge(j,l) | `B = MLP_B(concat(W(i,j,k), P(j,l)))` |

三个候选：同参数量（379,415）、同形状模块从同一 seed-0 初态复制、同训练数据顺序。
调用次数、训练速度、显存占用必须分别报告，不能把等参数量当作等计算成本。

---

## 3. 完整图预测模型

程序状态归约（全部合法绑定；空集为精确 64 维零向量）：

```
E_v = mean{ P(i,v) : i adjacent to v }
A_v = mean{ W(i,j,k) : j == v }
B_v = mean{ B(...) : anchor j == v }
n_E_v, n_A_v, n_B_v = 调用计数
```

节点状态：

```
h_v = LayerNorm(NodeMLP(concat(a_v,E_v,A_v,B_v,log1p(n_E_v),log1p(n_A_v),log1p(n_B_v))))
NodeMLP: 259 -> 192 -> 128
```

单次两头全图注意力（每头 64 维；`dot/sqrt(64) + distance_bias[head,bucket]`；
bucket：0–8 → 0–8，≥9 → 9，不连通 → 10；含自身位置；padding 屏蔽）：

```
u_i = LayerNorm(h_i + OutputProjection(att_i))     # 只执行一次
```

统一读出：

```
g = concat(sum(u_i)/sqrt(N), mean(u_i), max(u_i), log1p(N))   # 385 维
y_hat = GraphMLP(385 -> 256 -> 128 -> 1)，前两层 SiLU + dropout 0.10
```

只有一个性质输出；无结构类型 embedding、无节点编号 embedding、无固定半径 ego、
无第二层注意力/GNN、无独立图预测分支。

---

## 4. 结构身份、候选池与冻结划分

### 4.1 身份

模板（P5 路径、T5 分支）与诱导条件：

```
P5: (0,1),(1,2),(2,3),(3,4)
T5: (0,1),(0,2),(0,3),(3,4)
```

五个真实节点诱导子图必须恰好只有模板的 4 条键。canonical key 使用原子属性第 0 列
（原子类别）、键属性第 0 列（键类型）、完整诱导连接关系；对模板的全部合法映射取
字典序最小的 `(5 个节点类别, 4 个键类别)`。P5 的自同构为正向/反向，T5 为节点 1/2
互换。保留产生 canonical key 的全部映射用于置换不变计算。一个五节点集合只计一次。

这是粗粒度带属性结构身份，不是全部 OGB 属性逐字段一致的结构 OOD。

### 4.2 候选池（只用 Official Train，未读标签）

- 枚举 P5/T5 occurrence；document frequency = 至少含一个该 key 的不同完整图数量；
- 保留 `80 ≤ df ≤ 450`；按 `(abs(df-128), canonical_key)` 排序；每模板取前 128；
- RDKit canonical SMILES 与 Bemis-Murcko scaffold 只用于身份去重与划分，不输入模型。

实际：P5 1157 个 key / 219,962 occurrences；T5 902 / 115,772；候选池 P5 128、T5 127。

### 4.3 四族选择

固定角色：`D1=P5 发现`、`D2=T5 发现`、`E1=P5 独立评价`、`E2=T5 独立评价`。

确定性宽度 16 beam search 依次扩展 D1→D2→E1→E2；每步约束：

1. `source_pool ≥ 2200`；
2. 每个已选 H 的 `exclusive_pool` 至少 64 个不同 scaffold；
3. 每个已选 H 的全部真实连通 2/3/4 节点诱导子结构在 `source_pool` 中至少 20 张图支持。

排序：最小 exclusive scaffold 数（大优先）→ exclusive scaffold 总数（大优先）→
source_pool 大小（大优先）→ canonical key 元组字典序（小优先）。取第一个合法完整
四元组。

**冻结结果**（`analysis/structure_families.json`）：

| Role | Template | canonical key | df | exclusive support | exclusive scaffolds |
|---|---|---|---:|---:|---:|
| D1 | P5 | [5,5,5,7,5,0,3,0,0] | 326 | 300 | 149 |
| D2 | T5 | [5,5,5,5,5,0,0,0,3] | 269 | 245 | 148 |
| E1 | P5 | [5,5,5,5,7,3,3,3,1] | 289 | 271 | 146 |
| E2 | T5 | [6,5,5,5,6,0,0,0,3] | 266 | 248 | 134 |

最小子结构支持：D1 40、D2 409、E1 79、E2 507（阈值 20）。beam 各层合法部分组合：
71 / 832 / 699 / 420；保留 16；最终取 rank 最小完整四元组。

### 4.4 支持/查询与源划分

对每个 exclusive_pool：每个 scaffold 只取一张图；图选择用
`SHA256("rspl-v0|family_key|canonical_smiles")` 最小者；按该哈希排序取前 64 张；
前 32 support、后 32 query。k=8 使用 support 前 8 张。所有模型共享相同 support/query；
support 与 query scaffold 不重叠。

`source_pool = 全部 Train − 含任一已选 H 的图`：2253 张。按 scaffold 分组，以
`SHA256("rspl-v0|source|<scaffold>")` 排序，依次取完整 scaffold 组直到 ≥10%：
SourceDev 226 张，SourceFit 2027 张。SourceFit 不含任何已选完整目标结构。

源训练标签只用 SourceFit；SourceDev 只用于源 checkpoint 选择；Official Valid 不参与
任何划分或计算库选择。support/query 行身份、scaffold、mask 见
`analysis/split_manifest.json`（sha256 已记录）。

---

## 5. 新结构程序 C_H 与适应对照

对目标 H 的全部真实 occurrence（canonical key 匹配；一个五节点集合一次），按
canonical mapping 收集：

- 13 个基础 64 维向量：5 个 `a_i` + 4 条模板键的双向 `P`（固定模板边顺序，各先正后反）；
- 10 个高级 64 维向量：`A_H_r`、`B_H_r`（r=0..4；H 内部全部 W/B 调用按 anchor 位置取
  均值，空集为 64 维零）。

REUSE 输入 = 23 个 64 维向量，固定顺序。高级计算必须调用源训练得到的 W、B
（不重训）；仅使用 H 内部节点与边。

C_H（所有对照完全相同）：

```
t_m = SiLU(Linear(64,8)(input_m))                # 23 个输入共享
r   = MLP_C(concat(t_1..t_23))                   # 184 -> 32 -> 40，reshape [5,8]
delta_r = Linear(8,64)(r_r)                       # 权重与偏置零初始化
```

置换不变：对同一 occurrence 的全部合法 canonical mapping 分别执行 C_H，按真实节点
scatter 后取均值；一个节点属于多个 occurrence 时再取均值；非目标节点 delta = 0。
`delta_v` 只写入 `B_new_v = B_v + delta_v` 槽位；随后使用原 NodeMLP、单次全图注意力
与 GraphMLP。不增加图级预测函数。

适应开始时必须 `max_abs(pred_adapter_init − pred_source) ≤ 1e-6`。

冻结：AtomMLP、EdgeMLP、原始 W、原始 B、NodeMLP、注意力、GraphMLP 及所有旧参数。

### 五种方式

| 方式 | 高级 10 槽 | 可训练 |
|---|---|---|
| REUSE | H 内冻结 W/B 的按位置均值 `A_H_r,B_H_r` | C_H |
| DIRECT | H 内每个节点的 incoming/outgoing P 均值（2 槽/节点） | C_H |
| REP | 源模型完整图 `A_v,B_v` 在 H 五节点的取值（2 槽/节点） | C_H |
| FRESH | 与 REUSE 相同绑定与表达式，但 W/B 为重新初始化的独立副本，只在 H 内执行 | C_H + 新副本 |
| UNBOUND | H 内全部 W/B 调用整体均值，重复到五个位置（丢失位置绑定） | C_H |

REUSE/DIRECT/REP/UNBOUND 可训练参数量必须相同（8,336）；FRESH 额外参数量
49,536（合计 57,872）。

FRESH 的 W/B 副本用同一构造代码与 seed-0 默认初始化重新生成，**不加载**任何源训练
权重；源模型自身的 W/B 保持冻结。

---

## 6. 训练配方

### 6.1 源训练

```
seed=0；batch=128；AdamW；peak_lr=1e-3；min_lr=1e-5；weight_decay=1e-5；
betas=(0.9,0.999)；eps=1e-8；clip=5；warmup=5 epochs；warmup 后逐 step cosine；
loss=标准化目标 MSE；标准化统计只用 SourceFit
```

每 epoch 评价完整 SourceDev；保存最低 SourceDev raw RMSE checkpoint（平局取更早
epoch）、final checkpoint、学习曲线、对齐预测；后续适应使用 best SourceDev
checkpoint。真实源 240 epochs；合成源 200 epochs。

### 6.2 新结构适应

```
seed=0；AdamW lr=2e-3；weight_decay=1e-3；updates=150；clip=5；
每步使用全部 k 张 support；loss=标准化目标 MSE（沿用 SourceFit 统计）；
源模型 eval + 冻结；C_H 无 dropout；无查询集 early stopping
```

k=0 不优化；所有方式使用相同源预测。k=8 与 k=32 独立初始化。

---

## 7. 阶段与晋级

### Phase A（合成机制检验，先行）

随机树：n∈{8..12}，从单节点开始，每步均匀选择当前度<4 的已有节点连接；边类别全 0；
`type∈{0,1,2,3}` one-hot，`x∈{−1,+1}` 为原始数值属性。seed=0。

目标族（type，边类别 0）：

```
D1: P5 [0,1,2,1,0]   gamma=+1.0
D2: T5 [0,1,2,3,0]   gamma=-1.0
E1: P5 [1,2,3,2,1]   gamma=+1.4
E2: T5 [1,0,3,2,1]   gamma=-1.4
```

SourceFit 3000、SourceDev 300（源图拒绝含任一完整目标结构）；每族 support 32、
query 128（从模板出发按同一附加规则生成，拒绝含其他三族）。完整图按节点完整属性与
连接关系精确去重；所有身份在生成标签前固定。

隐藏生成机制（只在生成器中）：

```
W_true(i,j,k) = x_i x_j x_k          (W 绑定)
L_true(i,j,k,l) = W_true * x_l       (K-WL 绑定)
z_v = 0.8*mean(W_true anchored at v) + 1.2*mean(L_true anchored at v)
y = max(z) + 0.5*mean(z) + 0.2*mean(z)^2
P5: q_H = W_true(0,1,2)*W_true(2,3,4)
T5: q_H = W_true(1,0,2)*W_true(0,3,4)
目标图中：z_v += mean_{occ contains v}(gamma_H * q_H)
```

生成函数、W_true、L_true、q_H 不进入学习算法。

Oracle：生成机制 Oracle 用 support 标签在 `[-2,2]`、步长 0.01 网格选 gamma（只用
support MSE），查询预测在读取查询标签前冻结；结构 Oracle 即正常训练的 K-WL。

晋级条件（全部满足）：

1. 生成机制 Oracle 平均 query RMSE ≤ `0.02 * source_fit_target_std`；
2. K_REUSE 的 SourceDev RMSE ≤ `0.35 * std`；
3. `M_REUSE ≤ 0.90 * M_ZERO`；
4. `M_REUSE ≤ 0.90 * min(M_DIRECT,M_REP,M_FRESH)`；
5. E1、E2 各自对 k=8,32 平均后 REUSE 不差于该族最好 DIRECT/REP/FRESH。

失败则 `SYNTHETIC_REUSE_NOT_ESTABLISHED`，不进入 Phase B。

### Phase B（真实 MolLipo）

三个候选独立源训练；按第 8 节选 K_PRED/K_REUSE；D1/D2 的 REUSE k=8,32 只用于发现；
在 E1/E2 上正式执行五种方式 × k∈{0,8,32}。评价：原始单位 RMSE（主）、MAE（辅）、
学习曲线、新增参数量、预测变化、真实调用次数。

主复用信号（全部满足）：

1. `gain_reuse = min(M_DIRECT,M_REP,M_FRESH) − M_REUSE ≥ 0.02`；
2. `M_ZERO − M_REUSE ≥ 0.02`；
3. E1、E2 分别平均 k=8,32 后 REUSE 不差于各自最好 DIRECT/REP/FRESH；
4. 高级程序真实调用发生，旧模型参数 SHA-256 不变。

`gain_binding = M_UNBOUND − M_REUSE` 单独报告；只有 REUSE 优于 UNBOUND 才报告位置
绑定正面信号。

### Phase C（正常完整图预测）

仅在 Phase B 主复用条件成立后执行。完整 Official Train 3360、360 epochs、batch 128，
其余同 6.1；评估 Official Valid 420。从头训练两个单模型（不加载 Phase B 参数）：

- FULL-REUSE：选定 K_REUSE，无目标专属 C_H；
- FULL-FLAT：相同基础计算、W、第二级真实绑定范围、归约、NodeMLP、注意力、读出；
  唯一变化是第二级 B 不调用 W，而直接由相应的 P 重新学习：

```
K-WW: MLP(concat(P(i,j),P(j,k))),        128->128->64
K-WL: MLP(concat(P(i,j),P(j,k),P(k,l))), 192->96->64
K-WF: MLP(concat(P(i,j),P(j,k),P(j,l))), 192->96->64
```

第二级参数量与复用版相等或仅差 32，其余逐项匹配。报告 best/final/last20 Valid RMSE
与 Train RMSE。性能坐标：≤0.630 接近 L-COMMON-s0；≤0.600 值得继续研究；≤0.588
接近 GX-EGO2；≤0.571 接近 GX-FIXED（描述性坐标，不是因果匹配）。

---

## 8. 计算库选择

```
K_PRED = source_dev_RMSE 最低者
eligible(K) ⇔ source_dev_RMSE(K) ≤ source_dev_RMSE(K_PRED) + 0.03 * source_fit_target_std
reuse_score(K) = mean(RMSE(D1,8), RMSE(D1,32), RMSE(D2,8), RMSE(D2,32))
K_REUSE = eligible 中 reuse_score 最低者
```

平局：SourceDev RMSE 更低 → K-WW/K-WL/K-WF 顺序。K_REUSE 冻结后不得根据 E1/E2
结果重选。若 K_REUSE == K_PRED，如实报告；若不同，在 E1/E2 额外评价 K_PRED 的
REUSE k=8,32（只用于比较选择规则，不改变 K_REUSE）。

---

## 9. 标签冻结流程

命令分层强制隔离：

```
phase_*_eval     只保存 E1/E2 预测（不读取查询标签）
phase_*_freeze   校验每个预测文件 SHA-256，写 analysis/freeze_*.json
phase_*_finalize 校验 freeze 后读取 E1/E2 标签并计算指标
```

freeze 记录 `independent_query_labels_read: false`。Oracle 查询预测也在 freeze 前
生成并纳入哈希。所有阶段写 `analysis/run_manifest.json`。

---

## 10. 正确性检查（训练前必须全部 PASS）

数据：隔离缓存 SHA-256、Train/Valid 数量、键端点、有向边↔物理键映射、计算实例不跨
图、源图不含四种目标结构、support/query scaffold 不重叠。

结构程序：独立 Python 枚举器 vs 生产执行器（随机小图 + 100 张真实小图）；变量互异；
真实边关系；H 诱导连接精确；H 内部调用只读 H 内部节点/边；同一程序全部实例共享参数。

不变性：随机节点重编号后源预测、canonical key、occurrence 数量、适应后预测不变
（`1e-5`）；边顺序、batch 顺序、单图/多图 batch 一致。

适应：k=0 五种方式完全一致；C_H 零初始化保持原预测（`1e-6`）；两次非平凡更新得到
有限非零梯度；FRESH 独立副本；REUSE/DIRECT/REP/UNBOUND 参数量一致；源参数 SHA-256
不变；非目标节点 B 状态不变；删除 C_H 恢复原预测。

选择：发现阶段不读取 E1/E2 查询标签；从保存指标可确定性复现选择；预测在标签前冻结；
Official Valid 不参与计算库选择。

实现错误修复后重检；不得把实现问题当作机制失败。

---

## 11. 预算与执行顺序

单 seed 0；GPU 硬预算 4 A100·h；res 两张 A100，独立任务并行（非 DDP）。严格顺序：

1. 实现模型/执行器/适应机制（本 commit）；
2. CPU 正确性检查，冻结真实结构族划分；
3. 真实计时预检（GPU），写 `analysis/timing.json`；
4. Phase A（合成）；
5. Phase A 晋级后 Phase B；
6. Phase B 主信号成立后 Phase C；
7. 核验、报告、提交。

若预检显示预算不足，报告 `BUDGET_INFEASIBLE`，不缩水模型/horizon/对照/support。

---

## 12. 报告与判定

必须报告：源模型表（SourceDev RMSE、discovery reuse score、Selected）；E1/E2 的
`RMSE@0/8/32`；`M_arm`、`gain_reuse`、`gain_binding`；K_PRED vs K_REUSE 独立评价；
新增可训练参数量；实际 GPU 时间；Phase C 的 best/final/last20（若执行）。

同一结构族内相同 query 分子配对 bootstrap 1000 次、seed=1703，报告主要 RMSE 差 95%
区间；只反映查询样本不确定性，不是训练 seed 或结构类型总体不确定性。

判定标签：

- `INSUFFICIENT_REAL_STRUCTURE_SUPPORT`
- `SYNTHETIC_REUSE_NOT_ESTABLISHED`
- `REAL_REUSE_NOT_ESTABLISHED`
- `REUSE_SIGNAL_WITHOUT_COMPETITIVE_PERFORMANCE`
- `PROMISING_STRUCTURAL_PROGRAM_REUSE`（真实复用条件成立且 FULL-REUSE Valid ≤0.600）

另行注明：位置绑定价值、复用导向选择是否有独立价值、FULL-REUSE vs FULL-FLAT、
是否达到 GX-EGO2/GX-FIXED。不得用最终标签掩盖某个机制维度的失败。

---

## 13. 明确不声称

- 不声称全部 OGB 属性意义上的完全 OOD；
- 不声称多代持续增长计算库；
- 不声称内部调用变化等于真实性质贡献；
- 不把单 seed 探索结果当作确认性结论；
- 不把等参数量解释为等计算成本。

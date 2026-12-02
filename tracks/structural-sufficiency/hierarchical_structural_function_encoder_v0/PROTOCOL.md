# PROTOCOL — hierarchical-structural-function-encoder-v0

冻结于正式训练之前（同一 commit 包含本文件、`configs/experiment.yaml`、代码与
`analysis/checks.json`）。机器可读常量见 `configs/experiment.yaml`；历史参照的实际产物
核对记录见 `analysis/checks.json`。

## 0. 研究问题

最近三轮瓶颈定位把差距依次指向读出、容量和局部计算范围。本轮只检验一个新的方法假设：

> 在固定局部结构范围（真实 radius-2 诱导 ego）内，把共享非线性学习放在**真实内部构件**
> （有向物理键与原子构件）上，并在构件计算之后形成**完整结构状态**，能否提高独立结构
> 模型的泛化性能？

本轮只做一个性能筛选。不做机制搜索，不加 seed、宽度、半径、对照臂或额外监督目标。

## 1. 冻结参照

只读继承：

* `common_readout_confirmation_v1`：隔离缓存、seed0 初态、共同读出、修复后的边装配、`Rf`；
* `structural_encoder_bottleneck_v0`：`seb_ego.py` 的真实 radius-2 诱导 ego 映射、
  `seb_data` collate（含 `cache_rows` / `split_key`）、历史产物与 `Rf` 循环；
* `common_readout_bottleneck_localization_v0`：`L-COMMON-s0`；
* 原始 LCRC-C1 编码器：`lcrc_readout_context_pilot_small_v1/code/cr_models.py` 与
  `lcrc_lipo_model_dissection_v1/code/dissect_model.py` 的 atom/bond encoder 定义。

性能参照（从实际提交产物重算，`analysis/checks.json.inherited`）：

| Model | Best | Final | Last20 |
|---|---:|---:|---:|
| L-COMMON-s0 | 0.6295718323116319 | 0.6553327184614035 | 0.6557871707363987 |
| L-COMMON-s1 | 0.6147501059712045 | 0.6474962317359425 | 0.6487490861099058 |
| GX-EGO2-s0 | 0.5880013407576922 | 0.6057809881113435 | 0.6033203543110923 |
| GX-FIXED-s0 | 0.5711874563427662 | 0.5898375459940420 | 0.5841787276945956 |

核对方式：逐 epoch 曲线重算 best/final/last20；用 `best_predictions.npz` 的对齐 Valid
预测重算 best RMSE；与各轮 `main_metrics.csv` 逐字段比对；记录产物 sha256。任务转录值与
实际产物一致。`L-COMMON-s1` 只作冻结参照，不用于晋级判定。

## 2. 数据与结构对象

* MolLipo 完整 Official Train 3360 / Valid 420。
* 训练进程只读 `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  （sha256 `f737da46…`）。不打开公共原始缓存，不构造/读取/评价 Official Test。
* 直接复用 `seb_ego.py` 的真实 radius-2 诱导 ego：
  * 每个原子对应一个完整诱导 ego（共 90,514 Train / 11,467 Valid 个 ego）；
  * 保留 ego 内全部真实物理键，每条有向边显式映射到真实物理键；
  * 每个 ego 内原子准确 shell：0、1、2（BFS 距离；独立 scipy 参考全量核对）；
  * 记录 node→ego、root、root row、directed edge→physical bond 映射；
  * 不截断、不选择部分 ego、不枚举额外 motif；
  * 原始原子属性/描述符和原始键描述符按索引复用，不重算截断图描述符。

## 3. 模型

### 3.1 底层内容编码

完全继承 LCRC-C1 原始 atom encoder 和 bond encoder：

```
a_u = AtomMLP(atom_feat_u)                 51 -> 128 -> 96
b_e = BondMLP([a_u+a_v, |a_u-a_v|, a_u*a_v, bond_feat_e])  301 -> 160 -> 96
scalar9_u = (atom_scalar_u - Train mean) / Train std
```

* atom/bond encoder 初态与历史 L-COMMON seed0 逐位一致（`content_encoder` hash
  `68a165bb…`；历史 C1 trunk hash `ed0afda…`）；
* 原 `LocalContent` 的 S1/S2 embedding/statistics 与原 `LocalMLP` **不构造**；
* 不存在旧结构表示作为预测旁路；
* `a`、`b` 始终是初始内容编码，不读取任何更新后的构件状态。

### 3.2 真实内部键构件函数

对每个 ego 内的有向真实键 `w→u`（`u` 为接收端）：

```
x_uw = concat(a_u, a_w, b_uw,
              onehot(shell_u, 3),
              onehot(shell_w, 3))                    # 294
p_uw = MLP(294 -> 64 -> 64)(x_uw)                    # Linear -> SiLU -> Linear
```

所有 ego、全部键方向共享同一个 MLP。`b_uw` 来自继承的对称 bond encoder；方向只通过
`a_u/a_w` 的顺序与两个 shell one-hot 进入。

### 3.3 内部构件函数

对每个 ego 内的原子 `u`：

```
p_sum_u = sum_{w adjacent to u inside ego} p_uw
x_u = concat(a_u, scalar9_u, onehot(shell_u,3), p_sum_u,
             log1p(degree_inside_ego_u))              # 173
c_u = MLP(173 -> 128 -> 64)(x_u)
```

所有内部构件共享同一函数。无入射键时 `p_sum_u` 为精确零。不得使用 `c_w` 更新 `c_u`；
不做任何迭代 hidden-state 传播。

### 3.4 完整根结构函数

对每个根 `v` 的 ego：

```
C1 = sum_{shell=1} c_u
C2 = sum_{shell=2} c_u
M1 = C1 / max(1, n1)
M2 = C2 / max(1, n2)

x_v = concat(a_v, scalar9_v, c_v, C1, C2, M1, M2,
             log1p(n1), log1p(n2))                   # 427
h_v = LayerNorm(MLP(427 -> 156 -> 64)(x_v))
h_v = Dropout(0.1)(h_v)
```

每个原图原子恰好产生一个 `h_v`。shell 为空时对应 sum/mean 为零。所有新 MLP 采用原始
PyTorch `nn.Linear` 默认初始化；所有新模块从**一个独立的确定性 seed-0 流**构造
（`fork_rng` + `manual_seed(0)`，构造顺序固定，`new_modules` hash `58def088…`）。

参数算术（代码断言，非假设）：

| Module | Params |
|---|---:|
| atom/bond encoder | 82,816 |
| internal bond component | 23,040 |
| internal atom component | 30,528 |
| root function + LayerNorm | 76,944 |
| encoder total | 213,328 |
| CommonReader | 123,649 |
| total | 336,977 |

与 L-COMMON 的 337,025 参数相差 48。

### 3.5 读出

完全继承 L-COMMON 的 `CommonReader`：

* 64 维 `h_v` 后补 64 个精确零；
* reader 初态与历史 seed0 逐位一致（`reader` hash `2d15bc42…`）；
* 所有图级统计、global42、非线性预测器保持不变；
* 单模型端到端训练。

禁止：GINE、递归消息传递、教师/蒸馏、监督 checkpoint warmstart、独立预测残差、额外
监督目标。本轮不保留任何旧结构预测旁路。

## 4. 正确性检查（训练前必须全部 PASS）

`python hsfe_run.py checks` → `analysis/checks.json`、`analysis/checks_summary.json`。
只做任务要求的八类必要检查，不做大规模结构审计：

1. **inherited / init**：隔离缓存 sha256、split 大小、无 Test 键；spec/norm/scaler；
   历史四行从实际产物重算并比对；atom/bond 初态逐位等于历史 C1 seed0；reader 逐位等于
   历史 seed0；新模块可确定性重建；参数 82,816 / 23,040 / 30,528 / 76,944 / 213,328 /
   123,649 / 336,977；seed0 batch order `85582e73…`。
2. **ego_mapping**：全部 3,780 个分子的 ego 球、诱导键、方向、root row、node→ego 与
   独立 scipy 距离逐分子比对；shell 只取 0/1/2，每个 ego 恰好一个 shell-0 根；
   batch 装配与继承 `EgoIndex.build` 逐张量一致。
3. **vectorized_vs_loop**：对 3 个真实 Train 分子，全部 ego 的 bond p、atom c、C1/C2、
   h 与独立 Python 显式循环一致（容差 1e-5）。
4. **renumbering**：原子重编号、物理键/有向边顺序、ego 内局部节点重编号、eval batch
   isolation（chunk 64/7/1、反序、子集）均保持结果。
5. **outside_ego**：修改 ego 外原子/键描述符不影响该根编码；目标 ego 内已缓存原始描述符
   不变；至少一个其他根确实响应扰动。
6. **no_cross_ego**：单个 ego 单独计算与放在完整分子中计算得到相同 c/h；构件只读
   a/b/shell/p_sum/degree，不读其他构件 hidden state；不同 ego 之间无学习状态交换。
7. **same_structure**：相同完整带属性根结构在 eval 下重复前向一致；单独 vs 批量预测一致。
8. **gradients / witness**：所有新模块梯度有限非零；合成输入保持总输入消息相同、仅改变
   内部构件归属时，p_sum、c、C1、h 均不同（表达能力 witness，不宣称真实分子性能瓶颈）。

## 5. 训练与预算

* 仅 HSFE seed0 一个正式训练单元。
* 完整继承 `Rf`：360 epochs，batch128，eval batch256，标准化目标 MSE，AdamW
  peak 1e-3 / min 1e-5，wd 1e-5，betas (0.9,0.999)，eps 1e-8，warmup5 epochs，per-step
  cosine，clip5；27 step/epoch，9720 step；每 epoch 全量 Train/Valid 评价；严格最低 Valid
  raw RMSE 选 best（平局取更早 epoch），同时保存 final checkpoint。
* 与历史 seed0 相同的 batch order（`85582e73…`）。
* 向量化 gather/scatter，不逐 ego 执行 Python 网络调用。
* GPU 目标 0.25 A100·h，硬上限 0.40 A100·h；GPU 阶段墙钟硬上限 25 分钟。
* 正式运行前用 3 个截断 epoch 做计时预检并外推 360 epoch。若超硬上限：只报告
  `COMPUTE_BLOCKED`，不缩减数据、不修改训练配方。

## 6. 评价与决定

报告 best、final、last20、Train RMSE@best、完整曲线与 GPU 成本。主要比较：

* HSFE vs L-COMMON-s0；
* HSFE vs GX-EGO2-s0；
* HSFE vs GX-FIXED-s0。

用相同行的对齐 Valid 预测做配对 scaffold-cluster bootstrap（2000 次，seed 1703；
只反映数据重采样不确定性，不是 seed 变异）。

### 晋级

`STRUCTURAL_FUNCTION_PROMISING` 当且仅当：

1. best Valid RMSE ≤ 0.600；
2. final 相对 L-COMMON-s0 改善 ≥ 0.020；
3. last20 相对 L-COMMON-s0 改善 ≥ 0.020；
4. 全部正确性检查通过。

### 附加信号

若 best Valid RMSE ≤ GX-EGO2-s0 best（0.5880013407576922），另报
`LOCAL_GNN_LEVEL_SIGNAL`。不宣称统计等价或已超越 GNN。

### 未晋级

若未达到晋级标准：

* `MODEST_GAIN_NOT_PROMOTED`：相对 L-COMMON-s0 的 best/final/last20 至少一项改善 ≥0.005，
  但晋级条件未全部满足；
* 否则 `NO_MATERIAL_ADVANCE`。

## 7. 归因边界与停止

即使取得收益，也只能归因于**整个新编码器设计**（真实内部键构件 + 原子构件 + 完整根状态 +
聚合顺序 + 参数量），不能单独归因于“真实内部组织”或“聚合顺序”；这些需要后续匹配控制。

本轮到此停止：不加 seed、不加宽度、不扩大 radius、不加对照臂、不追加大规模结构审计。
交付：`REPORT.md`、`PROTOCOL.md`、配置、代码、正确性记录、主指标、曲线、checkpoint、
对齐 Valid 预测、实际成本与最终 commit SHA。

# PROTOCOL — common-readout-bottleneck-localization-v0

冻结于正式训练之前。机器可读常量在 `configs/experiment.yaml`，跑完后的冻结记录在
`analysis/prepare.json`、`analysis/checks.json` 与两臂的 `results/<arm>/run.json`。

一句话：**在同一个不刻意限制表达能力的统一读出下，独立结构模型（LCRC-C1）与较强
GNN（GINE-Gx）的性能差距是否仍然存在？** 本轮只做瓶颈定位，不做架构搜索。

---

## 1. 两条正式训练臂

| Arm | 编码器 | 来源（只读复用） | 读出 |
|---|---|---|---|
| `L-COMMON` | 原始 LCRC-C1 `LocalTrunk`（64 维） | `lcrc_readout_context_pilot_small_v1/code/cr_models.py` | 统一读出 |
| `GX-COMMON` | 原始 Gx `GineTrunk`（128 维，5×GINE+BN+残差+dropout） | `gnn_route_clarification_8h_v1/code/gr_models.py` | 统一读出 |

* 两者都是**从头独立训练**：不加载任何历史监督权重，不冻结，不蒸馏，不用彼此的表示
  或预测做监督。
* `L-COMMON` 不实例化原始 `f`/`rho`；`GX-COMMON` 不实例化原始 `DenseHead`。
* 编码器初始化按历史构造复现（`INIT_SEED_CANONICAL=0` / `INIT_SEED_GX=0`，Gx 的
  convs/BN 继承 G0 canonical state）。可核验的身份哈希（与历史
  `gnn_route_clarification_8h_v1/analysis/prepare.json` 的 `init_hashes` 逐位一致）：

```
c1 (DissectLCRC full state) = 7da553949f0b5f9b284ea6b209aca9c19027f8197cd5b670d3dc0650a9770f6b
g0 (DenseGraphModel G0)    = a5882e1c1436a5905099921f924cfbe54a985b7240d3781d718cb552ead96486
gx (DenseGraphModel Gx)    = 34f24eefa00e11d5c0a1cfcd3d5ca836c8b6389a6ccc4cdf0becd33ee4529aaa
```

* 不做容量匹配。两臂有效输入维度都是 128（L 为 64+64 精确零），但编码器参数量不同
  （213,376 vs 340,485），必须如实报告。

## 2. 统一读出（唯一的新组件）

```
q_i = SiLU(Linear(128,128)(h_i))          # 带 bias 的默认 nn.Linear

s1 = sum_i h_i
m1 = s1 / n
m2 = sum_i (h_i * h_i) / n
sq = sum_i q_i

z  = concat(s1, m1, m2, sq, global42_normalized, n, log1p(n))     # dim 556 = 4*128+42+2

pred_std = Linear(556,192) -> SiLU -> Dropout(0.1) -> Linear(192,1)
```

* LCRC 进入公共接口的方式：64 维 `h` 后补 **64 个精确零**（`torch.zeros` 拼接；检查里
  断言整列为 0），不加 adapter，不改 LCRC 隐藏宽度。
* `global42_normalized` 使用原始 LCRC Train-only 标准化（`fit_norm(..., source="official-train")`），
  两臂的 reader buffer 与各自编码器 buffer 逐位相同（检查断言）。
* 读出参数量固定 123,649。q 层与共同预测器在同一独立 seed0 流上初始化一次，
  然后**逐位复制**到两臂（检查断言 state hash 相同）。
* 不新增任何输入结构特征。

## 3. 读出能力正对照（eval mode，不训练）

必须证明共同读出在 eval 函数族上**包含**两种原始读出：

* **Gx**：原始 `DenseHead('Gx')` 读 `[sum h, mean h, global42, log1p n] -> 128 -> SiLU -> dropout -> 1`。
  eval 下 dropout 为恒等。共同读出把 s1/m1/global42/log1p_n 四个 block 的权重逐位拷入，
  m2 与 sq 权重置零，其余隐藏单元置零，即精确表达。
* **LCRC**：原始 `f = MLP(64→64→1, SiLU, 含 bias)`，`rho = MLP(171→64→1, SiLU, 含 bias)`，
  `rho` 输入顺序 `[global42, mean h64, mean h²64, log1p n]`，`pred = Σ_v f(h_v) + rho(...)`。
  * f 的第一层激活放进 `q`（q 的前 64 行 = `f.lins[0]`，前 64 列有效，其余列因补零无效）；
  * `Σ_v f(h_v) = w2f·sq + b2f·n` 是 `(sq, n)` 的**线性函数**；用恒等式
    `SiLU(x) − SiLU(−x) = x` 由**两个隐藏单元**（权重 `±(w2f, b2f)`，输出权重 `±1`）精确实现；
  * rho 的 64 个隐藏单元分别读取 m1[0:64]、m2[0:64]、global42、log1p n 的全部 171 个输入；
  * 需要隐藏单元 64 + 64 + 2 = 130 ≤ 192。
* 判据：在 32 行真实 Valid batch 上，与随机 native head 的 eval 输出
  `max_rel_diff ≤ 1e-4`（`_close` 以 `max(1,|ref|)` 归一）。
* 该构造参数**不用于正式训练初始化**；只声明函数族包含关系，不声明优化难度相同。
* 如果历史实际代码（激活、宽度、bias 实现）与上述假设不符，报告 `BLOCKED_INTERFACE`，
  不自造其他读出。**本轮实测相符**（SiLU、两层 MLP 均带 bias、f=64→64→1、rho=171→64→1）。

## 4. 数据与预算

* `ogbg-mollipo`：Official Train 3360 / Official Valid 420（完整，不降采样）。
* **Official Test 全程不访问**：`cbr_data.assert_split` 只允许 `train`/`valid`；不构造
  Test batch、不读 Test target、不评分、不读历史 Test 预测。冻结缓存 npz 文件整体包含
  Test 块（文件级事实），但本轮的代码路径从不索引它。两阶段都记录 `test_accessed=false`。
* seed0；只有 L-COMMON 与 GX-COMMON 两个正式训练臂。
* 预算：GPU 目标 0.45 A100·h、硬上限 0.65 A100·h；GPU 阶段墙钟硬截止 25 分钟。
  不追加种子、超参数、数据集或模型。
* 计时预检（`timing`，2 epoch，schedule 仍按 360 epoch 计算）只决定预算可行性，
  不修改 recipe、不缩减数据。

## 5. 训练协议（严格复用历史 Rf）

| 项 | 值 |
|---|---|
| epochs | 360 |
| batch | 128（27 steps/epoch，共 9720 steps） |
| eval batch | 256，每 epoch 全量 Train/Valid |
| loss | 标准化目标 MSE（Train-only mean/std） |
| optimizer | AdamW，peak LR 1e-3，min LR 1e-5，wd 1e-5，betas (0.9,0.999)，eps 1e-8 |
| schedule | 5 epoch 线性 warmup（0.1→1.0×peak，135 steps）后逐 step cosine（`gr_common.lr_at('Rf')`） |
| clip | grad norm 5 |
| batch order | `np.random.default_rng(0).permutation`，构造完成后 `set_global_seeds(0)` |
| 选择 | 严格最低 Valid raw RMSE，平局取更早 epoch |
| 保存 | best checkpoint + final checkpoint + 对齐 Valid 预测 + 曲线 |

只跑 Train 和 Valid。不调用任何会构造或评价 Official Test 的历史入口
（`gr_train.run_trajectory` 的 `C.SPLITS` 三元组未被使用；本目录重写了同语义训练循环）。

## 6. 最小正确性检查（`cbr_run.py checks`）

1. Train/Valid 行身份、标签、scaler（Train-only，均值方差与历史 `prepare.json` 逐位一致）、
   cache/spec 哈希、原子/键序一致性、GINE 张量与历史 `gr_data.GineCache` 逐张量相等；
2. 两臂编码器初始权重与历史构造逐位一致（c1/g0/gx 三个哈希）；
3. 共同读出初态逐位一致（state hash）；
4. 参数清点（encoder/reader/total）、有效输入维度（128，L 后 64 列精确零）、z=556、
   global42 两臂一致、梯度流（编码器与读出的每个参数都拿到有限非零梯度）；
5. 原子重编号（L：raw→cache 重建；Gx：张量置换）、边序、eval batch 隔离；
6. native readout 表达能力 witness（Gx + LCRC）。

**预检中发现的继承性质（冻结前记录，不修改）**：历史 `GineTrunk.encode_edges` 用
`cat([bond_feat, bond_feat])` 生成有向边特征，而消息图的边序是"每图 [u→v 块, v→u 块]"。
单分子 batch 精确；多分子 batch 时第二块会取到其它分子的键特征（eval chunk=256 时
99.47% 的有向边如此）。这是**历史 Gx 编码器本身**的性质，历史 Gx-native 与 GX-COMMON
以完全相同的 collate、batch 顺序与 eval 分块共享它，因此读出比较不受影响。本轮按协议
保留编码器原样，只在检查与报告中如实记录（`analysis/checks.json.invariance`），
不修改编码器、不做对齐修复。

## 7. 结果与判定

四行主表：历史 L-native、历史 Gx-native（均取 `gnn_route_clarification_8h_v1/analysis/tables/stage1.csv`
的 mollipo/Rf 行）、L-COMMON、GX-COMMON；列：Encoder params、Reader params、Best Valid
RMSE、Best epoch、Final Valid RMSE、Train RMSE@best、GPU-h。

```
D_old    = RMSE(L-native) - RMSE(Gx-native)
D_common = RMSE(L-COMMON) - RMSE(GX-COMMON)
gain_L   = RMSE(L-native) - RMSE(L-COMMON)
gain_G   = RMSE(Gx-native) - RMSE(GX-COMMON)
```

另报 best / final / 末20 epoch 平均，以及新训练两臂的配对 scaffold-cluster bootstrap CI
（Bemis-Murcko scaffold 为簇，Valid 420 行，2000 次重采样）。历史参照属于历史轨迹比较，
不宣称与新运行构成完全同轮的随机性控制。

决策规则（本轮研发决策尺度，不是统计等价检验）：

* **A. READOUT_RELEVANT**：GX-COMMON 相对历史 Gx-native 退步 ≤0.02；L-COMMON 相对
  历史 L-native 改善 ≥0.03；D_common ≤ D_old/2；final 与末20 epoch 无明显反向结论。
* **B. ENCODER_SIDE_GAP_REMAINS**：GX-COMMON 保持历史 Gx 水平；L-COMMON 仍比 GX-COMMON
  差 ≥0.04；final 与末20 epoch 也保留明确差距。
* **C. COMMON_INTERFACE_NOT_VALIDATED**：GX-COMMON 比历史 Gx-native 退步 >0.02。
* **D. MIXED_OR_UNRESOLVED**：其他结果或方向冲突。

同时独立报告新模型是否达到实际竞争性性能。无论结果如何，本轮不自动启动下一阶段。

## 8. 交付

`PROTOCOL.md`、`REPORT.md`、`code/`、`configs/`、`analysis/`（检查、曲线、bootstrap、
`main_metrics.csv`、`decision.json`）、`results/<arm>/`（checkpoint、对齐 Valid 预测、
curve.csv、trajectory.json、run.json）。最终回答：①统一读出是否保留两种原始读出表达能力；
②独立结构模型获得多大实际收益；③强 GNN 性能是否保住；④差距是否明显缩小；
⑤下一代架构优先改哪一侧、目前还不能排除什么。

# R2-MOMENT-MLP 跨数据集试点 v0 — 报告

- Round：`r2-moment-cross-dataset-pilot-v0`
- 协议：`PROTOCOL.md`（正式训练前冻结，commit `5e285459`）
- 代码：commit `c814d246`（唯一改动是 manifest 记账与计时器修复，见 `analysis/deviations.json` D3）
- 训练：2 个训练单元，seed 0，从头训练，`res-2` / c05 / A100-PCIE-40GB，驱动 525.85.12，torch 2.5.1+cu124
- 官方 Test：**未读取、未推理、未评分**

## 0. 一句话结论

**判定：`BOTH_BELOW_REFERENCE`。**

同一套显式 R2 局部编码 + 440 维矩状态 + 自由 MLP 读出，在**完整官方 Train、完整目标
horizon** 下迁移到两个数据集都没有达到历史强参照带：

| 数据集 | 指标 | 本轮 best | 判定带 | 历史强参照 |
| --- | --- | ---: | --- | ---: |
| ZINC | Valid MAE（越低越好） | **0.11995** | CLEARLY_BEHIND（> 0.083537） | DCC-L 4-seed mean 0.075990 / seed0 0.078537 |
| PCBA | Valid AP（越高越好） | **0.24472** | BEHIND_W2（< 0.265273） | W2 0.265273 / FIXED1 s0 0.275847 |

两个 horizon 都完整跑完（ZINC 600/600，PCBA 25/25），预算也远未触顶
（0.966 A100·h，并行墙钟 39.5 分钟），因此**不是** `INCONCLUSIVE_BUDGET`，
也不能用「训练不足」解释这两个数字。

## 1. 运行了什么

| | ZINC | PCBA |
| --- | --- | --- |
| 数据 | PyG `ZINC(subset=True)`，官方 Train 10,000 / Valid 1,000 | 官方 `ogbg-molpcba` scaffold split，Train 350,343 / Valid 43,793 |
| 使用 Train | 10,000（全量） | 350,343（全量） |
| 任务 | 标量回归，raw-y L1 | 128 任务二分类，masked BCE |
| 指标 | raw-y MAE | 官方 OGB macro AP |
| 配方 | ZINC R0（AdamW 1e-3→1e-5，wd 1e-5，500 步 warm-up，clip 5，batch 128，dropout 0） | W2/FIXED1 从头配方（AdamW 3e-5→3e-4→1e-5，40-epoch 日程前缀，wd 1e-3，clip 5，batch 128，dropout 0.10） |
| Horizon | 600 epochs / 47,400 steps（完整） | 25 epochs / 68,450 steps（完整目标） |
| 参数 | 276,830（encoder 173,533 + readout 103,297） | 428,495（encoder 312,879 + readout 115,616） |
| 墙钟 | 18.5 min | 39.5 min |
| GPU·h | 0.308 | 0.659 |
| 峰值显存 | 130,169,344 B (124 MiB) | 97,936,896 B (93 MiB) |

两卡并行墙钟 39.5 分钟，总 0.966 A100·h（预算 90 min 目标 / 2 h 硬上限 / 4 A100·h）。

## 2. 结果

| 数据集 | best（epoch） | final | 尾部平均 | 窗口最优中位数（ZINC 20-epoch / PCBA 5-epoch） | best 复算差 |
| --- | --- | --- | --- | --- | --- |
| ZINC | **0.119949 @ 269** | 0.121508 | 0.121469（581–600） | 0.121188（20-epoch 窗口） | 3.0e-10 |
| PCBA | **0.244716 @ 25** | 0.244716 | 0.243404（21–25） | 0.243098（5-epoch 窗口，跨全部起点） | 1.3e-08 |

best checkpoint 复算：从 `state_best.pt` 重新全量推理 Valid，指标与训练时记录的 best
一致（差 ≤ 1.3e-8）；预测副本 `pred_valid_best.npz` 与 `train.log` 按仓库全局忽略规则
不入库，其 sha256 记录在 `analysis/artefacts.json`。

PCBA 的 best 恰在最后一轮，AP 曲线仍在缓慢上行（epoch 21→25：0.2431 / 0.2445 / 0.2417 /
0.2430 / 0.2447），也就是 25 epoch 前缀日程结束时学习率仍为 1.04e-4，尚未退火到底。
这不影响与历史 FIXED1 的比较（FIXED1 的 0.275847 也是同一 40-epoch 日程的第 25 轮读数），
但说明 **PCBA 的 25-epoch 数字是「同 horizon 对比」，不是「收敛值」**。

## 3. 与历史模型的差距

### ZINC（Valid MAE）

| 参照 | 值 | 本轮 − 参照 |
| --- | ---: | ---: |
| LCRC-A seed0 | 0.076582 | **+0.04337** |
| DCC-L seed0 | 0.078537 | **+0.04141** |
| DCC-L 4-seed mean | 0.075990 | **+0.04396** |
| L-COMMON seed0 | 0.080527 | **+0.03942** |

差距不是「差一点」，而是 0.04 以上，约为参照 MAE 的 50%。诊断（`analysis/diagnostics.json`）：

- 预测与标签的相关系数 0.930，预测标准差 1.839 vs 标签 1.985（略收缩）；
- **训练/验证鸿沟极大**：epoch 581–600 训练 L1 = 0.00162，Valid MAE = 0.12147（约 75×）；
- 曲线在 epoch ~100 就进入 0.13–0.12 平台，之后训练损失继续下降而 Valid 不再改善。

即在 dropout 0、440 维自由 MLP 读出的 R0 配方下，该模型在 10,000 条 ZINC 上严重过拟合。

### PCBA（Valid AP）

| 参照 | 值 | 本轮 − 参照 |
| --- | ---: | ---: |
| FIXED1 seed0 | 0.275847 | **−0.03113** |
| FIXED1 seed1 | 0.273104 | **−0.02839** |
| DYNAMIC seed0 | 0.275067 | **−0.03035** |
| W2 | 0.265273 | **−0.02056** |
| L-COMMON | 0.259657 | **−0.01494** |

即：介于 L-COMMON（0.2597）与 W2（0.2653）之下，比最强的非递归单跳模型 FIXED1 低 0.031 AP。
PCBA 侧没有明显的过拟合信号（训练 masked BCE 0.0322 vs Valid BCE 0.0456）。

**参照的性质必须说清楚**：DCC-L 使用 train-only SSL 初始化，本轮从头训练；FIXED1/DYNAMIC/W2
是不同架构（不同的局部特征缓存与不同的结构计算），不是严格匹配对照；历史数字也不含
「同一特征 + 同一读出」的消融。因此上表是**描述性差距**，不是因果归因。

## 4. 数据集适配差异（迁移实际改了什么）

计算核心完全没有改：S1 typed neighbour encoding、S2 typed rooted path、R2 诱导子图的原子/键
统计、per-root 非线性编码、sum/mean/second-moment 池化、MLP 图级读出都由冻结的
`gwic_model` + `qsr_model` 代码执行。改动只有输入/输出维度与数据来源：

| 项 | ZINC | PCBA |
| --- | --- | --- |
| 原子属性 | 仅原子类型索引（vocabulary 0..20） | 官方 9 列 OGB 原子特征 |
| 键属性 | 仅键类型索引（1..4） | 官方 3 列 OGB 键特征 |
| `atom_dims` / `bond_dims` | `[21]` / `[5]` | `[119,5,12,12,10,6,6,2,2]` / `[5,6,2]` |
| 缺失的 OGB 属性 | chirality、formal charge、total H、radical e、hybridization、aromatic atom flag、in-ring atom flag、bond stereo、bond conjugation | 无 |
| 缺失字段的处理 | **整列删除**，不补零、不用常数冒充 | — |
| 确定性结构描述符 | degree / min_ring / in_cycle 由真实键表计算（与 Lipo cache 同一算法 `molecular_graph`） | 同左 |
| 图级 8 维标量 | 7 项同 Lipo；第 8 项 ZINC 无原子芳香标志，用「与芳香键相连的原子比例」（由真实键类型导出） | 8 项与 Lipo 完全一致 |
| 输出维度 | 1 | 128 |
| 唯一结构差异 | — | 读出末层 96→128 |
| 状态维度 | 440 | 440 |
| 语义差异 | 输入信息量显著少于 Lipo（2 个离散列 vs 12 个），这是数据集属性，不是模型改动 | 与 Lipo 同构 |

ZINC 的适配是本轮最大的外部约束：官方 PyG `ZINC(subset=True)` 只发布原子类型与键类型两类
离散属性。若要重建 Lipo 那套 9 列 OGB 输入，只能伪造不存在的属性——协议禁止，因此如实删除。
ZINC 侧的落后至少部分来自这个信息不对称，**本轮没有做（也不允许做）消融来量化它**。

## 5. 正确性检查（`analysis/checks.json`，18/18 通过）

在正式训练前于本地 CPU 运行，覆盖任务要求的全部检查项：

| 检查 | 结果 |
| --- | --- |
| `split_isolation` | 两数据集 Fit/Valid 无交集、并集=官方 Train+Valid、使用全量 Train |
| `label_isolation` | PCBA cache 中官 Test 行数 = 0；ZINC 标签全有限；PCBA Fit 行至少一个标签 |
| `structure_builder_parity` | 快速 R2 构建器与冻结 `gwic_structure` 在 120 分子/数据集上 12 个字段逐元素相等 |
| `collate_parity` | 向量化组批与显式循环组批 19 个张量逐元素相等 |
| `graph_scalar_audit` | 缓存 8 维图标量与独立复算最大差 1.2e-7 |
| `pcba_feature_parity` | 50 个分子的原子/键特征与官方 OGB `processed` 张量逐元素相等 |
| `atom_renumbering` | 原子重编号后 440 维状态差 ≤ 1.9e-6（ZINC 1.4e-6） |
| `batch_isolation` | 单分子 vs 同批（6 分子）状态差 ≤ 1.2e-7，预测差 0 |
| `missing_labels` | masked BCE 与手工 NaN 掩码损失一致；丢弃整行标签等价于丢弃其条目 |
| `parameters_and_gradients` | 参数量 pin 命中；loss 有限；梯度有限且非零 |
| `no_recursive_state` | 无 RNN/GRU/LSTM/Attention 模块；`encode_h` 不读取任何 `h` |
| `lipo_forward_parity` | 冻结 QSR MLP best checkpoint 载入本轮实现后，Lipo Dev 96 分子上与冻结 `QsrModel` 的 440 维状态与预测差 **0.0**；与已提交 `predictions_best_dev.csv` 复算差 1.4e-6 |

`lipo_forward_parity` 是「迁移没有改变原始核心计算」的直接证据。

## 6. 逐条回答报告要求的问题

**1）当前 Lipo 强模型迁移到 ZINC 后效果如何？**
差。Valid MAE 0.11995（best）/0.12151（final），比最弱历史参照 L-COMMON 还差 0.039。
预测方向是对的（corr 0.93），失败模式是过拟合：训练 MAE 降到 0.0016，Valid 从 epoch ~100
起停在 0.12。ZINC 侧的可用输入只有原子/键类型两类离散属性，也是不可忽视的信息劣势。

**2）迁移到 PCBA 后效果如何？**
中等偏后。Valid AP 0.24472（best=final=epoch 25），比 W2 低 0.021、比 FIXED1 低 0.031。
AP 在 horizon 末仍在缓慢上行（末端 lr 1.04e-4，未退火完），但同一 horizon 下与 FIXED1 的
差距是真实存在的。

**3）与各数据集历史最强非递归模型差距多大？**
ZINC：+0.044 MAE（vs DCC-L 4-seed mean 0.075990；DCC-L 用 train-only SSL 初始化，本轮从头训练）；
PCBA：−0.031 AP（vs FIXED1 seed0 0.275847，单跳 fixed-source 架构；非相同架构）。

**4）同一模型是否初步体现跨数据集适用性？**
**没有达到门槛。** 两个数据集都落在预先设定的「接近历史强参照」带之外；
`BOTH_BELOW_REFERENCE`。可见的正面信号只有「能训练、能泛化、方向正确」：
ZINC corr 0.93、PCBA AP 0.245（明显高于 W2 之前的早期基线区间 0.24 以下），
但按冻结的判定规则这不算竞争性。

**5）是否值得把它作为后续解决内容混杂问题的统一性能主干？**
按本轮证据，**不建议直接作为统一主干**。理由：在信息最全的 PCBA 上（与 Lipo 同构的输入）
它比历史非递归最强点低 0.031 AP；在输入受限的 ZINC 上低 0.044 MAE 且严重过拟合。
如果后续仍要用这条路线，必须先解决「440 维自由 MLP 读出在高方差小数据上过拟合」
与「PCBA 上落后 FIXED1 的 0.03 AP 来自编码还是读出」两个问题——但这两件事都属于
**新的实验**，本轮不启动。

## 7. 预算、冻结与偏离

- 正式训练前做了 2-epoch 计时（`analysis/timing_freeze.json`）：ZINC 2.06 s/epoch、
  PCBA 67 s/epoch（epoch 1 含 1.8 GB cache 校验与冷页缓存，137 s）。
  据此**在正式训练前冻结完整 horizon**（ZINC 600、PCBA 25），未触发 `HORIZON_LIMITED`。
- 实际：ZINC 18.5 min / 0.308 A100·h，PCBA 39.5 min / 0.659 A100·h；并行墙钟 39.5 min；
  合计 0.966 A100·h。峰值显存 124 MiB（ZINC）/ 93 MiB（PCBA）。
- PCBA 全量 R2 枚举的缓存成本是实测的：本地构建 394,136 分子（12 进程）109 s，
  扁平 cache 1.8 GB（54.2 M 条 R2 键条目、30.7 M 条 rooted 2-path、52.2 M 条距离条目），
  memmap 读取、每步向量化 ragged gather；组批开销 ~15 s/epoch（训练循环 93 s/epoch）。
- 偏离记录见 `analysis/deviations.json`（RDKit 两条 SMILES 的 sanitize 回退、OGB 维度常量修正、
  word 枚举去除、cache 交付方式、计时器修复、horizon 冻结）。
- 训练结束后未改动配方、未延长 horizon、未追加 seed 或实验。

## 8. 限制

- 单 seed；所有数字是初筛，不是跨数据集泛化的证据。
- 参照数字来自不同架构/初始化/输入特征，非严格匹配对照；不做显著性主张。
- PCBA 的 25-epoch 读数是冻结前缀日程的读数，不是收敛值。
- ZINC 与 Lipo 的输入信息量不可比（2 列 vs 12 列离散属性），本轮不允许做消融量化该影响。
- 没有读取 Official Test，因此本报告不含任何 Test 数字。

## 9. 交付物

```
PROTOCOL.md                     正式训练前冻结的协议
configs/pilot.json              冻结的配置（维度、配方、阈值、参照）
code/r2m_common.py              路径/pin/IO/两个 LR 日程
code/r2m_sources.py             ZINC 与 PCBA 数据适配（缺失字段策略、parse_mode）
code/r2m_struct.py              快速 R2 句子构建（无 word 枚举，与冻结实现逐字段相等）
code/r2m_cache.py               扁平 cache 构建/加载/校验
code/r2m_data.py                归一化、向量化 ragged 组批、参考组批
code/r2m_model.py               冻结编码器 + 440 维状态 + MLP 读出
code/r2m_train.py               正式训练入口（每 epoch 曲线、best/final、复算）
code/r2m_checks.py              12 类正确性检查
code/r2m_report.py              主表/差距/预算/判定
tests/test_r2m.py               6 个单元测试（全部通过）
analysis/checks.json            18/18 通过的正确性检查
analysis/timing_freeze.json     计时与 horizon 冻结证据
analysis/deviations.json        偏离记录
analysis/main_table.csv|json    best/final/尾部/窗口/成本
analysis/diagnostics.json       预测-标签诊断与训练/验证鸿沟
analysis/verdict.json           判定带与差距
analysis/budget.json            GPU·h / 墙钟 / 显存
analysis/artefacts.json         全部运行产物 sha256
results/zinc/{curves.csv,manifest.json,state_best.pt,state_final.pt}   (+ 本地 pred_valid_best.npz, train.log)
results/pcba/{curves.csv,manifest.json,state_best.pt,state_final.pt}   (+ 本地 pred_valid_best.npz, train.log)
```

`results/*/curves.csv` 是逐 epoch 完整训练曲线（ZINC 600 行、PCBA 25 行）；
`results/*/manifest.json` 含数据/cache/代码/frozen-source 的 sha256、参数量、时间、
显存、best/final 与复算值。仓库全局规则忽略 `*.npz` 与 `*.log`，因此 Valid 预测文件（ZINC 16 KB / PCBA 45 MB）
与运行日志只在本地产物中保留，sha256 全部记录在 `analysis/artefacts.json`。

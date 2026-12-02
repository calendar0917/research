# REPORT — hierarchical-structural-function-encoder-v0 (HSFE-v0)

**判定：`MODEST_GAIN_NOT_PROMOTED`。**
未达到 `STRUCTURAL_FUNCTION_PROMISING`；未触发 `LOCAL_GNN_LEVEL_SIGNAL`。
无 Official Test 访问，无额外 seed、宽度、radius、对照臂或机制搜索。

## 1. 研究问题与执行

在固定 radius-2 真实诱导 ego 内，把共享非线性学习放在真实内部键构件/原子构件上，
在构件计算之后形成完整根结构状态，是否提高独立结构模型的泛化性能？

本轮执行：

* 一个正式训练单元 `HSFE-s0`；
* 一个 3-epoch 计时预检（0.1504 A100·h / 9.03 min 外推，通过预算）；
* 训练前 11 组正确性检查全部 PASS；
* 训练后 checkpoint / 对齐 Valid 预测复核 PASS。

正式训练 commit：`809d7ece45f0b248d6321d7387d3969431a50531`。
协议/代码/训练前检查 commit：`e242c45048bf907242e3b5b308763ec2e732455d`
（计时默认值修正 commit `f090c8602c014aed103ca763c177d049e375255b`；模型、数据、配方不变）。
结果/分析 commit 见本轮 HEAD；最终交付 commit SHA 见最终答复（文件无法自引用自身哈希）。

## 2. 冻结参照：从实际产物核对

| Model | Best | Final | Last20 | 实际来源 |
|---|---:|---:|---:|---|
| L-COMMON-s0 | 0.6295718323 | 0.6553327185 | 0.6557871707 | `common_readout_bottleneck_localization_v0` |
| L-COMMON-s1 | 0.6147501060 | 0.6474962317 | 0.6487490861 | `common_readout_confirmation_v1` |
| GX-EGO2-s0 | 0.5880013408 | 0.6057809881 | 0.6033203543 | `structural_encoder_bottleneck_v0` |
| GX-FIXED-s0 | 0.5711874563 | 0.5898375460 | 0.5841787277 | `common_readout_confirmation_v1` |

`analysis/checks.json.inherited` 逐 epoch 曲线重算 best/final/last20，用对齐 Valid 预测重算
best RMSE，并与各轮 `main_metrics.csv` 和冻结常量比对；四行全部一致。数据为隔离缓存
`mollipo_train_valid_v1.npz`，sha256 `f737da46…`；Train 3360 / Valid 420；无 Test 键。

## 3. 模型与身份

* 底层内容：LCRC-C1 原 atom encoder `51→128→96`、bond encoder `301→160→96`、
  原 atom scalar9（Train-only 标准化）；atom/bond 初态与历史 seed0 逐位一致。
* 删除原 `LocalContent` 的 S1/S2 embedding/statistics 与原 `LocalMLP`；不存在旧结构预测旁路。
* 每个 ego 的有向真实键 `w→u`：

```
x_uw = concat(a_u, a_w, b_uw, onehot(shell_u,3), onehot(shell_w,3))   # 294
p_uw = MLP(294→64→64)(x_uw)
```

* 每个 ego 内原子 `u`：

```
p_sum_u = sum_{w adjacent} p_uw
x_u = concat(a_u, scalar9_u, onehot(shell_u,3), p_sum_u, log1p(degree_u))  # 173
c_u = MLP(173→128→64)(x_u)
```

* 每个根 `v`：

```
C1=sum_{shell1} c_u, C2=sum_{shell2} c_u, M1=C1/max(1,n1), M2=C2/max(1,n2)
x_v = concat(a_v, scalar9_v, c_v, C1, C2, M1, M2, log1p(n1), log1p(n2))    # 427
h_v = Dropout(0.10)(LayerNorm(MLP(427→156→64)(x_v)))
```

* 读出：继承 `CommonReader`，64 维 `h_v` 后补 64 个精确零；reader 初态与历史 seed0 逐位一致。
* 新 MLP 使用原始 `nn.Linear` 默认初始化，来自一个独立的确定性 seed-0 流。

参数（代码断言）：

| 模块 | 参数 |
|---|---:|
| atom/bond encoder | 82,816 |
| 内部键构件 MLP | 23,040 |
| 内部原子构件 MLP | 30,528 |
| 根结构 MLP + LayerNorm | 76,944 |
| encoder 合计 | 213,328 |
| CommonReader | 123,649 |
| total | 336,977 |

冻结初态：content `68a165bb…`、new modules `58def088…`、encoder `5e56a38b…`、
full `c403c9b3…`、reader `2d15bc42…`、batch order `85582e73…`。

## 4. 正确性检查

`analysis/checks.json` / `checks_summary.json`：11/11 PASS，训练前生成并随协议提交。

1. 隔离缓存、split、spec/norm/scaler、历史四行、初始权重逐位身份、参数算术、batch order。
2. 全部 3,780 个分子的 radius-2 ego 球、诱导键、方向、root row、node→ego 与独立 scipy
   距离逐分子比对；shell 仅 0/1/2，每个 ego 恰好一个 shell-0 根。
3. 3 个真实 Train 分子的向量化 bond/atom/root 计算与独立显式 Python 循环一致
   （p ≤3.0e-8、c ≤9.7e-8、h ≤1.3e-6）。
4. 原子重编号、边顺序、ego 内局部重编号、eval chunk 64/7/1、反序、子集均一致。
5. ego 外原子/键修改不影响该根；目标 ego 内缓存描述符不变；其他根确实响应扰动。
6. 单个 ego 单独计算与放入完整分子计算一致；无跨 ego hidden-state 交换。
7. 相同完整带属性根结构 eval 重复前向一致；单独 vs 批量预测一致。
8. 所有新模块梯度有限非零；合成“总输入消息相同、构件分配不同”witness 的
   p_sum/c/C1/h 均不同（表达能力 witness，不宣称真实分子瓶颈）。

训练后 `analysis/checks_post.json` PASS：best/final checkpoint epoch 与 RMSE 一致；
checkpoint 独立 CPU replay 与存储的对齐 Valid 预测最大差 1.01e-6；chunk 隔离 ≤4.2e-7。

## 5. 训练、成本与 provenance

正式单元 `HSFE-s0`：

* `rr` run：`hsfe-v0-unit-20261202-162055-1dc73b36`
* host `res` / pool `res-gpu0` / node `a100-2` / GPU `A100-SXM4-40GB` (CUDA_VISIBLE_DEVICES=0)
* driver `550.163.01`，torch `2.5.1+cu124`，CUDA `12.4`
* 360 epochs，batch 128，eval batch 256，27 step/epoch，9720 step；`Rf` 配方逐项继承
* batch order `85582e73…`（与历史 seed0 相同）
* **GPU 成本 0.155201 A100·h**（目标 0.25、硬上限 0.40）
* **GPU 阶段墙钟 9.31 分钟**（硬上限 25 分钟）

计时预检 `hsfe-v0-timing3-20261202-161724-0403937a`：3 个截断 epoch，外推
0.150433 A100·h / 9.03 分钟，三项预算条件全部通过。

Provenance 备注：一次非正式 360-epoch 预检（`hsfe-v0-timing-…`，`save=false`）因计时
默认参数 bug 运行了完整 horizon；其 best 0.632477 / final 0.748927 未用于任何判定或交付。
该 bug 已修正（`f090c860`），随后重跑 3-epoch 预检。正式交付单元只有 `HSFE-s0`。
`analysis/runs.json` 保存了三次 rr 运行的完整 regime 记录。

## 6. 主结果

| Model | Best | Final | Last20 | Train RMSE@best | GPU-h |
|---|---:|---:|---:|---:|---:|
| L-COMMON-s0 | 0.6295718323 | 0.6553327185 | 0.6557871707 | 0.2607135985 | 0.133688 |
| L-COMMON-s1 | 0.6147501060 | 0.6474962317 | 0.6487490861 | 0.1880108638 | 0.139448 |
| GX-EGO2-s0 | 0.5880013408 | 0.6057809881 | 0.6033203543 | 0.2435665902 | 0.215741 |
| GX-FIXED-s0 | 0.5711874563 | 0.5898375460 | 0.5841787277 | 0.1405433396 | 0.138700 |
| **HSFE-s0** | **0.6348427660** | **0.6500578273** | **0.6487404841** | **0.1509193800** | **0.155201** |

HSFE best epoch 231。完整 Train/Valid 曲线见 `analysis/curves.png` 与 `analysis/curves.csv`。

### 相对 L-COMMON-s0

| 指标 | HSFE − L-COMMON（正=更差） | 等价表述 |
|---|---:|---:|
| best | +0.0052709337 | HSFE 略差 |
| final | −0.0052748911 | HSFE 略好 |
| last20 | −0.0070466866 | HSFE 略好 |

### 相对 GX-EGO2-s0 / GX-FIXED-s0

| 比较 | best | final | last20 |
|---|---:|---:|---:|
| HSFE − GX-EGO2 | +0.0468414253 | +0.0442768392 | +0.0454201298 |
| HSFE − GX-FIXED | +0.0636553097 | +0.0602202813 | +0.0645617564 |

两项均为正，HSFE 明显落后于局部 GNN 参照。

### 对齐 Valid 预测配对 bootstrap

Bemis-Murcko scaffold 簇在 Valid 上为 420 个单元素簇（scaffold split），因此实际是
molecule-level 配对重采样；2000 次、seed 1703。`delta = RMSE(HSFE) − RMSE(reference)`，
正值表示 HSFE 更差。

| 比较 | 指标 | delta point | 95% CI | P(delta>0) |
|---|---|---:|---:|---:|
| HSFE vs L-COMMON-s0 | best | +0.005271 | [−0.040346, +0.051994] | 0.578 |
| HSFE vs L-COMMON-s0 | final | −0.005275 | [−0.056675, +0.045634] | 0.427 |
| HSFE vs GX-EGO2-s0 | best | +0.046841 | [+0.001290, +0.093304] | 0.976 |
| HSFE vs GX-EGO2-s0 | final | +0.044277 | [+0.000020, +0.089933] | 0.975 |
| HSFE vs GX-FIXED-s0 | best | +0.063655 | [+0.020691, +0.108228] | 0.998 |
| HSFE vs GX-FIXED-s0 | final | +0.060220 | [+0.017939, +0.106430] | 0.998 |

HSFE 与 L-COMMON 的 best/final 差异 CI 均跨零；与两个 GNN 参照的差异在重采样下仍为正。

## 7. 判定

| 晋级条件 | 结果 |
|---|---|
| best Valid RMSE ≤ 0.600 | **否**（0.6348427660） |
| final 相对 L-COMMON-s0 改善 ≥ 0.020 | **否**（0.0052749） |
| last20 相对 L-COMMON-s0 改善 ≥ 0.020 | **否**（0.0070467） |
| 全部正确性检查通过 | **是** |

因此：**`MODEST_GAIN_NOT_PROMOTED`**。

* best 略差于 L-COMMON-s0（+0.00527），未达到 0.600；
* final/last20 略好（分别 −0.00527 / −0.00705），但远小于 0.020，且 bootstrap CI 跨零；
* best 0.63484 > GX-EGO2-s0 0.58800，未触发 `LOCAL_GNN_LEVEL_SIGNAL`；
* 与 GX-FIXED-s0 的差距更大。

解释边界：这些收益（和退步）只能归因于整个新编码器设计——真实内部键构件、原子构件、
完整根状态、聚合顺序与参数量的组合；不能单独归因于“真实内部组织”或“聚合顺序”。
本轮没有做匹配控制来拆解这些因素。

## 8. 局限与停止

* 正式训练只有 seed0 一个单元；bootstrap 只反映 Valid 重采样不确定性，不是 seed 变异。
* GPU scatter 的 `index_add_` 非确定性会使长轨迹的 final/last20 对微小数值差异敏感；
  正式单元是唯一用于判定的单元，非正式完整长度预检的结果不作为证据。
* 本轮不增加宽度、radius、seed、对照臂或机制搜索。

## 9. 交付物

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml
code/hsfe_common.py  hsfe_data.py  hsfe_ego.py  hsfe_models.py
     hsfe_train.py   hsfe_checks.py  hsfe_run.py  hsfe_analyze.py
tests/test_hsfe_ego.py                         4 passed（无数据依赖）
analysis/prepare.json                          继承输入与初态身份
analysis/checks.json, checks_summary.json      训练前 11/11 PASS
analysis/checks_post.json                      训练后 checkpoint 复核 PASS
analysis/timing.json, timing_HSFE-s0/          3-epoch 预算预检
analysis/main_metrics.csv / .json              五行主表
analysis/prediction_check.json                 对齐 Valid 预测身份
analysis/bootstrap.json                        配对 scaffold bootstrap（best/final）
analysis/scaffold_check.json                   Valid 420 个单元素 scaffold 簇
analysis/curves.csv, curves.png                完整曲线
analysis/decision.json, summary.json           判定与汇总
analysis/runs.json                             rr run 台账、regime、成本
results/HSFE_s0/
    checkpoint_best_val.pt, checkpoint_final.pt,
    best_predictions.npz, final_predictions.npz, curve.csv, trajectory.json, run.json
```

最终交付 commit 为本轮 HEAD；SHA 见最终答复。

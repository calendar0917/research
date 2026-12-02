# SCRP v0 — 结构条件响应最小性能筛选（最终报告）

- Round：`tracks/structural-sufficiency/structural_conditional_response_pilot_v0/`
- 协议：`PROTOCOL.md`（训练前冻结）；protocol id `scrp-v0`
- 状态：**COMPLETED**，12/12 epochs，全量 Official Train/Valid；Official Test **从未访问**
- 判定：**`NO_MATERIAL_ADVANCE`**
- 训练 commit：`f8d0d5f0cb6ac41a4ee0ec55cd443b373c5c4c55`；rr run：`scrp-v0-cond0-20261202-105525-90a8738c`
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB（device 0），driver 550.163.01，torch 2.5.1+cu124 —— 与历史 FIXED1 seed-0 同一 regime

**一句话结论：** 条件响应确实被执行（t=0 严格回到 FIXED1；随机权重下 logits 差异 0.28），但训练轨迹几乎完全回到 FIXED1：best Valid AP `0.269840` vs 历史 `0.269992`（Δ `−0.000152`），endpoint Δ `−0.000152`，last-3 Δ `−0.000362`，高支持 Δ `−0.000187`。五项晋级条件中四项为负、一项通过（正确性/训练检查），因此按预注册规则停止该具体响应函数路线。

---

## 1. 设计与实现

完全只读复用 DSCR v0 的 FIXED1：W2 主体、S1/S2 局部结构编码、输入特征、两个 block、LayerNorm、`bond_proj`、FFN、残差、readout、初始化、优化器、dropout、batch order 全部不变。对每个 block \(l\)：

```
z_source = LN_l(h0)
s        = z_source[src] + edge_msg
t        = 0.5 * z_source[dst]
p        = SiLU(s + t) - SiLU(t)
m[i]     = scatter_sum(p, dst)
z_target = LN_l(h_current)          # block 1: h0; block 2: h1
h_next   = h_current + FFN_l(z_target, m)
```

- 两个 block 的 source 与条件状态都来自固定 `h0`；第二个 block 的消息不读取 `h1[src]`，但 target 路径仍是 `LN2(h1)`。
- 不新增参数（1,128,468）、不增加预测支路、不添加结构特征/注意力/监督目标。
- `0.5` 为本轮固定值，未搜索。
- `t = 0` 分支直接返回 `SiLU(s)`，与 FIXED1 逐位一致。

实现：`code/scr_model.py`；训练：`code/scr_train.py`；检查：`code/scr_checks.py`；分析：`code/scr_analyze.py`。

## 2. 数据、初始化和训练计划

| 项 | 值 |
|---|---|
| 数据 | `ogbg-molpcba` 官方 scaffold split；全量 Train 350,343 / Valid 43,793；128 tasks |
| Test | 不构造、不评分、不索引；`test_accessed=false`，`test_scored_every_epoch=false` |
| seed / epochs | 0 / 12（全量数据，未降采样） |
| batch / steps | 128 / 2,738 per epoch；global step 32,856 |
| 初始状态 | `3d313189…d50e5c`，与历史 FIXED1 seed-0 **逐位相同**（本 arm 与重建的 FIXED1 state dict 也逐位相同） |
| order plan | `06f437299fa451e449202a990d28f3b8d101e7aec709bcd72a878c8de864b6f6`（冻结的 seed-0 40-epoch plan） |
| LR | 历史 40-epoch schedule 的逐字前缀，12/12 个 epoch 的 LR 与历史曲线完全一致（1e-15）；cosine 未压缩 |
| 优化器 | AdamW，单 LR group，wd 1e-3，warmup 3e-5→3e-4，clip 5，dropout 0.10，fp32 |

初始化和 plan 的实时断言见 `runs/COND_seed0/run.json` 的 `training_checks`；历史值的来源与 SHA256 见 `analysis/summary.json` 的 `historical_reference`。

## 3. 最小正确性检查

全部通过（`analysis/checks.json`：model 7/7、data 8/8、training 全通过）。检查在 CPU（真实数据 + 合成数据）和 GPU 首 batch 上执行；未用 Test。

| # | 检查 | 结果 |
|---|---|---|
| 1 | `t=0` 与原始 FIXED1 等价 | **PASS**：合成 batch 与真实 batch 的 logits/h1/h2 均逐位相等（max abs diff 0.0）；`cond_scale=0` 同样逐位相等 |
| 1c | 条件响应非空转 | **PASS**：随机非零新模块权重下，logits max abs diff `0.2802`，h1 `0.3498`，h2 `0.4596` |
| 2 | `s=0` 时响应为 0 | **PASS**：64×128 随机 t 下 `SiLU(0+t)-SiLU(t)` 最大值 `0.0`；零 `z_source`/零 `edge_msg` 的消息也为 0 |
| 3a | 原子重编号 | **PASS**：真实 batch 128 molecules / 3,293 atoms / 7,084 有向边；logits max diff `5.72e-6`（rel `2.0e-7`），h2 rel `2.2e-7` |
| 3b | 边顺序 | **PASS**：h1 rel `2.1e-7`，h2 rel `2.0e-7` |
| 3c | batch 隔离 | **PASS**：8 个真实分子拆成 3+5 两次前向；logits rel `2.4e-7` / `3.3e-7` |
| 4 | 第二 block 不读取 `h1[src]` | **PASS**：扰动 `h1` 后 `m2` 逐位不变（diff 0.0）；`∂m2/∂h1 = None`；同时 target 路径确实使用 h1（h2 diff `0.5272`） |
| 5 | 参数量、初始参数、计划一致 | **PASS**：1,128,468（848,096 + 146,228 + 66,176×2 + 1,792）；initial/base/new SHA256 全部匹配历史；plan SHA256 匹配；LR 前缀 12/12 匹配；Valid 支持计数 107 个高支持任务匹配 |
| 6 | 真实 batch forward/backward 有限 | **PASS**：CPU 检查与 GPU 首 batch 均有限；GPU 首 batch loss `1.8582`，65 个参数梯度全部有限，grad norm `17.41` |

**检查 tolerance 的透明记录：** 首次 data check 使用纯绝对 `atol=1e-6`，3a/3b/3c 仅因 fp32 归约顺序出现最大 `5.72e-6`（logits）而标记失败；没有改模型或训练。随后采用历史 round 的同一相对判据（`atol=1e-6 + rtol=1e-5·max(1,|ref|max)`），相对误差 ~`2e-7`，全部通过。首次结果保留在 `analysis/checks_data_preliminary.json`。

## 4. 主结果（12-epoch 共同 horizon）

历史值从 `direct_structural_computation_recurrence_v0/results/runs/FIXED1_seed0/{train_curve.csv,per_task_ap.csv,run.json}` 只读核对；曲线 SHA `d1ca6fb0…`，逐任务 SHA `e0aa9914…`。转录值 `0.269992 / 0.269992 / 0.263256` 与产物一致。

| 指标 | COND | 历史 FIXED1（1–12） | Δ（COND − HIST） |
|---|---:|---:|---:|
| best Valid AP | **0.269840** (ep 12) | 0.269992 (ep 12) | **−0.000152** |
| epoch-12 Valid AP | **0.269840** | 0.269992 | **−0.000152** |
| last-3-epoch mean Valid AP | **0.262894** | 0.263256 | **−0.000362** |
| high-support AP @ ep 12（107 tasks） | **0.283410** | 0.283597 | **−0.000187** |
| high-support AP @ best epoch | 0.283410 | 0.283597 | −0.000187 |
| Train AP @ ep 12 | **0.444436** | 0.447919 | −0.003483 |
| Train BCE @ ep 12 | **0.029894** | 0.029790 | +0.000104 |
| Valid BCE @ ep 12 | **0.045411** | 0.045382 | +0.000028 |

高支持任务 107 个：COND 改善 52 / 退化 55；全部 127 个可评分任务：改善 62 / 退化 64 / 持平 1。任务级 paired bootstrap（2,000 次，epoch 12）：Δ 均值 `−0.000152`，95% CI `[−0.004910, +0.004116]`，46.2% 重采样为正；高支持子集 Δ `−0.000187`，CI `[−0.004010, +0.003562]`，46.25% 为正。CI 均包含 0。

### 逐 epoch 曲线

| epoch | COND Valid AP | HIST Valid AP | Δ |
|---:|---:|---:|---:|
| 1 | 0.099761 | 0.099220 | +0.000541 |
| 2 | 0.154252 | 0.152945 | +0.001307 |
| 3 | 0.181654 | 0.181348 | +0.000306 |
| 4 | 0.204962 | 0.206824 | −0.001862 |
| 5 | 0.218948 | 0.221697 | −0.002749 |
| 6 | 0.236831 | 0.237459 | −0.000627 |
| 7 | 0.239409 | 0.244614 | −0.005205 |
| 8 | 0.246126 | 0.252096 | −0.005970 |
| 9 | 0.248922 | 0.249202 | −0.000279 |
| 10 | 0.260404 | 0.253577 | **+0.006827** |
| 11 | 0.258439 | 0.266199 | −0.007760 |
| 12 | 0.269840 | 0.269992 | −0.000152 |

Epoch 10 的瞬时正差没有持续：epoch 11 反向，epoch 12 回到与 FIXED1 近乎相同的水平。完整曲线与 LR/BCE 见 `analysis/curves.csv`；逐任务差值见 `analysis/per_task_comparison.csv`。

## 5. 晋级条件

| 条件 | 阈值 | 实测 | 结果 |
|---|---:|---:|---|
| best Valid AP | ≥ 0.278 | 0.269840 | **FAIL** |
| endpoint Δ vs 历史 | ≥ +0.005 | −0.000152 | **FAIL** |
| last-3 mean Δ vs 历史 | ≥ +0.005 | −0.000362 | **FAIL** |
| 高支持任务正向收益（ep 12） | > 0 | −0.000187 | **FAIL** |
| 无正确性/训练异常 | 全部通过 | 15 项检查 + 训练检查全通过 | PASS |

→ **`NO_MATERIAL_ADVANCE`**。这是单 seed 的架构筛选结论，不是科学确认；但按本轮预注册规则，该具体响应函数路线到此停止，不补种子、不加控制臂、不做机制实验。

## 6. 成本与资源

| 项 | 值 |
|---|---:|
| 总 GPU 时间（进程 wall time，含数据加载/最终评分） | **0.7172 A100·h** |
| 预算 | 目标 0.7；硬上限 0.9 → 超目标 0.0172（2.5%），低于硬上限 0.1828 |
| 总 wall clock | 2,582 s（43.0 min） |
| 12 epoch 平均 | 213.9 s/epoch（历史前 12 平均 174.2 s；条件项与共享 GPU 使本轮慢约 23%） |
| 最后 epoch | train 168.5 s + eval 51.8 s |
| GPU 峰值显存 | 432.4 MB allocated / 1,080.0 MB reserved（无 OOM） |
| 数据缩减 / 早停 | 无；12/12 全量 epoch，无 accuracy-based early stop |

计时可行，未触发 `COMPUTE_BLOCKED`。

## 7. Checkpoint 与对齐 Valid 预测

| 产物 | 路径 | 大小 / 形状 | SHA256 |
|---|---|---|---:|
| best checkpoint（ep 12） | `runs/COND_seed0/checkpoint_best.pt` | 13,646,602 B | `8050b07d…e70027` |
| horizon checkpoint（ep 12） | `runs/COND_seed0/checkpoint_epoch12.pt` | 13,648,378 B | `2fe9698e…0855a0` |
| aligned Valid logits（best） | `runs/COND_seed0/valid_logits_best.npy` | 43,793×128 float32 | `3d9971e9…5e2864` |
| aligned Valid logits（final） | `runs/COND_seed0/valid_logits_final.npy` | 43,793×128 float32 | `e89030ef…6a8685` |
| Valid row ids（official split 顺序） | `runs/COND_seed0/valid_row_ids.npy` | 43,793 int64 | 文件 `91cc4e88…`；数组 `d7ff5ba8…` |

- 行顺序是 `task.valid_rows` 的官方 scaffold split 顺序；预测 shape `[43793,128]`，与 Valid 标签行一一对应。
- best 与 final 是**同一组 epoch-12 权重**的两次评分：曲线记录 AP `0.2698399`，从 best checkpoint 重新评分为 `0.2698428`（Δ `+2.92e-6`）；两次 logits 的 max abs diff `6.87e-5`、mean `5.6e-7`。这是历史 round 已记录的 GPU `index_add_` 原子加可复现带，不是两个模型。
- 独立从交付的 `valid_logits_best.npy` + 官方 Valid 行重新计算 AP（float64 sigmoid）= `0.2698405`；与曲线 `0.2698399`、best-checkpoint eval `0.2698428` 的差均 ≤ `2.9e-6`。行 id 与官方 Valid 完全一致。见 `analysis/prediction_check.json`。
- 大文件按历史规范留在 `runs/`（gitignored），路径与 SHA256 写入 `results/manifest.json`；小产物（曲线、逐任务、run 记录、预测元数据）在 `results/runs/COND_seed0/`。

## 8. 解释与限制

- 条件响应不是“没执行”：t=0 严格等价检查与随机权重下的非零差异同时成立；但训练后它收敛到与 FIXED1 几乎相同的解。
- 没有看到高支持任务的广泛收益；Train 拟合还略差（AP `−0.00348`，BCE `+0.000104`），说明新增的非线性条件没有转化为预测收益，可能只是给优化增加了少量负担。
- 单 seed、12-epoch 前缀、只看 Valid；无 Test，因此不构成盲测或科学确认。
- 历史 epoch-12 只有逐任务 AP，没有对齐的分子级预测，故只能做任务级 bootstrap，不能做历史 vs 本 arm 的分子级 paired bootstrap。
- AP 重评分带约 `3e-6`，远小于本轮讨论的 `0.005` 门槛；所有结论不受影响。
- 执行 regime 与历史 FIXED1 相同（同机、同 driver、同 torch、同 device 0），初始化与 batch order 也逐字一致。

## 9. 决定

**`NO_MATERIAL_ADVANCE` — 停止该具体响应函数路线。** 本轮不追加种子、不追加控制臂、不追加机制实验；如果未来要重新检验“条件响应”，需要新的预注册问题与新的设计，而不是在本轮结果上继续调参。

## 10. 产物索引

- 协议：`PROTOCOL.md`；机器配置：`configs/protocol.json`、`configs/pcba_norm_buffers.json`
- 实现：`code/scr_{common,model,checks,train,analyze}.py`
- 检查：`analysis/checks.json`、`analysis/checks_model.json`、`analysis/checks_data.json`、`analysis/checks_data_preliminary.json`
- 曲线/逐任务/汇总：`analysis/curves.csv`、`analysis/per_task_comparison.csv`、`analysis/summary.json`、`analysis/prediction_check.json`
- 运行记录：`results/runs/COND_seed0/`；checkpoint/预测：`runs/COND_seed0/`
- 清单：`results/manifest.json`、`results/ledger.csv`

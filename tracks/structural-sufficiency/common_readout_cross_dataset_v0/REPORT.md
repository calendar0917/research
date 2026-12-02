# REPORT — L-COMMON 跨数据集快速性能筛选 v0

- Round：`tracks/structural-sufficiency/common_readout_cross_dataset_v0/`
- 协议：`PROTOCOL.md`（训练前冻结，commit `53d397ef`）；协议 id `l-common-cross-dataset-v0`；机器常量 `configs/experiment.json`
- 参考 commit：`4441e9ecde3c2c56c725fc2da99852719e4b3659`
- 正式训练 commit：`1a7783fa`（协议/模型/训练/检查代码冻结；`run_remote.sh unit` 内含门禁）
- 正式 Test 评价 commit：`8f389d2d`（只修 `cd_test.py` 的 `.npz` 临时文件名；未改训练/模型/数据/选择）
- rr runs：`cd-v0-pcba-20261202-212629-31eecc32`（`res-gpu0`）、`cd-v0-zinc-20261202-212637-2f573033`（`res-gpu1`）、
  `cd-v0-test-20261202-222006-5919a6e6`（`res-gpu0`，CPU 推理）
- 执行 regime：`res` / `a100-2`，A100-SXM4-40GB ×2，driver 550.163.01，torch 2.5.1+cu124，process backend，FP32
- 数据：`ogbg-molpcba` 官方 scaffold split（350,343/43,793/43,793，128 任务）；PyG ZINC `subset=True`（10,000/1,000/1,000），完整官方 Train
- 训练前门禁：**20/20 PASS**（PCBA 10/10、ZINC 10/10，见 `analysis/checks.json`）
- Test 角色：`EXPOSED_TEST_ENGINEERING_COMPARISON_SET`（预测冻结后单次读取，仅描述性）
- GPU 成本：**1.184 A100·h**（目标 ≤2.2、硬上限 3.0）；GPU 阶段墙钟 **71 分钟**（21:10 首个 launch →
  22:21 Test 作业结束；含 22:30 的 CPU 预测复核作业共 **81 分钟**，硬上限 2 小时）

**一句话结论：** 共同非线性读出在两个数据集上都没有给出正向性能信号。PCBA 上 Best Valid AP
**0.259657**（比 25-epoch W2 低 **−0.005616**）、Test AP **0.250225**（低 **−0.003392**）；
ZINC 上 Best Valid MAE **0.080527**（比历史 LCRC-A 差 **+0.003945**）、Test MAE **0.069502**
（差 **+0.002720**）。两个描述性关注门槛（PCBA 0.2703 / ZINC 0.073）均未触及。两个数据集的
Valid 与 Test 方向一致（均为退化），但 ZINC 内部 best/final 的 Valid 与 Test 方向相反。单 seed、
单 horizon，本结果不支持任何跨数据集泛化或机制性结论。

---

## 0. 主表（第一页）

| Dataset | Model | Seed | Parameters | Completed epochs | Best epoch | Train metric @best | Best Valid | Test @best | Final Valid | Test @final | GPU-hours |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PCBA | PCBA-COMMON-s0 | 0 | 908,320 | 25/25 | 25 | 0.454865 (Train AP) | **0.259657** (AP) | **0.250225** (AP) | 0.259657 | 0.250225 | 0.727 |
| ZINC | ZINC-COMMON-s0 | 0 | 344,718 | 600/600 | 446 | 0.005827 (Train MAE) | **0.080527** (MAE) | **0.069502** (MAE) | 0.081212 | 0.068535 | 0.457 |

机器可读：`analysis/main_metrics.csv` / `analysis/main_table.md` / `analysis/summary.json`。
指标口径：PCBA = 官方 OGB `ogbg-molpcba` Evaluator 的 macro AP（best 额外给出 Train AP/BCE）；
ZINC = raw-y MAE。`gpu_hours` 为各单元进程自计时的训练+评价墙钟（Test job 的 CPU 评价时间
未计入，另见 §5）。

参数量分解（不通过增删模块凑数，全部为实际 `sum(p.numel())`）：

| 单元 | 总参数 | encoder（继承的局部编码器） | reader（共同读出） | 被删除的历史预测头 |
|---|---:|---:|---:|---|
| PCBA-COMMON-s0 | 908,320 | 760,160（W2 编码器，删除 `f`+`rho`+attention `readout` = 87,936+146,228） | 148,160 | `f` 33,024 + `rho` 54,912 + `readout` 146,228 = 234,164 |
| ZINC-COMMON-s0 | 344,718 | 222,797（LCRC-A 编码器，删除 `f`+`rho` = 4,225+10,497） | 121,921 | 14,722 |

历史参照的参数量：W2 = 994,324；LCRC-A = 237,519。共同读出替换后 PCBA 少 86,004 参数、
ZINC 多 107,199 参数，因此本轮是**结构+参数量同时变化**的替换，不是等参数消融。

---

## 1. 两个模型实际取得了什么性能？

**PCBA-COMMON-s0（25 epoch = 68,450 updates，40 epoch cosine horizon 的前缀）**

- Best Valid AP **0.259657**（epoch 25）、Final Valid AP 0.259657；曲线在 18→25 epoch 间
  0.2548→0.2597 缓慢上升，第 25 epoch 仍是最高点（=协议固定的 prefix 末端，未延长）。
- Train AP@best **0.454865**、Train masked BCE **0.028978**（final 0.454846 / 0.028978）。
- Official Test AP **0.250225**（best = final，两个 checkpoint 的 `state_dict` 逐张量相同，
  `analysis/test_freeze.json.datasets.pcba.best_final_state_identical = true`），
  Test masked BCE 0.048084；官方 Evaluator 与独立 sklearn 逐任务 AP 复核差 **3e-7**；
  127/128 个任务在 Test 上有有效 AP（1 个任务 Test 侧只有单一类别）。
- 逐任务：mean Test AP 0.250225、median 0.226308；Test 上 63 个任务优于历史 W2、64 任务更差
  （净持平，聚合差 −0.003392，见 §2）。

**ZINC-COMMON-s0（600 epoch = 47,400 updates）**

- Best Valid MAE **0.080527 @ epoch 446**；Final Valid MAE 0.081212；last20 mean Valid MAE
  0.081210（后半程平台在 0.081~0.083）。
- Train MAE@best **0.005827**（训练集几乎拟合；final 0.000635）。
- Official Test MAE **best 0.069502**、**final 0.068535**；RMSE 0.1422 / 0.1398；
  p90 绝对误差 0.1397 / 0.1383；82.6% / 82.4% 的分子绝对误差 ≤0.1，98.7% ≤0.5；
  极端尾部（y ≤ −3，77 个分子）MAE 0.0953 / 0.0899，ordinary 分子 0.0673 / 0.0668。

---

## 2. 相比各自历史 LCRC 基线，改善或退化多少？

| 数据集 | 本轮 | 历史基线 | Δ Best Valid | Δ Test |
|---|---|---:|---:|---:|
| PCBA | PCBA-COMMON-s0 | W2 seed0（25 epoch prefix；Valid 0.265273 / Test 0.253616） | **−0.005616**（更差） | **−0.003392**（更差） |
| ZINC | ZINC-COMMON-s0 | LCRC-A seed0（Valid 0.076582 / Test 0.066782） | **+0.003945**（更差） | **+0.002720**（更差） |

补充参照（同样只读、未重训）：

| 数据集 | 参照 | Δ Best Valid | Δ Test |
|---|---|---:|---:|
| ZINC | LCRC-A seed0 近期 SCS BASE（0.078903，无 Test） | +0.001624（更差） | — |
| ZINC | DCC-L seed0（Valid 0.078537） | +0.001990（更差） | — |
| ZINC | DCC-L 四 seed 均值（Valid 0.075990） | +0.004537（更差） | — |
| PCBA | FIXED1 seed0（Valid 0.275847 / Test 0.257001） | −0.016190 | −0.006776 |
| PCBA | DYNAMIC seed0（Valid 0.275064 / Test 0.262226） | −0.015407 | −0.012001 |

**按协议 §9 的描述性判定：**

- PCBA：未达到 0.2703（差距 0.010643），更未达到 0.2758；未超过历史 W2 → **没有观察到共同
  读出的正向性能信号**。
- ZINC：未达到 0.073（差距 0.007527），更未达到 0.070；未优于历史 LCRC-A → **没有观察到共同
  读出的明确性能收益**。
- 与更强参照（FIXED1 / DYNAMIC / DCC-L）相比，本轮在两个数据集上都处于劣势侧，差距量级
  0.0016~0.0162（Valid）/ 0.0027~0.0120（Test），不是"接近但未达"的边界情形。

---

## 3. 与较强性能参照还有多少差距？

| 参照 | 本轮差距（Valid） | 本轮差距（Test） |
|---|---:|---:|
| PCBA vs FIXED1（历史最强 Valid 臂） | **−0.016190** | **−0.006776** |
| PCBA vs DYNAMIC（历史最强 Test 臂） | **−0.015407** | **−0.012001** |
| ZINC vs DCC-L seed0 | **+0.001990**（MAE 差） | 无本轮可比 Test 数字（DCC-L s0 Test 0.066267 只作参照，非严格匹配） |
| ZINC vs DCC-L 四 seed 均值 | **+0.004537** | — |

PCBA 的差距比"共同读出 vs W2"的差距更大：即使把最佳比较对象换成本轮的主要对照 W2，
差距（−0.0056 Valid / −0.0034 Test）也已经明显；相对 FIXED1/DYNAMIC 的差距是它的 3~4 倍。

---

## 4. Valid 与 Test 是否同向？

- **PCBA：同向，且 best = final。** Valid −0.005616、Test −0.003392（相对 W2 均为退化）。
  两者符号一致；Test 退化幅度略小但仍超出历史记录的复现带（DSCR 轮实测 AP 可复现带
  ~2e-5，见 §6）。
- **ZINC：跨模型同向，但本轮内部 best/final 反向。** 相对 LCRC-A，Valid 差 +0.003945、
  Test 差 +0.002720（都更差，同向）；但本轮 best（epoch 446）与 final（epoch 600）之间，
  Valid 变差 +0.000686 而 Test 变好 **−0.000967**——即"Valid 更优的 checkpoint 在 Test 上更差"。
  这是单 seed、1000 分子、差值 1e-3 量级的现象，不足以支持任何选择规则变化，只作为描述记录。
- 跨数据集看：MolLipo 上的共同读出收益（历史 L-COMMON-s0 RMSE 0.6296 vs L-native 0.7069）
  在本轮两个数据集上都没有复现。

---

## 5. 实现、数据、初始化及训练是否符合协议？

**是。** 20 个门禁全部通过（`analysis/checks.json`，逐条证据在 `runs`/`checks_*.json`）：

| 检查 | PCBA 结果 | ZINC 结果 |
|---|---|---|
| 1 官方划分/数量/标签/输入 | PASS（350,343/43,793/43,793；51/13/9/42/80/400；Test 标签在训练缓存中全为 NaN） | PASS（10,000/1,000/1,000；108/7/33/63/189；`lc_test.pt` `labels_loaded=false`） |
| 2 编码器初态 = 历史 builder | PASS（差异张量 0；删除的键恰为 `f`/`rho`/`readout`；W2 width audit 全匹配） | PASS（差异张量 0；删除的键恰为 `f`/`rho`；SSL 仅加载 atom/bond encoder） |
| 3 eval 模式读出前局部状态 | PASS（bitwise 相同，max\|Δ\|=0） | PASS（bitwise 相同，max\|Δ\|=0；补零段全 0） |
| 4 与独立逐图参考实现 | PASS（max\|Δ\|=6.0e-7；z_dim 556） | PASS（max\|Δ\|=6.0e-7；z_dim 547） |
| 5 唯一性质预测读出 | PASS（无 `f`/`rho`/`readout` 参数；`reader.q`/`reader.predictor` 各调用 1 次） | PASS（同上，且无 relation head） |
| 6 batch 反序 / 原子重编号 / 单图-多图 | PASS（0.0 / 1.9e-6 / 4.8e-7） | PASS（0.0 / 4.8e-7 / 6.0e-7） |
| 7 前向/loss/反向有限 + 优化器覆盖 | PASS（908,320 = optimizer） | PASS（344,718 = optimizer） |
| 8 真实 batch smoke 后重新初始化 | PASS（3 步，权重改变，重建初态可复现） | PASS（3 步，同上） |
| 9 batch order / LR / 数据规模 | PASS（68,450 updates；plan sha `06f437…`；cosine 未压缩，step 68,450 后 LR 仍 1.036e-4，horizon 末端 1e-5） | PASS（79×600 = 47,400；generator seed 101；末批 16；step 500 LR=1e-3） |
| A 读出定义一致性 | PASS（width 128 / hidden 192 / z 556 / dropout 0.10 / q 带 bias / 4 通道） | PASS（width 128 / hidden 192 / z 547 / dropout 0.0 / 补零无学习投影） |

补充事实：

- 训练配方与协议逐项一致（PCBA：AdamW 3e-4/3e-5/1e-5、wd 1e-3、clip 5、fp32、dropout 0.10、
  masked BCE；ZINC：AdamW 1e-3/1e-5、wd 1e-5、500 步 warmup、per-step cosine、clip 5、L1、
  dropout 0）。
- 每 epoch 保存可恢复状态（optimizer + scheduler + RNG + 进度 + 曲线行）；best/final
  checkpoint 与 `run.json` 的 SHA256 逐一对齐（已核验）。
- 数据顺序：PCBA 使用冻结 seed-0 plan 的前 25 epoch（`prefix_sha256` 记录在
  `runs/pcba_common_s0/run.json.batch_plan`）；ZINC 使用 `Generator(seed+101)` 的逐 epoch
  `randperm`。
- Test 流程：先由 label-free 特征与冻结 checkpoint 生成预测（**CPU 推理**，因此可逐位复现，
  见 `analysis/test_freeze.json.inference_device = "cpu"`）→ 写 `analysis/selection.json`
  + `analysis/test_freeze.json`（`test_labels_read: false` + seal `563fe8262bf54bf9…`）→ 从磁盘复核
  seal 与预测哈希 → 才读标签。
  PCBA 标签经 `cc_data.read_official_test_labels` 校验：完整矩阵 `[437929,128]`、原始
  Train/Valid 与冻结缓存逐元素一致（含 NaN mask）、Test 行严格等于官方 `test_rows`
  （`test_rows_sha256 = 9171aa54ed4070dc…`）、Test 有效标签全为 0/1（观测条目 3,376,672；
  正例 56,698）。ZINC 标签取自官方 PyG `subset=True` Test
  （1000 条，sha256 `66fd23ec…`），预测 row 断言等于 `arange(1000)`。

**参数与资源**：PCBA GPU 峰值 reserved 505 MB、ZINC 113 MB；两卡各自独立进程/设备/输出目录。

---

## 6. 执行错误、预算截断与未解决阻塞？

**无预算截断。** 两个单元都完整执行了协议规定的 epoch/update 数（25/25、600/600），
best/final checkpoint 与完整 Test 评价均已产出。GPU 用量 1.184 h（目标 2.2、硬上限 3.0），
GPU 阶段墙钟 71 分钟（硬上限 2 h）。

**执行错误（全部留痕，均未污染正式结果）：**

| 时间 | 环节 | 症状 | 处理 |
|---|---|---|---|
| 21:10 | 首轮 launch（commit `53d397ef`） | PCBA/ZINC 门禁 2 在 GPU 上 `torch.equal` 跨设备比较报错 | 改为 CPU 侧比较（`_state_equal_on_cpu`）；**未执行任何训练 step** |
| 21:21 | 第二轮 launch（commit `0b7bea04`） | 门禁 6 × PCBA/ZINC：`permute_atoms` 里 `p_inv` 在 CPU、张量在 GPU | 索引张量随目标设备搬运；**未执行任何训练 step** |
| 21:26 | 第三轮 launch（commit `1a7783fa`） | `unit` 复用了上一轮残留的 `checks_*.json` 并直接 ABORT | `run_remote.sh unit` 固定 `--force-checks`，门禁在正式作业内重跑；**未执行任何训练 step**，随后 20/20 PASS 并开始正式训练 |
| 22:11 | 首次 test job | `np.savez` 对 `.tmp` 文件名自动追加 `.npz`，ZINC 预测文件写失败 | 改用文件句柄写临时文件；**失败发生在写 freeze 之前，未读取任何 Test 标签**，`analysis/test_freeze.json` 由 22:20 的成功作业一次性写入 |

**已知数值现象（非错误）：**

- PCBA 训练期 GPU 计算的 Valid AP（0.2596568）与 Test 作业在 CPU 复算的 Valid AP
  （0.2596719）差 **1.5e-5**，落在 DSCR 轮已记录的 CUDA `index_add_` 原子加复现带
  （~2e-5）内；冻结的 Test 预测全部用 CPU 生成，因此 best 与 final（同一权重）得到**逐位相同**
  的 logits（sha `263bf2ab…`），没有 1e-5 级 AP 抖动。
- ZINC best/final 的 Valid 与 Test 反向（§4）是真实观测，不是实现问题；`best.pt` 与
  `epoch600.pt` 的权重不同（`state_dict_sha256` 不同），预测差异可复现。

**未解决阻塞：无。** 官方 Test 标签读取、对齐、AP 复核全部通过；没有用替代数据或虚构指标。

**明确不做的事：** 没有追加 seed、没有延长 PCBA horizon、没有据 Test 结果调整任何东西、
没有新增实验。

---

## 7. 产物与恢复方式

| 内容 | 路径 | SHA256 |
|---|---|---|
| PCBA best ckpt | `runs/pcba_common_s0/checkpoint_best.pt` | `613fadf29c6c43a018e9896bf6fa4c050d3d102de26058d19c1609167d9da135` |
| PCBA final ckpt (ep25) | `runs/pcba_common_s0/checkpoint_epoch25.pt` | `e5301d1145d0a22c2494a5d14ce60821b8a577508eecb4c8c44e2981fd909324` |
| PCBA resumable | `runs/pcba_common_s0/checkpoint_last.pt` | `0e1d8a95f4441300befc99fff2615d30e1278c25145439ec986c5883ad4c6f64` |
| ZINC best ckpt (ep446) | `runs/zinc_common_s0/checkpoint_best.pt` | `73cd651cc4a1fd366696a1bb1350aa25e1cc19c65158e9c0d9bf5a077a37ae38` |
| ZINC final ckpt (ep600) | `runs/zinc_common_s0/checkpoint_epoch600.pt` | `351a67f5dded4515f1aeeea006ce1d8d7302d6703a3e6412c444f4cf75ea7ead` |
| ZINC resumable | `runs/zinc_common_s0/checkpoint_last.pt` | `b8b289eb838e93bac1d1bfe33eb8bce3f377c4dc079cee81b97ab4be2fa76779` |
| 预测冻结 | `analysis/test_freeze.json` | file `186f0fbca35e91bc341b5a4109dc4e92596da403572989106703e30ed23e4335`，seal `563fe8262bf54bf96c87903fe48ebd0b8c5bef194a5587aaa4f85225ba2b941c` |
| PCBA Test logits（best/final） | `results/pcba_common_s0/test_logits_{best,final}.npy` | `263bf2ab04e5…`（两者相同） |
| ZINC Test 预测 | `results/zinc_common_s0/test_predictions_{best,final}.npz` | `940317778d94…` / `cab1383b0b91…` |
| PCBA 逐任务 Test AP | `results/pcba_common_s0/test_per_task_ap.csv` + `runs/.../per_task_ap.csv`（逐 epoch Valid） | 见 `summary.json` |
| ZINC 逐分子预测/误差 | `results/zinc_common_s0/test_per_molecule.csv` | 见 `summary.json` |
| 训练曲线 | `runs/*/train_curve.csv` | 见 `run.json` |
| 门禁/汇总 | `analysis/checks.json`、`analysis/summary.json`、`analysis/main_metrics.csv` | — |

`*.npy` / `*.npz` 按仓库既有 `.gitignore` 规范不入库；它们由冻结 checkpoint 在 **CPU** 上
逐位可复现，恢复方式是：

```bash
# 重新推导冻结的 Test 预测并与 analysis/test_freeze.json 的哈希比对（不读标签）
rr run res cd-v0-reverify --pool res-gpu0 \
  --result tracks/structural-sufficiency/common_readout_cross_dataset_v0/analysis \
  -- bash tracks/structural-sufficiency/common_readout_cross_dataset_v0/run_remote.sh verify cpu
```

（`cd_test.verify_frozen_predictions` 只重算预测并比对 `logits_sha256` / `pred_sha256` /
`pred_file_sha256` / `state_dict_sha256`，结果写入 `analysis/test_freeze_reverify.json`。）
该恢复路径已实跑一次（rr `cd-v0-reverify-20261202-223007-36c71750`，commit `3577cd93`）：
**4/4 冻结预测的 checkpoint / state_dict / 预测哈希全部 match，`labels_read=false`**。
训练可从 `checkpoint_last.pt` 恢复：`run_remote.sh unit <pcba|zinc> <dev> --resume <last.pt>`
（optimizer/scheduler/RNG/进度/曲线行均在 checkpoint 内，恢复时校验 plan 与 RNG 哈希）。

---

## 8. 边界与不可宣称的结论

- 本轮只有 **1 个 seed × 1 个 horizon × 1 个数据集各一**，没有 seed 方差估计；PCBA 的
  best epoch 恰在 prefix 末端（25），说明该 horizon 下 Valid 仍在上升，被测值依赖 horizon 选择。
- 读出替换同时改变了**结构**与**参数量**（PCBA −86,004；ZINC +107,199），因此不能把差异单独
  归因于"共同读出"的计算形式，也不能反推 MolLipo 上的收益机制。
- ZINC 保留了历史 LCRC-A 的 atom108/S1/S2/bond-mean 特征定义，PCBA 保留 W2；两者不是同一
  输入契约，跨数据集的数字不可直接横比。
- 本轮结果**不支持**任何"跨数据集泛化优势""结构知识复用""机制有效/无效"的宣称；它只说明：
  在这两个数据集、这套配方、这个 horizon 下，共同读出没有带来可观察的正向性能信号。
- Test 为已暴露集，所有 Test 数字只是描述性工程记录，未用于任何选择。

---

## 9. 结论（六问速览）

1. **性能**：PCBA Valid AP 0.259657 / Test AP 0.250225；ZINC Valid MAE 0.080527 / Test MAE
   0.069502（best），final Test 0.068535。
2. **相对历史基线**：PCBA 比 W2 差 −0.005616（Valid）/ −0.003392（Test）；ZINC 比 LCRC-A 差
   +0.003945（Valid）/ +0.002720（Test）。两个数据集都是退化。
3. **与强参照差距**：PCBA 落后 FIXED1 0.0162/0.0068、落后 DYNAMIC 0.0154/0.0120；ZINC 落后
   DCC-L s0 0.00199（Valid）、落后四 seed 均值 0.00454。
4. **Valid/Test 同向**：跨模型都同向（均退化）；ZINC 内部 best/final 反向（Valid 变差、
   Test 变好，1e-3 量级）。
5. **协议符合性**：符合。20/20 门禁通过，配方/数据/初始化/顺序/规模逐项核对，Test 先冻结后读。
6. **错误/截断/阻塞**：无预算截断、无未解决阻塞；4 次执行期故障均发生在训练 step 或标签读取
   之前，修复后重跑，正式结果未受影响。

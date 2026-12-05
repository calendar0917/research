# 证据库：组织方式、审查状态与覆盖

本目录是 [`RESEARCH_SYNTHESIS.md`](../RESEARCH_SYNTHESIS.md) 的证据底座，不是新的研究计划，也不替代各实验目录的 `REPORT.md` / `PROTOCOL.md`。原则是**一事一处**：实验事实留在原目录；这里只做机器索引、跨实验发现与假设/基线索引，并用稳定 ID 互相引用。

全仓索引生成基准：`768137e8e522de0aaac20fbb97c2052e79afd04c`（`origin/main`，2026-12-05）；本轮定向修订的核对基准：`658f2ad1`（核对时 `origin/main` HEAD，2026-12-05）。索引已重新生成；此后新增实验需重新运行索引脚本。

## 1. 文件

| 文件 | 用途 |
|---|---|
| [`experiments.jsonl`](experiments.jsonl) | 全仓实验/分析轮的机器索引；一行一个记录 |
| [`HYPOTHESES.md`](HYPOTHESES.md) | `H-001`…`H-022` 假设、支持/反证、状态与重新讨论条件 |
| [`FINDINGS.md`](FINDINGS.md) | `F-001`…`F-016` 核心发现；区分事实/认识/待讨论解释 |
| [`BASELINES.md`](BASELINES.md) | 可靠性能坐标；逐项标注 split、指标、参数量、seed、Test 暴露、可比性 |
| [`../../scripts/build_evidence_index.py`](../../scripts/build_evidence_index.py) | 只读扫描器；生成 `experiments.jsonl` |
| [`../../scripts/evidence_overrides.py`](../../scripts/evidence_overrides.py) | 已读报告/协议/代码后的手工核心字段；与自动抽取分离 |

## 2. 索引口径

扫描范围：`tracks/*` 下的实验目录，以及 `tracks/*/results/*`。排除 `archive`、`code`、`configs`、`docs`、`notes`、`runs`、`data`、`cache` 等支持目录；但保留 `ksvd` 轨中无 marker 的结果目录，标为 `artifact_only`。

- **546 条记录**：448 个 `experiment_round`，98 个 `artifact_only`（在 `658f2ad1` 基础上新增 `observable_structural_function_interface_8h_v0`）。
- **389 个 round 有 `REPORT.md`**（86.8%）；249 个有 `PROTOCOL.md`（55.6%）；57 个 round 没有 report/protocol marker（12.7%）。
- 27 个 round 有 `ERRATA`/`ERRATUM` 标记。
- 75 条记录有手工假设映射；54 条记录有人工核对的机制/性能/边界字段（`extraction = manual_source_checked`）。

`REPORT.md` 计数少于仓库中所有 `REPORT.md` 的总数，因为索引按“实验轮”聚合：`runs/`、`cache/`、`archive/` 中的报告不作为独立轮次；嵌套在 `results/` 或 `analysis/` 下的报告会挂到父轮。

### 字段

| 字段 | 含义 |
|---|---|
| `experiment_id` | 稳定轮次 ID；`ksvd/*` 与 `structure-contribution/*` 带 track 前缀 |
| `track` / `path` | 所属 track 与原目录 |
| `record_type` | `experiment_round` 或 `artifact_only` |
| `research_question` / `mechanism_summary` | 轮次问题与机制；核心轮次手工核对 |
| `hypothesis_ids` | 映射到 `H-*`；未映射为空 |
| `datasets` / `splits` / `metrics` / `seed_count` / `parameters` | 数据与评估坐标；自动抽取可能为空 |
| `control_type` | 对照类型；核心轮次手工填写 |
| `main_observation` / `performance_results` | 一句话结论与关键数字；核心轮次手工核对 |
| `positive_evidence` / `negative_evidence` / `limitations` | 支持、反证、边界 |
| `stop_decision` | 原报告的停止/继续标签，不改写 |
| `test_exposure` | `NOT_READ` / `DEVELOPMENT_TEST` / `EXPOSED_PUBLIC_TEST` / `TEST_MENTIONED_UNCLEAR` / `NOT_MENTIONED` |
| `review_depth` | 见下节 |
| `evidence_sources` / `report_sha256` | 原报告/协议/配置与报告哈希 |
| `first_commit_date` / `last_commit_date` | 该目录首次/最后提交日期（Git 元数据） |

自动抽取只用于“定位”，不作为结论。`main_observation` 若来自自动抽取，可能只是报告首页段落；只有 `manual_source_checked` 的字段可当作已核对。索引不读取标签、不导入模型、不运行训练。

## 3. 审查深度

| 深度 | 含义 | 允许的用法 |
|---|---|---|
| `INDEXED_ONLY` | 只扫描路径/标题/元数据 | 只能用于“存在性/覆盖”统计，不能引用其结论 |
| `REPORT_REVIEWED` | 读了 `REPORT.md`，核对主表/停止标签/主要边界 | 可作为描述性证据；机制判断需再查协议/代码 |
| `PROTOCOL_VERIFIED` | 报告 + `PROTOCOL.md`，核对数据/split/评估/停止规则 | 可作为协议内结论；跨协议比较仍需 BASELINES 的可比性标注 |
| `IMPLEMENTATION_VERIFIED` | 报告 + 协议 + 关键源码，核对计算图/损失/读出 | 可作机制判断；仍受数据/seed 范围限制 |

当前 447 个 round 的审查深度：

| 深度 | 数量 | 占比 |
|---|---:|---:|
| `INDEXED_ONLY` | 365 | 81.7% |
| `REPORT_REVIEWED` | 36 | 8.1% |
| `PROTOCOL_VERIFIED` | 41 | 9.2% |
| `IMPLEMENTATION_VERIFIED` | 5 | 1.1% |
| **已审查（≥ REPORT_REVIEWED）** | **82** | **18.3%** |

5 个 `IMPLEMENTATION_VERIFIED`：`direct_structural_computation_recurrence_v0`、`quadratic_structural_response_pilot_v0`、`r2_sentence_replication_v1`、`lcrc_performance_longrun_v1`、`zinc_performance_search_v1`。源码核查覆盖：LCRC 计算图、DCC-L 双通道、GWIC/R2 编码器、DSCR 五臂、QSR 读出。

### 按 track

| track | rounds | 有 REPORT | 有 PROTOCOL | ≥ REPORT_REVIEWED | IMPLEMENTATION |
|---|---:|---:|---:|---:|---:|
| structural-sufficiency | 269 | 268 | 214 | 69 | 5 |
| ksvd | 129 | 75 | 15 | 5 | 0 |
| structure-contribution | 44 | 40 | 17 | 6 | 0 |
| structural-query-learning | 2 | 2 | 1 | 1 | 0 |
| tree-statistics-boundary | 1 | 1 | 1 | 1 | 0 |
| ksdv | 1 | 1 | 0 | 0 | 0 |
| reference-delta-learning | 1 | 1 | 0 | 0 | 0 |
| gnn-gsn / gsn-replication / hod-gnn-replication / wl-subtree-kernel | 0 | 0 | 0 | 0 | 0 |

`gnn-gsn` 的旧仓已遗失；本索引只有该 track 的现存目录/说明，不能恢复历史数字。`gsn-replication`、`hod-gnn-replication`、`wl-subtree-kernel` 当前没有可索引的实验轮。

## 4. Test 暴露

447 个 round 的声明分布：

| 状态 | 数量 | 含义 |
|---|---:|---|
| `NOT_READ` | 111 | 报告明确 official Test 从未读取/加载/评分 |
| `DEVELOPMENT_TEST` | 72 | 开发期评分（逐 epoch、best-Valid 选点、train+valid refit 终端评估等） |
| `EXPOSED_PUBLIC_TEST` | 1 | 一次性公开 Test（tree-statistics-boundary） |
| `TEST_MENTIONED_UNCLEAR` | 72 | 提到 Test 但无明确访问声明 |
| `NOT_MENTIONED` | 191 | 报告未提 Test；不能推断未读 |

“Test 未读”是原报告声明；索引没有独立验证访问日志。`DEVELOPMENT_TEST` 不能写成“泛化到 Test”；`EXPOSED_PUBLIC_TEST` 不能再用于选点。

## 5. 覆盖与缺口

**已覆盖**：
- 全部 12 个 track 的目录级扫描；7 个 track 有 experiment round。
- 393 份 canonical `REPORT.md` 的路径/标题/元数据；389 份挂到记录，388 个 round 有报告（另 1 份为 track-level 报告）。剩余 4 份嵌套 posthoc/audit 报告作为父轮分析，不单独计轮：`tracks/ksvd/audit/tccd_v2_*`（3 份）与 `tracks/structural-sufficiency/results/zinc_bond_conditioned_context_attention_v1/posthoc_frozen_mode_error_v1`。
- 核心机制链：LCRC/DSCR、R2/QUAD/R2-MOMENT、SPBA、结构发现/必要性、ZINC DCC-L、PCQM、KSVD 字典/统计/重用、CSCl/BJOC、TSB、SQ。
- 真实结构共享/环境响应链（本轮定向复核）：`structural_role_sharing_route_8h_v0`、`shared_structural_computation_generalization_v0`、`structure_preserving_shared_computation_v0`、`structural_functional_equivalence_followup_v1`、`structural_effect_diagnosis_v0`、`structural_state_action_v0`、`structural_state_response_learning_v0`、`structural_response_coordinate_screen_v0`。
- 关键源码：`lcrc_model.py`、`dcc_models.py`、`gwic_model.py`、`r2_common.py`、`qsr_common.py`、`ds_model.py`。

**未覆盖/低覆盖**：
- `ksvd` 仍有 124/129 个 round 仅 `INDEXED_ONLY`；只深读了 5 个 ZINC CSSD 关键轮次 + 2 份 track-level 总结（`KSVD_FROM_SCRATCH_ROUTE_STATUS_20260731.md`、`results/luyin16/EXPERIMENT_ROUTE_SUMMARY_20260829_ONWARD.md`）。早期 cache-only 目录（如 `compact_v4_*`）没有报告，不能引用结论。
- `structure-contribution` 仍有 38/44 个 round 仅 `INDEXED_ONLY`；深读集中在 CSCl v0/v1、BJOC performance/explanation/architecture/junction。
- `structural-query-learning` 只深读 SQ pilot；query discovery 的控制不完整。
- `ksdv`、`reference-delta-learning` 各 1 个 round，未深读；`gsn-replication`/`hod-gnn-replication`/`wl-subtree-kernel` 无 round。
- `docs/luyin/` 录音是导师讨论原文，不是实验证据；本索引没有把转写内容当作已验证事实。涉及数字（如 PCBA 0.26 vs SOTA 0.3）只在综合文档中标注“导师口径/待核对”。
- 未做：GPU、训练、微调、重评估、Official Test 读取、超参搜索、新实验、历史资产移动/删除。

## 6. 已知限制

1. **自动抽取有噪声**：标题、数据集、参数、seed 可能误抽；只有 `manual_source_checked` 字段可作结论。`main_observation` 为空或像元数据时，说明该轮只到 `INDEXED_ONLY`。
2. **报告数 ≠ 轮次数**：一个轮次可能有多份报告/嵌套报告；索引按父轮聚合，`REPORT.md` 计数与文件系统 `find` 计数不同。
3. **Test 声明不可独立验证**：索引保留原报告声明；没有访问日志时不能证明“从未读取”。
4. **跨协议不可比**：`BASELINES.md` 的可比性标签是硬约束；不要把 `SAME_SPLIT` 当 `STRICT_MECHANISM`。
5. **单 seed 多**：多数结构轮次是 1 seed；`FINDINGS.md` 已逐条标注，不能把点估计当稳定效应。
6. **历史负结果不会被“综合”洗白**：`HYPOTHESES.md` 的状态是“在已测范围内”，不是普遍证伪；重新讨论必须满足各条的重新讨论条件。
7. **源码核查只覆盖关键路径**：未逐行审计所有实验代码；`IMPLEMENTATION_VERIFIED` 只表示关键计算图/读出被核对。

## 7. 维护方式

```bash
# 只读扫描；不会训练、不会读标签
python3 scripts/build_evidence_index.py
```

新增核心实验后：
1. 在原目录保留 `REPORT.md` / `PROTOCOL.md`，不要改写历史报告；需要修正时追加 `ERRATA`。
2. 在 `scripts/evidence_overrides.py` 增加该轮的已核对字段（问题、机制、支持/反证、边界、Test 暴露）。
3. 在 `HYPOTHESES.md` / `FINDINGS.md` / `BASELINES.md` 用稳定 ID 增加或修订条目；不要在多个文件重复同一事实。
4. 重新生成索引，检查 `review_depth` 与覆盖表；若新增 track/目录，更新本 README 的覆盖统计。
5. 不因“整洁”删除旧轮次；失败的假设保留，并在 `HYPOTHESES.md` 写清重新讨论条件。

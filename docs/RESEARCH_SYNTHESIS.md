# 图结构学习：研究目标、证据与未决问题

> **状态**：`REVISED_FOR_RESEARCH_DISCUSSION`
> **修订基准**：`658f2ad1`（执行前核对 `origin/main` HEAD，2026-12-05）
> **证据底座**：[evidence/](evidence/README.md)、[HYPOTHESES.md](evidence/HYPOTHESES.md)、[FINDINGS.md](evidence/FINDINGS.md)、[BASELINES.md](evidence/BASELINES.md)
> **边界**：本轮只做文档定向修订与已有产物核对；没有新实验、GPU、训练、微调、Test 访问、历史资产迁移或模型代码修改。该标记表示文档可供科研讨论，不代表研究者已确认全部科学判断。

## 1. 研究目标

先把导师观点、研究者目标和技术实现分开。转写中的说话人1（导师侧）说：“现在这个解释性不强，最大的原因是因为你每一个都是固定去描述它的，那你没有办法从中去找到一些就是这个贡献的规律……我们最最重要的是去找到它里面的贡献规律”（[luyin23 L60](luyin/luyin23.txt#L60)）；他还认为“可解释性好的话，我们至少能知道改进的方向”（[luyin24 L91](luyin/luyin24.txt#L91)）、“我认为他肯定应该拆”（[luyin24 L98](luyin/luyin24.txt#L98)）。这些是问题意识与研究判断，不是实验结论；“应该拆”“解释能帮助改进”仍待验证。

研究者侧的描述是：“没办法从我们的计算过程中去反推出……某种关键的东西。我们得要是自己定义某种关键的东西，然后去证明它确实有影响。就是这样子，就变成有点也是任意吧”（[luyin23 L23–25](luyin/luyin23.txt#L23)）。这指出的是当前解释的构造性问题，而不是“必须采用某种分解”的结论。

因此，核心研究目标仍是：**解决 GNN 隐式传播带来的理解困难，获得具有较强结构可解释性和竞争性预测能力的图学习方法。** 研究重点包括：真实带属性的结构；结构贡献的规律；结构作用与环境的关系；结构知识的复用；解释对模型理解和改进的价值。

这里有两个不同层次的问题：一是模型是否使用了结构、使用了哪些结构（描述/诊断）；二是这些结构作用是否形成可复用的功能规律、能否指导改进（解释/干预）。可审计性主要回答前者的一部分，不自动回答后者。把两者合并，容易把“能复算”误写成“已理解”。

可审计性是阶段性成果，不是可解释性的替代定义。数学上的唯一归因也不是未经论证的必要条件。本文不预先指定非递归、局部函数、加性读出、字典、注意力等具体技术路线。

当时的实现只是候选：单原子二阶邻域、路径 embedding、全局统计调制、局部影响求和（[luyin23 L4–7](luyin/luyin23.txt#L4)）；词—句—段、频繁子图/诱导子图打分（[luyin24 L14–20](luyin/luyin24.txt#L14)）。研究者也指出，对已经压缩的向量再做 KSVD 不会自动产生可解释性（[luyin24 L24–25](luyin/luyin24.txt#L24)）。把历史实现当成研究目标本身，是过去叙事最大的混淆。本文对历史方法的评价因此按证据类型分层：表示/压缩、预测性能、可审计性、结构功能理解；一层的结果不自动外推到另一层。

## 2. 两条新增证据链

### A. 真实结构语义与共享计算

需要区分 CORE 与 ALL：CORE 是高频截断角色空间（约 500 类型/1,000 角色），ALL 是完整角色空间（约 17k–18k 类型/30k 角色）。历史 ALL 结果中，D0 的 FREE 为 0.7074、REAL 为 0.5936；D1 的 FREE 为 0.6951、REAL 为 0.6305（ALL 的 free 臂参数约 1.9M，REAL 约 11.7k，二者不是同容量对照）（[role-sharing](../tracks/structural-sufficiency/structural_role_sharing_route_8h_v0/REPORT.md)；[shared computation](../tracks/structural-sufficiency/shared_structural_computation_generalization_v0/REPORT.md)）。随机共享控制为：SLOT-REAL 0.6409 vs SLOT-NULL 0.7347；SHARE-LIN-REAL 0.6261 vs SHARE-LIN-NULL 0.6505，且 REAL 优于数据驱动 XPCA 0.6876；在 25%/50% 标签下，真实共享分别比 free 好 +0.0605/+0.0690。

严格匹配实验在 LOG 输入下得到 coverage gain 0.0437/0.0265、semantic gain 0.0188/0.0370；seed 1 的两个增益在两个 split 上仍为正（coverage 0.0309/0.0574，semantic 0.0199/0.0554）。同时必须保留局限：部分 CI 跨零（如 D0 semantic scaffold CI [−0.0385,+0.0757]）；64 类型方案相对 CORE 在 D0 为正（+0.0582），D1 只有 +0.0101，低于 0.015 门槛，且 TASK 相对语义 NULL 的增量很小（D0 +0.0027，CI 跨 0；D1 +0.0087）；绝对性能不足，该轮最佳 full-Train Valid 0.7169（ALL-REAL），落后上一轮 0.6850 与 RAW-GNN-V 0.6295。

基线退化曾被误读为表示问题。`structure_preserving_shared_computation_v0` 的 P0 复核显示：D0 历史 0.5936 可复现为 0.5893（sparse）或 0.5926（cached）；D1 历史 0.6305 复现为 0.6295；把初始化标定改为 preactivation-RMS=1 后得到 0.6414，恰好是上一轮的读数；配对 bootstrap 的回归量为 −0.0488 [−0.0759,−0.0218]，说明那段退化主要来自初始化尺度，而不是共享基。之后恢复旧标定，基线回到 0.5926/0.6295（[structure-preserving](../tracks/structural-sufficiency/structure_preserving_shared_computation_v0/REPORT.md)）。

这里的关键不是“真实结构一定更好”，而是：在同一个角色空间、同一读出、同一训练配方下，真实描述子相对随机描述子和数据驱动基有增量；但相对自由权重的优势只在低标签/完整空间出现，且不是同容量对照。CORE 是高频截断，ALL 含长尾；CORE 的负结果说明“截断空间 + 自由权重”不能证明共享语义无效，ALL 的正结果也不能证明所有共享都有效。

这组复核也说明：历史数字的退化不一定来自机制失败，初始化/标定等实现因素可以造成与机制效应同量级的差异；跨轮次比较必须先核对实现口径。

凝练认识：真实结构语义在已测试条件下具有参数共享和计算复用价值；但尚未形成紧凑、可理解的结构函数体系。CORE 下的负结果不能概括为全部结构共享实验的结论。

### B. 真实结构替换与环境条件响应

PCQM 的真实替换环境差异定义为：同一 canonical 替换 A→B 在两个 exact context C1、C2 上的效应之差，`D = Δ(C2) − Δ(C1)`，其中 `Δ(C) = y(B|C) − y(A|C)`。它衡量同一替换的任务效应如何随环境变化，而不是替换本身的平均效应（[state-action](../tracks/structural-sufficiency/structural_state_action_v0/REPORT.md)）。

在 59,214 个矩形上，ZERO、PAIR_Q、LOCAL、LCRC 的 MAE 分别为 0.4827、0.4687、0.4406、0.1798 eV；LCRC 的相关系数 0.926，显著响应方向准确率 89.2%（|D_true|≥0.10，n=45,876）。LCRC 的完整计算可等价重写为可累加局部状态 `U(G)=Σ_v φ(h_v)`（φ 维数 1,158）与非线性读出 `H`；在 1,024 个固定 hash 分子上预测重建最大误差 9.878e-7 eV。相同编辑记录的状态增量可以精确复算：29,313 对，通过率 1.0000，最大绝对误差 7.46e-6。

严格相同 ΔU、Δg 的子集只有 38 个矩形，低于预设的 50 个门槛，只能作为描述性证据：该子集上 LCRC macro MAE 0.1343 vs ZERO 0.2168，方向准确率 0.8333，但不能作显著性主张。后续响应监督和响应坐标学习没有获得进一步增益：SSRL 三臂的 best epoch 都是 0，固定终点反而比原始 W3 差；RECT 比 ABS 更差（环境交互 macro +0.000719，CI 不含 0）；坐标 screen 的稳定 COORD 0.46382 vs OFFSET-A 0.44938（−3.21%），未过 15% 门槛，外推更差（[SSRL](../tracks/structural-sufficiency/structural_state_response_learning_v0/REPORT.md)；[coordinate screen](../tracks/structural-sufficiency/structural_response_coordinate_screen_v0/REPORT.md)）。

U/H 等价重写是“计算账目”而非新机制：它说明 LCRC 的预测可以分解为局部状态之和加非线性读出，不说明这些状态具有可读的化学含义。相同编辑记录的 ΔU 可复算，说明模型对编辑的表示是确定的；严格子集上仍有不同 D，说明任务响应还依赖初始状态和非线性读出，但这只有 38 个矩形，不能作为稳定规律。

必须明确整图模型与查表模型的信息访问差异：LCRC 读整张图并做绝对预测，ZERO/PAIR_Q/LOCAL 只有固定查表或局部片段；上述差距说明“环境效应真实存在且可被结构级模型部分预测”，不能直接归因于某个独立结构机制。同理，SFEC 的 PAIR_Q 使用两个支持标签做条件查表，LCRC 不使用 pair 标签而读整图；两者不是同一信息集，不能把 MAE 差距写成“整图机制优于查表机制”。

凝练认识：已有模型能够部分预测真实结构替换的环境依赖性，但尚未形成可理解、可复用的结构功能规律。

## 3. 六条认识

以下六条是当前综合入口的组织方式；不删除原有 F-* / H-* 条目，也不改变已有 ID 的稳定性。

1. **递归隐状态传播不是获得竞争性性能的唯一方式。** 支持：FIXED1 只读 h0 但看真实邻居，在 PCBA Valid 追平 DYNAMIC（+0.0008/+0.0001）；DCC-L 无递归 MP 在 ZINC 4-seed Test 0.067319；PCQM W2 1M 0.1323 eV。反证：DYNAMIC 在 PCBA Test 仍有 +0.0086；含键 MP 的 V 0.258362 高于所有无 MP 臂；Test 符号冲突。这条认识只否定“递归必要”，不否定递归在部分任务的有效性；也没有回答递归造成的隐式混合是否仍是理解困难的主要来源。范围：PCBA/ZINC/PCQM 的部分坐标，未完成同容量/同输入/同读出全因子分离。证据：F-004、H-008、H-009、H-016。

2. **结构表示的完整性与结构计算能力是不同问题。** 支持：完整角色空间线性 Fit/Dev R² 0.9934/0.9586，而 128 维共享 descriptor 只有 0.4915/0.5013；高阶覆盖只把局部非线性增益缩小 0.028/0.029，ALL-LIN 仍落后 ALL-NL 0.160/0.194；完整 1,431 类型 exact counts 仍只有 0.7322/0.6878。反证：coverage 确实带来 +0.0437/+0.0265，完整覆盖也改善线性映射（+0.0121/+0.0410）；表示容量不是无效，而是不会自动转化为任务性能。因此，“把结构表示做得更完整”与“让结构计算更强”是两个问题；前者可用覆盖/重建衡量，后者必须用下游任务和匹配对照衡量。范围：Lipo/PCQM，128 维只是一种压缩。证据：F-002、F-012、H-001、H-015。

3. **真实结构语义在部分条件下具有计算复用价值。** 支持：证据链 A 的 ALL 结果、标签效率 +0.0605/+0.0690、REAL>NULL/XPCA、严格匹配的 coverage/semantic gains 及 seed-1 方向。反证：CORE 100% 标签下 SHARE-LIN-REAL 0.6261 不优于 FREE 0.6137；CORE 的 D1 REAL 0.6164 不优于 NULL 0.6158（差 0.0006）；部分 CI 跨零；64 类型未在 D1 复现；该轮最佳 Valid 0.7169（ALL-REAL）不竞争。边界是“已测共享实现”，不是“任何结构语义共享”；真正的可理解函数体系还需要紧凑性、跨 split 稳定性和可读规则。范围：Lipo D0/D1/full Train，固定角色空间与 descriptor；不是通用复用性证明。证据：F-013、H-003、H-021。

4. **结构的任务作用依赖环境，已有模型能够部分学习这种依赖。** 支持：证据链 B 的 D 指标、0.1798 eV、0.926、89.2%、U/H 等价重写、ΔU 精确复算。反证：绝对误差仍约 0.18 eV；严格子集仅 38 个矩形；SSRL 与坐标 screen 无后续增益；整图/查表访问范围不同，不能把优势归因于独立结构机制。因此当前证据支持“环境依赖可被部分预测”，不支持“模型已经掌握可复用的环境规则”；后者需要可读规则、干预验证和跨 context 复现。范围：PCQM 1M/Valid、冻结 W3、单 checkpoint。证据：F-014、H-007、H-022。

5. **计算可追溯性不等于结构功能理解。** 支持：QUAD 闭合 5e-15、LCRC 2.2e-6、U/H 9.9e-7，归因可复算，能用于诊断/证伪（如 BJOC 全局混合、DSNA 冻结归因≠重训必要）。反证：贡献高度分布（高归因/随机 1.1–1.6×）；同一角色跨分子效应方向 cosine 0.59–0.67；LCRC 规则 skill≈0；仅 46.2% 分子外部对齐与预测依赖同为正；高第一层质量真实 occurrence 的整图效应反而小于随机（0.568/0.411）。可追溯性仍有价值：它能排除错误解释、定位非局部混合、区分“模型使用”与“结构必要”；但它是诊断工具，不是功能理解本身。范围：模型内部账目，不是化学因果。证据：F-006、F-008、H-012、H-013、H-020。

6. **结构发现与预测改进之间尚未建立有效连接。** 支持：32 类删除 +0.1417 D0/+0.0538 D1，匹配对照 +0.001，13/32 跨 split；64 类型相对 CORE 在 D0 +0.0582，严格遮蔽 7.76%。反证：重训 CORE+DISC 0.6361 差于 CORE 0.6291；DSNA 重训恢复 88.2%/105.7%，DISC 特异性 CI 含 0；64 类型 D1 低于门槛；坐标 screen 无迁移；没有解释驱动的独立 Test 增益。发现-重训的断裂可能来自候选库、监督目标、容量或优化，不应简单归因于“结构没用”；但现有证据也没有给出可复用的连接机制。范围：Lipo/PCQM，固定候选库与读出。证据：F-007、H-004、H-005、H-020。

## 4. 未决问题

1. 如何从有效预测计算中获得有真实结构语义、可验证且具有复用价值的功能知识？
2. 如何理解结构作用与环境之间的关系？
3. 如何让结构知识真正帮助理解和改进模型？
4. 如何在实现这些目标的同时保持竞争性预测能力？

这四个问题分别对应：结构知识的表示与验证、环境条件的建模、解释到改进的因果链、以及性能约束下的可解释性。它们是判断已有证据是否足够的坐标；不是四个待启动的实验。

## 5. 审计边界、覆盖与停止

本轮不重新扫描全部 447 个实验轮次。索引仍保留 545 条记录（447 个 `experiment_round`、98 个 `artifact_only`）；本轮新增/复核 8 个轮次，已审查（≥`REPORT_REVIEWED`）从 77/447 增至 82/447（18.3%），其中 `REPORT_REVIEWED` 36、`PROTOCOL_VERIFIED` 41、`IMPLEMENTATION_VERIFIED` 5；365 个仍为 `INDEXED_ONLY`。未审查部分不能用于结论；索引中的 Test 暴露是报告声明，不是独立访问审计。当前暴露分布为：`NOT_READ` 111、`DEVELOPMENT_TEST` 72、`EXPOSED_PUBLIC_TEST` 1、`TEST_MENTIONED_UNCLEAR` 72、`NOT_MENTIONED` 191；不能从“未提及”推断未读。

本轮核对的关键轮次包括：[role-sharing](../tracks/structural-sufficiency/structural_role_sharing_route_8h_v0/REPORT.md)、[shared computation](../tracks/structural-sufficiency/shared_structural_computation_generalization_v0/REPORT.md)、[structure-preserving](../tracks/structural-sufficiency/structure_preserving_shared_computation_v0/REPORT.md)、[SFEC v1](../tracks/structural-sufficiency/structural_functional_equivalence_followup_v1/REPORT.md)、[effect diagnosis](../tracks/structural-sufficiency/structural_effect_diagnosis_v0/REPORT.md)、[state-action](../tracks/structural-sufficiency/structural_state_action_v0/REPORT.md)、[SSRL](../tracks/structural-sufficiency/structural_state_response_learning_v0/REPORT.md)、[coordinate screen](../tracks/structural-sufficiency/structural_response_coordinate_screen_v0/REPORT.md)。这些轮次的原始报告、可用协议/ERRATA 与关键数字已核对；索引字段写入 `scripts/evidence_overrides.py` 并重新生成 `experiments.jsonl`。

未覆盖/低覆盖仍包括：KSVD 124/129、structure-contribution 38/44 仍为 `INDEXED_ONLY`；大量轮次单 seed；部分 Test 数字是开发期评分；录音转写是讨论材料，不是实验证据；化学因果没有外部验证。证据细节见 [FINDINGS.md](evidence/FINDINGS.md)、[HYPOTHESES.md](evidence/HYPOTHESES.md)、[BASELINES.md](evidence/BASELINES.md)。

本文完成后停止：不提出新架构，不启动新实验，不进行下一轮自动收束，不读取 Official Test。`REVISED_FOR_RESEARCH_DISCUSSION` 只表示文档可供科研讨论。

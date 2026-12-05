# 核心发现索引

每条发现只回答一个可争辩的命题。`事实` 指在已读产物中可直接核对的结果；`认识` 指跨实验的解释，仍有适用范围；`待讨论解释` 指竞争解释尚未被区分。发现 ID 稳定，供 [`RESEARCH_SYNTHESIS.md`](../RESEARCH_SYNTHESIS.md) 与 [`HYPOTHESES.md`](HYPOTHESES.md) 引用。

---

## F-001 性能优势主要来自可学习的局部非线性聚合，而不是递归深度

**类型**：认识（高可信，范围内）

**表述**：在 Lipo/PCBA/ZINC 的已测坐标里，把局部结构变成可学习的非线性内容、再做一次真实邻居聚合，是最大的单项性能效应；把递归层数从 2 加到 5、或把感受野从全图压到 radius-2，收益都小得多。

**最强支持**：
- `structural_predictive_bottleneck_audit_v0`：COUNT 0.7232 → GINE2 0.6423（+0.081）；GINE 2→5 层仅 +0.0079，CI 跨 0。
- `structural_encoder_bottleneck_v0`：L-COMMON 0.6296 → L-WIDE 0.6704（点估计更差，CI 跨 0）；GX-EGO2 0.5880 vs GX-FIXED 0.5712（半径限制仅 +0.0168）；GX-EGO2 比 L-WIDE 好 0.0824。
- `direct_structural_computation_recurrence_v0`：FIXED1 只读 h0，Valid 追平 DYNAMIC。

**最强反证/边界**：
- `lcrc_pcba_dynamic_v1`：DYNAMIC 相对 W2 Test +0.0086，说明真实 MP 仍有可测增益。
- `lcrc_pcba_structural_gain_sprint_v1`：V（含键 MP）0.258362 高于所有无 MP 臂。
- 这些是 PCBA 40 epoch、Lipo 420 Valid 的坐标，不等于所有图任务。

**对目标的意义**：可解释性不必从“删掉递归”开始；更该约束局部函数类、邻居访问与全局读出。

**未知**：没有完成“同容量、同输入、同读出、同训练预算”的全因子对照；局部非线性与邻居访问的各自贡献仍未完全分离。

**链接**：H-008、H-009、H-019。

---

## F-002 结构分辨率存在“局部身份”阈值，超过后收益迅速消失

**类型**：认识（中高可信）

**表述**：把局部模式从全局统计推进到 WL2/局部身份，会带来大而稳的增益；再推进到 WL3、精确高阶交互、更大词表或更多层，通常只得到小而不稳的增益。

**最强支持**：
- `tree-statistics-boundary`：WL2−G0 Valid −0.1530（3/3 CI 不含 0）；WL3−WL2 仅 −0.0039（CI 跨 0）；count−binary +0.0007 方向不稳。
- `lcrc_pcba_s3_v1`：S3 相对 W2 Valid +0.006216，但这是 3-hop 的弱信号。
- `C4_SUMMARY`（合成）：严格 1-hop 0.84，随机游走 + 共享 KSVD 约 1.0；闭包 motif 需要更大感受野。

**最强反证/边界**：
- `lcrc_pcba_s3_selective_v1`：S3 的 Valid 优势在 Test 反转为 −0.002983。
- `rooted_interaction_cumulant_encoder_pilot_v0`：RICE-CUM 0.5994，仍落后 R2 0.049、GINE 0.073。
- `structural_unit_content_bottleneck_v0`：完整 1431 类型 exact counts 仍只有 0.7322/0.6878。
- `structural_predictive_bottleneck_audit_v0`：更深 GINE 只带来常数偏移。

**对目标的意义**：继续堆结构分辨率不是高杠杆方向；应优先问“局部函数是否可学、读出是否保留分布”。

**未知**：什么任务需要 3-hop/闭包；C4 合成结论能否迁移到真实分子仍未证明。

**链接**：H-001、H-015。

---

## F-003 真实拓扑的作用主要是邻居访问与局部统计，不是显式 pair/ownership 对应

**类型**：认识（中高可信，需分层）

**表述**：真实图结构有价值，但价值主要来自“让局部算子看到真实邻居/真实局部环境”；把“谁连谁”做成显式 pair、两跳对应、ownership 或端口绑定，在已测分子任务上没有稳健增益。统计联合 P(T,A) 是另一回事，ZINC 单 seed 有正信号。

**最强支持**：
- `direct_structural_computation_recurrence_v0`：FIXED1（真实邻居访问）相对 SELF Valid +0.0065/+0.0055。
- KSVD ZINC 直接结构 full：S+binding Test 0.4134 vs S+direct-marginal 0.4457（单 seed）。
- `C4_SUMMARY`：随机游走感受野对闭包 motif 必要（合成）。

**最强反证/边界**：
- DSCR：REAL2−FIXED1 −0.0067；REAL2−BAG2 ±3e-4。
- `context_conditioned_structural_computation_v0`：D（真实关系分组+gate）两个 split 都差于 A；D−C 翻转。
- `structure_coherent_graph_learning_exploration_v0`：A/C 对齐差异 0.0007，三 seed 符号翻转；count bag 远好于 alignment 族。
- `word_sentence_port_route_v1`：真实端口无任务优势；组合分支未激活。
- KSVD `zinc_cssd_graph_information_sufficiency_v1`：真实支持×覆盖见证无增量，OOF −0.00248。

**对目标的意义**：不要把“可解释对应”默认当成“预测有用”。可解释性需要单独验证，不能从结构真实性推出。

**未知**：为什么统计 binding 在 ZINC 有正信号、显式见证却没有；可能是读出/容量/任务目标差异，未分离。

**链接**：H-002、H-007。

---

## F-004 非递归模型可以竞争，但“显式结构”不等于“非递归”

**类型**：认识（高可信）

**表述**：PCBA 的 W2/FIXED1、ZINC 的 DCC-L、PCQM 的 W2 都能在部分坐标接近强基线；但它们并非“只靠可解释结构统计”：W2/FIXED1 有学习到的局部内容与全局读出，DCC-L 有 513 维 reader 和全局矩。相反，真正把结构做成稀疏/加性显式项的 R2/LCRC-A/CSCl，往往明显落后。

**最强支持**：
- PCBA：W2 0.265273/0.253616（994,324 参数）；FIXED1 0.2758/0.2570。
- ZINC：DCC-L B-R0 0.075990/0.067319（494,193 参数，4 seed）。
- PCQM：W2 939,079 参数，1M 0.1323 eV。
- `r2_moment_cross_dataset_pilot_v0`：Lipo R2 迁到 ZINC 0.11995、PCBA 0.24472，均低于强参照。

**最强反证/边界**：
- Lipo：R2-SENTENCE 0.5506/0.5644 vs GINE 0.5266/0.5534；LCRC-A 0.7086–0.7267。
- ZINC 0.060 目标未达；PCQM 与 SOTA 仍有距离；PCBA 0.26 vs SOTA ~0.30。
- “非递归”与“可解释结构”是两个维度，不能互相代替。

**对目标的意义**：要区分“性能上可行的非递归骨架”与“解释上可行的结构分解”；目前最强性能骨架仍含不可解释的全局/学习内容。

**未知**：能否在保持 W2/DCC-L 性能的同时，把其局部内容约束成可审计结构函数；尚未实现。

**链接**：H-009、H-016、H-019。

---

## F-005 Valid 增益向 Test 的迁移是例外而非规则

**类型**：事实/认识（高可信）

**表述**：在 PCBA/Lipo 上，多个结构改动在 Valid 上为正，但在 Test 上反转或消失；Test 暴露与 best-Valid 选点放大了这个问题。

**最强支持**：
- `lcrc_pcba_s3_v1`：Valid +0.006216 → Test −0.002983。
- `lcrc_pcba_boc_v1`：Valid +0.0047 → Test +0.000526（低于 no-evidence ceiling）。
- `lcrc_support_joint_transfer_v1`：C1_JOINT Lipo Valid −0.90% → Test +0.04%；C1_ADD 反向。
- `lcrc_pcba_conditional_s2_v1`：gate 在学，但 Valid −0.000964。
- `context_conditioned_structural_computation_v0`：D 两个 split 都更差。

**最强反证/边界**：
- `lcrc_pcba_dynamic_v1`：Valid/Test 同向（+0.0098/+0.0086）。
- `bjoc_performance_mechanism_long_v1`：masked-SSL 在 R3 下仍稳健。
- 存在真实迁移案例，但不能把“Valid 正”当默认。

**对目标的意义**：任何结构解释/模型主张必须以一次性 Test 或独立确认 split 结尾；不能用 Valid 曲线替代。

**未知**：哪些结构效应天然更可迁移；目前没有可用的先验判据。

**链接**：H-018。

---

## F-006 精确加性账目可实现，但买到的是可审计性，不是免费的性能或唯一解释

**类型**：事实 + 认识

**表述**：QUAD、LCRC、CSCL 都能把预测写成显式项并在浮点容差内闭合；但闭合不保证竞争性，也不保证归因唯一。QUAD 有 0.0234 的限制损失；LCRC 的局部解释相对 GINE 无优势；CSCL 的加性模型在局部编辑上弱于 XGB。

**最强支持**：
- QUAD：5e-15 闭合；真实编辑 delta MAE 0.4230 vs MLP 0.4410；尾部不可区分。
- LCRC：逐消息/路径归因 ≤2.2e-6；LOCAL enrichment 0.0318、faithfulness 0.0745。
- CSCL：公式精确；合成 unary 恢复 0.75。

**最强反证/边界**：
- QUAD best 0.5513 vs MLP 0.5279（0.0234 > 0.015）；交叉项主导，球重叠/n/m 污染结构归因。
- `lcrc_explanation_fidelity_alignment_v1`：LOCAL 相对 GINE −0.0004；仅 46.2% 分子外部对齐与预测依赖同为正。
- `understandable_structural_knowledge_v0`：加性局部编辑方向准确率 0.62 vs XGB 0.92。
- `cscl_v0_gpu`：additive 0.4255 差于 opaque 0.4043（约 5%）。
- `discovered_structure_necessity_audit_v0`：精确归因≠结构必要。

**对目标的意义**：可审计性是真实成果，但必须同时报告性能代价与归因非唯一性；不能把“账目闭合”写成“解释成立”。

**未知**：是否存在既竞争又唯一的加性约束；目前没有成功例。

**链接**：H-006、H-011、H-012、H-013。

---

## F-007 任务驱动发现能识别模型依赖，但不能自动转化为重训增益或结构必要性

**类型**：认识（高可信）

**表述**：OOF 任务发现能找到冻结模型强依赖、可跨 split 复现的结构（羧基族），但把这些结构加入重训没有稳定增益；重训后原结构也不再“必要”。

**最强支持**：
- `task_grounded_structure_discovery_v0`：32 类；删除 +0.1417 D0/+0.0538 D1，匹配对照 +0.001；13/32 跨 split 复现。
- `discovered_structure_necessity_audit_v0`：重训恢复 88.2%/105.7%；DISC 特异性 CI 含 0。
- KSVD U0-D：atom 被使用、非坍缩；但 downstream 不占优。

**最强反证/边界**：
- Stage 2 CORE+DISC 0.6361 vs CORE 0.6291（更差）；D1 探索性结果 out-of-protocol。
- 发现依赖冻结模型/候选库/支持门槛；不是化学因果。

**对目标的意义**：“解释模型”与“改进模型”是两项任务；前者可以诊断，后者需要独立干预证据。

**未知**：是否存在一种发现-重训协议能把“模型依赖”转成“泛化增益”；尚未找到。

**链接**：H-004、H-005、H-020。

---

## F-008 去掉递归并不自动带来可解释性：全局读出/混合仍会造成非局部依赖

**类型**：认识（高）

**表述**：可解释性的主要障碍不只是消息传递；一次性模型若含全局读出、全局 embedding 混合或不可约束的局部 MLP，仍会产生非局部依赖，使“局部结构归因”不可识别。

**最强支持**：
- `bjoc_structure_explanation_audit_v1`：Null 分组在一个 junction 扰动下 100% bonds 改变；约 60% c_b norm 全局；global 块近线性冗余 R²=0.938；连通子结构 mask 与随机不可区分。
- `context_conditioned_structural_computation_v0`：规则 skill≈0；重复签名符号不稳。
- `lcrc_pcba_no_mp_sprint_v1`：无 MP 的 attention 权重不稳定，不能作为归因。
- `lcrc_explanation_fidelity_alignment_v1`：LOCAL 相对 GINE 无优势。

**最强反证/边界**：
- 有些模型（QUAD/LCRC）确实能闭合账目，局部解释也通过 enrichment/faithfulness 门。
- 但“通过局部忠实性”不等于“唯一/可复用/化学真”。

**对目标的意义**：可解释性必须与计算图共同设计；只移除递归不够，必须限制全局混合、读出和函数类，并验证可识别性。

**未知**：哪种最小约束能同时保留性能与可识别性；BJOC/CSCl 只给出负边界。

**链接**：H-010、H-012。

---

## F-009 ZINC DCC-L 的主要瓶颈是结构支撑/标签量，而非缺少新结构算子

**类型**：认识（中高，观察性）

**表述**：DCC-L 的误差高度集中在训练支撑不足的分子；4k→8k 标签带来大幅改善；结构算子搜索没有找到 >0.005 的杠杆。外推提示需要 11–12k 标签才能到 0.060，但未实测。

**最强支持**：
- `zinc_dccl_bottleneck_v1`：Full 0.0365 / partial 0.0724 / unseen 0.1414；61.7% 分子承担 81.6% 误差；4k→8k −0.0377。
- `zinc_performance_search_v1`：最佳 0.066267，4-seed 0.067319；目标 0.060 未达。
- `zinc_dccl_frozen_transfer_audit_v1`：Fit8k 比 Fit4k 好 +0.0297。

**最强反证/边界**：
- 10k→12k 未运行；外推不是因果。
- 只 DCC-L 一个模型；架构上限不能排除。
- Test 一次性暴露。

**对目标的意义**：在 ZINC 10k 上继续设计新结构算子不是高杠杆；若追求 0.060，应优先决定是否购买标签/支撑，而不是再换模块名。

**未知**：12k 是否真的达到 0.060；其他模型是否同样受支撑限制。

**链接**：H-017。

---

## F-010 结构函数跨数据集迁移失败；局部函数是任务/数据特定的

**类型**：事实/认识（高）

**表述**：在 Lipo 上有效的 R2 局部函数，迁到 ZINC/PCBA 后严重落后；PCQM 上的响应复用也只是部分、窄覆盖。没有证据支持一个通用的“结构函数字典”。

**最强支持**：
- `r2_moment_cross_dataset_pilot_v0`：ZINC 0.11995 vs DCC-L 0.07599；PCBA 0.24472 vs W2 0.26527。
- `structural_functional_equivalence_v0`：PCQM 部分复用 10.9%，但等价候选仅 0.19%；ZINC 交叉支持为 0。
- `structural_role_sharing_route_8h_v0`：共享不优于 free；Official Valid 落后 R2。

**最强反证/边界**：
- SFEC 的 PAIR_Q 有真实增量；KSVD S+binding 在 ZINC 有单 seed 正信号。
- 迁移不是“全无”，而是“只保留很薄的一层统计接口”。

**对目标的意义**：不要假设一个数据集上发现的结构函数可直接复用；跨数据集必须重新验证接口与读出。

**未知**：哪一层（局部统计、pair 响应、全局矩）最可迁移；目前只有零散坐标。

**链接**：H-003、H-007。

---

## F-011 分布感知读出与结构-属性统计绑定是少数稳定的显式增益

**类型**：认识（中高，部分单 seed）

**表述**：在显式统计路线里，最可靠的增益不是更深的字典，而是 (a) 保留局部环境分布（mean+std，而非只 mean）和 (b) 结构角色×属性的联合统计。它们都指向“读出/统计接口”，而不是“字典优化”。

**最强支持**：
- KSVD MolHIV：仅 mean 0.7936 → mean+std 0.8187；S+mean+std 0.8266 Valid/0.7723 Test；full 12 块 0.8341/0.7779。
- KSVD ZINC：S+direct-marginal 0.4457 → S+binding 0.4134 Test（单 seed）。
- `structural_predictive_bottleneck_audit_v0`：COUNT+GINE 混合 0.616，优于最佳单臂 0.634。
- `tree-statistics-boundary`：WL2 局部身份相对 G0 −0.153。

**最强反证/边界**：
- ZINC binding 单 seed，组合项排序随 split/选择波动。
- MolHIV Test 是重训后的受控终端评估，非盲测；valid 正样本少。
- KSVD 字典重建本身不转化为下游。

**对目标的意义**：如果要继续显式路线，优先研究“如何保留分布/联合统计并保持可解释”，而不是继续调字典/采样器。

**未知**：这些统计增益能否在 PCBA/Lipo 上复现；目前主要是 MolHIV/ZINC。

**链接**：H-002、H-007、H-019。

---

## F-012 容量、词表、截断不是主要瓶颈；局部函数类与读出才是

**类型**：认识（中高）

**表述**：把编码器加宽、词表扩大、截断减少、深度增加，通常不能缩小与强 GNN 的差距；能缩小差距的是可学习的局部非线性函数、真实邻居访问和更好的读出。

**最强支持**：
- `structural_encoder_bottleneck_v0`：L-WIDE 0.6704 比 L-COMMON 0.6296 更差（点估计，CI 跨 0）；半径限制仅 +0.0168；差距指向局部学习函数。
- `structural_unit_content_bottleneck_v0`：free per-type table 恢复 0.109，但仍落后 exact counts/GINE；截断是限制但非主因。
- `structural_predictive_bottleneck_audit_v0`：depth 2→5 +0.0079；COUNT→GINE2 +0.081。
- KSVD `zinc_local_tuple_dictionary_vs_mlp_seed0_v1`：字典 vs 匹配 MLP 无确认优势。
- KSVD `zinc_cssd_basis_reuse_v1`：字典支路塌缩，性能由 bypass 承担。

**最强反证/边界**：
- 扩容/词表在个别坐标有小增益；截断确实有害。
- 这些是已测架构，不是对所有容量干预的普遍否定。

**对目标的意义**：下一轮若继续，应该问“局部函数如何约束成可审计形式”，而不是“再加宽/再加词表”。

**未知**：最小的可审计局部函数类是什么；尚无成功实现。

**链接**：H-001、H-015、H-008。

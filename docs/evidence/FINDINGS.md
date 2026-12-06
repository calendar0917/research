# 核心发现索引

每条发现只回答一个可争辩的命题。`事实` 指在已读产物中可直接核对的结果；`认识` 指跨实验的解释，仍有适用范围；`待讨论解释` 指竞争解释尚未被区分。发现 ID 稳定，供 [`RESEARCH_SYNTHESIS.md`](../RESEARCH_SYNTHESIS.md) 与 [`HYPOTHESES.md`](HYPOTHESES.md) 引用。

---

## F-001 可学习的局部非线性是已测对照中的最大单项效应之一，但来源尚未完全分离

**类型**：认识（中高，范围内）

**表述**：在 Lipo/PCBA/ZINC 的已测坐标里，把全局 count 词袋换成可学习的局部非线性内容、再做一次真实邻居聚合，是最大的单项性能效应之一；把递归层数从 2 加到 5、或把感受野压到 radius-2，收益都小得多。但现有证据没有把输入信息、函数类、访问范围、容量和优化因素完全分离，不能据此断言“性能优势主要来自局部非线性”。

**最强支持**：
- `structural_predictive_bottleneck_audit_v0`：COUNT 0.7232 → GINE2 0.6423（+0.081）；GINE 2→5 层仅 +0.0079，CI 跨 0。
- `structural_encoder_bottleneck_v0`：L-COMMON 0.6296 → L-WIDE 0.6704（点估计更差，CI 跨 0）；GX-EGO2 0.5880 vs GX-FIXED 0.5712（半径限制仅 +0.0168）；GX-EGO2 比 L-WIDE 好 0.0824。
- `direct_structural_computation_recurrence_v0`：FIXED1 只读 h0，Valid 追平 DYNAMIC。
- `shared_structural_computation_generalization_v0`：局部 LN+SiLU 相对线性局部映射的增益为 0.188/0.224（CORE）与 0.160/0.194（ALL）。这支持局部非线性的重要性，但仍是同一实现族内的对照。

**最强反证/边界**：
- `lcrc_pcba_dynamic_v1`：DYNAMIC 相对 W2 Test +0.0086，说明真实 MP 仍有可测增益。
- `lcrc_pcba_structural_gain_sprint_v1`：V（含键 MP）0.258362 高于所有无 MP 臂。
- 这些是 PCBA 40 epoch、Lipo 420 Valid 的坐标，不等于所有图任务；没有同容量、同输入、同读出、同预算的全因子实验。

**对目标的意义**：局部非线性值得作为重点约束对象，但不能用它替代对递归、访问范围、读出和优化的完整解释。

**未知**：局部非线性、输入信息、邻居访问、容量与优化各自的因果份额；目前只有族内消融，没有全因子分离。

**链接**：H-008、H-009、H-019。

---

## F-002 结构分辨率在已测坐标中存在“局部身份”阈值，超过后收益迅速变小

**类型**：认识（中高可信，范围内）

**表述**：把局部模式从全局统计推进到 WL2/局部身份，会带来大而稳的增益；再推进到 WL3、精确高阶交互、更大词表或更多层，在已测坐标中通常只得到小而不稳的增益。

**最强支持**：
- `tree-statistics-boundary`：WL2−G0 Valid −0.1530（3/3 CI 不含 0）；WL3−WL2 仅 −0.0039（CI 跨 0）；count−binary +0.0007 方向不稳。
- `lcrc_pcba_s3_v1`：S3 相对 W2 Valid +0.006216，但这是 3-hop 的弱信号。
- `C4_SUMMARY`（合成）：严格 1-hop 0.84，随机游走 + 共享 KSVD 约 1.0；闭包 motif 需要更大感受野。

**最强反证/边界**：
- `lcrc_pcba_s3_selective_v1`：S3 的 Valid 优势在 Test 反转为 −0.002983。
- `rooted_interaction_cumulant_encoder_pilot_v0`：RICE-CUM 0.5994，仍落后 R2 0.049、GINE 0.073。
- `structural_unit_content_bottleneck_v0`：完整 1431 类型 exact counts 仍只有 0.7322/0.6878。
- `structural_predictive_bottleneck_audit_v0`：更深 GINE 只带来常数偏移。

**对目标的意义**：在已测坐标中继续堆结构分辨率不是高杠杆方向；应优先问“局部函数是否可学、读出是否保留分布”。

**未知**：什么任务需要 3-hop/闭包；C4 合成结论能否迁移到真实分子仍未证明。

**链接**：H-001、H-015。

---

## F-003 已测证据更多支持真实拓扑的邻居访问与局部统计价值，而非显式 pair/ownership 对应

**类型**：认识（中高可信，需分层）

**表述**：真实图结构有价值；在已测分子任务中，证据更多支持“让局部算子看到真实邻居/真实局部环境”，而不是“把谁连谁做成显式 pair、两跳对应、ownership 或端口绑定”。统计联合 P(T,A) 是另一回事，ZINC 单 seed 有正信号。三类“绑定”仍未被同一协议分离。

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

## F-004 非递归模型可以竞争，但“显式结构”不等于“非递归”，也不能把 R2/LCRC-A 一概归为落后

**类型**：认识（高，需按数据集/实现区分）

**表述**：PCBA 的 W2/FIXED1、ZINC 的 DCC-L、PCQM 的 W2 都能在部分坐标接近强基线；但它们并非“只靠可解释结构统计”：W2/FIXED1 有学习到的局部内容与全局读出，DCC-L 有 513 维 reader 和全局矩。R2-SENTENCE 也不是稀疏加性模型：它有非线性局部 S1/S2/R2 编码和自由 MLP 读出（416,177 参数），只是不做递归传播。LCRC-A 的表现同样依赖数据集与实际实现。因此不能把 R2、LCRC-A、CSCl 笼统归入“稀疏/加性、性能落后”的一类。

**最强支持**：
- PCBA：W2 0.265273/0.253616（994,324 参数）；FIXED1 0.2758/0.2570。
- ZINC：DCC-L B-R0 0.075990/0.067319（494,193 参数，4 seed）。
- PCQM：W2 939,079 参数，1M 0.1323 eV。
- `r2_sentence_replication_v1`：R2-SENTENCE 在 Lipo D0 为 0.5506/0.5464，D1 为 0.5644；GINE 为 0.5266/0.5534，差距约 0.011–0.024，仍在同一性能带附近。
- `r2_moment_cross_dataset_pilot_v0`：LCRC-A seed0 在 ZINC 为 0.076582，接近 DCC-L seed0 0.078537；这是不同配方的描述性坐标，不是匹配对照。

**最强反证/边界**：
- Lipo official Valid 上 LCRC-A 为 0.7086–0.7267，明显落后 GINE；PCBA no-MP sprint 的 A 为 0.245279，低于 V 0.258362。可见“LCRC-A 落后”不是跨数据集不变的结论。
- R2 仍落后 GINE 约 0.011–0.024；ZINC 0.060 目标未达；PCQM 与 SOTA 仍有距离；PCBA 0.26 vs SOTA ~0.30（外部口径待核对）。
- “非递归”与“可解释结构”是两个维度，不能互相代替；R2 的性能不能证明其结构分解可解释。

**对目标的意义**：要区分“性能上可行的非递归骨架”与“解释上可行的结构分解”。R2 的性能来自学习到的非线性局部编码与自由读出，不应被当作稀疏加性解释路线的成功证据；LCRC-A 的落后也不能外推到所有显式结构模型。

**未知**：能否在保持 W2/DCC-L/R2 性能的同时，把其局部内容约束成可审计结构函数；尚未实现，也没有同容量、同输入、同读出的全因子对照。

**链接**：H-009、H-011、H-016、H-019。

---

## F-005 多个已测结构增益未能稳定迁移到独立评估集

**类型**：事实/认识（高可信，范围有限）

**表述**：在 PCBA/Lipo 上，多个已测结构改动在 Valid 上为正，但在 Test 上反转或消失；Test 暴露与 best-Valid 选点放大了这个问题。现有证据足以说“这些具体增益没有稳定迁移”，但没有对所有结构轮次做系统频率统计，不能据此宣称“成功迁移只是例外”。

**最强支持**：
- `lcrc_pcba_s3_v1`：Valid +0.006216 → Test −0.002983。
- `lcrc_pcba_boc_v1`：Valid +0.0047 → Test +0.000526（低于 no-evidence ceiling）。
- `lcrc_support_joint_transfer_v1`：C1_JOINT Lipo Valid −0.90% → Test +0.04%；C1_ADD 反向。
- `lcrc_pcba_conditional_s2_v1`：gate 在学，但 Valid −0.000964。
- `context_conditioned_structural_computation_v0`：D 两个 split 都更差。

**最强反证/边界**：
- `lcrc_pcba_dynamic_v1`：Valid/Test 同向（+0.0098/+0.0086）。
- `bjoc_performance_mechanism_long_v1`：masked-SSL 在 R3 下仍稳健。
- 存在真实迁移案例（DYNAMIC、masked-SSL、PCBA sprint），因此不能把“Valid 正”当默认，也不能把“迁移成功”写成统计上的例外率。

**对目标的意义**：任何结构解释/模型主张必须以一次性 Test 或独立确认 split 结尾；不能用 Valid 曲线替代。

**未知**：哪些结构效应天然更可迁移；成功/失败的结构改动在全部轮次中的基准比例；目前没有系统频率统计，也没有可用的先验判据。

**链接**：H-018。

---

## F-006 精确加性账目可实现，但买到的是可审计性，不是免费的性能或唯一解释

**类型**：事实 + 认识

**表述**：QUAD、LCRC、CSCL 都能把预测写成显式项并在浮点容差内闭合；但闭合不保证竞争性，也不保证归因唯一。QUAD 的 best-Dev 差距为 0.0234（高于冻结的 0.015 门槛）；LCRC 的局部解释相对 GINE 无优势；CSCL 的加性模型在局部编辑上弱于 XGB。需要区分“账目闭合”“归因唯一”“化学解释”三种标准。

**最强支持**：
- QUAD：5e-15 闭合；真实编辑 delta MAE 为 QUAD 0.4410、MLP 0.4230（QUAD 差 0.0180）；尾部（epoch 121–240）与 MLP 不可区分。
- LCRC：逐消息/路径归因 ≤2.2e-6；LOCAL enrichment 0.0318、faithfulness 0.0745。
- CSCL：公式精确；合成 unary 恢复 0.75。

**最强反证/边界**：
- QUAD best 0.5513 vs MLP 0.5279（0.0234 > 0.015）；交叉项主导，球重叠/n/m 污染结构归因。但这是单 seed、best-checkpoint 的冻结门槛结果，尾部两臂不可区分，因此不能写成“二阶约束必然造成性能损失”。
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

**表述**：可解释性的障碍不只来自消息传递；一次性模型若含全局读出、全局 embedding 混合或不可约束的局部 MLP，仍会产生非局部依赖，使“局部结构归因”不可识别。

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

## F-009 ZINC DCC-L 的误差与结构支撑度相关，但标签量不是已确定的因果瓶颈

**类型**：认识（观察性；因果判断 `UNDERDETERMINED`）

**表述**：DCC-L 的误差高度集中在训练支撑不足的分子；4k→8k 标签带来大幅改善；结构算子搜索没有找到 >0.005 的杠杆。外推提示需要 11–12k 标签才能到 0.060，但未实测。现有证据只支持“结构支撑度与误差相关”，不能确定主要因果瓶颈是标签数量；也不应把增加标签、标签效率或 12k 外推设为当前研究重点。

**最强支持**：
- `zinc_dccl_bottleneck_v1`：Full 0.0365 / partial 0.0724 / unseen 0.1414；61.7% 分子承担 81.6% 误差；4k→8k −0.0377。
- `zinc_performance_search_v1`：最佳 0.066267，4-seed 0.067319；目标 0.060 未达。
- `zinc_dccl_frozen_transfer_audit_v1`：Fit8k 比 Fit4k 好 +0.0297。

**最强反证/边界**：
- 10k→12k 未运行；外推不是因果；标签量、结构支撑、分子难度和近邻覆盖可能互相混杂。
- 只 DCC-L 一个模型；架构上限不能排除；`zinc_performance_search_v1` 也没有找到 <0.060。
- Test 一次性暴露；没有独立模型复现同一支撑曲线。

**对目标的意义**：把支撑度当作误差诊断和边界条件，而不是已证明的“买标签就能解决”。在当前证据下，增标签/12k 外推不是优先研究路线；若未来要检验，必须先设计能分离标签量、支撑覆盖与分子难度的干预。

**未知**：12k 是否真的达到 0.060；其他模型是否同样受支撑限制；标签量是否是主要因果瓶颈。

**链接**：H-017。

---

## F-010 跨数据集迁移的是计算架构，不是已学习的结构函数；从零训练未达到强参照

**类型**：事实/认识（高，范围明确）

**表述**：`r2_moment_cross_dataset_pilot_v0` 复用同一套显式 R2 局部编码 + 440 维矩状态 + 自由 MLP 读出，但在 ZINC/PCBA 上参数是从头训练的；它迁移的是计算架构，不是 Lipo 上已经学到的结构函数。结果只能说明“该架构从零训练在这两个数据集上低于历史强参照”，不能说明“已学习的结构函数不能跨数据集复用”。真正的冻结函数复用证据另有来源，但覆盖窄、任务特定。

**最强支持**：
- `r2_moment_cross_dataset_pilot_v0`：ZINC Valid MAE 0.11995 vs DCC-L 0.07599；PCBA Valid AP 0.24472 vs W2 0.26527 / FIXED1 0.27585；两数据集均 `BOTH_BELOW_REFERENCE`。
- `structural_functional_equivalence_v0`：PCQM 的部分响应复用为 10.9%，但等价候选仅 0.19%；ZINC 交叉支持为 0。

**最强反证/边界**：
- `structural_role_sharing_route_8h_v0`：共享生成器在 CORE 100% 标签下不优于 free；Official Valid 落后 R2；说明共享函数不是普遍更强。
- R2 架构在 Lipo 上可到 0.5506/0.5464/0.5644，接近 GINE；说明架构本身并非全面失败，跨数据集差距包含输入信息、优化和任务差异。
- SFEC 的 PAIR_Q 有真实增量；KSVD S+binding 在 ZINC 有单 seed 正信号；但这些是接口/统计层面的局部复用，不是“通用结构函数字典”。
- ZINC 的输入只有原子/键类型两类离散属性，信息量少于 OGB 特征；本轮没有做消融来量化这一劣势。

**对目标的意义**：必须区分“架构迁移（参数重训）”与“函数迁移（冻结已学函数）”。前者不能作为后者失败或成功的证据；跨数据集复用必须用冻结函数、独立接口和匹配读出重新验证。

**未知**：哪一层（局部统计、pair 响应、全局矩）最可迁移；在真正冻结函数的条件下，跨数据集能保留多少；目前只有零散坐标。

**链接**：H-003、H-007。

---

## F-011 分布感知读出与结构-属性统计绑定是已测坐标中较稳定的显式增益

**类型**：认识（中高，部分单 seed）

**表述**：在显式统计路线的已测坐标里，较稳定的增益不是更深的字典，而是 (a) 保留局部环境分布（mean+std，而非只 mean）和 (b) 结构角色×属性的联合统计。它们都指向“读出/统计接口”，而不是“字典优化”。这一结论只覆盖 MolHIV/ZINC 等已测坐标，不能外推为所有显式统计路线的一般规律。

**最强支持**：
- KSVD MolHIV：仅 mean 0.7936 → mean+std 0.8187；S+mean+std 0.8266 Valid/0.7723 Test；full 12 块 0.8341/0.7779。
- KSVD ZINC：S+direct-marginal 0.4457 → S+binding 0.4134 Test（单 seed）。
- `structural_predictive_bottleneck_audit_v0`：COUNT+GINE 混合 0.616，优于最佳单臂 0.634。
- `tree-statistics-boundary`：WL2 局部身份相对 G0 −0.153。

**最强反证/边界**：
- ZINC binding 单 seed，组合项排序随 split/选择波动。
- MolHIV Test 是重训后的受控终端评估，非盲测；valid 正样本少。
- KSVD 字典重建本身不转化为下游。

**对目标的意义**：在已测坐标中，若要继续显式路线，优先研究“如何保留分布/联合统计并保持可解释”，而不是继续调字典/采样器；这不是对字典路线的普遍否定。

**未知**：这些统计增益能否在 PCBA/Lipo 上复现；目前主要是 MolHIV/ZINC。

**链接**：H-002、H-007、H-019。

---

## F-012 已测的扩容、词表覆盖与截断方案未缩小关键差距；不能普遍排除这些因素

**类型**：认识（中高，已测范围）

**表述**：把编码器加宽、词表扩大、截断减少、深度增加，在这些已测实现中通常没有缩小与强 GNN 的差距；能缩小差距的是可学习的局部非线性函数、真实邻居访问和更好的读出。但证据只覆盖具体的扩容/词表/截断方案，不能普遍排除容量、词表覆盖或截断作为瓶颈，也没有把它们的交互与读出/优化完全分离。

**最强支持**：
- `structural_encoder_bottleneck_v0`：L-WIDE 0.6704 比 L-COMMON 0.6296 更差（点估计，CI 跨 0）；半径限制仅 +0.0168；差距指向局部学习函数。
- `structural_unit_content_bottleneck_v0`：free per-type table 恢复 0.109，但仍落后 exact counts/GINE；截断有代价，但在该实现中不是已证明的主瓶颈。
- `structural_predictive_bottleneck_audit_v0`：depth 2→5 +0.0079；COUNT→GINE2 +0.081。
- `shared_structural_computation_generalization_v0`：完整角色空间线性 Fit/Dev R² 0.9934/0.9586，而 128 维共享 descriptor 只有 0.4915/0.5013；表示容量确实影响线性响应，但没有稳定转化为下游性能。
- KSVD `zinc_local_tuple_dictionary_vs_mlp_seed0_v1`：字典 vs 匹配 MLP 无确认优势；`zinc_cssd_basis_reuse_v1`：字典支路塌缩，性能由 bypass 承担。

**最强反证/边界**：
- 扩容/词表在个别坐标有小增益；截断确实有害；free per-type table 能恢复 0.109；完整覆盖把线性 Teacher R² 从 0.8206 推到 ≥0.9950（lower bound）。
- 这些是已测架构和已测方案，不是对所有容量干预的普遍否定；也没有完成“同容量、同输入、同读出”的全因子对照。

**对目标的意义**：不应把“再加宽/再加词表”当作默认下一步；若要检验容量或覆盖，必须把它作为有匹配对照的干预，并以独立评估集的下游性能收尾。也不能据此断言局部函数类与读出已经被证明是唯一瓶颈。

**未知**：最小的可审计局部函数类是什么；容量、词表、截断与读出/优化的交互；尚无成功实现。

**链接**：H-001、H-008、H-015。

---

## F-013 真实结构语义在部分条件下具有参数共享与计算复用价值，但尚未形成紧凑、可理解的结构函数体系

**类型**：认识（中高，范围有限）

**表述**：在 Lipo 的已测共享计算实验中，真实结构语义（角色描述子、完整 ALL 角色空间）相比随机共享/数据驱动基有可测优势，并在低标签条件下改善样本效率；但 CORE 100% 标签下不优于自由权重，CORE 的 D1 REAL>NULL 优势消失，64 类型紧凑方案未在 D1 复现，绝对性能仍不竞争。它支持“真实结构语义有复用价值”，不支持“已经得到紧凑、可理解、稳定的结构函数”。

**最强支持**：
- `structural_role_sharing_route_8h_v0`：SLOT-REAL 0.6409 vs SLOT-NULL 0.7347；SHARE-LIN-REAL 0.6261 vs SHARE-LIN-NULL 0.6505、vs XPCA 0.6876；25%/50% 标签效率 +0.0605/+0.0690；ALL D0 REAL 0.5936 vs FREE 0.7074，D1 0.6305 vs 0.6951。
- `shared_structural_computation_generalization_v0`（严格匹配，LOG）：coverage gain 0.0437/0.0265；semantic gain 0.0188/0.0370；seed 1 的 coverage 0.0309/0.0574、semantic 0.0199/0.0554，方向 4/4 为正。
- `structure_preserving_shared_computation_v0`：D0 历史 0.5936 可复现为 0.5893（sparse）或 0.5926（cached）；D1 历史 0.6305 复现为 0.6295；初始化尺度而非共享基解释了约 0.048 的退化。

**最强反证/边界**：
- CORE 100% 标签下 SHARE-LIN-REAL 0.6261 不优于 FREE 0.6137；CORE 的 D1 REAL 0.6164 不优于 NULL 0.6158（差 0.0006）；D0 semantic scaffold CI [−0.0385,+0.0757] 跨 0；CORE 下的负结果不能概括全部共享实验。
- 64 类型任务选择相对 CORE 在 D0 +0.0582，但 D1 +0.0101 低于 0.015 门槛，且 TASK 相对语义 NULL 的增量很小（D0 +0.0027，CI 跨 0；D1 +0.0087）；该轮最佳 full-Train Valid 0.7169（ALL-REAL）落后 0.6850/0.6295。
- ALL/FREE 不是同容量对照；单/双 seed、两个 split 不是初始化分布；共享 descriptor 未优化。

**对目标的意义**：真实结构语义值得作为复用与标签效率的研究对象，但“可复用”目前是统计/计算层面的，不是可读结构函数层面的；不能把 CORE 的负结果或 ALL 的正结果单独当成普遍结论。

**未知**：什么样的紧凑函数形式能同时保留真实语义、跨 split 稳定性和绝对性能；目前没有成功例。

**链接**：H-003、H-021。

---

## F-014 真实结构替换的环境依赖可以被结构级模型部分预测，但尚未形成可理解、可复用的结构功能规律

**类型**：事实 + 认识（PCQM，描述性/部分预测）

**表述**：在 PCQM 官方 Valid 上，冻结 LCRC-W3 能部分预测同一 canonical 替换在不同 exact context 之间的 double difference D；其完整计算可等价写成可累加局部状态 U 与非线性读出 H，编辑记录的状态增量可精确复算。但绝对误差仍约 0.18 eV，严格同 ΔU/Δg 子集支持不足，后续响应监督与坐标学习没有带来进一步增益，因此只支持“环境依赖可部分预测”，不支持“已获得可理解、可复用的结构功能规律”。

**最强支持**：
- `structural_state_action_v0`：59,214 个矩形上 ZERO/PAIR_Q/LOCAL/LCRC 的 MAE 为 0.4827/0.4687/0.4406/0.1798 eV；LCRC 相关 0.926、方向准确率 89.2%；U(G)=Σφ(h)（φ=1,158）与 H 的预测重建最大误差 9.878e-7 eV；29,313 对 ΔU 复算通过率 1.0000。
- `structural_effect_diagnosis_v0`：LCRC 真实替换 MAE 0.111/0.115/0.104（全体/unseen/clean）vs PAIR_Q 0.282/0.203/0.285；delta corr 0.946；支持组符号复现 209/215、316/336。
- `structural_functional_equivalence_followup_v1`：PAIR_Q 相对 PAIR 降低 4.21%，相对 NULL 降低 5.24%；严格遮蔽 LOCAL 相对 SHARED 7.76%（低于 10% 实用门槛）。

**最强反证/边界**：
- 严格相同 ΔU、Δg 的子集只有 38 个矩形/27 个 pair type，低于预设 50 门槛，只能作描述性证据（LCRC macro 0.1343 vs ZERO 0.2168，方向 0.8333）。
- `structural_state_response_learning_v0`：三臂 best 均为 epoch 0；固定终点 Valid MAE 变差 +0.00246/+0.00223/+0.00280；RECT 比 ABS 更差（D macro +0.000719，CI 不含 0）。
- `structural_response_coordinate_screen_v0`：COORD stable 0.46382 vs OFFSET-A 0.44938（−3.21%），未过 15% 门槛；外推 −6.43%；判定 `NO_SUPPORTED_COORDINATE_TRANSFER`。
- 整图模型与查表模型的访问范围不同（整图绝对预测 vs 固定查表/局部片段）；上述差距不能直接归因于某个独立结构机制，也不构成化学因果。

**对目标的意义**：环境依赖是真实且可部分预测的，但“能预测 D”不等于“理解结构功能”。要形成可复用规律，需要把响应从预测数值推进到可检验、可干预、可跨 context 复用的结构函数；目前还没有做到。

**未知**：哪些环境变量/结构关系真正驱动 D；如何把 LCRC 的隐式计算转成可读规则；严格子集需要多大支持才能检验“相同状态增量、不同任务响应”。

**链接**：H-007、H-022。

---

## F-015 真实源位置绑定在同一结构对象内具有跨数据集一致的预测价值，但它不自动让该结构计算成为竞争性载体

**类型**：事实 + 认识（MolLipo D0 + ZINC 官方 10k，单 seed）

**表述**：在两个数据集、两种属性契约与两套优化配方下，把 `CUT-DENSE` 编码中的每条边源状态从“同片段同壳层均值”换回真实源节点状态（BIND vs MEAN，参数张量完全相同），评估误差大幅下降；但同一 BIND 编码只用一个固定切口做完整预测时仍显著落后整图模型。因此“同结构对象内的真实对应有信息”与“该结构计算能承载竞争性预测”是两个独立问题。

**最强支持**：
- [`observable_structural_function_interface_8h_v0`](../../tracks/structural-sufficiency/observable_structural_function_interface_8h_v0/REPORT.md)：MolLipo best Dev RMSE BIND 0.7167 vs MEAN 0.9604（+0.2437，门槛 0.020）；ZINC best Valid MAE 0.2145 vs 0.4381（+0.2236，门槛 0.003）；final/last20 同向。
- 训练后实测非平凡源混合边比例 78.6 %/85.5 %（门槛 30 %），即 MEAN 干预确实生效，而不是名义对照。
- MolLipo 274 个真实 Dev–Dev 编辑：component-equal delta MAE BIND 0.5387 vs MEAN 0.7202，配对组件差 +0.1815（CI [0.0865, 0.2864]，37/60 组件为正）；方向准确率 0.761 vs 0.708。
- 全部 3,306/9,190 个切口通过 `Assemble(C,S,attachment)` 重组核验（节点一分为二、真实边与键属性一一保留、两个 dummy 携带原切键类型）。

**最强反证/边界**：
- 同一载体落后 FULL 1.228×（MolLipo）/1.146×（ZINC），两数据集均未过载体资格线；训练损失差异方向不一致（MolLipo 切臂拟合更差，ZINC 更好），说明差距在函数类而非优化。
- 编辑响应仍劣于 FULL（0.5387 vs 0.3939），幅度比仅 0.486，即绑定改善的是相对排序而非幅度。
- 单 seed、唯一固定切口（一个测量载体，不是最优数据驱动划分）、两个任务；不能外推为“真实对应普遍优于统计混合”。
- MolLipo 首轮因评估期 dropout 未关闭而重跑（ERRATA E6）；ZINC 两轮不是逐位一致：前 6 epoch 一致到 ~1e-8，之后分离，增益 0.2216 vs 0.2236（0.9 %），单臂 best MAE 差 1.3 %–5.4 %，载体比 1.191× vs 1.146×。两轮支持同一判定。

**对目标的意义**：这是把 H-002 的 (a) 类绑定在“同切口 + 同容量 + 同配方”下量化后的正证据，也同时说明可解释结构计算的瓶颈不在绑定信息本身，而在承载它的计算形式。

**未知**：多切口或更强的切口内计算能否把 BIND 的信息转成竞争性载体；该绑定收益来自输入信息量还是函数类。

**链接**：H-002、H-011。

---

## F-016 真实可观测参考响应可以传递环境信息，但作为功能接口仍不能超越两标签条件查表

**类型**：事实 + 认识（PCQM Train-1M 小面板，单 seed，单面板）

**表述**：用真实参考结构替换的标签直接定义环境功能向量 q 后，其他结构的响应可以由 q 的线性组合部分表达，并明显优于随机置换控制；但相对直接条件查表（PAIR_Q）的提升仅 2.5 %，在独立 Check 上符号反转。指定的二阶响应空间更差。因此该接口在当前参考结构与面板规模下不成立。

**最强支持**：
- [`observable_structural_function_interface_8h_v0`](../../tracks/structural-sufficiency/observable_structural_function_interface_8h_v0/REPORT.md)：Monitor macro delta MAE LINEAR 0.2503 vs PAIR_Q 0.2568（+2.54 %/+0.0065 eV）vs NULL 0.2916；方向准确率 0.807 vs 0.708；context-equal 0.1897 vs 0.1960。
- 面板在标签前冻结（1,191 contexts，819/177/195，identity 完全不交，全部 row_id 在 Train-1M allowlist 内），NULL 置换实际覆盖 98.7 % 的 contexts。
- 真实 q 非退化：协方差特征值 0.0458/0.0175，标准差 0.173/0.183 eV。

**最强反证/边界**：
- 未达冻结的 10 % / 0.020 eV 门槛；Check 上 LINEAR 0.2599 反而差于 PAIR_Q 0.2489；per-S 仅在 22/39（Monitor）与 15/39（Check）结构上占优。
- QUADRATIC 0.2914（Monitor）/0.2746（Check）明显更差，没有补偿作用。
- K=3（四个参考）未通过支持门槛（Fit 166 < 512），回退到 K=2；自然“Fit 未见结构”子集为空，自然未见 `(S,q_id)` 组合只有 134 cells / 78 contexts。
- 单 seed、单面板；Check 数据源与历史资产曾在研发中使用，不是全仓从未暴露的盲测。

**对目标的意义**：本轮把 H-022 从“环境依赖可被整图模型部分预测”推进到“环境功能给定后，结构侧的系数是难点”，但没有得到可部署接口；它同时否证了“指定参考结构 + 线性/二阶响应空间”这条具体路线。

**未知**：是否存在其他（未被本轮允许挑选的）结构与响应函数空间能让环境功能接口成立；功能可学习性（B3）与复用（B4）在更充分的支持下是否成立。

**链接**：H-011、H-022。

---

## F-017 严格双位置观测充足，但“同一对编辑跨 exact core 复用”不足；冻结 W3 已表达大部分联合响应

**类型**：事实 + 认识（PCQM Train1M / Official Valid，单 seed，CPU，无训练）

**表述**：按真实单桥切割构造的两位置矩形在 PCQM Train1M 上有 4,933 个（3,425 exact core，19,732 个分子，全部通过三片段重组核验）。这些矩形的双差 `I = y11−y10−y01+y00` 强烈非加性：`mean|I| = 0.229 eV`，约为单次编辑幅度的 0.67，方向反转率约 28–30 %。但同一 `(S0→S1, T0→T1)` 编辑对只在 2 个 edit-pair type 上跨 ≥3 Fit 核心与 ≥2 Check 核心重复（预注册门槛 10 个类型 / 50 个 Check 矩形），因此主分析资格为 `INSUFFICIENT_TWO_SITE_SUPPORT`。零交互、编辑身份查表、LOCAL、REL 与 REL-NULL 在 Check 上的 core-equal MAE 都在 0.223–0.233 eV 之间，没有一个优于零交互；冻结 W3 在 333 个 Official Valid 严格矩形上把 I 预测到 0.133 eV（ZERO 0.274 eV，r = 0.90）。

**最强支持**：
- [`task_grounded_structural_coupling_audit_v0`](../../tracks/structural-sufficiency/task_grounded_structural_coupling_audit_v0/REPORT.md)：4,933 Train / 333 Valid 矩形；`analysis/checks.json` 20/20 通过；`structure_support.json` 给出 2 个重复 edit-pair type。
- 状态重放：`H(U,g)` 重建最大误差 8.43e-7 eV；R1（局部根记录精确可加、全局描述符不可加）198/333，R2 120/333，R0 仅 15 个矩形。

**最强反证/边界**：
- 复用失败是“类型空间过大”的结构性事实，不是采样不足：合格 context 419,290 个，已按 hash 用满 100,000 个上限。
- REL-NULL 置换覆盖率 1.6–5.6 %（`LOW_RELATION_NULL_POWER`），REL 与 NULL 的比较不能作为关系无效的证据。
- R0 只有 15 个矩形（14 核心），低于 30 的描述门槛，只能描述。
- Official Valid 历史上已被研发使用，不是盲测；ZINC 目录 `RESOURCE_BLOCKED`。

**对目标的意义**：不能把“存在非加性”直接翻译成“需要跨结构隐状态传播”。在本轮可审计的集合里，64 % 的矩形在模型输入侧局部记录已经精确可加，非加性来自全局描述符与非线性读出；并且已有冻结模型已经能预测相当一部分联合响应。下一步应优先理解已有有效计算，而不是增加交互模块。

**未知**：更大片段字母表或不同 core 定义下是否出现可复用编辑组合；R2（端口很近、局部记录不可加）是否对应真正需要联合编码的子集。

**链接**：H-007、H-022。

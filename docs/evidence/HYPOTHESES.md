# 假设与反证索引

状态枚举（固定，不新增同义状态）：

- `SUPPORTED_WITHIN_SCOPE`：在注明的数据、划分、容量与评估口径内，证据方向一致且反证可解释。
- `PARTIAL_OR_MIXED`：有真实支持，但边界、任务或对照使结论只能部分成立。
- `NOT_SUPPORTED_IN_TESTED_SCOPE`：在已测范围内，预注册或可复核的对照没有支持该假设；不等于普遍证伪。
- `UNDERDETERMINED`：现有产物不足以区分竞争解释。
- `SUPERSEDED_OR_CORRECTED`：后续证据已改写原表述或原判读。
- `UNTESTED`：没有找到可核查实验。

“最强支持/反证”优先引用已审查到 `REPORT_REVIEWED` 以上的实验；仅 `INDEXED_ONLY` 的轮次不作为核心认识依据。实验 ID 见 [`experiments.jsonl`](experiments.jsonl)，综合判读见 [`FINDINGS.md`](FINDINGS.md)。

---

## H-001 更细或更高阶的结构分辨率改善样本外预测

**表述**：把局部结构从低阶统计推进到更大的子图、精确身份或更高阶交互，应带来可迁移的预测增益。

**历史实现/出处**：WL2/WL3、rooted 3-hop paths（S3）、RICE cumulant、词表截断、KSVD patch、C4 随机游走。

**研究问题**：增益来自“更多结构分辨率”，还是来自局部非线性函数/读出/容量？

**最强支持**：
- `tree-statistics-boundary`：WL2 相对 G0 的 Valid RMSE 平均 −0.1530（3/3 划分、3/3 CI 不含 0），说明局部模式身份本身有大效应。
- `lcrc_pcba_s3_v1`：S3 相对 W2 的 Valid +0.006216，且相对近参数 FFN 对照 +0.007465。
- `C4_SUMMARY`（合成）：严格 1-hop 约 0.84，随机游走 + 共享 KSVD 到约 1.0，说明闭包 motif 需要更大感受野。

**最强反证**：
- `tree-statistics-boundary`：WL3 相对 WL2 仅 −0.0039，CI 跨 0；count 化相对 binary +0.0007 且方向不稳；Morgan 更差 +0.0219。
- `lcrc_pcba_s3_selective_v1`：S3 的 Valid 优势在 Test 反转为 0.250633 vs W2 0.253616。
- `rooted_interaction_cumulant_encoder_pilot_v0`：RICE-CUM 族内大幅优于 RAW，但仍落后 R2 0.049、GINE 0.073。
- `structural_unit_content_bottleneck_v0`：完整 1431 类型的 exact counts 仍只有 0.7322/0.6878，未达竞争线；截断有害但不是唯一瓶颈。
- `structural_predictive_bottleneck_audit_v0`：GINE 2→5 层仅 +0.0079，CI 跨 0。

**适用范围/边界**：Lipo/PCBA/ZINC 与一个合成 C4 任务；不覆盖所有高阶结构或所有读出。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在独立划分/新 seed 上，某个更高阶表示相对“同容量局部非线性 + 同读出”的对照，同时改善 Valid 与 Test，且不是靠 Test 选点。

---

## H-002 真实拓扑绑定/对应关系优于边际或词袋控制

**表述**：保留“哪个结构连到哪个环境/原子”的真实对应，应比只保留边际统计或打乱对应更能泛化。

**历史实现/出处**：DSCR 的 REAL2/BAG2/FIXED1；CSCL 的 real relation grouping；structure-coherent alignment；BJOC ownership；KSVD 的 binding/cross_cov；词-句端口。

**研究问题**：收益来自“真实对应”，还是来自“多了一个可学习通道/容量”？

**最强支持**：
- `direct_structural_computation_recurrence_v0`：FIXED1（只读 h0 + 真实邻居）相对 SELF 的 Valid +0.0065/+0.0055，说明真实邻居访问有信号。
- KSVD `ZINC direct structural full`（单 seed）：`S+binding` Test MAE 0.4134，相对 `S+direct-marginal` 0.4457 改善 0.0323；`S+cross_cov` 也改善 0.0104。
- `C4_SUMMARY`（合成）：真实随机游走感受野对闭包 motif 必要。
- [`observable_structural_function_interface_8h_v0`](../../tracks/structural-sufficiency/observable_structural_function_interface_8h_v0/REPORT.md)：在同一唯一切口、同一参数张量、同一初始化与配方下，BIND 相对 MEAN（源状态替换为同片段同 (dummy, root-distance) 桶均值）在 MolLipo 上 +0.2437 Dev RMSE（0.7167 vs 0.9604）、ZINC 上 +0.2236 Valid MAE（0.2145 vs 0.4381），final/last20 同向，训练后非平凡源混合 78.6%/85.5%；真实编辑 component-equal delta MAE BIND 0.5387 vs MEAN 0.7202（配对差 +0.1815，CI [0.0865, 0.2864]）。这是把 (a) 类绑定在多量化到与统计混合同容量后的正证据。

**最强反证**：
- DSCR：REAL2−FIXED1 Valid −0.0067；REAL2−BAG2 ±3e-4；两跳真实对应没有超过去绑定多重集。
- `context_conditioned_structural_computation_v0`：D（真实关系分组 + gate）在两个 Lipo split 都差于 A；D−C 符号翻转。
- `structure_coherent_graph_learning_exploration_v0`：A/C 对齐差异仅 0.0007 且三 seed 符号翻转；count bag 0.7450 远好于 alignment 族 0.893–0.986。
- `word_sentence_port_route_v1`：真实端口没有任务优势；`structural_word_functions_s0_v1` 的组合分支从未激活。
- KSVD `zinc_cssd_graph_information_sufficiency_v1`：真实“支持×覆盖”见证相对 shuffled 无分离，OOF 甚至更差 −0.00248。
- `observable_structural_function_interface_8h_v0`：绑定信号没有转化为可竞争载体——同一 BIND 编码在单一唯一切口上做完整预测时落后整图 FULL 1.228×（MolLipo）/1.146×（ZINC），说明“同结构对象内的源绑定有信息”与“该结构计算能承载竞争性预测”是两个问题。

**适用范围/边界**：必须区分三种“绑定”：(a) 真实邻居访问（有支持）；(b) 统计联合分布 P(T,A)（ZINC 单 seed 有支持）；(c) 显式 pair/ownership/两跳对应（在 PCBA/Lipo 上没有稳健支持）。当前证据不支持把三者混为“binding 有用/无用”。2026-12 的 OSFI 轮把 (a) 类绑定在同切口同容量下在一个 MolLipo 与一个 ZINC split 上确认为正，但仍限制在单 seed、单一固定切口与两个任务上。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：预注册一个三臂对照，把 (a)(b)(c) 与容量/读出分离，并在至少两个独立 split 上同向。

---

## H-003 共享/可复用结构函数改善样本效率或泛化

**表述**：跨分子共享结构函数（字典、角色、响应表、程序）能用更少标签获得更好泛化。

**历史实现/出处**：KSVD 共享字典；role sharing；shared structural computation；SFEC 响应复用；C4 共享 KSVD。`r2_moment_cross_dataset_pilot_v0` 是从零重训的**架构迁移**，不是冻结已学函数的迁移，不能作为本条的直接证据。

**最强支持**：
- `structural_role_sharing_route_8h_v0`：25%/50% 标签效率 +0.0605/+0.0690；SLOT-REAL 0.6409 vs NULL 0.7347；SHARE-LIN-REAL 0.6261 vs SHARE-LIN-NULL 0.6505、vs XPCA 0.6876。
- `shared_structural_computation_generalization_v0`：ALL-REAL 相对 CORE-REAL 的 coverage gain 0.0437/0.0265，相对 TAIL-NULL 的 semantic gain 0.0188/0.0370；seed 1 的 coverage 0.0309/0.0574、semantic 0.0199/0.0554，方向 4/4 为正；ALL D0 0.5936 vs FREE 0.7074，D1 0.6305 vs 0.6951。
- `structural_functional_equivalence_v0`：PCQM PAIR 0.23657 vs ZERO 0.26554（10.9%），sign 64.7%；v1 的 PAIR_Q 再降 4.21%。
- KSVD `C4_SUMMARY`：共享 KSVD + 随机游走在合成 C4 上约 1.0；U0-D 重建误差 −34.55%，5/5。
- KSVD `zinc_local_tuple_dictionary_vs_mlp_seed0_v1`：真实局部 tuple 接口本身承重；字典与匹配 MLP 至少同量级。

**最强反证**：
- `structural_role_sharing_route_8h_v0`：CORE 100% 标签下 SHARE-LIN-REAL 0.6261 不优于 free 0.6137；Official Valid 0.6850 仍落后 R2 0.0459；ALL/FREE 不是同容量对照。
- `shared_structural_computation_generalization_v0`：D0 semantic scaffold CI 跨 0；CORE 的 D1 REAL 0.6164 不优于 NULL 0.6158（差 0.0006）；64 类型任务选择 D1 +0.0101 低于 0.015 门槛，TASK 相对语义 NULL 的增量很小（D0 +0.0027，CI 跨 0；D1 +0.0087）；该轮最佳 full-Train Valid 0.7169（ALL-REAL）不竞争。
- KSVD `zinc_cssd_basis_reuse_v1`：性能可维持（R=0.9946），但字典支路塌缩，预测由旁路承担；不能据此支持“稀疏基底可复用”。
- KSVD `zinc_cssd_graph_information_sufficiency_v1`：真实绑定见证无增量。
- `lcrc_support_joint_transfer_v1` / `zinc_cssd_performance_triage_v1`：联合/字典通道的增益不迁移或集中在少数行。
- **不要**把 `r2_moment_cross_dataset_pilot_v0` 的 ZINC 0.11995/PCBA 0.24472 当作“已学结构函数跨数据集迁移失败”：该轮的参数是从头训练的。

**适用范围/边界**：复用作为“表示/压缩”成立；作为“稳定下游增益”只在 Lipo 的低标签/CORE-ALL 对照、PCQM 的局部响应、合成 C4 等少数任务上成立。ALL 的正结果不能覆盖 CORE 的负结果，反之亦然。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在独立 fold/seed 上，冻结共享函数相对同容量 free 函数有稳定增益，且增益不依赖单一 readout 或 Test 选点；若要检验跨数据集，必须冻结函数而不是重训架构。

---

## H-004 任务驱动的结构发现能识别模型实际使用的结构

**表述**：用任务 OOF 误差筛选结构类型，能找到模型预测真正依赖、且可跨 split 复现的结构。

**历史实现/出处**：`task_grounded_structure_discovery_v0`；`discovered_structure_necessity_audit_v0`；KSVD atom usage。

**最强支持**：
- 32 个发现类型被冻结模型强使用：删除使 Dev RMSE +0.1417 D0 / +0.0538 D1，匹配对照仅 +0.001。
- D0/D1 独立选出 13/32 相同 key；羧基族是主要承载结构。
- KSVD U0-D：12 个 atom 非坍缩、跨 replicate matched cosine 0.862，说明“被发现且被使用”。

**最强反证**：
- `discovered_structure_necessity_audit_v0`：重训恢复 88.2%/105.7% 的冻结删除损失，DISC 特异性 CI 含 0；D1 方向反转。
- 发现依赖冻结模型、候选库、支持门槛与 K；不是化学因果。
- KSVD `zinc_cssd_basis_reuse_v1`：atom 被使用不等于下游需要它。

**适用范围/边界**：Lipo D0/D1 与 KSVD 合成/真实 patch；只支持“模型依赖”，不支持“结构必要”或“化学机制”。

**状态**：`SUPPORTED_WITHIN_SCOPE`

**重新讨论条件**：若把“发现”改为可重训、可独立验证的必要性，需要新的干预协议与独立 split。

---

## H-005 把发现的重要结构加入显式特征能训练出更强模型

**表述**：将任务发现的结构作为显式特征/先验加入重训，应比只用通用结构特征更好。

**历史实现/出处**：`task_grounded_structure_discovery_v0` Stage 2；`discovered_structure_necessity_audit_v0`；KSVD 字典增强。

**最强支持**：
- 冻结模型删除显示这些结构被使用（见 H-004）。
- CORE+DISC 的 Train/Valid 方向在 D0 上并非全面崩坏，但未形成增益。

**最强反证**：
- Stage 2：CORE+DISC 0.6361 vs CORE 0.6291（更差）；D1 的探索性 +0.0193/+0.0221 CI 含 0，且是 out-of-protocol。
- DSNA：重训后 DISC 不再必要，特异性不成立。
- KSVD：字典重建改善不转化为下游分类/回归。

**适用范围/边界**：Lipo D0/D1；固定字典与读出；未覆盖端到端联合训练。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：在独立 split 上，显式加入结构相对支持匹配/容量匹配对照同时改善 Valid 与 Test，且重训后仍能复现冻结消融方向。

---

## H-006 加性结构贡献分解能兼顾竞争力与忠实归因

**表述**：把预测写成结构项之和，可以同时保持竞争性预测和可审计的局部贡献。

**历史实现/出处**：QUAD 二阶响应；LCRC additive readout；CSCL alpha+delta+gamma；KSVD 统计加性模型。

**最强支持**：
- `quadratic_structural_response_pilot_v0`：QUAD 账目闭合 5e-15；真实编辑 delta MAE 为 QUAD 0.4410、MLP 0.4230（QUAD 差 0.0180）；尾部（epoch 121–240）与 MLP 不可区分。
- `context_conditioned_structural_computation_v0`：逐消息/路径归因闭合 ≤2.2e-6。
- `cscl_v0_gpu`：加性/关系分解公式可精确实现；合成 unary 恢复 0.75。

**最强反证**：
- QUAD best 0.5513 vs MLP 0.5279，差 0.0234 > 0.015 冻结门槛；二阶形式几乎全靠交叉项，且 n/m、R2 球重叠污染结构归因。但这是单 seed、best-checkpoint 的门槛结果，尾部两臂不可区分，不能据此断言二阶约束必然造成性能损失。
- `lcrc_explanation_fidelity_alignment_v1`：LOCAL 通过 enrichment/faithfulness 门，但相对 GINE 无优势（−0.0004）；仅 46.2% 分子外部对齐与预测依赖同时为正。
- `understandable_structural_knowledge_v0`：加性模型局部编辑方向准确率 0.62 vs XGB 0.92。
- `cscl_v0_gpu`：additive 0.4255 仍差于 opaque 0.4043（约 5%）；关系项没有帮助。
- DSN A：精确归因不等于结构必要。

**适用范围/边界**：可审计性成立；竞争性与唯一性不成立。不同任务的“加性”含义不同（预测账目 vs 结构因果）。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在匹配容量/读出下，加性模型相对自由模型在预注册容忍带内，且在独立 split 上保持归因稳定性。

---

## H-007 上下文条件的结构×环境交互改善预测

**表述**：结构贡献依赖环境；显式条件化（gate、pair、q）应优于边际/加性。

**历史实现/出处**：CSCL D/B；KSVD binding/cross_cov；SFEC q/LOCAL；RICE-CC；BJOC Junction。

**最强支持**：
- KSVD ZINC 单 seed：S+binding Test 0.4134 vs S+direct-marginal 0.4457。
- `structural_functional_equivalence_followup_v1`：PAIR_Q 0.25112 vs PAIR 0.26215（−4.21%），vs NULL −5.24%。
- `structural_state_action_v0`：冻结 LCRC 对 59,214 个矩形的环境差异 D 的 MAE 为 0.1798 eV（ZERO/PAIR_Q/LOCAL 为 0.4827/0.4687/0.4406），corr 0.926、方向 89.2%。这支持“环境交互存在且可被整图计算部分预测”，但不是显式条件化的增益。
- `context_conditioned_structural_computation_v0`：真实关系分组确实改变预测，trace 可闭合。

**最强反证**：
- CSCL D 相对 A 更差（Lipo Valid +0.0123, Test +0.0134）；B 第二次读取更差。
- `rice_chemistry_conditioned_coupling_pilot_v0`：Delta −0.000423，NO_GAIN。
- `context_conditioned_structural_computation_v0`：D−C 符号翻转；Q_i 置零反而更好；解释树 skill≈0。
- `structural_state_response_learning_v0`：显式 PAIR/RECT 响应监督三臂 best 均为 epoch 0，固定终点反而更差；RECT 比 ABS 更差（D macro +0.000719，CI 不含 0）。
- `structural_response_coordinate_screen_v0`：two-label affine COORD 未过 15% 门槛（−3.21%），判定 `NO_SUPPORTED_COORDINATE_TRANSFER`。
- BJOC `J_MOMENTS_NO_CLEAR_GAIN` / `COUNT_CONDITIONING_NO_CLEAR_GAIN`：点估计有 −0.015，但 CI 跨 0，尾部更差。
- PCBA DSCR BAG2/REAL2 无绑定价值。

**适用范围/边界**：环境交互作为“可检测、可部分预测的统计现象”成立；显式条件化作为“稳定预测增益”仍只在单 seed/单任务上成立。LCRC 的整图访问与查表/局部片段不同，不能把 D 的预测优势直接归因于某个独立条件机制。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在 ≥2 个独立 split/seed 上，条件化相对边际/加性对照同向改善，且不是由容量或 Test 选点解释。

---

## H-008 递归隐状态传播是竞争性预测的必要条件

**表述**：没有迭代消息传递，就不可能达到强 GNN 的预测水平。

**历史实现/出处**：GINE/GX；LCRC DYNAMIC；DCC-L；W2/FIXED1；depth 消融。

**最强支持**：
- `lcrc_pcba_dynamic_v1`：DYNAMIC 相对 W2 Test +0.0086，Valid +0.0098；机制消融显示 MP 分支被使用。
- `lcrc_pcba_structural_gain_sprint_v1`：V（含键 MP）0.258362 高于所有无 MP 臂。
- `structural_predictive_bottleneck_audit_v0`：GINE2 相对 COUNT +0.081，局部聚合本身重要。

**最强反证**：
- `direct_structural_computation_recurrence_v0`：FIXED1 只读 h0，Valid 追平 DYNAMIC（Δ +0.0008/+0.0001）；Test 符号冲突使“DYNAMIC 优势”也不稳。
- `lcrc_pcba_no_mp_sprint_v1`：G 0.248040、A 0.245279，虽低于 V，但已接近；无 MP 不是崩溃。
- `zinc_performance_search_v1` / `zinc_dccl_bottleneck_v1`：DCC-L 无递归 MP，ZINC Test 0.067319，接近 0.060 目标。
- `structural_encoder_bottleneck_v0`：GX-EGO2 限制到 radius-2 只损失 0.0168，深度不是主约束。
- SPBA：2→5 层仅 +0.0079，CI 跨 0。

**适用范围/边界**：PCBA/Lipo/ZINC/PCQM；不覆盖所有图任务。“必要”被反驳；“递归在部分任务有增益”仍成立。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：在匹配容量/感受野/读出下，递归相对非递归在多个独立 split 上稳定胜出，且增益不能由访问范围解释。

---

## H-009 一次性显式结构计算可在匹配容量下匹配递归传播

**表述**：把结构计算做成一次前向的显式局部/全局算子，可以在同容量下达到递归 GNN 的预测。

**历史实现/出处**：FIXED1、DCC-L、W2、LCRC-A、PCQM W2、KSVD 统计模型。

**最强支持**：
- DSCR：FIXED1≈DYNAMIC Valid（+0.0008/+0.0001）。
- `zinc_performance_search_v1`：B-R0 Test 0.067319，4 seed 稳定；A P3Null 0.070879。
- `lcrc_pcqm4mv2_transfer_pilot_v1`：W2 1M 0.1323 eV。
- `lcrc_pcba_structural_gain_sprint_v1`：V 0.258362 过 0.250 门。

**最强反证**：
- DSCR Test 方向冲突；FIXED1 s1 Test 0.2603 vs DYNAMIC 0.2538，s0 反向。
- ZINC 目标 0.060 未达；PCQM 与 SOTA 差距大。
- Lipo 上 R2-SENTENCE 为 0.5506/0.5464/0.5644 vs GINE 0.5266/0.5534，落后约 0.011–0.024；LCRC-A 为 0.7086–0.7267，才属于明显落后。两者不是同一实现，不能合并成“显式模型都落后”。
- `r2_moment_cross_dataset_pilot_v0`：两数据集从零重训均低于历史强参照；这是架构迁移结果，不是冻结函数迁移。

**适用范围/边界**：PCBA/PCQM/ZINC 的部分坐标；不是普遍等价，也没有完成“同容量、同输入、同读出”的全因子对照。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在同一 benchmark 上完成容量/输入/读出匹配，非递归臂在 Test 上稳定不劣于递归臂。

---

## H-010 全局注意力/全局混合能提供有效的结构选择

**表述**：让模型全局选择结构/节点，可同时提升预测并给出可解释的选择。

**历史实现/出处**：PCBA A1 task attention；no-MP A/G；DCC-L global reader；BJOC global bypass；LCRC rho。

**最强支持**：
- `lcrc_pcba_dynamic_v1`：全局/邻居混合分支被使用，zeroing 使 Valid 降到 0.1149。
- `zinc_performance_search_v1`：DCC-L 的 513 维 reader 含 global/局部矩，性能接近目标。
- `structure_coherent_graph_learning_exploration_v0`：count/global 统计是强基线。

**最强反证**：
- `lcrc_pcba_no_mp_sprint_v1`：A 0.245279 < V 0.258362；attention 权重不稳定，不能作为归因。
- `lcrc_pcba_explicit_performance_sprint_v1`：A1 task attention 0.258348（−0.0076），无候选。
- `bjoc_structure_explanation_audit_v1`：global 块近线性冗余 R²=0.938；单 junction 扰动改变 100% bonds；连通 mask 与随机不可区分 → 全局混合破坏局部可识别性。
- `context_conditioned_structural_computation_v0`：gate/规则解释 skill≈0。

**适用范围/边界**：全局混合可提升预测（性能意义），但不等于可解释的结构选择（机制意义）。本假设指后者。

**状态**：`PARTIAL_OR_MIXED`（性能面部分支持，解释面不支持）

**重新讨论条件**：注意力/选择权重在独立 split/seed 上稳定，且与干预后的结构依赖一致；否则只能作为性能组件。

---

## H-011 低维/低阶结构响应足以完成竞争性预测与解释

**表述**：少量低阶响应/矩/加性项足以同时预测和解释。

**历史实现/出处**：QUAD 440 维；R2 矩；RICE；LCRC additive；KSVD 统计读出。

**最强支持**：
- QUAD 尾部与 MLP 不可区分；账目精确。
- R2-SENTENCE 0.5506/0.5464/0.5644，接近 GINE。
- `rooted_interaction_cumulant_encoder_pilot_v0`：RICE-CUM 0.5994，族内大幅优于 RAW。
- KSVD MolHIV mean+std 0.8187，S+mean+std 0.8266 Valid/0.7723 Test。

**最强反证**：
- QUAD best 0.5513 vs MLP 0.5279，预注册限制损失成立。
- R2 落后 GINE 0.011–0.024；RICE 落后 GINE 0.073。
- `structural_unit_content_bottleneck_v0`：共享低维内容 0.8827，远差于 exact counts 0.7322。
- `structural_encoder_bottleneck_v0`：局部学习函数是主要差距，低维/低阶不是免费替代。
- [`observable_structural_function_interface_8h_v0`](../../tracks/structural-sufficiency/observable_structural_function_interface_8h_v0/REPORT.md)：把“低阶响应”从隐藏状态移到**真实可观测结构替换响应**后再检验：真实参考响应 q（K=2）的线性组合相对直接条件查表 PAIR_Q 仅 +2.54%（macro 0.2503 vs 0.2568）/ +0.0065 eV，低于预注册 10%/0.020 eV 门槛；二阶响应更差（0.2914）。但该线性空间仍优于组内置换 NULL（0.2916）且方向准确率 0.807 vs 0.708，说明低阶真实响应不是零信息，而是不足以超越两标签查表。

**适用范围/边界**：Lipo/ZINC/MolHIV；不同“低维”定义不可混比。OSFI 轮把“低阶”具体化为 K=2 真实可观测响应，结论仍是不足以支撑竞争性功能接口（单 seed、单面板、Check 上符号反转）。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：在匹配读出下，低维/低阶模型在独立 Test 上进入强参照容忍带，且解释稳定性通过。

---

## H-012 精确计算分解能给出唯一、局部的结构/化学解释

**表述**：只要账目精确闭合，就能把预测唯一地归因到局部结构，并作为化学解释。

**历史实现/出处**：QUAD record accounting；LCRC trace；CSCL alpha/delta/gamma；DSNA。

**最强支持**：
- QUAD 5e-15；LCRC 2.2e-6；CSCl 公式精确。
- `lcrc_explanation_fidelity_alignment_v1`：LOCAL enrichment 0.0318、faithfulness advantage 0.0745。
- `understandable_structural_knowledge_v0`：单结构函数可读，家族内约定可复现。

**最强反证**：
- QUAD 的交叉项/球重叠/n/m 使结构归因不唯一；同一预测可有不同分解。
- `bjoc_structure_explanation_audit_v1`：Null 分组非局部；全局拓扑冗余；连通子结构不可识别。
- `context_conditioned_structural_computation_v0`：规则 skill≈0，重复签名符号不稳。
- `cscl_v0_gpu`：soup 归因 seed corr 0.73；opaque 更好。
- `discovered_structure_necessity_audit_v0`：冻结归因≠重训必要。
- `lcrc_explanation_fidelity_alignment_v1`：仅 46.2% 分子外部对齐与预测依赖同为正；无 LCRC 特有优势。

**适用范围/边界**：模型内部账目 vs 化学因果必须分开；当前证据只支持前者在部分模型中成立。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：定义可检验的“唯一性”标准，并在独立分子/干预上证明分解稳定且与外部知识一致。

---

## H-013 数值精确的加性/账目闭合可以实现

**表述**：预测可以写成显式项之和，且在浮点容差内逐分子闭合。

**历史实现/出处**：QUAD、LCRC、CSCL、SFEC。

**最强支持**：
- QUAD float64 闭合 5e-15；LCRC 2.2e-6；CSCL 公式；SFEC 精确图切割。
- KSVD 统计模型的加性账目。

**最强反证**：没有数值反例；反证主要在“闭合≠唯一/有用”（H-012/H-006）。

**适用范围/边界**：实现级事实，跨模型/任务成立；不自动推出解释有效性。

**状态**：`SUPPORTED_WITHIN_SCOPE`

**重新讨论条件**：若出现闭合误差超过预注册容差，或闭合依赖测试时信息，则重新评估。

---

## H-014 精确结构身份/规范化表示具有独立预测价值

**表述**：canonical 结构身份/精确 key 本身能提供超出统计特征的预测信息。

**历史实现/出处**：canonical pair orientation；SFD；DCC-L exact identity；KSVD canonical；S3 exact VF2。

**最强支持**：
- `structural_functional_equivalence_followup_v1`：canonical 修正不改变 P1/P3 聚合 MAE，但修正了符号/配对口径。
- `zinc_cssd_graph_information_sufficiency_v1`：精确支持/覆盖可见证可构造，机制门通过。
- DCC-L/PCQM 的精确图切割/身份接口。

**最强反证**：
- `structural_function_differentiation_v0`：SFD 最好 +0.001941 < 0.004 门，对照未跑。
- `structural_functional_equivalence_v0`：精确等价候选覆盖极窄（tau .10 仅 3 个/0.19%）。
- `structural_predictive_bottleneck_audit_v0`：exact recursive keys 在 D_check 大量未见，且无稳定增益。
- KSVD U0-R：canonical identity 正确但局部几何失败；KSVD downstream 不占优。
- `zinc_cssd_graph_information_sufficiency_v1`：精确见证无增量。

**适用范围/边界**：canonicalization 对可复现/可对齐很重要；独立预测价值未被证明。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：在控制统计特征/容量后，精确身份在独立 Test 上有稳定增量。

---

## H-015 结构词表覆盖/截断是主要性能瓶颈

**表述**：性能主要受限于结构类型不够全/词表被截断；扩大词表应显著提升。

**历史实现/出处**：SUCB；SPBA exact keys；TSB WL3；KSVD atom/K；word vocabulary。

**最强支持**：
- `structural_unit_content_bottleneck_v0`：截断有显著代价；free per-type table 相对 shared content 恢复 0.109。
- SPBA：exact recursive keys 在 D_check 大量未见，覆盖确实是问题。
- KSVD：K/T 改变重建。

**最强反证**：
- 完整 1431 类型 exact counts 仍只有 0.7322/0.6878；仍落后 GINE。
- SPBA：即使有覆盖，精确递归身份也没有稳定增益；COUNT+GINE 互补。
- TSB：WL3 相对 WL2 仅 −0.0039；更大词表/更高阶无稳定收益。
- KSVD：重建误差下降不转化为下游；字典 vs MLP 无确认优势。
- `structural_encoder_bottleneck_v0`：容量补齐不缩小差距。

**适用范围/边界**：Lipo/ZINC/合成；在这些已测实现中，截断有代价，但不是已证明的主瓶颈。该结论不普遍排除词表覆盖/容量作为其他实现或交互条件下的瓶颈。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：在固定函数类/读出下，扩大覆盖相对同容量对照在独立 Test 上稳定胜出。

---

## H-016 显式非递归局部统计模型可在部分分子基准上有竞争力

**表述**：不用 GNN/递归 MP，仅显式局部统计 + 非线性读出，也能在部分 benchmark 上接近强基线。

**历史实现/出处**：W2/FIXED1、DCC-L、LCRC-A、KSVD S/binding、PCQM W2。

**最强支持**：
- PCBA：W2 0.265273/0.253616；FIXED1 0.2758/0.2570；DYNAMIC 0.2751/0.2622。
- ZINC：DCC-L B-R0 0.075990/0.067319（4 seed）。
- PCQM：W2 939,079 参数，1M 0.1323 eV。
- MolHIV：S 205 维 XGB 0.7817；S+mean+std 0.8266 Valid/0.7723 Test；full 12 块 0.8341/0.7779。
- KSVD ZINC：S+binding Test 0.4134（相对 S+direct-marginal 0.4457）。

**最强反证**：
- Lipo：R2-SENTENCE 0.5506/0.5464（D0）、0.5644（D1） vs GINE 0.5266/0.5534；LCRC-A 0.7086–0.7267。
- ZINC 0.060 目标未达；PCQM 与 SOTA 差距大；PCBA 0.26 vs SOTA ~0.30。
- “显式”模型往往仍有学习到的局部非线性/全局读出，不能归功于“结构统计”。

**适用范围/边界**：部分 benchmark/坐标；不是普遍竞争力，也不是严格 SOTA。

**状态**：`SUPPORTED_WITHIN_SCOPE`

**重新讨论条件**：在统一协议下与 GNN 同容量/同输入/同读出比较；若差距稳定消失，则降级。

---

## H-017 标签数量/结构支撑与 DCC-L 在 ZINC 10k 的误差相关，但因果关系未确定

**表述**：DCC-L 的 ZINC 误差与训练标签/结构支撑不足相关；增加标签可能改善误差，但现有证据不能确定标签数量是主要因果瓶颈，也不能排除架构上限或其他混杂。

**历史实现/出处**：`zinc_dccl_bottleneck_v1`；`zinc_performance_search_v1`；`zinc_dccl_frozen_transfer_audit_v1`。

**最强支持**：
- Full support 0.0365 vs partial 0.0724 vs unseen 0.1414。
- 61.7% 分子承担 81.6% 误差；82 个未见占比 >10% 的分子 MAE 0.236。
- Fit4k→8k −0.0377；标签量斜率外推 11.2–12.1k 才能 <0.060，但未实测。

**最强反证**：
- 10k→12k 未实际运行；外推不是因果；标签量、结构支撑、分子难度与近邻覆盖互相混杂。
- 架构搜索也没有找到 <0.060，不能排除架构上限。
- 只 DCC-L 一个模型；没有独立模型复现同一支撑曲线。

**适用范围/边界**：ZINC 10k、DCC-L、官方协议；观察性强，干预未完成。该结果只作为误差诊断和边界条件，不构成“买标签/外推 12k 是当前重点”的依据。

**状态**：`UNDERDETERMINED`

**重新讨论条件**：实际 12k/更多标签实验，且能分离标签量、支撑覆盖与分子难度；或独立模型复现同样支撑曲线并排除架构上限。

---

## H-018 Validation 上观察到的结构增益能迁移到 Test

**表述**：Valid 上有效的结构改动，在 Test 上也会有效。

**历史实现/出处**：S3、S3-SP、BOC、joint table、conditional S2、CSCL D、KSVD。

**最强支持**：
- `lcrc_pcba_dynamic_v1`：Valid 与 Test 同向（+0.0098/+0.0086）。
- `bjoc_performance_mechanism_long_v1`：masked-SSL 在 R3 下仍稳健（−0.014…−0.020）。
- PCBA structural gain sprint：两 seed 过 0.250 门。

**最强反证**：
- `lcrc_pcba_s3_v1`：Valid +0.006216 → Test −0.002983（S3-SP 报）。
- `lcrc_pcba_boc_v1`：Valid +0.0047 → Test +0.000526，低于 no-evidence ceiling。
- `lcrc_support_joint_transfer_v1`：Lipo C1_JOINT Valid −0.90% → Test +0.04%；C1_ADD 反向。
- `lcrc_pcba_conditional_s2_v1`：gate 在学但 Valid −0.000964。
- `context_conditioned_structural_computation_v0`：D 在两个 split 都更差；D−C 翻转。
- `zinc_dccl_bottleneck_v1`：Valid/Test 支撑分层差异大。

**适用范围/边界**：PCBA/Lipo/ZINC；Test 暴露/选点会放大问题。现有证据足以说明“多个具体增益没有稳定迁移”，但没有对全部结构轮次做系统频率统计，因此不能把成功迁移称为统计上的“例外”。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`（作为一般规则；存在例外）

**重新讨论条件**：预注册 Test 一次性评估，且 Valid 选点与 Test 同向；不能事后挑点。

---

## H-019 全局子结构词袋足以竞争，局部学习聚合增量有限

**表述**：全局 count/WL 词袋已经足够，局部 GNN 聚合只带来有限增量。

**历史实现/出处**：COUNT vs GINE；TSB；KSVD S；SPBA。

**最强支持**：
- TSB：WL2 相对 G0 大降 0.153；WL2 Test 0.6637。
- SPBA：COUNT 0.7232，已是有信息的强基线；COUNT+GINE 混合 0.616。
- KSVD MolHIV：205 维 S 0.7817；S+mean+std 0.8266。

**最强反证**：
- SPBA：GINE2 0.6423 相对 COUNT +0.081；局部聚合是最大单项效应。
- COUNT 单独远落后 GINE/强参照；混合最好。
- Lipo GINE 0.5266 vs R2 0.5506；COUNT 0.7450。
- TSB 仍是表格模型，未与 GNN 同协议。

**适用范围/边界**：Lipo/MolHIV/ZINC 的特定坐标；词袋是强基线但不是竞争上限。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：同协议、同容量下，词袋相对局部学习聚合在 Test 上不劣。

---

## H-020 结构解释能实际指导模型改进或发现新机制

**表述**： faithful 的结构解释能指出该改哪里，从而提升模型或发现新化学机制。

**历史实现/出处**：LCRC explanation；DSNA；BJOC audit；task-grounded discovery；SPBA。

**最强支持**：
- SPBA 通过机制审计定位“局部计算/晚读出”，并关闭了 depth/higher-order 路线，具有诊断价值。
- DSNA 纠正了“冻结消融=结构必要”的误读。
- BJOC audit 显示全局混合限制局部归因，改变了对架构的判断。
- task-grounded discovery 找到模型依赖的羧基族。

**最强反证**：
- 没有一次解释驱动的模型改进在独立 Test 上成立。
- Stage 2 重训失败；DSNA 必要性不成立。
- `lcrc_explanation_fidelity_alignment_v1`：无 LCRC 特有优势；46.2% 对齐。
- `understandable_structural_knowledge_v0`：加性解释局部编辑方向准确率 0.62。
- 没有发现新化学机制；只发现模型依赖。

**适用范围/边界**：在已测范围内，解释的“诊断/证伪”价值成立；“性能提升/新机制发现”不成立。

**状态**：`NOT_SUPPORTED_IN_TESTED_SCOPE`

**重新讨论条件**：解释提出的干预在独立 split 上带来可复现性能增益，或被化学实验/外部知识独立验证。

---

## H-021 真实结构语义在参数共享/计算复用中具有可测价值

**表述**：用真实结构描述子/完整角色空间生成或共享局部函数，应比随机共享、数据驱动基或自由权重更能复用，并在低标签条件下改善样本效率。

**历史实现/出处**：`structural_role_sharing_route_8h_v0`；`shared_structural_computation_generalization_v0`；`structure_preserving_shared_computation_v0`。

**最强支持**：
- SLOT-REAL 0.6409 vs SLOT-NULL 0.7347；SHARE-LIN-REAL 0.6261 vs NULL 0.6505、vs XPCA 0.6876；25%/50% 标签效率 +0.0605/+0.0690。
- ALL-REAL 的 coverage gain 0.0437/0.0265、semantic gain 0.0188/0.0370；seed 1 方向 4/4 为正；ALL D0 0.5936 vs FREE 0.7074，D1 0.6305 vs 0.6951。
- `structure_preserving_shared_computation_v0`：D0 历史 0.5936 复现为 0.5893（sparse）或 0.5926（cached）；D1 历史 0.6305 复现为 0.6295；约 0.048 的退化来自初始化尺度而非共享基。

**最强反证**：
- CORE 100% 标签下 SHARE-LIN-REAL 0.6261 不优于 free 0.6137；CORE 的 D1 REAL 0.6164 不优于 NULL 0.6158（差 0.0006）；D0 semantic scaffold CI 跨 0。
- 64 类型相对 CORE 在 D0 +0.0582，D1 +0.0101 低于 0.015 门槛，TASK 相对语义 NULL 的增量很小（D0 +0.0027，CI 跨 0；D1 +0.0087）；该轮最佳 full-Train Valid 0.7169（ALL-REAL）不竞争。
- ALL/FREE 不是同容量对照；单/双 seed；共享 descriptor 未优化。

**适用范围/边界**：Lipo D0/D1/full Train，固定角色空间与 descriptor；支持“参数共享/计算复用有可测价值”，不支持“已得到紧凑、可理解、稳定的结构函数”。CORE 的负结果不能概括全部共享实验，ALL 的正结果也不能覆盖 CORE。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在独立 fold/seed 上，真实语义共享相对同容量 free/NULL 有稳定增益，且紧凑方案在 ≥2 个 split 上复现并保持竞争力。

---

## H-022 结构替换的环境依赖可以被结构级模型部分预测

**表述**：同一 canonical 替换在不同 exact context 中的任务效应差异 D，能被结构级整图模型部分预测，而不仅是平均替换效应。

**历史实现/出处**：`structural_effect_diagnosis_v0`；`structural_state_action_v0`；`structural_state_response_learning_v0`；`structural_response_coordinate_screen_v0`。

**最强支持**：
- 59,214 个矩形上 ZERO/PAIR_Q/LOCAL/LCRC 的 MAE 为 0.4827/0.4687/0.4406/0.1798 eV；LCRC corr 0.926、方向 89.2%。
- LCRC 可等价写成 U(G)=Σφ(h) + 非线性 H；预测重建 9.878e-7 eV；ΔU 复算 29,313/29,313 通过。
- 支持组上的条件符号反转复现：209/215、316/336。

**最强反证**：
- 绝对 MAE 仍约 0.18 eV；严格相同 ΔU/Δg 子集仅 38 个矩形，低于 50 门槛，只能描述。
- `structural_state_response_learning_v0`：显式响应监督无增益，RECT 比 ABS 更差；`structural_response_coordinate_screen_v0`：COORD −3.21%，未过 15% 门槛。
- 整图与查表访问范围不同；不能把预测优势归因于某个独立结构机制，也不构成化学因果。
- [`observable_structural_function_interface_8h_v0`](../../tracks/structural-sufficiency/observable_structural_function_interface_8h_v0/REPORT.md)：用真实参考结构替换直接定义可观测环境功能向量 q 后，环境部分已经由真实标签给出（oracle），剩余仅为“其他结构的系数”的线性/二次函数拟合；它相对 PAIR_Q 仅 +2.54%（Monitor）/ 在 Check 反转为 −4.4%，说明“环境依赖可预测”不等于“环境功能可当作可复用接口”。

**适用范围/边界**：PCQM 1M/官方 Valid、冻结 W3、单 checkpoint/seed；OSFI 轮的小面板（1,191 contexts、K=2）同样不能支持“已形成可理解、可复用的结构功能规律”。

**状态**：`PARTIAL_OR_MIXED`

**重新讨论条件**：在独立 checkpoint/seed 或更大严格子集上，D 的预测优势稳定；响应监督或可读坐标相对匹配对照带来可复现增益。

---

## 重复出现的假设模式

1. **“更细结构 → 更好预测”**（H-001/H-015）：反复出现，反复在超过局部身份后被反证。
2. **“真实绑定 → 更好泛化”**（H-002/H-007）：把邻居访问、统计联合、显式对应混在一起，导致“有/无”两种结论都出现；必须分层。
3. **“加性分解 → 性能+解释”**（H-006/H-011/H-012）：账目可以精确，但性能与唯一性不能同时免费获得。
4. **“发现 → 加特征 → 更强”**（H-004/H-005）：发现能识别模型依赖，但不能自动转化为重训收益。
5. **“Valid 有效 → Test 有效”**（H-018）：最常见的重复错误；S3/BOC/joint 是典型反例。
6. **“容量/词表/深度是瓶颈”**（H-008/H-015）：在已测实现中，容量补齐、深度增加、词表扩大都未缩小关键差距；局部函数类与读出是更可疑的解释，但未被全因子分离。
7. **“共享语义 → 紧凑可理解函数”**（H-003/H-021）：真实语义共享有可测价值，但紧凑 64 类型方案未在 D1 复现，绝对性能不足。
8. **“能预测环境响应 → 已理解结构功能”**（H-007/H-020/H-022）：整图模型能部分预测 D，但响应监督/坐标学习未增益，也未形成可读、可复用规则。

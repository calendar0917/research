# Track: SSRC — Structural Sufficiency & Relational Computation

> **2026-12-05 跨轨审计说明**：本 track 的历史实验已纳入 [`docs/evidence/`](../../docs/evidence/README.md)，综合入口为 [`docs/RESEARCH_SYNTHESIS.md`](../../docs/RESEARCH_SYNTHESIS.md)。该入口不改变本 track 的状态/主线声明，也不授权新实验；原始报告与冻结结果保持只读。

| 项 | 内容 |
|----|------|
| slug | `structural-sufficiency` |
| 状态 | **active（主线）；Phase 0.5 纠错完成；Phase 1a–1d 完成；Phase 1e 完成 → 路线判定 `Direction A`（ZINC 大环收益是标签 `-cycles` 人工项造成的基准伪影；SSRC 臂族在同 split 上不具竞争力；下一步 = 真实性质任务 Phase C，设计已冻结、未训练）；**Phase 2a 完成 → `CAPACITY_ONLY_INCREMENT`（P3E 之上的小模块带来 +0.0055 MAE，来自容量而非边上的传播）；Phase 2b 完成 → `NO_PRACTICAL_ADVANTAGE`（标准 ZINC-12k：M valid +0.003056，one-shot test +0.001273 未确认；F valid null；M 不作为下一性能基座）；`zinc_rooted_moment_v1` 完成 → `NO_STABLE_GAIN_OVER_P`（精确 rooted 矩条件化，C3 无可重复贡献）** ；`structure_coherent_graph_learning_exploration_v0` 完成 → `ORGANISATION_VALUE_NULL_ON_LIPO`（真实 occurrence + 共享候选池 + 全局一致映射全部通过 18/18 门，但组织信息在 Lipo 上不如 count bag：COUNT 0.7450 vs 参考族 0.8934–0.9579、只含 role 场的 0.9059；擦除 role 反而更好；GINE 的 0.115 差距未被触及 |
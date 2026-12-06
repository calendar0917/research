# ERRATA / deviations — `task_grounded_structural_coupling_audit_v0`

1. **PCQM context universe.** The protocol text says "contexts containing at
   least two different primary64 S types". The implementation uses *all* real
   primary64 cells (4,293,877), not the narrower SFEC evaluation mask
   (560,734), because the evaluation mask is an SFEC artefact and not part of
   the task definition. Counts are reported honestly: 419,290 eligible contexts,
   100,000 processed.
2. **`(C,S)` ambiguity.** A `(C,S)` cell that maps to more than one molecule is
   dropped. 66,276 duplicate rows (same `C, S, mol`) collapse first; no cell was
   dropped for multi-molecule ambiguity after that collapse.
3. **Stereo.** Reassembly must match the stored canonical **isomeric** SMILES.
   Strict stereo failures (949 Train, 51 Valid) are excluded and reported rather
   than relaxed; the graph-only match count is not used as a substitute identity.
4. **Greedy molecule dependency.** 16,813 of 22,806 enumerated Train candidates
   were dropped because a molecule had already been claimed by an earlier core.
   This is the literal reading of "one complete molecule may not appear in two
   core statistical groups"; it reduces support and is reported, not relaxed.
5. **ZINC.** Not built. `RESOURCE_BLOCKED`; the raw graphs are integer type codes
   and the round forbids decoding them into chemistry. Only frozen one-cut facts
   are reported.
6. **REL-NULL.** The permutation strata `(edit_pair, core-size bin)` are nearly
   singletons (Fit 88/3,585 strata, Check 11/1,212), so non-zero change coverage
   is 5.6% / 1.6%: `LOW_RELATION_NULL_POWER`. The REL vs REL-NULL comparison is
   therefore uninformative and is not used for or against a relation signal.
7. **d_rel diagnostic.** Not executed (`NOT_APPLICABLE_NO_RELATION_SIGNAL`): the
   REL block did not beat LOCAL, so no learnt relation increment exists to test.
8. **Leave-one-edit-pair-type-out.** Not executed: only 2 repeated edit-pair
   types, so the sensitivity would be dominated by dropping one of two types.
9. **Direction-accuracy floor.** Defined as `0.05·scale_I` (preregistered here in
   the same frozen protocol) rather than tuned; B1's near-zero accuracy follows
   from the shrinkage to 0 on unseen types.
10. **Resource ledger.** `wall_clock_seconds_total` in `resource_ledger.json`
    measures the finalisation pass only; the full compute time was recorded from
    the command timings (PCQM Train catalogue 119 s, Valid 14 s, MolLipo 9 s,
    labels/support 20 s, probes 13 s, W3 + state 9 s, finalise 10 s).
11. **PCQM Valid split column.** The Valid manifest carries a `split` value for
    symmetry with Train, but it is **not** used: all 333 Valid rectangles are
    evaluated. Only the Train Fit/Check split is a statistical split.
12. **Figure 1** is drawn with a deterministic circular graph layout instead of
    RDKit's renderer, which is unavailable in this environment
    (`libXrender.so.1`). Nodes are coloured by region (shared core / S / T),
    which is what the figure is for; the four real labels are in the titles.

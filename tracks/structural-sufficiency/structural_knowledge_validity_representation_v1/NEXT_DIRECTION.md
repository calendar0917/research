# Next direction

Round: `structural-knowledge-validity-representation-v1`
Overall route: **E — representation-or-data limit unresolved**, with **B — readout-limitation
signal** as a secondary, in-sample-only observation. This file proposes one primary and one
fallback direction; it does not start either round.

## Primary — a powered, size-stratified, molecule-disjoint local-change test

**Proposition to test.** The apparent additive-vs-joint readout gap is a fit-capacity and
size-confound signal, not a held-out mechanism. On a genuinely molecule-disjoint pool with
at least 500 discordant pairs per dataset, the MLP−ADD direction advantage will be <3 pp
overall and <5 pp inside the same-size stratum; the cross-size stratum will remain easier
for every arm because size alone carries signal.

**Why this is the next step.** The current held-out comparison has only 149 HIV discordant
pairs (40 after molecule-disjoint selection, 30 pair-connected components) and 173 Lipo
directions. The HIV additive direction falls from 0.577 on the full D_check pool to 0.450
on the molecule-disjoint subset; MLP is 0.550. That is not enough to decide whether
additivity or support is the limit. In-sample, where both models have seen the endpoints,
MLP−ADD is +6.7 pp on HIV and +8.1 pp on Lipo; held-out it is −3.4 pp and +1.7 pp. The
contrast is therefore a power and selection problem before it is an architecture problem.

**Design (no new GNN, no new dataset).**
1. Rebuild MMP pools from the corrected endpoint records without the per-core cap that
   limited the current pool, keeping the same cut rules. Freeze pools before model fitting.
2. Construct three evaluation strata per dataset: `N_A=N_B`, `|N_A−N_B|=1`, and
   `|N_A−N_B|≥2`. Within each, take a hash-greedy molecule-disjoint subset and report its
   size before looking at labels.
3. Train only `ADD-NORM` and `MLP-NORM` (drop RAW; it lost globally and did not improve
   held-out direction or stability). Train on D_fit only, select on official Valid, never on
   D_check or Test. Use the existing frozen features and training recipe.
4. Pre-register a power target: 95% CI half-width ≤3 pp for the pooled MLP−ADD contrast,
   and ≥200 molecule-disjoint discordant pairs per stratum. If the pool cannot reach this,
   report `INSUFFICIENT_SUPPORT` and do not open an architecture search.
5. Report the paired bootstrap and the pair-connected-component bootstrap. Test remains
   `EXPOSED_DEVELOPMENT_TEST` and is not used for selection.

**Falsifier.** If MLP−ADD is ≥5 pp with a CI excluding zero in the same-size stratum on both
datasets, the readout-limitation route B becomes primary and a readout-focused round is
justified. If the advantage disappears or reverses, route E stands and the next question is
data/support, not architecture.

**Expected cost.** CPU pair extraction plus four short A100 runs (2 datasets × 2 arms),
well under 1 A100·h; no new GNN, no hyperparameter scan.

## Fallback — matched-co-occurrence test of the Lipo negative association

**Proposition to test.** The monotone negative association of Lipo columns 95 and 208 with
logD is a background/size-correlated association, not a single-structure rule. After
matching molecules on heavy-atom count and on the co-occurring columns 615/208/95, the
mean logD difference between presence and absence will shrink below 0.2 logD.

**Why this is the fallback.** It is the only concrete, held-out-readable knowledge candidate
in this round: mean logD is 2.14/2.19 at count 0, 1.28/1.35 at count 1, and 0.87/0.92 at
count 2+, with stable negative additive contributions. But the two columns co-occur at
r=0.72 and are common size-correlated motifs. A negative result would close the last
single-structure knowledge claim cleanly; a positive result would give one defensible
Lipo-specific association.

**Design.** Use D_fit for matching support and D_check for evaluation. Match each molecule
carrying the structure to molecules without it on `n_atoms` (±1), `n_bonds` (±1), and the
presence of the top co-occurring columns (exact or propensity-score caliper). Report the
matched mean difference, a paired bootstrap CI, and the same test for a hash-chosen
negative-control structure with similar support. No model training; no Test use.

**Falsifier.** A matched difference ≥0.3 logD with a CI excluding zero, reproduced for both
95 and 208, would promote the association to a candidate Lipo rule and justify a
prospective assay-level check.

## Explicitly not next

* No `ADD-RAW-RMS`: the conditional arm was not triggered. HIV ADD-RAW lost 2.2 pp Valid
  AUC and 3.5 pp Test AUC; held-out pair direction was 0.524 vs 0.577 for NORM. The protocol
  required a material gain (≈1 pp AUC / ≈3 pp direction), not a loss.
* No new GNN, no architecture search, no seed sweep, no Test-tuned threshold.
* No claim that a single structure is causal. The current best functions are readable and
  stable, but the historical HIV structures are inactivity/background markers and the Lipo
  candidates are co-occurrence-confounded.

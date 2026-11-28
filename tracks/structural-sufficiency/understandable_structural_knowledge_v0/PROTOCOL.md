# PROTOCOL — Understandable Structural Knowledge v0

Frozen before Phase 3. Everything below is what was *executed*, with deviations listed at the
end. Numbers quoted here are the frozen settings; results live in `REPORT.md` and `analysis/`.

Round ID: `understandable-structural-knowledge-v0` · seed 0 · one seed only.

## 1. Question

Which statements of the form *"structure S changes the prediction in way f"* survive (a) fold
resampling, (b) redundancy in the design, (c) matched-marginal controls, and (d) a short
intervention — and which are artefacts of the representation, the optimisation, or the
evaluation pool?

The unit of knowledge is a single structure function (COARSE family, FULL variant), not an
attention weight, a saliency map, or a natural-language claim.

## 2. Data and splits

| dataset | role | n | split | metric |
|---|---|---|---|---|
| ogbg-molhiv | main | 41127 | official scaffold 32901/4113/4113 | ROC-AUC |
| ogbg-mollipo | auxiliary regression | 4200 | official scaffold 3360/420/420 | RMSE |

* Only the official **Valid** metric selects checkpoints. **Test** is never used for a
  branch decision; every Test number is labelled `EXPOSED_DEVELOPMENT_TEST`.
* No new ZINC training. Lipo is used only with its official scaffold split (never the
  random-split variant that exists in the repo). Lipo's scaffold overlap
  (train∩valid 9, train∩test 3) is reported, not repaired.
* Inside the official Train split, molecules are grouped by Murcko scaffold
  (`blake2b(scaffold, seed 0)`) into **D_fit / D_check** (25534/7367 HIV, 2659/701 Lipo) and
  into **three scaffold folds** of D_fit (8376/8782/8376 HIV).

## 3. Structures

* HIV: the frozen SGA-v1 bundle and the two frozen registries (COARSE 754, FULL 3652 columns),
  values `count / sqrt(n_atoms)`; the FULL→COARSE parent map resolves 3652/3652.
* Lipo: the frozen MSDS enumeration code and rules (COARSE 20/5/256, FULL 5/3/1024) are reused
  unchanged and re-fitted on Lipo D_fit only → COARSE 411 / FULL 1116 (fit-vocabulary) and
  423/1209 (Train vocabulary, reported as transductive).
* A "structure function" is the learned contribution `f_j(z_j)` of one column, sampled on a
  grid defined by the D_fit deciles of `z_j` (identical grid for all folds).

## 4. Phase 1 — functions and their stability

1. Fit additive models (frozen knot recipe) on D_fit and on each of the three folds.
2. Classify every column's function: `monotone_decreasing`, `monotone_increasing`,
   `near_linear`, `saturating`, `non_monotone`, `weak_change`.
3. Stability read-outs per column: shape distance between fold curves, direction agreement,
   amplitude CV, contribution correlation. A structure is *stable* only if direction agreement
   ≥ 2/3, shape distance < 0.25 and amplitude above the pool median; `unstable` = the
   complement inside the same amplitude pool.
4. Cancelling families: parent/child families ranked by `cancel_ratio`; a family whose
   cancellation ratio is ≤ 0.85 of the ceiling is called *cancelling*.
5. Historical anchors (FULL 1783, FULL 1773, COARSE 175, FULL 820, COARSE 419, FULL 2078) are
   mapped into the current column index and reported with their current statistics; the C–S
   family (COARSE 419) is **not** used to motivate any new mechanism.

## 5. Phase 1B — identifiability (read-only)

* Exact duplicate columns and |r| ≥ 0.95 presence-correlated pairs (doc ≥ 50).
* Parent families: residual correlation between a parent and the sum of its children.
* Read-only counterfactual: `a_p -= δ, a_s += δ` with `Δz = -δ·r_p`; only parameters move, no
  retraining. Closure error must be ~0 and the family total must not change.
* Similar-structure sharing: sibling pairs vs same-atom-multiset-different-topology vs matched
  random, each read against the fold-noise baseline.

## 6. Phase 2 — local structural change (pairs)

* Label-blind single-cut MMP: cut one bond, keep cores with ≥ 6 heavy atoms, fragments ≤ 8
  heavy atoms, fragment ≥ 2/3 of the core, ≤ 64 pairs per core, then a deterministic greedy
  molecule-disjoint subset.
* Pools: Train (all pairs), molecule-disjoint Train, D_check, D_check molecule-disjoint.
* Metrics: direction accuracy (micro + core-macro), softplus loss, and for Lipo Δ MAE/RMSE.
  Every direction number carries a 1000× core-cluster bootstrap CI; the Train pool also gets a
  scaffold-cluster bootstrap.
* ADD-NN exact decomposition: `Δz = Δ(size terms) + Σ_j Δf_j`, split into structures whose
  count changed and structures that only moved through the `1/sqrt(n_atoms)` normalisation.
* Transformation-level knowledge: a fragment→fragment transformation is only reported if it has
  ≥ 20 pairs, ≥ 5 cores and ≥ 10 independent molecules.
* Out-of-fold pair evaluation: a pair is scored only when one fold model held out **both**
  endpoints, so `Δz` comes from a single model that never saw either molecule.

## 7. Phase 2B — real attachment environments vs matched marginals

For 12 COARSE families (parents of the strong/unstable structures, the cancelling families and
the families that recur in out-of-fold pair failures) we enumerate real attachment events
`e = (s, r, q)`: structure identity, the role of the connecting atom inside the structure
(canonical key with that atom marked), and the external environment (bond type + external atom
class). Two matrices share one column dictionary:

* `R_g` — real event counts, scaled by `1/sqrt(N_g)`;
* `Q_g` — the *matched marginal*: the same number of sockets per structure role, with `q`
  reallocated according to the molecule's own within-layer marginal.

Event vocabulary: molecule support ≥ 20, ≤ 64 per family, ≤ 768 total. Common marginals (role
socket counts, per-layer `q` distribution) are always included, so the probe compares *real
binding* against *matched marginal* given identical marginal information.

Probe (not an architecture): ridge `L2 = 0.01` on the frozen additive offset, residual target,
fit on D_fit, evaluated on D_check; HIV logistic, Lipo squared error.

Gate: `R` must beat `Q` by ≥ 2% relative on D_check, must not make overall D_check loss worse by
> 2%, and `R ≠ Q` for ≥ 2% of molecules. Otherwise `CONTEXT_CONTROL_WEAK` and no Phase 3B.

## 8. Phase 3 — two interventions only

**A. REALPAIR vs NULLPAIR** (launched; gate: ≥ 30 discordant D_check pairs, ≥ 10 cores,
additive direction accuracy ≤ 0.85 — all satisfied: 146 / 63 / 0.623).

Three short arms on the same GINE backbone, 30 epochs, batch 128, `L = L_point + 0.25·L_pair`,
64 pairs per step, pair pool = discordant Fit MMP pairs:

* `A-POINT` — point loss only;
* `A-REAL` — real MMP partner;
* `A-NULL` — random opposite-label partner with the same target distribution.

**B. B-REAL vs B-MARGINAL** — only if the Phase 2B gate opens. It did not open in either
dataset, so no B arm was trained (recorded in `analysis/intervention_decisions.json`).

## 9. Phase 4 — unified evaluation

All arms scored from their own prediction files on Train/Valid/Test plus the pair pools.
1000× bootstrap, core clusters (secondary: scaffold clusters), paired bootstrap for model
comparisons. Effect-size references frozen in advance: AUC 0.01, ΔRMSE 0.03, 3 pp direction
accuracy, 5% relative diff-MAE. A contrast that does not clear the reference is reported as
"within noise", not as knowledge.

## 10. Deliverables

`REPORT.md`, `analysis/knowledge_cases.md`, `analysis/knowledge_ledger.json`,
`NEXT_DIRECTION.md`, this file, `configs/`, `analysis/verification.json`,
`analysis/main_metrics.csv`, `analysis/pair_metrics*.csv`, `analysis/contrasts_*.json`,
`analysis/intervention_decisions.json`, `analysis/provenance.json`, `analysis/figures/`,
predictions and checkpoints under `runs/`, GPU/walltime record in `analysis/compute.json`.

## 11. Deviations from the pre-registered plan (all recorded)

1. **Phase 3A epochs 50 → 30.** The pair arms spend ~2/3 of each step on CPU graph collation;
   at 50 epochs the three arms would have cost ~4 h wall clock for a contrast that is decided by
   pair accuracy, not by convergence. All three arms use the identical 30-epoch schedule, so the
   contrast is unaffected; A-POINT's Valid AUC is still rising at epoch 30 (0.825 at 30), which
   is reported as a limitation.
2. **NULLPAIR partner semantics fixed after one epoch.** The first implementation paired the
   real first endpoint with a random opposite-label molecule but kept the *original* pair's
   target, which taught the model the inverted label (Valid AUC 0.39 at epoch 1). It was killed,
   the partner/label relation was corrected, and the arm was restarted from scratch. Only the
   corrected run is used.
3. **HIV diagnostic arms are transductive by design** (frozen Train vocabulary, D_fit fitting).
   They are labelled `INTERNAL_CHECK`, never `VALID`, in `main_metrics.csv`.
4. **`metrics.csv` errata.** The historical SFL-v0 `metrics.csv` linear rows repeat the
   selected-config metrics (6/12 rows wrong); the authoritative per-config numbers are
   `phaseA_linear.json:all_configs`. Confirmed in Phase 0, no rerun.
5. **Lipo pair transformations**: only 4 of 1797 meet the support floor, so no
   transformation-level claim is made for Lipo beyond those four.

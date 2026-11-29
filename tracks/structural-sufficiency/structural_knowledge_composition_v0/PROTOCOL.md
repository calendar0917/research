# PROTOCOL — Structural Knowledge Composition v0

Round ID: `structural-knowledge-composition-v0` · seed 0 · predecessor
`structural_knowledge_validity_representation_v1` @ frozen commit `187ff589`.

This protocol is written **before** any instance analysis, surrogate fit or contrast. Where the
round brief leaves an implementation choice, the choice is recorded here and in
`configs/frozen.json`. Nothing below is a new research mechanism: it is the brief executed.

## 0. Scope and hard boundaries

* Only `ogbg-mollipo`. HIV is not re-run; no Lipo property regularity is extended to HIV.
* No new neural network, no GNN, no attention, no structural-sharing generator, no FAMILY-FUNCTION,
  no MMP pool growth, no RAW/exponent scan, no high-order interaction grid, no extra dataset,
  no extra seed, no vocabulary-rule change, no Test-based selection.
* Light supervision allowed: the protocol's fixed piecewise-linear ridge surrogates only.
* Historical frozen assets are read-only. Large/new caches follow the repo `**/data/**` policy.

## 1. Data, splits, frozen models

* `ogbg-mollipo`, official scaffold split 3360/420/420; historical scaffold overlap reported,
  not repaired. Test is **not** used for discovery, fitting, matching, thresholds or route choice.
* Frozen internal partitions (USK-v0 `data/internal_splits.npz`): D_fit 2659 / D_check 701.
  D_check was inspected in earlier rounds → `INTERNAL_CHECK`.
* CHECK models (D_fit-only fit, official Valid checkpoint selection) come from SKR-v1
  `runs/lipo/check/{ADD-NORM,ADD-RAW,MLP-NORM,MLP-RAW,SIZE-ONLY,XGB-NORM}`; MAIN models from
  `runs/lipo/main`. Every prediction is asserted to be in **original logD units** (D_check RMSE
  must reproduce 0.8069 / 0.7427 / 0.8313 / 1.1841).
* Structural input is the frozen D_fit-only Lipo vocabulary
  (`understandable_structural_knowledge_v0/data/lipo_design_cf_fitvocab_v1.npz`):
  2 size terms + 411 COARSE + 1116 FULL. Values are `count / sqrt(max(n_atoms,1))`; integer
  counts are recovered by `round(value*sqrt(N))` and verified.

## 2. Objects B, E, F (identity by canonical key, never by column number)

| symbol | granularity | frozen CHECK column | canonical key |
|---|---|---:|---|
| B | COARSE, 3 nodes | 208 (structure-block index) | `(((5,5,0),(7,5,0),(7,5,0)),((0,1,(0,)),(0,2,(1,))))` |
| E | COARSE, 4 nodes | 95 | `(((5,5,0),(5,5,0),(7,5,0),(7,5,0)),((0,1,(0,)),(1,2,(0,)),(1,3,(1,))))` |
| F | FULL, 2 nodes | 615 = 411 + 204 | `(((5,0,3,5,0,0,1,0,0),(7,0,2,5,1,0,1,0,0)),((0,1,(0,0,1)),))` |

Column numbers are checked against the key on load; the MAIN vocabulary has different numbers and
is resolved by key only. Identities are never inferred from molecule-set coincidence.

Attribute decoding uses the historical OGB feature semantics
(`ogb.utils.features.allowable_features`): COARSE atom columns (0,3,7) = atomic-num index,
formal-charge index, aromatic; COARSE bond column (0) = bond-type index; FULL uses all 9 atom
columns and all 3 bond columns. B/E/F semantics are decoded from these lists, not assumed.

## 3. Phase 0 gates (must pass before Phase 1 conclusions)

Row identity; label/split identity; D_fit/D_check partition; frozen prediction reproduction and
unit range; integer-count recovery; B/E/F key↔column resolution in CHECK **and** MAIN vocabulary;
B is an induced attributed connected subgraph of E (checked on canonical keys); F's COARSE
projection is the 2-node C–O single bond key and F's decoded attributes are compatible with the
single C–O edge of B. Failures are recorded and only the affected task is dropped.

## 4. Phase 1 — real instance organisation

* Re-enumerate instances from the frozen OGB graphs with the historical MSDS enumerator
  (`msds_enum.instances_for_molecule` + `msds_enum.instance_key`). An instance is
  `(graph_id, canonical_structure_key, sorted_node_ids)`; duplicates are removed by node set.
* `b ⊂ e` iff `b.nodes ⊆ e.nodes` (both are induced attributed subgraphs of the same frozen graph,
  so bond and attribute containment follow; this is asserted, not assumed).
* Per B instance: `extended(b) = [multiplicity(b) >= 1]`, `multiplicity(b)` = number of E
  instances containing it, `fine(b)` = whether an F instance (a physical edge) lies inside b.
* Mutually exclusive states H00/H01/H10/H11 with `n_B = H00+H01+H10+H11`,
  `n_B_extended = H10+H11`. Shared F edges are counted once per B instance and this is stated.
* Organisation informativeness: per-E B-subgraph count; `n_BE_incidence` vs `n_E`;
  whether `n_B_extended` is a function of `n_E`; whether H-states vary at fixed `(n_B,n_E,n_F)`.
  Labels: `REPARAMETERISATION_ONLY` vs `INSTANCE_INFORMATION_PRESENT` (local marginal counts only).
* Description on D_fit and D_check: groups (no B / B unextended / B extended / B count / H states)
  with n, scaffolds, atom/bond stats, logD mean/median/IQR, ADD-NORM and MLP-NORM prediction means,
  ADD-NORM B/E/F contributions, MLP−ADD.
* **Conditional association (main test):** restrict to `n_B = 1`; compare the unique B instance
  being extended vs unextended. Label- and prediction-blind matching, separately on D_fit and
  D_check: same `n_B`; `|Δatoms| ≤ 2`; `|Δbonds| ≤ 2`; no molecule reused; deterministic
  maximum-cardinality greedy assignment, pair distance `(|Δatoms|,|Δbonds|)`, tie-break by
  `blake2b(graph_id)` of both molecules and graph id. Sensitivity: (i) pre/post-match logD
  difference; (ii) exact F-state matching when support allows; (iii) same/near-scaffold matching
  when support allows; (iv) `n_B ≥ 2` described separately, never mixed into the main test.
  `n = 1` F-increment test inside fixed B & E-extended state. 1000 bootstrap replicates with
  dependence clustering by the unordered scaffold pair (scaffold of both molecules); pair-level
  bootstrap also reported but not treated as sufficient. `CONDITIONAL_SUPPORT_INSUFFICIENT` if
  < 20 matched pairs or clearly scaffold-dominated. No causal claim.

## 5. Phase 2 — teacher gap and additive surrogate

* `A(G)` CHECK ADD-NORM, `T(G)` CHECK MLP-NORM, `d = T − A`, `e = y − A`, original units.
  Per-molecule `e² − (e−d)² = 2ed − d²`. Report improvement fraction, error-mass share,
  groups by size, scaffold support, vocabulary coverage, B/E/F state. D_fit (seen) and D_check
  (unseen by both model fits) reported separately. No re-selection from D_check.
* **P-ADD**: fixed piecewise-linear basis per active column
  `φ_s(x) = [x, ReLU(x−t1)−ReLU(−t1), …, ReLU(x−t4)−ReLU(−t4)]`, knots = 25/50/75/90 quantiles of
  D_fit **non-zero** inputs of that column; zero-support columns dropped; duplicate/constant basis
  columns de-duplicated with the effective dimension recorded. Per-column fixed D_fit RMS scaling
  (no mean centring). Intercept unpenalised: solved by profile elimination (equivalent to
  centred-ridge on the scaled basis, intercept `ȳ − x̄·w`), no change to `f(0)` semantics.
  Ridge target `mean((target−pred)²) + 0.01·||w||²`, fixed, no scan. Targets standardised on
  D_fit and all reported values restored to original units.
  Tasks: **DISTILL** (target = D_fit MLP-NORM prediction) and **SUPERVISED** (target = D_fit y),
  fitted separately. D_fit fit error and D_check / Valid held-out fidelity reported. P-ADD is not
  ADD-NN (fixed knots, ridge, no dropout); differences are not attributed to capacity alone.

## 6. Phase 2B — real containment vs matched statistical co-occurrence

* Candidate set: same-granularity COARSE 2→3, COARSE 3→4, FULL 2→3, FULL 3→4 pairs whose
  attributed canonical graphs satisfy `S = induced connected subgraph of L` (exact check on the
  canonical keys, no co-occurrence heuristics, no same-size COARSE/FULL parent mapping).
  D_fit-only support gates: ≥ 40 molecules with S present and L absent, ≥ 40 with both, ≥ 5
  scaffolds in each group, both ends with molecule+scaffold support; ≤ 2 extensions per base S;
  identical computation columns de-duplicated. Ranked by smaller-group support descending then
  canonical key; at most 12 relations; B208→E95 kept as anchor when it passes the gates.
* `h_SL = x_S·x_L` (NORM). Projected on D_fit onto the span of the constant, both size-term bases,
  `S`'s basis and `L`'s basis; `h_res = h_SL − proj` with a fixed least-squares projection fitted
  on D_fit only. `h_res` RMS < 5 % of `h_SL` RMS ⇒ degenerate, excluded (and its matched control
  excluded too, so the two arms keep equal item counts).
* **P-COOCCUR**: for each usable containment relation, a same-granularity, same-size-combination
  structure pair with **no** true containment (either direction), matched deterministically on
  S/L document support, joint support, presence correlation and count distributions. No labels,
  predictions or residuals are touched by the matching. If an adequate control cannot be found,
  `CONTROL_MATCH_WEAK` and the pair is dropped from both arms (never replaced by a random pair).
* Three surrogates on the identical D_fit rows, base basis, target standardisation, ridge objective
  and item scaling: `P-ADD`, `P-CONTAIN = P-ADD + Σβ h_res`, `P-COOCCUR = P-ADD + Σβ h_res`.
  All coefficients fitted jointly; equal effective item counts. Evaluated on D_check and official
  Valid. If a positive signal survives, one frozen zeroing arithmetic diagnostic is allowed and
  is labelled as a surrogate-internal dependence test, not a retrained gain.

## 7. Phase 3 — instance organisation and cases

* ≤ 3 relations chosen by **D_fit** support rank and D_fit |contribution| only.
* ≤ 6 cases, categories frozen before inspecting D_check outcomes: both B∧E, B∧¬E, distinct
  H/F organisation, largest MLP−ADD improvement with a clear composition contribution, a
  fidelity-only case, an unexplained case. D_check cases only illustrate finished comparisons.
* ≤ 4 figures, all regenerated by committed code.

## 8. Route labels

`SHARED_BACKGROUND_KNOWLEDGE`, `STRUCTURAL_EXTENSION_KNOWLEDGE`,
`ADDITIVE_APPROXIMATION_SUFFICIENT`, `GENERIC_INTERACTION_SIGNAL`,
`STRUCTURE_COMPOSITION_SIGNAL`, `INSTANCE_ORGANISATION_SIGNAL`, `COMPOSITION_UNRESOLVED`,
`NO_JUSTIFIED_NEW_MODEL`. Multiple labels may hold. No automatic threshold selects the route.

## 9. Budget

1–2 h wall clock, hard cap 2 h; ≤ 0.5 A100·h and only if remote recovery is needed (all planned
work is CPU). Last 20 min reserved for verification and conclusions.

## 10. Post-hoc deviations

Recorded in `REPORT.md` §12 and `analysis/provenance.json` at execution time.

## 11. Post-hoc deviations actually taken

Recorded at execution time (full machine-readable list in `analysis/provenance.json`).

* **D1 — basis scaling.** Primary scaling is `support_rms` (RMS over the non-zero D_fit entries of
  each basis column); the protocol's `column_rms` is reported as a sensitivity. Reason: with
  column scaling 6932 basis columns are fitted against 2659 rows and the D_check fidelity RMSE is
  2.39 at λ = 0.02 — a numerical failure that would have been misread as a structural negative.
  Both scalings are in `surrogate_metrics_{support_rms,column_rms}.csv` and
  `surrogate_contrasts.json`.
* **D2 — penalty.** λ = 0.02 added, selected by a **label-blind, scaffold-grouped 5-fold CV inside
  D_fit**; protocol λ = 0.01 and a robustness λ = 1.0 are reported alongside. No D_check
  information entered the selection.
* **D3 — anchor.** B208→E95 passes every support gate but its product item is degenerate
  (`rms_res / rms_h` = 3.9 %, below the 5 % threshold), so it is excluded from the composition
  probe and its matched control is dropped with it. It remains the central structural case.
* **D4 — defects found by the gates and fixed.** int8 overflow in the joint-support counters;
  structure-block index used where a design column (index + 2) was required; sparse count
  round-trip compared un-sorted indices; OGB feature-list names; the column-RMS sensitivity run
  overwriting the primary surrogate prediction cache.
* **D5 — Phase 3 breadth.** 3 relations (protocol maximum), selected by D_fit support and
  |D_fit item contribution|; no D_check information used.
* **D6 — bootstrap degeneracy.** Scaffold-pair bootstrap with 6–17 pairs can give a zero-width
  interval; such rows are reported as `UNDERPOWERED` and are never interpreted directionally.
* **Status vs verdict.** `status` in `conditional_associations.json` is a *support* label only
  (≥ 20 pairs); `verdict` additionally requires the 95 % interval to exclude zero.
* **D7 — case-category definition.** "Largest MLP gain with a clear composition contribution" is
  operationalised as error reduction `|y−ADD| − |y−MLP| > 0.30`, not as the signed displacement
  `d = MLP−ADD`. The largest positive `d` in D_check (graph 1666, `d = +1.94`) is a *loss* of 1.24
  log units; selecting on `d` would have labelled a counterexample as a gain.

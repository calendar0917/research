# ASKL-v0 — Adaptive Structural Knowledge Learning (frozen protocol)

Round ID: `adaptive-structural-knowledge-learning-v0`
Track: `tracks/structural-sufficiency`
Repository base commit at T0: `77a776ef2bb8fb82e837c9f3ba9501a507303488` (clean tree)
T0: 2026-12-01T00:24:06+08:00 · hard deadline T0+8h · no new long training after T0+6.75h
Resources: `res` GPU0 (MolHIV) / GPU1 (Lipo) through `rr`; GPU-hour cap 14 soft / 16 hard.

Frozen machine-readable copy: `configs/frozen.json`. Everything below is fixed
before any round result was seen. Deviations, if any, are listed in
`analysis/branch_decisions.json` with the reason.

## 1. Questions

* **H-A Learning constraint** — is the exact-structure model limited by too few
  learning constraints (fast fitting, capacity/support mismatch)?
* **H-B Structural resolution** — can one model keep exact identity *and* coarser
  structure regularities, using detail when available and shared knowledge when
  it is not?
* **H-C Structural comparison supervision** — can training-time comparisons
  between real molecules improve an otherwise unchanged single model?

Only single models are ever reported.  No GNN / message passing / hidden states
/ teacher / distillation / ensemble / stacking / OOF residual corrector.

## 2. Data and legal entry

| | MolHIV | Lipo |
|---|---|---|
| task | binary classification (ROC-AUC, AP) | logD regression (RMSE, MAE, Spearman) |
| legal rows | 37014 (official Train u Valid) | 3780 (official Train u Valid) |
| D_fit | 25534 | 2659 |
| D_check | 7367 | 701 |
| Official Valid | 4113 | 420 |
| label asset | `structural_knowledge_accumulation_scout_v0/data/hiv_labels_allowed.npz` | `structural_predictive_bottleneck_audit_v0/data/labels_allowed.npz` |
| split asset | `understandable_structural_knowledge_v0/data/internal_splits.npz` | same |
| inventory | size2/3/4 connected induced + chordless cycle5/6 | size1 atoms, size2 bonds (exact primitive block) + connected induced size3/4 |

D_fit / D_check partition the *official Train* rows on the frozen historical
scaffold partition.  Official Valid is recorded every epoch but is never used to
choose an arm, an epoch, a threshold or a branch.  Official Test labels,
structures, statistics and predictions are not read, computed or stored.

## 3. Structure resolution (H-B)

For every stored real FULL canonical key: restore the attributed graph, project
the attribute columns, keep every real edge, re-canonicalise (WL refinement +
minimum over residual cell permutations).  Verified: `FULL→COARSE` equals
`FULL→M→COARSE`, and the recomputed COARSE key equals the historical MSDS
`full_parent` mapping for **all** 71674 MolHIV FULL types (0 mismatches).

* F: atom columns 0..8, bond 0..2
* **M = M_ENV**: atom `(0,2,3,4,7)` (atomic number, degree, formal charge, H count,
  aromaticity), bond `(0)`
* C: atom `(0,3,7)`, bond `(0)`

Degeneracy pre-check on fit-only occurrence mass: a MID level is only used if
≥10 % of the mass sits under a MID parent with ≥2 FULL children **and** ≥10 %
under a COARSE parent with ≥2 MID children.  Measured: MolHIV 56.4 % / 98.2 %,
Lipo 47.5 % / 98.6 % → M_ENV accepted for both (the pre-registered M_ATTR
fallback was not needed).

Counts: `x_s = n_s / sqrt(max(n_atoms,1))`; the two size features are the only
standardised inputs (fit mean/std, clip 10).

## 4. Models

Reader, identical for every arm:

```
z = b0 + W_size·size + Σ_s x_s · eff_w[s]      # 128 units
h = Dropout(relu(z)) → Linear(128,128) → Dropout(relu(·)) → Linear(128,1)
```

`eff_w` is the per-type effective first-layer response:

* flat (A) arms: `eff_w[s] = W[s]`
* `B-RAW`: `eff_w[f] = W_C[c(f)] + W_M[m(f)] + W_F[f]`
* `B-DETAIL` / `B-RESOLUTION` / `B-ERASE`:
  `eff_w[f] = W_C[c(f)] + 1_M·(W_M[m(f)] − avg_c W_M) + 1_F·(W_F[f] − avg_m W_F)`
  with `avg_c = Σ_{m→c} π(m|c) W_M[m]`, `avg_m = Σ_{f→m} π(f|m) W_F[f]`,
  i.e. exactly `z = W_C x_C + W_M r_M + W_F r_F` with
  `r_M = x_M − P_M x_C`, `r_F = x_F − P_F x_M`.

Only identities present in the fit scope get independent coordinates
(`WF` has exactly `n_fit_visible` rows), so an unseen FULL type can never carry
private fine parameters.  `[x_C, r_M, r_F]` recovers the exact FULL counts.

## 5. Observation states (training only)

Per FULL type, per mini-batch (shared by every molecule of the batch):

| state | probability | kept |
|---|---|---|
| FULL | 0.70 | C, M, F |
| MID | 0.20 | C, M (F detail withheld) |
| COARSE | 0.10 | C only |

No inverted-dropout rescaling.  With partial observation the detail coordinates
use only visible mass (`r_M = x_M^vis − P_M x_C^from Mvis`, `r_F = x_F^vis − P_F x_M^from Fvis`),
so a withheld fine identity never produces a fake negative detail.

`B-ERASE` replays the *identical* type-level mask schedule but drops the whole
C/M/F contribution of MID/COARSE occurrences (base block and size untouched).
It therefore changes the retained structural mass as well; this asymmetry is
disclosed and is why `B-RESOLUTION vs B-ERASE` cannot be a perfectly
strength-matched noise control.

Evaluation of every B arm uses the finest available level.  OPEN/CLOSED
(protocol 8.6) are evaluated without retraining on a fixed model.

## 6. Arms and recipes

Phase A: `A-CORE` (historical fit-scoped frozen vocabulary: MolHIV 727 COARSE +
3433 FULL; Lipo 636 primitives + 795 frozen size3/4), `A-ALL` (CORE ∪ every
fit-visible FULL identity), `A-CORE-DROP`, `A-ALL-DROP` (structural feature
dropout, keep 0.75, rescale x/0.75, per type per mini-batch, same mask for the
whole batch).  Matched arms share every shared-column initial weight and the
batch order; new ALL columns start at 0.

Phase A conditional (only if the pre-registered trigger fires):
`A-CORE-L2`, `A-ALL-L2` with `0.5·0.003·||W_structure||_F²`, no grid.

Phase B: `B-RAW`, `B-DETAIL`, `B-RESOLUTION`, `B-ERASE`.  RAW/DETAIL/RESOLUTION/
ERASE start from the same RAW parameter draw through the exact transform
`W_F^d = W_F^r`, `W_M^d = W_M^r + P_F W_F^r`, `W_C^d = W_C^r + P_M W_M^d`;
the initial function is identical on every fit-visible type (verified).

Phase C: `POINT`, `POINT+PAIR-REAL`, `POINT+PAIR-NULL` on top of the Phase A
reference arm, pair loss weight 0.25, pairs per step 128 (HIV) / 32 (Lipo),
pair forward with dropout disabled, one inference forward at test time.

Recipes (frozen): HIV AdamW lr 1e-3, wd 1e-4, batch 256, clip 5, class-balanced
BCE, 50 epochs, no scheduler, checkpoint = best D_check ROC-AUC (ties earliest).
Lipo AdamW peak 3e-4 → min 1e-5 cosine, 5 warmup epochs, wd 1e-4, batch 64,
clip 5, MSE on fit-standardised target, 240 epochs, checkpoint = best D_check
RMSE.  Fixed reporting epochs: HIV 1/2/5/10/20/50, Lipo 10/30/60/120/240.

## 7. Statistics

Paired scaffold-cluster bootstrap, 1000 draws, seed 0, identical resample for
every contrast.  Primary split = D_check; Official Valid reported separately
(labelled as such).  Different seeds are reported separately; predictions are
never averaged.  Reference-only investment thresholds (not confirmatory tests):
Lipo RMSE ≥ 0.02, HIV AUC ≥ 0.008 with AP not clearly worse, or AP ≥ 0.015 with
no clear AUC loss.

## 8. Gates (must pass before interpreting a mechanism)

Structure projection, parent-count conservation, exact detail reconstruction,
sparse/dense forward parity, sparse/dense gradient parity, RAW/DETAIL initial
prediction equality, mask-strength accounting, RESOLUTION/ERASE equal fine
visible mass, no fine parameters for unseen identities, no Test use.  Results:
`analysis/verification.json`, `analysis/engineering.json`.  A failed gate stops
only the science that depends on it.

## 9. Budget and stop rules

Seed 0 for every core arm; seed 1 only for a positive mechanism that would change
the route.  No λ / dropout / attribute-mask / pair-weight / vocabulary-threshold
scans.  Branch order: Phase A+B core → Phase C minimal REAL/NULL → Phase D
(replication, refined-detail value, selection, refit) → one 50 % data diagnostic
only if it separates explanations.  If by T0+5h no new mechanism shows a real
gain, stop buying experiments, finish the negative analysis and the full-Train
refit of the strongest simple model.

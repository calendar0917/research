# SPDL-v0 — Structural Property Decision Learning (frozen protocol)

Round: `structural-property-decision-learning-v0`
Track: `tracks/structural-sufficiency/`
Reference commit: `9bedb546`
Status: **frozen before any formal fit** (config: `configs/frozen.json`, committed with this file).

---

## 1. Question

The full-graph property is not additive, but the *computation condition* that decides
whether the property exceeds a candidate value may be a sum of independent functions of
real structures:

    H(G,t) = h_0(t) + sum_{s in S(G)} h(s,t) = x(G)^T [ a - sum_j d_j r_j(t) ]

with `H(G,t) > 0` supporting `y > t` and `H(G,t) < 0` supporting `y < t`. The final
prediction is a continuous property, never a class label.

* **Q1** On identical real structure inputs, does letting the decision direction change
  with the candidate value beat a fixed direction?
* **Q2** Does this computation close part of the gap between an independent structural
  computation and a free nonlinear read-out of the same input?
* **Q3** Does any gain come from a changed predicted ordering rather than from
  probability calibration at different thresholds?
* **Q4** Can existing full-graph labels, through structural decision constraints, jointly
  bound an unseen full graph?
* **Q5** Does any of this hold on full graphs composed of low-support structures?

Only full-graph RMSE / root MAE can carry a conclusion. Training fit, threshold AUC,
non-zero structure functions or internal interventions cannot.

## 2. Data, isolation, resources

* Dataset `ogbg-mollipo`, official scaffold split, Train 3360 / Valid 420.
* The only data input is
  `tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (barrier-1 cache: no Test row id, no Test target, no full-dataset label array; see that
  round's `data/manifest.json`). `spdl_data.load_isolated()` re-checks the manifest,
  the split sizes and the absence of any `*test*` member before returning anything.
* The historic 4200-row containers (`lipo_design_cf_v1.npz`, the OGB raw
  `graph-label.csv.gz`, the `lipo_structures.json` *design*) are **not opened**. The
  structure vocabulary is re-enumerated from the isolated rows; only the vocabulary
  *counts* 423 / 1209 and the label-free internal row indices of
  `understandable_structural_knowledge_v0/data/internal_splits.npz` are used as
  identity references.
* **Official Test is never loaded, constructed, predicted, evaluated or counted.**
  `analysis/prepare.json` records the access pattern; `spdl_run.test_isolation_audit()`
  adds a static token audit of this round's code and a row-count assertion.
* CPU only, `<= 8` threads (`spdl_common.limit_threads()`), GPU usage 0. Seed 0.
  Wall-clock target 60 min, hard cap 90 min; Phase B cap 20 min; >= 10 min reserved
  for verification, report and commit.

## 3. Structure input (identical for every arm)

Frozen SKR/USK enumeration (`msds_enum`: attributed connected induced 2/3/4-node
subgraphs and chordless 5/6-cycles, exact typed canonical keys) with the frozen
vocabulary rules COARSE `20/5/256`, FULL `5/3/1024`, and the FULL-parent rule. The
vocabulary is fitted on the 3360 Official Train molecules and must reproduce exactly
**423 COARSE** and **1209 FULL** columns; a mismatch is a hard failure, no structure is
added or removed to hit the number.

    x_s(G) = n_s(G) / sqrt(max(N_G,1))
    x_size(G) = [log(1+N_G), log(1+E_G)]
    x_0 = 1

Column order: `[const, log1p N, log1p E, 423 COARSE, 1209 FULL]` → width 1635.
Each column is divided by the **RMS of its non-zero values inside the fitting range**
(D_fit during selection, full Official Train for the formal refit), no mean subtraction,
no negative clipping, so `x_j >= 0` everywhere. The constant coordinate stays exactly 1.
This is a deliberate change from the historic size standardisation, so no historic
count model is used as a matched control; R and M are refitted on the same input.

Forbidden: Morgan fingerprints, extra descriptors, historic hidden states, supervised
structural embeddings, hand-written chemical rules.

## 4. Decision function and supervision

On the fitting range, `z = (y - mu_fit)/sigma_fit`, `[l,u] = [min z, max z]`.

* 64 equal-width threshold midpoints `t_k = l + (k+0.5)(u-l)/64`.
* supervision `b_ik = 1[z_i > t_k]` from the single real label of graph `i` (not 64
  independent observations).
* 9 equally spaced knots `kappa_0..kappa_8` in `[l,u]` and 8 clipped ramps
  `r_j(t) = clip((t-kappa_j)/(kappa_{j+1}-kappa_j), 0, 1)`.
* `H(G,t) = x(G)^T [a - sum_j d_j r_j(t)]`, `d_j >= 0` elementwise and
  `d_{j,0} >= 1e-4` (constant coordinate), hence `H` is strictly decreasing in `t` and
  the threshold decisions are consistent without a post-hoc isotonic repair.

## 5. Arms

| arm | model |
|---|---|
| **R** | direct ridge on the same input, standardised-label MSE, constant coordinate unpenalised |
| **F** | decision function with `d_{j,s} = 0` for `s != 0` (only the constant coordinate moves) |
| **V** | full decision function, every structure coordinate learns its own `h_s(t)` |
| **M** | `Linear(1635,128)-ReLU-Dropout(.1)-Linear(128,128)-ReLU-Dropout(.1)-Linear(128,1)`, AdamW lr 1e-3 wd 1e-4 batch 128 clip 5, <= 240 epochs |

F is a strict subspace of V. No cross-structure MLP, graph hidden vector or extra head
inside F/V.

## 6. Objective, optimiser, selection

    L = 1/(64n) sum_{i,k} BCEWithLogits(H(G_i,t_k), b_ik)
      + lambda/128 * sum_k || w_struct(t_k) ||_2^2
      + 1e-8 * sum_k || w(t_k) ||_2^2            (stabiliser only)

The `lambda` term is a PSD quadratic form of the **decision function** `w(t)` with the
constant coordinate excluded, so F and V pay exactly the same penalty whenever they
produce the same `w(t)` (a plain truncation of `C^T C` would be indefinite and is not
used). `lambda ∈ {1e-4, 1e-3, 1e-2}`, identical grid for R.

Optimiser: **projected L-BFGS with Armijo backtracking (numpy, float64)** on the
box-constrained convex objective, analytic gradient, central finite-difference verified
(`max|analytic - FD| < 1e-5`). *Deviation from the plan:* `scipy.optimize.lbfgsb` was
measured at a fixed ~86 ms/iteration of Fortran overhead for the 14 715-parameter V
problem (147x the 8 ms cost of the arithmetic, and it stalled with a projected gradient
of 5e-3 while claiming convergence). The objective, bounds, parameterisation and
tolerances are unchanged; the optimiser identity, status, objective, projected gradient
inf-norm, iterations and wall clock are recorded for every fit. `gtol = 1e-6`, with
restarts until `||projected gradient||_inf < 1e-4` or a fixed budget is exhausted.

Parameter selection and refit, exactly as specified:

1. R/F/V fitted on D_fit (2659 rows, historic USK scaffold-group partition; reproduced
   byte-identically and cross-checked against `internal_splits.npz`), scored by the
   reconstructed-property RMSE on D_check (701).
2. M trained on D_fit, epoch chosen by the D_check RMSE.
3. lambda / epoch frozen; scaler, `mu`, `sigma`, `[L,U]`, thresholds and knots
   recomputed on the full Official Train; all arms refitted once.
4. M retrained for the selected epoch count; both update counts are reported.
5. Official Valid is not used for selection, early stopping or any branch decision.
6. Valid labels are read only after `analysis/predictions.npz` is written
   (`analysis/freeze_stamp.json`).

The fixed Train vocabulary used during D_fit/D_check selection is label-free transductive
preprocessing and is disclosed as such. D_check has been used for selection and is **not**
independent generalisation evidence in this round.

## 7. Recovery of the continuous property

* primary: survival-integral mean
  `yhat = mu + sigma [ l + (u-l)/64 * sum_k p_k ]`, `p_k = sigmoid(H(G,t_k))`;
* secondary (F/V): exact piecewise-linear root of `H(G,z) = 0` on `[l,u]`, clamped to
  the endpoint when the root leaves the training range, with the clamp fraction reported.

Every model reports raw metrics, metrics after clipping to the training label range, the
Valid out-of-range fraction and the clipping error floor
`sqrt(mean(max(0, L-y, y-U)^2))`. The main conclusion may not switch between the mean,
the root and the clipped variant post hoc: **mean-integral RMSE is the primary metric,
root MAE is the mechanism auxiliary**.

## 8. Phase A analyses (no new model)

* Train and Valid RMSE / MAE / Spearman, per-threshold AUC / BCE / Brier and actual
  positive/negative support, equal-weight macro AUC over the 64 thresholds (single-class
  thresholds excluded and counted).
* F/V root metrics and the raw monotonicity violation count (must be 0).
* Parameter counts, fitting and prediction cost.
* 2000 paired bootstrap resamples over Valid molecules and over Valid scaffolds
  (explicitly not seed stability).

**Decision-geometry diagnostics (Q3).** On the Valid design, `Z_ik = H(G_i,t_k)`,
column-centred: numerical rank, best rank-1 residual energy fraction, the maximum
common-shift deviation (`0` iff the implied molecule ordering is threshold-invariant),
threshold-to-threshold ordering agreement, per-threshold AUC gain of V over F, and the
fraction of molecule pairs whose ordering actually changes at each threshold. A rank>1
V coefficient matrix alone is not evidence.

**Support strata.** Literal protocol partition by the real FULL-type support in the 3360
Train molecules: `high` (all appearing FULL types have >= 10 Train molecules), `low`
(some support 5–9, no OOV), `unseen` (some real FULL type outside the Train vocabulary),
OOV determined from the enumeration, never from zero counts in the design matrix. The
label-free structure audit (see `analysis/prepare.json`) shows that **all 420 Valid
molecules carry at least one real OOV FULL type**, so the literal partition is degenerate
by construction. *Declared before any fit:* a supplementary label-free stratification is
reported alongside it — in-vocabulary minimum support `>= 10` vs `< 10`, and OOV-count
terciles — with groups `n < 30` marked `INSUFFICIENT_SUPPORT`. The supplementary strata
are descriptive and cannot carry the gate.

## 9. Phase B: cross-graph joint decision evidence (no training)

* thresholds: Train raw `q25, q50, q75`; guard band `eps = 0.1 sigma_Train`; hard
  constraints `b_i^T w >= 1` with `b_i = sign(y_i - t) x_i` for `|y_i - t| > eps`
  (conflicting items are never deleted and the band is never widened).
* `m_t = min ||w||_1` (with `w = w+ - w-`); if infeasible → `INCONSISTENT_THRESHOLD_SPACE`
  and no fake evidence for that threshold. Otherwise `R_t = 2 m_t` and
  `W_t = {w : b_i^T w >= 1, ||w||_1 <= R_t}` (the norm bound is an *extra assumption*).
* 32 target graphs from Official Valid by fixed `sha256(round_id | graph_id)`, using only
  the id and the structure — never the label.
* for each target and each direction `q = +x_Q`, `q = -x_Q`:
  `max_{lambda>=0, r>=0} sum lambda_i - R_t r` s.t. `|q - sum lambda_i b_i|_inf <= r`; the
  bound `sum lambda_i - R_t ||q - sum lambda_i b_i||_inf` is recomputed from the returned
  lambda independently and is only recorded when it exceeds `1e-6`.
* `both sides certified` or an unverifiable feasibility witness ⇒ numerical error, stop
  Phase B and report it.
* coverage is always reported over the full 32x3x2 denominator; `UNSOLVED` is never
  counted as undetermined.
* certificates are frozen (`joint_certificates_frozen.json`) before Valid labels are read.

## 10. Frozen decision rule

**P** (all five): Valid RMSE improvement of V over F `>= 0.03`; over R `>= 0.02`; V not
worse than M by more than `0.03`; V root MAE better than F; V macro AUC better than F by
`>= 0.005`. Paired bootstrap intervals are reported; wide intervals make the result
exploratory rather than confirmatory.

**C** (all three): at least 20 certificates, at least 15 distinct target graphs, and
`>= 90%` accuracy on the decided samples outside the guard band.

Route labels: `PROPERTY_DECISION_MECHANISM_PROMISING` (P and C),
`PREDICTIVE_GAIN_WITHOUT_JOINT_EVIDENCE` (P only),
`JOINT_EVIDENCE_WITHOUT_PREDICTIVE_GAIN` (C only),
`NO_SUPPORTED_DECISION_MECHANISM` (neither, core analysis valid),
`INSUFFICIENT_OR_INVALID` (isolation, engineering check, convergence or LP completion
insufficient). P and C are always reported separately. No automatic extension.

## 11. Engineering controls (run before the formal fit)

`S1` fixed-direction positive control (exact analytic weights, F recovers the shared
direction, V contains F); `S2` non-additive `y=(a+2b)/(1+b)` positive control (labels not
additive, analytic decision function independently computable, V decision + root exact,
F threshold-invariant while the true ordering is not) — synthetic only, never entering
the MolLipo design; `S3` XOR negative control (single-threshold L1 space infeasible);
`S4` joint-evidence verification (`x_Q = 2x_A - x_B` certified positive, an undetermined
target not certified, witness `w in W_t` re-checks the bound); `S5` generic checks
(relabelling/row-order invariance, analytic gradient, monotonicity, root residual,
survival-integral recomputation, BCE recomputation, independent enumeration counts,
Test-access audit). A core failure stops the corresponding analysis.

## 12. Deliverables

`PROTOCOL.md`, `configs/frozen.json`, `code/`, `REPORT.md`, `analysis/verification.json`,
`analysis/main_metrics.csv`, `analysis/threshold_metrics.csv`,
`analysis/support_metrics.csv`, `analysis/decision_geometry.json`,
`analysis/joint_certificates.json`, `analysis/provenance.json`, `analysis/compute.json`,
`analysis/decision.json`, plus the frozen predictions, per-model parameters and row ids.

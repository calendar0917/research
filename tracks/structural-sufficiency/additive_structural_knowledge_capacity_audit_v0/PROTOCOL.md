# PROTOCOL — Additive Structural Knowledge Capacity Audit v0

Round ID: `additive-structural-knowledge-capacity-audit-v0` · seed 0 · parent track
`structural-sufficiency` · direct predecessor `task_dependent_structural_sufficiency_v0`
(commit `46d2e353`). This document is the pre-registered design of the round and is
mirrored machine-readably in `configs/frozen.json`, which was written before any new
fit. Nothing below was changed after results were seen; post-hoc material is labelled
as such in `REPORT.md`.

## 0. Question and bounds

How much of the additive structural model's disadvantage on fine Lipo prediction is
caused by (i) neural optimisation, (ii) contribution dropout (a regularisation on the
*squared contribution*), (iii) the capacity of independent univariate structural
functions, (iv) the additive function space itself, and (v) the resolution of the
supervision target? The round measures capacity ceilings rather than training bigger
models.

Hard bounds (all actually respected, see `analysis/provenance.json`):

* only ogbg-mollipo, seed 0; no new dataset, no new vocabulary, no new structural /
  relational / context feature, no HIV or ZINC work, no SRSR collision work;
* no new GINE, no new structural representation model, no capacity ladder, no
  hyper-parameter or knot search beyond the single fixed ADD-4 / ADD-16 pair and the
  fixed effective-df grid `{100, 300, 600, 1000, 1500}`;
* every new fit uses D_fit only; D_check is the primary held-out diagnostic but has
  been inspected in earlier rounds and is **not** an independent blind test; official
  Valid is supportive only; Test is reported and never used;
* ridge df/λ is selected inside D_fit (3 frozen scaffold folds) and never on
  D_check/Valid;
* CPU only, 8 BLAS/torch threads, 0 A100·h;
* stop order if time runs short: (1) extra case plots, (2) MLP-FINE, (3) the joint
  kernel arm. None had to be dropped.

## 1. Frozen assets (verified in Phase 0)

| asset | identity |
|---|---|
| CHECK NORM design | `understandable_structural_knowledge_v0/data/lipo_design_cf_fitvocab_v1.npz`, sha256 `93295bfe…12707`; 411 COARSE + 1116 FULL + 2 size = 1529 columns |
| internal split | `understandable_structural_knowledge_v0/data/internal_splits.npz`, sha256 `6cf3d0e8…0c6`; D_fit 2659 / D_check 701, frozen `lipo_fold` 3-fold scaffold grouping |
| frozen ADD checkpoints | `task_dependent_structural_sufficiency_v0/runs/A-Q2/A-Q2.pt` (sha256 `238c7f4d…f3ec2`), `runs/A-CONT/A-CONT.pt` (sha256 `db7410bd…da49b`), together with their `*_predictions.npz` |
| frozen MLP / GINE references | TDSS `M-Q2`, `M-CONT`, `G-Q2`, `G-CONT` predictions |
| targets | Q2 = D_fit interval mean at q50 = 2.38 (reps 1.2277986476333582 / 3.1598192771084337); CONT = y; Q4 not re-analysed this round; `R_FINE = y − T_Q2(y)` |

Phase-0 gates (all must pass before any dependent analysis): design identity,
integer-count recovery, label/row-ID alignment, parameter count and active mask,
per-column additive closure, checkpoint→prediction reproduction, recomputation of the
quoted TDSS metrics, the actual dropout implementation, float32-vs-float64 impact, and
scaffold grouping of the frozen folds. A failed gate stops the dependent analysis.

## 2. Phase A — frozen-knot direct solves

For A-Q2 and A-CONT the learned knots are frozen. The per-column basis is
`[x, h_1..h_4]`, `h_k = relu(x−t_k) − relu(−t_k)`; each column is whitened by
`G_s^{-1/2}` so the penalty acts on the full contribution `f_s`, not on single hinges.

* `FROZEN` — checkpoint prediction.
* `FIXED-OLS` — least squares on the frozen-knot additive design, intercept
  unpenalised, symmetric eigendecomposition of the projection kernel with pre-declared
  relative rank tolerances 1e-10 and 1e-8.
* `FIXED-DROP-OPT` — exact minimiser of the contribution-dropout expected objective
  `J = mean((y−b−Σ_s f_s)²) + p/(1−p)·Σ_s mean(f_s²)` with `p = 0.1`, i.e. ridge with
  `λ = 1/9` on the whitened per-column basis. Bias is never dropped; the historical
  AdamW decoupled weight decay is *not* claimed to be identical to this quadratic.

Reported: D_fit / D_check / Valid MSE, RMSE, MAE, native skill, output std, expected
`J` for every arm, contribution amplitude distributions, kernel rank, conditioning and
solver residuals. These are fixed-function-space diagnostics, not new generalising
models.

## 3. Phase B — saturated additive space (train-only ceiling)

Saturated univariate indicators (baseline value dropped: 0 if observed, else the
smallest value) with a shared intercept, on three coordinate systems: `SAT-NORM`
(structure values `count/√N`, size terms standardised), `SAT-RAWCOUNT` (raw integer
counts, same size terms), `SAT-SIZE` (the two size terms only). `INIT4` is the shared
4-knot basis. Value identity is checked under the stored float32 input, float64
`count/√N`, and the exact rational identity `c²/N`. Numerical rank is reported at
relative kernel-eigenvalue tolerances 1e-10/1e-8/1e-6 (with the equivalent design
singular-value tolerance `√t`); unstable rank is reported as an interval. No held-out
performance of any saturated design is reported as a model result.

## 4. Phase C — practical high-capacity additive ridge (ADD-4 / ADD-16)

Same 1529 input columns, no interactions. Per column `x` plus hinges; knots are input
quantiles of the non-zero training values (ADD-4: 25/50/75/90; ADD-16: `j/17`,
duplicates and identically-zero hinges removed). Each surviving basis function is
scaled by its **support-RMS** (RMS over its non-zero training entries — the SKC-v0
primary reading); duplicates are removed inside a column only; `f_s(0)=0`. Kernel ridge
`K_A = B Bᵀ`, centred, unpenalised intercept. df = `Σ e_i/(e_i+λ)` on the centred
training kernel. 3-fold frozen scaffold CV inside D_fit; per fold the size scaler,
knots, basis scales and λ are refit, and the Q2 threshold/representatives are
recomputed on fold-train (used for that fold's training *and* evaluation); the full
D_fit model uses the frozen TDSS threshold/representatives. The CHECK vocabulary is
fixed on all of D_fit, a disclosed label-free transductive preprocessing step. df is
selected by the mean of `fold-val native MSE / fold-train target variance`, per model
and per target; comparisons across models are restricted to commonly feasible df.

## 5. Phase D — joint cross-column computation (optional arm, executed)

`K_cross = 0.5·[(ZZᵀ)^⊙2 − (Z^⊙2)(Z^⊙2)ᵀ]` with `Z` the support-RMS-scaled NORM matrix
(both size features included, disclosed). Verified against an explicitly built `s<t`
product design and for the absence of `s=t` terms. `K_J = normalize(K_A16) +
normalize(K_cross)` (centred trace normalisation, fixed weight 1, no scan). Same folds,
targets, solver and df grid as Phase C.

## 6. Phase E — supervision resolution

`C = T_Q2(y)`, `R = y − C`, orthogonality verified on D_fit (and reported elsewhere).
For ADD-4, ADD-16 and ADD+JOINT the **CONT-selected** operator is applied separately to
`C`, `R` and `y`; `H(y) = H(C) + H(R)` is verified numerically. The Q2-target model with
its own df stays a separate model. Error decomposition keeps the cross term. One fixed
neural trajectory `MLP-FINE` (TDSS MLP, same recipe/seed/init/batch order, target `R`,
checkpoint selected on official Valid R-RMSE, all splits evaluated every epoch) tests
whether a joint model has residual-prediction ability the additive space lacks.

## 7. Statistics

Primary split D_check, supportive Valid; paired scaffold bootstrap, 1000 draws, seed 0,
one shared draw for all models and differences; 95% percentile CI; native skill
`1 − MSE(model)/MSE(constant D_fit target mean)`; raw logD units for every metric. A CI
crossing zero is not evidence of equivalence, and a single seed is not training
replication. Practical improvement reference for this round: 0.02–0.03 logD RMSE
(a reference, not a significance threshold).

## 8. Labels (multiple may hold; none is forced)

`OPTIMISATION_HEADROOM`, `CONTRIBUTION_REGULARISATION_LIMIT`,
`UNIVARIATE_CAPACITY_LIMIT`, `ADDITIVE_INTERPOLATION_WITHOUT_TRANSFER`,
`EMPIRICAL_ADDITIVE_EXPRESSIVITY_LIMIT`, `JOINT_FUNCTION_INCREMENT`,
`FINE_RESIDUAL_DIFFICULTY`, `NO_CLEAR_MECHANISM`.

## 9. Deliverables

`PROTOCOL.md`, `configs/frozen.json`, `REPORT.md`, `NEXT_DIRECTION.md`,
`analysis/{verification,fixed_knot_solver_metrics,solver_objective_diagnostics,
saturated_additive_space,value_support_statistics,ridge_cv_curves,main_metrics,
paired_contrasts,calibration_diagnostics,fine_residual_decomposition,provenance}.*`,
saved CV folds, knots, basis identities and scales, kernel/solver configs, effective
df, predictions, dual coefficients, ranks/tolerances, resource use and deviations, at
most four figures, a reproducer entry point and a git commit.

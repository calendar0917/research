# SPDL-v0 — Structural Property Decision Learning (report)

Round: `structural-property-decision-learning-v0` · protocol: [`PROTOCOL.md`](PROTOCOL.md) ·
config: [`configs/frozen.json`](configs/frozen.json) · frozen before any formal fit at commit
`acd29000` · final artifacts at the commit that adds this report (see §10).

Formal run: CPU only, 8 threads, 0 GPU, `analysis/run_all.log`, **1339.5 s wall (22.3 min)**,
of which Phase B used its full 20-minute cap. Seed 0. D_fit 2659 / D_check 701 reproduced
byte-identically from the historic USK partition (`identical_to_historic_internal_splits: true`).

---

## 0. Answers to Q1–Q5 (first page)

**Q1 — Does letting the structural decision direction change with the candidate value beat a
fixed direction, on identical real structure inputs?**
**No.** On Official Valid (420 graphs) the variable-direction arm V is *worse* than the
fixed-direction arm F on every mechanism metric: RMSE 0.772008 vs 0.771532
(**V−F = +0.00048**, paired bootstrap 95% CI [−0.0306, +0.0329]), root MAE 0.604167 vs
0.599662 (**+0.00450**), macro AUC over the 64 thresholds 0.888588 vs 0.904040
(**−0.01545**, CI [−0.0322, +0.0012], V better at only 17 of 60 usable thresholds).
The direction change is real (see §3) but it does not pay.

**Q2 — Does this computation close part of the gap between an independent structural
computation and a free nonlinear read-out?**
**Not by the decision mechanism.** V is 0.0068 better than the same-input MLP M
(0.772008 vs 0.778813, CI [−0.0493, +0.0331]) and 0.0157 better than the direct ridge R
(0.787688, CI [−0.0376, +0.0044]) in Valid RMSE — but the *fixed-direction* arm F is better
than both of them (0.771532) and better than V, while V's advantage over R is smaller than
the frozen 0.02 margin. So the improvement that exists is attributable to threshold-conditioned
decision learning with a **shared** direction, not to independent per-structure functions of
the candidate value. The observed order is F < V < M < R on Valid RMSE but M < F < V < R on
Train RMSE (0.2707 < 0.4726 < 0.5513 < 0.5680), i.e. the MLP's in-sample advantage does not
transfer.

**Q3 — Does any gain come from a changed predicted ordering rather than threshold-wise
probability calibration?**
**Calibration only, and even that does not survive as ranking.** V attains a *lower* BCE
(0.234402 vs 0.239494) and Brier (0.071734 vs 0.072191) than F at the same thresholds, while
its ranking is *worse* (macro AUC −0.01545; 14.7% of Valid molecule pairs are reordered per
threshold but the reordering is net harmful). By the pre-registered rule this is classified as
`probability/calibration gain only` (`decision_geometry.json → ranking_vs_calibration`).

**Q4 — Can existing full-graph labels, through structural decision constraints, jointly bound
an unseen full graph?**
**No usable joint constraint was found.** In the 1635-dimensional non-negative structure
space, the hard-constraint system `b_i^T w ≥ 1` is **infeasible at the Train median
(`INCONSISTENT_THRESHOLD_SPACE`)** and feasible at q25/q75 only with an enormous L1 norm
(m_t = 1222.1 → R_t = 2444.2; m_t = 155998.7 → R_t = 311997.4). With those bounds, **0 of 80
solved certificate problems** (planned 192; q25 64/64, q75 16/64 before the 20-minute cap,
q50 0/64 by infeasibility) returned a positive lower bound above 1e-6. Gate **C = false**;
coverage over the full planned denominator is 0/192, 112 problems unattempted due to the cap
(disclosed, no extra resources spent).

**Q5 — Does any of this hold on full graphs composed of low-support structures?**
**No practical value.** The literal protocol partition is degenerate on MolLipo: **all 420
Valid molecules contain at least one real FULL type outside the frozen Train vocabulary**, so
`high`/`low` are empty and `unseen` = 420 (`INSUFFICIENT_SUPPORT` for a meaningful contrast).
In the pre-declared supplementary strata: min in-vocabulary support ≥ 10 (n = 298) → F 0.7512 /
V 0.7539 (V−F **+0.0027**); min support 5–9 (n = 122) → F 0.8190 / V 0.8144 (V−F **−0.0046**).
The differences are an order of magnitude below their bootstrap intervals, the low-support
group is absolutely worse for every arm, and the OOV-count terciles are non-monotone
(V−F = −0.0196 / +0.0674 / −0.0449).

**Route: `NO_SUPPORTED_DECISION_MECHANISM`** (P false, C false, core analysis valid).
Absolute position: V is **0.1424 RMSE worse than L-COMMON seed0 (0.629572)**, i.e. ~22.6%
relatively worse. This round does not approach, let alone exceed, the current MolLipo
coordinate; no new training is authorised by this result.

---

## 1. What was actually computed

* **Input** — the physically isolated `mollipo_train_valid_v1.npz` (3360 Train + 420 Valid,
  no Test row, no Test target, no full label array). Test was never loaded, enumerated,
  predicted or evaluated; `analysis/verification.json → test_isolation` audits every data
  access expression in the round (8 accesses, none outside the isolated cache / this round's
  own artifacts) and the row count of the design cache (3780).
* **Structures** — frozen SKR/USK `msds_enum` enumeration with the frozen COARSE `20/5/256`,
  FULL `5/3/1024` and FULL-parent rules, fitted on the 3360 Train molecules: **423 COARSE and
  1209 FULL columns exactly** (`analysis/prepare.json`), 6.7 s enumeration with 8 workers.
  Design width 1635 = `[1, log1p N, log1p E, 423 COARSE, 1209 FULL]`, all entries ≥ 0,
  per-column RMS of the non-zero values inside the fitting range, no centring, no clipping.
* **Arms** — R (ridge, λ = 1e−2), F (fixed direction, λ = 1e−4), V (variable direction,
  λ = 1e−3), M (MLP, epoch 13 of ≤ 240). λ/epoch chosen on D_check only
  (`analysis/model_info.json`); compliance: 1643 / 1643 / 14 715 / 226 049 parameters.
* **Recovery** — primary: survival-integral mean; auxiliary: exact piecewise-linear root.
  F/V monotonicity violations: **0 / 3360** raw threshold edges (min decrease per step 1.95 and
  0.50), root residual ≤ 1.8e−15, root clamps: F 2 above / 1 below, V 0 / 0.

| Valid (n = 420) | R | F | V | M |
|---|---|---|---|---|
| RMSE (mean integral, **primary**) | 0.787688 | **0.771532** | 0.772008 | 0.778813 |
| MAE | 0.616754 | 0.598571 | 0.603806 | 0.597864 |
| Spearman | 0.7457 | 0.7441 | 0.7557 | 0.7478 |
| root RMSE / root MAE (F, V) | – | **0.774565 / 0.599662** | 0.778586 / 0.604167 | – |
| macro AUC (60 usable / 4 single-class) | 0.898851 | **0.904040** | 0.888588 | 0.899964 |
| mean BCE / Brier | 0.324596 / 0.093316 | 0.239494 / 0.072191 | **0.234402 / 0.071734** | 0.321061 / 0.092395 |
| Train RMSE | 0.567982 | 0.472618 | 0.551251 | 0.270714 |

No Valid label lies outside the training range `[−1.5, 4.5]`, so the clipping variant and the
clipping error floor are both 0 for every arm (`main_metrics.csv`); the raw and clipped
metrics coincide and the conclusion cannot be produced by a clipping choice.

## 2. Observations vs assumptions vs competing explanations

**Observed.** (i) F is a strict subspace of V and V's objective is always below F's at the same
λ, so the direction change is genuinely exploited by the *training* criterion. (ii) V's
threshold-wise probability quality (BCE, Brier) is better than F's. (iii) V's ranking, root and
continuous reconstruction are worse. (iv) The threshold-decision arms (F, V) are better than the
direct ridge under the required non-negative input, and the MLP is better in-sample but not
out-of-sample. (v) The hard-constraint decision space at the median label is empty.

**Mathematical assumptions (not proved by the labels).** (i) `W_t = {w: b_i^T w ≥ 1,
‖w‖₁ ≤ 2m_t}` is only *one* bounded candidate space; the L1 bound is an extra assumption, and
its huge values at q25/q75 make it nearly vacuous — so "no certificate" is evidence about this
space, not about all linear decision functions. (ii) The ramp basis represents the linear
threshold function `−t` exactly (verified to 3e−15 in S1/S2), so the negative result is not a
basis artefact. (iii) The survival-integral mean approximates the conditional mean over
`[L, U]`; the root leaves the fitted range for only 3 of 420 Valid graphs (F: 2 above, 1 below;
V: 0), so neither functional is distorted by clamping and the mean integral is the metric the
gates use.

**Competing explanations.** The F/V difference (+0.0005) is far inside its bootstrap interval,
so "V and F are equivalent in prediction" is equally consistent with the data; the *only* claim
this round supports is that V does not exceed F by anything like 0.03. The absolute level
(~0.77 Valid RMSE) is dominated by the required non-negative, non-centred input: every arm is
0.14–0.16 worse than L-COMMON, so nothing here is a statement about the historic architecture
line. The MLP's Train RMSE 0.27 vs Valid 0.78 is a capacity/variance effect of 2 659 training
rows, not evidence about its computation class.

## 3. Is the direction change real? (Q1/Q3 mechanism check)

`analysis/decision_geometry.json` (Valid, column-centred `Z = H(G,·)`):

| diagnostic | F | V | R | M |
|---|---|---|---|---|
| numerical rank of centred `Z` | 1 | 9 | 1 | 1 |
| best rank-1 residual energy fraction | 0.000 | 0.115 | 0.000 | 0.000 |
| max common-shift deviation | 1.8e−13 | 11.94 | 4.9e−14 | 4.9e−14 |
| threshold-ordering agreement (lag 8, mean/min Spearman) | 1.000/1.000 | 0.970/0.945 | 1/1 | 1/1 |

F's implied molecule ordering is *exactly* threshold-invariant (the common-shift deviation is
machine zero, as required by its parameterisation); V's is not. V reorders **14.7%** of the
87 990 Valid molecule pairs per threshold on average, and its per-threshold AUC gain is positive
at 17/60 thresholds (mean −0.0155). So the answer to "is the coefficient matrix merely rank > 1"
is no: the ordering genuinely changes — and the change is net harmful. The good BCE/Brier with
bad AUC/RMSE is the textbook signature the protocol asks to report as calibration, not mechanism.

## 4. Phase B detail (Q4)

| threshold | t (raw) | constraints (band-excluded) | m_t | R_t | state |
|---|---|---|---|---|---|
| q25 | 1.3975 | 3190 (170) | 1222.108 | 2444.215 | feasible, 64/64 problems solved, 0 evidence |
| q50 | 2.3400 | 3105 (255) | – | – | **INCONSISTENT_THRESHOLD_SPACE** |
| q75 | 3.0999 | 3060 (300) | 155998.688 | 311997.375 | feasible, 16/64 solved before the cap, 0 evidence |

Feasibility witnesses re-check to margin ≥ 1 − 1.2e−9 with `‖w‖₁ = m_t` and 614 / 580 active
coordinates (`witness_recheck_pass: true`), so the huge norms are real solutions of the stated
system, not solver garbage. Every certificate bound was recomputed from the returned λ
independently, and additionally checked against the frozen B2 witness (`witness_q_dot_w ≥
bound`), and no evidence survived. Because `R_t` is so large, the statement "for all w in W_t"
is nearly vacuous *in the wrong direction* (a larger R makes a certificate harder), which is the
substantive finding: the constraint set that the Train labels impose is barely feasible, so the
bounded decision space carries no certified information about unseen graphs. Conflict samples
were never deleted, the guard band was never widened, no structural variable was added, and no
prediction evidence was fabricated for the infeasible threshold.

## 5. Support strata (Q5)

`analysis/support_metrics.csv`. Enumeration-based FULL-type buckets for the Train vocabulary:
1209 kept, 3040 dropped by the per-family cap, 8750 below the support/scaffold rule, 0 without a
COARSE parent, 12 999 distinct types seen in Train, 1413 types (1723 instances) genuinely
Train-unseen — and every Valid molecule sees 3.6 genuinely unseen and 46.6 truncated FULL types
on average, which is why the literal three-way partition collapses.

## 6. Bootstraps (not seed stability)

2000 paired resamples of the 420 Valid rows (`decision_geometry.json → bootstrap`). Valid
scaffolds are **all distinct** (420 clusters), so the scaffold-cluster resampling coincides with
the molecule-level one; this is reported rather than papered over.

| difference (Valid) | point | 95% CI |
|---|---|---|
| RMSE V − F | +0.00048 | [−0.0306, +0.0329] |
| RMSE V − R | −0.01568 | [−0.0376, +0.0044] |
| RMSE V − M | −0.00680 | [−0.0493, +0.0331] |
| root MAE V − F | +0.00450 | [−0.0222, +0.0328] |
| macro AUC V − F | −0.01545 | [−0.0322, +0.0012] |

Every interval is wide relative to the frozen margins; per the protocol the result is
**exploratory**, not a confirmatory finding.

## 7. Engineering controls

`analysis/verification.json` → `synthetic_controls_all_pass: true`
(`verification.json → holds: true`). S1: exact analytic decision function recovered to
2.7e−15, F recovers the shared direction (cos 0.9996), V contains F to 0.0. S2:
`y=(a+2b)/(1+b)` reproduced with exact analytic coefficients (7e−15), sign accuracy 1.0, root
error 4.4e−16, F ordering threshold-invariant (5.6e−13) while the true ordering is not
(14.5); synthetic only, never used in the MolLipo design. S3: XOR single-threshold L1 space
infeasible (HiGHS status 2). S4: `x_Q = 2x_A − x_B` certified, its opposite side certified,
the zero target undetermined, witnesses satisfy the bound. S5: column/row permutation
invariance 5e−15/0, analytic-vs-FD gradient 2.2e−10 (V, 10 probes), monotonicity 0 violations,
root residual 8.9e−16, survival-integral and BCE recomputation 9e−16/0. Independent
enumeration counts match the historic 423/1209 without opening any 4200-row container.

## 8. Deviations (all disclosed, none changes the frozen question)

1. **Optimiser.** `scipy.optimize.lbfgsb` was measured at a fixed ~86 ms/iteration of Fortran
   overhead for the 14 715-parameter V problem (147× the 8 ms arithmetic cost) and stalled with
   ‖projected gradient‖∞ = 5e−3 while reporting convergence. A projected L-BFGS with Armijo
   backtracking (numpy, float64) with the same objective, bounds, parameterisation and
   tolerances replaced it; every fit records status, objective, projected-gradient norm,
   iterations and wall clock. A **post-hoc** sensitivity run (8 min, `analysis/
   convergence_sensitivity.json`, frozen predictions untouched) drove V's objective from
   0.190730 to 0.189341 (‖pg‖∞ 5.7e−5) and changed its Valid RMSE by −0.0010; F was already
   converged (Δ 8e−6). The V−F ordering is unchanged (+0.00053 instead of +0.00048).
2. **Frozen V refit stopped on the relative-decrease criterion** with ‖pg‖∞ = 8.7e−4 (below the
   1e−3 acceptance used for `convergence_ok`); the sensitivity run above bounds the residual
   effect at ≈0.001 RMSE.
3. **Support partition.** The literal `high/low/unseen` partition is degenerate (all Valid
   molecules have OOV FULL types). The label-free supplementary strata were declared in
   `PROTOCOL.md` before any fit and carry only descriptive weight.
4. **Phase B cap.** The LP stage used its full 20 minutes (1219 s); 112 of 192 planned problems
   were never attempted and are reported as such, with the full denominator. No additional
   resources were spent after the cap, and the q75 LP ordering was not re-planned with hindsight.
5. **Reporting corrections made after the run, from frozen artifacts only (no refit, no LP
   re-solve):** (a) the first pass crashed *after* the freeze on an analysis wiring bug (H
   matrices not passed for F/V) and was re-executed identically — every fit is deterministic;
   (b) `root_clamp` mixed standardised and raw units and is corrected in
   `verification.json`; (c) Phase B coverage/attempt accounting was recomputed from
   `joint_certificates_frozen.json` to add the attempted-vs-planned block.

## 9. Limitations to keep in mind

* **Structure input** (dominant): the frozen 1209-type FULL vocabulary covers ~46% of the
  observed real FULL types, and 47% of a molecule's types are outside it. The non-negative,
  non-centred design required by this round is 0.14 behind the historic coordinate, so absolute
  numbers say nothing about L-COMMON.
* **Shape restriction**: only 8 piecewise-linear directions per threshold gap and a single
  global monotone constant term; the model cannot express a structure whose effect changes sign
  *within* one interval.
* **Norm assumption**: the Phase B conclusion is conditional on `‖w‖₁ ≤ 2m_t`, and `m_t` is so
  large at q25/q75 that the bound carries almost no information; the infeasibility at q50 is
  unconditional.
* **Sample support**: D_check (701) was used for selection and is not independent evidence;
  Official Valid (420) is the only fresh sample, and its scaffolds are all distinct.
* **Numerical optimisation**: V is a 14 715-parameter convex problem solved to ‖pg‖∞ ≈ 1e−3,
  with the residual effect bounded at ≈0.001 RMSE by the sensitivity run.
* **Single seed, single dataset, single split**; no seed stability is claimed and none of the
  bootstrap intervals measure it.

## 10. Reproduce

```bash
cd tracks/structural-sufficiency/structural_property_decision_learning_v0/code
python spdl_prepare.py     # isolated enumeration + design cache + prepare.json  (~15 s)
python spdl_run.py         # checks -> fit -> Phase A -> Phase B -> decision      (~22 min)
python spdl_synth.py       # standalone S1-S5 re-check (optional)
# post-hoc only (not part of the frozen result):
#   /tmp/conv_sens.py logic is archived as analysis/convergence_sensitivity.json
```

Formal run identifier: `analysis/run_all.log`, `analysis/freeze_stamp.json`
(predictions frozen at 102.0 s, before any Valid label is read).
Frozen predictions + per-model parameters + row ids:
`analysis/predictions.csv` (all 3780 rows: `row_id`, split, label, the four frozen
mean-integral predictions and the two root predictions), `analysis/decision_weights_F_V.csv`
(the complete `a` and `d_0..d_7` weight blocks for F and V, 15 980 non-zero entries),
`analysis/model_mlp.pt` (MLP state dict, 226 049 parameters), `analysis/model_info.json`
(selection scans, fit contexts, thresholds, knots). The `.npz` mirrors
(`predictions.npz`, `model_params.npz`) are kept locally because the repo ignores `*.npz`; the
CSVs are the committed, byte-for-byte reproductions of the same numbers.
`analysis/joint_certificates_frozen.json` was compressed after the run (every per-problem
certificate number is kept; the long λ-support listings are truncated to the top 10 entries
because no certificate reached the `EVIDENCE` verdict — disclosed in the file itself).

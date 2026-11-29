# REPORT — Additive Structural Knowledge Capacity Audit v0

Round `additive-structural-knowledge-capacity-audit-v0` · seed 0 · CPU only, 0 A100·h ·
wall clock ≈ 35 min end to end, ≈3.6 min of compute for a full re-run (target 60–90,
hard 120) · predecessor
`task_dependent_structural_sufficiency_v0` @ `46d2e353`.

Everything below is computed by `code/phase0_verify.py`, `code/phaseA_fixed_knots.py`,
`code/phaseB_saturated.py`, `code/phaseC_ridge.py`, `code/phaseD_joint.py`,
`code/phaseE_decompose.py`, `code/phaseE_mlp_fine.py`, `code/sensitivity_scaling.py`,
`code/aggregate.py`, `code/provenance.py`, `code/final_verify.py`. All 14 Phase-0 gates
and all 19 delivery gates pass (`analysis/verification.json`, `all_pass = true`). Units are original logD
(or the arm's native target, stated explicitly). D_check is the primary held-out
diagnostic but is not an independent blind test.

---

## 0. One-paragraph answer

The trained ADD is **not** limited by its univariate function shape, by the additive
form, or by an inability to fit D_fit. On D_fit the frozen-knot design can interpolate
(least squares MSE 0.0014 against the checkpoint's 0.2807), and even a saturated
indicator additive space on the same 1529 coordinates reaches a MSE floor of 0.00066,
far below what the trained MLP (0.0841) or GINE (0.0514) achieve in-sample. Every
attempt to move the additive model closer to its in-sample optimum (direct solve,
dropout-expected optimum, 16 instead of 4 hinges, cross-column products) **degrades**
held-out prediction, and the richer univariate basis is significantly worse than the
4-knot one. What survives is a roughly 0.08–0.13 native-skill advantage of the MLP over
the *best* additive ridge, concentrated in the fine (within-Q2-bin) part of the target,
which no additive variant recovers. The mechanism supported by this round is
`ADDITIVE_INTERPOLATION_WITHOUT_TRANSFER` with a beneficial
`CONTRIBUTION_REGULARISATION_LIMIT`, and `FINE_RESIDUAL_DIFFICULTY`.

---

## 1. Phase 0 — what was actually verified

| gate | result |
|---|---|
| NORM design identity (counts/√N, D_fit size scaler, D_fit size stats) | max abs diff 0 vs the SKR design used by the checkpoints |
| integer count recovery from stored NORM values | max error 0 (exact), 250 274 non-zero entries in D_fit |
| labels / row IDs | predictions' `raw_y` equals the OGB logD vector exactly; D_fit hash matches TDSS |
| frozen ADD parameters | 13 762 state_dict entries, 1 529 active columns, float32 knots |
| additive closure | per-column contributions sum to `forward − bias` to 6e-8 |
| checkpoint → prediction reproduction | max abs error 5.96e-7 (float32), 6.03e-7 (float64) |
| float32 vs float64 | max prediction difference 5.1e-7 → the float64 diagnostics are numerically equivalent |
| quoted TDSS metrics | reproduced to <1e-6; Q2 skill gap 0.0573 (quoted 0.057) |
| contribution dropout | `Fn.dropout` on the per-column contribution only, p = 0.1, inverted scaling; bias never dropped; empirical variance ratio 1.0004 |
| frozen folds | 3 scaffold-grouped folds 886/886/887, zero scaffolds spanning folds |

Note on that last item and on amplitude: the ADD-CONT prediction std on D_check is
0.772 of the CONT target std and the ADD-Q2 prediction std is 0.647 of the *Q2 target*
std (0.621 vs 0.960). That is not itself evidence of under-fitting (§5 shows the gap
survives scale correction).

## 2. Phase A — fixed learned knots: optimisation and dropout headroom

Frozen-knot basis, per-column Gram-whitened so the penalty acts on the whole
contribution; intercept never penalised.

| arm | D_fit MSE | `Σ_s‖f_s‖²` | expected `J` | df | D_check RMSE | D_check skill | Valid RMSE |
|---|---|---|---|---|---|---|---|
| Q2 FROZEN | 0.3580 | 588 | 0.383 | 2659 | 0.8135 | 0.291 | 0.7834 |
| Q2 FIXED-OLS (rtol 1e-10) | 0.0088 | 1.2e6 | 51.0 | 2589 | 34.6 † | −1284 † | 40.0 † |
| Q2 FIXED-OLS (rtol 1e-8) | 0.0089 | 4.2e5 | 17.8 | 2586 | 19.5 † | −405 † | 24.2 † |
| Q2 FIXED-DROP-OPT | 0.0713 | 1293 | **0.125** | 1793 | 1.724 | −2.19 | 1.800 |
| CONT FROZEN | 0.2807 | 956 | 0.321 | 2659 | 0.8079 | 0.565 | 0.8609 |
| CONT FIXED-OLS (rtol 1e-10) | 0.0014 | 1.3e6 | 52.7 | 2596 | 42.2 † | −1183 † | 32.5 † |
| CONT FIXED-OLS (rtol 1e-8) | 0.0015 | 3.8e5 | 15.8 | 2592 | 17.8 † | −209 † | 12.3 † |
| CONT FIXED-DROP-OPT | 0.0512 | 1599 | **0.118** | 1754 | 1.890 | −1.38 | 2.004 |

`J = mean((y−b−Σ_s f_s)²) + (p/(1−p))·Σ_s mean(f_s²)`, `p = 0.1`, original units.
† minimum-norm least squares at near-interpolation rank: the *training* fit is a stable
statement, the held-out predictions are numerically unstable and are flagged as not a
usable model (`stability = NUMERICALLY_UNSTABLE` in `analysis/main_metrics.csv`).

**Observation.** The frozen-knot design has ~2590 numerically independent directions for
2659 D_fit rows: least squares reduces D_fit MSE by a factor of 40 (Q2) / 200 (CONT) and
drives each column's contribution norm up by three orders of magnitude. Solving the
dropout-expected objective exactly lowers its own objective from 0.321 to 0.118 but
still over-fits massively out of sample (skill −1.4). The frozen checkpoint is not close
to the minimiser of the objective it was trained on — it stopped far away, at a
complexity whose D_fit error (0.2807 CONT) sits between the ADD-4 ridge at df 300
(0.430) and df 600 (0.2546, §4), and that is the place where it generalises.

**Interpretation.** The neural optimisation leaves a large amount of *in-sample* head
room that is not a mapping to better prediction; early stopping and the stochastic
objective act as the real complexity control. `OPTIMISATION_HEADROOM` as defined
("improves the training objective **and** gives some held-out gain") is **not
supported**; `CONTRIBUTION_REGULARISATION_LIMIT` **is** supported empirically — the
dropout penalty (λ = 1/9 on the sum of squared contributions) accounts for a factor of
8 (Q2) to 36 (CONT) in attainable D_fit error — and that restriction is *beneficial*, not harmful.

**Competing explanations not excluded.** The fixed knots were themselves selected with
D_fit labels and Valid-selected checkpoints, so the frozen space is a
label-influenced object; a different knot placement could in principle have a better
constrained optimum. The minimum-norm least-squares solution is one particular
interpolant; other interpolants (different coefficient norms) would extrapolate
differently, and no claim is made that *no* interpolant of this space generalises.

## 3. Phase B — the empirical additive expressivity ceiling on D_fit

Projection residual of `intercept + saturated additive functions` on D_fit (n = 2659),
rank tolerance 1e-8 in the kernel eigenvalues (design singular-value tolerance 1e-4).

| design | width | rank (1e-10 / 1e-8 / 1e-6) | CONT MSE floor | CONT skill | Q2 floor | R_FINE floor |
|---|---|---|---|---|---|---|
| SAT-SIZE | 89 | 83 / 83 / 83 | 1.2644 | 0.134 | 0.8359 | 0.4848 |
| SAT-RAWCOUNT | 3 674 | 2208 / 2190 / 2082 | 0.0114 | 0.992 | 0.0481 | 0.0410 |
| INIT4 (4-knot) | 7 645 | 2593 / 2583 / 2510 | 0.0014 | 0.9990 | 0.0090 | 0.0064 |
| SAT-NORM | 48 303 | **2618 / 2618 / 2618** | **0.00066** | 0.9995 | 0.0057 | 0.0040 |
| reference: ADD actual D_fit MSE | | | 0.2807 | | 0.3580 | |
| reference: MLP actual D_fit MSE (official-Train fit) | | | 0.0841 | | 0.0927 | |
| reference: GINE actual D_fit MSE (official-Train fit) | | | 0.0514 | | | |

**Observation.** The saturated additive space on these coordinates is *not* the binding
constraint: a 48 303-wide indicator design attains a D_fit floor of 0.00066, one to two
orders of magnitude below the in-sample error of every trained model. Its rank is 2618
of 2659 rows, i.e. 41 dimensions short of unrestricted interpolation, and the SAT-NORM
rank is identical at all three tolerances (stable). RAWCOUNT is not: its rank moves
between 2082 and 2208, so it is reported as an interval.

The gap to SAT-NORM is almost entirely a *resolution of the normalised coordinate*:
mean 32.6 distinct `count/√N` values per structure column (max 459) against mean 3.4
distinct integer counts. 34.9 % of the 48 303 indicators occur exactly once, a molecule
carries on average 6.34 (median 3, q90 16, max 119) singleton indicators, and two size
columns alone reach a CONT skill of only 0.134. So the high rank is a *rare
normalised-value* phenomenon: identical integer counts become distinguishable through
the size denominator, giving each column an implicit size-conditional step function.

**Collisions.** Under the full 1529-column float32 input there are only 2642 distinct
rows (max duplicate group 2, 34 rows involved); under raw counts the identical-input
structure is the same because the size terms are part of the key. The forced floor from
identical inputs is MSE 0.000194 — small but non-zero, and it is *not* what limits any
of the designs above.

**Interpretation.** This is a mathematical statement about the finite training sample
and the frozen coordinates, not about chemistry: independent additive functions of
`count/√N` have essentially no empirical expressivity limit on D_fit.
`EMPIRICAL_ADDITIVE_EXPRESSIVITY_LIMIT` is **not supported**. It does not show that the
same functions generalise — the design that interpolates has 48 k basis functions on
2.7 k rows.

**Numerical caveats.** Rank tolerance is applied to kernel eigenvalues (design singular
values squared); the table therefore reports `√t` as the equivalent design tolerance.
Value identity: the float32 identity (the coordinates the model actually saw) and the
exact rational identity `c²/N` agree column by column on the number of distinct values
(48 303 indicators including the size columns, 48 214 structure-only). The float64
`count/√N` rebuild spuriously *splits* mathematically equal values in 83 columns (up to 6
extra groups per column, max 6), so a float64-keyed design would over-count; the results
above use the float32 identity, and the design built from rational keys is identical in
width.

## 4. Phase C — can richer univariate functions transfer?

ADD-4 / ADD-16 ridge, input-quantile knots, support-RMS scaling, 3-fold scaffold CV over
the fixed df grid, df selected by mean `fold-val MSE / fold-train var`, Q2 threshold and
representatives recomputed per fold.

| model | width | selected df (Q2 / CONT) | λ (CONT) | OOF MSE Q2 / CONT | D_check RMSE CONT | D_check skill CONT | Valid RMSE CONT | D_fit MSE CONT |
|---|---|---|---|---|---|---|---|---|
| ADD-4 | 7 448 | 300 / 600 | 1.24e-4 | 0.6681 / 0.7774 | **0.8276** | 0.544 | 0.8668 | 0.5046 |
| ADD-16 | 22 162 | 300 / 300 | 5.61e-4 | 0.7151 / 0.8913 | 0.9298 | 0.424 | 0.9303 | 0.7139 |
| frozen ADD | 7 645 | — | — | — | 0.8079 | 0.565 | 0.8609 | 0.2807 |

CV mean ratio (lower is better): ADD-4 CONT 0.536 at df 600, ADD-16 CONT 0.616 at
df 300, ADD-4 Q2 0.715 at df 300, ADD-16 Q2 0.765 at df 300. Paired bootstrap (D_check):
`ADD-16 − ADD-4` = **−0.120** skill [−0.158, −0.089] for CONT and **−0.047**
[−0.058, −0.033] for Q2; on Valid −0.077 / −0.028. The richer basis is worse everywhere.
`ADD-4 − frozen ADD` = −0.022 [−0.043, +0.003] (CONT) and −0.019 [−0.048, +0.007] (Q2):
a ridge in the same functional form reproduces the neural ADD to within ~0.02 skill, on
both D_check and Valid (−0.007).

The CV curves also show a hard ceiling: beyond df ≈ 600 the fold-val error of the
additive kernels rises steeply (ADD-4 CONT ratios 0.52 → 0.93 → 3.2 at df 600/1000/1500;
Q2 exceeds 2 already at df 1000). The extra directions of the 22 k-wide design are not
usable at n = 2659.

**Interpretation.** `UNIVARIATE_CAPACITY_LIMIT` is **not supported** — more hinges per
structure column, at a complexity chosen inside D_fit, make held-out prediction worse.
Combined with Phase B this is `ADDITIVE_INTERPOLATION_WITHOUT_TRANSFER`: the additive
space can represent the training set almost perfectly, but the practical additive
function cannot convert that into transfer, and the mechanism is the rare, low-support
normalised coordinate (Phase B) rather than the family's shape flexibility.

**Scaling sensitivity (post-hoc, `analysis/scaling_sensitivity.json`).** The same ADD-4
CONT fit with the alternative SKC-v0 "all-rows RMS" scaling gives D_check RMSE 1.328 at
df 600 instead of 0.828: rare basis functions must be penalised by their amplitude *on
their support*, which is exactly the protocol reading. This is a design justification,
not a model search.

## 5. Output scale, calibration, and model selection

* Prediction std / own-target std on D_check: ADD-CONT 0.772, ADD-Q2 0.647; MLP 0.871 /
  0.763; GINE 0.935 / 0.838. Q2 is compared with the Q2 representative-target std
  (0.960), never with the raw logD std.
* In-sample affine recalibration on D_fit (`a·p+b`) makes held-out RMSE *worse*:
  ADD-CONT 0.8079 → 0.8186 (D_check), 0.8609 → 0.8742 (Valid); ADD-Q2 0.8135 → 0.8294.
* Oracle affine correction on the evaluation set recovers at most 0.011 logD
  (ADD-CONT D_check 0.8066; ADD-Q2 0.8048; MLP-CONT 0.7176 → 0.7136). Not a mechanism.
* Bias is small for the frozen arms (D_check |bias| ≤ 0.09 logD; A-Q2 +0.066,
  M-Q2 +0.091); correlations are moderate
  (Spearman 0.751 ADD-CONT vs 0.811 MLP vs 0.857 GINE on D_check).
* Model selection is D_fit-internal for every new ridge arm; the frozen neural arms used
  official Valid inside TDSS. The MLP keeps its edge under the *same* D_fit-only
  protocol, so the gap is not a selection artefact.

## 6. Phase D — joint cross-column computation

`K_cross` verified against an explicit `s<t` product design (max abs difference
1.1e-13), its diagonal against `Σ_{s<t} z_s² z_t²` (9e-13), and the exclusion of `s=t`
terms (a single-column design yields exactly 0). Centred kernels are PSD to 1.6e-16
negative mass. Both size features are inside Z, so the joint kernel also contains
structure×size products (disclosed).

| model | selected df CONT | CV mean ratio CONT | D_check RMSE | D_check skill | Valid skill |
|---|---|---|---|---|---|
| ADD-16 | 300 | 0.616 | 0.9298 | 0.424 | 0.416 |
| ADD+JOINT | 1000 | **0.535** | 0.8634 | 0.504 | 0.464 |
| ADD-4 | 600 | 0.536 | 0.8276 | 0.544 | 0.493 |

Matched-df CV (CONT, mean ratio ADD-16 → JOINT): df 300 0.616 → 0.642; 600 0.633 →
0.556; 1000 1.017 → 0.536; 1500 3.36 → 0.623. Paired bootstrap: `JOINT − ADD-16`
**+0.079** [+0.047, +0.121] (D_check), +0.048 [−0.006, +0.086] (Valid); `JOINT − ADD-4`
**−0.040** [−0.061, −0.014] (D_check), −0.029 [−0.083, +0.017] (Valid); Q2 −0.025 /
−0.019.

**Observation.** Adding the cross-product kernel rescues the *large-df* regime of the
ADD-16 kernel and beats ADD-16 at its own selected complexity, but it does not beat the
smaller additive model, at any matched df or at its own CV-selected df. The
"improvement over ADD-16" is therefore mainly a conditioning effect: the cross block
supplies large-eigenvalue directions that dilute the additive kernel's noisy tail,
rather than adding predictive information that the additive model lacked.

**Interpretation.** `JOINT_FUNCTION_INCREMENT` (a meaningful held-out gain at comparable
effective df) is **not supported** over the best additive model. It *is* supported over
a badly regularised additive model, which is a statement about regularisation, not about
computation. No chemical interaction is inferred.

## 7. Phase E — coarse vs fine supervision

**E1.** `C = T_Q2(y)`, `R = y − C`. Centred inner product on D_fit −1.6e-13 (exactly
orthogonal by construction), D_check −2.6, Valid +11.5 (not orthogonal; not expected to
be). Variance shares on D_fit: C 0.639, R 0.361.

**E2.** One fixed linear smoother (the CONT-selected df/λ) applied separately to C, R, y.
Closure `H(y) = H(C) + H(R)` holds to ≤ 7.4e-14 for all three models.

| model (df) | C EV D_check | R EV D_check | y EV D_check | R EV Valid | fine share of MSE_y |
|---|---|---|---|---|---|
| ADD-4 (600) | 0.257 | 0.085 | 0.537 | 0.055 | 0.83 |
| ADD-16 (300) | 0.215 | 0.174 | 0.416 | 0.088 | 0.66 |
| ADD+JOINT (1000) | 0.263 | 0.188 | 0.496 | 0.050 | 0.76 |
| MLP-FINE (neural, R target) | — | **0.223** | — | **0.138** | — |

R predictability at a *common* df (D_check / Valid): df 300 → ADD-4 0.201/0.116,
ADD-16 0.174/0.088, JOINT 0.175/0.087; df 600 → 0.085/0.055, 0.047/0.018, 0.202/0.087.

Error decomposition of the continuous prediction: `MSE_y = MSE_C + MSE_R + 2·mean(e_C e_R)`
with `e_R = −R`: D_check CONT ADD-4 0.685 = 0.844 + 0.568 − 0.727; ADD-16 0.864 = 0.844
+ 0.568 − 0.547; JOINT 0.745 = 0.810 + 0.568 − 0.632. The cross term is strongly negative
because each model's deviation from the coarse target correlates positively with R
(0.395–0.525). So the models do capture part of the fine signal, but the fine component
alone accounts for 66–87 % of their squared error.

**E3 MLP-FINE.** Best epoch 4 (Valid R-RMSE 0.6529), then rapid over-fitting: D_fit R-RMSE
0.083 at epoch 240 with D_check R-RMSE 0.7105 vs 0.6638 at the selected epoch. It is the
best R predictor (EV 0.223 D_check / 0.138 Valid) and beats ADD-4 and ADD-16 on R with
CI excluding zero on D_check (+0.137 [+0.061, +0.246] and +0.048 [+0.017, +0.091]); its
edge over ADD+JOINT's R component is +0.035 [−0.006, +0.086] on D_check and +0.089
[+0.005, +0.171] on Valid — inconclusive-to-small.

**Interpretation.** `FINE_RESIDUAL_DIFFICULTY` is **supported**: R is harder than C for
every family (EV 0.05–0.22 vs 0.22–0.26 on C, and 0.42–0.54 for the joint target). Only
the neural joint model shows a consistent, small extra residual ability; if anything this
argues for joint computation on the fine part, but the effect is at the edge of the
practical 0.02–0.03 logD reference (ΔMSE 0.02–0.08, ΔRMSE 0.015–0.056 across the two splits). The fine target
itself is a bin-deviation with jumps at the Q2 threshold, so part of its difficulty may
be supervision artefact rather than structure.

## 8. Pair resolution (D_check, 62 241 ordered pairs)

| model | same-Q4 direction | amplitude ratio at \|Δy\|≤0.25 / 0.5–1 / >2 |
|---|---|---|
| frozen ADD-CONT | 0.591 | 4.84 / 0.97 / 0.60 |
| ADD-4 | 0.593 | 5.02 / 1.01 / 0.62 |
| ADD-16 | 0.572 | 4.60 / 0.87 / 0.46 |
| ADD+JOINT | 0.584 | 4.68 / 0.92 / 0.54 |
| frozen MLP-CONT | 0.621 | 4.96 / 1.07 / 0.72 |
| frozen GINE-CONT | 0.648 | 4.77 / 1.09 / 0.81 |
| MLP-FINE (R) | 0.584 | 2.28 / 0.43 / 0.25 |
| ADD+JOINT R-component | 0.586 | 2.66 / 0.49 / 0.24 |

All models over-respond to very small property differences (amplitude ratio ≈ 5) and
shrink large ones. The R models preserve direction above chance but with 4–5× too little
amplitude, consistent with their low explained variance.

## 9. Research questions

**Q1. How much of the ADD training under-fit can be removed by direct solving of the
fixed knots?**
*Observation:* essentially all of it in-sample (MSE 0.2807 → 0.0014 for CONT, 0.3580 →
0.0088 for Q2) and none of it out of sample (D_check RMSE 0.808 → 17.8–42, skill ≤ −209).
*Interpretation:* the under-fit is real but is not a defect to be repaired; it is the
by-product of the implicit regularisation that makes the model transfer.
*Not excluded:* a different interpolant (different norm) or a knot-specific constraint
could generalise better; only the minimum-norm solution was measured.
*Decision:* stop treating the ADD's training error as an optimisation failure; treat
complexity control as the object of study.

**Q2. Does the contribution-dropout expected objective restrict fitting?**
*Observation:* yes, substantially: the exact minimiser of `J` reaches D_fit MSE 0.0512
(CONT) with `J = 0.118` against the checkpoint's `J = 0.321`, and removing the penalty
(FIXED-OLS) reaches 0.0014; but that minimiser generalises catastrophically (skill −1.4).
*Interpretation:* the penalty is a real limit, and it is a *useful* one; the historical
optimiser stopped even earlier than the penalised optimum (best epoch 40/240).
*Not excluded:* the dropout penalty in the trained parameterisation acts on `a, v`
jointly with weight decay; the equivalence used here is exact only for the
contribution-level objective.
*Decision:* keep the contribution-level penalty as a design element; quantify how much
shrinkage is optimal rather than removing it.

**Q3. How high is the empirical training expressivity ceiling of independent additive
functions?**
*Observation:* rank 2618/2659, D_fit floor 0.00066 (SAT-NORM) and 0.00144 (4-knot
INIT4) — 40–200× below the trained models' in-sample error, limited 41 dimensions short
of interpolation.
*Interpretation:* the additive form is not the constraint on this sample.
*Not excluded:* this is finite-sample interpolation, not generalisation; the floor is
reached with 48 k (or 7.6 k) parameters on 2.7 k rows.
*Decision:* do not spend further rounds on additive capacity.

**Q4. Is the high rank tied to rare normalised values?**
*Observation:* yes. RAWCOUNT rank 2082–2208 vs NORM 2618; mean distinct values per
structure column 3.4 (integer) vs 32.7 (normalised); 34.9 % of indicators are singletons
(6.34 per molecule, max 119); size-only additive skill 0.134.
*Interpretation:* the normalised coordinate provides implicit size conditioning, a
memorisation path rather than structural knowledge.
*Not excluded:* some of that resolution may be genuine (larger molecules dilute a
substructure's contribution), and the round cannot separate "useful dilution" from
"accidental identifier".
*Decision:* measure generalisation as a function of value support, not as a function of
function capacity.

**Q5. Do richer independent structural functions improve unseen molecules?**
*Observation:* no. ADD-16 is significantly worse than ADD-4 (CONT −0.120, Q2 −0.047
skill, CI excluding zero, both splits); its CV-selected df is *lower*, and its CV curve
is worse at every df.
*Interpretation:* `UNIVARIATE_CAPACITY_LIMIT` does not hold; the practical limit is
estimation variance per structure, not shape flexibility.
*Not excluded:* a smoother basis family (e.g. shape sharing across structures) with the
same width might behave differently; this round tested only knot density.
*Decision:* stop adding hinges; move to sharing/shrinkage of functions.

**Q6. Under one optimisation framework, does joint computation still add anything?**
*Observation:* relative to ADD-16 yes (+0.079 skill D_check, +0.048 Valid), relative to
ADD-4 no (−0.040 D_check, −0.029 Valid). At matched df the joint kernel is better only
where the additive kernel is already breaking down (df ≥ 600).
*Interpretation:* the joint block stabilises high-complexity fits; it does not add
predictive value beyond a well-regularised additive model.
*Not excluded:* a joint kernel with structure-only products (excluding size) or a
different normalisation could behave differently; the fixed weight 1 was not tuned.
*Decision:* do not open a relation-module line on this evidence.

**Q7. Is ADD's difficulty mostly about fine-grained numeric supervision?**
*Observation:* yes for the error budget: the fine component is 66–87 % of MSE_y; R is
explained at 0.05–0.22 EV by every model, C at 0.22–0.26, y at 0.42–0.54. Only the
neural joint model shows a reproducible if small residual edge.
*Interpretation:* fine numeric prediction is the common hard part (`FINE_RESIDUAL_DIFFICULTY`).
*Not excluded:* R is a quantisation residual with threshold jumps; label noise and
target construction may account for a substantial part of it.
*Decision:* treat R as a first-class target with its own error budget before assuming
that structure explains it.

**Q8. Which phenomena are explained by output scale, regularisation, or generalisation?**
*Observation:* scale/calibration explains almost nothing (in-sample affine recalibration
hurts; oracle affine ≤ 0.011 logD). Regularisation explains the ADD-vs-MLP gap ordering
(the ridge ADD-4 matches the neural ADD to 0.02 skill, and ADD-16/JOINT/OLS failures are
all complexity failures). Generalisation — not expressivity — explains the in-sample vs
held-out inversion.
*Not excluded:* architecture-specific inductive bias of the MLP beyond regularisation
(e.g. smooth sharing across columns) is not separated from capacity by this design.
*Decision:* any future comparison should hold effective df fixed and let the *function
class* differ, which this round did only for the additive-vs-joint contrast.

**Q9. Does the evidence favour independent, shared, or conditional/combined structure
knowledge?**
*Observation:* independent knowledge is where the error is *not* (the additive space
interpolates) and where transfer fails (rare support). Combined knowledge buys nothing
over the best independent model at matched df. Shared knowledge was not implemented, but
the two facts that most constrain it are (i) per-structure support is thin
(34.9 % singleton values) and (ii) the fine residual is the largest error component.
*Interpretation:* the next object is a *shared, support-aware* function family, not a
larger independent function space and not a relation module.
*Not excluded:* a genuinely conditional structure knowledge (context-dependent shape)
would look like a joint increment; this round found none at the resolutions tested.
*Decision:* see `NEXT_DIRECTION.md`.

## 10. Labels

* `ADDITIVE_INTERPOLATION_WITHOUT_TRANSFER` — **supported** (primary).
* `CONTRIBUTION_REGULARISATION_LIMIT` — **supported**, with the restriction beneficial.
* `FINE_RESIDUAL_DIFFICULTY` — **supported** (primary for the remaining gap).
* `UNIVARIATE_CAPACITY_LIMIT` — **not supported** (richer basis is worse).
* `EMPIRICAL_ADDITIVE_EXPRESSIVITY_LIMIT` — **not supported** (floor 0.00066).
* `OPTIMISATION_HEADROOM` — **not supported** as defined (in-sample only).
* `JOINT_FUNCTION_INCREMENT` — **not supported** over the best additive model.
* `NO_CLEAR_MECHANISM` — **not adopted**; the diagnostics agree.

## 11. Limitations

1. Single seed; no training replication. Bootstrap CIs describe evaluation noise on
   fixed predictions, not optimisation variability.
2. D_check and Valid have both been inspected across rounds; a 0.02–0.03 logD difference
   is inside the noise scale the track has accepted, and none of the headline contrasts
   is that small except the JOINT-vs-ADD-4 gap on Valid.
3. The CV has three folds with visibly different difficulty (fold ratios differ by up to
   0.3); df selection therefore carries fold noise, and the selected df for ADD-16
   (300) is at the edge of the grid.
4. The additive ridge and the neural models are *different estimators*, not
   capacity-matched functions; the comparison is a comparison of prediction schemes.
5. The frozen GINE arms are MAIN-scope and in-sample on D_check; they appear as
   descriptive references only.
6. The saturated designs are finite-sample statements; their rank is a numerical rank at
   declared tolerances, and SAT-RAWCOUNT's rank is tolerance-dependent.
7. R is a quantisation residual, not a physical fine-structure term.

## 12. Reproduction

```
bash code/run_all.sh          # runs the eleven steps below in order (~3.5 min total)
```

| step | script | wall clock |
|---|---|---|
| Phase 0 | `code/phase0_verify.py` | 5 s |
| Phase A | `code/phaseA_fixed_knots.py` | 14 s |
| Phase B | `code/phaseB_saturated.py` | 10 s |
| Phase C | `code/phaseC_ridge.py` | 53 s |
| Phase D | `code/phaseD_joint.py` | 67 s |
| Phase E1/E2 | `code/phaseE_decompose.py` | 56 s |
| Phase E3 | `code/phaseE_mlp_fine.py` | 9 s |
| scaling sensitivity | `code/sensitivity_scaling.py` | 5 s |
| aggregation | `code/aggregate.py` | 12 s |
| CV fold IDs + per-fold basis identities | `code/cv_folds.py` | 2 s |
| provenance | `code/provenance.py` | <1 s |
| delivery gates | `code/final_verify.py` | 1 s |

`code/run_all.sh` uses `uv run --no-sync python` with `OMP/OPENBLAS/MKL_NUM_THREADS=8`
(numpy 2.1.3, scipy 1.14.1, torch 2.5.1 CPU, scikit-learn 1.5.2, matplotlib for the
figures). Deterministic: all fits and bootstraps are seeded, no GPU, no
thread-count-dependent branching beyond BLAS rounding.

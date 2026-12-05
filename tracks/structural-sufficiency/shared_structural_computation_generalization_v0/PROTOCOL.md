# PROTOCOL — shared_structural_computation_generalization_v0

Status: frozen before the first formal GPU run of this round.
Round directory: `tracks/structural-sufficiency/shared_structural_computation_generalization_v0/`.
Research-context baseline commit: `16c7cc987899dcd92bc1bbfb07677ac80f769f6c`.
Protocol id: `sscg-v0`.

All main downstream models use the **full Fit labels**. No 25 % / 50 % label
efficiency arm is run this round.

---

## 0. Research questions

Q1 is the near-perfect linear fit of the full real structure space a generalising
structural computation or an interpolation capacity of a high-dimensional sparse
dictionary?  Q2 can higher-order real structures replace part of the local
computation that the nonlinear network used to do?  Q3 in a strictly identical
shared representation space, does real structure beyond the frequency cut
contribute an independent predictive increment?  Q4 does the real
role-descriptor correspondence add value beyond random sharing and a plain
low-rank constraint?  Q5 can structure units worth keeping be discovered from
predicted-computation increments?  Q6 with full training labels, can the
dictionary route beat the previous round's 0.6850 Official-Valid coordinate and
approach the strong explicit-structure reference?

## 1. Data, splits, access discipline

* Isolated MolLipo Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`,
  sha256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`
  (Train 3 360 molecules / 90 514 atoms, Valid 420 / 11 467).
  **Official Test is never constructed, read or evaluated** (`test_accessed=false`
  in every artefact; `scg_checks.check_no_test_keys`).
* D0 = frozen `acra_relation_generalization_pilot_v1` split, identity
  `60ac13c04fb0dab484fc8e7cc28f2a85450794ed3ebeeb0a87d1b41c3532559e`
  (2 856 Fit / 504 Dev).
* D1 = frozen `structural_path_composition_route_v1` split, identity
  `c94e2d4bd92e51ab91119923d61e955f5a2f686fc1751883e858fce88dab6bee`
  (2 856 Fit / 504 Dev).
* Every dictionary, descriptor basis, per-size scale, role support, target
  scaler and task-conditioned structure selection is Fit-only per split.
* Official Valid labels are read exactly once, after
  `analysis/final_queue_lock.json` exists (`scg_final.read_valid_labels`).
* D0 is used for the pre-registered exploration; D1 is the cross-split check of
  the locked comparisons.  D0 and D1 both come from the same Official Train and
  are not two independent blind test sets.

## 2. P0 corrections relative to the previous round (srsr-v0)

Verified in `structural_role_sharing_route_8h_v0/code` and recorded as ERRATA;
no historical file or conclusion is rewritten.

| # | Previous round as executed | Protocol intent | This round |
|---|---|---|---|
| 1 | CORE and ALL each built their **own** SVD basis | one common ALL-Fit basis | one `D_ALL`; `D_CORE = D_ALL[core_role_ids]`, `D_TAIL = D_ALL[tail_role_ids]`; no CORE-specific SVD/renormalisation |
| 2 | input `log1p(X)` only; per-size scale never applied | common per-size scale | three explicit transforms: `LOG`, `SCALED-LOG`, `RAW-SCALED`; `s_k = max(1, sqrt(mean_v n_vk^2))` over ALL Fit instances, shared by CORE/TAIL |
| 3 | EARLY-S branch did not receive LOCAL-S's local dropout | identical local regularisation | C3 re-runs LOCAL-S vs EARLY-S with local dropout 0 in **both** arms, same reader dropout |
| 4 | LSMR diagnostics read with wrong tuple indices (R² itself was computed from predictions) | correct `scipy` API | diagnostics read as `res[1..6] = istop, itn, normar, normA, condA, normx`; convergence recorded |
| 5 | Teacher loader read every npz key | whitelist | `scg_common.teacher_load` only opens the explicitly allowed Train keys |

Additional P0 facts (identity anchors, not new results):

* Rebuilding the full-Train CORE and ALL dictionaries reproduces the previous
  round's content hashes exactly (`c42b74f5…` / `78470441…`; D0 and D1 too).
* The ALL descriptor basis computed here equals the previous-round function
  output exactly, and the previously saved basis up to float32 rounding
  (`max |Δ| = 7e-9`, per-role cosine 1.0).  This is a numerical-storage
  difference, not a different construction.
* `q = (U D)` is an exact reparameterisation of `U (D B)`; the cached form is
  verified for values, forward output and the B-gradient, and for checkpoint
  replay (`check_q_equivalence`, `check_replay`).

## 3. Structural assets and shared representation

CORE (unchanged SRR-v0 rule): Fit-only 1–5 node connected induced subgraphs,
exact attributed isomorphism, response role = automorphism orbit with internal
radius ≤ 2, all singletons, non-singleton Fit molecule DF ≥ 10, at most 128
types per size.

ALL: the same enumeration with **no** DF floor and **no** per-size cap (every
Fit-seen structure role).

TAIL = ALL \ CORE.  `core_to_all_roles` maps every CORE role to exactly one ALL
role by (exact type key, root orbit); the map is injective and role sizes/root
slots agree; CORE columns of the ALL count matrix equal an independent CORE
match on a 60-graph subset (max |Δ| = 0).

Descriptors: the six original blocks, one SVD over the complete ALL-Fit role
matrix, deterministic sign rule (largest-|entry| positive), overall RMS row
normalisation to 1.  `D_ALL ∈ R^(P_ALL×128)`; the raw blocks, singular values
and right singular vectors are stored (`desc.npz`).

Per-role scale: `s_k = max(1, sqrt(mean_{v∈Fit} n_vk^2))` where `n_vk` is the
number of size-k ALL rooted instances at Fit atom `v`.

Transforms:
`LOG: log1p(x)`, `SCALED-LOG: log1p(x)/s_size`,
`RAW-SCALED: x/s_size`.

`q_core = U_core D_core`, `q_tail = U_tail D_tail`, `q_all = q_core + q_tail`.

## 4. Stage A (CPU) — held-out Teacher response

Teacher cache `shared_slot_operator_pilot_v0/data/teacher_z_v1.npz`
sha256 `8be72112…`; checkpoint `structure_role_response_v0/results/RAW-GNN-V_s0/checkpoint_final.pt`
(`571da992…`, epoch 360).  Atom pointer and row ids are verified identical to
this round's TR encoding.  Only Train response keys are read.  The Teacher is
never used for task training, selection or checkpointing.

A1: Fit molecules fit, Dev molecules evaluate; dictionary and target
standardisation Fit-only.

A2 arms: CORE-LINEAR (raw counts, unregularised, intercept), CORE-RIDGE,
CORE-MLP (128 hidden), ALL-LINEAR (raw counts), ALL-RIDGE, ALL-SHARED-LINEAR
(RAW-SCALED `q_all` → linear 4 responses), ALL-SHARED-MLP (`q_all` → 64 → SiLU → 4).
Ridge loss `SSE + α‖β‖²` with unpenalised intercept; α ∈ {0.01, 1, 100, 1000}
selected on a fixed Fit-internal scaffold-group 85/15 split (seed 1703).
LSMR tolerance 1e-9/1e-10, iteration cap 4000; convergence (`istop ∈ {1,2}`) is
reported per channel.  MLP stop length is chosen on the same Fit-internal split
(Adam, lr 1e-3, batch 256, patience 20) and the final model is retrained on the
full Fit.

A3 ladder: ALL roles with size ≤ 1, 2, 3, 4, 5 (cumulative), same ridge α,
plus the shared linear response on the corresponding `D_ALL` rows.  Report role
count, Dev coverage, row-collision rate, Fit/Dev R², Dev SSE reduction from the
added order and solver status.

A4 support strata for Dev atoms: `full_ego_seen` (no Fit-unseen instance
touches the atom), `ego_unseen_roles_seen` (some Fit-unseen instance but at
least one Fit-seen instance), `only_unseen_roles` (no Fit-seen instance).
Report atom/molecule counts, standardised MSE, and R² only when the group's
response variance is non-degenerate (else MSE only).

A5 frozen gates exactly as in the task brief:
`HELDOUT_LINEAR_RESPONSE_SIGNAL` (ALL-RIDGE − CORE-RIDGE Dev R² ≥ 0.05 in both
splits); `HIGH_ORDER_LINEAR_SUBSTITUTION_SIGNAL` (ALL-RIDGE or
ALL-SHARED-LINEAR Dev R² ≥ 0.90, ≤ 0.03 from the corresponding nonlinear arm,
no collapse in the unseen-ego stratum); `INTERPOLATION_DOMINATED`;
`SHARING_RESPONSE_LIMITED`.

## 5. Stage B (GPU) — strict coverage comparison

Fixed per-atom model:
`h_v = SiLU(LN(q_v B + b))`, `z_v = W2 Dropout(h_v) + b2`, hidden 64, K = 4,
frozen SN-V reader `14 → 192 → SiLU → Dropout(0.1) → 1`.
Recipe inherited unchanged: AdamW, peak LR 1e-3, min LR 1e-5, wd 1e-5, betas
(0.9,0.999), warmup 5 epochs, cosine horizon 360, batch 128, grad clip 5,
min epoch 80, patience 50, Dev-RMSE checkpoint selection, local dropout 0.2.

B1 arms, both splits, `LOG`:
`CORE-REAL`, `ALL-REAL` (`q_core+q_tail`), `TAIL-NULL` (`q_core+q_tail_null`),
`ALL-NULL` (`q_all_null`).

B2 NULL: role-descriptor rows of the TAIL only are permuted inside
(size × root-atom-class × Fit-DF-quartile) strata, merging (size×class) then
(size×DF bin) then (size) for singletons; never across size; seed 1703.  CORE is
fixed.  ALL-NULL permutes all role rows with the same hierarchy.  Report changed
role fraction, changed instance mass, REAL/NULL descriptor cosine, q norm and
covariance change.  `WEAK_NULL` if the semantic gain is < 0.005.

Initialisation: one shared rule for every arm — seeded `B`, then `B` rescaled so
that the CORE-DEV Fit-atom preactivation RMS is 1.0 (same target for all arms);
the factor, resulting preactivation and z RMS are reported per arm.  Batches use
the same seeded permutation.

B3 scale sensitivity: `SCALED-LOG` repeats `CORE-REAL`, `ALL-REAL`, `TAIL-NULL`
on both splits.  No best-of-scale mixing in a single comparison.

B4 conditional: only if `ALL-REAL` beats `CORE-REAL` by ≥ 0.015 in a scale, or
clearly beats `TAIL-NULL`.  Allowed additions on D0: `TAIL-HALF`
(`q_core + 0.5 q_tail`) and the spectrum parameterisation `D_SCORE = U Σ`
(rescaled to the original `D` RMS) with strictly matched `CORE-SCORE`,
`ALL-SCORE`, `TAIL-NULL-SCORE`.  D1 only for the locked pair if D0 is positive.

B5 gates exactly as in the brief: `gain_coverage = RMSE(CORE-REAL) −
RMSE(ALL-REAL)`, `gain_semantic = RMSE(TAIL-NULL) − RMSE(ALL-REAL)`;
`REAL_TAIL_INCREMENT_SIGNAL` if both splits positive and means ≥ 0.015 / 0.02;
`TAIL_SEMANTICS_WITHOUT_ABSOLUTE_GAIN`; `ADDITIONAL_FEATURES_OR_REGULARIZATION`;
stop blind ALL expansion if adding TAIL stably hurts.

## 6. Stage C (GPU) — higher-order structure vs local nonlinearity

2×2 on `RAW-SCALED`, same reader, local dropout 0 in all four arms:
`z_v = (q_v B + b) C + c` (LIN) vs `z_v = SiLU(LN(q_v B + b)) C + c` (NL),
for CORE and ALL.  B and C shapes identical.  The whole predictor still contains
the SN-V second moment and a nonlinear reader: only the *local* response is
linear.

Gates: `NL_gain_CORE`, `NL_gain_ALL`, `substitution_gain = NL_gain_CORE −
NL_gain_ALL`; `HIGH_ORDER_STRUCTURE_SUBSTITUTES_LOCAL_NONLINEARITY` only if
ALL-LIN also improves in absolute terms, |ALL-LIN − ALL-NL| ≤ 0.02, the NL gain
shrinks and both splits agree in direction.

C3 repair: LOCAL-S vs EARLY-S, parameter matched, V = 0, local dropout 0, same
reader dropout.  D0 first; D1 only if the gain is ≥ 0.03.

## 7. Stage D (gated) — contribution-driven structure discovery

Entry condition (any): a real-TAIL semantic signal in B; a higher-order
computational increment in C; or the best CORE model still far from the strong
R2 reference with enough real TAIL candidates.  The third condition is used if
the first two are absent, and the actual decision is recorded.

Candidates: non-CORE connected attributed types of size 3–5, Fit molecule
DF ≥ 10, ≥ 3 distinct Fit scaffolds; selection unit = complete structural type
with all its effective rooted roles.

Task residuals: fixed 3-fold scaffold-group OOF of the CORE-REAL model inside
Fit, exactly 124 epochs per fold, no held-out-fold label used for stopping
(target scaler from the fold's training part).

Structure residuals: candidate count/√N residualised on its real lower-order
connected parent counts with fixed ridge α = 1, using the same folds.
`score(S) = |median_fold corr(r_structure, OOF task residual)|`.
Pre-registered screen: ≥ 2 of 3 folds with the same correlation sign,
`score ≥ 0.05`, and the same sign after dropping the top 1 % |r| molecules with
|robust corr| ≥ 0.02, plus the DF/scaffold support above.  The top 64 types pass.

Controls: CORE+TASK, CORE+FREQ (same strata, highest DF), CORE+RANDOM (same
strata, random), CORE+TASK-NULL (TASK instances, only the new roles' descriptor
rows permuted).  Matching strata: (size × Fit-DF quartile); report matching
error on role count, DF, scaffold DF, occurrence mass and root coverage.

D5 gates as in the brief.  D0 first; D1 only if TASK beats both FREQ and RANDOM
by ≥ 0.015, and the discovery rule is then re-executed independently on D1 (the
D0 structure list is never transferred).

## 8. Stage E (conditional performance fusion)

Entered only if the best dictionary model is > 0.025 behind the same-split
R2_REF (D0 0.5477 / D1 0.5638) and Stage B/D show a positive structural signal.
Original SENTENCE_BASE root state `h_v` gets `h'_v = h_v + 0.1 · P q_v` before
the original aggregation; arms `R2-BASE`, `R2+CORE`, `R2+CORE+TAIL-REAL`,
`R2+CORE+TAIL-NULL`; γ = 0.1, small random init (not zero).  Skipped entirely if
the existing R2 assets cannot satisfy the Test-isolation rule; the skip and its
reason are recorded.

## 9. Contribution analysis (structural traceability)

For RAW-SCALED the single-occurrence increment to the local response is exact
(`Δx · B[p]`); for LOG the increment is `log1p(x) − log1p(x−1)`, never a
constant unit weight.  For high-order structures report real atoms/bonds/
attributes, lower-order parents, descriptor, shared generated weight, local
increment and whole-graph prediction increment.  Cross-molecule direction
consistency of a fixed role weight is a mathematical consequence of weight
sharing, not independent evidence of a reusable rule.  Intervention: mask a real
occurrence from every root role, recompute the full forward; candidates are
selected on Fit and validated on Dev real instances against size/DF/mass-matched
random instances; keep ≥ 10 success and ≥ 10 failure/high-error cases.  Masking
is a model intervention, not a chemical edit.

## 10. Evaluation

Raw-target RMSE is primary; MAE, Fit RMSE, trajectory, parameter count and cost
are reported.  Paired molecule bootstrap and scaffold-cluster bootstrap, 2 000
resamples, seed 1703; `gain = RMSE(control) − RMSE(candidate)` (positive =>
candidate better).  A single seed bootstrap does not represent initialisation
uncertainty.  Main comparison seed 0; at most one seed-1 replication of the
singlemost important locked pair if the gates pass.

## 11. Final full-Train evaluation

After D0/D1, lock at most five full-Train models in
`analysis/final_queue_lock.json` before reading any Valid label:
1) best pure dictionary model, 2) its real-semantics NULL, 3) its CORE baseline,
4) the strongest mechanism-different model, 5) the performance fusion if E
passed.  Rebuild every dictionary, scale and basis on all 3 360 Train rows,
retrain from random init with all Train labels, cosine horizon 360, fixed stop
epoch = the D0 checkpoint epoch (integer median of the two seeds if a seed-1
replication was run).  Valid labels are read once after all final models finish;
no model is changed afterwards.  Test is never touched.

## 12. Budget and stop rules

Wall clock target 3 h, hard 4 h.  GPU target ≤ 3 A100·h, hard 5 A100·h; two
independent GPUs, no DDP.  Last 40 minutes reserved for the locked final models,
replay, report and submission.  No new branch after the freeze point.  Every
skipped branch records its trigger condition and the actual reason.

## 13. Mandatory checks

Data/split/row-id/atom-order hashes; Teacher/task isolation; no Test access; no
early Valid-label access; CORE ⊂ ALL; one basis for CORE/TAIL/ALL; identical
descriptor/scale/weight generation; TAIL-NULL leaves CORE untouched; REAL/NULL
parameter and init match; `q` forward/gradient equivalence; atom-order
permutation invariance; no hidden LN/nonlinearity in the linear arm; LOCAL/EARLY
dropout symmetry; OOF uses no held-out-fold label; candidate discovery uses Fit
only; occurrence masking updates every root role; checkpoint replay; LSMR
convergence diagnostics; all main models use the full Fit labels; the final queue
is locked before the Valid evaluation.  A failing scientific check blocks the
dependent formal run until fixed.

# REPORT — shared_structural_computation_generalization_v0

Round: `tracks/structural-sufficiency/shared_structural_computation_generalization_v0/`
Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen before the first formal
GPU run (`c3e80b92`).  Research-context baseline: `16c7cc98`.  Corrections and
deviations: `ERRATA.md`.

Execution regime: `res` (hostname `a100-2`), 2 × NVIDIA A100-SXM4-40GB, driver
`550.163.01`, torch `2.5.1+cu124`, CUDA 12.4, Python 3.12.14, `rr` process backend,
pools `res-gpu0` / `res-gpu1`.  Training revisions: B/C and D0-D arms at
`c3e80b92` / `d076c067`; D1/B4 at `08f88cef`; the five full-Train models at
`e5cb358d`; the fixed Valid evaluation at `162192a5`.  Analysis and report: the
closing commits.  Every training run and the final evaluation exited 0; the two
failed/incorrect evaluation attempts before the fix are documented in
`ERRATA.md` §2.10.

Data: isolated MolLipo Train/Valid cache
`common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, sha256
`f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`
(Train 3 360 / 90 514 atoms, Valid 420 / 11 467).  Frozen D0 identity
`60ac13c0…2559e`, D1 identity `c94e2d4b…b6bee` (2 856 Fit / 504 Dev each).
**Official Test was never constructed, read or evaluated** (`test_accessed=false`
everywhere; `check_no_test_keys`).  Official Valid labels were read only after
`analysis/final_queue_lock.json` existed; the reported numbers come from the
fixed encoder (see `ERRATA.md` §2.10).

Cost: 56 recorded runs (47 arm trainings, 9 OOF fold trainings), **0.5811 A100·h**
(programme target ≤ 3, hard 5).  Formal compute window: 09:11 → 10:26 local
(first GPU job → last seed-1 job, ≈ 1 h 15 min); the whole round, including
implementation, checks and reporting, took ≈ 1 h 50 min of the 3 h target.

---

## 0. Front-page answers

**1. How much of the 0.9950 in-sample linear fit generalizes?**
**Essentially all of it, but not through the shared descriptor space.**  With the
complete ALL role space and a *converged* ridge (α = 1), Fit R² = 0.9934 and
held-out-molecule Dev R² = **0.9586 / 0.9577** (D0/D1) — about **96 %** of the
in-sample R² transfers.  The unregularised solve reproduces the historical
`0.9953` Fit R² and reaches 0.9198/0.9177 held-out (it is still not converged at
4 000 iterations, so this is a lower bound).  `INTERPOLATION_DOMINATED` is
**not** supported.  But the same response through the 128-dimensional common
descriptor basis (`ALL-SHARED-LINEAR`) reaches only **0.4915 / 0.5013**: the
information is in the full role-count space, not in the 128 shared coordinates.

**2. Can higher-order structures replace the local nonlinear computation?**
**No.**  In the 2×2 RAW-SCALED experiment, local LN+SiLU is worth
`NL_gain_CORE = 0.1876 / 0.2235` RMSE and `NL_gain_ALL = 0.1596 / 0.1943`.
Higher-order coverage shrinks the nonlinearity gain by only
`+0.0280 / +0.0292`, and `ALL-LIN` remains **0.160 / 0.194** behind `ALL-NL`
(the gate required ≤ 0.02).  `HIGH_ORDER_STRUCTURE_SUBSTITUTES_LOCAL_NONLINEARITY`
is **FALSE**.  ALL-LIN does improve over CORE-LIN (+0.0121 / +0.0410), so the
coverage helps the linear local map — it just does not replace the nonlinearity.

**3. Does a genuine TAIL increment survive strict matching?**
**Yes, under the LOG input, on both splits.**  `gain_coverage = RMSE(CORE-REAL) −
RMSE(ALL-REAL) = +0.0437 / +0.0265` (mean 0.0351) and `gain_semantic =
RMSE(TAIL-NULL) − RMSE(ALL-REAL) = +0.0188 / +0.0370` (mean 0.0279).  Both exceed
the pre-registered means (0.015 / 0.02) and are positive in both splits, with
CORE untouched by the NULL.  The seed-1 replication keeps both gains positive on both splits
(coverage +0.0309 / +0.0574, semantic +0.0199 / +0.0554; §4.3), so the effect is
4/4 positive over (seed × split).  Caveat: the scaffold-cluster CI of the D0
semantic gain includes zero (`[−0.0385, +0.0757]` at s0, `[−0.0267, +0.0635]`
at s1), so the *magnitude* on D0 is not settled.
Under `SCALED-LOG` coverage is also positive in both splits (+0.0259 / +0.0462)
but the semantic gain fails on D0 (−0.0056).  `REAL_TAIL_INCREMENT_SIGNAL` is
**TRUE for LOG**, and the signal is not purely a numerical-scale artefact.

**4. Do real descriptors give anything beyond ordinary parameter sharing?**
**Yes for the full vocabulary, not for the compact 64-type selection.**  The
matched TAIL-NULL is 0.0188/0.0370 worse than ALL-REAL, and the global ALL-NULL
is 0.0418/0.0465 worse.  Under the spectrum-weighted `D_SCORE` the real-vs-null
gap *grows* (+0.0778 on D0) while absolute performance is 0.0055 worse, so equal
singular-direction weighting is not what creates the gain.  But in Stage D, where
only 121 (D0) / 102 (D1) new roles are added, `CORE+TASK` vs `CORE+TASK-NULL` is
`+0.0027 [−0.0071, +0.0123]` / `+0.0087 [+0.0011, +0.0159]`: at that scale the
increment is carried mostly by the **added structural features**, not by the
new roles' descriptor identity.  `STRUCTURAL_SHARING_WITHOUT_ABSOLUTE_GAIN` is
**TRUE**: the sharing mechanism is real, but it does not produce competitive
absolute performance.

**5. Can the learned computation discover new real structural units?**
**Partially — the selection rule works on D0, but it does not replicate at the
locked threshold on D1.**  On D0 the 64 task-selected types give
0.6269 vs CORE 0.6851 (**+0.0582** [+0.0395, +0.0753]), vs matched FREQ 0.6706
(**+0.0437** [+0.0247, +0.0616]) and vs matched RANDOM 0.6922
(**+0.0653** [+0.0460, +0.0832]).  On D1, with an independently re-executed rule,
the same comparisons are +0.0101, +0.0137 and +0.0098 — directionally consistent,
but the promotion gate required ≥ 0.015 against **both** FREQ and RANDOM.
`CONTRIBUTION_DRIVEN_STRUCTURAL_DISCOVERY_SIGNAL` is therefore **FALSE** as a
locked claim; the honest label is *D0-positive, D1-below-threshold*.

**6. Do these structures have reusable predictive contributions across graphs?**
**They are traceable and used, but the effect is context-dependent.**  The first
layer decomposes exactly (max |Δ| = 3e-6): high-order roles (size 3–5) carry
**76.5 %** of the local response mass in ALL-REAL and 62.3 % in CORE-REAL.  Per
type, the sign of the whole-graph effect is 58–100 % consistent across molecules
(most ≥ 0.9).  However, the real occurrences with the largest *first-layer* mass
change the prediction **less** than size-matched random occurrences
(real/random |Δ| = 0.568 for ALL-REAL, 0.411 for CORE-REAL), i.e. the whole-graph
effect is not the local increment.

**7. What does the best model reach on the full data set?**
Official Valid (one-shot, locked), raw RMSE:
**ALL-REAL 0.7169** · CORE+TASK-NULL 0.7263 · TAIL-NULL 0.7357 ·
CORE+TASK 0.7425 · CORE-REAL 0.7527.

**8. How large is the remaining gap to the strong references?**
0.0874 behind the historical RAW-GNN-V Final (0.6295), 0.0319 behind the previous
round's best dictionary model (0.6850), and 0.0565–0.0792 behind the same-split
R2 reference on Dev (0.5477/0.5638).  **`PERFORMANCE_ADVANCE` is FALSE**: the
0.6700 target is not reached and the previous round's coordinate is not beaten.

**9. What is answered, what remains UNKNOWN?**
Answered: the 0.995 fit generalises (A); local nonlinearity is not replaceable by
higher-order structure (C); a real TAIL increment exists under strict matching
and survives a second seed in direction (B/B3, 4/4 positive); the real descriptor correspondence beats its matched NULL at full coverage
(B/B4); task-conditioned selection beats frequency/random on D0 but not robustly
on D1 (D); absolute performance regressed relative to the previous round's
CORE-specific basis (F).  **UNKNOWN:** whether the real-vs-null difference
survives a *larger* seed sample (two seeds is not an initialisation distribution); whether the common-basis CORE regression is a
representation limit or an optimisation/calibration effect; whether the R2 fusion
(E) would recover the performance gap — it was **not executed**.

**10. What should the next round do, and what should stop?**
Continue: (a) one seed-1 replication of `ALL-REAL vs TAIL-NULL` (the only
mechanistic effect that passed both splits), (b) a controlled comparison of the
common basis against per-mode bases at matched parameter count (to decide whether
the CORE regression is intrinsic), and (c) the R2 fusion with a γ sweep around
0.1, now that the structural increment is established.  Stop: (i) expanding the
ALL vocabulary further as a performance route (ALL is better than CORE but still
0.07 behind R2), (ii) the residual-correlation discovery rule at 64 types as a
*locked* mechanism (D1 < threshold), (iii) any linear-local architecture
(ALL-LIN 0.84–0.87), (iv) 25 %/50 % label-efficiency arms as the default next
step.

---

## 1. What was built and verified

Code: `code/scg_common.py` (identity/IO), `scg_assets.py` (one ALL-Fit basis,
CORE/TAIL role split, three transforms, `q = U D` cache, NULL permutations, Valid
encoding), `scg_model.py` (shared local map, linear / NL / early variants),
`scg_train.py` (frozen recipe, fixed-epoch finals), `scg_stageA.py`,
`scg_stageD.py`, `scg_trace.py`, `scg_analysis.py`, `scg_final.py`,
`scg_checks.py`, `scg_batch.py`.  Tests: `tests/test_sscg_units.py` (6 pass).

`analysis/checks_p0.json`: **33/33 checks pass**, including cache/split identity
by hash, no Test key or file, CORE ⊂ ALL with an injective (type key, orbit) map
and identical shared role counts on a 60-graph subset (max |Δ| = 0), one basis
for CORE/TAIL/ALL with row RMS 1.0, Fit-only per-size scale (exact recomputation),
TAIL-NULL leaves CORE descriptors byte-identical, REAL/NULL parameter and
initialisation identity, `q` value/forward/B-gradient equivalence
(4.9e-7 / 3.7e-8 / 2.8e-7), atom-order invariance (4e-8), no hidden LN or
activation in the linear arm, LOCAL/EARLY parameter and dropout symmetry, no
label read before the queue lock, and the full Fit label count.

Identity anchors: the full-Train CORE/ALL dictionaries reproduce the previous
round's content hashes exactly (501 types / 1 018 roles and 18 240 / 31 108);
D0 and D1 too.  The computed ALL basis equals the previous-round function output
exactly, and the previously saved basis to 7e-9 (float32 storage).

## 2. Structural assets

| split | CORE types | CORE roles | TAIL roles | ALL roles | size scale `s_k` (k=1…5) |
|---|---:|---:|---:|---:|---|
| D0 | 499 | 1 013 | 28 815 | 29 828 | 1.00, 2.29, 4.97, 6.63, 7.47 |
| D1 | 499 | 1 016 | 28 404 | 29 420 | 1.00, 2.29, 4.97, 6.64, 7.49 |
| TR | 501 | 1 018 | 30 090 | 31 108 | 1.00, 2.29, 4.97, 6.64, 7.49 |

Instance classes (Fit-seen CORE / Fit-seen TAIL / never Fit) over all 1–5-node
rooted instances: D0 59.9 % / 40.0 % / 0.13 %, D1 59.8 % / 40.0 % / 0.18 %,
TR 60.0 % / 40.0 % / 0 %.  Dev atoms whose complete ego contains a Fit-unseen
instance: D0 1 671 of 13 801 (12.1 %), D1 1 823 of 13 486 (13.5 %); no Dev atom
lacks a Fit-seen instance.

NULL strength: TAIL-NULL changes **100 %** of TAIL role rows (median |descriptor
cosine| 0.077, 76.7 % of rows below 0.1), with 17/13/15 roles moved by the
root-class fallback and 17/11/11 by the DF fallback; the instance mass whose
descriptor changes is 100 %.  The NULL is **not weak**, but it is **not
iso-variance**: the centred `q` RMS is 6.34 (real) vs 4.82 (null), covariance
Frobenius 7.71 vs 5.95, and the concatenated `q` matrices have cosine 0.856.
This is why `ALL-NULL` (0.6831/0.6669) is used in addition to the TAIL-NULL.

## 3. Stage A — does the linear response generalise?

Fit on Fit molecules, evaluate on Dev molecules; Fit-only standardisation and
dictionary; α chosen on a fixed Fit-internal scaffold 85/15 split.

| arm | D0 Fit R² | **D0 Dev R²** | D1 Fit R² | **D1 Dev R²** |
|---|---:|---:|---:|---:|
| CORE-LINEAR (raw counts) | 0.8237 | 0.7920 | 0.8237 | 0.7935 |
| CORE-RIDGE (α = 1) | 0.8227 | 0.7916 | 0.8226 | 0.7955 |
| CORE-MLP (128 hidden) | 0.9620 | **0.9082** | 0.9616 | **0.9153** |
| ALL-LINEAR (raw counts, LSMR) | 0.9953 | 0.9198* | 0.9953 | 0.9177* |
| ALL-RIDGE (α = 1) | 0.9934 | **0.9586** | 0.9935 | **0.9577** |
| ALL-SHARED-LINEAR (`q`, RAW-SCALED) | 0.5342 | 0.4915 | 0.5338 | 0.5013 |
| ALL-SHARED-MLP (`q` → 64 → SiLU) | 0.8902 | 0.8608 | 0.8894 | 0.8538 |

\* LSMR not converged (`istop = 7`, 4 000 iterations): lower bound.  All other
solves converge (`istop = 2`).  CORE-LINEAR reproduces the historical construction
(Fit 0.8237 vs historical Train 0.8206 on a different Fit set); ALL-LINEAR
reproduces the historical 0.9950 (0.9953 here).

Ladder (cumulative sizes, ALL ridge α = 1 and the shared linear response):

| k ≤ | roles | Dev R² ridge (D0/D1) | Dev R² shared (D0/D1) | Dev SSE drop from the new order (D0) | row-collision repeat fraction |
|---:|---:|---|---|---:|---:|
| 1 | 28 | 0.311 / 0.318 | 0.288 / 0.296 | — | 1.000 |
| 2 | 282 | 0.607 / 0.599 | 0.483 / 0.473 | 16 237 | 0.989 |
| 3 | 2 291 | 0.799 / 0.798 | 0.572 / 0.571 | 10 572 | 0.883 |
| 4 | 10 192 | 0.913 / 0.911 | 0.548 / 0.555 | 6 243 | 0.881 |
| 5 | 29 420 | 0.959 / 0.958 | 0.492 / 0.501 | 2 452 | 0.877 |

"Dev coverage" is trivially 1.0 at every ladder step because every atom carries
its size-1 role (all singletons are in the dictionary); the informative coverage
quantities are the Fit-seen / unseen instance classes (§2) and the row-collision
rate (88–99 % of atom rows repeat another atom's row).

Support strata (A4, Dev atoms): `full_ego_seen` 12 130 atoms / 501 molecules,
ALL-RIDGE R² **0.9826 / 0.9815**, MSE 0.0168 / 0.0169; `ego_unseen_roles_seen`
1 671 / 208 atoms, R² **0.8066 / 0.8347**, MSE 0.2175 / 0.1897;
`only_unseen_roles` empty.  The shared linear model shows the same ordering but
far lower (0.526/0.538 seen, 0.254/0.298 unseen).

All judgments in this section refer only to the frozen Teacher and the current
structure sets (no downstream task model is involved).

**Verdicts.** `HELDOUT_LINEAR_RESPONSE_SIGNAL` = **TRUE** (Δ Dev R² 0.167/0.162,
both splits).  `INTERPOLATION_DOMINATED` = **FALSE**.  `SHARING_RESPONSE_LIMITED`
= **TRUE** (0.96 raw-count ridge vs 0.49 shared-linear).  `HIGH_ORDER_LINEAR_
SUBSTITUTION_SIGNAL` = **FALSE**: ALL-RIDGE ≥ 0.90 is met, but the only ALL
nonlinear response arm is `ALL-SHARED-MLP` (0.861/0.854), 0.098/0.104 below the
ridge — outside the 0.03 band.  There is no raw-count ALL-MLP in this round, so
the "≤ 0.03 from the corresponding nonlinear model" condition cannot be met by
construction (the linear raw-count model is already better than the CORE MLP).

![Teacher held-out R² by order](figures/fig1_teacher_ladder.png)

![Fit–Dev response gap](figures/fig2_fit_dev_gap.png)

## 4. Stage B — strict coverage comparison

Fixed per-atom model `h_v = SiLU(LN(q_v B + b))`, `z_v = W2 Dropout(h_v) + b2`,
hidden 64, K = 4, frozen SN-V reader, local dropout 0.2, full NLRE recipe, full
Fit labels.  All 11 717 parameters; one shared calibration rule (Fit-atom
preactivation RMS = 1.0; the factor and the resulting `q` RMS are recorded per
arm — the ALL arm has 0.629 vs CORE 0.425, i.e. adding TAIL raises the input
scale by 48 %, and this is reported rather than tuned).

| arm (LOG) | D0 Dev | D1 Dev | D0 Fit@best | best ep (D0) | params |
|---|---:|---:|---:|---:|---:|
| CORE-REAL | 0.6851 | 0.6468 | 0.5369 | 278 | 11 717 |
| **ALL-REAL** | **0.6414** | **0.6203** | 0.4558 | 204 | 11 717 |
| TAIL-NULL | 0.6601 | 0.6574 | 0.4576 | 224 | 11 717 |
| ALL-NULL | 0.6831 | 0.6669 | 0.5071 | 172 | 11 717 |

Paired bootstraps (2 000, seed 1703; molecule / scaffold-cluster 95 % CI):

| comparison | gain | molecule CI | scaffold CI |
|---|---:|---|---|
| D0 CORE-REAL → ALL-REAL | **+0.0437** | [+0.0061, +0.0770] | [−0.0026, +0.0853] |
| D1 CORE-REAL → ALL-REAL | **+0.0265** | [−0.0178, +0.0694] | [−0.0256, +0.0778] |
| D0 TAIL-NULL → ALL-REAL | **+0.0188** | [−0.0242, +0.0658] | [−0.0385, +0.0757] |
| D1 TAIL-NULL → ALL-REAL | **+0.0370** | [−0.0055, +0.0808] | [−0.0084, +0.0827] |
| D0 ALL-NULL → ALL-REAL | **+0.0418** | [+0.0111, +0.0730] | [+0.0016, +0.0821] |
| D1 ALL-NULL → ALL-REAL | **+0.0465** | [+0.0061, +0.0892] | [−0.0011, +0.0970] |

**`REAL_TAIL_INCREMENT_SIGNAL` = TRUE** (LOG): both gains positive in both
splits, means 0.0351 / 0.0279 above the 0.015 / 0.02 thresholds.  The
scaffold-cluster intervals are wide (504 Dev molecules, 231 scaffolds), so the
effect is directionally robust but its size is not pinned down.

### 4.1 Scale sensitivity (SCALED-LOG)

| arm | D0 Dev | D1 Dev |
|---|---:|---:|
| CORE-REAL-SL | 0.7499 | 0.7152 |
| ALL-REAL-SL | 0.7240 | 0.6689 |
| TAIL-NULL-SL | 0.7184 | 0.7188 |

Coverage gain +0.0259 / +0.0462 (both positive).  Semantic gain −0.0056 / +0.0498
(not both positive).  **Every** SCALED-LOG arm is 0.05–0.08 RMSE worse than its
LOG counterpart (e.g. ALL-REAL 0.6414 → 0.7240 on D0), so the per-size scale is
not a neutral reparameterisation (the degradation is 0.049–0.083 RMSE) for this architecture.  `REAL_TAIL_INCREMENT_
SIGNAL_SCALED` = FALSE, but the coverage part of the signal is scale-robust.

### 4.2 Limited improvement branch (B4, D0 only)

| arm | D0 Dev |
|---|---:|
| TAIL-HALF (`q_core + 0.5 q_tail`) | 0.6678 |
| CORE-SCORE (`D = UΣ`) | 0.7115 |
| ALL-SCORE | 0.6468 |
| TAIL-NULL-SCORE | 0.7246 |

The spectrum-weighted basis is **not** better than the equal-direction basis
(ALL-SCORE −0.0055 vs ALL-REAL, CI [−0.0341, +0.0214]) but it makes the
real-vs-null gap much larger (0.0778).  Halving the TAIL weight hurts by 0.0264,
i.e. the TAIL contribution is not over-weighted.  No D0 gain → no D1 replication
(per protocol).

### 4.3 Seed-1 robustness check (post-hoc, not used for the locked queue)

The pre-registered trigger (both splits positive at threshold) fired, so the
fixed core triad was repeated with seed 1 on both splits.  This was run **after**
the locked final evaluation and did not change any model or epoch (see
`ERRATA.md` §2.13).

| arm | D0 s0 | D0 s1 | D1 s0 | D1 s1 |
|---|---:|---:|---:|---:|
| CORE-REAL | 0.6851 (278) | 0.6567 (315) | 0.6468 (294) | 0.6765 (314) |
| ALL-REAL | 0.6414 (204) | 0.6258 (244) | 0.6203 (297) | 0.6191 (186) |
| TAIL-NULL | 0.6601 (224) | 0.6457 (204) | 0.6574 (305) | 0.6745 (255) |
| coverage gain | +0.0437 | +0.0309 | +0.0265 | +0.0574 |
| semantic gain | +0.0188 | +0.0199 | +0.0370 | +0.0554 |

Seed-1 bootstraps: coverage D0 [+/−0.0062, +0.0644], D1 [+0.0086, +0.0985];
semantic D0 [−0.0161, +0.0550], D1 [+0.0196, +0.0932] (molecule; scaffold
intervals in `analysis/comparisons_seed1.json`).  The directions are stable, the
magnitudes are not: CORE-REAL itself moves by 0.028 (D0) / 0.030 (D1) between
seeds, which is the same order as the effect on D0.

![CORE / real TAIL / TAIL-NULL](figures/fig3_core_tail_null.png)

## 5. Stage C — higher-order structure vs local nonlinearity

RAW-SCALED, no local dropout in any arm, same reader and shapes.

| arm | D0 Dev | D1 Dev | Fit@best (D0) |
|---|---:|---:|---:|
| CORE-LIN | 0.8772 | 0.8834 | 0.7606 |
| CORE-NL | 0.6896 | 0.6599 | 0.5747 |
| ALL-LIN | 0.8650 | 0.8423 | 0.6995 |
| ALL-NL | 0.7054 | 0.6481 | 0.5287 |

`NL_gain_CORE = 0.1876 / 0.2235`, `NL_gain_ALL = 0.1596 / 0.1943`,
`substitution_gain = 0.0280 / 0.0292` (positive but small).  `ALL-LIN − ALL-NL` is
−0.160 / −0.194; the gate needs ≤ 0.02.  `ALL-LIN` vs `CORE-LIN` is
+0.0121 / +0.0410, so higher-order coverage does help the linear map, and the
nonlinearity gain shrinks slightly, but the linear local model stays far behind.
**`HIGH_ORDER_STRUCTURE_SUBSTITUTES_LOCAL_NONLINEARITY` = FALSE.**  The linear
arm refers to the local response only; the full predictor still has the SN-V
second moment and a nonlinear reader.

**C3 repair (LOCAL vs EARLY, V = 0, local dropout 0 in both):** LOCAL-S **0.6470**
vs EARLY-S **0.8519** → local composition gain **+0.2049** [+0.1485, +0.2614]
(molecule) / [+0.1449, +0.2664] (scaffold).  The previous round's
LOCAL >> EARLY result survives the dropout repair and is larger.  D1 was not run
(after the fact this is a missing confirmation, not a negative).

![CORE/ALL × LINEAR/NL](figures/fig4_linear_nl_interaction.png)

## 6. Stage D — contribution-driven structure discovery

Entry: the third pre-registered condition held (best CORE model 0.685/0.647 vs
R2_REF 0.548/0.564, and abundant TAIL candidates), so D was executed.

Candidates (D0): 4 798 non-CORE types of size 3–5 with Fit DF ≥ 10, 4 732 with
≥ 3 scaffolds; 484 pass the residual-correlation screen (top |median r| = 0.153).
The OOF CORE-REAL model's held-out-fold RMSE is 0.8175 / 0.7437 / 0.7494 (D0
folds, pooled 0.7737) and 0.7709 / 0.8047 / 0.8434 (D1 folds, pooled 0.8051);
the full-Train pooled OOF is 0.7999.  D1: 4 802 candidates, 675 pass (top 0.189).
TR: 5 286 candidates, 445 pass (top 0.163).

| arm (LOG, D0) | types | new roles | Dev RMSE | note |
|---|---:|---:|---:|---|
| CORE-REAL | – | – | 0.6851 | baseline |
| **CORE+TASK** | 64 | 121 | **0.6269** | top residual-correlation types |
| CORE+FREQ | 64 | 120 | 0.6706 | highest DF in the matched stratum |
| CORE+RANDOM | 64 | 110 | 0.6922 | matched random |
| CORE+TASK-NULL | 64 | 121 | 0.6296 | new-role descriptors permuted |

D0 gains: TASK−CORE **+0.0582** [+0.0395, +0.0753]; TASK−FREQ **+0.0437**
[+0.0247, +0.0616]; TASK−RANDOM **+0.0653** [+0.0460, +0.0832]; TASK−TASK-NULL
**+0.0027** [−0.0071, +0.0123].

D1 (independent re-run of the rule): CORE 0.6468, TASK **0.6367**, TASK-NULL
0.6454, FREQ 0.6504, RANDOM 0.6465.  Gains: +0.0101 [+0.0014, +0.0188] vs CORE,
+0.0137 [+0.0030, +0.0250] vs FREQ, +0.0098 [+0.0008, +0.0193] vs RANDOM,
+0.0087 [+0.0011, +0.0159] vs TASK-NULL.

Matching error (D0): TASK 121 roles / DF 54.4 / scaffold DF 27.8 / mass 90.5 /
root coverage 6.3 %; FREQ 120 / 75.4 / 40.4 / 121.5 / 12.9 %; RANDOM
110 / 57.2 / 30.9 / 97.7 / 8.1 %.  FREQ still has ~2× the root coverage, so a
TASK win over FREQ is meaningful while a FREQ win would have been confounded.

**Verdict.** The *selection rule* beats frequency and random selection on D0 and
is directionally positive on D1, but the D1 promotion threshold (≥ 0.015 against
both controls) is not met, and the TASK-vs-TASK-NULL contrast is ~0 at the
64-type scale.  `CONTRIBUTION_DRIVEN_STRUCTURAL_DISCOVERY_SIGNAL` = **FALSE as a
locked claim**; recorded as *D0-positive / D1-below-threshold*, with the
additional reading that the compact vocabulary achieves ALL-level Dev
performance (0.6269 vs 0.6414 on D0; 0.6367 vs 0.6203 on D1) with **121/102
roles instead of 30 090** — a compression value, not a semantic-discovery value.

![Task vs matched controls](figures/fig5_task_discovery.png)

## 7. Final full-Train models and the one-shot Official Valid evaluation

`analysis/final_queue_lock.json` (written 2026-12-05T01:55:03Z, before any Valid
label was opened) lists five models, all with 11 717 parameters, rebuilt on all
3 360 Train rows, cosine horizon 360, fixed stop epoch = the D0 best epoch:

| model | variant | stop epoch | Train RMSE at stop | **Official Valid RMSE** | MAE |
|---|---|---:|---:|---:|---:|
| `f_TR_ALL-REAL` | full ALL, real TAIL | 204 | 0.4607 | **0.7169** | 0.5382 |
| `f_TR_CORE+TASK-NULL` | 120 new roles, null | 274 | 0.5192 | 0.7263 | 0.5588 |
| `f_TR_TAIL-NULL` | ALL, TAIL permuted | 224 | 0.4656 | 0.7357 | 0.5672 |
| `f_TR_CORE+TASK` | 120 new roles, real | 255 | 0.5268 | 0.7425 | 0.5736 |
| `f_TR_CORE-REAL` | CORE | 278 | 0.5319 | 0.7527 | 0.5839 |

On Valid the ordering is: ALL-REAL > TASK-NULL > TAIL-NULL > TASK > CORE.  ALL-REAL
beats CORE by **0.0359** and its TAIL-NULL by **0.0188**, i.e. the real-TAIL
increment reproduces on the full data.  The task-selected vocabulary does **not**
reproduce: its semantic NULL is better (0.7263 vs 0.7425), consistent with the
D0/D1 TASK-vs-NULL ≈ 0 result.

Performance coordinates (different recipes, not paired): previous-round best
**0.6850**, RAW-GNN-V Final **0.6295**, this round's best **0.7169**.  The best
model is 0.0319 worse than the previous round's best and 0.0874 behind
RAW-GNN-V; the ≤ 0.6700 target is missed.  Same-split Dev gap to R2_REF: D0
0.6269 vs 0.5477 (**0.0792**), D1 0.6203 vs 0.5638 (**0.0565**).

A likely contributor to the regression relative to 0.6850 is the basis: the
previous round used a **CORE-specific** SVD basis, this round is required to use
`D_CORE = D_ALL[core]`.  The CORE arm degrades (0.6261 → 0.6851 on D0;
0.6164 → 0.6468 on D1), while the ALL arm and its NULL-controlled comparison
improve.  **This is not a controlled basis ablation**: the previous round also
calibrated the generated weights to `1/sqrt(3P)` (W row RMS 0.0181), whereas this
round uses a common preactivation-RMS rule (W row RMS 0.223 for CORE, 0.159 for
ALL).  Because a LayerNorm follows the preactivation, the two initialisations are
close to function-class equivalent, but the optimisation trajectories differ; the
attribution of the CORE regression to the basis alone is therefore **not
established** in this round.

## 8. Structural contribution analysis

Traced arms: `b_D0_ALL-REAL` (best D0 dictionary model) and `b_D0_CORE-REAL`
(mechanism contrast).  Exactly 12 types each (highest first-layer mass), up to
24 Fit and 12 Dev real instances per type, plus size-matched random Dev
occurrences.

* **Exactness.**  `Σ_p f(x_vp) W[p] + b = pre_v` with `W = D B`
  (max |Δ| 2.6e-6 / 3.0e-6); `f` is the total transform value, the marginal
  `log1p(x) − log1p(x−1)` is used only for masking.  Masking one real occurrence
  subtracts its contribution from every root role and recomputes the full
  forward (no linearisation).
* **Where the mass is.**  First-layer mass share by structure size: ALL-REAL
  10.6 / 12.9 / 25.5 / 26.0 / 25.0 % (k = 1…5); CORE-REAL
  14.8 / 22.9 / 32.4 / 20.1 / 9.8 %.  High-order structures carry most of the
  local computation, and the full vocabulary shifts mass toward k = 4–5.
* **Cross-molecule consistency.**  Whole-graph effect sign consistency per type
  0.58–1.0 (most ≥ 0.9); mean |Δ| per occurrence 0.009–0.032.  The *local*
  direction of a role is fixed by the shared weight `W[p]`; that is a
  mathematical consequence of weight sharing and is **not** independent evidence.
* **Real vs matched random.**  The real occurrences with the highest first-layer
  mass change the prediction **less** than size-matched random occurrences:
  real/random |Δ| = 0.568 (ALL-REAL) and 0.411 (CORE-REAL).  High local
  attribution therefore does not imply a large graph-level effect; the
  whole-graph computation cancels part of it.
* **Cases.**  `analysis/trace_D0_b_D0_ALL-REAL.json` keeps 10 success and 10
  failure cases with the real atoms (class/charge/H), bonds, the lower-order
  parents present in the dictionary, the type's Fit DF, the base and masked
  predictions and the prediction delta.  `trace_D0_b_D0_CORE-REAL.json` is the
  contrast.  Masking is a model intervention, not a chemical edit.

![Traceable contribution case](figures/fig6_contribution_case.png)

## 9. Evidence matrix

| judgment | value | evidence |
|---|---|---|
| `HELDOUT_LINEAR_RESPONSE_SIGNAL` | **TRUE** | ALL-RIDGE − CORE-RIDGE Dev R² +0.167/+0.162; ALL-RIDGE 0.9586/0.9577 with Fit 0.9934 |
| `HIGH_ORDER_STRUCTURE_SUBSTITUTES_LOCAL_NONLINEARITY` | **FALSE** | NL gain +0.19/+0.22; ALL-LIN 0.160/0.194 behind ALL-NL; substitution only +0.028/+0.029 |
| `REAL_TAIL_INCREMENT_SIGNAL` | **TRUE (LOG), seed-robust in direction** | coverage +0.0437/+0.0265 (s0), +0.0309/+0.0574 (s1); semantic +0.0188/+0.0370 (s0), +0.0199/+0.0554 (s1); CORE untouched in the NULL |
| `STRUCTURAL_SHARING_WITHOUT_ABSOLUTE_GAIN` | **TRUE** | real > null in both splits and on Valid (+0.0188), but best Valid 0.7169 > 0.6850 and 0.0874 behind RAW-GNN-V |
| `CONTRIBUTION_DRIVEN_STRUCTURAL_DISCOVERY_SIGNAL` | **FALSE (partial)** | D0 TASK > CORE/FREQ/RANDOM (+0.058/+0.044/+0.065); D1 +0.010/+0.014/+0.010 below the 0.015 gate; TASK ≈ TASK-NULL |
| `PERFORMANCE_ADVANCE` | **FALSE** | Valid 0.7169 vs 0.6850 previous, target ≤ 0.6700 |
| `NO_SUPPORTED_ADVANCE` | **FALSE** | three mechanism advances are supported (A, B, B4), none converts into absolute performance |
| `HELDOUT_LINEAR_RESPONSE_SIGNAL` (scale) | scale-sensitive | SCALED-LOG coverage positive, semantic not |

Skipped / not triggered (with reasons): B4-D1 (no D0 gain); C3-D1 (gain ≥ 0.03
but budget); seed-1 replication (budget; trigger fired); Stage E R2 fusion
(gate allowed, budget insufficient — no claim); 25 %/50 % label arms (excluded by
the brief).

## 10. Cost

| family | runs | A100·h |
|---|---:|---:|
| Stage B/B3 (LOG + SCALED-LOG) | 14 | 0.1667 |
| Stage C (2×2) | 8 | 0.0892 |
| Stage B4 | 4 | 0.0409 |
| Stage D (D0 + D1 arms) | 8 | 0.1110 |
| C3 (LOCAL/EARLY) | 2 | 0.0120 |
| Full-Train finals | 5 | 0.0595 |
| Stage D OOF fold trainings (3 splits × 3 folds) | 9 | 0.0231 |
| Seed-1 core triad (2 splits × 3 arms) | 6 | 0.0786 |
| Teacher study / Valid encoding + evaluation | – | 0.0000 (CPU) |
| **total** | **56** | **0.5811** |

CPU: asset rebuild 3 splits ≈ 9 min (parallel), Stage A ≈ 25 min (two splits,
parallel), Stage D discovery/vocab/q ≈ 12 min.  Wall clock ≈ 1 h 25 min of formal
compute; the remainder was implementation, checks and reporting.

## 11. Reproduction

```bash
# P0 assets (per split), then checks
uv run python tracks/.../shared_structural_computation_generalization_v0/code/scg_assets.py --split D0
uv run python tracks/.../shared_structural_computation_generalization_v0/code/scg_checks.py
# Stage A (CPU, one process per split)
uv run python .../code/scg_stageA.py --split D0
# Stage B/C/D via rr batches (configs/batch_*.json)
rr run res sscg-bc-D0 --pool res-gpu0 -- python .../code/scg_batch.py --config .../configs/batch_bc_D0.json
# final queue (lock first), then one-shot Valid
uv run python .../code/scg_final.py --lock .../configs/final_queue.json
rr run res sscg-final1 --pool res-gpu0 -- bash -c "python .../scg_stageD.py --split TR --stage q && python .../scg_final.py --train .../configs/final_batch1.json"
rr run res sscg-valid-eval3 --pool res-local -- bash -c "python .../scg_assets.py --valid && python .../scg_final.py --evaluate"
```

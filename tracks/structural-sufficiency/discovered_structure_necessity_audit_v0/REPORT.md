# REPORT — discovered_structure_necessity_audit_v0

Round: `tracks/structural-sufficiency/discovered_structure_necessity_audit_v0/`
Baseline: `649d2eb5`. Training revision: `c59f809b`; analysis revision is the
commit containing this REPORT. Protocol/config: `PROTOCOL.md`,
`configs/audit.json` (sha256 `e94e419b…a47123`). Corrections: `ERRATA.md`.

Execution regime: `res` (`a100-2`), 2 × NVIDIA A100-SXM4-40GB, driver
`550.163.01`, torch `2.5.1+cu124`, CUDA 12.4, Python 3.12.14, `rr` process
backend, pools `res-gpu0`/`res-gpu1`.  Seed 0.  Official Test was never
constructed, read or evaluated; Official Valid and Teacher were never read.

Cost: Experiment A, six mandatory arms, **1 328 epochs / 0.0491 A100·h**
(target ≤ 0.15, hard cap 0.3), formal wall clock **1 min 51 s**.  Experiment B
uses no GPU training and ran on CPU in seconds.  Total session, including the
failed post-training assembly and analysis, was under 10 min (hard cap 60).

All results are exploratory.  B is a **post-hoc mechanism audit** suggested by
the previous D0/D1 results; it is not independent confirmation.

---

## 0. Five answers

**1. Can retraining recover the prediction loss caused by losing DISC?**
**Almost completely, and the residual is not consistent across splits.**  The
frozen removed-model harm was **0.1417 D0 / 0.0538 D1**.  After full retraining
with the same ALL basis, initial state and recipe, the ALL−DISC residual is
**0.0167 D0 / −0.0031 D1**: 88.2 % / 105.7 % of the frozen loss is recovered
(cross-split mean recovery 93.0 %).  D0 remains at the 0.015 `harm` threshold,
D1 is on the other side of zero.  The 95 % scaffold-bootstrap CI for
`harm_retrain` includes zero on both splits:

| split | harm_retrain | 95 % CI | specificity | 95 % CI |
|---|---:|---|---:|---|
| D0 | **0.0167** | [−0.0115, 0.0461] | **0.0178** | [−0.0069, 0.0444] |
| D1 | **−0.0031** | [−0.0268, 0.0214] | **−0.0047** | [−0.0280, 0.0179] |

The pre-registered gate required both contrasts positive on **both** splits and
each cross-split mean ≥ 0.015.  Neither condition holds globally:
mean `harm_retrain = 0.0068`, mean `specificity = 0.0065`, and D1 is negative.
Verdict: **`RETRAINED_NECESSITY_SIGNAL` is NOT established.**  The qualitative
pattern is strong adaptation recovery, but the strict
`ADAPTATION_RECOVERS_REMOVAL` descriptor (mean residual < 0.005) is also not
triggered; D0's 0.0167 residual is at the meaningful-effect threshold.  We do
not attribute the recovery to a specific replacement mechanism.

**2. Is DISC more irreplaceable than the matched random set?**
**Only on D0, and not with a separated CI.**  D0 `specificity = +0.0178`;
D1 `specificity = −0.0047`; cross-split mean 0.0065, CI spans zero on both.
The matched set is therefore not uniformly less replaceable.  A retrained
model can reallocate computation away from either set; this experiment cannot
claim a stable DISC-specific necessity.

**3. Do the three carboxyl types show a common predictive response?**
**A common direction, not a stable common amplitude.**  With
`δ = pred_full − pred_masked`, all three types have negative median δ in Fit OOF
and Dev: removing each type lowers the prediction.  The positive-sign fraction
is ≤ 0.053 in every type (D0 Fit: 0.006 / 0.053 / 0.028; D1 Fit: 0.007 / 0 / 0),
and core/ext responses have the same sign in 99.4–100 % of molecules.  However,
the range of type medians relative to the pooled IQR is **1.00 D0 Fit, 0.45 D1
Fit, 1.57 D0 Dev, 2.55 D1 Dev**; only D1 Fit satisfies a descriptive
"range < 0.5 IQR" criterion.  Thus common **direction** is supported;
common **magnitude** is not stable across split/Dev.

**4. Is the relation of the common core to the extensions duplicate
computation, additional computation, or still indistinguishable?**
**One core, repeated in three mutually exclusive contexts, with an
approximately additive model response.**  The neutral acid core
`3:28063057:78` is in CORE (D0 roles `[437,438,439]`; D1 `[430,431,432]`) and
covers 12.4/12.5 % of Fit molecules.  Every occurrence of each 4-node type
contains exactly one core occurrence; every target-scope core has exactly one
extension; no core is shared by two extension types.  In scope, extension
occurrences, unique core occurrences and mapped cores are identical
(= 348 D0 / 352 D1), with reuse factor 1.0.  So the 4-node types are not three
independent core counts; they are context-labeled expressions of the same core.
Removing the core alone lowers the prediction (median δ ≈ −0.53 Fit on both
splits), removing the extensions alone lowers it more (≈ −0.77 D0 / −0.46 D1),
and removing both lowers it roughly by the sum (≈ −1.33 / −1.17).  The
interaction is small and inconsistent in sign (−0.009 D0 Fit, −0.204 D1 Fit,
+0.076 D0 Dev, −0.175 D1 Dev), and core/ext δ correlate 0.67–0.92 with the same
sign in ≥ 99 % of molecules.  This supports a **shared core plus additive
context increments**; it does not distinguish a true shared mechanism from
correlated role features, and it is not evidence of three independent
structural facts.

**5. Is there a clear mechanism worth continuing under the fixed-dictionary
route?**
**No.**  The model-recovery/necessity signal is not established (Q1/Q2), and
the carboxyl result is descriptive (Q3/Q4): common direction, nested core,
near-additive response, but split-dependent amplitude and no independent
retraining gain.  Under the pre-registered rule, the fixed-dictionary route's
follow-up model experiments should stop here.  No new module, vocabulary or
seed is proposed.

---

## 1. Experiment A — full structure space

Three arms per split, all from the same calibrated ALL-LEGACY state, same ALL
basis, 11 717 parameters, full 2 856 Fit labels, seed 0, same recipe and
Dev-RMSE checkpoint selection.  Only accessible role rows differ.

| split | arm | roles | removed roles | best Dev RMSE | best epoch | Fit RMSE at best | final Dev |
|---|---|---:|---:|---:|---:|---:|---:|
| D0 | ALL | 29 828 | 0 | **0.5803** | 241 | 0.3812 | 0.5986 |
| D0 | ALL−DISC | 29 728 | 100 | 0.5970 | 185 | 0.4008 | 0.6952 |
| D0 | ALL−MATCH | 29 728 | 100 | 0.5792 | 182 | 0.4168 | 0.6287 |
| D1 | ALL | 29 420 | 0 | **0.6314** | 198 | 0.3886 | 0.6428 |
| D1 | ALL−DISC | 29 332 | 88 | 0.6284 | 124 | 0.4332 | 0.6386 |
| D1 | ALL−MATCH | 29 333 | 87 | 0.6331 | 98 | 0.4505 | 0.6438 |

`harm_retrain = RMSE(ALL−DISC) − RMSE(ALL)`;
`specificity = RMSE(ALL−DISC) − RMSE(ALL−MATCH)`.  The matched set is the first
frozen matched set (seed 1703), not re-drawn.

| split | ALL | ALL−DISC | ALL−MATCH | harm_retrain | harm_frozen | recovered |
|---|---:|---:|---:|---:|---:|---:|
| D0 | 0.5803 | 0.5970 | 0.5792 | +0.0167 | 0.1417 | 88.2 % |
| D1 | 0.6314 | 0.6284 | 0.6331 | −0.0031 | 0.0538 | 105.7 % |

![D0/D1 retraining curves](figures/fig1_retraining_curves.png)

The ALL retrain improves on the old frozen checkpoint on D0 (0.5803 vs 0.5926)
and is essentially unchanged/slightly worse on D1 (0.6314 vs 0.6295), so all
contrasts are within the new retrained baseline, not against the old frozen
number.  Early stopping truncates the
deterministic epoch order; the per-epoch RNG order is identical across arms
(common prefix 232 epochs D0, 148 D1; full hashes verified).

**Hit/non-hit error changes.**  These are separate retrained models, so
non-hit differences are training-reallocation noise, not the role intervention:

| split | arm | hit molecules | RMSE hit (ALL → arm) | Δ hit | RMSE non-hit (ALL → arm) | Δ non-hit |
|---|---|---:|---|---:|---|---:|
| D0 | ALL−DISC | 216 | 0.5836 → 0.6029 | +0.0193 | 0.5778 → 0.5926 | +0.0147 |
| D0 | ALL−MATCH | 230 | 0.5588 → 0.5249 | −0.0339 | 0.5977 → 0.6212 | +0.0235 |
| D1 | ALL−DISC | 206 | 0.6243 → 0.6164 | −0.0079 | 0.6364 → 0.6365 | +0.0002 |
| D1 | ALL−MATCH | 260 | 0.6370 → 0.6542 | +0.0171 | 0.6254 → 0.6099 | −0.0155 |

The D0 DISC hit/non-hit split does not separate cleanly; the D1 DISC hit effect
is negative.  This is consistent with the global gate, not with a stable
DISC-specific necessity.

## 2. Experiment B1 — exact structure relation

The three fixed keys resolve to:

| split | case | type id | k | Fit DF | Fit occ | roles | CORE? |
|---|---|---:|---:|---:|---:|---:|---|
| D0 | `4:16081376593:10584` (T1) | 1020 | 4 | 161 | 164 | 4 | no |
| D0 | `4:16081044817:10584` (T2) | 1189 | 4 | 75 | 75 | 4 | no |
| D0 | `4:16092656977:10584` (T3) | 1098 | 4 | 109 | 109 | 4 | no |
| D1 | T1 | 1019 | 4 | 152 | 155 | 4 | no |
| D1 | T2 | 1168 | 4 | 78 | 78 | 4 | no |
| D1 | T3 | 1079 | 4 | 119 | 119 | 4 | no |

Common core `3:28063057:78` (C H0, O double H0, O single H1):

| split | type id | CORE | roles | Fit DF / occ | coverage | scope ext / core / unique |
|---|---|---:|---|---:|---:|---:|
| D0 | 218 | yes | [437,438,439] | 355 / 358 | 12.43 % | 348 / 348 / 348 |
| D1 | 215 | yes | [430,431,432] | 358 / 361 | 12.54 % | 352 / 352 / 352 |

In target scope (Fit molecules containing at least one extension):

| split | molecules | T1 / T2 / T3 occurrences | ext occurrences | unique core mapped | reuse | shared cores | ext without one core |
|---|---:|---|---:|---:|---:|---:|---:|
| D0 | 345 | 164 / 75 / 109 | 348 | 348 | 1.00 | 0 | 0 |
| D1 | 349 | 155 / 78 / 119 | 352 | 352 | 1.00 | 0 | 0 |

The same identity holds on Dev (D0 49 = 24+10+15; D1 45 = 33+7+5); every
extension occurrence maps to exactly one core, and no core is shared.  Overall
core occurs 358/361 times in Fit, so 10/9 occurrences lie outside the three
fixed extension types; the identity is scope-specific, not global.  The
deterministic relation is `n_ext_occ = n_unique_core = n_core_in_scope`; the
three types are mutually exclusive context extensions of one core, not three
independent structural additions.

## 3. Experiment B2/B3 — response

`δ = pred_full − pred_masked`; positive δ means removal raises the prediction,
negative means removal lowers it.  `C = (y−pred_masked)² − (y−pred_full)² =
2(y−pred_full)δ + δ²`; decomposition max |error| is 3.6e-15 (D0) / 8.9e-16 (D1).

Fit OOF (held-out fold model) medians and IQR:

| condition | D0 n | D0 δ median [IQR] | D0 sign+ | D0 C mean | D1 n | D1 δ median [IQR] | D1 sign+ | D1 C mean |
|---|---:|---|---:|---:|---:|---|---:|---:|
| T1 | 161 | −0.789 [−0.872,−0.680] | 0.006 | 0.991 | 152 | −0.504 [−0.587,−0.440] | 0.007 | 0.343 |
| T2 | 75 | −0.858 [−0.984,−0.801] | 0.053 | 0.166 | 78 | −0.440 [−0.584,−0.368] | 0.000 | 0.337 |
| T3 | 109 | −0.631 [−0.777,−0.531] | 0.028 | 0.457 | 119 | −0.430 [−0.490,−0.337] | 0.000 | 0.053 |
| core | 345 | −0.531 [−0.720,−0.387] | 0.017 | 0.312 | 349 | −0.531 [−0.654,−0.446] | 0.000 | 0.290 |
| ext | 345 | −0.774 [−0.874,−0.647] | 0.023 | 0.643 | 349 | −0.464 [−0.551,−0.387] | 0.003 | 0.243 |
| both | 345 | −1.327 [−1.524,−1.105] | 0.017 | 1.906 | 349 | −1.174 [−1.468,−0.981] | 0.000 | 1.533 |

Dev medians (n = 49 D0 / 45 D1; all sign+ = 0):

| condition | D0 median | D0 C mean | D1 median | D1 C mean |
|---|---:|---:|---:|---:|
| T1 | −0.837 | 0.959 | −0.618 | 0.437 |
| T2 | −1.315 | 2.383 | −0.821 | 0.911 |
| T3 | −0.961 | 1.803 | −0.421 | 0.262 |
| core | −0.621 | 0.937 | −0.589 | 0.483 |
| ext | −0.971 | 1.508 | −0.601 | 0.491 |
| both | −1.487 | 3.466 | −1.395 | 2.192 |

![Dev signed carboxyl response](figures/fig2_carboxyl_response.png)

Single/multi: only T1 has multiple occurrences (D0 Fit: 160 single, 1 multi;
D1 Fit: 151 single, 1 multi; all Dev single).  The single T1 multi molecule has
the **opposite** sign (+0.611 D0, +0.104 D1); with n = 1 this is not a stable
subgroup and is reported only as a caveat.

Interaction (`δ_both − δ_core − δ_ext`) on the common set:

| split | Fit mean | Dev mean | core/ext δ corr Fit/Dev | same sign Fit/Dev |
|---|---:|---:|---|---|
| D0 | −0.009 | +0.076 | 0.869 / 0.919 | 0.994 / 1.000 |
| D1 | −0.204 | −0.175 | 0.704 / 0.668 | 0.997 / 1.000 |

The both-response is close to the sum of core and ext (e.g. D0 Fit medians
−0.531 + −0.774 = −1.305 vs both −1.327).  The interaction is small relative to
the core/ext amplitudes, and its sign is not stable; the data support a shared
core plus approximately additive context increments, not a strong synergy.

**Family comparison (B3).**  OOF family median (EXT δ over unique common
molecules) versus exact-type medians, and Dev type medians:

| split | OOF family | OOF T1/T2/T3 | Dev T1/T2/T3 | Dev − OOF family |
|---|---:|---|---|---|
| D0 | −0.774 | −0.789 / −0.858 / −0.631 | −0.837 / −1.315 / −0.961 | −0.063 / −0.541 / −0.187 |
| D1 | −0.464 | −0.504 / −0.440 / −0.430 | −0.618 / −0.821 / −0.421 | −0.154 / −0.357 / +0.043 |

Range of type medians / pooled IQR: D0 Fit 1.00, D1 Fit 0.45, D0 Dev 1.57,
D1 Dev 2.55.  **Common direction** is consistent; **common amplitude** is only
descriptively true for D1 Fit and fails on Dev.  T2 is the strongest response
on both Dev splits, but it has only 10 / 7 molecules; this is a context
difference, not a stable ranking.

`C` is not a pure response measure: D0 Fit T2 has a more negative δ median than
T1, but a much smaller mean C (0.17 vs 0.99), because its residual
`y − pred_full` is different.  Type-level C differences therefore mix response
and residual; all response conclusions above use δ, and C is reported for task
error only.

## 4. Checks

`analysis/checks_all_D0.json` and `checks_all_D1.json`: **pass on both splits**.

* A: identical initial state, 11 717 parameters, full 2 856 Fit rows and
  identical row hashes; per-epoch RNG order verified (full hashes and common
  prefix); checkpoint replay max |Δ| 1.7e-6; bootstrap points equal the direct
  RMSE differences; no Valid/Test.
* A role sets: ALL 29 828 / 29 420; DISC removes 100 / 88 roles; MATCH removes
  100 / 87; q reconstruction exact; non-removed atoms unchanged.
* B: core is in CORE; extensions are not; extension occurrence counts match the
  dictionary exactly (164/75/109 D0; 155/78/119 D1); every extension has one
  core; no shared core; decomposition closure < 1e-14; checkpoint replay
  1.5e-6 / 1.2e-6 Dev and 1.7e-6 / 1.8e-6 OOF; OOF fold isolation verified from
  the frozen fold records; no Teacher/Valid/Test.
* `tests/` is intentionally minimal; the A/B checks are the executable
  correctness evidence for this round.

## 5. Cost and artifacts

| family | runs | epochs | A100·h |
|---|---:|---:|---:|
| Experiment A, D0 (3 arms) | 3 | 758 | 0.0294 |
| Experiment A, D1 (3 arms) | 3 | 570 | 0.0197 |
| **A total** | **6** | **1 328** | **0.0491** |
| Experiment B (inference only) | 0 training | 0 | 0 |

Formal wall clock 15:25:29 → 15:27:20 (1 min 51 s); B and figures added a few
CPU minutes.  No seed beyond 0; no hyper-parameter search; no Teacher, Valid or
Test access.

Tracked artifacts: `PROTOCOL.md`, `ERRATA.md`, `configs/audit.json`, `code/`
(`aud_common.py`, `aud_necessity.py`, `aud_structures.py`, `aud_carboxyl.py`,
`aud_checks.py`, `aud_summary.py`, `aud_figures.py`), `analysis/necessity_*.json`,
`analysis/necessity_curves_*.csv`, `analysis/necessity_gate.json`,
`analysis/structure_relation_*.json`, `analysis/carboxyl_response_*.json`,
`analysis/carboxyl_molecules_*.csv`, `analysis/checks_*.json`,
`figures/fig1_retraining_curves.png`, `figures/fig2_carboxyl_response.png`.
The local `results/` run dirs and `analysis/*.npz` are git-ignored.

## 6. Limits and stopping decision

* D0/D1 are reused development splits, single seed, 504 Dev molecules; no blind
  test.  CIs are wide and both A contrasts include zero.
* A retrained arm has its own optimization path; the non-hit error changes are
  not an intervention effect.
* B is post-hoc and descriptive; the three types were chosen from the previous
  D0/D1 result.  The common core can be described exactly, but a unique
  computational mechanism is not identified.
* The nested-core relation is scope-specific: 10/9 core occurrences in Fit are
  outside the three extension types.
* No necessity signal and no stable DISC-specific advantage were established.
  The fixed-dictionary follow-up model experiments stop here.  No new module,
  vocabulary, architecture or seed is proposed.

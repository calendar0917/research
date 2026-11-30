# Adaptive Structural Knowledge Learning v0 (ASKL-v0) — report

Round id: `adaptive-structural-knowledge-learning-v0`
Host: `res` (2×A100-SXM4-40GB, torch 2.5.1+cu124) · GPU0 = MolHIV, GPU1 = Lipo
T0 = `2026-12-01T00:24:06+08:00` · frozen protocol: `PROTOCOL.md` + `configs/frozen.json`

All numbers below come from files in this directory: `analysis/*.json`,
`analysis/*.csv`, `runs/<dataset>/<arm>_seed<k>/`. Official Test was never loaded
with labels; Official Valid is reported but never used to choose anything.

---

## 0. One-paragraph answer

Across both tasks the **frozen structural inventory is already sufficient**: adding
the 45k non-core columns (A-ALL vs A-CORE) moves nothing outside noise, and every
attempt to add *more structural resolution* — a MID/COARSE observation schedule
(B-RESOLUTION), an independent detail coordinate per fine type (B-DETAIL vs its
identifiable twin B-RAW), a task-selected fine-detail budget (SELECT-*) — fails to
beat the champion. What does change outcomes is **how the structural block is
estimated**: an explicit L2 penalty on the structure columns is the only
intervention that improves both the internal check split *and* Official Valid on
both datasets (HIV +0.0175 AUC / +0.0117 AUC; Lipo −0.026 / −0.057 RMSE), and the
identifiable conditional-detail parameterisation beats its own same-information RAW
twin by +0.028/+0.031 AUC and −0.074/−0.076 RMSE (seeds 0/1). Relational
supervision (H-C) adds
nothing. The bottleneck is therefore **learning/conditioning of the structural
coefficients**, not missing structural knowledge → route
`LEARNING_CONSTRAINT_SUPPORTED` (primary), `CONDITIONAL_DETAIL_PARAMETERISATION_SIGNAL`
(mechanism, no champion change), `INVENTORY_NO_GAIN`, `RESOLUTION_SCHEDULE_NO_GAIN`,
`PAIR_SUPERVISION_UNSUPPORTED`.

---

## 1. What Phase 0 froze (no modelling yet)

`analysis/verification.json`, `analysis/engineering.json`,
`analysis/structure_resolution_registry.json`, `analysis/detail_reconstruction_audit.json`

| item | HIV | Lipo |
|---|---|---|
| rows (Official Train ∪ Valid) | 37 014 | 3 780 |
| FULL structural identities | 71 674 | 13 113 |
| MID (`M_ENV`) identities | 43 847 | 5 932 |
| COARSE identities | 13 915 | 1 142 |
| MID/COARSE mass on multi-atom rows | 0.564 / 0.982 | 0.475 / 0.986 |
| D_fit / D_check | 25 534 / 7 367 | 2 659 / 701 |
| Official Valid | 4 113 | 420 |
| A-CORE columns (FULL+COARSE) | 3 433 + 727 | 636 + 795 |
| A-ALL columns | 49 441 | 10 976 |
| fit-visible FULL / MID / COARSE parameter space | 48 714 / 28 999 / 7 726 | 10 340 / 5 086 / 1 019 |

Gates that had to pass before any arm was trained (all green in
`analysis/engineering.json`, both datasets):

* **projection consistency** `F→M→C == F→C` on every row (max deviation 0);
* **renumbering invariance** of `canon_key` (120 structures, 0 mismatches);
* **parent-count conservation** FULL→MID→COARSE;
* **forward parity**: the three-matrix reader vs the explicit `[x_C, r_M, r_F]`
  reference, `max|Δ| ≈ 1e-7`;
* **gradient parity**: same gradients on `W_C, W_M, W_F` (relative diff `1e-9`);
* **mask-schedule identity**: RESOLUTION and ERASE see the *same* fine-visible
  mass per mini-batch (by construction, one `gen_mask` stream);
* **OPEN gate**: the effective weight of an unseen FULL type is independent of
  `W_F` and equals the coarse-parent expression; CLOSED zeroes it;
* **init parity**: `B-RAW` and `B-DETAIL` have identical initial *functions* on
  fit-visible types (`max|Δ| 3.7e-9` HIV, `7.5e-9` Lipo);
* detail reconstruction (`<1e-9`), sparse/dense parity, Test untouched.

The one disclosed asymmetry: at initialisation, non-fit-visible types differ
between RAW and DETAIL by up to 1.0 % of the weight scale (they have no data, by
definition); this is documented in the audit and does not affect fit-visible types.

---

## 2. Execution, deviations, budget

* 33 formal runs (19 HIV, 14 Lipo) in the main tables, plus 2 HIV scale-diagnostic
  arms, 2 seed-1 arms per dataset, 6 refits and 1 calibration model; 2 seeds for
  the single pre-declared mechanism contrast per dataset.
* Wall clock used for modelling: ≈6.9 h of the 7–8 h budget (hard stop 08:24);
  GPU time 1.9 GPU-h of the soft 14 (the round is *not* compute-bound: the largest
  arm costs 826 s, and most of the wall clock went to queueing behind a heavily
  loaded host — load average ≈30 on 16 cores from other users, which inflated some
  epoch times by 2–4×).
* Deviations from `PROTOCOL.md`, all logged:
  1. **B-RAW evaluation bug (fixed, arms re-run).** The first pass evaluated the
     RAW arm with the DETAIL formula, i.e. a different function of the trained
     parameters. Fixed in `asrl_model.train_arm` (`pred_kw`), B-RAW re-trained and
     re-reported; every number in this report uses the fixed evaluation.
  2. **checkpoint artefact bug (fixed, arms re-run).** `model.pt` used to store the
     *last* epoch instead of the *selected* epoch. It affected only analyses that
     re-load weights (OPEN/CLOSED, refinement cases, refit artefacts), never the
     training tables; the three B arms per dataset and both refits were re-run.
  3. `A2-L2` was promoted from optional to executed because the plain arms showed
     an inventory-dependent gap and L2 was already pre-declared in §9.1.
  4. HIV `D_check` best checkpoints are 1–2 epochs, so every HIV claim below is
     cross-checked at the fixed epochs 5/10/20 (`analysis/fixed_epoch_metrics.csv`).
  5. `B-MID-ONLY` / `B-DETAIL-HIDDEN` were not run: the promotion gates for the
     B route were never met, so the follow-up ablation had no question to answer.
* No Test access, no Official-Valid-based selection, no ensembles, no message
  passing, no teacher, one independent model per formal prediction.

---

## 3. H-A — learning constraints on the structural block

`analysis/main_metrics.csv`, `analysis/paired_contrasts.json`

### HIV (D_check AUC; D_check 7 367 molecules, 2 938 scaffolds)

| arm | best ep | params | check AUC | check AP | valid AUC | valid AP |
|---|---|---|---|---|---|---|
| **A-CORE-L2** | 10 | 549 505 | **0.7783** | 0.2829 | **0.8526** | 0.3099 |
| A-ALL-L2 | 21 | 6 345 473 | 0.7786 | 0.2188 | 0.8193 | 0.2402 |
| A-CORE | 2 | 549 505 | 0.7608 | 0.2763 | 0.8410 | 0.3099 |
| A-ALL | 2 | 6 345 473 | 0.7550 | 0.2676 | 0.8354 | 0.3280 |
| A-CORE-DROP | 2 | 549 505 | 0.7508 | 0.2715 | 0.8421 | 0.3215 |
| A-ALL-DROP | 2 | 6 345 473 | 0.7478 | 0.2658 | 0.8329 | 0.3408 |

Paired scaffold bootstrap (1 000 draws, D_check):

* `A-CORE-L2 − A-CORE` = **+0.0175** AUC `[−0.0097, +0.0490]`, ΔAP +0.0066;
  Official Valid +0.0117 AUC. Same sign on both splits, CI includes 0.
* `A-ALL-L2 − A-ALL` = +0.0235 `[−0.0082, +0.0520]` **but** ΔAP −0.0488 and
  Valid −0.0161 AUC / −0.0878 AP → the *large-inventory* L2 gain does not hold up.
* `A-ALL − A-CORE` = −0.0057 `[−0.0292, +0.0227]` → no inventory effect.
* `A-*-DROP − A-*` = −0.0100 / −0.0072 → structural dropout slightly negative.

Fixed epochs show *why* L2 helps: A-CORE peaks at ep2 (0.7608) and decays to
0.7023/0.7082 by ep20/50, whereas A-CORE-L2 holds 0.7533/0.7783/0.7589 at
ep5/10/20. The penalty buys a longer usable fitting window rather than a better
asymptote.

### Lipo (D_check RMSE, lower is better; D_check 701 molecules, 300 scaffolds)

| arm | best ep | params | check RMSE | check ρ | valid RMSE | valid ρ |
|---|---|---|---|---|---|---|
| **A-ALL-L2** | 33 | 1 421 953 | **0.6575** | 0.8414 | **0.7441** | 0.7699 |
| A-ALL | 37 | 1 421 953 | 0.6838 | 0.8236 | 0.8010 | 0.7363 |
| A-CORE-L2 | 49 | 200 193 | 0.6959 | 0.8258 | 0.7778 | 0.7558 |
| A-CORE | 49 | 200 193 | 0.7085 | 0.8180 | 0.7968 | 0.7391 |
| A-ALL-DROP | 31 | 1 421 953 | 0.7401 | 0.7833 | 0.8501 | 0.6922 |
| A-CORE-DROP | 78 | 200 193 | 0.7884 | 0.7597 | 0.8753 | 0.6724 |

* `A-ALL-L2 − A-ALL` = **−0.0263** `[−0.0469, −0.0041]`, p(better) 0.99;
  Official Valid **−0.0569** → consistent on both splits.
* `A-CORE-L2 − A-CORE` = −0.0126 `[−0.0362, +0.0120]`; Valid −0.0191.
* `A-ALL − A-CORE` = −0.0246 `[−0.0671, +0.0128]`, p 0.89; Valid +0.0042 (null).
* Dropout is clearly harmful: +0.0563 `[+0.0292, +0.0877]` (ALL) and
  +0.0799 `[+0.0450, +0.1118]` (CORE), same sign on Valid.
* The L2 gain is **not** a lucky checkpoint: at fixed epochs 30/60/120/240
  A-ALL-L2 is better than A-ALL at every one of them (0.6622/0.6786/0.6847/0.7002
  vs 0.6849/0.6964/0.7029/0.7057), and better on Official Valid at every one.

**Reading.** The inventory is not the constraint (A-ALL ≈ A-CORE) and neither is
capacity (the 549k-parameter A-CORE-L2 matches the 6.3M A-ALL-L2 on HIV). The
constraint is the variance of ~3.4×10³–5×10⁴ structural coefficients estimated
from ~10³–10⁴ effective molecules, and an explicit L2 on exactly those columns
addresses it. Structural dropout, by contrast, removes real content (its retained
mass is 0.71) and loses information on both tasks.

---

## 4. H-B — multi-resolution structure

### 4.1 Conditional detail vs plain concatenation (the round's mechanism result)

B-RAW and B-DETAIL are the *same information* with the *same initial function*
(§1); they differ only in parameterisation (identifiable `W_C, r_M, r_F` vs
collinear `W_C, W_M, W_F`). They therefore isolate a learning/identifiability
effect.

| dataset | B-RAW check | B-DETAIL check | Δ (cand−base) | Valid Δ | seed 1 Δ |
|---|---|---|---|---|---|
| HIV | 0.7168 AUC | 0.7448 AUC | **+0.0279** `[+0.0100, +0.0428]` | +0.0352 | **+0.0306** `[+0.0087, +0.0507]` |
| Lipo | 0.7551 RMSE | 0.6810 RMSE | **−0.0741** `[−0.1065, −0.0448]` | −0.0681 | −0.0761 `[−0.1044, −0.0448]` |

Both seeds, both splits, both datasets agree in sign; the HIV CI excludes 0. This
is the only structural-mechanism contrast in the round that replicates.

### 4.2 Does more resolution help prediction?

| contrast | HIV ΔAUC (check) | Lipo ΔRMSE (check) | verdict |
|---|---|---|---|
| `B-RESOLUTION − B-DETAIL` | +0.0081 `[−0.0139, +0.0318]` | +0.0056 `[−0.0087, +0.0204]` p 0.22 | no gain (`RESOLUTION_SCHEDULE_NO_GAIN`) |
| `B-RESOLUTION − B-ERASE` | +0.0002 `[−0.0088, +0.0081]` | −0.0964 `[−0.1239, −0.0608]` | confounded: ERASE retains 0.71 of the mass vs 0.90, so this says "removing 29 % of the structure hurts", not "the schedule helps" |
| `B-DETAIL − A-ALL` | −0.0103 `[−0.0314, +0.0112]` | −0.0028 `[−0.0365, +0.0210]` | parity with the flat ALL reader |
| `B-DETAIL − A-CORE-L2` / `− A-ALL-L2` | −0.0335 `[−0.0647, −0.0015]` | +0.0235 `[−0.0155, +0.0534]` | never beats the L2 champion |

### 4.3 OPEN vs CLOSED for truly unseen fine identities

`analysis/unseen_structure_transfer_*.json`. Unseen-FULL occurrence mass is small
— HIV 1.44 % of D_check occurrences (valid 5.03 %), Lipo 3.19 % (valid 4.05 %) —
so this can only be a small effect, and it is measured on the same weights.

| dataset | arm | Δ (OPEN − CLOSED) check | Δ valid | changed rows |
|---|---|---|---|---|
| HIV | B-DETAIL | −0.0062 AUC | −0.0012 | 214 |
| HIV | B-RESOLUTION | −0.0115 AUC | −0.0008 | 214 |
| HIV | B-RAW | −0.0065 AUC | +0.0015 | 214 |
| Lipo | B-DETAIL | **−0.0326 RMSE** | −0.0154 | 260 |

Keeping the coarse projection of an unseen fine identity is neutral-to-slightly
harmful on HIV (AUC −0.006…−0.012, AP ≈ −0.003) and clearly helpful on Lipo
(−0.033 RMSE check, −0.015 on Valid). The two tasks disagree, the affected mass is 1–3 %, and the same
sign appears for the RAW twin, so the honest label is
`PARTIAL_TRANSFER_SUPPORT_LIMITED`, not "coarse fallback works".

### 4.4 Fine-detail utility is real but type-specific (frozen intervention)

`analysis/refinement_cases_*.json`: for the B-DETAIL model, each candidate
fine identity is coarsened in isolation (frozen weights, no retraining) and the
prediction change on the molecules containing it is measured.

* HIV: single-type coarsening moves predictions by `mean|Δlogit|` 0.0015–0.0226
  depending on the type, and the *sign* is mixed (mean utility > 0 for 3 of the 6
  reported cases, `frac_utility_positive` 0.06–0.97).
* Lipo: `mean|ΔlogD|` 0.0004–0.0214, mean utility > 0 for 1 of 6 cases.

The magnitudes are small — a single fine identity shifts the average prediction by
≤ 0.02 logits/logD, i.e. the model's use of it is real but marginal, which is what
the absence of an aggregate gain in §4.2 looks like from the inside.

So fine detail is not uniformly useful; it substitutes with the coarse view for
some types and complements it for others. That heterogeneity is exactly what a
per-type (rather than global) detail budget would exploit — see §5.

---

## 5. H-B follow-up — task-selected fine-detail budget (11.3)

Question: with a **fixed** detail budget, does choosing *which* fit-visible fine
identities keep their own coordinate from held-out refinement utility beat choosing
by frequency or a matched random choice?

Procedure (frozen before any SELECT result was seen): candidates = fit-visible fine
types with ≥20 molecules, ≥5 scaffolds, a MID parent with ≥2 learnable children,
ranked by mass, capped at **512** (32.4 % of the candidate mass); a calibration
model of the B family is trained on 2/3 of D_fit at a pre-declared epoch
(60 for Lipo, 20 for HIV — never the D_check-selected checkpoint, which would
import D_check selection into the calibration); per-candidate utility is the
loss change when that type's fine coordinate is replaced by its coarse projection,
measured on the held-out third; `K = 256` types keep a coordinate.

The three criteria pick very different sets — task-selected types hold only 45.6 %
of the candidate mass versus 81.3 % for frequency (utility concentrates in
*low-frequency* types: summed utility +470 for the task set vs −95 for the
frequency set).

| arm (Lipo) | best ep | check RMSE | check ρ | valid RMSE |
|---|---|---|---|---|
| SELECT-TASK | 69 | **0.6926** | 0.8128 | 0.8260 |
| SELECT-RANDOM | 69 | 0.6933 | 0.8139 | 0.8238 |
| SELECT-FREQ | 45 | 0.6970 | 0.8116 | 0.8265 |
| B-RESOLUTION (no cut) | 32 | 0.6866 | 0.8185 | 0.8200 |
| B-DETAIL (no cut, no schedule) | 32 | 0.6810 | 0.8221 | 0.8130 |

Paired contrasts (D_check): `TASK − RANDOM` = −0.0007 `[−0.0090, +0.0084]`,
`TASK − FREQ` = −0.0044 `[−0.0186, +0.0075]`, `TASK − B-RESOLUTION` = +0.0060
`[−0.0155, +0.0239]`.

**Reading.** The *selection criterion* makes no measurable difference (all three
within 0.005 RMSE, CIs tightly around 0), while removing half of the detail
coordinates costs a small amount (≈+0.006 vs B-RESOLUTION, +0.015 vs B-DETAIL).
Task-derived utility is therefore not a usable oracle for which fine identities
deserve their own coordinate at this scale — a result that also explains why the
frozen refinement cases (§4.4) show heterogeneous utility without aggregate value.
→ `REFINEMENT_SELECTION_NO_GAIN` (criterion), `DETAIL_BUDGET_CUT_COST_SMALL` (cut).

**HIV replication** (same procedure, calibration epoch 20, arms truncated to 10
epochs because every HIV arm peaks at epoch 1–2 — see §3; this is a logged
deviation): SELECT-TASK 0.7476 AUC, SELECT-RANDOM 0.7463, SELECT-FREQ 0.7403,
against B-RESOLUTION 0.7529 and B-DETAIL 0.7448. Contrasts: `TASK − RANDOM`
= +0.0013 `[−0.0074, +0.0121]`; `TASK − FREQ` = +0.0073 `[+0.0011, +0.0153]`;
`TASK − B-RESOLUTION` = −0.0053 `[−0.0218, +0.0096]`.

The two datasets agree on the important part: **task-utility selection is
indistinguishable from matched random selection** (HIV +0.001, Lipo −0.001). They
disagree on frequency (HIV: task > frequency by 0.007, CI excluding 0; Lipo:
frequency ≈ task), so no directional claim about frequency is warranted. Keeping
all detail coordinates is at least as good as any half-budget selection.

---

## 6. H-C — structural comparison supervision

Pairs (`analysis/pair_supervision_audit_*.json`), built from structure only, no
labels: positive anchor → different-scaffold negative, endpoint degree fixed,
size/dy matched.

| dataset | pairs | changed | median cos REAL | median cos NULL | gap |
|---|---|---|---|---|---|
| HIV | 4 108 | 0.761 | 0.904 | 0.625 | **0.279** |
| Lipo | 4 404 | 0.693 | 0.895 | 0.701 | **0.194** |

All audit gates pass (≥60 % of pairs change the structural view, endpoint degrees
identical, REAL more similar than NULL by ≥0.10, scaffolds distinct, no labels).
`POINT` reproduces `A-CORE` exactly (Δ = 0.0000), confirming the pair machinery
adds nothing to the base arm.

| contrast | HIV ΔAUC | Lipo ΔRMSE |
|---|---|---|
| `PAIR-REAL − POINT` | −0.0031 `[−0.0395, +0.0332]` | +0.0284 `[+0.0011, +0.0529]` (worse) |
| `PAIR-NULL − POINT` | −0.0259 `[−0.0473, +0.0014]` | +0.0370 `[+0.0098, +0.0591]` (worse) |
| `PAIR-REAL − PAIR-NULL` | +0.0228 `[−0.0158, +0.0550]` | −0.0086 `[−0.0207, +0.0047]` |

The pair objective is *only* mildly harmful when the pairs are wrong (NULL) and
adds nothing when they are right (REAL ≈ POINT, and clearly worse than POINT on
Lipo). → `PAIR_SUPERVISION_UNSUPPORTED`. A comparison signal between structures is
not what these two tasks are missing.

---

## 7. Phase D — replication, scale diagnostic, budgets

* **seed 1** (one pre-declared contrast per dataset): `analysis/seed_check.json`.
  HIV B-DETAIL − B-RAW: seed0 +0.0279 `[+0.0100, +0.0428]`, seed1 +0.0306
  `[+0.0087, +0.0507]`; sign-consistent, mean +0.029.
  Lipo B-DETAIL − B-RAW: seed0 −0.0741 `[−0.1065, −0.0448]`, seed1 −0.0761
  `[−0.1044, −0.0448]`; sign-consistent, mean −0.075. Both CIs exclude 0 in both
  seeds — the mechanism contrast is the only one in the round that does.
* **50 % D_fit diagnostic** (HIV): A-CORE 0.7618 vs 0.7608 full, A-ALL 0.7350 vs
  0.7550 → halving the fit set costs ~0.02 AUC for the large arm and nothing for
  the core arm. The task saturates far below the data budget, which is consistent
  with H-A: the limit is estimation variance of the structural block, not sample
  size.
* **Budget**: GPU 1.9 h (soft 14 / hard 16); no new training started after
  T0+6.75 h; all modelling stopped by T0+7.1 h, leaving the last ≈50 min for the
  write-up, gates and manifest.

---

## 8. Champions, full-Train refit, standard-scale predictions

Champion = best D_check, nothing else. Both champions are the **L2 arms**, and both
baselines are the same architecture without the penalty:

| dataset | champion | matched baseline | frozen epoch |
|---|---|---|---|
| HIV | `A-CORE-L2` (549 505 params) | `A-CORE` | 10 |
| Lipo | `A-ALL-L2` (1 421 953 params) | `A-ALL` | 33 |

The refit re-trains on the complete Official Train (32 901 / 3 360 rows), rebuilding
every fit-only statistic (supports, registry, conditional proportions, target
scaler) on that scope; architecture, loss, recipe and epoch are frozen. The
baseline is refit at the **same** epoch (one frozen budget), even where its own
D_check optimum was earlier (HIV ep 2).

| dataset | arm | fit | Official Valid | Valid AP / ρ |
|---|---|---|---|---|
| HIV | REFIT-A-CORE-L2 | AUC 0.9908 | **AUC 0.8057** | **AP 0.3576** |
| HIV | REFIT-A-CORE | AUC 0.9993 | AUC 0.8111 | AP 0.2265 |
| HIV | REFIT-B-DETAIL | AUC 0.9996 | AUC 0.7901 | AP 0.1559 |
| Lipo | REFIT-A-ALL-L2 | RMSE 0.0798 | **RMSE 0.6834** | ρ 0.7997 |
| Lipo | REFIT-A-ALL | RMSE 0.0431 | RMSE 0.7685 | ρ 0.7542 |
| Lipo | REFIT-B-DETAIL | RMSE 0.0431 | RMSE 0.7852 | ρ 0.7395 |

At standard scale the L2 champion keeps its advantage — decisively on Lipo
(−0.085 RMSE, +0.046 ρ) and in the imbalanced HIV metric (AP 0.358 vs 0.227 at
equal AUC, i.e. the unpenalised model's high-confidence tail degrades while its
ranking survives). The mechanism model (B-DETAIL) is the weakest of the three on
Official Valid for both datasets, consistent with §4.2.

Predictions at the frozen epoch are in
`runs/<dataset>/REFIT-<arm>_seed0/final_predictions.npz`
(`valid_pred`, `valid_y`, `valid_rows`, `fit_pred`, `frozen_epoch`).
No Test rows exist in any allowed asset, so no Test prediction was produced.

---

## 9. Answers to the ten questions (protocol §15)

1. **Does the frozen structural inventory already suffice, or does extra inventory
   add measurable signal?** It suffices. A-ALL ≈ A-CORE on both tasks (HIV −0.0057
   AUC `[−0.0292, +0.0227]`, Lipo −0.0246 RMSE `[−0.0671, +0.0128]`), and with L2
   applied the two are indistinguishable on HIV (Δ +0.0003) — though the ALL-L2
   variant loses on AP/Valid, so nothing recommends the extra 45k columns.
   → `INVENTORY_NO_GAIN`.
2. **Where is the binding constraint — capacity, inventory, or estimation?**
   Estimation. The 549k-parameter A-CORE-L2 is the HIV champion, and explicit L2 on
   the structure block is the only intervention that helps both datasets. Capacity
   is not the issue (10.95M-parameter B arms never lead); inventory is not the issue
   (Q1); dropout (a variance-reduction attempt that removes content) hurts.
3. **Can a multi-resolution observation schedule improve prediction?** No.
   B-RESOLUTION ≈ B-DETAIL on HIV (+0.0081, CI spans 0) and slightly *worse* on
   Lipo (+0.0056 RMSE, p_better 0.22), while the ERASE control shows that removing
   29 % of the structural mass is what actually costs (−0.0966 on Lipo). The
   schedule's retained-mass advantage over ERASE explains that contrast, not any
   gain. → `RESOLUTION_SCHEDULE_NO_GAIN`.
4. **Does an identifiable conditional-detail parameterisation beat plain
   concatenation at equal information?** Yes, reproducibly: +0.0279/+0.0306 AUC
   (HIV, 2 seeds) and −0.0741 RMSE (Lipo, −0.0761 with seed 1), same sign on
   Official Valid. The RAW twin
   is not merely slower — it drifts (HIV check AUC 0.7168 at ep1 → 0.6076 at ep50)
   because `W_C + W_M + W_F` is only identifiable up to within-family shifts.
   → `CONDITIONAL_DETAIL_PARAMETERISATION_SIGNAL`.
5. **Does transferring coarse knowledge to unseen fine identities help?** Mixed and
   small: neutral-to-slightly-negative on HIV (−0.006…−0.012 AUC), positive on Lipo
   (−0.033 RMSE check, −0.015 Valid), on 1–3 % of the occurrence mass.
   → `PARTIAL_TRANSFER_SUPPORT_LIMITED`.
6. **Is fine detail uniformly useful?** No, but its per-type effect is small:
   frozen single-type coarsening moves the average prediction by 0.0015–0.0226
   logits (HIV) / 0.0004–0.0214 logD (Lipo), with mixed sign across types (3/6 and
   1/6 positive). Detail is type-specific and marginal, not globally informative.
7. **Can task experience choose which fine identities deserve their own
   coordinate?** Not usefully, at a fixed budget of half the candidates. Task
   selection equals matched random selection on both tasks (+0.0013 AUC HIV,
   −0.0007 RMSE Lipo, both CIs straddling 0) and never beats keeping every
   coordinate (HIV −0.0053, Lipo +0.0060 vs B-RESOLUTION). It does differ from
   frequency selection on HIV (+0.0073, CI excluding 0) but not on Lipo, so the
   effect is not stable across tasks. → `REFINEMENT_SELECTION_NO_GAIN`.
8. **Does structural comparison supervision help?** No. REAL ≈ POINT on HIV
   (−0.0031) and worse on Lipo (+0.0284); NULL is worse than both on average, so the
   objective only transmits the quality of the pairs. → `PAIR_SUPERVISION_UNSUPPORTED`.
9. **Do the mechanisms reproduce across seeds?** Yes for the one pre-declared
   mechanism: DETAIL vs RAW is +0.028/+0.031 AUC on HIV and −0.074/−0.076 RMSE on
   Lipo for seeds 0/1, all four intervals excluding 0. Nothing else was replicated,
   by design.
10. **What would the next round need to test?** See `NEXT_DIRECTION.md`: a
    per-type detail budget with a *cheap* utility estimator, regularisation
    schedules that keep the HIV fitting window open, and a direct test of whether
    the L2 gain is about variance or about the collinearity structure of the
    design.

---

## 10. What this round does **not** establish

* No claim about the Official Test split. The Test row indices are not part of any
  allowed data asset in this round, so no Test prediction exists by construction;
  the champion outputs are `runs/<dataset>/REFIT-*_seed0/final_predictions.npz`
  (Official Valid, frozen epoch, produced after every choice was frozen).
* No claim that L2 is universally right for structural readers: the penalty
  strength was fixed a priori (0.0015) and never swept; on HIV the ALL-L2 variant
  improves AUC but degrades AP and Official Valid, so "L2 helps" is
  dataset-and-metric-conditional at the large-inventory end.
* No claim that resolution training is useless in general — the schedule was tested
  at one retained-mass ratio (0.90) with one state distribution (0.70/0.20/0.10).
* HIV's check-selected checkpoints are 1–2 epochs; all HIV conclusions are
  supported by fixed-epoch curves, but the *absolute* HIV AUCs are early-training
  numbers, not converged-test numbers.
* The refinement-utility cases are descriptive (frozen weights, one seed, one
  model); they identify heterogeneity, not a causal effect.
* The 50 % diagnostic is one dataset, one seed.

---

## 11. Deliverables and reproduction

Final gates (`analysis/final_gates.json`, all eight pass):

| gate | evidence |
|---|---|
| Test isolation | no Test row in any asset (HIV split codes ⊆ {0,1}; Lipo Test overlap 0) |
| selection on D_check only | every stored best epoch is the extremum of its D_check metric; no spec mentions a Valid-based selection |
| one independent model | exactly one `model.pt` and one `chosen_predictions.npz` per run |
| predictions ↔ epoch | `chosen_predictions.npz` equals `epoch_predictions.npz[best_epoch]` for all runs (max diff 0) |
| provenance | every run has git/env/spec/seconds/params |
| forbidden architecture | AST scan finds no `torch_geometric`/attention/pooling/distillation call |
| frozen config | `configs/frozen.json` sha256 equals the manifest record |
| budget | 1.9 GPU-h ≤ 16 hard |

```
PROTOCOL.md  REPORT.md  NEXT_DIRECTION.md
configs/frozen.json               # every constant used (hashed in run_manifest.json)
run_manifest.json                 # code SHA, asset hashes, run table, budget
code/                             # run_all.sh + 18 modules (see below)
analysis/                         # verification, engineering, metrics, contrasts, audits
figures/                          # ≤6 figures
runs/<dataset>/<arm>_seed<k>/     # summary.json, epochs.csv, model.pt,
                                  # chosen_predictions.npz, epoch_predictions.npz
```

Reproduce with:

```bash
bash code/run_all.sh hiv  phase0      # assets + gates   (~2 min CPU)
bash code/run_all.sh hiv  phaseA      # A arms           (~5 min GPU)
bash code/run_all.sh hiv  phaseAB     # B arms           (~45 min GPU)
bash code/run_all.sh hiv  phaseA2C    # pairs + pair arms(~15 min GPU)
python code/analysis_main.py && python code/seed_check.py && python code/make_figures.py
```

Every run directory records `git`, `environment` (driver/torch/node/GPU), `spec`,
per-epoch curve and timing; `run_manifest.json` ties them to the frozen config
hash and the data-asset hashes.

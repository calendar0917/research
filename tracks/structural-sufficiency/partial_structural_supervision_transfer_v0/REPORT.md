# REPORT — Partial Structural Supervision Transfer v0

Round: `partial-structural-supervision-transfer-v0` · track `structural-sufficiency`
Repository `calendar0917/research` · Seed 0 · host `res` (`a100-2`, 2 × A100-SXM4-40GB)
Official Test: **never read, predicted or evaluated**.

Source of every number below: `analysis/pcba_readonly.json`,
`analysis/partial_definitions.json`, `analysis/support_audit.json`,
`analysis/predictions_freeze.json`, `analysis/analysis.json`,
`analysis/main_metrics.csv`, `analysis/per_key_metrics.csv`,
`analysis/run_manifest.json`, `runs/{PART,CONTROL}_s0/train.json`.

---

## 0. Answers first

**1. Does PCBA `H` have a predictive dependence in the source task and in the
already-learned target task?**

*The structural counts first.* `H` is not 8 independent directions: the 8 S2 types
are **4 reverse-path pairs with bit-identical molecule-count vectors** on the
9,163 H-containing Valid molecules (pairs `205/428`, `289/473`, `319/323`,
`485/654`; e.g. both members of the first pair occur 5,725 times). `π` is a single
8-cycle on `H` that **crosses these classes for 7 of 8 rows** (only `319→323`
stays inside a class), so H-PERM is not a cosmetic relabelling.

*Source.* Zeroing the 8 `H` rows costs macro AP **−0.000874** (54-scoreable
source panel; 22/54 tasks up, 32/54 down, leave-one-task-out entirely negative)
and masked BCE **+4.6e−5**. Permuting them costs nothing meaningful
(**+0.000572**, median task −0.000273, LOTO range crosses 0). Reading: the
source model does use `H` information a little, but **not** in an
identity-specific way — swapping the 8 directions among themselves is invisible
to it.

*Target (direct learning of H).* Both interventions hurt, and the permutation
hurts **more than deleting**: TARGET −0.002879 (H-ZERO) vs **−0.005439**
(H-PERM); REAL −0.002457 vs **−0.007329**, with 12/15 tasks degraded and
leave-one-task-out intervals entirely below 0. Masked BCE rises in both cases.
Reading: after `H` was learned on the target tasks, `H` carries a **measurable
target-relevant dependence with correct alignment**, i.e. the model uses these
directions and prefers the real ones over both zeros and a rotation.

**2. Can ZINC provide a strong enough partial-structural-support intervention?**
Yes — all seven pre-declared CPU gates pass with margin: 85 evaluable target
keys (≥30), covering **349/350** `Q_target` molecules (≥150), **zero** complete
`H` support in both training sets, median `R_h` = **1.778** (≥1.20), 84/85 keys
with `R_h > 1`, donor-matching |SMD| median **0.0795** / max **0.2886**
(≤0.10/≤0.35), and two equal 7,098-molecule training sets disjoint from
`Q`/`M`. The intervention transfers +45 % more partial-environment support than
the matched control donors while keeping the parent `k1` support essentially
equal (max per-parent molecule difference 60 of 7,098).

**3. Did the partial structural supervision improve prediction on unseen
molecules that contain the complete target environment?** Directionally yes,
below the pre-declared bar. At the M-selected checkpoints
`Q_target` MAE is **0.125990 (PART)** vs **0.134222 (CONTROL)**:
**Δ_target = −0.008231**, 95 % paired-molecule bootstrap
**[−0.016182, −0.000618]**, 55.7 % of the 350 molecules improve, and
**−0.007574** after deleting the 5 largest paired differences. The epoch-600
checkpoint agrees in sign (−0.006471) but its interval includes zero. Official
Valid does **not** reproduce it (PART +0.0032 worse overall; the 53 with-`H`
Valid molecules +0.0159 with a wide interval). Verdict: **`INCONCLUSIVE`** —
5 of 6 pre-declared PROMISING criteria pass, the `Δ_target ≤ −0.010` magnitude
criterion does not.

**4. Is that improvement beyond the background data-selection gain?** Yes in the
comparison that was run: `Δ_background = +0.001028` (CI [−0.003499, +0.005807])
and `M` is +0.002185 worse for PART, so **DID = −0.009260** with 95 % CI
**[−0.017853, −0.000601]** — the gain is confined to molecules whose target
environments are *partially* supported, not a generic "better donors" effect, and
`GENERIC_DATA_SELECTION_GAIN` explicitly does **not** apply. Caveat: "background
selection gain" is only controlled at the *molecule-pool* level (matched donor
covariates, identical `B0`, identical schedule); the two donor sets still differ
in their radius-2 type inventory (+553 / −309 types), which matching cannot
remove.

**5. Cost, key biases, conclusion boundaries.** 0.438 A100 GPU-hours (37 % of
budget), ≈55–60 min wall, seed 0 only, no extra training. Biases: `Q_target`/
`Q_background` are re-used historical development sets (not blind); the design
has one seed and one frozen SSL encoder, so molecule bootstrap is the only
quantified uncertainty; the frozen SSL encoder has seen the unlabelled H/Q/M
*graphs* (never their property labels); the Valid with-`H` subgroup has only 53
molecules; and the pre-declared PROMISING magnitudes were not met, so the
conclusion is "a small, background-specific signal worth a replication with more
seeds / a fresher query set", not "partial structural supervision works".

---

## 1. Part A — PCBA read-only diagnosis (no training)

Assets: SOURCE/TARGET/REAL final checkpoints of
`pcba_structural_identity_transfer_pilot_v0` (commit `fb58098`), the original
`π`, the 716-d structure CSR (identity `b4434bf0…`), the frozen scaler, the
original source (90-task) and target (16-task) panels. Evaluation set: the
9,163 Official Valid molecules containing ≥ 1 `H` type. For each checkpoint
three inference variants are built in memory; only the 8 `H` rows of `E` ever
differ (read-out, non-`H` rows, inputs and scaler are bitwise shared).

| checkpoint | panel | scoreable tasks | NATIVE macro AP | H-ZERO | H-PERM | Δ H-ZERO | Δ H-PERM |
|---|---|---:|---:|---:|---:|---:|---:|
| SOURCE | source (90) | 54 | 0.086041 | 0.085167 | 0.086613 | −0.000874 | +0.000572 |
| TARGET | target (16) | 15 | 0.107576 | 0.104697 | 0.102136 | −0.002879 | −0.005439 |
| REAL | target (16) | 15 | 0.111774 | 0.109317 | 0.104445 | −0.002457 | −0.007329 |

| checkpoint | masked BCE native | Δ H-ZERO | Δ H-PERM | mean&#124;Δlogit&#124; H-ZERO | mean&#124;Δlogit&#124; H-PERM | max&#124;Δlogit&#124; H-ZERO / H-PERM |
|---|---:|---:|---:|---:|---:|---:|
| SOURCE | 0.052701 | −0.000046 | +0.000103 | 0.1698 | 0.0925 | 1.445 / 0.794 |
| TARGET | 0.092588 | +0.000644 | +0.001033 | 0.1876 | 0.1666 | 2.418 / 1.728 |
| REAL | 0.092066 | +0.000530 | +0.001042 | 0.1832 | 0.1671 | 2.615 / 2.122 |

Per-task signs (scoreable tasks):

| checkpoint | H-ZERO improved / degraded | H-PERM improved / degraded | LOTO macro range (H-ZERO) | LOTO macro range (H-PERM) |
|---|---:|---:|---|---|
| SOURCE | 22 / 32 | 23 / 31 | [−0.001128, −0.000699] | [−0.000757, +0.000804] |
| TARGET | 3 / 12 | 4 / 11 | [−0.003205, −0.001619] | [−0.006103, −0.002720] |
| REAL | 3 / 12 | 3 / 12 | [−0.002823, −0.001405] | [−0.008399, −0.004073] |

**Interpretation (model-dependent ablation evidence, not a retrained gain).**
The source model's use of `H` is weak and not identity-specific (deleting costs
~0.0009 macro AP, permuting costs nothing). Once `H` is learned on the target
tasks the dependence becomes both visible and alignment-sensitive: deleting
costs ~0.0025 and rotating costs ~0.005–0.007, i.e. **wrong `H` rows are worse
than no `H` rows**. This is the opposite of "H is irrelevant to the model".

**Question 3 of the round (can the previous zero-support failure be explained by
H being unimportant?) — no, not in that strong form.** `H` columns are common
(3,526–6,440 occurrences over the 9,163 molecules, ≈0.4–0.7 per molecule), the
interventions move logits by 0.17–0.18 on average, and the target-side
dependence is measurable. What the diagnostic *does* bound is the **ceiling** of
any H-only weight intervention on this label protocol: rotating or deleting 8 of
716 structure directions moves macro AP by at most ~0.005–0.007 and masked BCE
by ~0.001. The previous round's zero-support contrast was −0.000063 macro AP with
a 2,000-molecule-scale noise floor; that is two orders of magnitude below the
H-only ceiling and therefore cannot distinguish "no transfer" from "a transfer of
the size this intervention can produce". The honest reading is **underpowered
H-only design**, not "H is unused by the model".

---

## 2. Part B — partial environments and the support audit (CPU, before GPU)

Definitions were verified at content level against the historical keys: the
stored `k1`/`k2` ids map one-to-one onto the historical `k1`/`k2` contents
(489 / 12,583 ids; id→content single-valued, k1 content→id injective), 25
molecules remain unchanged under atom renumbering plus edge reordering, and
`U = F_minus` contains **zero** complete `H` keys.

`H` = 90 radius-2 keys: 5 have degree 1 (no partial environment, excluded from
the partial statistics only), 85 have degree ≥ 2 and produce **13,004 distinct
partial-environment keys** (2 or 3 per target key). 34 of the partial keys occur
in **no** `U` molecule and are therefore not in any `P_h`.

Score, pools and matching (PROTOCOL §B.3): PART pool 1,887 rows, CONTROL pool
3,774 rows, 451 pairs, `B0` = 6,647, `F_PART` = `F_CONTROL` = 7,098.

| donor score | median | max | zeros |
|---|---:|---:|---:|
| U (7,549) | 0.00521 | 0.61336 | 296 |
| PART pool (1,887) | 0.02039 | 0.61336 | 0 |
| CONTROL pool (3,774) | 0.00216 | 0.00521 | 296 |
| selected D_PART (451) | 0.05096 | — | 0 |
| selected D_CONTROL (451) | 0.00234 | 0.00518 | — |

Gate results (all pre-declared, none relaxed):

| # | gate | value | threshold | verdict |
|---|---|---:|---:|---|
| 1 | target keys with non-empty `P_h` | 85 | ≥ 30 | PASS |
| 2 | `Q_target` molecules covered | 349 / 350 | ≥ 150 | PASS |
| 3 | complete `H` support in `F_PART` / `F_CONTROL` / `B0` | 0 / 0 / 0 | = 0 | PASS |
| 4 | median `R_h` | **1.778** | ≥ 1.20 | PASS |
| 5 | share of evaluable keys with `R_h > 1` | 0.988 (84/85) | ≥ 0.60 | PASS |
| 6 | donor-matching &#124;SMD&#124; median / max | 0.0795 / 0.2886 | ≤ 0.10 / ≤ 0.35 | PASS |
| 7 | equal sizes, disjoint from `Q_target`/`Q_background`/`M` | 7,098 = 7,098, 0 overlaps | — | PASS |

`R_h` distribution over the 85 evaluable keys: min 0.991, p10 1.058, median
1.778, p90 3.647, max 22.0. Verdict: `PASS`, training is licensed.

Structure-level differences between the two training sets (reported, not gated):

| quantity | F_PART | F_CONTROL |
|---|---:|---:|
| molecules / atoms | 7,098 / 163,978 | 7,098 / 163,993 |
| mean atoms / mean ring rank | 23.102 / 2.7416 | 23.104 / 2.7377 |
| distinct k1 types | 439 | 445 |
| distinct k2 types | **10,324** | **10,080** |
| k1 types only in this set | 2 | 8 |
| k2 types only in this set | **553** | **309** |

So the intervention adds 553 radius-2 types and loses 309, while the size, ring
and atom-composition covariates and all 53 target-parent `k1` supports stay
close (largest per-parent molecule difference: 60 of 7,098; median 6). The
matching covariates (36 kept columns, none dropped for zero variance) reach
median |SMD| 0.079; the largest residual differences are single k1 fractions
(`k1_3_frac` −0.289, `k1_37_frac` +0.225), which is exactly the structural
difference the intervention is supposed to create and cannot be removed by
matching donor molecules.

---

## 3. Part B — execution (two conditional runs, GPU0 / GPU1)

Both arms started from the **same supervised initial state**
(`init_state_sha256 21963b43132…`, the historical P3-Null/seed-0 build that the
zinc-composition-transfer `E` arm also used) and ran 33,600 updates
(56 × 600) with Recipe B.

| arm | best-M epoch | M MAE best / final | wall | GPU-hours |
|---|---:|---:|---:|---:|
| PART | 444 | 0.082130 / 0.083233 | 806.8 s | 0.2241 |
| CONTROL | 344 | 0.079945 / 0.080458 | 770.3 s | 0.2140 |

Execution checks (all PASS, `analysis/run_manifest.json → execution_checks`):

| check | result |
|---|---|
| identical initial state | 21963b43132… = 21963b43132… |
| identical update count | 33,600 = 33,600 |
| identical batch-shape signature (all 600 epochs) | `cf6be420…` = `cf6be420…` |
| identical donor slots / B0 slots per epoch | 451 / 6,647 |
| identical B0 order (same epoch → same rows, same positions) | yes |
| distinct B0 permutations over 600 epochs | 600 per arm, identical across arms |
| identical training-label bytes | `f0222d20…` |
| training-mode vs evaluation-mode forward on the same batch | max&#124;Δ&#124; = 3.6e−7 (PART), 6.0e−7 (CONTROL) |
| Valid or Test read during training | no |

The forward-mode residue is float32 reduction-order noise, not dropout (the
recipe has dropout 0); it is 5 orders of magnitude below the smallest reported
MAE difference.

CPU timings in the same run: partial-environment build 8.1 s, support audit
3.5 s, prediction freeze 3.5 s, analysis 3.9 s.

---

## 4. Part B — evaluation

Predictions for all four checkpoints were written and hashed
(`analysis/predictions_freeze.json`) before any label was read by the analysis
stage; the analysis reads only those frozen files.

### 4.1 Primary (M-selected checkpoints) and DID

| group | n | MAE PART | MAE CONTROL | Δ (PART−CONTROL) | paired-molecule bootstrap 95 % |
|---|---:|---:|---:|---:|---|
| **Q_target** | 350 | 0.125990 | 0.134222 | **−0.008231** | [−0.016182, −0.000618] |
| Q_background | 650 | 0.103956 | 0.102928 | +0.001028 | [−0.003499, +0.005807] |
| M (selection set) | 1,000 | 0.082130 | 0.079945 | +0.002185 | [−0.001711, +0.006261] |

**Δ_target = −0.008231** (55.7 % of the 350 target molecules improve),
**Δ_background = +0.001028**, **DID = −0.009260** with 95 % CI
**[−0.017853, −0.000601]** (independent resampling of both groups, 2,000
replicates). Removing the 5 largest absolute paired differences on `Q_target`
leaves Δ_target = **−0.007574** (and Δ_background = +0.000285), so the target
improvement is not carried by a few molecules.

### 4.2 Final (epoch 600) checkpoint — direction only

| quantity | final (epoch 600) |
|---|---:|
| Δ_target | **−0.006471** (95 % CI [−0.014390, +0.001576]) |
| Δ_background | +0.000724 |
| DID | **−0.007195** (95 % CI [−0.015767, +0.001395]) |
| Δ_target after removing 5 largest pairs | −0.004479 |
| M MAE PART / CONTROL | 0.083233 / 0.080458 |

The direction agrees with the M-selected checkpoint for target, background and
DID, but at epoch 600 the target interval (and the DID interval) includes zero.

### 4.3 Official Valid (secondary, never used for selection)

| set | n | MAE PART | MAE CONTROL | Δ | 95 % CI |
|---|---:|---:|---:|---:|---|
| all Valid | 1,000 | 0.116081 | 0.112907 | +0.003174 | — (not pre-declared) |
| Valid containing ≥ 1 `H` key | 53 | 0.260704 | 0.244759 | +0.015945 | [−0.013144, +0.041328] |
| Valid without any `H` key | 947 | 0.107987 | 0.105528 | +0.002459 | [−0.006556, +0.011292] |

The secondary evaluation does **not** reproduce the primary signal: PART is
slightly worse on Valid overall, and the with-`H` subgroup (only 53 molecules,
CI spanning zero) points the other way. This is a genuine conflict and it is the
main reason the round is not labelled promising.

### 4.4 Per target key (descriptive; keys share molecules)

* 90/90 target keys have ≥ 1 `Q_target` molecule (median 3, max 14).
* 48/90 keys improve at best-M (53.3 %); 45/90 at the final checkpoint.
* Restricting to keys with ≥ 5 `Q_target` molecules **and** non-empty partial
  support (30 keys): **17/30 improve (56.7 %)** at best-M, **16/30 (53.3 %)**
  at the final checkpoint.
* Per-key Δ ranges from −0.272 to +0.095 at best-M — with 5–14 molecules per key
  this is far too noisy to read individually.
* Relation between intervention strength and improvement: Spearman
  ρ(`R_h`, −Δ_bestM) = **+0.107** over those 30 keys (final: +0.151). No usable
  monotone dose-response; the intervention strength is not what predicts which
  key improves.

### 4.5 Pre-declared decision

| criterion | value | required | met |
|---|---|---:|:--:|
| Δ_target ≤ −0.010 | −0.008231 | ≤ −0.010 | **no** |
| DID ≤ −0.007 | −0.009260 | ≤ −0.007 | yes |
| Δ_target bootstrap excludes 0 | [−0.016182, −0.000618] | excludes 0 | yes |
| improvement survives top-5 removal | −0.007574 | < 0 | yes |
| final checkpoint same direction | −0.006471 | < 0 | yes |
| all intervention / execution checks | 7/7 gates, 8/8 checks | all | yes |

5 of 6 criteria are met; the magnitude criterion is not, and the final
checkpoint's interval includes zero.

**Verdict: `INCONCLUSIVE`** — a target-specific, background-sparing improvement
is present at the M-selected checkpoint (DID −0.0093, CI excluding zero, target
interval excluding zero, no background or M gain) but it is smaller than the
pre-declared −0.010 bar, it is not reproduced on Official Valid, and it is not
stable at epoch 600. The pre-declared `GENERIC_DATA_SELECTION_GAIN`
alternative does **not** apply: the background arm did not improve, so this is
not a plain "more/better-matched data" effect.

**Labelling deviation (disclosed).** The first executed `decide()` in
`pst_evaluate.py` had no mixed branch and mechanically mapped this outcome to
`NO_CLEAR_PARTIAL_SUPERVISION_TRANSFER`. The PROTOCOL's mixed-result clause was
then implemented as a *classification* fix only (no threshold, criterion, metric
or checkpoint change); that first output is preserved verbatim as
`analysis/analysis_mechanical_mapping.json` and the field
`decisions.label_mechanical_v1` inside `analysis/analysis.json`, next to the
current `label: INCONCLUSIVE`. Every number is identical between the two runs
because the analysis is a deterministic function of the frozen predictions.

---

## 5. Cost, deviations and limits

**Cost.** GPU 0.438 A100-hours total (PART 0.2241, CONTROL 0.2140), i.e. 37 % of
the 1.2 GPU-hour budget. Training wall clock 13.4 min in parallel; part A 0.8 s
CPU; partial environments 8.1 s; support audit 3.5 s; freeze 3.5 s; analysis
3.9 s; whole round ≈ 55–60 min wall, inside the 45–60 min target and far below
the 75 min cap. No extra training was run for any outcome.

**Deviations (all disclosed, none outcome-driven).**

1. `decide()`'s missing mixed branch (above) — classification only.
2. The remote host cannot see the git-ignored caches, so the two caches are
   rebuilt there with `--cache-only`; the rebuild is accepted only if every
   array content hash, the gate table and all `R_h` values equal the committed
   build. They did (that is why the run proceeded).
3. Matching covariate columns (top-6 atom types, top-24 k1) were selected by
   frequency **inside `U`** rather than over all 10k train molecules, because
   PROTOCOL fixes the fitting population to `U`. Structure-only, no labels.
4. Rounding conventions fixed before the audit: PART pool = `floor(0.25·7549) =
   1,887`, CONTROL pool = `floor(0.50·7549) = 3,774`, ties by smaller row id.
5. The three pre-existing untracked duplicate copies of the previous round's
   committed artifacts on the remote host were moved to
   `/tmp/pst_untracked_backup` so that `git merge --ff-only` could check out the
   committed revisions (they are tracked in the repository; nothing was lost).

**Limits.**

* `Q_target`/`Q_background` are historical development sets, already used in the
  composition-transfer round: this is a confirmatory-design replication on a
  re-used evaluation set, not a blind test.
* Single seed (seed 0) and one frozen SSL encoder; seed variance is not
  estimated. The paired molecule bootstrap quantifies molecule sampling noise,
  not seed or optimisation noise.
* "Partial supervision" here is molecule-level support of a real partial
  environment. It does not deliver per-branch labels, and the intervention
  necessarily also changes the radius-2 type inventory (+553 / −309 types), which
  matching cannot neutralise.
* The 8-row/90-key support intervention and the 53-molecule Valid with-`H`
  subgroup are small; absence of a Valid-side signal is weak evidence.
* Part A is inference-only evidence: the H-ZERO/H-PERM AP differences are
  upper bounds on what an `H`-row intervention can move, not achievable
  retrained gains.

---

## 6. Artefacts

`tracks/structural-sufficiency/partial_structural_supervision_transfer_v0/`

| artefact | content |
|---|---|
| `PROTOCOL.md` | frozen design, gates, recipe, statistics, decision rule |
| `configs/pst_v0.json` | machine-readable constants |
| `analysis/pcba_readonly.json`, `analysis/pcba_per_task.csv` | part A (A.1–A.3) |
| `analysis/partial_definitions.json` | k1/k2 verification, partial-key definition per target key, `DF_U` |
| `analysis/support_audit.json` | score, pools, donors, matching, `R_h`, all 7 gates, structural-support deltas |
| `analysis/donor_pairs.csv` | PART/CONTROL pool ranges + the 451 selected pairs with scores and match distance |
| `analysis/predictions_freeze.json`, `analysis/predictions/*.npz` | frozen aligned predictions + checkpoint hashes |
| `analysis/analysis.json`, `analysis/analysis_mechanical_mapping.json` | pre-declared statistics and the preserved first label mapping |
| `analysis/main_metrics.csv`, `analysis/per_key_metrics.csv` | flat result tables |
| `analysis/run_manifest.json`, `analysis/rr_jobs.json` | provenance, execution checks, resource use |
| `runs/PART_s0/{best_M,final}.pt`, `runs/CONTROL_s0/{best_M,final}.pt` | the four checkpoints |
| `runs/*/train.json` | curves, initial-state hash, batch signature, forward check |
| `code/pst_*.py`, `tests/test_pst.py` | reproducible implementation + 8 CPU tests |

Execution: host `res` (`a100-2`), driver 550.163.01, torch 2.5.1+cu124.
Code/design commit deployed for the formal runs: `fd7c362cfa17`.
Results/analysis/report commit: `49c16eb7` (artifact-commit note follows in the
next commit).

Note on `analysis/run_manifest.json`: its `git.git_commit`/`git_dirty` fields are
the state at generation time (all evidence files written but not yet committed),
which is why `git_dirty` is `true` there; the tracked revision of every artefact
is the commit that contains it.

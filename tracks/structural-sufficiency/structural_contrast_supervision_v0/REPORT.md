# SCS v0 — Structural Contrast Supervision (final report)

**Round:** `structural-contrast-supervision-v0`
**Track:** `tracks/structural-sufficiency/structural_contrast_supervision_v0/`
**Status:** complete — 2/2 formal trainings at full horizon (600 epochs / 47,400 updates each), seed 0, official Valid only, official Test never constructed.
**Verdict:** **NO_MATERIAL_ADVANCE**

**One-line conclusion:** the SCS rule executes exactly as specified and provably (checks 1–7 pass, solve matches FP64 to 9e-16, permutation equivariance to 1e-15), but on the LCRC-A carrier it buys nothing: best Valid MAE **0.079690 (SCS) vs 0.078903 (BASE)**, i.e. **+0.000787 worse** (paired molecule bootstrap 95% CI `[-0.005011, +0.008990]`, 44.5% of resamples favour SCS), with final and last-20-epoch directions agreeing on "no gain". The measured intervention is real but mild — `cos(u,v) = 0.9926`, per-coordinate sign changes ≈ 0 (7.2e-6 of entries) — and AdamW's coordinate-wise normalisation cancels most of a pure magnitude re-weighting.

---

## 1. Executive summary

| item | value |
|---|---|
| formal runs | 2 (`BASE`, `SCS`), LCRC-A, 237,519 parameters each, seed 0 |
| horizon | 600 epochs / 47,400 updates each, complete (no truncation) |
| execution | `res`, `res-gpu0` + `res-gpu1` in parallel, A100-SXM4-40GB, driver 550.163.01, torch 2.5.1+cu124 |
| code | training commit `87c97da6ed57` (identical for both arms) |
| BASE best Valid MAE | **0.078903** @ epoch 439 |
| SCS best Valid MAE | **0.079690** @ epoch 460 |
| SCS − BASE (best) | **+0.000787** |
| SCS − BASE (final) | +0.000771 |
| SCS − BASE (last-20 mean) | +0.000737 |
| paired bootstrap (2,000, best ckpt) | +0.000787 `[-0.005011, +0.008990]` |
| formal GPU cost | **0.8193 A100·h** (BASE 0.4050 + SCS 0.4143) |
| total GPU cost incl. pre-flight | **0.8494 A100·h** (target 0.9, hard cap 1.35) |
| wall clock of the GPU stage | 35.2 min (formal training phase 25.3 min; hard cap 40 min) |
| correctness checks | **8/8 PASS** |
| SCS learning-rule overhead | +0.055 s/epoch (+2.3%) |

## 2. Core results

| Model | Best Valid MAE | Best Epoch | Final MAE | Eval Train MAE | GPU-h |
|---|---|---|---|---|---|
| LCRC-A BASE | 0.078903 | 439 | 0.079353 | 0.008033 | 0.4050 |
| LCRC-A SCS | 0.079690 | 460 | 0.080124 | 0.008549 | 0.4143 |

* `Eval Train MAE` = model in eval mode on the full 10,000 official Train molecules at the **best** checkpoint (final-checkpoint values: BASE 0.001332, SCS 0.001469 — the arms also differ in how far they overfit by epoch 600, and again not in SCS's favour).
* SCS is worse on all three reported Valid horizons (best, final, last-20 mean) by a nearly identical amount (+0.00074…+0.00079), i.e. a consistent, small *negative* effect rather than noise in one checkpoint.
* Both arms are ~0.002 above the historical LCRC-A seed-0 coordinate 0.076582 (see §7); that gap is present in **BASE**, is a trajectory-level effect of fp32 GPU nondeterminism, and is not caused by the SCS rule.

### 2.1 Paired molecule bootstrap (2,000 resamples, seed 20261202)

| checkpoint | Δ mean (SCS−BASE) | 95% CI | resamples favouring SCS | molecules SCS better / BASE better |
|---|---|---|---|---|
| best | +0.000787 | `[-0.005011, +0.008990]` | 44.5% | 502 / 498 |
| final | +0.000771 | `[-0.004887, +0.008506]` | 44.2% | 505 / 495 |

The CI comfortably contains 0: no molecule-level evidence of a gain. The median paired Δ is slightly negative (−3.0e-5 at best) while the mean is positive — the mean is driven by a small number of large-error molecules (tail group, §4), not by a broad shift.

### 2.2 Curves

Full 600-epoch curves: `runs/sc_base_s0/curve.csv`, `runs/sc_scs_s0/curve.csv`, aligned in `analysis/curves.csv`
(columns: epoch, both Valid MAEs, both online Train MAEs, LR, epoch seconds, and the per-epoch SCS intervention statistics).

## 3. Was SCS really executed? (checks, all recorded in `analysis/checks.json`)

| # | check | result |
|---|---|---|
| 1 | Gram built only from Train structures and the correct row ids | PASS — 10,000 Train molecules, 476 k1 / 12,108 k2 types, `labels_used=false`, cache graph arrays bit-identical to the frozen source, diagonal error 4.8e-7, 16 independent FP64 reference rows agree to 2.6e-7 |
| 2 | `K` symmetric, `T` positive definite, solve = independent FP64 reference | PASS — `max|K−Kᵀ| = 0`, `min eig(T) = 1.000000`, solve error 8.9e-16 (relative 6.7e-16) over 6 real batches |
| 3 | batch permutation permutes `v` | PASS — 1.1e-15 over 4 real batches |
| 4 | `v` and `u` share mean and centred L2 norm | PASS — mean error 0.0, centred-norm error 1.8e-15 |
| 5 | SCS disabled ⇒ original BASE update | PASS — CPU backward paths bitwise identical; on GPU max gradient difference 5.96e-8 (1 fp32 ulp), 1.4e-6 after three AdamW steps (scale-invariance amplification) |
| 5b | whole BASE arm vs the frozen `lc_train` loop | PASS — ΔValid MAE 5.4e-8, Δparams 4.9e-7, both **at or below the measured run-to-run GPU floor** (6.6e-7), identical LR schedule/steps |
| 6 | both arms share init, optimizer coverage, batch plan | PASS — identical `state_dict` sha256 (`11c698ae…`, also identical to the historical seed-0 init), 237,519 params, identical first 512 batch rows, recipe equals the frozen LCRC Recipe B |
| 7 | smoke: finite gradients, SCS ≠ BASE | PASS — all 31 gradient tensors finite, max relative gradient difference vs BASE 8.7e-2, `cos(u,v)=0.9912`, `K,u,v` all `requires_grad=False` |

Two extra facts that make the negative result trustworthy:

* the initial state hash of **both** arms equals the historical LCRC-A seed-0 init, and the first three epoch Valid MAEs match the historical run to 2.8e-6;
* `analysis/scs_intervention.json` reconstructs the epoch batch plan from seed 101 and shows that the ten fallback batches (10/47,400 = 0.02%) cannot be the structural `scale` branch (the smallest K-centred scale over all 79 batches of those epochs is 0.5995, vs the 1e-8 floor), so they hit the frozen `‖uc‖ ≤ 1e-8` branch and used plain L1 for that single batch.

## 4. Auxiliary groups (descriptive only, never used for the verdict)

Best checkpoints, full Valid, no molecule dropped:

| group | n | BASE MAE | SCS MAE | SCS−BASE |
|---|---|---|---|---|
| all | 1000 | 0.078904 | 0.079690 | +0.000787 |
| r2_seen | 749 | 0.054229 | 0.058605 | +0.004376 |
| r2_unseen | 251 | 0.152533 | 0.142610 | −0.009923 |
| ordinary (y > −3) | 935 | 0.064213 | 0.062798 | −0.001416 |
| tail (y ≤ −3) | 65 | 0.290214 | 0.322681 | +0.032467 |
| r2_unseen_ordinary | 225 | 0.135603 | 0.128266 | −0.007338 |
| r2_unseen_tail | 26 | 0.299038 | 0.266740 | −0.032297 |
| unseen_low / mid / high (tertiles) | 88 / 81 / 82 | 0.1029 / 0.1078 / 0.2499 | 0.0828 / 0.0981 / 0.2508 | −0.0201 / −0.0098 / +0.0008 |

The historical k2-support grouping (`r2_unseen_atom_frac`, reproduced from the frozen key artefact and cross-checked against the historical anchor CSV to 5.4e-10) shows SCS slightly better on structurally unseen molecules and worse on seen ones; the tail group moves by +0.032, which alone accounts for the sign of the overall mean. With 65 tail molecules and a single seed this is **not** an interpretable effect and is reported only for completeness.

## 5. Actual intervention strength

| statistic (per epoch, 600 epochs) | value |
|---|---|
| `cos(u, v)` mean / min / max | 0.9926 / 0.9907 / 0.9957 |
| `‖v−u‖/‖u‖ = sqrt(2−2cos)` | ≈ 0.12 |
| sign-change fraction mean / max | 7.2e-6 / 2.0e-4 |
| epochs with any sign change | 40 / 600 |
| `‖v‖/‖u‖` | 1.0 exactly (mean and total L2 norm are both preserved) |
| K-centred `scale` per batch | 0.519 – 0.761 |
| removed mean residual (FP64 residue) | ≤ 2.0e-16 |
| fallback batches | 10 / 47,400 (frozen `‖uc‖` floor) |

Offline re-measurement of the same rule on 8 real Train batches at the pulled BASE best checkpoint (CPU, FP64; `analysis/summary.json -> scs_intervention.offline_measurement_at_best_checkpoint`):

| statistic | value |
|---|---|
| `u_mean` / energy carried by the preserved mean component | 0.281 / 8.2% |
| `cos(uc, w)` - rotation of the **centred** direction | 0.9919 |
| `\|w-uc\| / \|uc\|` - size of the centred change | 0.241 |
| sign-change fraction | 0.0 |
| per-coordinate scale `v_i/u_i` min / max / CV | 0.60 / 1.43 / 0.146 |

Interpretation: the rule is executed, but the direction it produces is a **per-coordinate magnitude re-weighting with unchanged signs** (scale spread ±40%, no sign flip in any measured batch). The preconditioned vector is not a rotation of the L1 direction: it dilates and contracts coordinates, and AdamW then divides each coordinate by its own RMS, which removes most of exactly that kind of rescaling. This is a property of the frozen construction (mean-preserving `mix = 0.5` blend of `uc` and `T^-1 uc`), not an implementation issue, and it is the main reason the pre-registered rule could not move this carrier.

## 6. Cost

| item | value |
|---|---|
| BASE | 0.4050 GPU-h (24.3 min wall) |
| SCS | 0.4143 GPU-h (24.9 min wall) |
| formal total | **0.8193 GPU-h** |
| pre-flight (2 × checks + determinism diagnostic) | 0.0301 GPU-h (108 s) |
| total GPU time | **0.8494 GPU-h** — target 0.9, hard cap 1.35 |
| GPU stage wall clock | 35.2 min (formal training phase 25.3 min) — hard cap 40 min |
| SCS extra cost per epoch | +0.055 s (+2.3%); 128×128 FP64 solve, `K` row gather, per-batch statistics |
| extra parameters / memory | none beyond a 400 MB FP32 Gram resident on the GPU |

## 7. Baseline reproduction (why this is not INCONCLUSIVE)

* Both arms start from a bit-identical state that also equals the historical LCRC-A seed-0 initial state (`11c698ae…`); the recipe dict equals the frozen LCRC Recipe B; the batch plan is seed-identical.
* This round's BASE arm reproduces the historical Valid curve to **2.8e-6 for the first three epochs**, then the trajectories separate (first |Δ| > 1e-4 at epoch 5; whole-curve Pearson r = 0.969). The measured run-to-run floor of the *same* code on this machine is ~6.6e-7 in parameters after 1 epoch (two identical runs differ), which AdamW amplifies over 47,400 updates.
* Consequently BASE lands at 0.078903 instead of the historical 0.076582 (+0.002322) — the same order as the historical seed-to-seed spread of this recipe (0.076582 vs 0.080504, i.e. 0.003922). The machine was also ~9% slower than in the historical run (2.33 vs 2.13 s/epoch).
* Therefore the historical 0.076582 is **not** a deterministic reproduction target, and the only meaningful comparison is BASE vs SCS, which share commit, machine, initial state, batch plan and budget. Nothing in the run looks broken: no non-finite gradient or Valid MAE, no anomalous epoch-to-epoch jump beyond early-training volatility (max |Δ| 0.163 for BASE, 0.217 for SCS, both in the first epochs).

## 8. Decision

Pre-registered gates: SCS best Valid ≤ 0.073, SCS−BASE ≤ −0.005, final and last-20 directions agree, all checks pass.

| gate | required | observed | met |
|---|---|---|---|
| SCS best Valid MAE | ≤ 0.073 | 0.079690 | ✗ |
| SCS − BASE (best) | ≤ −0.005 | +0.000787 | ✗ |
| final direction | negative | +0.000771 | ✗ |
| last-20 direction | negative | +0.000737 | ✗ |
| all checks | pass | 8/8 | ✓ |

**Verdict: NO_MATERIAL_ADVANCE** (not STRONG_SIGNAL, not PROMISING, not INCONCLUSIVE).

A single seed could only ever have produced a promotion signal; here even that is absent, and no follow-up experiment is added in this round (no random-Gram control, no second seed, no ablation).

## 9. Answers to the five required questions

1. **Was the new learning rule really executed?** Yes. `K` is the real Train-only k1/k2 cosine Gram, gathered by real batch row ids; the solve matches an independent FP64 implementation to 9e-16; `v` permutes with the batch and preserves the mean and centred norm; the measured per-epoch intervention (`cos(u,v)≈0.9926`, `‖v−u‖/‖u‖≈0.12`) is non-zero, and the ten fallbacks are the frozen `‖uc‖` branch, not a silent bypass. With SCS disabled the update is the original BASE update.
2. **Did full-data predictive performance break through?** No. SCS best Valid 0.079690 vs BASE 0.078903 — a small, consistent deficit, not a breakthrough.
3. **Is there a real advantage over the ordinary learning rule?** No measurable one: Δ = +0.000787 (best), +0.000771 (final), +0.000737 (last-20), paired CI `[-0.0050, +0.0090]` containing 0, 44.5% of bootstrap resamples favouring SCS.
4. **Is the cost worth it?** No. It costs +2.3% per epoch plus a 400 MB Gram, and the direction it produces is largely cancelled by the mean-preserving construction and by AdamW's per-coordinate normalisation.
5. **Are the pre-registered promotion conditions met?** No (0/3 numeric gates; checks pass).

## 10. Limits

Single seed, single carrier model, single dataset, Valid-only, one pre-registered strength of preconditioning (`mix = 0.5`, no tuning). No claim about structural specificity, cross-seed stability, other architectures, or strong GNNs. The negative result is specific to *this* frozen construction of the rule on the LCRC-A carrier; it does not rule out structural-gradient preconditioning in general, but it gives no reason to pursue it in this form.

## 11. Artefacts

| path | content |
|---|---|
| `PROTOCOL.md` | frozen protocol (pre-GPU) |
| `configs/scs_v0.json` | frozen configuration |
| `gram/sc_x_train.npz`, `gram/gram_meta.json` | Train-only k1/k2 occurrence counts (vocabulary 476 / 12,108) and their provenance |
| `gram/gram_check_rows_fp64.npy` | independent FP64 Gram reference rows |
| `code/sc_rule.py` | SCS learning rule (pure functions, FP64 algebra, frozen fallbacks) |
| `code/sc_gram.py` | Train-only structural Gram construction |
| `code/sc_train.py` | BASE / SCS training (frozen LCRC Recipe B, imported verbatim) |
| `code/sc_checks.py` | pre-flight: Gram materialisation + checks 1–7 + timing pre-check |
| `code/sc_analysis.py` | metrics, bootstrap, groups, intervention, manifest |
| `tests/test_sc_rule.py` | 10 fast unit tests (rule math, fallbacks, L1 equivalence, Gram artefact) |
| `analysis/checks.json` | all check results with numerical margins |
| `analysis/main_metrics.csv`, `analysis/main_table.md` | core results table |
| `analysis/bootstrap.json` | paired molecule bootstrap (best / final) |
| `analysis/groups.json`, `analysis/main_table.md` | auxiliary group MAEs |
| `analysis/curves.csv` | aligned 600-epoch curves of both arms |
| `analysis/per_molecule_valid.csv` | aligned Valid predictions and per-molecule errors |
| `analysis/scs_intervention.json` | measured intervention strength + fallback diagnosis |
| `analysis/summary.json` | machine-readable summary + decision |
| `run_manifest.json` | round manifest (commits, regime, Gram sha, costs, verdict) |
| `runs/sc_base_s0/`, `runs/sc_scs_s0/` | `train.json`, `curve.csv`, `best.pt`, `final.pt`, aligned `predictions/valid_{best,final}.npz` |

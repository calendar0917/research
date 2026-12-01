# REPORT — Partial Structural Supervision Transfer, Seed-1 Confirmation v1

Round: `partial-structural-supervision-confirmation-v1` · track `structural-sufficiency`
Repository `calendar0917/research` · host `res` (`a100-2`, 2 × A100-SXM4-40GB)
New supervised seed: **1** · seed 0 reused read-only, never retrained
Official Test: **never read, predicted or evaluated**.

Source of every number below: `analysis/preflight.json`, `runs/{PART,CONTROL}_s1/train.json`,
`analysis/predictions_freeze.json`, `analysis/analysis.json`, `analysis/main_metrics.csv`,
`analysis/per_key_metrics.csv`, `analysis/cross_seed_metrics.json`,
`analysis/checks.json`, `analysis/run_manifest.json`, plus the committed v0 analysis
and predictions for seed 0.

---

## 0. Answers first

**1. Was the seed-0 target-group improvement reproduced in seed 1?**
**Yes, with a larger effect.** At the M-selected checkpoints seed 1 gives
`Q_target` MAE **0.116604 (PART)** vs **0.130786 (CONTROL)**,
**Δ_target = −0.014182**, 95 % paired-molecule bootstrap
**[−0.022777, −0.006826]**, 56.0 % of the 350 molecules improving. The v0 value
was −0.008231. Removing the 5 largest paired differences leaves **−0.008660**.
This clears both the v0 `−0.010` bar and the round's limited-confirmation
`−0.005` bar.

**2. Was DID reproduced?**
**Yes, and it is larger and more stable.** `Δ_background = −0.002519`
(CI [−0.008202, +0.002431], includes 0), so
**DID = −0.011663** with 95 % CI **[−0.021343, −0.002054]** (v0: −0.009260).
The final checkpoint gives `Δ_background = −0.001624` and
**DID = −0.012499** (CI [−0.021910, −0.003562]). The target-specific contrast
is therefore present at both checkpoints, not carried by the background group.

**3. Is the gain sensitive to checkpoint selection?**
**Not in seed 1.** best-M and final are almost identical for the target contrast
(Δ_target −0.014182 vs −0.014123) and for DID (−0.011663 vs −0.012499); both
final intervals exclude 0. Seed 0 was the less stable seed (final Δ_target
−0.006471 with an interval including 0), so checkpoint sensitivity is not a
property that reproduced. Checkpoint choice remains a design choice, but in this
seed it does not change the sign, magnitude or interval conclusion.

**4. Do the two seeds improve the same molecules or structures?**
**Only partly at molecule level; more at key level.**
For the same 350 `Q_target` molecules, the per-molecule paired error differences
of the two seeds have Pearson **+0.269** and Spearman **+0.207** (best-M).
**34.6 %** improve under both seeds, **21.1 %** only under seed 0, **21.4 %**
only under seed 1, and **22.9 %** degrade under both; **77.1 %** improve under
at least one seed. At key level, of the 30 common evaluable keys, **13/30
(43.3 %)** improve under both seeds (17/30 under seed 0, 19/30 under seed 1),
with cross-seed Spearman **+0.435** (Pearson +0.898) of per-key gains. So the
aggregate and key-level direction replicates, but the exact molecule-level gain
is partly seed-specific.

**5. Does Official Valid support the gain?**
**Yes this time, unlike seed 0.** Overall Valid Δ = **−0.001302** (PART
0.113953 vs Control 0.115255); the 53 with-`H` molecules improve by
**−0.020306** (CI [−0.035614, −0.005560]), and the 947 without `H` by
−0.000238 (CI includes 0). Seed 0 was +0.003174 overall and +0.015945 with `H`.
The with-`H` subgroup is still only 53 molecules and is a development
evaluation, not a blind test, but the previous Valid reversal did not recur.

**6. Which pre-declared verdict applies?**
**`PARTIAL_TRANSFER_REPLICATED`** (rule A). All six conditions hold:
best-M Δ_target ≤ −0.005, best-M DID ≤ −0.005, top-5-removed Δ_target < 0,
final Δ_target < 0 and final DID < 0, and every preflight/execution check
passed. The `VALID_GENERALIZATION_UNSUPPORTED` annotation is **not** appended
because Valid moves in the same direction. As a diagnostic, seed 1 also meets
**6/6** of the original v0 PROMISING criteria (v0 itself remains
`INCONCLUSIVE`; that historical verdict is not changed). This is a limited
confirmation under one additional supervised seed; it does not establish the
mechanism, generality, or competitiveness of the model.

**7. Deviations, limits and interpretation boundaries.**
All execution checks passed; two minor infrastructure items are disclosed in
§6. The main limits are: only one additional seed (two seeds do not give a
training-randomness confidence interval); `Q_target`/`Q_background` are reused
historical development sets, not a blind evaluation; the frozen SSL encoder saw
the unlabelled H/Q/M graphs (never their labels); the 53-molecule with-`H`
Valid subgroup is small; the intervention still changes the radius-2 type
inventory (+553/−309 types), which donor matching cannot remove; and per-key /
per-molecule correlations are descriptive because keys share molecules. The
effect is a small absolute MAE difference on a development evaluation, not
evidence of a competitive model.

---

## 1. Reused assets and pre-training verification (no retraining of seed 0)

All assets were reused in place from
`partial_structural_supervision_transfer_v0/`; no cache, donor, structural
definition or SSL encoder was rebuilt. The local and remote v0 cache files are
byte-identical. `analysis/preflight.json` (committed before any GPU job) records
**53/53 checks PASS**, including:

| check | result |
|---|---|
| donor-selection file sha256 | `147d8d5f…` = pinned |
| per-array content hashes (B0, donors, pools, scores, match distances) | 11/11 equal to `support_audit.inputs.cache_content` |
| `B0` / `D_PART` / `D_CONTROL` / `M` row hashes | equal to the v0 `train.json` records |
| `F_PART = B0 ∪ D_PART`, `F_CONTROL = B0 ∪ D_CONTROL`, sizes 6,647 + 451 = 7,098 | exact |
| donor arms disjoint, B0 disjoint from donors | 0 overlap |
| complete `H` support recomputed in `B0`, `F_PART`, `F_CONTROL` | **0 / 0 / 0** molecules |
| `Q_target` coverage by `H` | 349 / 350 |
| median `R_h` | **1.7779712842516162** (85 evaluable keys; 84/85 with `R_h > 1`) |
| all seven v0 support gates | PASS, none relaxed |
| training sets ∩ (`Q_target` ∪ `Q_background` ∪ `M`) | 0 |
| train label bytes | `f0222d20…` = v0 |
| frozen SSL encoder | `006fabc1…`, 413,505 parameters |
| seed-0 initial state reproduced | `21963b4313…` |
| seed-1 initial state | `750be56175…`, distinct from seed 0 |
| seed-1 schedule | 56 batches/epoch, 451 donor slots, 6,647 B0 slots; both arms same sizes and B0 order; 600 distinct B0 orders; **zero** overlap with seed 0's 600 orders |

The two arms therefore share the seed-1 initial model, optimiser start, B0 rows,
B0 positions and donor slot positions; only donor identities differ.

---

## 2. Training execution

Only the two pre-declared runs were executed, in parallel:

| arm | seed | GPU | best-M epoch | M MAE best / final | wall | GPU-hours |
|---|---:|---:|---:|---:|---:|---:|
| PART_s1 | 1 | 0 | 487 | 0.082586 / 0.083277 | 771.8 s | 0.2144 |
| CONTROL_s1 | 1 | 1 | 481 | 0.084353 / 0.084887 | 791.7 s | 0.2199 |

Both ran 33,600 updates (56 × 600) with Recipe B, raw-`y` L1, AdamW
(1e-3 → 1e-5 cosine, 500-update warm-up), batch 128, gradient clip 5, dropout 0,
and M-only checkpoint selection. Training-mode/eval-mode forward differences
were 5.07e−7 (PART) and 4.62e−7 (CONTROL). No Valid or Test label was read
during training.

`analysis/checks.json` records every execution identity check as true:
same initial state (`750be561…` = preflight), same update count, same per-batch
size signature, same B0 rows at the same positions on every epoch, same 451
donor slots, same label bytes, no Valid/Test read, and seed-1 B0 order distinct
from seed 0 for all 600 epochs.

---

## 3. Seed-1 evaluation (frozen predictions)

Predictions for all four checkpoints were written and hashed
(`analysis/predictions_freeze.json`) before any label was read by the analysis
stage. Each checkpoint was verified to have `arm`, `seed = 1`, epoch and path as
recorded; SHA256 values are in the freeze file and `checks.json`.

### 3.1 Primary (best-M)

| group | n | MAE PART | MAE CONTROL | Δ (PART−Control) | 95 % paired bootstrap |
|---|---:|---:|---:|---:|---|
| **Q_target** | 350 | 0.116604 | 0.130786 | **−0.014182** | [−0.022777, −0.006826] |
| Q_background | 650 | 0.102372 | 0.104891 | −0.002519 | [−0.008202, +0.002431] |
| M (selection set) | 1,000 | 0.082586 | 0.084353 | −0.001767 | [−0.005581, +0.001835] |

Δ_target = **−0.014182**, 56.0 % of target molecules improve,
**DID = −0.011663** (95 % CI [−0.021343, −0.002054]).
After deleting the 5 largest absolute paired target differences,
Δ_target = **−0.008660** (and Δ_background = −0.000819).

### 3.2 Final checkpoint (epoch 600, stability diagnostic)

| quantity | final |
|---|---:|
| Δ_target | **−0.014123** (95 % CI [−0.022568, −0.006610]) |
| Δ_background | −0.001624 (CI [−0.006174, +0.002795]) |
| DID | **−0.012499** (95 % CI [−0.021910, −0.003562]) |
| Δ_target after removing 5 largest pairs | −0.008665 |
| M MAE PART / Control | 0.083277 / 0.084887 |

The final checkpoint reproduces the best-M direction, magnitude and exclusion
of zero. Unlike seed 0, there is no best/final conflict.

### 3.3 Official Valid (secondary; never used for selection)

| set | n | MAE PART | MAE Control | Δ | 95 % CI |
|---|---:|---:|---:|---:|---|
| all Valid (best-M) | 1,000 | 0.113953 | 0.115255 | **−0.001302** | — |
| Valid containing ≥ 1 `H` key | 53 | 0.240218 | 0.260524 | **−0.020306** | [−0.035614, −0.005560] |
| Valid without any `H` key | 947 | 0.106887 | 0.107125 | −0.000238 | [−0.004745, +0.004232] |

Final checkpoint: all Valid −0.000832; with-`H` −0.020260
(CI [−0.035066, −0.005704]); without-`H` +0.000256 (CI includes 0).
The direction is now consistent with the primary result, in contrast to seed 0.

### 3.4 Per target key (descriptive; keys share molecules)

* 54/90 keys improve at best-M (53/90 at final); seed 0 was 48/90 and 45/90.
* For keys with ≥ 5 `Q_target` molecules and non-empty partial support
  (30 keys): **19/30 (63.3 %)** improve at best-M, 17/30 at final; seed 0 was
  17/30 and 16/30.
* Spearman ρ(`R_h`, −Δ) = **+0.089** (final +0.135); seed 0 was +0.107 / +0.151.
  There is no usable monotone dose–response in either seed: intervention strength
  does not predict which key improves.

---

## 4. Cross-seed analysis (no additional training)

### 4.1 Required table

| metric | Seed0 best-M | Seed1 best-M | Seed0 final | Seed1 final |
|---|---:|---:|---:|---:|
| Q_target PART MAE | 0.125990 | 0.116604 | 0.124837 | 0.117203 |
| Q_target CONTROL MAE | 0.134222 | 0.130786 | 0.131309 | 0.131326 |
| Δ_target | −0.008231 | **−0.014182** | −0.006471 | **−0.014123** |
| Δ_background | +0.001028 | −0.002519 | +0.000724 | −0.001624 |
| DID | −0.009260 | **−0.011663** | −0.007195 | **−0.012499** |
| top-5-removed Δ_target | −0.007574 | −0.008660 | −0.004479 | −0.008665 |
| Official Valid all Δ | +0.003174 | −0.001302 | +0.003710 | −0.000832 |
| Official Valid with-`H` Δ | +0.015945 | −0.020306 | +0.014815 | −0.020260 |

Direction agreement is complete: Δ_target and DID are negative under both seeds
at both checkpoints. The equal-weight seed mean is Δ_target **−0.011207** and
DID **−0.010461** at best-M (−0.010297 / −0.009847 at final).

### 4.2 Per-molecule paired differences (`Q_target`, best-M)

| statistic | value |
|---|---:|
| Pearson / Spearman across seeds | +0.269 / +0.207 |
| improved by both seeds | 121/350 = **34.6 %** |
| improved only by seed 0 | 74/350 = **21.1 %** |
| improved only by seed 1 | 75/350 = **21.4 %** |
| degraded by both seeds | 80/350 = **22.9 %** |
| improved by at least one seed | 270/350 = **77.1 %** |

Final checkpoint: Pearson +0.283, Spearman +0.185, both-improve 30.9 %,
seed0-only 21.7 %, seed1-only 24.9 %, both-worse 22.6 %.

### 4.3 Per-key overlap (30 common evaluable keys, ≥ 5 molecules)

| statistic | best-M | final |
|---|---:|---:|
| keys improved by seed 0 / seed 1 | 17 / 19 | 16 / 17 |
| improved by both seeds | 13/30 = 43.3 % | 12/30 = 40.0 % |
| Spearman of per-key gains | +0.435 | +0.333 |
| Pearson of per-key gains | +0.898 | +0.876 |

Two seeds are still only two draws. No cross-seed confidence interval is
computed from them, and the within-seed molecule bootstrap is not a substitute
for independent training repetitions.

---

## 5. Decision

### 5.1 Original v0 PROMISING criteria, computed unchanged on seed 1

| criterion | value | required | met |
|---|---:|:--:|:--:|
| Δ_target ≤ −0.010 | −0.014182 | ≤ −0.010 | yes |
| DID ≤ −0.007 | −0.011663 | ≤ −0.007 | yes |
| Δ_target bootstrap excludes 0 | [−0.022777, −0.006826] | excludes 0 | yes |
| improvement survives top-5 removal | −0.008660 | < 0 | yes |
| final checkpoint same direction | −0.014123 | < 0 | yes |
| all intervention / execution checks | 53/53 preflight + 13/13 execution | all | yes |

6/6 met; the diagnostic v0 label on seed 1 would be
`PARTIAL_SUPERVISION_TRANSFER_PROMISING`. The historical seed-0 verdict remains
`INCONCLUSIVE` and is not modified.

### 5.2 Round confirmation rule (A/B/C/D)

| condition | result |
|---|---|
| best-M Δ_target ≤ −0.005 | −0.014182, yes |
| best-M DID ≤ −0.005 | −0.011663, yes |
| top-5-removed Δ_target < 0 | −0.008660, yes |
| final Δ_target < 0 | −0.014123, yes |
| final DID < 0 | −0.012499, yes |
| all preflight / execution checks pass | yes |

**Verdict: `PARTIAL_TRANSFER_REPLICATED`.**
Annotations: none (`VALID_GENERALIZATION_UNSUPPORTED` not applicable because
Valid overall is −0.001302, in the same direction).

This is a limited confirmation in the frozen data, composition definitions and
historical model. It does not establish the mechanism, does not make the model
competitive, and does not turn the 53-molecule Valid subgroup into a blind test.

---

## 6. Cost, deviations and limits

**Cost.** Training GPU time **0.4343 A100-hours** (PART 0.2144, CONTROL 0.2199),
plus ≈0.003 GPU-hour for the 3.3 s prediction freeze; total **≈0.437 GPU-hours**
(55 % of the 0.8 budget). Parallel training wall **791.7 s (13 min 12 s)**;
GPU stage from launch to frozen predictions ≈17 min. Round wall from the
committed preflight to this report ≈30 min, inside the 30–45 min target and
below the 60 min hard cap. No extra training, seed, split or diagnosis was run.

**Deviations (all disclosed, none outcome-driven).**

1. `rr deploy` initially refused because the remote checkout still had four
   **untracked** copies of v0 analysis files generated there before v0's final
   commit (`analysis.json`, `main_metrics.csv`, `per_key_metrics.csv`,
   `predictions_freeze.json`). Three were byte-identical to the committed files;
   `analysis.json` differed only in volatile `created_utc`/`git` fields. They
   were moved to `/tmp/pst_v1_untracked_backup/` on the remote host to allow the
   fast-forward checkout. No tracked v0 file or cache was changed.
2. During local development, a path-shadowing bug in `pst1_common` (the v0
   re-export loop overwrote `CODE_DIR`/`ROUND`) caused one preflight run to
   write `preflight.json` and `train_labels.npy` into the v0 `analysis/`
   directory. Both were untracked/git-ignored and were deleted before the
   committed preflight and before any GPU job; no tracked v0 code, result,
   checkpoint or cache was modified. The round path is now captured before the
   re-export, and the committed preflight proves the correct v1 paths.
3. Local analysis reads training labels through a 10,000-float sidecar
   (`analysis/train_labels.npy`, git-ignored) whose raw-byte SHA256 is checked
   against the v0 training record, instead of holding the 818 MB P3 cache in
   memory. This changes no label value or analysis formula.
4. There were no other protocol deviations: recipe, seeds, sets, donors,
   evaluation groups, bootstrap RNG and thresholds were not changed.
5. `analysis/run_manifest.json` and `analysis/checks.json` record the local Git
   state at generation time, when the evidence files were written but not yet
   committed (`git_dirty: true`). The tracked revision of every artefact is the
   commit that contains it, not that generation-time field.

**Limits.**

* Two seeds are not enough to estimate training-randomness variance; seed 1 is
  one independent draw and the molecule bootstrap is within-seed sampling noise.
* `Q_target`/`Q_background` are historical development sets; this is a
  confirmatory-design replication on reused data, not a blind test.
* The frozen SSL encoder has seen the unlabelled H/Q/M graphs (never their
  property labels).
* Official Valid is a secondary development evaluation; the with-`H` group has
  only 53 molecules, and its seed-1 interval, while excluding 0, does not make
  it a powered subgroup.
* The intervention necessarily changes the radius-2 type inventory
  (+553 / −309 types); matching controls molecule covariates and B0 exactly but
  cannot remove that structural difference.
* Per-key and per-molecule overlap are descriptive; the 30 keys share molecules
  and the two seeds are not independent samples of keys.
* The inherited freeze helper calls the historical evaluator, which computes an
  unused diagnostic MAE while writing each prediction file. No label, MAE or
  selection signal enters the frozen prediction arrays; `analyze()` starts only
  after all four files and their hashes are written.
* "Partial supervision" means molecule-level support of a real partial
  environment, not per-branch labels.

---

## 7. Artefacts

`tracks/structural-sufficiency/partial_structural_supervision_confirmation_v1/`

| artefact | content |
|---|---|
| `PROTOCOL.md` | frozen design, preflight gates, training, evaluation, cross-seed, A/B/C/D rule |
| `configs/pst_v1.json` | machine-readable constants and thresholds |
| `analysis/preflight.json` | 53 asset/schedule/initial-state checks (committed before GPU) |
| `analysis/predictions_freeze.json`, `analysis/predictions/*.npz` | frozen seed-1 aligned predictions + checkpoint hashes |
| `analysis/analysis.json`, `analysis/main_metrics.csv`, `analysis/per_key_metrics.csv` | seed-1 evaluation |
| `analysis/cross_seed_metrics.json` | cross-seed table, effect sizes, per-molecule and per-key comparisons |
| `analysis/checks.json` | asset, execution, checkpoint and prediction checks |
| `analysis/run_manifest.json`, `analysis/rr_jobs.json` | provenance, resources, `rr` job records |
| `runs/PART_s1/*`, `runs/CONTROL_s1/*` | train records + best-M/final checkpoints |
| `code/pst1_*.py`, `tests/test_pst1.py` | seed-parameterised implementation + 8 CPU tests |

Historical large caches are not re-committed; the v0 cache is referenced
read-only by hash.

Execution: host `res` (`a100-2`), driver 550.163.01, torch 2.5.1+cu124.
Code/design/preflight commit deployed for the formal runs: `cd2949d6`.
Artifact commit (runs, frozen predictions, analyses, checks, manifest, this
report): `880f3818`. The final provenance commit adds this note; see `git log`
for its own SHA.

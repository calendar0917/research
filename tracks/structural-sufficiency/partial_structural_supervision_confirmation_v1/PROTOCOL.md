# PROTOCOL — Partial Structural Supervision Transfer, Seed-1 Confirmation v1

Round: `partial-structural-supervision-confirmation-v1` · track `structural-sufficiency`
Repository: `calendar0917/research` · host `res` (`a100-2`, 2 × A100-SXM4-40GB)
Previous round: `partial_structural_supervision_transfer_v0` (final code/artifact commit `fe4dc2e8`)
Official Test: never read, predicted or evaluated.

This is a **single paired replication** of the seed-0 partial-structural-supervision
contrast under an independent supervised-training seed. The design, datasets,
structure definitions, model, recipe, evaluation groups, bootstrap and the
seed-0 decision thresholds are frozen from v0 and are **not** re-opened here.
No new donor search, no new partial-environment build, no new training set, no
SSL retraining, no PCBA work, no extra seeds.

Chronology (enforced by commits and file hashes):

1. this protocol, the round-local code, the tests and the config are committed;
2. the pre-training asset/schedule verification (`analysis/preflight.json`) is
   executed on CPU and committed **before any GPU job**;
3. only if every preflight check passes: the two seed-1 runs are launched in
   parallel on GPU0 / GPU1;
4. all four seed-1 checkpoints are evaluated, predictions are frozen and
   hashed, then the frozen predictions are analysed;
5. the cross-seed analysis and report are written from the frozen artefacts.

The seed-0 numbers are read from the committed v0 artefacts, never retyped and
never re-trained.

---

## 0. Reused assets (read-only, not rebuilt)

| asset | location | identity requirement |
|---|---|---|
| donor selection (`B0`, 451 PART/CONTROL pairs, `F_PART`, `F_CONTROL`, pools, scores) | `partial_structural_supervision_transfer_v0/cache/donor_selection.npz` | sha256 `147d8d5f9b49f425de7a1805649c60c9663e6932d12152dddbf18efaaaf9a413`; every per-array sha256 equals `support_audit.inputs.cache_content` |
| support audit / B6 gates / `R_h` | `..._v0/cache/support_audit.json` (fallback `..._v0/analysis/support_audit.json`) | canonical content digest (excluding `created_utc`, `git`, `runtime_seconds`) `4fdc2b8e78e0ae00116b62d71a725f7bc78b9c21d4c911060c237eb9f4d18504` |
| partial definitions | v0 cache / analysis | reused read-only; not needed by training |
| historical `H`, `Q_target`, `Q_background`, `M`, `F_minus` | `zinc_composition_transfer_v1/cache/support_sets.npz` | loaded by the unchanged `zct_support.load_support()`; `keys.npz` sha256 `5c5e2172…` |
| graph cache, labels, collate/evaluate | `zinc_arch_discovery_v1/cache`, `ad_*` | unchanged; train label-bytes sha256 `f0222d20…` |
| P3-Null model + frozen seed-0 masked-SSL encoder | `zinc_recipe_trunk_v2/ad2_models.py`, `.../pretrain_encoder_s0.pt` | encoder sha256 `006fabc1…`, 413,505 parameters |
| Recipe B, `fit_batches` donor-slot schedule | `ad_train.py`, `zct_support.py`, `zct_train.py` | imported read-only, unchanged |

The remote host already holds the v0 cache and reports byte-identical files
(local and remote sha256 agree). If the cache is missing or any identity check
fails, the run reports `ASSET_BLOCKED` and stops. Only the frozen v0 code may
rebuild the cache deterministically, and the rebuilt cache must pass the same
content checks; no substitute asset is constructed.

### 0.1 Pre-training verification (must all pass)

1. **Row-ID identity.** `b0`, `d_part`, `d_control`, `monitor` hashes equal the
   values recorded in `runs/{PART,CONTROL}_s0/train.json`
   (`base_rows_sha256 d04897b2…`, `donor_rows_sha256 6f923aef… / 6fec215c…`,
   `monitor_rows_sha256 b075393a…`); `F_PART`/`F_CONTROL` are exactly
   `B0 ∪ D_PART` / `B0 ∪ D_CONTROL`; sizes 6,647 + 451 = 7,098.
2. **No complete `H` support** in `F_PART`, `F_CONTROL` or `B0` (recomputed from
   `mol_k2` and the 90 target-key ids, independent of the stored audit gate).
3. **Donor/B0/cache/label content identity** with v0, via the hashes above and
   the pinned file sha256.
4. **Intervention record unchanged**: median `R_h = 1.7779712842516162`,
   84/85 evaluable keys with `R_h > 1`, all seven v0 gates `PASS`.
5. **Disjointness**: `F_PART`, `F_CONTROL`, `B0` have zero intersection with
   `Q_target`, `Q_background` and `M`.
6. **SSL identity**: the encoder file hash equals the v0 training record; the
   seed-0 supervised initial state is reproducible
   (`21963b4313…`), the seed-1 initial state is a different hash
   (`750be56175…`), and the two seed-1 arms share the same initial state.
7. **Schedule identity**: seed-1 `fit_batches` has 56 batches/epoch, 33,600
   updates, 451 donor slots and 6,647 B0 slots per epoch; both arms have the
   same per-batch sizes, donor positions and B0 rows; the 600 seed-1 B0
   permutations are all distinct and have **zero** overlap with the 600 seed-0
   permutations.

If any check fails: write `ASSET_BLOCKED` (asset failure) or `PREFLIGHT_FAILED`
and do not train.

---

## 1. Training (two runs only)

| arm | training set | supervised seed | GPU |
|---|---|---|---:|
| `PART_s1` | original `F_PART` | 1 | GPU0 |
| `CONTROL_s1` | original `F_CONTROL` | 1 | GPU1 |

Fixed conditions (identical to v0): `P3NullModel` (413,505 parameters), the
shared frozen seed-0 SSL encoder, Recipe B, batch 128, 56 steps/epoch,
600 epochs, **33,600 updates**, raw-`y` L1, AdamW (1e-3 → 1e-5 cosine after a
500-update linear warm-up, wd 1e-5, betas (0.9, 0.999), eps 1e-8, gradient clip
5, dropout 0, FP32), selection by **M MAE only** (`argmin`, strict `<`, earlier
epoch on tie), plus the epoch-600 `final` checkpoint. No early stopping, no
learning-rate or duration adjustment.

Seed mechanics are the historical trainer's native ones:
`zct_train.build_model(norm, seed=1, device)` (initialisation RNG) and
`zct_support.fit_batches(..., epoch, seed=1)` (B0 order and donor order). Both
arms receive the same seed, hence the same initial model state, the same B0
rows at the same positions and the same 451 donor slots; only donor identities
differ. Optimisers start from scratch; no seed-0 supervised checkpoint is read
as an initialisation.

---

## 2. Evaluation (frozen)

The round-local evaluator is a seed-parameterised copy of `pst_evaluate.py`:
`--seed` selects `runs/{arm}_s{seed}` and writes
`analysis/predictions/{arm}_s{seed}_{checkpoint}.npz`. The load path asserts
`state["arm"]` and `state["seed"]`, records checkpoint path, SHA256, epoch and
selection metric, and the build seed is passed explicitly. The formulas,
groups, bootstrap RNG (`seed=0` for group deltas, `1` for DID, 2,000 paired
molecule replicates), top-5 removal and per-key logic are unchanged.

Primary (best-M):

```
Δ_target     = MAE_PART(Q_target)     − MAE_CONTROL(Q_target)
Δ_background = MAE_PART(Q_background) − MAE_CONTROL(Q_background)
DID          = Δ_target − Δ_background          (negative = PART better)
```

Secondary: `M` MAE; Official Valid overall; the 53 Valid molecules containing
≥ 1 complete `H` key; the 947 without. Official Valid is never used for
checkpoint selection. `best-M` is the primary checkpoint; `final` is the
stability diagnostic.

Reported for seed 1: absolute MAEs, paired molecule differences, 2,000-
replicate bootstrap intervals, DID and its interval, share of improved
molecules, top-5-removal results, per-key results, the improved share for
evaluable keys with ≥ 5 `Q_target` molecules, and the Spearman correlation
between `R_h` and per-key improvement. Bootstrap RNG is identical to v0.
Per-key numbers are descriptive; the 90 keys share molecules and are never
treated as independent samples. No stratification is added after seeing the
result.

Predictions for all four checkpoints are frozen and hashed **before** any
label is read by the analysis stage.

---

## 3. Pre-declared analysis

### 3.1 v0 PROMISING criteria (computed verbatim, unchanged thresholds)

On seed 1, `PARTIAL_SUPERVISION_TRANSFER_PROMISING` requires all of: best-M
`Δ_target ≤ −0.010`; best-M `DID ≤ −0.007`; the `Δ_target` bootstrap interval
excludes 0; the top-5 removal leaves `Δ_target < 0`; the final checkpoint has
`Δ_target < 0`; all intervention/execution checks pass. This is a diagnostic
recomputation, not the confirmation rule.

### 3.2 Seed-1 confirmation rule (ordered, exact)

Let `dt`, `dbg`, `did` be best-M values, `dt5` the top-5-removed `Δ_target`,
`dtf`, `didf` the final-checkpoint values, and `exec_ok` the conjunction of the
preflight and execution checks.

* **A `PARTIAL_TRANSFER_REPLICATED`** iff
  `dt ≤ −0.005` **and** `did ≤ −0.005` **and** `dt5 < 0` **and**
  `dtf < 0` **and** `didf < 0` **and** `exec_ok`.
* **B `GENERIC_DATA_SELECTION_SIGNAL`** iff not A and
  `dt < 0` and `dbg < 0` and `did ≥ −0.005`
  (the background group improves by about as much as the target group; no
  target-specific gain of the limited-confirmation size).
* **C `PARTIAL_TRANSFER_NOT_REPLICATED`** iff not A, not B, and
  (`dt ≥ 0` or `did ≥ 0`) and not (`dtf < 0` and `didf < 0`)
  (the target gain or its specificity reverses without consistent final
  support).
* **D `INCONCLUSIVE`** otherwise (direction consistent but effect too small,
  best-M/final conflict, resource or execution problem, or any other mixed
  result).

The `−0.005` values are the round's minimum limited-confirmation effect size;
they do **not** replace the v0 `−0.010 / −0.007` PROMISING thresholds and are
not a significance test. No threshold is changed after seeing a result.

**Official Valid annotation.** Independently of the label, report whether
Official Valid moves in the same direction (`Δ < 0`) overall, with `H`, and
without `H`. If the verdict is A and the overall Valid `Δ` is still positive
(PART worse), additionally tag `VALID_GENERALIZATION_UNSUPPORTED`. The
annotation does not change the A/B/C/D verdict.

### 3.3 Cross-seed analysis (no extra training)

Place seed 0 and seed 1 in one table: `Q_target` PART/Control MAE, `Δ_target`,
`Δ_background`, DID, top-5-removed `Δ_target`, Official Valid overall `Δ`, and
Valid-with-`H` `Δ`, at best-M and final. Then:

1. same direction of `Δ_target` and DID across seeds (best-M and final);
2. per-seed effect sizes and the equal-weight mean of the two seeds;
3. for the same `Q_target` molecules, the per-molecule paired absolute-error
   differences (`|e_PART| − |e_CONTROL|`) of the two seeds: Pearson and
   Spearman correlation, share improved by both, by only one, and degraded by
   both;
4. for the common evaluable target keys (partial support, ≥ 5 `Q_target`
   molecules): share improved by both seeds and the cross-seed correlation of
   per-key improvement.

Only metrics and error differences are averaged across seeds. Model predictions
are never averaged; no ensemble/stacking/distillation/residual model is built.
Two seeds do not establish a training-randomness confidence interval, and the
molecule bootstrap does not substitute for independent training repetitions.

---

## 4. Resource and stop rules

* Two A100 GPUs, one run per GPU, in parallel.
* Only the two seed-1 supervised runs (plus the cheap GPU inference that writes
  the frozen predictions) may run.
* Target total wall 30–45 min, hard cap 60 min. GPU budget: 0.8 A100 GPU-hour
  total; training only is expected ≈ 0.45 GPU-hour.
* No seed 0 retraining, no PCBA work, no support-audit rebuild, no new donor
  search, no SSL retraining, no Official Test access, no extra seeds after the
  result.
* If the two trainings cannot complete inside the caps, stop and report the
  resource failure; do not shorten training or change the recipe.

## 5. Deliverables

`PROTOCOL.md`, `REPORT.md`, `configs/pst_v1.json`, `code/`, `tests/`,
`runs/{PART,CONTROL}_s1/{train.json,best_M.pt,final.pt}`,
`analysis/predictions/{arm}_s1_{best_M,final}.npz`,
`analysis/preflight.json`, `analysis/predictions_freeze.json`,
`analysis/analysis.json`, `analysis/main_metrics.csv`,
`analysis/cross_seed_metrics.json`, `analysis/per_key_metrics.csv`,
`analysis/checks.json`, `analysis/run_manifest.json`, `analysis/rr_jobs.json`.
Historical large caches are not re-committed.

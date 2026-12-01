# REPORT — Structural Operator Assembly Network v0 (SOAN v0)

Protocol: `soan-v0` (version `soan-v0.1-2026-12-02`).
Formal run commit: `374926dac8b0d507123c0da34ae09c852cfc8103`.
Post-run check/analysis commit: `459378fde1eaec506b82c50dcf9f1e3e75a13da9`.
Analysis metadata rerun: `48f6a611bdf8e7661bc437f07996714951da8f62` (jobs,
timing and anomaly fields; numeric results unchanged).
Final repository commit: the commit containing this file (reported with the
answer). Official Test was not accessed.

All numbers below are from the two formal full-data runs, the frozen
checkpoints and the full Official Valid split (1,000 molecules). The structural
cache is built only from Train/Valid and is label-free.

---

## Answers first

### 1. Is SOAN actually better than FLAT?

**No.** SOAN's best Valid MAE is **0.128673** (epoch 423); FLAT's is
**0.123618** (epoch 489). The observed difference is **SOAN − FLAT =
+0.005055** (SOAN worse). At the final checkpoint the difference is
**+0.005057** (0.129961 vs 0.124904), so the direction is consistent but
favours FLAT. The 2,000 paired-molecule bootstrap interval for the best-checkpoint
difference is **[-0.005414, +0.020176]** and 22.65% of resamples favour SOAN;
the interval includes zero and the point estimate favours FLAT.

There is one descriptive nuance: on Valid molecules whose exact local
structures are all seen in Train (686 molecules), SOAN is slightly better
(0.099958 vs 0.101922, delta −0.001964); on molecules with at least one
Valid-only exact structure (314 molecules), SOAN is worse (0.191407 vs
0.171016, delta +0.020392). This is a post-hoc group description, not a causal
claim and not enough for promotion.

### 2. Does it beat historical strong independent structure models?

**No.** Historical read-only references are DCC-L four-seed mean Valid MAE
≈0.07599, historical DCC-L seed1 ≈0.07384, and LCRC-A seed0 ≈0.07658. SOAN is
**+0.0521 to +0.0548 MAE worse** than those references. FLAT is also worse
(+0.0470 to +0.0498). The architectures, SSL/recipes and parameter counts are
different; this is not a matched causal comparison.

### 3. How far is performance from 0.070?

* SOAN best Valid MAE 0.128673 → **+0.058673** from 0.070; **+0.055673** from 0.073.
* FLAT best Valid MAE 0.123618 → **+0.053618** from 0.070; **+0.050618** from 0.073.

Both arms are far outside the pre-registered promotion region.

### 4. Were local structure computation and assembly really executed?

**Yes.** Evidence:

* 231,664 real rooted radius-2 induced-structure instances in Train; 23,083
  instances in Valid.
* 15,218 exact Train types and 637 Valid-only exact types; type ids are never
  embedded and Valid-only content enters the shared content encoder.
* Train instance/type reuse is **15.22×**; within a batch the mean is 1,212.2
  unique types for 2,932.5 local instances (58.7% of instance computations
  avoided; the mean of per-batch ratios is 56.97%). Reuse is per batch only;
  there is no cross-step cache.
* Naive per-instance dense-`P_s` assembly matches the production scatter:
  max `A` error 4.77e-7, `C` exact, max `X0` error 2.38e-7.
* Reuse vs per-instance local computation: prediction 1.49e-8, parameter
  gradient 1.77e-8; gradients accumulate true multiplicity.
* All real diagonals and physical bonds have `C >= 3` (minimum), max coverage
  count 14 (Train) / 13 (Valid); 48.8% of all ordered pairs are covered.
* Local blocks and the assembly path receive non-zero gradients; the assembly
  `A` gradient norm is 7.08e-4 in the check batch.
* The independent traceability recomputation of `X0` agrees with the real
  forward to 9.54e-7; the same seen type in two different molecules gives a
  numerically identical operator (max diff 0.0).

### 5. Is the actual compute cost acceptable?

**Yes, within the stated budget.** The two formal runs ran in parallel and the
formal phase wall time was **94.2 min**, below the 120-minute hard cap. Total
formal GPU use was **2.223 A100 GPU-hours** (budget 4):

| arm | wall | GPU-h | peak allocated memory | Valid inference |
|---|---:|---:|---:|---:|
| SOAN | 5,637.2 s (93.95 min) | 1.566 | 2,944.6 MiB | 0.203 ms/mol |
| FLAT | 2,367.1 s (39.45 min) | 0.658 | 3,281.1 MiB | 0.138 ms/mol |

SOAN is 2.38× more expensive in training wall time and 1.48× slower at
inference than FLAT, while producing worse Valid MAE. No OOM occurred; the
40 GB A100s were far from full.

### 6. Did it meet the pre-defined architecture promotion rules?

**No.** The result is **`NO_PERFORMANCE_ADVANCE`**. SOAN best Valid MAE
0.128673 is far above 0.073, and neither the strong nor promising rule is met.
All 20 correctness checks pass, but the performance condition fails. This is
not reported as a competitive architecture.

---

## Main table

| Model | Params | Best Valid MAE | Best Epoch | Final Valid MAE | Train MAE | GPU-h |
|---|---:|---:|---:|---:|---:|---:|
| SOAN_s0 | 512,753 (effective 512,753) | 0.128673 | 423 | 0.129961 | 0.018186 | 1.566 |
| FLAT_s0 | 512,753 (effective 512,729) | 0.123618 | 489 | 0.124904 | 0.011038 | 0.658 |

Train MAE is the frozen best checkpoint re-scored in eval mode on the full
10,000-molecule Train split. For completeness, the final checkpoints score
0.004811 (SOAN) and 0.004778 (FLAT) on Train, showing severe overfitting in both
arms. The FLAT effective parameter count is 24 lower because its full-graph
encoder uses only shell index 3; the 24 unused shell-row parameters are present
in the shared state dict and are explicitly reported, not disguised capacity.

Selection is strict lowest full-Valid MAE (ties earliest). Best/final direction:
**consistent but unfavourable to SOAN** (SOAN − FLAT is
positive at both checkpoints).

The executed SOAN path is the specified one: real rooted radius-2 induced
structures are encoded by the shared content-only `PairEncoder` into local
ordered-pair operators `K_S`; each is placed at its true graph positions by
`A = Σ_s P_sᵀ K_S P_s`, coverage is `C = Σ_s P_sᵀ P_s`, and
`X0 = A / max(1, C)` where `C > 0`, otherwise the direct pair state `B`. Shared
position encoding is added, blocks 3–4 run globally, and the unified six-group
readout produces the scalar. FLAT uses the identical encoder/readout and all
four relation blocks directly on the full-graph pair tensor; it has 24 unused
shell-row parameters and no local assembly.

---

## Training curves and optimisation behaviour

Both arms use the frozen recipe: full 10k Train, 600 epochs, 79 steps/epoch,
batch 128 (78×128 + one rotating 16-molecule batch), 47,400 AdamW updates,
raw-y L1, warm-up 500, per-step cosine, clip 5. Selected full-Valid values:

| epoch | SOAN Train MAE | SOAN Valid MAE | FLAT Train MAE | FLAT Valid MAE |
|---:|---:|---:|---:|---:|
| 1 | 1.47822 | 1.39755 | 1.47569 | 1.40019 |
| 100 | 0.11440 | 0.16009 | 0.10622 | 0.15106 |
| 200 | 0.06571 | 0.14234 | 0.07089 | 0.14459 |
| 300 | 0.04308 | 0.13639 | 0.04604 | 0.13273 |
| 400 | 0.02679 | 0.13386 | 0.02802 | 0.12756 |
| 500 | 0.01049 | 0.12978 | 0.01118 | 0.12498 |
| 600 | 0.00491 | 0.12996 | 0.00494 | 0.12490 |

Both arms reduce Train loss strongly while Valid MAE plateaus after roughly
300–400 epochs; Train MAE reaches ≈0.005 by epoch 600. This is a large
generalisation gap, not a numerical failure. Gradient clipping is active on
31.1% (SOAN) and 35.0% (FLAT) of updates on average; maximum observed gradient
norms are 17.6 and 18.1. All losses and gradients were finite for all 47,400
updates.

The best Valid epochs (423 and 489) are late, and best-to-final differences are
small (SOAN +0.001288, FLAT +0.001286). There is no early-stopping or
Valid-based recipe adjustment; the 600-epoch horizon is the pre-registered one.

Curves and per-epoch records: `runs/SOAN_s0/curve.csv`,
`runs/FLAT_s0/curve.csv`, plot `analysis/curves.png`.

---

## Valid structure-support groups (descriptive)

Exact local identity is the new rooted induced-graph identity. Historical k2 is
the old radius-2 nested-content signature, reproduced from the frozen
definition and cross-checked against the historical Valid flag.

| group | n | SOAN best | FLAT best | Δ (SOAN−FLAT) |
|---|---:|---:|---:|---:|
| exact: all local types seen in Train | 686 | 0.099958 | 0.101922 | −0.001964 |
| exact: at least one Valid-only type | 314 | 0.191407 | 0.171016 | +0.020392 |
| k2: all k2 seen in Train | 749 | 0.099353 | 0.102006 | −0.002652 |
| k2: at least one unseen k2 | 251 | 0.216166 | 0.188110 | +0.028056 |
| all Valid | 1,000 | 0.128673 | 0.123618 | +0.005055 |

Cross-tab: exact-unseen & k2-unseen = 251; exact-unseen & k2-seen = 63;
exact-seen & k2-unseen = 0; neither = 686. The new exact identity is finer than
the old k2 identity. Valid has 674 unseen exact instances out of 23,083
(2.92%; 637 Valid-only types) and 314/1,000 molecules with at least one unseen
exact type (31.4%). Historical k2 unseen: 251/1,000 molecules (25.1%), 506/23,083
atoms; the reproduced flag matches the historical reference with **0 flag
mismatches** and maximum atom-fraction difference 4.76e-10.

The descriptive pattern is that SOAN is slightly better when all exact local
types are seen, but worse when unseen exact types are present. Because the
groups have different molecule composition and difficulty, this is not a causal
statement; the all-Valid result remains the primary metric.

Full table: `analysis/valid_group_metrics.csv`.

### Paired bootstrap

2,000 paired molecule resamples of the 1,000 Valid rows, seed 0:

| comparison | observed SOAN−FLAT | 95% interval | resamples favouring SOAN |
|---|---:|---:|---:|
| best checkpoint | +0.005055 | [−0.005414, +0.020176] | 22.65% |
| final checkpoint | +0.005057 | [−0.005265, +0.019755] | 22.15% |

The interval includes zero. The point estimate is worse for SOAN; this is a
development comparison, not a significance test.

---

## Correctness and provenance checks

The formal runs started only after a 20/20 check gate. The pre-formal gate was
`soan0-checks-4` on run commit `374926da...`; after a traceability-helper fix
(no model/data change), the checks were re-run as `soan0-checks-5` on
`459378fd...`, again 20/20. The current `analysis/checks.json` is the latter.

Maximum observed FP32 invariance/equivalence errors (target 1e-5):

| check | result |
|---|---:|
| local operator + dense-`P_s` assembly (`A`, `C`, `X0`) | 4.77e-7, 0, 2.38e-7 |
| within-batch type reuse vs per-instance (prediction, gradient) | 1.49e-8, 1.77e-8 |
| atom renumbering | 1.49e-8 |
| legal automorphism equivariance of the local operator | 5.96e-8 |
| padding invariance | 3.73e-9 |
| batch regrouping | 2.98e-8 |
| checkpoint save/reload (state dict equal; prediction) | exact; 7.45e-9 |

Other checks: labels/row ids align exactly; extraction matches direct induced
subgraphs; WL candidate buckets are split by exact VF2 (170/903 sampled Train
buckets and 177/909 sampled Valid buckets; no hash-merged isomorphic pair);
every real diagonal and physical bond has `C >= 3`; the 637 Valid-only types
have zero Train support and no type-id embedding exists; both arms share the
same initial state dict hash (`17c4a34a...`), optimizer configuration/order,
batch-plan hash (`f78ba4df...`) and 47,400 updates; all four blocks and the
SOAN assembly path have non-zero gradients; SOAN shell rows 0–3 receive
gradient, while FLAT receives gradient only in row 3; the readout counts
partition the true pairs and empty groups are exactly zero.

Coverage: 48.8% of all ordered pairs are covered by at least one real local
structure (Train and Valid), with minimum diagonal/edge coverage 3 and maximum
count 14/13. The remaining pairs use the direct pair state `B`, as specified.

---

## Traceability demonstration

Three Valid molecules were selected by the fixed hash
`sha256("soan-v0-trace-" + row)`:

| row | atoms | roots/instances | exact unseen instances | independent `X0` recomputation error |
|---:|---:|---:|---:|---:|
| 455 | 25 | 25 | 0 | 9.54e-7 |
| 370 | 23 | 23 | 0 | 7.15e-7 |
| 675 | 26 | 26 | 0 | 9.54e-7 |

For row 455, every root is retained; examples of several real local structures
assembling to the same full-graph ordered pair include pair (0,1) with `C=4`
and contributions from exact types 37 (Train support 6,596), 329 (254), 328
(169) and 501 (151), at their true local indices. The assembled `A_mean` is the
divided sum of those four ordered-pair contributions; the independent dense
recomputation agrees with the real forward. Across the three rows, all exact
types happen to be Train-seen; the unseen population is covered by the group
table, not hidden. The same seen type 37 appears in Valid rows 0 and 2 and its
local operator is numerically identical (max diff 0.0; Train support 6,596).

Full records, including the `C` matrix and contribution vectors, are in
`analysis/traceability.json`. Latent channels are not interpreted as physical
properties or causal contributions.

---

## Historical context

Read-only, not re-run, not a matched control:

| reference | Valid MAE | SOAN gap | FLAT gap |
|---|---:|---:|---:|
| DCC-L four-seed mean | 0.07599 | +0.05268 | +0.04763 |
| DCC-L seed1 | 0.07384 | +0.05483 | +0.04978 |
| LCRC-A seed0 | 0.07658 | +0.05209 | +0.04704 |

These historical models differ in architecture, SSL/pretraining, training
recipe and parameter count. The comparison is contextual only. Both SOAN and
FLAT are far behind; no causal claim about the assembly mechanism is made from
this gap.

---

## Protocol compliance

* Exactly two formal runs, seed 0 only; full 10,000 Train / 1,000 Valid; no
  additional seeds, radii, layers, learning-rate searches or PCBA experiments.
* Official Test was never read (`test_split_read: false` in the frozen catalog
  and cache metadata); all reported numbers are Train/Valid.
* No historical weights, no SSL/pretraining, no ensemble/EMA/distillation, no
  RDKit or label-formula features, and no GNN backbone.
* Architecture fixed as pre-registered: pair width 96, contraction rank 48,
  FFN hidden 192, four untied relation blocks, embeddings atom 32 / bond 8 /
  distance 16 / shell 8, one shared `PairEncoder`, unified six-group readout
  1160→192→128→1; 512,753 parameters, below the 800k cap.
* Local type reuse is within-batch only; there is no cross-step cache.

---

## Decision

**`NO_PERFORMANCE_ADVANCE`.** SOAN did not reach 0.073, is not better than FLAT,
and does not meet any promotion condition. SOAN is worse than FLAT overall by
+0.005055 (best) and +0.005057 (final), with a bootstrap interval that includes
zero. All correctness checks pass, so this is a performance outcome, not an
engineering failure.

The exact-seen group is the only place where SOAN is slightly better
(−0.00196); it is a descriptive relative signal, not an architecture promotion.
No additional seed, radius, layer, learning-rate, architecture or PCBA
experiment is proposed or run.

---

## Deviations, anomalies and resource record

**Pre-registered engineering deviations** (identical for both arms):

1. Graph-size bucketing: 78×128 + one rotating 16-molecule batch per epoch;
   sample count and supervision weight unchanged; plan hashes frozen.
2. Exact-size local grouping: local blocks see no padding; the local object and
   operator equations are unchanged.
3. Representative local order with VF2 mapping; automorphisms are handled by
   operator equivariance (checked).
4. The shared state dict includes 24 shell-row parameters that FLAT does not
   use; they are reported as ineffective, not capacity.

**Engineering anomalies** (all recorded in `analysis/run_manifest.json`):

* The first check jobs failed on CPU/CUDA placement and CUDA→NumPy conversion;
  fixed, check-only, no model/data change.
* The first 2-epoch timing jobs failed at scoring on a CUDA label conversion.
  While diagnosing this, the per-epoch validation path was found to evaluate the
  Train cache instead of the Official Valid cache. That was fixed **before any
  formal run**: `run_training` now takes an explicit `valid_cache`, asserts the
  split is `valid`, and `score_checkpoints` reloads `best.pt` and verifies its
  stored Valid MAE. The failed timing “valid” numbers were Train metrics and are
  not used anywhere.
* The first analysis job's traceability mini-cache used cumulative node sizes
  in `inst_ptr`, so only a subset of roots was displayed. Fixed and re-run as
  `soan0-analysis-2`; formal training, checkpoints and predictions were
  unaffected.

No formal run had a non-finite value, OOM, or crash. The two formal runs used
the full 10,000 Train molecules and the full 600-epoch horizon. The structural
cache took 118.3 s on CPU and is not part of the GPU training cost.

Resource ledger:

* Formal phase wall: **94.2 min** (start 2026-12-01 23:18:53, finish
  2026-12-02 00:53:02); hard cap 120 min.
* Formal GPU-hours: **2.223** (SOAN 1.566 + FLAT 0.658); budget 4.
* Timing pretest: 2 epochs, SOAN 20.0 s / 0.006 GPU-h, FLAT 8.6 s / 0.002 GPU-h.
* Checks/analysis: seconds on one A100; prep CPU-only.
* Peak allocated GPU memory: 2,944.6 MiB (SOAN) / 3,281.1 MiB (FLAT) on 40 GB A100s.

---

## Artifacts

```
REPORT.md
DESIGN.md
PROTOCOL.md
configs/soan_v0.json
code/soan_common.py, soan_data.py, soan_model.py, soan_batch.py,
     soan_train.py, soan_runner.py, soan_checks.py, soan_analysis.py
tests/test_soan_cpu.py
analysis/main_metrics.csv
analysis/checks.json
analysis/run_manifest.json
analysis/prep.json
analysis/frozen_stats.json
analysis/init_state.json
analysis/batch_plan.json
analysis/valid_group_metrics.csv
analysis/bootstrap.json
analysis/summary.json
analysis/traceability.json
analysis/predictions_valid_best.csv
analysis/curves.png
analysis/rr_jobs.json
analysis/timing_soan.json, timing_flat.json
runs/SOAN_s0/{best.pt, final.pt, last.pt, curve.csv, train.json, score.json, predictions/}
runs/FLAT_s0/{best.pt, final.pt, last.pt, curve.csv, train.json, score.json, predictions/}
```

Checkpoint SHA256 values, prediction hashes, cache hashes, batch-plan hash,
initial-state hash, job/run IDs and the formal run commit are in
`analysis/run_manifest.json`. Checkpoints and per-run predictions are local
run artifacts (git-ignored by the repository convention); the small analysis
tables and this report are tracked.

**Bottom line:** the structural implementation is real, checked and traceable,
but it did not produce a predictive advantage on this full-data ZINC protocol.
SOAN is worse than the equally parameterised FLAT reference, both are far from
historical strong models, and the pre-registered decision is
`NO_PERFORMANCE_ADVANCE`.

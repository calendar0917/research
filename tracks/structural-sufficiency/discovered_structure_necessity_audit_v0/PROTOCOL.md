# PROTOCOL — discovered_structure_necessity_audit_v0

Frozen before the first formal training run. Baseline: `649d2eb5`.
Round type: exploratory mechanism audit, not model exploration.

## 0. Scope

Only two questions:

1. After a **full retrain** of the same architecture, does removing the frozen
   DISC set still hurt more than removing the matched random set?
2. Do the three frozen carboxyl types share a stable, describable computation?

Forbidden: architecture/reader/basis/vocabulary/training-objective changes,
Teacher, R2 fusion, hyper-parameter search, low-label training, extra seeds.
Official Valid and Test are never constructed, read or evaluated. No structure
discovery is re-run; the DISC and MATCH sets are read from
`task_grounded_structure_discovery_v0` and are frozen.

## 1. Data, assets and identity

* Isolated MolLipo Train cache, sha256 `f737da46…dd38c4`; frozen D0/D1 splits
  (2 856 Fit / 504 Dev each), identities `60ac13c0…2559e` / `c94e2d4b…b6bee`.
* Reuse the CACHE-LEGACY ALL dictionary, LOG transform, GLOBAL-128 ALL basis,
  hidden 64, K = 4, SN-V reader, calibration and recipe. No new basis, scale,
  dictionary or target standardisation.
* All reported retrained arms use the complete 2 856 Fit labels and Dev only
  for the frozen checkpoint-selection rule. Official Test is forbidden.
* Experiment B reuses the frozen full-ALL checkpoints and the three fixed
  OOF checkpoints; it trains no model.

## 2. Experiment A — full structural space, six mandatory arms

For each split, three arms:

| arm | accessible roles |
|---|---|
| `ALL` | every ALL rooted role |
| `ALL-DISC` | ALL minus every role of the 32 frozen DISC types |
| `ALL-MATCH` | ALL minus every role of the first frozen matched set |

All six arms are mandatory; neither split is cancelled after the other's
result. Each arm starts from the **same** calibrated ALL-LEGACY state (not from
a trained checkpoint), has the same 11 717 parameters, uses the same ALL basis,
full Fit labels, batch order, seed 0, recipe, cosine horizon 360, min 80
epochs, patience 50, and Dev-RMSE checkpoint selection. The only difference is
the q projection (`q = U D` restricted to the accessible role rows).

Training data/recipe are the CACHE-LEGACY ones; no early cancellation, no
retuning. D0 and D1 run concurrently on the two GPUs.

Report per arm: best/Final Fit and Dev RMSE, best epoch, curve, role count,
initial-state hash, parameter count. Define on Dev:

```
harm_retrain = RMSE(ALL-DISC) - RMSE(ALL)
specificity  = RMSE(ALL-DISC) - RMSE(ALL-MATCH)
```

Also report the previous frozen removal `harm_frozen` and the ratio
`harm_retrain / harm_frozen`, and error changes on DISC-hit / DISC-non-hit
molecules (MATCH hits separately). Paired scaffold bootstrap: 2 000 resamples,
seed 1703, resampling Dev scaffolds; report 95 % CIs for both contrasts.

Gate: both splits must have `harm_retrain > 0` and `specificity > 0`; each
quantity's cross-split mean must be ≥ 0.015. Then and only then:
`RETRAINED_NECESSITY_SIGNAL`. Otherwise no necessity conclusion. If the frozen
removal is large (mean `harm_frozen` > 0.05) and the retrained loss is near zero
(mean `harm_retrain` < 0.005), record the descriptive label
`ADAPTATION_RECOVERS_REMOVAL`; this is not a mechanism claim.

## 3. Experiment B — fixed carboxyl-family audit

Fixed cases, resolved by exact key in each split:

* `4:16081376593:10584`
* `4:16081044817:10584`
* `4:16092656977:10584`
* common neutral core `3:28063057:78` (C H0, O double H0, O single H1)

No Dev result may add, replace or remove a case. B is **post-hoc mechanism
audit**; the family was suggested by the previous D0/D1 results and is not an
independent confirmation.

### B1 — real structure relation

Use exact attributed-graph matching and physical atom occurrences. Verify:

* the three types contain the common neutral `C(=O)OH` core;
* the core's type identity and role identity in CORE, and its Fit coverage;
* Fit/Dev occurrence counts and molecule/scaffold support of the core and the
  three extensions;
* the overlap relation: every extension occurrence maps to a core occurrence;
  count unique core occurrences, shared cores, and extension multiplicity;
* deterministic count identities versus merely repeated expression of the same
  core (`n_ext_occurrences`, `n_unique_core_mapped`, per-type overlap matrix).

### B2 — computational response

Reuse the frozen full-ALL model (Dev) and the three fixed OOF models (Fit,
held-out fold only). No model is trained or selected here.

For each type and each of the fixed interventions `FULL`, `REMOVE-CORE`,
`REMOVE-EXT` (all three types), `REMOVE-BOTH`, plus the three frozen per-type
removals, record original and masked prediction and:

```
delta = pred_full - pred_masked
C = (y - pred_masked)^2 - (y - pred_full)^2
C = 2 (y - pred_full) delta + delta^2
```

Report mean, median, IQR, positive-sign fraction, and between-scaffold variation
of `delta`; report `C` and RMSE change. Split by one vs multiple occurrences of
the target. For the common molecule set, report the core/ext/both responses and
the interaction `delta_both - delta_core - delta_ext`. All comparisons are on
molecules containing the target extensions; this is a model intervention, not a
chemical deletion.

### B3 — common-law judgment

Check whether the three types have the same signed-response direction and
whether their median amplitudes differ by less than the cross-molecule spread.
Estimate the OOF family median from `REMOVE-EXT` delta over unique common-set
molecules; compare the exact-type OOF medians and the Dev medians descriptively.
No learning model, no context gate, no fit. Separate evidence for a common
response, context dependence, and differences attributable only to the residual
term in `C`.

## 4. Correctness checks

Same initial state and recipe across the three arms; exact role deletion with
all other q entries unchanged; full-Fit labels in every retrained arm; OOF fold
isolation; checkpoint replay; intervention decomposition closure; exact
extension-to-core occurrence mapping; no Teacher/Valid/Test access. Checkpoint
selection uses Dev only, as frozen.

## 5. Resources and stopping

Wall clock target 20–40 min, hard cap 60. GPU target ≤ 0.15 A100·h, hard cap
0.3. Single seed 0. D0/D1 use separate GPUs. Stop after the six mandatory arms
and the fixed B audit; no follow-up module, no extra seed, no new vocabulary.
All results are exploratory evidence. If both A questions fail, stop the fixed
dictionary route's model experiments; do not propose a new module in this
round.

## 6. Deliverables

Short `REPORT.md`, this protocol, code, result JSON/CSV, checks, at most two
core figures, and a commit pushed to `origin/main`.

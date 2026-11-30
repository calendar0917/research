# SKAG-Scout-v0 — PROTOCOL

Structural knowledge accumulation and generalisation: the last probe before a
night-time long run. Round `structural_knowledge_accumulation_scout_v0`, track
`structural-sufficiency`, reference commit `764fab27`, seed 0.

The agent implements and verifies the pre-declared analyses below. It does not
design new research methods and does not start the night-time long run.

---

## 1. Questions

- **Q1** Once the corrector is fitted on the *same* base-model distribution it is
  applied to, do the truncated (TAIL) structures produce a real predictive gain?
- **Q2** On the larger MolHIV task, does lifting the structural-vocabulary
  truncation have learning value?
- **Q3** Which support and coverage facts should enter the long run?

No new ensembling, low-rank or GNN-architecture study.

## 2. Budget and execution

- Target 50–60 min wall clock, hard deadline T0+65 min, ≤2 A100 GPU-hours.
- No new long training after T0+45 min; ≥10 min reserved for report/verify/commit.
- CPU: Lipo matched correction; MolHIV assets and support statistics.
- GPU0 (res): H-FROZEN. GPU1 (res): H-ALL. At most one extra arm (H-SUPPORTED).
- If throughput is insufficient, finish the core contrast and record the gap; do
  not convert a short run into a performance claim.

## 3. Route A — distribution-matched per-model correction (CPU)

Reused unchanged: SPKF-v0 `runs/OOF-NORM-fold{0,1,2}/best.pt` and
`predictions.npz`, `runs/tail_correction.npz`, the SUCB ALL-SEEN counts and the
fixed three scaffold folds. No base model is retrained. `D_fit` 2659, `D_check`
701, Official Valid 420. Official Test is never read, predicted or evaluated.

For fold model `f_i` (trained on the other two folds), the corrector is fitted on
fold `i` only, with target `r_i = y - f_i`. Per-model correctors are never
pooled. Final predictions average the three corrected full predictions.

| arm | definition |
|---|---|
| A-BASE | `mean_i f_i` — must reproduce SPKF 0.6683 / 0.7281 |
| A-BIAS | `f_i + mu_i`, `mu_i = mean_{fold i}(r_i)` |
| A-CAL | `a_i + b_i f_i` fitted on fold i |
| A-CORE | `f_i + mu_i + 0.5 g_i^CORE`, centred residual, CORE kernel |
| A-TAIL | same with the 9545 truncated Train-visible FULL types |
| A-JOINT | same with `0.5 K_CORE + 0.5 K_TAIL` |

CORE and TAIL columns are aligned by real canonical keys. `n/sqrt(N)` scaling.
Size features are re-standardised on the correction fold only. Kernel centring
and trace normalisation use the correction fold only. Intercept unpenalised.
Fixed effective `df = 100`; no search. Structural arms use intensity 0.5 as the
pre-declared main result and 1.0 as a pre-declared sensitivity; neither is chosen
from D_check/Valid. BIAS is the primary same-intercept control. Calibration is
not stacked on the structural correction.

Evaluation: per-fold-model and ensemble RMSE/MAE on D_check and Valid; paired
scaffold bootstrap (1000 draws); correction RMS; correction-vs-|error|
correlation; net MSE gain; gross positive/negative gain; per-fold direction
consistency. Fold `i` is in-sample for its own corrector, so only D_check/Valid
are treated as external. This is not a nested cross-validation.

Decision labels: `MATCHED_TAIL_GAIN` / `TAIL_RELATIVE_ONLY` /
`DISTRIBUTION_MISMATCH_NOT_SUFFICIENT`. Thresholds are exploration gates, not
confirmatory statistics.

## 4. Route B — MolHIV expanded FULL vocabulary

### 4.1 Legal entry

Build `data/hiv_labels_allowed.npz` from official Train ∪ Valid row ids only
(37014 rows). The source archive is OGB raw `graph-label.csv.gz`; only allowed
rows are index-extracted, retained and used. No full-length label vector is
materialised for training or analysis. All structure matrices are cropped to the
allowed rows before vocabulary, scaling, support or prediction work. Test rows
never enter vocabularies, scalers, statistics, losses, checkpoint selection or
metrics.

### 4.2 Structure sets

- **H-CORE** historical frozen 754 COARSE + 3652 FULL + 2 standardised size
  features, reproducing `design_CF`'s actual normalisation.
- **H-TAIL** every Official-Train-visible FULL type in `phaseA_instances.npz`
  that is not one of the 3652 frozen FULL types. Historical FULL definition,
  real canonical identity, original integer counts, no frequency filtering.
- **H-ALL** H-CORE ∪ H-TAIL; the 754 COARSE columns are unchanged.
- **H-SUPPORTED** (conditional, at most one extra arm) H-CORE + TAIL types with
  Train doc-freq ≥5 and Train scaffold-freq ≥3. Fixed, not scanned.

The 71,674 all-row FULL types are never reported as Train-visible; the registry
is recomputed on Official Train rows only. Sparse records are read as
(molecule,type) counts; nnz is not occurrence mass.

### 4.3 Training and evaluation

Shared architecture and recipe as in `configs/frozen.json`. Zero-initialised
TAIL columns, identical shared initial weights/bias, identical batch order.
Pre-training outputs on the same molecules are verified identical. Counts are
`count/sqrt(N)`; no per-column z-scoring. Class weights from Train only, mean 1.
Best Valid ROC-AUC checkpoint, ties earliest; epoch curves and fixed epoch
10/20/final metrics recorded. 50 epochs by default; 20 for both arms together if
50 cannot fit the budget (decided before formal training, never per arm).
Report Train/Valid AUC/AP/BCE, parameters, wall, GPU peak; paired
scaffold-cluster bootstrap (1000 draws) on `AUC_ALL − AUC_FROZEN` and AP.

### 4.4 Mechanism (no new training)

Ablate TAIL inputs of the H-ALL best checkpoint to zero; record logit RMS change
and AUC/AP change, plus per-support-group first-layer contribution norms. Group
Valid molecules by label-free TAIL mass (zero / low / high, Train median
threshold) and report counts, scaffolds, atom counts, AUC/AP and paired loss
difference; descriptive only when a group has <20 positives.

## 5. Gates

- A: `MATCHED_TAIL_GAIN` → keep core-preserving incremental learning for the
  night, with a stricter independent cross-fit next.
- B: Valid AUC gain ≥ ≈0.005, AP not obviously down, TAIL actually used →
  `HIV_EXPANDED_LIBRARY_PROMISING`.
- C: H-SUPPORTED clearly above H-FROZEN/H-ALL → `SUPPORTED_EXPANSION_SIGNAL`.
- D: neither route positive → `NO_INCREMENTAL_LIBRARY_SIGNAL`.
- E: reversed or under-budget → `UNRESOLVED`; name the missing contrast.

## 6. Deliverables

`PROTOCOL.md`, `REPORT.md`, `LONG_RUN_HANDOFF.md`, `configs/frozen.json`,
`run_manifest.json`, `code/run_all.sh`, the nine `analysis/*` artefacts, and the
lightweight assets listed in the task (allowed labels, sparse caches, Train-only
registry, mappings, support statistics, checkpoints, curves, row predictions,
per-model Lipo correctors, hashes and measured resource costs).

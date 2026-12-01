# SDLG-v0 — Structural Distinction Learning Geometry

Round: `structural-distinction-learning-geometry-v0`
Track: `tracks/structural-sufficiency`
Base: clean ASKL-v0 HEAD `d5383b93` (recorded again in `run_manifest.json`).
This round is implementation + pre-defined analysis only; no new method search.

## 0. Non-negotiable constraints

- Every reported prediction comes from one independent single model.
- No GNN / message passing / teacher / distillation / ensemble / stacking /
  residual correction.
- Allowed-only data: Official Test is never read, predicted or evaluated.
- D_fit fits, D_check selects checkpoints and branch decisions, Official Valid is
  report-only (never used to choose a checkpoint or method).
- Historical ASKL-v0 directories are read-only inputs. The frozen data bundles
  `askl_hiv.npz`, `askl_lipo.npz` and their refit versions are reused by hash.

## 1. Phase R — RAW/DETAIL execution repair

Historical audit (`analysis/raw_dispatch_audit.json`):

- For each ASKL B-RAW/B-DETAIL seed0/1 run: checkpoint replay under both
  parameterisations against the saved chosen-epoch predictions, plus the
  committed source at the recorded SHA.
- The exact executed source cannot be recovered (`git.dirty`), so this is marked
  `HISTORICAL_EXECUTION_NOT_FULLY_VERIFIABLE`; the available evidence is
  internally consistent.

Repair: one definition, `parameterisation_kwargs(spec) =
{"raw": spec["parameterisation"] == "raw"}`, shared by the training forward,
per-epoch evaluation, checkpoint replay and refit inference. No path may rely on
the default of `eff_weights`.

Matched pair (seed 0):

- `R-RAW` and `R-DETAIL` on the ASKL B FULL/MID/COARSE registry.
- Same input, parameters, initialisation, hidden width, recipe; no L2 and no
  resolution dropout.
- Lipo keeps the same primitive-free B input for both arms.
- HIV 50 epochs, Lipo 240 epochs, original schedules.
- Checkpoint selection on CLOSED D_check (fit-visible FULL identities only) for
  both arms. OPEN metrics are additionally reported for compatibility with the
  historical B series.

## 2. Phase V — key single-model confirmations

### V.1 Lipo inventory L2, seed 1

`V-CORE-L2` / `V-ALL-L2` with the exact ASKL A-series recipe: exact n/sqrt(N)
counts, size features, 128x2 ReLU, explicit first-layer structural L2,
lambda=0.003, original AdamW/dropout/batch/scheduler/240 epochs, D_check
selection, unchanged initialisation rule. Both arms are trained as a matched
pair; no ALL-only run is compared with a historical CORE run.

Recorded: shared-column initialisation equality, added-column initial norm,
initial prediction difference, seed0 (historical) and seed1 metrics, paired
contrasts, sign consistency across seeds.

### V.2 HIV full-Train refit replay

No new training. Existing refit checkpoints are replayed at the internally
determined epochs: A-CORE epoch 2 (its own internal best), A-CORE-L2 epoch 10,
and both at epoch 10. All metrics come from one saved epoch file per model.
Official Valid is not used to select a checkpoint.

### V.3 Refit artefacts

The old shared `refit_{hiv,lipo}.json` files were overwritten by later refits
(only the champion remains while three refit run directories exist). Independent
per-dataset/per-arm summaries are reconstructed from each run's own saved
checkpoint and epoch predictions.

## 3. Phase G — real vs matched-random distinction prior

### Inventory

- HIV: the frozen A-CORE-L2 input (frozen COARSE + frozen FULL, no primitives).
- Lipo: the complete A-ALL-L2 input (636 primitive size1/2 + all fit-visible
  FULL size3/4 + COARSE).

Only FULL columns of the actual prediction input are grouped. A FULL type is
eligible iff its real canonical coarse parent contains at least two of those
input FULL types. Primitive blocks, COARSE columns, singleton families and all
other weights keep plain L2.

### Penalty

For each family c (size |c|), mean response mu_c and

    E_mean  = sum_c |c| ||mu_c||^2
    E_detail= sum_c sum_{s in c} ||w_s - mu_c||^2

with p eligible rows, g non-singleton families, q=(p-g)/p:

    Omega_group = (E_mean + 3 E_detail) / (1 + 2q)

    Loss = L_task + 0.5 * 0.003 * (Omega_group + ||W_other||^2)

The eligible block regulariser has eigenvalue 1/(1+2q) on the g mean directions
and 3/(1+2q) on the p-g within-family contrast directions, trace p; the full
regulariser trace equals plain L2. No new parameters. Ratio 3 and lambda 0.003
are frozen and not scanned.

### Arms (identical forward, parameters, recipe, batch order, init)

- `G-ISO`: plain ||W||^2 (exactly the ASKL A-* -L2 penalty).
- `G-REAL`: real coarse-parent families.
- `G-NULL`: family labels permuted within (size, attribute-erased topology,
  D_fit scaffold-support bin 1-2/3-5/6-15/16+) strata, seed 0. Family size
  multiset, eligible types and regulariser trace/spectrum are preserved.

Intervention gates: >=50% eligible types change co-membership and >=40% of
original same-family pairs break, otherwise `GROUP_NULL_WEAK`.

## 4. Evaluation and decisions

- 1000 paired scaffold-cluster bootstrap draws, fixed seed 0.
- Lipo gain = RMSE_baseline - RMSE_candidate; HIV gain = AUC_candidate -
  AUC_baseline; AP always reported.
- Contrasts: G-REAL vs G-ISO, G-REAL vs G-NULL, G-NULL vs G-ISO, plus the R and
  V pairs.
- Decision thresholds are pre-defined: Lipo ~0.02 RMSE, HIV ~0.008 AUC without
  AP loss. Cases A/B/C/D follow the task specification. A generic regularisation
  gain is never interpreted as real structural knowledge.

## 5. Deliverables

`PROTOCOL.md`, `REPORT.md`, `NEXT_DIRECTION.md`, `configs/frozen.json`,
`run_manifest.json`, `code/run_all.sh`, and the required files under `analysis/`.
Necessary checkpoints, chosen/epoch predictions, canonical family assignments,
NULL assignments, penalty statistics and provenance are kept under `runs/` and
`analysis/`.

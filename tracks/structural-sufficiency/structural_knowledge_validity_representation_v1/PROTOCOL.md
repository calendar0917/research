# PROTOCOL — Structural Knowledge Validity & Representation v1

Round ID: `structural-knowledge-validity-representation-v1` · seed 0 · frozen before any
model training. Direct predecessor: `understandable_structural_knowledge_v0` (frozen commit
`e0e993e6`). This protocol follows the round brief verbatim; where the brief leaves an
implementation choice, the choice is recorded in `configs/frozen.json` before training.

## 0. Scope

Focused mechanism diagnosis, not an architecture search. No new GNN. No additional dataset.
No additional seeds. Test is `EXPOSED_DEVELOPMENT_TEST` and never used for selection,
threshold changes, case selection or branch decisions. D_check was inspected in the previous
round and is `INTERNAL_CHECK` for Train-trained models; it is the only legitimate held-out
molecule pool for D_fit-only models but is not a pristine benchmark.

## 1. Data

* `ogbg-molhiv`, official scaffold split 32901/4113/4113, ROC-AUC primary; AP/BCE/Brier secondary.
* `ogbg-mollipo`, official split 3360/420/420, original-unit RMSE primary; MAE secondary.
  Historical scaffold overlap (Train∩Valid 9, Train∩Test 3) is reported, not repaired.
* Frozen internal partitions from USK-v0: HIV D_fit/D_check = 25534/7367 and three D_fit
  scaffold folds 8376/8782/8376; Lipo D_fit/D_check = 2659/701 and three folds.
* Structures: HIV frozen SGA-v1 754 COARSE + 3652 FULL columns; Lipo frozen design
  423+1209 (Train vocabulary) and 411+1116 (D_fit vocabulary). Values are recovered as
  exact integer counts by `round(value*sqrt(n_atoms))` and verified; no approximate counts
  are rounded into the design.

## 2. Phase 0

`PREVIOUS_ROUND_ERRATA.md` records E1–E7. `analysis/verification.json` must pass:
official IDs/labels/SMILES/split identity; atom and physical bond counts; structural
column identity and FULL→COARSE map; frozen prediction reproduction; exact integer count
recovery; `X_norm*sqrt(N)` equals the recovered integer count; sparse zero/nonzero
patterns; model class/parameter/width/training-row/selection records. Failure to recover
integers triggers a rebuild from frozen instances, not rounding of bad data.

## 3. Phase 1A — corrected MMP pairs

Single-cut MMP definition unchanged: non-ring single bond; one attachment; common core
≥6 heavy atoms; replacement fragment ≤8 heavy atoms; core ≥2/3 of each molecule's heavy
atoms; replacement fragments differ; molecules differ by canonical isomeric SMILES;
≥12 heavy-atom molecule prefilter retained for comparability. Each endpoint stores
`(graph_id, fragment_key, fragment_heavy, core_key, attachment_atom, cut_bond)`. Orientation
is total: fragment heavy atoms, then fragment canonical key, then graph ID; every endpoint
field moves with the swap. Each endpoint is verified to reconstruct its source molecule
from core + fragment. Pairs whose endpoints fail reconstruction are excluded and counted.

Pools are built independently (cuts filtered first, then per-core cap 64 by fixed unordered
graph-ID hash, then one row per unordered graph pair keeping the largest common core):
official Train/Valid/Test internal; D_fit; D_check; each of three D_fit folds. Labels and
predictions are attached only after the pool is frozen.

HIV primary evaluation: all discordant pairs; direction ties score 0.5. Lipo: all-pair
difference MAE/RMSE and direction on `|Δy| ≥ 0.5`. Two molecule-disjoint sensitivity sets
are reported separately: (i) hash-greedy disjoint over all pool pairs then evaluated;
(ii) hash-greedy disjoint over the already-frozen evaluable pairs (label-conditioned
evaluation subset). Pair-connected-component cluster bootstrap is reported when feasible.
1000 paired core-cluster bootstraps. `INSUFFICIENT_SUPPORT` if independent support is too
small.

## 4. Phase 1B — 2×2 representation/readout experiment

NORM: `x_s = n_s / sqrt(max(N_G,1))`. RAW: `x_s = n_s / sqrt(N_ref)` with `N_ref` the median
`N_G` of the actual fitting rows, frozen after training. Same vocabulary, column order,
nonzero pattern and raw counts in both arms. Both keep the two size terms
`[log1p(n_atoms), log1p(n_bonds)]`, Fit-only mean/std and clip ±10; clipping incidence is
reported.

Arms: ADD-NORM, ADD-RAW (4 learnable knots, knot init 25/50/75/90 quantiles of Fit
non-zero inputs, additive `a_j x + Σ v_jk(relu(x-t_jk)-relu(-t_jk))`, contribution dropout
0.1, `f_j(0)=0`, no weight decay on knots, inactive columns stay inactive); MLP-NORM,
MLP-RAW (`d→128→ReLU→Dropout→128→ReLU→Dropout→1`); SIZE-ONLY (only the two size terms,
same additive form). Training: HIV 50 epochs, batch 256, BCEWithLogits; Lipo 240 epochs,
batch 128, Fit-standardised MSE; AdamW lr 1e-3, wd 1e-4, clip 5, no scheduler/early
stopping. Checkpoint: HIV max official Valid AUC, Lipo min official Valid RMSE, ties to
earlier epoch. NORM/RAW share training rows, initialization random numbers, batch order,
step count and evaluation cadence; non-knot init hash equality is recorded. Additive knots
may differ by arm input quantiles, as specified.

Scopes: MAIN = official Train, Train vocabulary, Train size statistics. CHECK = D_fit only,
D_fit vocabulary, D_fit preprocessing. Both train five arms. Official Valid selects
checkpoints in both scopes; D_check never selects a checkpoint.

## 5. Phase 1C — references

Reuse fixed official-split predictions: XGB-ALL, COUNT-ALL, strong-regularised linear,
ADD-TREE, GINE, LCRC-A, Lipo XGB/GINE. New: at most one D_fit-only XGB-NORM per dataset
(binary:logistic / reg:squarederror, depth 5, eta 0.03, subsample 0.8, colsample 0.8,
lambda 5, min_child_weight 1, hist, seed 0, 500 rounds, no search); one D_fit HIV
strong-regularised linear at the frozen historical C, no scan.

## 6. Phase 2 — contrasts and real structural change

Report, in each scope: ADD-RAW−ADD-NORM, MLP-RAW−MLP-NORM, MLP-NORM−ADD-NORM,
MLP-RAW−ADD-RAW, and the difference-in-differences. Check train fit, Valid/Test, D_check,
best epoch, parameter count, curves and numerical anomalies. Pair groups by
`N_A=N_B`, `|N_B−N_A|=1`, `|N_B−N_A|≥2`. From integer counts compute changed structures,
norm-only changes, pseudo-changed families, size-term changes and OOV/unretained changes.
Correct the previous family-failure table once with true counts.

## 7. Phase 2B — function stability

Three frozen folds; ADD-NORM vs ADD-RAW matched; train on the complement, fixed horizon
(HIV 7 epochs, Lipo 120), no checkpoint selection on the held-out fold or D_check. Six
diagnostic models per dataset. `D_FIT_VOCAB_TRANSDUCTIVE_FOLD_DIAGNOSTIC`. OOF predictions
scattered by stored row IDs; a pair is OOF only if one fold model held out both endpoints.

Compare functions in physical-count coordinates `F_s(n,N)=f_s(n/sqrt(N))` and
`f_s(n/sqrt(N_ref))` at fixed `N` (D_fit 25/50/75 percentiles), on the shared supported
integer range. Report direction agreement, amplitude, cross-fold value differences,
D_check contribution differences, sign-flip rate, family totals and size-reference
sensitivity. Primary support filter: HIV ≥100 molecules and ≥10 scaffolds, Lipo ≥40 and
≥5; full-support statistics also reported. No threshold tuning.

## 8. Phase 3 — decomposition, arithmetic intervention, cases

Exact decomposition per pair, in the unified orientation, for both ADD arms:
`Δ_count_s` and `Δ_norm_s` with the prescribed half-sum split; closure target ≤1e-5 (relative
error also reported for large values). Signed and absolute contributions, cancellation,
family net, remainder. Frozen arithmetic intervention `Δz_without_norm` on ADD-NORM; report
corrected and broken pairs, not only successes. Knowledge candidates: HIV columns 2811 and
2230 aligned by canonical key, plus ≤2 new D_fit candidates chosen by support, cross-fold
amplitude/direction, recurrence and independent pair support, never by Test. Repeated
transformation test: ≤4 D_fit transformations per dataset meeting ≥20 pairs, ≥5 cores,
≥10 molecule-disjoint pairs, frozen then evaluated on D_check and Valid/Test. ≤8 HIV and
≤4 Lipo cases selected deterministically by category and hash, never by Test.

## 9. Conditional extra arm

Only if HIV ADD-RAW shows a material Valid or D_check gain (≈0.01 AUC / ≈3 pp direction or
another clear mechanism signal) and time remains: ADD-RAW-RMS with per-column Fit-only
`c_s = RMS(x_norm)/max(RMS(x_raw),1e-8)`, zero-support columns inactive. One run in the
scope(s) with signal. No other scaling, N_ref, exponent, learning-rate or regularisation
scan is permitted.

## 10. Decisions and delivery

Route labels A–G as defined in the brief; use Valid, D_check, real structural change,
mechanism and stability, with Test development-only. Effect references are not significance
or equivalence thresholds. Deliver `REPORT.md`, `PREVIOUS_ROUND_ERRATA.md`,
`NEXT_DIRECTION.md`, frozen config, verification, metrics, pair metrics, contrasts,
normalisation diagnostics, stability, cases, ledger, provenance, checkpoints/predictions/
curves, compute accounting and 4–6 figures. `NEXT_DIRECTION.md` proposes at most one primary
and one fallback direction; the next round is not started.

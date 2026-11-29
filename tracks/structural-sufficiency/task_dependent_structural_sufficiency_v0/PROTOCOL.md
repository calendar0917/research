# PROTOCOL — Task-Dependent Structural Sufficiency v0

Round ID: `task-dependent-structural-sufficiency-v0` · seed 0 · frozen before any new
model training. Parent track: `structural-sufficiency`. Direct assets:
`structural_knowledge_validity_representation_v1` (SKR-v1),
`structural_knowledge_composition_v0` (SKC-v0),
`structural_representation_sufficiency_reconstruction_v0` (SRSR-v0),
`understandable_structural_knowledge_v0` (USK-v0), `structural_function_learning_v0` (SFL-v0).

## 0. Question and bounds

Same dataset (ogbg-mollipo), fixed split, fixed frozen 1527-column CHECK structure
vocabulary, three model families (ADD, MLP, GINE) and three supervision resolutions
(CONT, Q4, Q2). The round asks whether the *relative* ability of additive structural
computation and of raw attributed graph computation depends on the resolution of the
supervision target. It is not a HIV-vs-Lipo comparison and does not identify chemical
causality.

Hard bounds carried from the brief:

* only ogbg-mollipo, seed 0; no new dataset, no new vocabulary, no new context/relation
  module, no architecture search, no hyper-parameter search;
* at most 9 formal training trajectories (3 families × 3 supervision targets);
* D_fit only for all formal fitting; official Valid only for checkpoint selection;
  D_check is `INTERNAL_CHECK` (already inspected in earlier rounds); Test is
  `EXPOSED_DEVELOPMENT_TEST` and is never used for any decision;
* no new HIV/ZINC training;
* stop rules in §11 of the brief are adopted verbatim: null or inverted trends are
  results, not reasons to add thresholds, classes, losses or scans.

## 1. Execution regime (deviation recorded before training)

The planned remote hosts were unreachable at round start: `rr doctor res` and
`rr doctor res-2` both failed on SSH; the jump host `pve-old.yulinsec.cn` does not
resolve and direct `121.48.165.123:6003` times out. No remote job was launched. All
new work therefore runs on the local CPU host (16 cores, `torch 2.5.1+cu124` with
`cuda.is_available()=False`), with `torch.set_num_threads(8)`. This is one internal
execution regime for all nine arms. Historical GPU checkpoints are used only as frozen
references; cross-regime comparisons are labelled as such. The regime deviation is
recorded in `analysis/provenance.json` and `REPORT.md`; it does not change the model
definitions, the data, the selection rule or the estimands.

Wall-clock budget: target 2–3 h, hard 3 h from round start. No new formal training is
started after T0+150 min. At most 9 formal trajectories.

## 2. Data and partitions (verified in Phase 0)

* ogbg-mollipo official split 3360/420/420, labels are the original logD values from
  OGB `graph-label.csv.gz` (no re-standardisation in stored predictions).
* Fixed USK internal split: D_fit = 2659, D_check = 701, disjoint, union = official
  Train (`internal_splits.npz`, sha256 frozen in `configs/frozen.json`).
* CHECK structures: 411 COARSE + 1116 FULL = 1527 structure columns from
  `lipo_design_cf_fitvocab_v1.npz`; plus two size terms = 1529 input columns.
  Identity, counts, NORM scaling and support are reconstructed from the frozen design
  and checked. The vocabulary is D_fit-only; support is recomputed on D_fit.
* No use of D_check/Valid/Test to discover vocabulary, fit input standardisation or
  update parameters. Input mean/std, knots and target transforms use D_fit only.
* Historical scaffold overlap warning (Train∩Valid 9, Train∩Test 3) is retained and
  reported from the frozen split.

## 3. Phase 0 — asset verification

Write `analysis/verification.json` with explicit gates:

1. raw graph counts, 9 atom fields, 3 bond fields, physical bond identity;
2. labels equal OGB raw logD, and equal the frozen cached label vector;
3. official split row ID alignment with USK `split_v1.json`, and D_fit/D_check
   disjointness/union;
4. CHECK vocabulary support on D_fit, column counts 411/1116, 1529 design columns,
   integer-count recovery from `value*sqrt(N)`, NORM design equality with the USK
   design used by the frozen checkpoints;
5. frozen checkpoint parameters re-counted from the actual files;
6. historical ADD/MLP/XGB/GINE fit rows, recipes, selection rule, prediction scope;
7. recomputation of the historical frozen metrics quoted in the brief.

A failed gate stops the dependent analysis and is reported, not silently repaired.

## 4. Phase A — frozen-prediction resolution audit (no new training)

### A1. Frozen thresholds

From D_fit raw labels only, using `numpy.quantile` linear interpolation:
q25 = 1.435, q50 = 2.38, q75 = 3.1. Tie handling: Q2 is `y <= q50` vs `y > q50`;
Q4 uses `y <= q25`, `q25 < y <= q50`, `q50 < y <= q75`, `y > q75`. Molecules with a
label exactly on a boundary are not split by row ID; actual bin sizes are reported.
The 5 D_fit molecules exactly at q50 and 43 exactly at q75 are therefore assigned to
the lower interval. D_fit target representatives are fixed at the interval means
(Q2: 1.2277986476333582 / 3.1598192771084337; Q4: 0.5191428571428571 /
1.9353903903903904 / 2.7522122571001497 / 3.5736115326251894). Exact values are
written to `configs/frozen.json`.

### A2. Frozen models, multi-scale evaluation

Two scopes are never mixed:

* **MAIN**: ADD-NORM, MLP-NORM, L-GINE (all fitted on official Train), optional L-XGB
  reference. Evaluation primary = official Valid; Test terminal only. D_check metrics
  are marked `IN_SAMPLE_FIT` and are not held-out evidence.
* **CHECK**: ADD-NORM, MLP-NORM, XGB-NORM (fitted on D_fit only). Primary = D_check;
  official Valid as same-direction support but `VALID_SELECTED`. No D_fit-only GINE
  asset exists (confirmed in Phase 0), so CHECK has no GINE row.

Metrics on the same molecule set:

* coarse: ROC-AUC of frozen regression prediction for `y > q25`, `y > q50`,
  `y > q75`; macro AUC; AP; positive support;
* global ordering: Spearman, Kendall tau-b, pairwise concordance (ties 0.5);
* quantitative: RMSE, MAE, mean signed error, prediction/label standard deviations,
  Q4-bin bias/RMSE/residual variance.

### A3. Pair resolution curves

All unordered molecule pairs within D_check and within official Valid; δ = |yi − yj|;
frozen groups δ=0, (0,0.25], (0.25,0.5], (0.5,1], (1,2], (2,∞). Report pair and
molecule support, direction accuracy (prediction ties score 0.5; δ=0 excluded),
MAE/RMSE of `Δpred − Δy`, and `Σ|Δpred| / Σ|Δy|`. Also fixed categories: cross-Q2,
same-Q2/different-Q4, same-Q4. ADD→MLP and MLP→GINE gaps use the same pairs.

Uncertainty: 1000 paired scaffold-cluster bootstrap draws (seed 0); a draw resamples
Murcko-scaffold clusters with replacement and re-weights *ordered* molecule pairs by
the product of cluster multiplicities, excluding self-pairs. This keeps all arms on
the same draw and does not treat shared-molecule pairs as independent. Effective
scaffold counts are reported; small groups are flagged `LOW_SUPPORT`. A single-seed
bootstrap describes evaluation-set uncertainty only, not training randomness.

### A4. Structurally local differences

* Reuse the fixed SKR-v1 MMP pairs without expansion or pair supervision. For CHECK
  models use the 365 D_check MMP pairs (both endpoints held out from D_fit); for MAIN
  models use only the 10 official-Valid MMP pairs (held out from official Train); the
  31 Test pairs are reported terminally if needed. Small support is reported as
  `LOCAL_RESOLUTION_SUPPORT_LIMITED`.
* Add a fixed count-space near-neighbour set: same atom count, different molecule,
  L2 distance between the 1527 NORM structure coordinates, no label/model-error
  selection; deterministic greedy selection in ascending `(distance, stable row hash)`
  order with no reused molecule. Built separately inside D_check (CHECK held-out) and
  official Valid (MAIN held-out). Distance distribution and pair/molecule support are
  reported. This is a count-representation neighbourhood, not a chemical claim.

## 5. Phase B — supervision-resolution intervention

### B1. Targets

Using the frozen A1 thresholds and D_fit labels only:

* CONT: `T(y) = y`;
* Q2: `T(y) = μ_bin(y)^(2)` (two D_fit interval means);
* Q4: `T(y) = μ_bin(y)^(4)` (four D_fit interval means).

Each target is standardised with its own D_fit-only mean/std before the MSE loss.
All arms use one scalar output and MSE. Q2 is the squared-loss form of a two-level
target, not a calibrated probability classifier; no BCE/softmax/ordinal head is trained.

### B2. Matrix

ADD/MLP/GINE × Q2/Q4/CONT = 9 arms. Priority if the budget fails: Q2 and CONT for all
three families first, then Q4. No arm may be compared across a different target than
the one it was trained on without being labelled as such.

### B3. Models (frozen factories)

* ADD: `f(x)=b+Σ_s f_s(x_s)`, `f_s(x)=a_s x+Σ_k v_sk(ReLU(x−t_sk)−ReLU(−t_sk))`,
  4 learnable knots, historical initialisation, contribution dropout 0.1, no joint
  term, no weight decay on knots, size terms included as two independent functions.
* MLP: `1529 → 128 → ReLU → Dropout 0.1 → 128 → ReLU → Dropout 0.1 → 1`.
* GINE: USK `GINE` factory: raw 9 atom / 3 bond categorical embeddings, hidden 128,
  5 GINEConv layers with the historical residual/BatchNorm/dropout block,
  `global_mean_pool`, 128→64→1 readout. No descriptors, counts, pretraining,
  positional encoding or attention.

All three families use the same frozen 1529-column NORM input for ADD/MLP. GINE reads
the original attributed graph (physical bonds used in both directions, as in USK).
The only active change within a family is `T(y)`.

### B4. Recipe

seed 0, batch 128, 240 epochs, AdamW lr 1e-3, weight decay 1e-4, grad clip 5,
dropout 0.1, no scheduler, no early stopping. ADD knots have weight decay 0.
The historical L-GINE used 200 epochs; this round uses 240 for all families so the
three supervision targets share one recipe. This deviation from the historical GINE
horizon is recorded; no historical GINE number is used as a matched baseline.
Within each family: identical initial weights, batch order, step count and RNG recipe.

If the GINE factory is incompatible with the current environment, only an equivalent
interface repair is allowed and is recorded. No architecture substitution for poor
baseline performance.

### B5. Checkpoints and per-epoch records

Every epoch: predictions for all 4200 molecules (sliced to D_fit, D_check, official
Train/Valid/Test); native-target RMSE/MAE, raw-logD RMSE/MAE, q50 AUC, training loss.
Model selection: minimum official-Valid RMSE **on the arm's own target**, ties to the
earlier epoch. D_check and Test never select. Both best-selected and fixed-240-epoch
final checkpoints/predictions are stored, so checkpoint-selection confounding can be
checked. Parameter count, init hash, fit-row hash, recipe, curve, wall clock and
device/regime are stored per arm.

## 6. Phase C — unified evaluation

* Constant baseline per target r: D_fit mean of `T_r`.
  `MSE_skill_r(m) = 1 − MSE_r(m)/MSE_r(constant)` on the same molecules.
* `Gap_compute(r) = Skill_r(MLP) − Skill_r(ADD)`;
  `Gap_graph(r) = Skill_r(GINE) − Skill_r(MLP)`;
  `Interaction_compute = Gap_compute(CONT) − Gap_compute(Q2)`;
  `Interaction_graph = Gap_graph(CONT) − Gap_graph(Q2)`; Q4 is a trend check.
  Raw MSE/RMSE and constant-baseline errors are always reported alongside.
* Nine-arm common evaluation on raw logD: q50 AUC, q25/q50/q75 macro AUC, Spearman,
  three Q2/Q4 direction categories, and the fixed δ curves of A3.
* Continuous RMSE of Q2/Q4 arms is reported but not used alone to claim a structurally
  worse model; native-target and cross-target results are kept separate.
* 1000 paired scaffold-cluster bootstrap draws (seed 0) recompute every metric and
  every gap on the same draw; report 95% percentile intervals and effective scaffolds.
  D_check is the primary analysis set; official Valid is same-direction support but
  was used for checkpoint selection. Non-significance is not equivalence.
* Diagnostics: D_fit vs D_check native loss, train/held-out gap, best vs final,
  prediction amplitude and output distribution. Capacity/knot/regularisation matching
  experiments are out of scope.

## 7. Phase D — six real structural cases

Selection is frozen from structure and labels only, before new model errors are
inspected: 2 count-neighbour pairs with small |Δy|, 2 count-neighbour pairs with large
|Δy|, 2 real D_check MMP pairs, with stable row-hash tie-breaks. Each case shows
SMILES/structure, common core or maximum common substructure (descriptive only),
changed local structure, changed structure counts, true ΔlogD, CONT prediction
differences for ADD/MLP/GINE, Q2/Q4 ordering and interval predictions. For the CONT ADD
arm the exact per-structure contribution decomposition and closure error are shown.
Contributions are arithmetic, not chemical causal effects. No new interpreter is
trained.

## 8. Deliverables

`PROTOCOL.md`, `configs/frozen.json`, `REPORT.md`, `NEXT_DIRECTION.md`;
`analysis/verification.json`, `target_quantisation.json`,
`frozen_prediction_resolution.csv`, `frozen_prediction_pair_resolution.csv`,
`main_metrics.csv`, `common_metrics.csv`, `precision_interactions.json`,
`local_resolution.json`, `structural_cases.md`, `provenance.json`;
per-arm `runs/<arm>/` checkpoints, curves and original-unit predictions; at most four
figures. Git commit with reproduction commands. A single primary next direction plus
at most one alternative; no new complex architecture is proposed.

## 9. Stop rules

No additional label thresholds, eight-level classes, BCE, relational modules or
hyper-parameter scans are added after seeing results. If Q2/Q4/CONT gaps are flat, if
GINE's advantage is resolution-invariant, if Q2 is harder, or if ADD remains
competitive at fine resolution, these are retained as results. A failed baseline makes
the corresponding proposition undecidable; architecture substitution is not allowed.

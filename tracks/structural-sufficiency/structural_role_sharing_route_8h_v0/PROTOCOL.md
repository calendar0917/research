# PROTOCOL — structural_role_sharing_route_8h_v0

Status: frozen before any formal training.  Round directory:
`tracks/structural-sufficiency/structural_role_sharing_route_8h_v0/`.
Research context baseline commit: `1a55b0d7`.

## 0. Research questions (from the task brief)

Q1 free-parameter / recipe / label bottleneck; Q2 whether structural-attribute
generated role weights beat independent weights, plain regularisation and
random sharing; Q3 low-support / unseen-structure / low-label generalisation;
Q4 whether the 501-type / 1018-role frequency truncation loses useful
computation; Q5 value of local nonlinear composition, local response dimension
and graph-level organisation; Q6 learned supervision beyond graph-level MSE
(gated); Q7 residual-driven structure discovery (gated); Q8 best achievable
explicit-structure performance and where any gain comes from.

## 1. Data and splits

* `ogbg-mollipo` isolated Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`,
  sha256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`
  (Train 3,360 / Valid 420).  **Official Test is never read, constructed or
  scored.**
* D0 = frozen `acra_relation_generalization_pilot_v1` split, identity
  `60ac13c04fb0dab484fc8e7cc28f2a85450794ed3ebeeb0a87d1b41c3532559e`
  (2,856 Fit / 504 Dev).
* D1 = frozen `structural_path_composition_route_v1` split, identity
  `c94e2d4bd92e51ab91119923d61e955f5a2f686fc1751883e858fce88dab6bee`
  (2,856 Fit / 504 Dev).
* Final full-Train assets are rebuilt from all 3,360 official Train rows; the
  Official Valid split is evaluated exactly once after every candidate is
  locked (`analysis/final_queue_lock.json`).

Every dictionary, role vocabulary, descriptor vocabulary, SVD basis, column
scale, support statistic and target scaler is Fit-only per split.  The Dev
rows are only encoded/evaluated.  Official Valid labels are never used for
checkpoint, hyper-parameter or model selection.

## 2. Structural assets

CORE (strict SRR-v0 rule): Fit-only 1–5 node connected induced subgraphs, exact
attribute isomorphism, root role = automorphism orbit, strict internal radius
≤2, all singletons, non-singleton Fit molecule DF ≥10, at most 128 per size,
DF-descending then canonical-key ascending.

ALL-SEEN: the same enumeration and role rule with **no** DF floor and **no**
per-size cap.  Both are built from one discovery pass per split, so a shared
type has identical structure in both.  Rebuilding on all 3,360 Train rows must
reproduce the historical identity (501 types / 1018 roles, content hash
`82fc1fa74ace…`, role hash `e75ea37a…`); this is an identity anchor, not a new
result.

Observed Fit-only sizes: D0 499/1013, D1 499/1016, full Train 501/1018.
ALL-SEEN: D0 17,474 types / 29,828 roles, D1 17,205 / 29,420, full Train
18,240 / 31,108.

Every role carries: exact structure key, rooted topology, raw node/bond
attributes, root orbit, real instance mapping, Fit occurrence count, Fit
molecule DF and (from the split file) Fit scaffold DF.

## 3. Arms

Common per-atom computation `U_v = log1p(X_v)` (or the arm's own transform),

```
h_v = SiLU(LN(U_v W + b))      z_v = W2 Dropout(h_v) + b2
S = sum_v z_v,  M = mean_v z_v,  V = mean_v z_v^2,  T = [N, log(1+N)]
yhat = phi([S, M, V, T])       phi: (3K+2) -> 192 -> SiLU -> Dropout(0.1) -> 1
```

`phi` is the SRR/NLRE compact SN-V predictor construction.  `W` is P×64 unless
stated.  `K = 4` unless stated.

### Stage A — clean baselines

| arm | local encoder |
|---|---|
| `LINEAR` | `X -> 4` linear, no LN/dropout |
| `COUNT` | full standardised graph-level role bag + `[N, log(1+N)]` → 192 → SiLU → Dropout(0.1) → 1 (SRR DICT-COUNT) |
| `FREE-LOG` | `log1p(X) -> 64 -> LN -> SiLU -> Dropout(0.2) -> 4` |
| `FREE-RMS128` | `X / Fit column RMS -> 128 -> SiLU -> 4`, no LN/dropout |
| `FREE-LOG-RIDGE0.01` | FREE-LOG + `λ P mean(W1²)`, λ=0.01 |
| `FREE-LOG-RIDGE0.1` | FREE-LOG + `λ P mean(W1²)`, λ=0.1 |

### Stage B — real structural attribute generation (core)

Six fixed descriptor blocks per role: rooted unlabelled topology identity; root
raw category; node attribute counts by root distance 0/1/2; bond attribute
counts by endpoint distance bucket × bond class; joint (atom class, atom class,
bond class) counts; topology-canonical slot node/bond features averaged over
root-preserving automorphisms.  Each non-zero block row is L2-normalised, blocks
are concatenated with equal weight, a deterministic SVD keeps
`min(numerical rank, 128)` components (`q`), and the basis rows are scaled to
mean squared row norm 1.

* `SHARE-LIN-REAL`: `W = D B`, `B` trainable (q×64).
* `SHARE-LIN-NULL`: `D` rows permuted within (size × Fit DF quartile) strata,
  fixed seed 1703; the singular spectrum, parameter count and row-norm
  distribution are unchanged.  The fraction of changed roles and the descriptor
  displacement are recorded; a weak null is reported as `WEAK_NULL`.
* `SHARE-LIN-XPCA`: `D` replaced by the top-q right singular subspace of the Fit
  graph-level role-count matrix, row-scaled identically.
* `SLOT-REAL` / `SLOT-NULL`: generator
  `Linear(slot features, 64) -> SiLU -> Linear(64, 64)` applied to every
  root-preserving variant and averaged; only the question "real vs matched
  null" differs.  Generated `W` is calibrated once so its RMS equals the
  independent `nn.Linear(P,64)` init RMS; the calibration factor and the
  post-init activation RMS are recorded.
* `HYBRID-REAL/NULL` (gated): `W = gθ(role) + δ`, `δ` zero-initialised,
  `L_res = 0.1 P mean(a_p δ_p²)` with
  `a_p = clip(sqrt((median DF+1)/(DF_p+1)), 0.25, 4)`.  Gate: a stage-B REAL arm
  improves on FREE by ≥0.015 RMSE or is within 0.020 while clearly helping
  low-support molecules.

### Stage C — coverage and computation organisation

* C1: `CORE` vs `ALL-SEEN` with the same generator (`SHARE-LIN-REAL` or the
  stage-B winner), same recipe and the same per-size column scale computed from
  ALL-Fit.  ALL-SEEN executes the shared generator on all roles, i.e. no dense
  P-wide input layer.  `ALL-OPEN` is a frozen-checkpoint encoding extension
  diagnostic only.
* C2: `LOCAL-V` (SN-V), `LOCAL-S` (V≡0), `EARLY-S` (mean preactivation → LN →
  SiLU → W2, S=N z, V=0) on the best real-sharing or FREE-LOG mother.
  `PERM-V` only if `LOCAL-V` beats `EARLY-S` by ≥0.02.
* C3 (`K32`) only if a clear gap to R2 remains or C2 shows local-response value.

### Stage D — label efficiency (gated on a stage-B / regularisation signal)

Nested scaffold-group subsets of D0 Fit at 25 % / 50 % / 100 % (scaffold order
from seed 1703), full Fit structure dictionary unchanged, target scaler from the
labelled subset only.  `FREE`, best REAL, matching NULL; RIDGE if it was
stronger.  Equal update budget per labelled example (same epochs).

## 4. Training recipe (unchanged from NLRE)

360 epochs max, batch 128, AdamW, peak lr 1e-3 → min 1e-5 cosine, 5 warmup
epochs, wd 1e-5, clip 5, Fit target standardisation, seed-0 batch order, FP32.
D0/D1 checkpoint selection on Dev RMSE, minimum 80 epochs, patience 50, same
rule for every arm.  Final full-Train runs use the D0-selected epoch count with
no early stopping and no Valid read.

## 5. Evaluation

Primary metric raw-target RMSE.  Secondary: MAE, Fit RMSE, generalisation gap,
best epoch, last-20, parameters, cost.  Paired molecule bootstrap and
scaffold-cluster bootstrap, 2,000 resamples, seed 1703, shared resampling
indices within a split.  Single-seed CIs reflect evaluation noise only.

## 6. Gates, labels and stop rules

Stage B positive screen (`STRUCTURAL_SHARING_SCREEN_POSITIVE`) requires
REAL − FREE ≥ 0.02, REAL − NULL ≥ 0.015, REAL not worse than the best
RIDGE/XPCA, and at least one positive paired bootstrap.  Uniform REAL/NULL/XPCA
gains with no REAL edge → `GENERIC_REGULARIZATION_SIGNAL`.  Capacity/bias loss
→ `SHARING_CAPACITY_OR_BIAS_LIMITED`.

Coverage signal: ALL-SEEN − CORE ≥ 0.02 with the same generator and scale.
Composition signal: `LOCAL-S` > `EARLY-S` or `LOCAL-V` > `LOCAL-S` with matched
controls.  Label-efficiency signal: REAL advantage over FREE and NULL grows as
labels shrink and agrees with the support analysis.

D1 runs only after D0 is locked and only the strongest model, its base/FREE
control, the strongest real-sharing + NULL pair and one further key mechanism
pair.  D1 dictionaries and scales are rebuilt independently; no parameter is
re-searched.

Stop rules: no new branch after T0+6.5 h; no new training after T0+7.2 h; if
budget is tight, matched controls are kept and candidates dropped.

## 7. Compute budget

Two A100-40GB on `res` via `rr` only.  Target ≤12 A100·h, hard cap 14 A100·h.
Measured NLRE cost was 0.035 A100·h per 360-epoch arm, so the full planned
queue is well inside the cap; the binding constraint is wall-clock.  Setup and
steady-state epoch timing are measured before the formal batches; cold start is
charged once per process, not per epoch.

## 8. Deliverables

`code/`, `tests/`, `analysis/` (checks, P0 audits, comparisons, budget ledger),
`results/<split>/<mode>/<arm>_s<seed>/` (run.json, curve.csv, checkpoints,
predictions), `figures/`, `REPORT.md`.  Historical rounds stay read-only.

# LSCF-v0 — Local Structural Compositional Function Learning

Round: `local-structural-compositional-function-learning-v0`
Track: `structural-sufficiency` · dataset `ogbg-mollipo` · seed 0
Revision base: `5bc1ffed`

This is a small, pre-registered feasibility round. It asks whether the real basic
structures discovered in SPBA/SRS/SCGL/GWIC can become **shared local computation
objects**: encoded once, reused in different local compositions, and aggregated
locally before any graph-level pooling. GINE/R2 are diagnostic references only.

## 1. Hard data contract

| set | rows | role |
|---|---:|---|
| D_fit | 2659 | only fitting set; target mean/std |
| D_check | 701 | primary research evaluation |
| Official Train | 3360 | per-epoch monitoring (contains D_check) |
| Official Valid | 420 | checkpoint selection only |
| Official Test | 420 | **never read, predicted or scored** |

All new models use D_fit only. Row-level predictions are produced for official
Train ∪ Valid (3780 rows). The only allowed label container is SPBA-v0
`labels_allowed.npz` (test rows physically dropped). Every metric function refuses
a test row. D_check and Valid are reused development splits, not blind tests.

## 2. Frozen assets (read-only, never rediscovered)

* USK-v0 D_fit vocabulary: 411 COARSE + 1116 FULL, 2 size features, 1527 counts.
* Real size-3/4 occurrences come from the frozen attributed connected-induced
  enumeration (`msds_enum`) and the frozen FULL vocabulary (795 size-3/4 types).
* Internal split + fixed 3-fold scaffold partitions; frozen Bemis–Murcko scaffolds.
* SPBA-v0 `P-GINE2` / `P-R2` best checkpoints and row-level predictions.
* 1529-column design / NORM definition; SPBA recursive computation keys.

## 3. Unified training protocol (all new end-to-end models)

AdamW, peak lr 3e-4, min lr 1e-5, weight decay 1e-4, batch 64 molecules,
5 warmup epochs then cosine, 240 epochs, grad clip 5, dropout 0.1, seed 0,
D_fit-only target mean/std, one shared D_fit batch order (`default_rng(seed+101)`),
per-epoch evaluation of fit/check/train/valid, best Official-Valid checkpoint
kept alongside the final checkpoint. No per-arm early stopping.

Reader protocol (frozen h_v diagnostics): AdamW lr 1e-3, wd 1e-4, batch 128,
120 epochs, no scheduler, clip 5, Valid selection.

No hyperparameter search, no multi-seed matrix, no new vocabulary, no attention,
no message passing inside the Phase-C model, no teacher distillation.

## 4. Arms

### Phase A — GINE local scalar diagnostic
* export frozen `h_v ∈ R^128` (second residual update), verify the original
  prediction replay;
* A-LINEAR ridge on `mean_v h_v` (df grid 10/30/60/100, D_fit folds);
* A-POST `p=b+f(mean h)`, A-LOCAL `p=b+mean f(h)`, identical `f` and init;
* A-GINE2-POST / A-GINE2-LOCAL: same two-layer encoder init as P-GINE2, only the
  readout replaced; strict within-round pair, non-strict vs historical P-GINE2.

### Phase B — non-message-passing local function
* frozen P-R2 `h_v ∈ R^96`, B-POST / B-LOCAL readers;
* B-R2-POST / B-R2-LOCAL end-to-end pair with the GWIC SENTENCE_BASE encoder;
  both drop the historical h_sum/h_std, raw atom/bond and graph-scalar bypasses.

### Phase C — real basic-structure composition (core)
Inventory: every real atom (size1), every real bond (size2), every real occurrence
of a frozen FULL size-3/4 type. No COARSE duplicates, no cycle-5/6 objects
(pre-declared scope restriction).

Roots: `R(o) = {v : max_u dist_o(v,u) ≤ 2}`, `w(o,v)=1/|R(o)|`.
Descriptor: root in slot 0, other nodes in lexicographically minimal certificate
order; 4 node-present slots, 9 atom one-hots, 6 edge-present pairs, 3 bond
one-hots; deterministic content, no type embedding, no atom/scaffold ID.

Shared encoder `E`: `Linear(784,64) → ReLU → Linear(64,32)` (no dropout inside E).
Local composition: for order k, `a_vk = Σ w e`, `m_vk = Σ w`;
`z_v = concat_k[a_vk,m_vk] ∈ R^132`.
Shared scalar function `f`: `Linear(132,64) → ReLU → Dropout(0.1) → Linear(64,1,bias=False)`.
`p = b + mean_v f(z_v)` (LOCAL) or `p = b + f(mean_v z_v)` (EARLY).

Arms: **C1 MOTIF-LOCAL**, **C2 MOTIF-EARLY** (same inventory/encoder/weights/init;
the independent bag-based calculation must reproduce the EARLY pooled input),
**C3 PRIMITIVE-LOCAL** (size-3/4 blocks fixed to 0; otherwise identical).

### Phase E — fair shallow-vocabulary control
FULL+COARSE frozen counts vs SPBA recursive L0–L2 keys, both `n/sqrt(N)`, same
allowed rows, D_fit-only vocabulary support, fit centring, trace normalisation,
scaffold folds, df grid {100,300,600,1000}, equal-weight L0–L2 kernels; with and
without the same two standardised size features mixed at `K=0.5 K_struct+0.5 K_size`.

### Phase D/E ensemble — conditional, low priority
K=4 local response only if scalar local composition shows a positive mechanism
signal. Ensemble comparison only with remaining time; never fitted on D_check.

## 5. Engineering gates (must pass before Phase-C training)

Occurrence traceability to physical nodes/bonds; same-type rooted descriptor
consistency; atom-relabelling invariance (≥100 molecules); root canonicalisation
vs an independent brute-force permutation reference; weight conservation
(`Σ_roots w = 1`); local sums vs an independent dense loop; EARLY vs independent
bag calculation; exact LOCAL prediction decomposition; identical initialisation
of C1/C2/C3; no GINE/R2 input in the C model. All gates record actual errors.

## 6. Decision rules (fixed before seeing results)

* Gate-MOTIF: C1 vs C3 D_check gain ≥ 0.02 with Valid not reversing.
* Gate-COMPOSITION: C1 vs C2 D_check gain ≥ 0.02 with Valid same direction.
* Gate-PERFORMANCE: C1 near COUNT / B-R2-LOCAL / P-GINE2.
* Layer I: `LOCAL_SCALAR_EXPRESSIBILITY_SIGNAL` if A-LOCAL or A-GINE2-LOCAL is
  within 0.03 RMSE of P-GINE2 on D_check with Valid not clearly worse;
  `GLOBAL_NONLINEAR_COMBINATION_NEEDED` if POST clearly beats LOCAL.
* Layer II: `NON_MP_LOCAL_FUNCTION_SUPPORTED` / `NON_MP_ENCODER_LIMITED` /
  `NON_MP_RESULT_INCONCLUSIVE`.
* Layer III: A `DISCOVERED_STRUCTURE_COMPOSITION_PROMISING`;
  B `STRUCTURE_CONTENT_SIGNAL_ONLY`; C `LOCAL_COMPOSITION_MECHANISM_ONLY`;
  D `REFERENCE_COMPUTATION_SUPPORTED_STRUCTURE_BRIDGE_FAILED`;
  E `SCALAR_LOCAL_FORM_UNSUPPORTED`.

Statistics: 1000 paired scaffold-cluster bootstrap draws, gain =
RMSE_baseline − RMSE_candidate (positive = candidate better), separately for
Check and Valid. Single seed; CI reflects evaluation-sample uncertainty only.
Thresholds are resource-decision aids, not confirmatory tests.

## 7. Deliverables

`PROTOCOL.md`, `REPORT.md`, `NEXT_DIRECTION.md`, `configs/frozen.json`,
`run_manifest.json`, `code/`, plus `analysis/verification.json`,
`main_metrics.csv`, `paired_contrasts.json`, `structure_inventory.json`,
`local_signature_support.json`, `function_trace_audit.json`,
`recursive_key_control.csv`, `branch_decisions.json`, `structural_cases.md`,
at most four figures, and the actual error values of every gate.

# PROTOCOL — local_structure_computation_scope_diagnostic_v0

Frozen before any formal training of this round. The code, this protocol and
`configs/experiment.yaml` are committed together before the first formal unit
starts. The research plan fixed the questions, arms, gates, inputs, recipe,
checks, analysis and budget; this round implements, checks, runs and reports
them. No design choice below is changed after seeing a result.

## 0. Questions

* **H1** — are the E4-CLEAN strong performance and the RAW4 loss repeatable on a
  second training seed?
* **H2** — is the raw radius-2 attributed structure already sufficient, with the
  inherited derived descriptors acting mainly as easier-to-learn local
  computation?
* **H3** — is the raw radius-2 structure range insufficient, so that a larger
  real structural scope is needed?
* **H4** — do strong end-to-end models need learned pooling Q, or does a simple
  second moment V suffice?

The round only diagnoses these questions and gives a fair GNN reference for a
future independent explicit-structure method.

## 1. Data and isolation

* Dataset `ogbg-mollipo`, physically isolated cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46…`). Official Train 3360, Official Valid 420; 90,514 /
  11,467 real root atoms.
* **Official Test is never constructed, read or evaluated.** Every record has
  `test_accessed=false`.
* Target standardisation uses the inherited Train-only scaler; no Valid
  statistic is refitted.
* Historical checkpoints, root-state caches and experiment records are read-only
  and are replayed, never retrained.

## 2. Common model

Every formal arm uses the original GX-EGO2 encoder: complete induced radius-r
ego of every real atom, all real physical bonds inside the ball, five inherited
GINE layers, width 128, original residual / SiLU / root-only BatchNorm /
physical-atom-shared dropout 0.10, one root state per real atom, no messages
between egos.

Local output and readout:

```
h_v = f_theta(S_v) in R^128
z_v = W h_v,  W in R^{4x128}, no bias
tilde z_v = [z_v, 0, ..., 0] in R^128
S = sum_v z_v,  M = mean_v z_v,  V = mean_v z_v^2,
Q = sum_v SiLU(W_q z_v + b_q),  T = [N, log(1+N)]
```

The 556-dimensional predictor input and all parameter shapes are inherited.
Every arm disables the 42-dimensional reader Global block: disabled blocks are
exact zero before the predictor. `SN-D` keeps S, M, V, Q, T; `SN-V` keeps S, M,
V, T and disables Q completely. `SN-V` introduces no replacement nonlinear
pooling, attention, max/min or other operator.

## 3. Arms and inputs

| Arm | Local input | Radius | Reader |
|---|---|---:|---|
| CLEAN-s1 | inherited 60+13 | 2 | SN-D |
| RAW-s1 | raw whitelist 28+5 | 2 | SN-D |
| CLEAN-V-s1 | inherited 60+13 | 2 | SN-V |
| LOCAL-s1 | raw labels + ego-local derived descriptors | 2 | SN-D |
| INHERITED-NS-s1 | inherited 60+13 minus stereo | 2 | SN-D |
| RAW-R3-s1 | raw whitelist 28+5 | 3 | SN-D |

RAW keeps only `atom_type` (16), `formal_charge` (6), `n_hydrogens` (6) and
`bond_class` (5) in the original slots; every other node/bond column is exact
zero after the inherited scalar standardisation. No derived statistic is
recomputed for RAW.

INHERITED-NS is exactly the CLEAN input except that all five stereo bond columns
are exact zero; everything else, including the complete-molecule derived
descriptors, is inherited.

LOCAL recomputes, for every root ego and inside that ego only, the original
lipo_v1 definitions of:

* atom feature fields: `degree`, `in_ring`, `min_ring_size`,
  `ring_bond_count_over_4`, `ring_bond_fraction`,
  `incident_bond_class_fraction`, `is_terminal`, `is_fused_or_spiro`;
* the nine atom scalars: `log1p_n_d2`, `log1p_n_paths2`, `closure_ratio`,
  `log1p_degree`, `in_ring`, `min_ring_size_over_8`,
  `ring_bond_count_over_4`, `is_terminal`, `is_fused_or_spiro`;
* bond fields: `is_ring`, `exactly_one_endpoint_in_ring`,
  `both_endpoints_in_ring`.

The calls are the original `adapters.lipo_atom_features`,
`adapters.lipo_bond_features`, `lcrc_data._atom_scalars` and
`molecular_graph.analyse_graph` on the induced subgraph. Raw label tables
(atom class, charge, hydrogen count, bond class, stereo) are shared; no
molecule-level derived array is read for a descriptor value. Stereo is disabled
in LOCAL. The inherited Train-only scalar mean/scale is used unchanged.

## 4. Training

Seed **1** for the untrained encoder, reader, projection stream, batch order and
dropout. All arms share bit-identical initial states. The projection is rows
`[:4]` of the previous round's deterministic orthonormal matrix (seed
20261202). Recipe inherited verbatim: 360 epochs, batch 128, eval batch 256,
full Train/Valid evaluation every epoch, AdamW peak 1e-3 / min 1e-5 / weight
decay 1e-5, betas (0.9, 0.999), eps 1e-8, 5-epoch linear warmup then per-step
cosine, gradient clipping 5.0, standardised-target MSE, dropout 0.10, no early
stopping, best and final checkpoints, aligned per-graph predictions. Nothing is
shortened or tuned on Valid.

## 5. Gates and order

1. **Stage A (unconditional):** `CLEAN-s1`, then/with `RAW-s1`.
2. If CLEAN-s1 Final ≤ 0.6257809881 and Last20 ≤ 0.6233203543:
   `STRONG_CLEAN_REPLICATED`; otherwise `STRONG_CLEAN_NOT_REPLICATED` and all
   formal training stops (no extra seed, no Stage B/C).
3. `CLEAN-V-s1` only if CLEAN is strong.
4. `LOCAL-s1` only if CLEAN is strong **and** RAW−CLEAN ≥ 0.030 on both Final
   and Last20 (`RAW_GAP_REPLICATED`). Otherwise Stage B2 and Stage C are skipped.
5. Stage C (`INHERITED-NS-s1`, `RAW-R3-s1`) only if LOCAL is more than 0.020
   worse than CLEAN on Final or Last20 (`RESIDUAL_GAP_REMAINS`). If LOCAL is
   within 0.020 on both (`LOCAL_COMPUTATION_WITHIN_MARGIN`), Stage C is skipped.
6. At most six formal units. No additional arm, seed, radius, feature group or
   readout is run.

Practical-margin flags always use point estimates of both Final and Last20; the
paired bootstrap is reported next to them and never replaces the fixed gate.

## 6. Checks

Before training: data identity, no Test, seed-1 batch order; bit-identical
seed-1 encoder/reader/projection states across arms; radius-2 and radius-3
geometry/root/edge mapping; K=4 with no 128-dimensional bypass; actual input
masks; Global and Q disabled execution paths; finite gradients; root-only BN and
shared dropout; eval batch independence; historical GX-EGO2 / E4-CLEAN / RAW4
replay; LOCAL correctness (full-molecule definition recovery, outside-ball
invariance, inside-ball sensitivity, atom renumbering, standalone-ego
equivalence, inherited derived-cache perturbation, different descriptors for the
same physical atom in different egos); radius-3 outside-ball invariance and
sizes. After training: final-checkpoint replay and the same input/mask,
Global-free, Q-free, LOCAL and radius-3 invariants on the trained weights.

## 7. Analysis

Primary metrics Final and Last20; Best and Train@final descriptive. Main table,
all eight fixed comparisons, paired per-Official-Valid-row bootstrap (2000
resamples, seed 1703, Final RMSE difference) with 95% CI, seed-0 vs seed-1
CLEAN/RAW/gap table, recovery fractions

```
Delta_raw   = R_RAW - R_CLEAN
Delta_local = R_RAW - R_LOCAL
Delta_resid = R_LOCAL - R_CLEAN
eta         = (R_RAW - R_LOCAL) / (R_RAW - R_CLEAN)
```

only when the denominator is positive and the RAW gate passed; eta is a
descriptive recovery fraction, not an information share, variance explained or
causal decomposition and is not clipped. A no-training structure-coverage
analysis reports ego sizes, ego-vs-complete degree/path/ring field differences
by root/distance stratum, and ring-block coverage; it uses no target.

## 8. Budget and stopping

Target 1.45 A100·h, hard cap 1.80 A100·h including prechecks, checks, failed
starts and formal training; LOCAL/radius-3 CPU preparation target ≤30 min.
Short 2-epoch timing prechecks (weights discarded) precede formal training; GPU
contention is checked before each unit. If the projected cost would exceed the
hard cap, no new unit is started and an in-flight run that would cross it is
stopped and marked `BUDGET_BLOCKED`; partial training is never reported as a
360-epoch result. No data, width, radius, horizon or recipe change is made to fit
the budget.

## 9. Interpretation boundaries

Two seeds only; no estimate of a cross-seed distribution. Bootstrap resamples
Valid rows, not training runs. Valid has been used across diagnostic rounds and
is not an independent final confirmation. A radius-3 gain is not attributable
to rings alone. LOCAL-versus-INHERITED-NS is not a pure causal contribution of
out-of-ball information. K=4 does not prove four is minimal, and the results do
not prove any readout is universally unnecessary. No cross-dataset claim.

# PROTOCOL — end_to_end_local_response_sufficiency_v0

Frozen before any formal training of this round. This file, `configs/experiment.yaml`,
the code and the pre-training check record are committed together before the
first formal unit starts. The research plan fixed the questions, arms, input
whitelist, recipes, checks and interpretation rules; this round only implements,
checks, runs and reports them.

## 0. Questions

Part A (frozen GX-EGO2 root states, K=4):

* **Q1** — is D's predictive gain carried by the second moment V, by the learned
  nonlinear pooling Q, or by both?

Part B (end-to-end original GX-EGO2):

* **Q2** — can a K=4 output bottleneck maintain strong model performance when
  the encoder is trained end to end?
* **Q3** — does deleting the reader's extra 42 whole-graph descriptors cost
  performance in the low-dimensional end-to-end model?
* **Q4** — what do K=4 and K=128 reach on the real attributed radius-2 subgraph
  when the inherited derived descriptors are removed?

Q4 builds a fair GNN reference for future explicit-structure methods; it does
not test an explicit-structure method.

## 1. Data and inherited infrastructure

* Dataset: `ogbg-mollipo`, isolated Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46…`); Official Train 3360 / Valid 420; Train 90,514 and Valid
  11,467 real root atoms. Target standardisation is the inherited Train-only
  scaler (mean 2.1621607144740187, std 1.211539840098397).
* **Official Test is never constructed, read or evaluated** (`SPLITS =
  ("train", "valid")`).
* Read-only reuse: `seb_ego.py`, `seb_models.py`, `seb_data.py`, `seb_train.py`,
  `crc_models.py`, `gord_cache.py`, `gord_models.py`, `gord_train.py`, the
  previous round's `ldr_models.MaskedCommonReader`, the shared root-state cache
  `gx_ego2_output_rank_diagnostic_v0/analysis/cache/gx_ego2_root_states_v1.npz`,
  and the committed checkpoints/metrics of `gx_ego2_output_rank_diagnostic_v0`
  and `low_dimensional_readout_decomposition_v0`. No historical file is modified.
* Encoder for Part A: GX-EGO2-s0 `checkpoint_final.pt` (final epoch 360,
  sha256 `3d6a4d2b…`), `eval()`, `requires_grad=False`, `torch.no_grad()`.

## 2. Part A — two new frozen-representation arms

Local state, unchanged from the previous diagnostic round:

```
h_v = f_GX-EGO2(S_v) in R^128           (frozen, eval)
z_v = W h_v, W in R^{4x128}, no bias    (orthogonal init, seed 20261202)
tilde z_v = [z_v, 0, ..., 0] in R^128
```

Reader: the inherited `crc_models.CommonReader` with its 556-dimensional input
`[S | M | V | Q | G | N | log1p N]`; a fixed boolean mask is applied after the
inherited computation and before the predictor, with `torch.where`, so disabled
blocks are exactly zero.

| Arm | S | M | Size | V | Q | Global |
|---|---|---|---|---|---|---|
| SN (historical) | ✓ | ✓ | ✓ | — | — | — |
| **SN-V (new)** | ✓ | ✓ | ✓ | ✓ | — | — |
| **SN-Q (new)** | ✓ | ✓ | ✓ | — | ✓ | — |
| SN-D (historical) | ✓ | ✓ | ✓ | ✓ | ✓ | — |

Only SN-V and SN-Q are trained. The projection/reader initialisation order is
exactly the previous round's (reader seeded twice, then Bottleneck); all four
arms must have the same parameter initial-state hash `10b07f27…`. Historical
SN and SN-D are replayed from their checkpoints and compared with their stored
metrics/predictions; a failure is `REFERENCE_MISMATCH`.

Training (identical to `low_dimensional_readout_decomposition_v0`): seed 0,
120 epochs, batch 128, AdamW, peak LR 3e-4 cosine to 1e-5, weight decay 1e-3,
gradient clipping 5.0, standardised-target MSE, same batch order
(`c7c3c973…`), no early stopping, no Valid-tuned recipe. Only W and the reader
are trainable.

## 3. Part B — five end-to-end arms

All arms use the original GX-EGO2 architecture:

* complete induced radius-2 ego of every real root atom, all real physical bonds
  and ring-closure edges inside the ego;
* 5-layer original GINE, internal width 128, original residual / SiLU /
  root-only BatchNorm / physical-atom-shared dropout(0.10);
* one root state `h_v` per real atom, no message exchange between egos;
* trainable unbiased projection `z_v = W_K h_v`, `W_K in R^{Kx128}`, K ∈ {4,128};
* K=4 is zero-padded to 128 before the CommonReader; K=128 is also projected;
* projection init = rows `[:K]` of the previous round's deterministic
  orthonormal 128×128 matrix (seed 20261202);
* every arm starts from the **historical seed-0 untrained** GX-EGO2 encoder and
  the historical seed-0 CommonReader; no supervised encoder/reader/W weights are
  loaded; encoder, projection and reader are all trained end to end.

| Arm | Local input | K | Reader |
|---|---|---:|---|
| E128 | inherited descriptors | 128 | FULL |
| E4 | inherited descriptors | 4 | FULL |
| E4-CLEAN | inherited descriptors | 4 | SN-D |
| RAW4 | raw whitelist | 4 | SN-D |
| RAW128 | raw whitelist | 128 | SN-D |

FULL = Sum + Mean + Second moment + learned pooling + Size + the original 42
Global. SN-D = the same without Global (Global zeroed after its inherited
standardisation). No arm changes the CommonReader structure.

Training is the inherited `structural_encoder_bottleneck_v0` / Rf recipe,
verbatim: seed 0, 360 epochs, batch 128, eval batch 256, full Train/Valid
evaluation every epoch, AdamW peak LR 1e-3, min 1e-5, weight decay 1e-5,
betas (0.9,0.999), eps 1e-8, 5-epoch linear warmup then per-step cosine,
gradient clipping 5.0, standardised-target MSE, dropout 0.10, root-only BN,
physical-atom-shared dropout, same batch order (`85582e73…`), no early stopping,
best and final checkpoints. The 120-epoch cached recipe is not used.

## 4. RAW whitelist

The actual input widths are audited from the checkpoint and the data bundle, not
from comments: `node_proj` is 128×60 (51 atom features + 9 scalars),
`edge_proj` is 128×13. The RAW arms keep, in the original slots:

* atom type = element × aromatic class (`atom_type`, 16 one-hots);
* formal charge (`formal_charge`, 6 one-hots);
* hydrogen count (`n_hydrogens`, 6 one-hots);
* physical bond class = SINGLE/DOUBLE/TRIPLE/AROMATIC/UNK (`bond_class`, 5 one-hots).

All other node/bond input columns are set to exact zero; the 9 scalar columns are
standardised first and then zeroed. All derived degree/ring/terminal/fused/
incident-bond statistics, the scalar descriptors (`log1p_n_d2`,
`log1p_n_paths2`, `closure_ratio`, …), stereo, ring-bond flags and every field
outside the whitelist are removed. No derived statistic is recomputed inside
the truncated ego. The 42 whole-graph reader descriptors are disabled for
E4-CLEAN, RAW4 and RAW128.

The full field table is produced from `spec.atom_feature_fields` /
`spec.atom_scalar_fields` / `spec.bond_feature_fields` and saved as
`analysis/raw_input_audit.{csv,json}`.

Aromaticity and hydrogen labels are explicit allowed raw chemical labels; this
round's locality is relative to them, not a claim that they are derivable from
an unlabelled adjacency matrix.

## 5. Correctness checks (must pass before training)

Common: data identity/no Test/360-epoch batch-order hash; historical seed-0
GX-EGO2 encoder and reader initial states + ego geometry; physical-bond and
root-row mapping; K=4 exactly four local dimensions with no 128-dimensional
bypass; nested K=4/K=128 orthonormal projection init; shared encoder and reader
initial states; disabled Global exactly zero and perturbation-invariant;
finite encoder/W/reader gradients and actual updates; root-only BN and
physical-atom-shared dropout call path; eval root state independent of batch
companions; historical GX-EGO2 readout reproduction; historical Part A SN/SN-D
replay.

RAW: (R1) audit the actual `node_proj`/`edge_proj` inputs; (R2) every
non-whitelist column is exactly zero; (R3) perturbing the deleted descriptors
leaves RAW root states and predictions unchanged while E4-CLEAN changes;
(R4) a controlled feature + topology change outside a root's ego leaves that
root's eval state unchanged while an inside-ball change moves it; (R5) an exact
root-preserving labelled isomorphism over the whitelist labels/topology gives
the same RAW root state; (R6) no whole-graph descriptor bypass outside the
masked Global block.

After training: replay every final checkpoint, re-check RAW locality/masking
and the disabled Global path.

## 6. Budget, order, stopping

Part A target 0.06 A100·h, hard cap 0.10. Part B target ~1.08 A100·h. Whole
round target 1.25 A100·h, hard cap 1.65 including prechecks and failures.
Single-GPU wall-clock hard limit 100 min; two-GPU target ≤60 min.

Order: Part A SN-V, SN-Q → Part B common/RAW checks → E128, E4 → E4-CLEAN →
RAW4, RAW128 (RAW4/RAW128 as a pair). A short timing precheck is run before
formal training and its weights are discarded. No epoch shortening, data
reduction, width reduction, split change, seed change, extra dataset, Official
Test access, hyper-parameter search or recipe change.

## 7. Analysis and fixed rules

Part A table: Train@final / Best / Final / Last20 / ΔFinal vs SN-D. Required
comparisons: SN→SN-V, SN→SN-Q, SN-V→SN-D, SN-Q→SN-D, SN-V vs SN-Q; paired
per-Valid-row bootstrap (2000, seed 1703) of the Final RMSE difference.
Interaction `I = (R_SN-Q − R_SN-D) − (R_SN − R_SN-V)` (empirical, not causal).
`WITHIN_PRACTICAL_MARGIN` for SN-V/SN-Q if Final and Last20 are both no worse
than SN-D by more than 0.020.

Part B table: Arm/Input/K/Reader/Train@final/Best/Final/Last20/GPU time, plus
parameters and enabled input dimensions. Fixed comparisons: E4 vs E128,
E4-CLEAN vs E4, RAW4 vs E4-CLEAN, RAW4 vs RAW128, RAW4 vs E128, RAW128 vs E128;
Final/Last20/Best differences and paired per-row bootstrap 95% CI of the Final
difference (2000, seed 1703); optional scaffold-cluster bootstrap reused from
the inherited infrastructure. `WITHIN_PRACTICAL_MARGIN` uses the same 0.020
point-estimate band; the CI is always reported separately and never replaced by
the band.

Strong reference: historical GX-EGO2 Best 0.588001 / Final 0.605781 /
Last20 0.603320; practical coordinates Final ≤ 0.625781 and Last20 ≤ 0.623320.
If E128 misses either coordinate, report `STRONG_REFERENCE_NOT_RECOVERED`; Best
vs 0.600 is descriptive only. A low-dimensional arm that reaches the coordinates
is reported independently of E128.

## 8. Interpretation boundaries

Single seed 0, no training-repeat validation. Valid was already used across
diagnostic rounds and is not an independent final generalisation confirmation.
K=4 does not prove 4 is the minimal sufficient dimension or that the internal
computation is simple. V/Q results are not attention or group-selection
mechanisms. Learned pooling can expand 4 responses into 128 nonlinear
responses. RAW restricts derived inputs but not the whitelisted raw chemical
labels. A strong raw-input GNN does not imply that a message-passing-free
explicit-structure method can match it, and none is tested here. No cross-dataset
universality and no unique chemical meaning of the four channels is claimed.

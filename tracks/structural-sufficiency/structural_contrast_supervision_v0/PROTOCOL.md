# SCS v0 — Structural Contrast Supervision (protocol, frozen before the GPU phase)

**Round:** `structural-contrast-supervision-v0`
**Track:** `tracks/structural-sufficiency/structural_contrast_supervision_v0/`
**Type:** low-cost, full-supervision predictive-performance probe (one seed, two formal trainings).
**Not** a mechanism audit, **not** a local-property attribution study, **not** a new architecture.

## 1. Question

Can the output-gradient of a global-graph-property objective be pre-conditioned with the
**real structural co-occurrence matrix** of the training molecules, so that an independent
structural model predicts materially better than the ordinary learning rule?

The only difference between the two arms is the backward direction. The carrier model
(LCRC-A) is frozen and is *not* the subject of this round.

## 2. Scope (frozen)

| item | value |
|---|---|
| data | official PyG ZINC `subset=True`; Train 10,000 and Valid 1,000 only |
| test | **never constructed** in this round |
| seed | 0 only |
| formal trainings | 2: `BASE` (ordinary L1) and `SCS` (this round's rule) |
| compute | `res`, 2 x A100-40GB, one arm per GPU, in parallel |
| budget | target 0.9 A100·h, hard cap 1.35 A100·h |
| wall clock | GPU phase hard stop 40 min (includes smoke/pre-flight) |
| extensions | none: no extra seed, dataset, hyper-parameter search or ablation |

## 3. Model and initialisation

`BASE` and `SCS` are both LCRC-A, imported **verbatim** from
`tracks/structural-sufficiency/zinc_local_relation_composition_v1/code/lc_models.py`
(`build_model("A", norm, seed=0, ...)`), 237,519 parameters. Reused unchanged:

* the frozen LCRC input caches (`lc_train.pt` / `lc_valid.pt`), Train-only normalisation
  (`analysis/norm.json` of the frozen round, `fit_split=train`),
* the seed-0 atom/bond masked-SSL initialisation (`pretrain_encoder_s0.pt`, encoder
  modules only) and ordinary fine-tuning,
* forward computation, structural encoder, readers and parameter count.

Both arms are built by the same deterministic builder under the same seed, so their
initial `state_dict` is bit-identical (verified in check 6). No supervised checkpoint of any
previous round is loaded.

## 4. Real structural co-occurrence matrix (Train only)

Structural identities are the historical k1/k2 definitions of
`zinc_composition_transfer_v1/code/zct_keys.py` (imported, not re-typed):

```
k1(v) = (atom_type(v), sorted((bond_type, atom_type(u)) for u in N(v)))
k2(v) = (atom_type(v), sorted((bond_type, k1(u))      for u in N(v)))
```

Vocabulary and statistics come from the **complete official Train split only**
(10,000 molecules = rows 0..9999 of the frozen LCRC train cache; the cache graph arrays are
bit-identical to the frozen `zinc_arch_discovery_v1` P3-object train cache). No Valid/Test
structure, label, support or prediction enters the vocabulary.

For every Train molecule G (committed artefact `gram/sc_x_train.npz`):

```
x1(G) = raw occurrence counts of every Train k1 type      (476 types)
x2(G) = raw occurrence counts of every Train k2 type      (12,108 types)
x_b   = x_b / ||x_b||_2                                   (per block)
x(G)  = concat(x1, x2) / sqrt(2)                          (so ||x(G)||_2 = 1)
K[i,j]= <x(G_i), x(G_j)>                                  (10000 x 10000, FP32)
```

All Train types are kept: no DF truncation, no IDF, no PCA, no label filtering.
`K` is materialised once as a dense FP32 matrix (`cache/gram_train_f32.npy`, sha256
recorded) and gathered on GPU by the **real Train row ids of the current batch**.
Local independent FP64 reference rows (16 x 10000) are committed for verification.

## 5. BASE arm

Exactly the frozen LCRC-A Recipe B training (`lc_train.RECIPE`, asserted at import):
`loss = mean |pred - y|`, ordinary `backward()`, then frozen clipping and AdamW.

## 6. SCS learning rule

For a batch of `b` real Train molecules with real labels `y`:

```
r      = pred.detach() - y
u      = sign(r)                      # raw L1 gradient before 1/b
K      = K_full[batch_rows, batch_rows]
H      = I - ones(b,b)/b
Kc     = H K H                        # explicitly symmetrised: float hygiene only
scale  = trace(Kc)/b
if scale <= 1e-8:                     # degenerate: plain L1
    v = u
else:
    T      = I + Kc/scale             # SPD
    u_mean = mean(u); uc = u - u_mean
    p      = solve(T, uc)             # SPD linear solve; no explicit inverse
    w      = 0.5*uc + 0.5*p
    v      = u_mean + w * ||uc||/||w||     # same mean, same centred L2 norm
    if ||uc|| <= 1e-8 or ||w|| <= 1e-8: v = u
torch.autograd.backward(pred.reshape(-1), grad_tensors=v/b)
```

then the *identical* frozen gradient clipping (5.0) and AdamW step as BASE.

Frozen implementation details (declared before the run):

* the linear algebra (centring, `Kc`, `scale`, `T`, solve, mix, renormalisation) is done in
  **FP64**; `K` enters as the specified FP32 matrix and only the final `v` is cast back to
  FP32 for `backward`. The 128x128 system is negligible in cost, and FP64 makes the solve
  agree with an independent FP64 reference (check 2).
* `p` and `w` have zero mean in exact arithmetic (`1` is an eigenvector of `T` with
  eigenvalue 1 and `uc ⟂ 1`); the mean explicitly removed from them is pure floating-point
  residue and its magnitude is logged (max 1e-13 observed).
* `K`, `u`, `v` are all detached: no gradient flows into the Gram, the direction, or the
  labels. No local pseudo-labels, no new supervision samples, no forward change.
* SCS is a **custom pre-conditioned gradient rule**, not the gradient of a scalar loss; no
  scalar objective is claimed. In a linear structural-count model the solve corresponds to a
  ridge-pre-conditioned gradient; the extension to the non-linear LCRC carrier is the
  heuristic under test, without an equivalence claim.

## 7. Pre-registered minimal checks (no new research)

| # | check |
|---|---|
| 1 | Gram built only from Train structures and the correct row ids (no labels/valid/test; FP64 reference rows agree) |
| 2 | `K` symmetric, `T` positive definite, `solve` agrees with an independent FP64 reference |
| 3 | batch permutation permutes `v` identically |
| 4 | `v` and `u` share mean and **centred** L2 norm (this is the invariant the rule preserves) |
| 5 | with SCS disabled, the parameter update equals the original BASE update |
| 6 | both arms share initial state, optimizer coverage and batch plan |
| 7 | smoke: gradients finite and SCS not identical to BASE |

## 8. Training recipe (frozen, identical for both arms)

600 epochs, batch 128 with `drop_last=False` (79 steps/epoch, 47,400 updates), AdamW with
peak LR 1e-3 and min LR 1e-5, 500-update warm-up then per-step cosine, weight decay 1e-5,
gradient clip 5, dropout 0. Full official Valid MAE every epoch selects the best checkpoint
(strictly smallest, ties keep the earlier epoch); the final checkpoint is also kept.

If the wall deadline is hit, training stops and the report states the completed horizon; a
truncated run is never presented as a complete training.

## 9. Analysis (minimal)

`main_metrics.csv` (Model, Best Valid MAE, Best Epoch, Final MAE, Eval Train MAE, GPU-h),
SCS−BASE best/final, 2,000-resample paired molecule bootstrap CI on Valid, last-20-epoch
mean, full curves, auxiliary descriptive groups (historical k2-support, ordinary/tail),
actual intervention strength (`cos(u,v)`, sign-change fraction), numerical anomalies and
extra cost. Extreme labels are never dropped; group metrics never replace overall MAE.

Reference coordinates (not retrained): LCRC-A seed0 Valid 0.076582; DCC-L four-seed mean
0.075990.

## 10. Decision rule (pre-registered)

* **PROMISING**: SCS best Valid MAE ≤ 0.073, SCS−BASE ≤ −0.005, final and last-20-epoch
  directions agree, all checks pass.
* **STRONG_SIGNAL**: PROMISING and SCS best Valid MAE ≤ 0.070.
* otherwise **NO_MATERIAL_ADVANCE**; **INCONCLUSIVE** if training or baseline reproduction
  is clearly broken.

A single-seed positive signal is a research-promotion signal only: it does not establish
structural specificity, cross-seed stability, or superiority over strong GNNs. Even a very
good result triggers no additional experiment in this round (no random-Gram control, no
second seed).

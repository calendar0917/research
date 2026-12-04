# PROTOCOL — local_role_nonlinear_e2e_pilot_v0

- Round: `tracks/structural-sufficiency/local_role_nonlinear_e2e_pilot_v0/`
- Protocol id: `nlre-v0`
- Status: **frozen before any formal training unit**. The protocol, config and
  code below are committed first; timing, training, checks and analysis run on
  that commit. Any deviation is appended to `REPORT.md`; the definitions here
  are not edited after training starts.
- Dataset: MolLipo (ogbg-mollipo). Official Train 3,360 molecules / 90,514 atoms;
  Official Valid 420 / 11,467.
- **Official Test is never constructed, read or evaluated. No Teacher
  checkpoint, Teacher pseudo-label, distillation signal, GNN message passing,
  learned pooling, hand-derived feature or 42-dimensional Global descriptor is
  used.** The only supervision is the official Train graph-level scalar target.
- Single seed `0`; four arms; no hyper-parameter search; no multi-seed.

## 1. Research question and boundary

Take the frozen `SRR-v0` role-count matrix `X_G` (1,018 strictly radius-2
eligible real attributed roles) and replace the linear per-atom response
`Z_G = X_G A` by a minimal **per-atom nonlinear** map
`z_v = f_local(X_G[v])`, followed by the frozen `SN-V` whole-graph readout.
Train end-to-end on the MolLipo Official Train graph-level scalar target only.

Question: can this end-to-end local nonlinear role composition substantially
beat `DICT-COUNT` (s0 Final `0.7828`) and approach `RAW-GNN-V` (s0 Final
`0.6295`), or does pure graph-level supervision overfit?

Only the pre-registered four arms and checks below are run. No architecture
change, no extra arm, no new feature, no teacher, no test.

## 2. Frozen inputs and identity (read-only)

1. Isolated MolLipo Train/Valid cache
   `tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
   - sha256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`
   - only `row_ids_*`, `labels_*`, `raw_*_{atom_ptr,atom_class,atom_charge,atom_h}`
     are read. The raw labels are used **only** to define the PERM grouping key,
     never as model input.
2. Frozen `SRR-v0` role-count cache
   `tracks/structural-sufficiency/structure_role_response_v0/data/cache_v1.npz`
   - sha256 `8178ebc1326fc02e837df2cd7454ba28b8a03fb61a77af73e0ab8893a3fba6d2`
   - the CSR keys `{train,valid}_x_csr_{ptr,col,val}` are the frozen `X_G`;
     `{train,valid}_b`, `n_atoms`, `row_id`, `target_raw`, `y_std`, `atom_ptr`
     are read from the same file. The dense `*_x` array is not touched.
3. Frozen `SRR-v0` dictionary identity, verified by recomputation:
   - `dictionary_v1.npz` sha256
     `0eebb62d43562d7609fdf74bbb1ef323121416e0f2ef61c867dc57b1e561b375`
   - dictionary content sha256
     `82fc1fa74ace99ff8dd9f48e7fa7c21eef7350e60734849a715366c2c4f3976a`
   - role-registry sha256
     `e75ea37a461af28dcebe75550d029a8aaa90ac569ad441be3739dda199790e32`
   - 1,018 roles / 501 types, strict radius-2 rule, unchanged.
4. Historical references are **not retrained** in this round and are used only
   as comparison coordinates:
   - `RAW-GNN-V` (s0): Final `0.6295152191216795`, Last20 `0.626065171380659`,
     Best `0.6037466031933965`.
   - `DICT-V` (s0): Final `0.787535620959525`, Last20 `0.7875704748254224`.
   - `DICT-COUNT` (s0): Final `0.7827688222618935`, Last20 `0.782229490378404`.
   - frozen Teacher probe `MLP(X_G)`: Valid Task RMSE `0.6551` (reference
     coordinate only; no Teacher prediction, checkpoint or pseudo-label is read).
   Their per-graph Valid predictions are read from the frozen SRR-v0 result
   files solely to align rows for the paired bootstrap.

`nl_data.verify_assets()` re-checks every hash (including an independent
recomputation of the dictionary content/role hashes) before timing and before
each training unit. A runtime `open` audit records every repo file touched and
fails on Teacher / pseudo-label / Official-Test-looking paths.

## 3. Fixed algorithm

For every atom `v` of graph `G` with frozen sparse role-count row
`x_v = X_G[v, :] ∈ R_{≥0}^{1018}`:

1. **Input transform** (frozen per arm):
   - `raw`: `u_v = x_v`
   - `log1p`: `u_v = log(1 + x_v)` elementwise
2. **Per-atom local nonlinear map** (no cross-atom interaction):
   ```
   h_v = Dropout_p( SiLU( LayerNorm( W1 u_v + b1 ) ) ) ∈ R^r
   z_v = W2 h_v + b2 ∈ R^4
   ```
   `W1 ∈ R^{r×1018}`, `b1 ∈ R^r`, `W2 ∈ R^{4×r}`, `b2 ∈ R^4`; `LayerNorm`
   normalises the `r` hidden coordinates with learnable affine parameters.
3. **Whole-graph readout (frozen SRR-v0 `SN-V`)**:
   ```
   S_G = Σ_v z_v,  M_G = S_G / N,  V_G = (1/N) Σ_v z_v^{⊙2},  T_G = [N, log(1+N)]
   ŷ_G = φ([S_G, M_G, V_G, T_G])
   ```
   `φ` is **exactly** the SRR-v0 `DICT-V` compact 14-column predictor:
   `Linear(14→192) → SiLU → Dropout(0.10) → Linear(192→1)`, initialised from
   the original CommonReader activation columns on the seed-0 stream
   (`srr_models.build_compact_predictor(0)`). No learned pooling `Q`, no Global.

**Frozen initialisation of the local map** (recorded and hashed): one
`torch.manual_seed(0)` stream; construct in order `nn.Linear(1018→r)`,
`nn.LayerNorm(r)`, `nn.Linear(r→4)`, `nn.Dropout(p)` with PyTorch default
initialisation; then build `φ` on its own inherited seed-0 stream. Therefore
`NL-R32-LOG` and `NL-R32-LOG-PERM` have bit-identical local-map and predictor
initial states.

## 4. Four frozen arms (seed 0)

| Arm | Hidden width r | Input transform | Dropout p | X variant |
|---|---:|---|---:|---|
| `NL-R16-RAW` | 16 | `raw` (`x_v`) | 0.0 | original |
| `NL-R32-LOG` | 32 | `log1p` | 0.1 | original |
| `NL-R64-LOG` | 64 | `log1p` | 0.2 | original |
| `NL-R32-LOG-PERM` | 32 | `log1p` | 0.1 | de-organised PERM |

Parameter counts (including `φ`): R16-RAW 19,477; R32-LOG 35,877;
R64-LOG 68,677; R32-LOG-PERM 35,877.

### 4.1 `NL-R32-LOG-PERM` construction (frozen)

- Deterministic, **once**, before training: one
  `numpy.random.default_rng(1703)` stream; Train cache rows `0..3359` then Valid
  rows `0..419`; within a graph group atoms by the RAW label
  `(atom_class*6 + atom_charge)*6 + atom_h` (the exact `DICT-V-NULL` grouping
  key); inside every group call `Generator.permuted(group_rows, axis=0)`, which
  independently permutes each of the 1,018 role columns. Groups of size 1 are
  untouched.
- Applied identically to Train and Valid; frozen to `data/perm_v1.npz` with
  array/file SHA-256 in `data/perm_manifest.json`.
- Preserved exactly: per-graph role totals `b_G = Σ_v X_G[v]`, atom counts `N`,
  root-category composition, and every per-group per-column value multiset.
- Destroyed: the physical cross-role co-occurrence on the same atom.
- The multiset check is exhaustive over every graph/group/column; the
  co-occurrence change is reported globally per split and per graph (off-diagonal
  `X_G^T X_G`).

## 5. Training recipe (SRR-v0 `DICT-V`, unchanged)

| item | value |
|---|---|
| epochs | 360 |
| batch size | 128 (27 steps/epoch) |
| eval batch size | 256 |
| optimizer | AdamW |
| peak / min LR | 1.0e-3 / 1.0e-5 |
| LR schedule | linear 0.1×→1× warmup over 5 epochs, then cosine to min LR |
| weight decay | 1.0e-5 |
| betas / eps | (0.9, 0.999) / 1.0e-8 |
| gradient clip | 5.0 |
| loss | MSE on the Train-standardised target |
| predictor dropout | 0.10 |
| early stopping | none |
| batch order | `numpy.random.default_rng(0).permutation(3360)` once per epoch |
| target scaler | mean `2.1621607144740187`, std `1.211539840098397` (frozen) |

The batch order is bit-identical across the four arms and is checked against
the SRR-v0 `DICT-V` s0 `batch_order_sha256`. Every epoch records Train and
Valid raw-target RMSE/MAE; the best-Valid checkpoint is saved for reporting only
(no recipe selection), the final checkpoint is the epoch-360 model, and the
per-graph Valid predictions are saved.

## 6. Correctness checks (before and after training)

1. **Assets / zero Teacher**: all hashes above; no Test-like key in either
   cache; runtime open audit contains no Teacher / pseudo-label / test path.
2. **Strict per-atom locality**: 10 random Valid graphs, deterministic target
   atoms. Perturbing the `X_G` rows of all non-target atoms in the batch must
   change each target `z_v` by exactly `0.0` (maximum absolute difference);
   perturbing the target row must produce a non-zero change.
3. **PERM check**: for all Train and Valid graphs, `max |b_G(before) −
   b_G(after)| = 0`; every per-group per-column multiset is identical;
   co-occurrence (`X_G^T X_G`, off-diagonal, pairs positive before) relative
   change is reported (global median and per-graph median). Re-verified from the
   frozen perm cache after training.
4. **Replay**: load each `checkpoint_final.pt`, recompute Valid predictions, and
   require `|RMSE_replay − RMSE_logged_final| < 1e-6`; also require aligned row
   ids.
5. **Recipe consistency**: identical batch-order hash across arms and with
   SRR-v0 `DICT-V` s0; identical LOG/PERM local-map and predictor init hashes;
   parameter shapes match the four frozen arms.

## 7. Budget

- A 2-epoch timing precheck runs for each arm on the same A100 regime before
  formal training; the extrapolated 4-arm total is recorded in
  `analysis/timing_summary.json`.
- Target total cost `≤ 0.08 A100·h`; hard cap `0.15 A100·h`. If the
  extrapolated total exceeds the hard cap, formal training must not start. Actual
  per-arm wall-clock A100 hours are recorded in every `run.json`.
- Only one GPU is used; arms run sequentially on the same regime.

## 8. Metrics, bootstrap and decision

Primary: **Final Valid RMSE (raw)** and Last20 Valid RMSE. Secondary: Best
Valid, Train@final. Deltas vs `DICT-COUNT` s0 and `RAW-GNN-V` s0 use the frozen
historical numbers above.

Paired bootstrap on Valid per-graph residuals: 2,000 resamples, seed `1703`,
same resampled row indices for all arms. Report the 95% percentile CI for
`RMSE_PERM − RMSE_LOG` (positive means LOG better) and for each arm minus
RAW-GNN-V / DICT-COUNT.

Fixed, mutually exclusive decision:

- **`BRANCH_A_E2E_PROMISING`** iff
  1. at least one of `NL-R16-RAW` / `NL-R32-LOG` / `NL-R64-LOG` has Final Valid
     RMSE `≤ 0.680`; **and**
  2. `R_PERM − R_LOG ≥ +0.030` and the paired-bootstrap 95% CI excludes 0.
- **`BRANCH_B_E2E_OVERFIT_BOTTLENECK`** iff all three main arms have
  Train@final `< 0.35` and Final Valid `> 0.720`.
- **`BRANCH_C_UNDERFIT_OR_MIXED`**: everything else.

No other branch label is used. The round stops after this single-seed pilot; no
multi-seed, no new model, no extra arm.

## 9. Artifacts

`PROTOCOL.md`, `configs/experiment.yaml`, `code/`, `tests/`,
`data/perm_v1.npz` + `data/perm_manifest.json`, `analysis/` (timing, prepare and
permutation checks, post checks, bootstrap/comparisons, main table),
`results/<arm>_s0/` (curve, checkpoints, predictions, run/trajectory records),
`figures/training_curves.png`, `REPORT.md`.

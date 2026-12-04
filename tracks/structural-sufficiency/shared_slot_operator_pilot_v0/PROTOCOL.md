# PROTOCOL — Shared-Slot-Operator Pilot v0 (SSO-pilot-v0)

- Round: `tracks/structural-sufficiency/shared_slot_operator_pilot_v0/`
- Protocol id: `sso-pilot-v0`
- Status: frozen before any formal run. Deviations are recorded in `REPORT.md`;
  definitions below are not edited after the first formal run starts.
- This is a lightweight **exploratory** validation. No multi-seed run, no full
  ablation, no significance testing. One seed (`0`) only.
- Dataset: MolLipo, isolated Train/Valid cache
  `tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`).
  Train 3,360 molecules / 90,514 root atoms; Valid 420 / 11,467.
- **Official Test is never constructed, read or evaluated** (`test_accessed=false`
  in every record).
- Inherited artefacts (read-only): SRR-v0 RAW cache, 501-type dictionary,
  1,018-dim role counts, real instance enumeration / canonical keys /
  automorphisms / root maps (`structure_role_response_v0`, final commit
  `522fd5a48ddb76b8efd66a58c0a1e50d26baf78d`), and the RAW-GNN-V seed-0 final
  checkpoint `results/RAW-GNN-V_s0/checkpoint_final.pt`.

## 1. Question

Can the SRR-v0 failure be relieved by (a) broader real subgraph instance
coverage and (b) one shared low-rank multilinear slot computation, measured as
the ability to approximate the local four-dimensional response of an already
trained GNN? Three probes only: LINEAR, MLP, SHARED-ALL.

Forbidden: training a new GNN, end-to-end task models, extra datasets, rank
search, hyper-parameter search, extra seeds, extra models.

## 2. Frozen teacher

- RAW-GNN-V seed 0 `checkpoint_final.pt` only; `eval()` mode, all parameters
  frozen.
- Cached response per real atom: the actual 4-dim state **after** the 128→4
  projection (`bottleneck(h)`) and **before** the SN-V reader, never the
  internal 128-dim state.
- Saved per atom: molecule row id, physical (cache-local) atom id, graph
  membership, 4-dim response; plus the teacher's whole-graph prediction.
- Replay checks (all must pass before any probe training):
  1. the frozen reader fed with the cached 4-dim responses reproduces the
     teacher's own prediction (max abs diff ≤ 1e-4);
  2. the cached responses replay the committed `final_predictions.npz`
     (max abs diff ≤ 1e-4) and Valid RMSE = 0.629515 ± 1e-5;
  3. responses are independent of batch composition;
  4. atom pointers / row ids are identical to the SRR-v0 role-count cache.

## 3. Representation audit (X only, no extra collision model)

- Reuse the 1,018-dim exact sparse integer role counts X.
- Group atoms by exact sparse integer vector (bytes of indices + values).
- Report per split: unique X count, atom fraction inside repeated groups, group
  size quantiles; Valid atoms whose X occurs in Train.
- Complete RAW rooted radius-2 ego identity: root position, RAW atom labels and
  physical bonds with bond labels. A rooted 1-WL colour multiset is used **only
  as a filter**; every equality claim inside a filter bucket is decided by an
  exact VF2 isomorphism test (root-preserving, node- and edge-labelled). Ego
  classes are computed over the union of Train and Valid atoms with one shared
  bucket table, so class ids are global identities.
- Empirical collision error `E_X = (1/N) Σ_x Σ_{v:X_v=x} ||z*_v − z̄*_x||²`, the
  per-channel and pooled in-sample R² ceilings, and the duplicate-group-only
  versions. Train and Valid separately. A Train-group-mean transfer number on
  Valid is reported as an explicitly labelled secondary diagnostic.
- Reported only; nothing is fitted on Valid.

## 4. Probes

All probes output the 4-dim response, are supervised **only** by Train teacher
responses, use Train per-channel mean/std for target standardisation, and are
evaluated back in teacher coordinates. MolLipo labels are used only in the final
descriptive whole-graph evaluation.

### A. LINEAR

`ẑ_v = X_v A + b`, unregularised least squares on Train, solved from the exact
normal equations by a symmetric eigendecomposition with rank-revealing
pseudo-inverse (no ridge search). Rank, condition number, eigenvalue tolerance,
normal-equation residual, relative residual and the explicit stationarity
residual `||Xᵀ(XA+b−Z)||` are recorded. A common bias `b` is allowed (slightly
looser than the original SRR linear function).

### B. MLP

Fixed `1018 → 128 → SiLU → 4`, same X, input columns scaled by the Train
per-column RMS (zero columns scale = 1), no other structural input and no
dropout. Diagnostic probe only.

### C. SHARED-ALL

Enumerate every real connected induced subgraph of 1–5 nodes (no dictionary
truncation). A role is a pair (real node set, root node) such that every node of
the structure is at internal graph distance ≤ 2 from the root. Each
(node set, root) pair counts once. The parameter-sharing class is the rooted
**unlabelled** topology discovered from Train instances only; Valid instances
reuse an existing topology (an unseen Train topology contributes exactly zero
and is reported).

Inputs (RAW whitelist only): `atom_type` 16, `formal_charge` 6, `n_hydrogens` 6
(28-dim one-hot concatenation divided by √3), and `bond_class` 5-dim one-hot.
No other atom/bond/Global/derived attribute, no molecule id, no atom index.

For template `T` with rank `L = 16`:

```
F_T(X, E) = Σ_{ℓ=1..16} c_{Tℓ} Π_{i∈V(T)} (1 + u_{Tiℓ}ᵀ x_i)
                                 Π_{(i,j)∈E(T)} (1 + w_{Tijℓ}ᵀ e_ij)
F̄_T(I)    = (1/|Aut(T,r)|) Σ_{π∈Aut(T,r)} F_T(π I)
ẑ_v       = b + Σ_{k=1..5} (1/s_k) Σ_{I∈I_{v,k}} F̄_{T(I)}(I)
s_k       = max(1, sqrt(mean_{v∈Train} n_{v,k}²))
```

`Aut(T,r)` is the full root-node-fixing automorphism group of the unlabelled
topology; node slots and the corresponding physical-bond slots are transformed
together. Slot order is the canonical rooted topology order, never an arbitrary
atom numbering.

Initialisation: `u, w ~ N(0, 0.1)`, `c ~ N(0, 0.1/√16)`, `b = 0`. Rank,
initialisation, template scope and data are not searched. Identical real
attributed rooted instances are not deduplicated in the training forward (each
real rooted instance is evaluated once per batch); this is a compute choice, not
a definition change.

## 5. Recipe (both trained probes)

30 epochs, root batch 2,048, AdamW, lr 1e-3, weight decay 1e-5, gradient
clipping 5, MSE on standardised teacher responses, no dropout, fixed root-atom
order with seed 0, no early stopping, no Valid-based setting changes. Epoch 30
is the fixed result; optimisation status (loss trajectory, gradient norms,
parameter-change hash) is reported because a short run may not have converged.

## 6. Evaluation (the primary evidence)

Local approximation, per split: raw 4-dim response MSE, per-channel R², pooled
standardised R², Train/Valid gap.

Whole-graph: the restored 4-dim responses of each probe are fed to the original
**frozen** SN-V reader (14 selected columns; never retrained or tuned).

- `E_fidelity = RMSE(ŷ_probe, ŷ_teacher)`
- `E_task = RMSE(ŷ_probe, y)` (descriptive only)

Main table: Arm | Params | Train R² | Valid R² | Valid response MSE |
Whole-graph Fidelity RMSE | Valid Task RMSE | Cost. The teacher is a reference
row. R² is the pooled standardised response R² on that split (per-split
variance), so it is invariant to affine per-channel rescaling.

## 7. Failure analysis

Ten Valid rooted egos with the largest standardised SHARED-ALL residual, one per
exact rooted-ego class, plus five well-fit controls with ego size within ±2 of a
selected case. For each: atom/bond attributes, full radius-2 induced topology,
old-dictionary matched instance count, SHARED-ALL instance count, X collision
status, teacher response, all three probes' responses and errors, and a
single-root teacher-response swap. No new model or feature is derived from these
cases.

## 8. Minimal checks

Teacher replay; graph/root/response/role-count alignment; induced topology and
internal root-distance of every SHARED-ALL instance class; response invariance
under atom relabeling; each (node set, root) counted once; finite gradients and
an actually updated parameter state; no Global/derived descriptor/original atom
index in the learned input; Official Test not accessed. No previously completed
audit is repeated.

## 9. Budget

CPU preparation + audit target 15 min, hard 25 min. GPU target 0.15 A100·h, hard
0.30 A100·h including teacher forward, precheck, training and checks. A short
2-epoch timing precheck must confirm the full 30-epoch schedule fits; otherwise
SHARED-ALL is dropped and LINEAR/MLP/audit are reported with the blocker.

## 10. Interpretation limits (frozen before running)

- SHARED-ALL changes parameter sharing *and* instance coverage at the same time;
  this round cannot separate their contributions.
- A short 30-epoch run may be under-optimised; negative results cannot be read
  as expressive-capacity limits.
- The collision ceiling is a property of this teacher's local function, not a
  task-error lower bound.
- A positive result is at most an exploratory signal; a negative result cannot
  exclude optimisation, rank, template coverage or a different structural
  function.

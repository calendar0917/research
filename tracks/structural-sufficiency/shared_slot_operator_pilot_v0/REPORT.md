# REPORT — shared_slot_operator_pilot_v0 (SSO-pilot-v0)

- Round: `tracks/structural-sufficiency/shared_slot_operator_pilot_v0/`
- Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen in commit
  `1bb24f862b2c2127efa38e75babd9af1e97a4b6c` before any formal run.
- Formal code revisions: prep `95853b2f`, timing/train `268d8737`, post
  (failure-case artefact only) `617e629a`. No scientific definition changed
  between them; the revisions before `95853b2f` were import-path, tolerance and
  replay-metric fixes that aborted *before* producing any artifact (see §13).
- Execution regime: `res` / `a100-2`, NVIDIA A100-SXM4-40GB, driver
  `550.163.01`, torch `2.5.1+cu124`, process backend, `CUDA_VISIBLE_DEVICES=1`.
  All formal stages ran from a clean committed revision.
- Runs: `sso-prep-20261204-224335` (exit 0), `sso-timing-20261204-224831`
  (exit 0), `sso-train-20261204-225113` (exit 0, superseded by an artifact
  whitelist fix), `sso-train-20261204-230015` (exit 0, reported),
  `sso-post-20261204-230813` (exit 0, failure-case artefact rebuilt from saved
  predictions).
- Data: isolated MolLipo Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, sha256
  `f737da46…38c4`; Train 3,360 molecules / 90,514 root atoms, Valid 420 /
  11,467. **Official Test was never constructed, read or evaluated**
  (`test_accessed=false` everywhere).
- Teacher: `structure_role_response_v0/results/RAW-GNN-V_s0/checkpoint_final.pt`
  (epoch 360), sha256 recorded in `analysis/teacher_replay.json`.
- Total GPU: **0.1418 A100·h** (target 0.15, hard 0.30; includes the timing
  precheck, one superseded train run and the teacher forward). Total CPU:
  **0.0166 h (60 s)** for preparation + audit (target 15 min, hard 25 min).
- Tests: 12 passed (`tests/test_sso.py`).

**One-sentence conclusion.** The frozen role-count representation is *not* the
bottleneck of this teacher's local function — its duplicate-group ceiling is
96.5/96.7 % in-sample — and a plain MLP on the same 1,018 counts reaches 90.1 %
Valid response R² and an almost teacher-level whole-graph accuracy
(0.6551 vs 0.6295), while the unregularised linear probe reaches only 78.4 %,
and the new SHARED-ALL multilinear slot operator, after 30 epochs of the frozen
recipe, reaches 66.4 % and 0.9397: coverage + sharing did not convert into a
better approximation within this budget, and the run had clearly not converged.

---

## 1. Frozen teacher replay (must pass before anything else)

| quantity | Train | Valid |
|---|---:|---:|
| atoms with a cached 4-dim response | 90,514 | 11,467 |
| frozen-reader replay max abs diff (same forward) | 8.7e-07 | 5.8e-07 |
| cached response vs committed `final_predictions.npz` max abs diff | 1.2e-06 | 1.2e-06 |
| batch-composition response difference | 9.5e-07 | 1.3e-06 |
| teacher whole-graph task RMSE | 0.129035 | **0.6295152** |

The replayed Valid RMSE is `0.6295152176` (recorded reference `0.629515`); the
atom pointer and row ids are byte-identical to the SRR-v0 role-count cache.
The response is the actual post-`128→4` state (`bottleneck(h)`), not the
128-dim root state. Teacher parameters are frozen (`requires_grad=False`,
`eval()`), and the reader replay uses the teacher's own weights copied into the
14-column compact form `[S, M, V, n, log1p(n)]`.

## 2. Short representation audit (X alone)

### 2.1 Exact sparse integer X groups

| | Train | Valid |
|---|---:|---:|
| root atoms | 90,514 | 11,467 |
| unique exact X vectors | 8,168 | 3,511 |
| atoms in repeated X groups | 96.45 % | 82.72 % |
| repeated groups | 4,959 | 1,530 |
| group-size median / p90 / p99 / max | 2 / 20 / 154 / 3,023 | 1 / 6 / 33 / 431 |

Valid atoms whose X also occurs in Train: **10,561 / 11,467 = 92.10 %**.

### 2.2 Empirical collision error and in-sample ceiling

`E_X = (1/N) Σ_x Σ_{v:X_v=x} ||z*_v − z̄*_x||²` in teacher coordinates, and
`R² = 1 − E_X / Var(z*)` on the same split.

| | Train | Valid |
|---|---:|---:|
| response variance per atom (Σ over 4 channels) | 53.95 | 51.54 |
| `E_X` (all atoms) | 1.905 | 1.708 |
| in-sample `R²` ceiling (all atoms) | **0.9647** | **0.9669** |
| `E_X` on duplicated groups only | 1.975 | 2.064 |
| in-sample `R²` on duplicated groups only | **0.9634** | **0.9603** |
| per-channel `R²` (Train) | 0.968 / 0.957 / 0.963 / 0.968 | |
| per-channel `R²` (Valid) | 0.971 / 0.959 / 0.962 / 0.973 | |
| within-group response SD per channel (Train) | 0.646 / 0.549 / 0.824 / 0.712 | |
| within-group response SD per channel (Valid) | 0.594 / 0.535 / 0.807 / 0.645 | |

The duplicated-group ceiling is essentially identical to the all-atom ceiling,
so the ~96 % figure is **not** inflated by singleton groups. Channel 2
(`V`-like) is the hardest for X; channel 1 the second hardest.

Secondary, explicitly descriptive transfer number (not used for any fit):
Train-group means applied to Valid give `R² = 0.9377` on the 92.1 % of atoms
whose X is seen in Train, and `R² = 0.8663` on all Valid atoms (unseen X
defaults to zero). So the X *identity* transfers, even though the 96 % ceiling
is in-sample.

### 2.3 Same X, different complete RAW rooted radius-2 ego

Complete egos are compared with exact VF2 isomorphism (root position, RAW atom
labels, physical bonds and bond labels); the rooted 1-WL colour multiset is only
a filter. 101,981 atoms, 13,530 exact ego classes, 112,784 VF2 comparisons.

| | Train | Valid |
|---|---:|---:|
| distinct exact rooted egos | 12,097 | 4,427 |
| X groups containing ≥2 distinct egos | 1,960 / 8,168 | 551 / 3,511 |
| atoms in such multi-ego X groups | **41.64 %** | **30.67 %** |
| max distinct egos inside one X group | 83 | 38 |
| X seen in Train **and** the same ego seen in Train | — | **86.13 %** |
| X seen in Train but a **different** ego | — | 5.97 % |
| X itself unseen in Train | — | 7.90 % |

So X is a strong but lossy compression of the complete radius-2 identity:
roughly 31–42 % of atoms live in X groups that provably merge non-isomorphic
egos, and 5.97 % of Valid atoms reuse a known X with a *new* complete ego.

### 2.4 Where the collision error comes from

Refining the partition from X to `(X, exact ego class)` reduces the residual
response variance to machine precision:

| | `E_X` given exact ego | `R²` |
|---|---:|---:|
| Train | 5.6e-13 | 1.000000 |
| Valid | 3.0e-13 | 1.000000 |

This is expected by construction (the teacher input for a root is exactly its
ego, and eval-mode readout is permutation-equivariant), and it confirms the ego
machinery. Consequence: **on this data the entire 3.3–3.5 % X collision error is
due to X merging structurally different egos, not to any residual dependence of
the teacher response on the molecule outside the radius-2 ego.** This is a
property of *this* teacher's local function, not a task-error bound.

## 3. Probes

All probes are supervised only by Train teacher responses (standardised with
Train per-channel mean/std) and evaluated back in teacher coordinates.

- **LINEAR** `ẑ = XA + b`, unregularised. Solved from the exact normal equations
  by symmetric eigendecomposition: rank **1,012 / 1,019** (X is rank-deficient),
  condition number 2.6e6, eigenvalue tolerance 3.8e-8, relative normal-equation
  residual 1.0e-14, stationarity residual `||Xᵀ(XA+b−Z)|| = 6.7e-10`
  → converged; the reported solution is the min-norm least-squares one.
  4,076 parameters, 3.5–3.9 s.
- **MLP** `1018 → 128 → SiLU → 4`, Train per-column RMS input scale (zero
  columns 1; scale sha256 `efe8ad8f…`), 130,948 parameters. Final-epoch loss
  0.0485 Train / 0.0945 Valid; last-5-epoch improvement 0.0020 / 0.0005 → close
  to flat, i.e. essentially converged under this recipe.
- **SHARED-ALL** rank 16, 29 rooted unlabelled topology templates discovered
  from Train only (k=1: 1, k=2: 1, k=3: 3, k=4: 7, k=5: 17; max
  root-fixing automorphism group 24), 67,060 parameters (k=1: 512, k=2: 1,040,
  k=3: 4,784, k=4: 14,992, k=5: 45,728). Final-epoch loss 0.3056 / 0.3218;
  last-5-epoch improvement **0.0229 / 0.0195** → **not converged**; the curve is
  still decreasing at epoch 30 (it fell from 0.84 at epoch 1 through 0.45 at
  epoch 10 to 0.31 at epoch 30).
- Both trained probes: all gradient norms finite (max 1.59 / 1.29), parameter
  state changed (`parameters_changed=true`), seed 0, no early stopping, no
  Valid-based setting changes.

## 4. Main results

| Arm | Params | Train R² | Valid R² | Valid response MSE | Whole-graph Fidelity RMSE | Valid Task RMSE | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| TEACHER (reference) | 464,646 | 1.0000 | 1.0000 | 0.000 | 0.0000 | **0.6295** | 0.2047 A100·h (inherited) |
| LINEAR | 4,076 | 0.8206 | 0.7836 | 2.615 | 0.6181 | 0.7700 | 0.0011 A100·h (3.9 s) |
| MLP | 130,948 | 0.9515 | 0.9013 | 1.209 | 0.3582 | **0.6551** | 0.0050 A100·h (17.9 s) |
| SHARED-ALL | 67,060 | 0.6944 | 0.6641 | 4.012 | 0.7982 | 0.9397 | 0.0593 A100·h (214 s) |

Reference scales: Valid response variance per atom 51.54 (so SHARED-ALL's 4.01
raw MSE is 7.8 % of the response variance); the constant train-mean task
predictor has Valid RMSE 1.2174, so every probe is above trivial and the teacher
is 0.6295. Train → Valid gaps: R² 0.037 (LINEAR), 0.050 (MLP), 0.030
(SHARED-ALL). Per-channel Valid R²:

| Arm | ch0 | ch1 | ch2 | ch3 |
|---|---:|---:|---:|---:|
| LINEAR | 0.775 | 0.716 | 0.826 | 0.819 |
| MLP | 0.905 | 0.873 | 0.910 | 0.917 |
| SHARED-ALL | 0.640 | 0.545 | 0.746 | 0.728 |

Curves: `results/*/curve.csv`, figure `figures/training_curves.png`
(standardised response MSE per epoch + Valid R² / fidelity / task bars).

**Reproducibility.** The train stage was run twice from the same commit
(`sso-train-20261204-225113` vs `…230015`); LINEAR and MLP metrics are bit
identical, SHARED-ALL agrees to 8 significant digits (`0.6640973` vs
`0.6640974`), i.e. only float reduction-order noise.

## 5. Local fit vs whole-graph behaviour

- The local response ceiling of X is 96.7 % Valid R² (§2.2), but the *linear*
  function of X reaches 78.4 % and the *MLP* 90.1 %. So most of the gap between
  "X contains the information" and "a linear SRR-style response can use it" is
  functional form, not representation. In-sample, a free function of X (the
  group mean) is almost as good as the exact ego.
- Fidelity translates into task error but not one-to-one: MLP's 0.358
  fidelity RMSE costs only +0.026 task RMSE over the teacher (0.6551 vs
  0.6295), whereas LINEAR's 0.618 fidelity costs +0.140 (0.7700) and
  SHARED-ALL's 0.798 costs +0.310 (0.9397). The whole-graph SN-V reader
  partially averages local errors (90,514 Train / 11,467 Valid roots),
  but the residual bias still reaches the task prediction.
- The frozen teacher's own Train task RMSE is 0.129; every probe's Train task
  RMSE is far above that (LINEAR 0.647, MLP 0.321, SHARED-ALL 0.844), so none of
  them reproduces the teacher on the data it was fitted on — these are
  approximations of the local function, not clones.

## 6. What SHARED-ALL actually added in coverage

Real 1–5-node rooted instances (node set, root counted once, root distance ≤ 2
inside the structure), Train:

| k | this round | old dictionary roles | distinct rooted attribute types | covered by old dictionary | new types |
|---:|---:|---:|---:|---:|---:|
| 1 | 90,514 | 90,514 | 28 | 28 | 0 |
| 2 | 197,122 | 196,750 | 262 | 168 | 94 |
| 3 | 415,002 | 358,680 | 2,040 | 364 | 1,676 |
| 4 | 491,626 | 261,924 | 8,143 | 286 | 7,857 |
| 5 | 469,306 | 126,046 | 20,635 | 172 | 20,463 |
| **Σ** | **1,663,570** | **1,033,914** | **31,108** | **1,018** | **30,090** |

So the round adds **+629,656 rooted real instances (+60.9 %)** and 30,090
distinct rooted attribute combinations that the 501-type dictionary never
contained (the 1,018 covered types are exactly the 1,018 eligible dictionary
roles — a consistency check). Train topology templates cover **all** Valid
instances (`n_instances_unseen_topology = 0` in both splits), so the
"Train completely unseen topology → zero response" branch never fires here;
it is implemented and reported but has no instances.

Instances per root (mean / max): k=1 1.0/1, k=2 2.18/4, k=3 4.58/14,
k=4 5.43/35, k=5 5.18/69; the frozen Train-only scales are
`s = [1.000, 2.289, 4.968, 6.639, 7.486]`.

## 7. Failure cases (SHARED-ALL, Valid)

Selection: largest standardised response residual, one per exact rooted-ego
class; controls are the best-fit 30 % with an ego size within ±2 of a selected
case, one per distinct ego class. Full records (attributes, complete induced
topology, teacher response, all three probes' responses and errors, single-root
teacher swap) are in `analysis/failure_cases.json`.

| # | row / atom | ego k (root pos) | X group size Valid / Train | X collides across egos | old roles | SHARED inst. | resid | err L / M / S | graph-Δ on teacher swap |
|---:|---|---|---:|---:|---:|---:|---:|---|---:|
| W1 | 1330 / 3 | 7 (3) | 1 / 0 | no | 2 | 20 | 51.98 | 18.0 / 13.6 / 22.6 | 2.03 |
| W2 | 1425 / 12 | 6 (2) | 1 / 1 | yes | 1 | 23 | 51.27 | 1.07 / 1.07 / 23.8 | 0.40 |
| W3 | 1330 / 4 | 8 (2) | 1 / 0 | no | 12 | 32 | 43.42 | 18.3 / 21.5 / 22.1 | 1.85 |
| W4 | 1212 / 19 | 6 (3) | 1 / 1 | no | 8 | 19 | 33.76 | 8.83 / 1.51 / 17.9 | 1.43 |
| W5 | 1397 / 91 | 4 (2) | 2 / 21 | no | 4 | 6 | 25.70 | 3.82 / 0.24 / 17.7 | 0.06 |
| W6 | 1425 / 15 | 5 (4) | 8 / 17 | yes | 1 | 9 | 25.20 | 13.6 / 13.4 / 17.7 | 0.41 |
| W7 | 1375 / 5 | 9 (2) | 1 / 1 | yes | 18 | 42 | 23.03 | 10.9 / 4.84 / 16.0 | 0.45 |
| W8 | 1759 / 2 | 9 (2) | 1 / 12 | yes | 17 | 42 | 20.78 | 11.6 / 1.19 / 15.6 | 0.45 |
| W9 | 1179 / 15 | 8 (2) | 1 / 1 | no | 15 | 32 | 20.50 | 10.9 / 0.99 / 16.2 | 0.31 |
| W10 | 1436 / 15 | 9 (5) | 2 / 8 | no | 33 | 42 | 20.05 | 14.2 / 0.59 / 16.5 | 0.36 |
| C1 | 1689 / 23 | 6 (3) | 64 / 574 | no | 14 | 14 | 0.007 | 0.31 / 0.05 / 0.35 | 0.01 |
| C2 | 1844 / 38 | 5 (3) | 14 / 244 | no | 6 | 9 | 0.011 | 0.23 / 0.24 / 0.40 | 0.01 |
| C3 | 1294 / 13 | 5 (3) | 63 / 528 | yes | 6 | 9 | 0.016 | 0.00 / 0.11 / 0.47 | 0.01 |
| C4 | 1521 / 2 | 5 (2) | 63 / 528 | yes | 6 | 9 | 0.016 | 0.00 / 0.11 / 0.47 | 0.00 |
| C5 | 1704 / 35 | 5 (2) | 63 / 528 | yes | 6 | 9 | 0.016 | 0.00 / 0.11 / 0.47 | 0.01 |

Summary of the ten worst: 8/10 have an ego of **≥6 atoms** (SHARED-ALL only sees
≤5-node windows), 7/10 are X-group **singletons in Valid**, 4/10 are in X groups
that provably merge different egos, 7/10 still receive ≥20 real rooted
instances, and 3/10 have ≤2 old-dictionary roles. Their motifs are *large,
substituted environments*: aromatic/heteroatom rings with ester/amide-like
`bond_class 3` side chains and long aliphatic chains (e.g. W1: a `c02` chain
with a `b0–b0–b0` backbone branching into `c03` atoms plus one `b1` and two
`b3` bonds). The well-fit controls are **small, high-support motifs** in X
groups with hundreds of Train atoms. In other words, the failures are
low-support/large-radius environments where a topology-only shared function is
dominated by its frequent realisations, not cases where the response
information was missing from X (8/10 are not X collisions).

Interventions: swapping the SHARED-ALL response of the single worst root for the
teacher's changes that molecule's whole-graph prediction by 0.06–2.03 (median
0.43); swapping all 15 selected roots moves Valid fidelity from 0.7982 to
0.7829 and task RMSE from 0.9397 to 0.9318 — a real but small improvement, i.e.
the selected roots are not the only source of whole-graph error.

## 8. Minimal checks

`analysis/checks_train.json`, all passing:

- teacher replay, stored-prediction replay and alignment (pointer/row-id);
- SHARED-ALL instances: induced topology, internal distance ≤2, root at slot 0,
  one (node set, root) counted once (0 bad / 4,000 sampled per split, 0
  duplicates in 1.66 M Train / 214 k Valid instances);
- response invariant under atom relabeling (max abs diff 1.2e-7 on 12 graphs);
- every learned parameter has finite gradients and a changed state;
- cache-array audit shows only RAW atom/bond identity, topology templates and
  Train-only instance-count scales reach the operator (no Global, no derived
  descriptor, no molecule id or atom index);
- Official Test not accessed.

## 9. Cost

| stage | GPU s | CPU s |
|---|---:|---:|
| prep (teacher forward + audit + enumeration) | 0.83 | 52.4 |
| timing precheck (2 epochs × 2 probes) | 44.5 | 0 |
| train run #1 (superseded by a checker fix) | 233.4 | 3.5 |
| train run #2 (reported) | 231.6 | 3.9 |
| post (failure cases from saved predictions) | 0 | 0 |
| **total** | **510.4 s = 0.1418 A100·h** | **59.8 s** |

The timing precheck extrapolated 0.167 A100·h for the full two-probe schedule:
above the 0.15 target, inside the 0.30 hard cap, so the run proceeded without
changing the schedule. The final total (0.1418 h) is under the target because
the precheck over-estimated the per-epoch cost.

## 10. Answers to the required questions

1. **How large is the empirical response limitation of the role counts?**
   In-sample, X's exact-vector grouping explains 96.47 % (Train) / 96.69 %
   (Valid) of the four-dimensional teacher response variance, and 96.34 % /
   96.03 % on duplicated groups only; `E_X = 1.91 / 1.71` against a per-atom
   response variance of 53.95 / 51.54. That residual is entirely explained by X
   merging distinct complete rooted egos (the conditional error given the exact
   ego is ~1e-13): 41.6 % of Train and 30.7 % of Valid atoms live in such X
   groups. The representation is therefore a lossy but strong compression, and
   the "collision" part of SRR-v0 is a *structural* collision, not noise.
2. **Can LINEAR fit the existing GNN's local computation?** Partly. It explains
   82.1 % of Train and 78.4 % of Valid response variance, with every channel
   above 0.72, but the whole-graph effect is much worse than the teacher
   (fidelity 0.618, task 0.770). A single shared linear response over 1,018
   counts captures the bulk direction of the local function but not enough for
   faithful graph-level prediction.
3. **Does the MLP improve clearly on the same X?** Yes. Valid response R² rises
   from 0.784 to 0.901 (per-channel 0.873–0.917; Train 0.952), and the Valid
   task RMSE drops from 0.770 to 0.655, i.e. within 0.026 of the teacher
   (0.6295). So the original X supports a clearly better *nonlinear* function of
   the same counts; the SRR-v0 linear function was not using what X contains.
4. **Does the SHARED-ALL multilinear slot operator approach the GNN?** Not in
   this run. Valid response R² 0.664 (Train 0.694), fidelity 0.798, task 0.940,
   i.e. clearly below both simpler probes. It is also visibly **not converged**
   (last-5-epoch Train loss improvement 0.0229 = 7.5 % of the current loss), so
   this is an under-optimised result, not evidence about the operator family's
   ceiling.
5. **Does local fit translate to whole-graph fidelity?** Monotonically, yes, but
   sub-linearly and with a task-relevant residual: 0.784 → 0.618, 0.901 → 0.358,
   0.664 → 0.798 (response R² → fidelity RMSE). MLP's local error costs only
   +0.026 task RMSE, LINEAR's costs +0.140, SHARED-ALL's +0.310. Local R² alone
   would have overstated the value of the LINEAR local fit.
6. **What characterises the clearest failures?** Large, low-support rooted
   environments (8/10 of the worst have egos of 6–9 atoms; 7/10 have an X vector
   that is unique in Valid), dominated by substituted rings and
   ester/amide-like `bond_class 3` side chains, where a topology-only shared
   function is pulled towards its frequent realisations. The good controls are
   small high-support motifs (X groups with 14–64 Valid and 244–574 Train
   atoms). 7/10 failures still had ≥20 real rooted instances, so *instance
   count* is not the missing factor.
7. **Is a formal end-to-end follow-up worth it?** Only narrowly, and not for
   SHARED-ALL as implemented. The strong exploratory signal is that the same
   frozen X becomes a much better local approximation with a nonlinear map
   (MLP: 0.901 Valid R², 0.655 task RMSE vs teacher 0.6295), which is the
   opposite of the SRR-v0 conclusion that the role-count representation is
   exhausted. SHARED-ALL needs a convergence study before it can be judged, and
   its only-run-budget failure does not justify an end-to-end investment yet.
8. **What remains indistinguishable?** (a) SHARED-ALL changes parameter sharing
   *and* instance coverage simultaneously — this round cannot attribute its
   result to either. (b) Its negative result is confounded by optimisation
   state, rank 16, the 1/s_k scale and 30 epochs. (c) The exact-ego-conditioned
   zero error is a property of *this* teacher's local function on *this* data;
   nothing here says a task-predictive function must be ego-local. (d) The
   MLP's advantage over LINEAR is a *function-class* effect and may or may not
   survive end-to-end task training or a different X scaling; no label was used
   to fit or select any probe, so the comparison says nothing about task fit
   beyond the frozen reader. (e) The audit's 96 % ceiling is in-sample; the
   Train-group-mean transfer number (0.938 / 0.866) is the honest out-of-sample
   version and depends on how often Valid X is seen (92.1 %).

## 11. Limits and confounds

- One seed, one teacher checkpoint, one dataset (MolLipo Train/Valid), 30
  epochs, no early stopping, no hyper-parameter or rank search — by design.
- SHARED-ALL is not converged; its numbers must not be read as a capacity limit.
  Its progress per epoch is steady, so a longer run would change the conclusion
  in an unknown direction.
- The 5-node instance cap cannot express environments with diameter >2 around
  the root beyond radius 2; 8/10 failure cases are exactly of this kind. This is
  a scope limit of the frozen design, not a bug (the radius-2 root rule is
  inherited from SRR-v0).
- The audit's "same X, different ego" fraction is a statement about *this*
  corpus's realisation of X, not about the dictionary definition in general.
- Whole-graph fidelity is measured against the teacher's own prediction, and the
  task column is descriptive only; no probe was selected on either.

## 12. Deviations and infrastructure notes

1. Commits `0a58b732`, `53f99de3`, `95853b2f` fixed inherited import paths, a
   float32 batch-composition tolerance (1e-7 → 1e-5, actual differences ~1e-6)
   and the replay metric (the reference 0.629515 is the *task* RMSE, not the
   replay-to-stored difference). Each of these runs aborted before writing a
   cache or a result; no scientific definition changed.
2. Commit `a6781d37` added `template_aut_pair` to the input-whitelist audit and
   added optimisation-status reporting plus the curve figure; the first train
   run (`…225113`) was therefore superseded by `…230015`. Both runs are in the
   cost ledger and their metrics agree to 8 digits.
3. Failure-case artefact: commit `617e629a` fixed a Valid-local vs global atom
   index mix-up in the failure-case *reporting code only* (X-group sizes and ego
   classes). The corrected artifact was rebuilt on the saved predictions by the
   `post` stage; no probe prediction or metric changed.
4. The remote `res` checkout carried untracked copies of earlier rounds'
   generated artifacts that blocked `rr deploy` (git refused to overwrite them).
   They were moved to `/home/hxy/cy/rr-untracked-backup/` (never deleted) and the
   tracked tree was restored to the deployed commit before each deploy. No
   tracked file was edited remotely.

## 13. Reproduction

```bash
# local tests
uv run pytest -q tracks/structural-sufficiency/shared_slot_operator_pilot_v0/tests
# frozen prep (teacher cache + audit + SHARED-ALL instances)
python tracks/structural-sufficiency/shared_slot_operator_pilot_v0/code/sso_run.py prep --device cuda:0
# 2-epoch timing precheck
python .../sso_run.py timing --device cuda:0
# three probes + evaluation
python .../sso_run.py train --device cuda:0
# failure-case artefact from saved predictions
python .../sso_run.py post --device cuda:0
```

Artefacts: `data/teacher_z_v1.npz`, `data/x_ego_audit_v1.npz`,
`data/shared_all_v1.npz`, `analysis/{teacher_replay,x_audit,shared_all,timing,
results,main_table,checks_train,failure_cases,stage_ledger}.json|csv`,
`results/{LINEAR,MLP,SHARED-ALL}_s0/{run.json,curve.csv,predictions.npz,
parameters.npz}`, `results/TEACHER_reference/run.json`,
`figures/training_curves.png`.

Note on one artefact label: `analysis/results.json` →
`probe_details.MLP.state` contains the literal string
`"saved in results/MLP_s0/state.npz"`. The tensors are in fact stored in
`results/MLP_s0/parameters.npz` (the file listed above), and
`probe_details.MLP.state_sha256` matches exactly those tensors. The string is a
cosmetic pointer written by the run; no artefact was edited after the run.

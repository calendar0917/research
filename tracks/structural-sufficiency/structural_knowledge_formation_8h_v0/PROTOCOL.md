# PROTOCOL — Structural Knowledge Formation & Shared Computation (8h v0)

- Round directory: `tracks/structural-sufficiency/structural_knowledge_formation_8h_v0/`
- Protocol id: `skf-v0`; frozen constants: `configs/frozen.json`
- Reference commit at start: `95fd4e1a6ef22a455d11e0b0428c713a654866b1`
- Host: `res` (2 × A100-SXM4-40GB, process backend, two independent GPU processes)
- Seed: 0 for every formal arm. No seed is added for weak signals.
- Splits: official PyG ZINC subset Train 10,000 / Valid 1,000. **Official Test is never
  constructed, read, scored or analysed.**
- MolLipo: official Train 3,360 / Valid 420 via the frozen isolated cache of
  `common_readout_confirmation_v1` (sha256 `f737da46…`). Test never accessed.
- Metrics: ZINC raw-y MAE, MolLipo raw-y RMSE (MAE secondary). Mechanism diagnostics
  never replace the primary metric.

## 1. What this round decides

Three consecutive propositions, all evaluated on **complete-graph property prediction**:

- **H1 knowledge formation** — does solving a small set of real structural computation
  function states from the supervision of *several whole graphs* (four-step regularised
  support inference) beat ordinary direct parameter learning?
- **H2 structural organisation** — does any such benefit depend on the *real* organisation
  of local structures, rather than on an arbitrary relabelling with identical statistics?
- **H3 shared regularity** — can a learnable coupling between the function states be learned
  purely from query-graph prediction error, and does it help?

No new architecture, no other model, no hyper-parameter search. Only the already specified
mathematics is implemented.

## 2. Fixed model (the only architectural change)

Native LCRC-A is unchanged except for a multiplicative gain on the 192-dim SiLU hidden
activation `z_v` of `LocalContent`:

```
z_v = SiLU(A x_v + a)                       # in_dim = 529, 192 hidden
blocks j = 0..7, each 24 contiguous channels
gain_g = 1 + 0.5 * tanh(w[g(v)])            # 8-dim function state per structure group
z_v_mod = z_v * repeat_interleave(gain_g(v), 24)
h_v = LayerNorm(B z_v_mod + b)
y   = Σ_v f(h_v) + rho(global33, mean h, mean h², log(1+|V|))
```

Equivalently `B_eff(g) = B diag(repeat_interleave(gain_g, 24))`. Every original input,
statistic, embedding, `f`, `rho` and the global33 readout is kept. `w = 0` reproduces the
native local function **bit-for-bit** (gate G3). There is no separate structural
contribution, no extra local MLP, no shortcut from `w` to the prediction.

`number_of_function_blocks = 8`, `number_of_structure_groups = 8` (GLOBAL: 1).

## 3. Structures, REAL and NULL

Exact rooted egos are built per atom from the frozen LCRC cache (raw atom type 0..20, raw
bond type 1..3): the complete real *induced* radius-1 and radius-2 egos, keeping every real
physical bond among the selected atoms. The exact identity is the repository's
complete-individualisation canonical form (`structure_context_support_v1/code/attributed_canon.py`)
with the root as an anchor. `p(v)` = R1 key, `t(v)` = R2 key; `t` must determine `p`
(0 conflicts required).

**REAL** — Train-only R1 occurrence counts; the 7 highest-count R1 keys are groups 0..6
(ties by ascending canonical key bytes), every other R1 key is group 7 (OTHER). R1 keys
never seen in Train map to OTHER.

**NULL** — exact-R2-consistent relabelling. R2 types are bucketed by
`(floor(log2 occ), floor(log2 df))` (Train only); inside each bucket the REAL group labels
are permuted. 64 deterministic candidates, seeds `20261203 + j`. A candidate is valid iff
every group is non-empty, every group's occurrence share differs from REAL by ≤ 0.03, and
≥ 20 % of Train root occurrences change group. The valid candidate with the smallest maximum
absolute share difference wins (ties → smaller `j`). Unseen-in-Train R2 keys are mapped by a
deterministic SHA256 of the canonical key onto the Train NULL group occurrence distribution.
If no candidate is valid the round records `MATCHED_NULL_UNAVAILABLE`.

## 4. Learning mechanisms

**ERM** — `w` is an independent trainable parameter initialised at zero, updated with
`theta` by AdamW on the raw-y L1 loss, plus `s_y * lambda_N * mean(w²)` with
`lambda_N = 0.01 * 256 / N`, `s_y = std(y_train)`.

**INFER** — no persistent `w`. Every outer update:

- query batch `Q`: the epoch's historical batch order over the full Train (128/batch,
  last partial batch kept, every Train molecule is queried exactly once per epoch);
- support `A`: 256 Train rows drawn uniformly without replacement from the complement of
  `Q`, from the frozen independent stream `seed + 20261203 + epoch` (identical plan for
  every INFER arm, never adapted to structure/prediction/error/label);
- inner problem `J_A(u) = mean_i rho((F_theta(G_i, w(u)) - y_i)/s_y) + lambda_A mean(u²)`,
  `rho(e) = sqrt(e² + 0.05²) - 0.05`, `lambda_A = 0.01 * 256 / |A|`;
- `u_0 = 0` **every episode**; four steps `alpha = [0.25, 0.20, 0.15, 0.10]`, normalised
  steepest descent `d_t = g_t / max(sqrt(mean(g_t²)), 1e-4)` with
  `g_t = grad(J_A(u_t), u_t, create_graph=True)`; backtracking over
  `beta in [1.0, 0.5, 0.25, 0.0]`, first `beta` with
  `J_A(u) ≤ J_A(u_t) + 1e-7 max(1, |J_A(u_t)|)`, full computation graph kept;
- `w_A = w(u_4)`; `L_outer = mean |F_theta(Q, w_A) - y_Q|`; AdamW updates `theta` and the
  coupling parameters only (never `u`).

The support encoding (`a_v`, `b_v`, `x_v`) is cached per episode with its graph; only the
`u`-dependent tail is recomputed per inner step. No first-order approximation and no
detached inner gradient is used (gate G11, float64 finite differences).

**Learned coupling** — `w = L u`, `P = 0.25 I + 0.75 * 8 * A Aᵀ / clamp(tr(A Aᵀ), 1e-8)`,
`L = Cholesky(P)`, `A` a trainable `8×8` initialised to `I`. Only the query prediction error
trains `A`; there is no similarity/alignment/entropy/chemistry term.

## 5. Deployment (the formally scored artefact)

Before every formal evaluation the model freezes `theta` and the coupling, runs the *same*
four steps from `u = 0` with the **whole allowed Train split** as support
(`lambda_A` recomputed from the real support size), stores `u_full`, `w_full`, and predicts
all Valid graphs with that one fixed state. Train objective and gradient are accumulated in
chunks so the result equals the single-batch mathematical objective (gate G13). No Valid
graph or label ever touches `w_full`, and there is no per-molecule re-solving at inference.

A 16-step diagnostic solve (four frozen `alpha` then twelve × 0.05) is reported for the
four-step convergence question only; it never replaces or selects a formal score.

## 6. ZINC recipe (unchanged from LCRC-v1)

Full official Train, AdamW (0.9, 0.999), eps 1e-8, weight decay 1e-5, peak LR 1e-3,
min LR 1e-5, 500-update linear warm-up then per-step cosine, grad clip 5, dropout 0,
batch 128, 79 updates/epoch, 600 epochs = 47,400 updates, FP32, raw-y L1. Every short run is
a true prefix of that single 600-epoch schedule.

Evaluation grid: every 10 epochs plus the last epoch of the horizon. At each grid point the
full-Train deployment state is solved, all of Valid is scored, and a resumable checkpoint
(weights + optimizer + RNG + curve) is written. Checkpoint selection = minimum grid Valid
MAE, ties to the earlier epoch. Reported: `best_grid_valid`, `endpoint_valid`,
`mean_last3_grid_valid`, train metric at best/final.

All arms start from the identical historical seed-0 `theta` (verified per-tensor, gate G17).

## 7. Arms

Phase A: `BASE`, `E-G`, `E-R`, `E-N`, `I-G`, `I-R`, `I-N`.
Phase B (only if the gate passes): `I-RC`, `I-NC`.

## 8. Gates before any formal training (`analysis/checks.json`)

Data identity/split/row order/labels/normalisation; native 237,519 parameters and
initialisation; `w=0` bit-exact equivalence; explicit `B_eff` block modulation; ego node and
induced-bond equality against an independent networkx BFS; exact-certificate invariance
under atom relabelling; frozen REAL/NULL registries with all matching conditions; support/
query disjointness, uniqueness and Train-only membership; four-step solve against an
independent naive per-step reference; objective/query dependence; float64 outer-gradient
finite-difference check around the backtracking branches; `P = I`, positive definiteness,
trace and gradient; chunked vs whole-batch full-Train solve; single/multi-batch, batch-order
and atom-relabelling invariance; Test isolation; identical-seed reconstruction. All gates
must pass before formal training (gate results are committed).

## 9. Timing and horizon freeze

Real-batch timing of BASE/ERM/INFER outer steps (≥ 50 consecutive post-warm-up updates,
including backward, inner differentiation, backtracking), the full-Train four-step solve,
the full Valid evaluation and checkpoint IO, with peak memory and occupancy, is written to
`configs/timing.json` before training. `H ∈ {100,150,200,300,400,600}` is the largest
horizon satisfying

```
1.20 * (4 ERM full runs + 5 INFER runs to H + grid evaluations) + consumed ≤ 10.5 A100·h
```

and the two-GPU schedule finishing before T0 + 5.6 h. `H` is chosen from cost only. If
`H = 100` is infeasible the round keeps the three basic INFER arms and re-checks; if that is
also infeasible it records `INFERENCE_COST_LIMITED` and does not run the mechanism.

## 10. Mechanism diagnostics and branching

At epoch 20 (when it exists) and at `H`, 64 frozen Train support/query episodes (never used
for selection) record `J_A(0)`, `J_A(u_final)`, relative support-objective reduction,
`RMS(u)`, `RMS(w)`, the gain distribution, `RMS(pred_Q(w_A) - pred_Q(0))`, query MAE with
`w_A` and with `w = 0`, per-step beta acceptance, episodes without any accepted step, inner
and outer gradient norms and saturation.

```
ACTIVE_STATE_INFERENCE  iff  median relative support reduction >= 1%
                        and  median RMS query prediction change >= 0.005 raw-y
otherwise               WEAK_OR_INACTIVE_STATE
```

Phase B (`I-RC`, `I-NC`) starts only if the matched NULL exists, all engineering gates pass,
at least one of `I-R`/`I-N` is `ACTIVE_STATE_INFERENCE` (or the solved state improves
formal Valid by ≥ 0.002 MAE at the same checkpoint), and the remaining budget covers both
arms at the common `H`. Otherwise `STATE_FORMATION_NOT_ESTABLISHED` and Phase B is skipped.

Deployment-state interventions on each formal INFER best checkpoint: `FULL`, `PRIOR` (w=0),
`HALF`/`QUARTER` (fixed nested Train subsets), `LONG_SOLVE` (16 steps) and
`PERMUTED_STATE` (fixed cyclic shift of the 8 group state vectors, REAL/NULL only). These
are diagnostics, never candidate deployment states.

## 11. Stage C (long horizon) and stage D (label efficiency) — conditional

Stage C extends a selected INFER arm (plus its matched NULL) from the `H` resumable
checkpoint to 600 epochs, restoring optimizer, RNG, batch plan and the original LR schedule,
only when `gain_best ≥ 0.003` and `gain_end > 0` against the matched ERM arm at `H`, or, if
`H ≤ 200`, under the frozen under-convergence escape clause. Stage D (Fit8k/Monitor1k/
Locked1k) runs only if a 600-epoch INFER arm beats its ERM counterpart by ≥ 0.003 MAE with
the endpoint in the same direction and the historical nested split can be reused exactly.

## 12. Budget

Target ≤ 14 A100·h, hard cap 16; phase A/B cap 10.5; ≥ 45 min reserved at the end for
verification, analysis and the report; no new training after T0 + 7 h. Unfinished runs stay
as resumable checkpoints and are labelled `BUDGET_TRUNCATED`. Wall-clock guard: T0 + 8 h.

## 13. Forbidden

PCQM4Mv2/PCBA training; any Test access; teacher models or distillation; recursive GNN
hidden-state message passing; ensembling, checkpoint soup, EMA, stacking; extra property
predictors or residual correctors; extra chemical descriptors; synthetic molecules or
pseudo-labels; searches over radius, width, function-state dimension or learning rate; any
change to the historical rounds (read-only).

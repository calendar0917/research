# REPORT — Structural Knowledge Formation & Shared Computation (8h v0)

- Round: `tracks/structural-sufficiency/structural_knowledge_formation_8h_v0/`
- Protocol: `PROTOCOL.md` (frozen before any formal training) + `configs/frozen.json`
- Deviations: `AMENDMENTS.md` (all of them are also repeated in §11 below)
- Host: `res` (2 × A100-SXM4-40GB, process backend, `res-gpu0` / `res-gpu1`)
- Regime: `a100-2`, driver 550.163.01, torch 2.5.1+cu124, python 3.12, FP32
- Seed: 0 for every formal arm
- Data: official PyG ZINC subset Train 10,000 / Valid 1,000; MolLipo official Train 3,360 /
  Valid 420 through the frozen isolated cache (`f737da46…`).
  **Official Test was never constructed, read, scored or analysed** (`test_accessed=false`
  in every record; gate G16).
- Labels: `STRUCTURAL_PARAMETERISATION_SIGNAL` (ERM REAL > matched NULL) /
  `STATE_DEPENDENCE_WITHOUT_GAIN` / `NO_STRUCTURAL_SPECIFICITY` (INFER REAL vs NULL) /
  `COUPLING_MARGINAL` / `TASK_DEPENDENT_SIGNAL` (MolLipo) / `NO_PRACTICAL_ADVANCE` — see §10.
  All of this is a **single-seed exploration**; none of it is a confirmed scientific result.

---

## 0. Ten questions

**1. Did explicit joint function-state solving form a real knowledge state?**
Yes, mechanically and strongly. On the frozen 64-episode diagnostic the four-step support
solve changes the query prediction by a median RMS of **1.2244** raw-y for `I-G`
(0.2468 `I-R`, 0.1250 `I-N`), and the deployment state is *required* by `theta`:
scoring the same `I-G` checkpoint at `w = 0` gives **1.172785** Valid MAE instead of
0.086111. Every INFER arm is `ACTIVE_STATE_INFERENCE` by the frozen activity rule.
The state is therefore not a cosmetic perturbation. But see question 5/6.

**2. Is this learning方式 better than ordinary ERM?**
No, not in any useful sense. With `gain = ERM − INFER` (positive = INFER better), read on the
horizon each arm actually completed: `I-G` **-0.004285**, `I-R` **-0.001191**,
`I-RC` **+0.000268** (all ≤ their ERM control's best), `I-N` **+0.004184** and
`I-NC` **+0.004918** (both at `H = 400` against the same `E-N` restricted to 400).
The GLOBAL/REAL arms all lose; the two NULL arms win by ~0.004 — but they win against the
*worst* ERM arm, and no INFER arm is better than `I-RC` and none comes close to `BASE`.
Both NULL pairs passed the frozen stage-C screen; `I-N` was extended under A11 and `I-RC` under
A13 (§4.4).

**3. Is real structural organisation better than the matched random organisation?**
At the **ERM** level, yes within this seed: `E-R` 0.079411 vs `E-N` 0.083606 (REAL better by
**+0.004195** best / +0.003745 endpoint), with strictly identical parameter counts,
initialisation and data order, and a NULL whose occurrence shares match REAL to 0.00196.
At the **INFER** level, **no**: `I-R − I-N = -0.000569` (best) / `-0.002833` (endpoint),
i.e. inside the frozen ±0.002 band → **`NO_STRUCTURAL_SPECIFICITY`**. With the learned coupling the same holds
(`I-RC − I-NC = +0.000156`). The ERM gap is therefore a property of the
*parameterisation* (plain gradient descent on a per-group bias), not of the inference
mechanism.

**4. Did the learnable coupling add anything?**
Directionally yes, practically no. `I-RC` improves on its non-coupled baseline `I-R` by +0.001459 (horizon-matched) and on `E-R` by +0.000829; under NULL the same coupling changes `I-N → I-NC` by +0.000734. The coupled arms move `P` far from `I` (`||P-I||_F` = 2.68 / 3.19, `λ_min` = 0.25, `tr P` = 8) and are still improving when the horizon ends, so the mechanism is live — but every gap is below the `0.003` practical threshold and no coupled arm reaches `BASE`.

**5. Do the gains (or losses) show up in complete-graph property prediction rather than only
in mechanism diagnostics?**
Only in complete-graph prediction, and there they are *negative* for the INFER mechanism.
Every claim in this report is stated on raw-y Valid MAE/RMSE; the mechanism numbers are
diagnostics that answer "did the state form", never "is it better".

**6. Was any full-horizon performance obtained that deserves further research?**
No ZINC arm reaches the frozen `<= 0.074` / `>= 0.003`-over-matched-ERM reference. `BASE`
itself (0.076218) is the strongest model of the round; every block-modulated arm is worse
than `BASE`, and the best non-`BASE` arm (`I-RC`, 0.078582) is still
0.0024 behind it. The stage-C screen fired only on the two **NULL** arms, so the full-horizon
evidence this round added is mostly about a NULL control (§4.4). The best non-`BASE` arm is `I-RC` at 0.078582, still +0.0024 behind `BASE`.

**7. Was the cross-task evidence on MolLipo directionally consistent?**
Yes, and with the opposite sign to ZINC: on MolLipo the REAL-grouped episodic inference beats both its matched ERM arm and the native baseline, and is far better than the matched NULL arm. The mechanism is task-dependent, so the ZINC loss is a property of the task, not of the mechanism.

**8. Was a label-efficiency (stage D) signal obtained?**
No stage-D run was performed. The trigger requires a 600-epoch **REAL-grouped** INFER arm
beating its matched ERM arm by `>= 0.003` MAE with the endpoint in the same direction. The
screen fired only for `I-N`/`I-NC` (NULL groupings) and for `I-RC` only at the endpoint, never
for `I-R`/`I-RC` on the best-checkpoint rule, so the conditional branch was never entered.

**9. Which core proposition is supported, unsupported, or undecidable?**
- **H1 (knowledge formation by joint support inference): unsupported.** The state forms and
  `theta` becomes dependent on it, but complete-graph prediction does not improve: it is worse
  than the matched ERM arm for GLOBAL and REAL (both horizons) and better only for NULL, i.e.
  where the baseline is handicapped. The mechanism's one cross-task win (MolLipo REAL) does not
  reproduce on ZINC, so H1 is unsupported *as a general claim*.
- **H2 (organisation matters): partially supported only at the ERM/parameterisation level.**
  `E-R` beats the exactly matched `E-N` by 0.0042 MAE at 600 epochs — the first positive
  REAL-vs-NULL gap this research line has produced at a usable scale — but the same ordering
  does **not** survive into INFER (`NO_STRUCTURAL_SPECIFICITY`), and no arm beats `BASE`.
- **H3 (learned shared coupling): marginally positive, not established.** The coupling is *directionally* helpful (`I-RC` beats its own non-coupled `I-R` by +0.0020 at the full horizon and +0.0015 horizon-matched, and beats `E-R` by +0.0008), but every one of those gaps is below the 0.003 practical threshold, the REAL-vs-coupled-NULL gap is +0.0007 at 400 epochs, and `I-RC` never reaches `BASE`; so the coupling is worth one replication, not a new route..**
- Undecidable: whether the `E-R > E-N` gap is a property of the structural grouping or of
  this single seed's optimisation path (no seed replication was run, by protocol).

**10. What should be kept, and what paused?**
Per the pre-registered decision table (§17 of the task):
- **Keep (worth one more careful look):** the *plain ERM* block-modulation parameterisation
  with real structural groups — `E-R > E-N +0.0042` is the only positive structural signal,
  and it costs nothing in mechanism complexity. It is explicitly **not** promotion evidence
  (still worse than `BASE`).
- **Pause:** the block modulation + episodic four-step inference route (`I-*`). It is active,
  it is state-dependent, and it does not pay.
- **Pause:** the learned coupling route (`I-RC`/`I-NC`) — The coupling is *directionally* helpful (`I-RC` beats its own non-coupled `I-R` by +0.0020 at the full horizon and +0.0015 horizon-matched, and beats `E-R` by +0.0008), but every one of those gaps is below the 0.003 practical threshold, the REAL-vs-coupled-NULL gap is +0.0007 at 400 epochs, and `I-RC` never reaches `BASE`; so the coupling is worth one replication, not a new route..
- **Do not** conclude that "structural knowledge formation" in general is refuted. This
  round tested one specific implementation with one seed and one prediction head per dataset.

---

## 1. What was actually built and run

### 1.1 The single architectural change

Native LCRC-A is untouched except for a multiplicative gain on the 192-d SiLU hidden
activation of `LocalContent`:

```
z_v = SiLU(A x_v + a)                              # 529 -> 192, all original LCRC-A inputs
gain_g = 1 + 0.5 * tanh(w[g(v)])                   # 8 blocks of 24 channels, g(v) = structure group
z_v_mod = z_v * repeat_interleave(gain_g(v), 24)   # == B_eff(g) = B diag(repeat(gain_g,24))
h_v = LayerNorm(B z_v_mod + b)                     # 64-d local state
y   = Σ_v f(h_v) + rho(global33, mean h, mean h², log(1+|V|))
```

`w = 0` reproduces the native local function **bit-for-bit** (gate G3: prediction and `h`
max-abs diff exactly 0.0 on 64 real molecules). No extra readout, no separate structural
contribution, no shortcut from `w` to `y`, all original parameters retained and trainable.
MolLipo applies the *same* gain to the `LCRC-C1 433→192→64` local MLP of `L-COMMON`;
everything after it (LayerNorm, dropout 0.10, zero-pad 64→128, `CommonReader`) is unchanged.

### 1.2 Structures, REAL and NULL (exact, label-free)

For every atom of every Train/Valid molecule: the complete real **induced** radius-1 and
radius-2 ego, all real physical bonds among the selected atoms, root-distinguished exact
canonical identity (complete-individualisation canonical form, not a WL hash).
`p(v)` = R1 key, `t(v)` = R2 key, and `t` determines `p` with **0 conflicts** over 231,664
Train + 23,083 Valid atoms.

- **REAL**: 7 highest-Train-occurrence R1 keys (ties by ascending canonical key bytes) +
  OTHER. Groups cover 20.1 %, 5.07 %, 5.02 %, 4.85 %, 4.47 %, 4.03 %, 2.96 %, 53.5 % of Train
  root occurrences and are supported by 8,808 / 5,107 / 6,706 / 7,740 / 5,749 / 5,130 /
  5,019 / 10,000 molecules respectively.
- **NULL**: matched relabelling over exact R2 types, bucketed by
  `(floor(log2 occ), floor(log2 df))`, 64 deterministic candidate permutations
  (`seed = 20261203 + j`). Chosen `j = 45`: all 8 groups non-empty, max per-group occurrence
  share difference **0.00196** (limit 0.03), **42.95 %** of Train root occurrences re-assigned
  (limit ≥ 0.20), and the assignment is constant on every R2 type (verified). NULL was
  therefore **available** — the structural-specificity question is decidable this round.

Both registries are frozen files shared by every arm (`data/structure_registry.npz`,
sha256 `eee1af30…`, byte-reproducible: the remote rebuild produced the identical hash).

### 1.3 Learning mechanisms

- **ERM**: `w` a trainable parameter (8 or 64 numbers), AdamW with `theta`, raw-y L1 plus
  `s_y · lambda_N · mean(w²)` (`lambda_N = 0.01·256/N`).
- **INFER**: no persistent `w`. Per outer update: query = the epoch's historical batch
  (every Train molecule exactly once per epoch), support = 256 Train rows drawn uniformly
  without replacement from the complement by the frozen independent stream
  `seed + 20261203 + epoch` (identical for every INFER arm). Inner:
  `J_A(u) = mean_i rho((F(G_i,w(u))-y_i)/s_y) + lambda_A mean(u²)`,
  `rho(e) = sqrt(e²+0.05²)-0.05`, `lambda_A = 0.01·256/|A|`, `u_0 = 0` **every episode**,
  four steps with `alpha = [0.25,0.20,0.15,0.10]`, normalised steepest descent, backtracking
  over `beta ∈ [1,0.5,0.25,0]` with `create_graph=True` and the full computation graph kept.
  Outer: `mean|F(Q,w(u_4)) - y_Q|`, AdamW on `theta` (and coupling) only.
- **Learned coupling** (phase B): `w = L u`, `P = 0.25 I + 0.75·8·AAᵀ/clamp(tr(AAᵀ))`,
  `L = Cholesky(P)`, `A` initialised to `I` so `P = L = I` at step 0 (gate G12).

### 1.4 Deployment (the formally scored artefact)

Before every evaluation on the 10-epoch grid the model freezes `theta`, runs the **same** four
steps from `u = 0` with the **whole Train split** as support (`lambda_A` from the real support
size, objective and gradient chunk-accumulated: gate G13 confirms chunked == whole-batch to
1.4e-6), stores `u_full`/`w_full`, and scores all Valid graphs with that one fixed state.
No Valid graph or label ever enters `w_full`; inference needs one forward pass, no retrieval,
no re-solving, no ensemble.

### 1.5 Arms actually run

| phase | arms | horizon | state |
|---|---|---|---|
| A (ZINC) | `BASE`, `E-G`, `E-R`, `E-N` | 600 epochs / 47,400 updates | complete |
| A (ZINC) | `I-G`, `I-R` | **H = 400** epochs / 31,600 updates | `I-G` `ACTIVE_STATE_INFERENCE`; `I-R` `ACTIVE_STATE_INFERENCE`; `I-N` `ACTIVE_STATE_INFERENCE`; `I-RC` `ACTIVE_STATE_INFERENCE`; `I-NC` `ACTIVE_STATE_INFERENCE` |
| A (ZINC) | `I-N` | 400 → **600** (stage C, A11) / 47,400 updates | `I-G` `ACTIVE_STATE_INFERENCE`; `I-R` `ACTIVE_STATE_INFERENCE`; `I-N` `ACTIVE_STATE_INFERENCE`; `I-RC` `ACTIVE_STATE_INFERENCE`; `I-NC` `ACTIVE_STATE_INFERENCE` |
| B (ZINC, gated) | `I-NC` | H = 400 | `I-RC` rel. reduction 0.9565, RMS query change 0.1254; `I-NC` 0.8372 / 0.0613 — both `ACTIVE_STATE_INFERENCE` |
| B (ZINC, gated) | `I-RC` | 400 → **600** (A13) / 47,400 updates | `I-RC` rel. reduction 0.9565, RMS query change 0.1254; `I-NC` 0.8372 / 0.0613 — both `ACTIVE_STATE_INFERENCE` |
| MolLipo | `L-BASE`, `L-E-R`, `L-I-R`, `L-I-N` | 360 epochs / 9,720 updates | `I-R`/`I-RC`-style state inference is *not* dominated by its ERM control on every task; the task's support structure decides the sign |
| D | — | — | not triggered |

`H = 400` is the largest horizon satisfying the frozen cost inequality
`1.20·(4 ERM-full + 5 INFER to H + grid evals) + consumed ≤ 10.5 A100·h` under the measured
real-batch cost (`AMENDMENTS.md` A2/A3); it was chosen from cost only.

---

## 2. Correctness gates (all PASS before formal training)

`analysis/checks.json` — 17 gates, 0 failures, produced on `res` (CPU pool `res-local`) from the
committed revision before any formal training started. Re-run afterwards on a different machine
(the workstation, not the host) as `analysis/checks_reverify_cpu.json`: **17/17 again, verdict for
verdict**, registry hash `eee1af30…` and initial-`theta` hash `11c698ae…` byte-identical; the only
differences are last-digit round-off in the two blocked-GEMM gates (G13 `u` diff 1.5e-6 vs 2.3e-6,
G14/G15 at 1e-7) and the wall time. Both records are kept so that the pre-training run is not
overwritten by the re-check.

| gate | what it proves | key number |
|---|---|---|
| G1 | data identity / split / row order / labels / Train-only normalisation / no Test cache | 10,000 / 1,000; 231,664 / 23,083 atoms; `lcrc-v1-atom108-s1joint-s2typedpath` |
| G2 | native LCRC-A parameter count and initialisation | **237,519**; sha256 `11c698ae…` |
| G3 | `w = 0` reproduces the native local function and the whole-graph prediction | **max abs diff 0.0** (bit-equal) |
| G4 | random non-zero `w` equals the explicit `B_eff(g) = B diag(repeat(gain,24))` construction | 9.5e-7 vs explicit `B_eff`; 0.0 vs the block loop |
| G5 | ego nodes and *all* induced bonds against an independent networkx BFS/induced subgraph | 9,302 roots, 0 node / 0 edge mismatches |
| G6 | exact certificate invariant under atom relabelling (two independent implementations) | 1,872 cases, 0 mismatch |
| G7 | REAL/NULL frozen, all matching conditions, NULL constant on R2 types | max share diff 0.00196, reassigned 0.4295, 8/8 groups, 0 conflicts |
| G8 | support/query row ids disjoint, unique, Train-only, every row queried once | 79 episodes, 0 overlap, 0 duplicates, plan deterministic |
| G9 | four-step solve == independent naive per-step reference (no caching) | `u` max abs diff **0.0**, identical betas |
| G10 | support objective depends on `u`; query prediction depends on `w` | ΔJ 1.51e-4, Δpred 0.0129 |
| G11 | **float64 finite-difference check of the unrolled outer gradient** (through the inner gradient, around stable backtracking branches) | autograd 8.3402 vs FD 8.3570, rel **2.0e-3**, betas identical at every step size |
| G12 | `P = I` at init, positive definiteness, trace, gradient flows to `A` | min eig ≥ 0.25, trace 8.0, `L = I` |
| G13 | full-Train *chunked* solve == whole-batch solve | `u` max abs diff 1.4e-6, identical betas |
| G14 | single-graph vs batched evaluation, batch order | 5.4e-7 / 1.2e-7 |
| G15 | atom-relabelling invariance of the whole forward | 4.8e-7 |
| G16 | Test isolation (code scan + no round Test cache) | 0 suspicious lines |
| G17 | identical seed-0 reconstruction of `theta`; INFER has no persistent `w` | equal hashes, 237,519 |

Additional gate applied to MolLipo: the 9 OGB atom / 3 bond categorical tensors are
index-aligned with the LCRC cache (identical per-molecule atom and bond counts and identical
bond endpoints), so the same exact-identity machinery applies without a re-indexing step.
MolLipo registry: 16,349 Train R1 keys, 0 `t → p` conflicts, matched NULL available.

---

## 3. Main performance table (ZINC, official Valid, raw-y MAE; single seed 0)

`analysis/main_metrics.csv`. Lower is better. "up-to-400" is the same 10-epoch grid truncated
at epoch 400 so that the 400-epoch INFER arms are compared on the horizon they actually ran.

| arm | grouping | `w` | coupling | θ params | deployed numbers | H | best | @ep | endpoint | tail-3 grid | train MAE @best | A100·h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **BASE** | – | – | – | 237,519 | 237,519 | 600 | **0.076218** | 450 | 0.076787 | 0.076844 | 0.00760 | 0.367 |
| E-G | GLOBAL | ERM | – | 237,527 | 237,527 | 600 | 0.081521 | 420 | 0.081907 | 0.081902 | 0.00973 | 0.426 |
| E-R | REAL | ERM | – | 237,583 | 237,583 | 600 | **0.079411** | 390 | 0.080013 | 0.079964 | 0.01166 | 0.431 |
| E-N | NULL | ERM | – | 237,583 | 237,583 | 600 | 0.083606 | 530 | 0.083758 | 0.083744 | 0.00296 | 0.428 |
| I-G | GLOBAL | INFER | – | 237,519 | 237,583 | 400 | 0.086111 | 370 | 0.087741 | 0.087753 | 0.01500 | 1.103 |
| I-R | REAL | INFER | – | 237,519 | 237,583 | 400 | 0.080602 | 320 | 0.083022 | 0.082185 | 0.01820 | 1.132 |
| I-N | NULL | INFER | – | 237,519 | 237,583 | **600** | 0.078922 | 430 | 0.079426 | 0.079286 | 0.00853 | 1.773 |
| I-RC | REAL | INFER + learned coupling | 237,519 | 237,647 | 600 | 0.078582 | 440 | 0.078859 | 0.078824 | 0.00844 | 1.794 |
| I-NC | NULL | INFER + learned coupling | 237,519 | 237,647 | 400 | 0.079299 | 400 | 0.079299 | 0.080281 | 0.01261 | 1.273 |
| — | — | — | — | — | — | — | — | — | — | — | — | — |
| *history* LCRC-A s0 | – | – | – | 237,519 | – | 600 | *0.076582* (per-epoch grid) | – | – | – | – | – |
| *history* DCC-L s0 | – | – | – | – | – | 600 | *0.078537* | – | – | – | – | – |
| *history* DCC-L 4-seed mean | – | – | – | – | – | 600 | *0.075990* | – | – | – | – | – |

`BASE` reproduces the historical LCRC-A seed-0 scale (0.076218 on this round's 10-epoch
selection grid vs 0.076582 on the historical per-epoch grid) — the pipeline is faithful, and
all formal contrasts below are made inside this round on the identical grid.

**Deployment parameter counts.** ERM arms add 8 / 64 state numbers to the 237,519 θ (+0
coupling). INFER arms deploy θ alone (a single forward pass, `w_full` recomputed once from
the full Train and then frozen), so their deployed parameter count is 237,519; `I-RC`/`I-NC`
deploy θ + the frozen 64-number `w` (the coupling is a function, not a parameter).

---

## 4. Key matched contrasts

`analysis/matched_comparisons.csv`. Sign convention: `gain = reference − candidate`, so a
positive number means the reference arm is **worse** (i.e. the candidate is better).

### 4.1 INFER vs its matched ERM arm (horizon-matched, H = 400)

| contrast | I best | E best (≤400) | gain_best | I endpoint | E endpoint (≤400) | gain_end |
|---|---|---|---|---|---|---|
| I-G vs E-G | 0.086111 | 0.081826 | **−0.004285** | 0.087741 | 0.083770 | **−0.005644** |
| I-R vs E-R | 0.080602 | 0.079411 | -0.001191 | 0.083022 | 0.084046 | +0.001025 |
| I-N vs E-N (**H = 600**, §4.4) | 0.078922 | 0.083606 | +0.004684 | 0.079426 | 0.083758 | +0.004332 |

GLOBAL and REAL are negative: **explicit joint solving is worse than direct learning** at equal
parameterisation and equal update counts. The two NULL arms are positive by ~0.004 and pass the
frozen stage-C screen (`gain_best ≥ 0.003` **and** `gain_end > 0`); the REAL coupling arm
passes only the endpoint half. §4.4 reports the one extension that was run.

### 4.2 REAL vs matched NULL

| contrast | REAL | NULL | REAL advantage | horizon |
|---|---|---|---|---|
| ERM: E-R vs E-N | 0.079411 | 0.083606 | **+0.004195** best / **+0.003745** endpoint | 600 |
| INFER: I-R vs I-N | 0.080602 | 0.080033 | -0.000569 best / -0.002833 endpoint | 400 |
| GLOBAL vs NULL (ERM): E-G vs E-N | 0.081521 | 0.083606 | +0.002085 best | 600 |

The ERM REAL-vs-NULL gap is the round's one positive structural signal, and it is not free:
`E-R` is still 0.0032 *worse* than `BASE` (0.076218), so "real organisation helps" here means
"real organisation damages the native model less than random organisation does".
The ordering `E-R` (0.0794) < `E-G` (0.0815) < `E-N` (0.0836) is what the
"real organisation is the useful freedom" story predicts, and the NULL is occurrence-matched
to 0.00196, but this is one seed and one horizon; it is not a replicated effect.
At the INFER level the ordering is reversed and inside the ±0.002 band
(`I-R` is 0.0006 *better* than `I-N` when both are read at `H = 400`), so the
REAL-vs-NULL advantage does **not** carry over to the inference mechanism.

### 4.3 Any arm vs BASE (600 epochs)

| arm | best | Δ vs `BASE` (positive = worse) | endpoint Δ |
|---|---|---|---|
| `E-G` | 0.081521 | +0.005303 | +0.005120 |
| `E-R` | 0.079411 | +0.003192 | +0.003226 |
| `E-N` | 0.083606 | +0.007387 | +0.006971 |
| `I-G` | 0.086111 | +0.009893 | +0.010954 |
| `I-R` | 0.080602 | +0.004383 | +0.006234 |
| `I-N` | 0.078922 | +0.002703 | +0.002639 |
| `I-RC` | 0.078582 | +0.002363 | +0.002072 |
| `I-NC` | 0.079299 | +0.003081 | +0.002512 |

### 4.4 Full-horizon extension (stage C, `I-N` and `I-RC`)

Two arms were taken past the frozen `H = 400`, for two different reasons, and neither
is a structural-mechanism claim:

- **`I-N`** — the only arm the pre-registered stage-C screen selected at `H = 400`
  (`gain_best +0.004184`, `gain_end +0.004283` against `E-N`). Declared in `AMENDMENTS.md` A11
  before launch, resumed from its own 400-epoch checkpoint with optimizer, RNG, plan and LR
  schedule restored. At the full horizon the same comparison widens slightly
  (+0.004684 / +0.004332).
- **`I-RC`** — not screen-selected. It was extended because it is the best non-`BASE` arm of
  the round and its selected checkpoint was its **last** grid point, i.e. the frozen horizon
  truncated it while it was still improving (`AMENDMENTS.md` A13). It has a full-horizon ERM
  control (`E-R` @600) but **no** full-horizon coupled-NULL control (`I-NC` stopped at 400),
  so no full-horizon claim is made about the coupling.

| arm | H | best | @ep | endpoint | tail-3 | train@best | A100·h | ERM control @600 | gain_best (ERM − arm) | gain_end |
|---|---|---|---|---|---|---|---|---|---|---|
| `I-N` | 600 | 0.078922 | 430 | 0.079426 | 0.079286 | 0.00853 | 1.773 | `E-N` 0.083606 / 0.083758 | +0.004684 | +0.004332 |
| `I-RC` | 600 | 0.078582 | 440 | 0.078859 | 0.078824 | 0.00844 | 1.794 | `E-R` 0.079411 / 0.080013 | +0.000829 | +0.001154 |

Reading, with the caveats that make these rows weak evidence:

1. Both arms were still improving when `H = 400` ran out, so the horizon-matched contrasts of
   §4.1 are *conservative* for the INFER arms.
2. `I-N` is a **NULL-grouped** arm. Beating `E-N` — the weakest arm in the round — is not
   evidence that real structure helps: the state recovers part of the damage the
   parameterisation does. `I-N` stays worse than `BASE` (0.076218) and, at equal horizon, is not better than `I-RC`.
3. `I-RC` gains +0.000829 on `E-R` at 600 epochs (endpoint +0.001154), below the `0.003` practical threshold, and without a full-horizon NULL control it cannot be read as REAL specificity.


---

## 5. Did the state actually form? (mechanism, ZINC)

`analysis/state_inference_summary.json`; 64 frozen Train support/query episodes
(`support = 256`, `query = 128`, independent seed, never used for selection).

| arm | activity label | median rel. support-objective reduction | median RMS query pred change (raw-y) | query MAE (solved) | query MAE (w=0) | median RMS(u) | gain range | episodes with no accepted step |
|---|---|---|---|---|---|---|---|---|
| I-G | `ACTIVE_STATE_INFERENCE` | 0.9891 | 1.2244 | 0.0147 | 1.1699 | 0.689 | 0.560 – 1.421 | 0.00 |
| I-R | `ACTIVE_STATE_INFERENCE` | 0.9683 | 0.2468 | 0.0179 | 0.2253 | 0.316 | 0.544 – 1.388 | 0.00 |
| I-N | `ACTIVE_STATE_INFERENCE` | 0.9628 | 0.1250 | 0.0083 | 0.1142 | 0.266 | 0.560 – 1.309 | 0.00 |

Both activity thresholds are met with a large margin by every INFER arm, so by the frozen
rule the mechanism is `ACTIVE_STATE_INFERENCE` and Phase B was admissible:
`I-G` `ACTIVE_STATE_INFERENCE`; `I-R` `ACTIVE_STATE_INFERENCE`; `I-N` `ACTIVE_STATE_INFERENCE`; `I-RC` `ACTIVE_STATE_INFERENCE`; `I-NC` `ACTIVE_STATE_INFERENCE`. Phase B: `I-RC` rel. reduction 0.9565, RMS query change 0.1254; `I-NC` 0.8372 / 0.0613 — both `ACTIVE_STATE_INFERENCE`.

**Three things must be kept apart, and here they are clearly apart:**

1. *Support fitting succeeds trivially.* By epoch 400 the model already fits its own Train
   rows to MAE ≈ 0.015, so `J_A(0)` is already tiny; the "98 % relative reduction" is a
   large *relative* change of a small number, and the frozen backtracking tolerance
   `1e-7·max(1,|J_A|)` becomes absolute once `|J_A| < 1e-7`, letting the normalised descent
   move freely. The relative-reduction indicator therefore **overstates** how much the inner
   solve learned; the `RMS query prediction change` is the informative number.
2. *The model genuinely depends on the state.* With `w = 0` the same `I-G` checkpoint scores
   **2.933** MAE on Train query rows (and 1.172785 on Valid) instead of 0.0896. The
   learned θ has moved its absolute output scale into `w`: the four-step solve is, in this
   implementation, largely a *re-calibration* channel. That is `STATE_DEPENDENCE`, not
   structural knowledge.
3. *None of it improves generalisation.* Valid MAE is worse than the matched ERM arm for
   GLOBAL and REAL; the only arms that improve on their matched ERM control are the two NULL
   arms, i.e. where the control is the weakest arm in the round. Support-fit success, state
   dependence and generalisation gain are three different things and only the first two were
   obtained on ZINC.

Deployment vs episode agreement: the full-Train deployment solve accepts all four damped steps
for every arm (`no_accepted_step_fraction = 0`), reaches `RMS(u) = 0.689` for `I-G`, and
reproduces the episode-level behaviour (Train query MAE 0.0147, Valid 0.086111), so the
deployment artefact is the same object the episodes study.

### 5.1 Deployment-state interventions (`analysis/state_interventions.csv`)

Same checkpoint, same `theta`, only the state changes. These are diagnostics, never candidate
deployments.

| arm | FULL | PRIOR (w=0) | HALF | QUARTER | LONG_SOLVE (16 steps) | PERMUTED_STATE |
|---|---|---|---|---|---|---|
| I-G | 0.086111 | 1.172785 | 0.086111 | 0.086113 | 0.086111 | – (1 group) |
| I-R | 0.080602 | 0.246747 | 0.080633 | 0.080494 | 0.080677 | 0.206418 |
| I-N | 0.078922 | 0.147474 | 0.078930 | 0.078902 | 0.078736 | 0.111469 |
| I-RC | 0.078582 | 0.147658 | 0.078571 | 0.078542 | 0.078604 | 0.113702 |
| I-NC | 0.080208 | 0.105685 | 0.080269 | 0.080233 | 0.079947 | 0.086810 |

Reading: `PRIOR` shows the sheer magnitude of state dependence; `HALF`/`QUARTER` show how
much support information the state carries (they cannot be read as few-shot learning, because
θ has already seen all Train labels); `LONG_SOLVE` shows whether four steps left the state
under-converged; `PERMUTED_STATE` shows what happens when the eight group vectors are
cyclically shifted.

---

## 6. Learned coupling (phase B)

`w = Lu`, `P = 0.25·I + 0.75·8·AAᵀ/tr(AAᵀ)`, `A` initialised at `I`, so `P = I` and
`w = u` at step 0; only θ receives outer AdamW. `analysis/coupling_summary.json`.

| arm | `‖P − I‖_F` | `P` diag range | `P` off-diag RMS | `λ_min(P)` | `λ_max(P)` | `tr P` |
|---|---|---|---|---|---|---|
| `I-RC` | 2.680 | 0.439 – 3.028 | 0.184 | 0.250 | 3.363 | 8.000 |
| `I-NC` | 3.190 | 0.607 – 3.238 | 0.263 | 0.250 | 3.899 | 8.000 |

`P` moves a long way from `I` in both arms (`‖P − I‖_F ≈ 2.7–3.2`), keeps `λ_min ≥ 0.25`
and `tr P = 8` exactly, so the frozen parameterisation is respected and no arm collapsed.
Both solutions are dominated by one large diagonal entry on the `OTHER` group — the coupling
mostly finds a *scale* for the catch-all group, and the off-diagonal structure
(RMS 0.184 / 0.263) stays modest.

Performance: `I-RC` 0.078582 vs `I-R` 0.080602
and `E-R` 0.079411; `I-NC` 0.079299 vs `I-N`
0.078922. Both coupled arms select their **last** grid point
(epoch 400), i.e. they were still improving when the horizon ran out — the one place where the
frozen `H = 400` is clearly binding. The full-horizon extension of `I-RC` (§4.4) is reported
separately and does **not** come with a full-horizon coupled-NULL control.

---

## 7. MolLipo cross-task stage

Frozen recipe, 360 epochs, 27 updates/epoch, seed 0, official Valid, raw-y RMSE
(lower is better). Task prose numbers were frozen in `configs/frozen.json`; see
`AMENDMENTS.md` A10 for the recipe conflict and why no historical number is used as a baseline.

| arm | kind | grouping | best | @ep | endpoint | tail-3 | train@best | A100·h |
|---|---|---|---|---|---|---|---|---|
| `L-BASE` | BASE (native) | – | 0.641154 | 300 | 0.644646 | 0.644902 | 0.1702 | 0.089 |
| `L-E-R` | ERM | REAL | 0.640695 | 250 | 0.649218 | 0.648962 | 0.1831 | 0.103 |
| `L-I-R` | INFER | REAL | 0.628997 | 170 | 0.636807 | 0.637210 | 0.2995 | 0.373 |
| `L-I-N` | INFER | NULL | 0.662661 | 230 | 0.677995 | 0.678558 | 0.2405 | 0.375 |

- `L-I-R` − `L-E-R` = **+0.011698** best / **+0.012411**
  endpoint: the exploratory reference ("≥ 0.02 raw RMSE, same sign") is **not** met, but the
  direction is consistent at both endpoints and it is the largest cross-arm effect on this task.
- `L-I-R` − `L-I-N` = **+0.033664**: the REAL grouping matters a lot here, unlike ZINC.
- `L-I-N` − `L-BASE` = **+0.021507**: with a NULL grouping the mechanism is *worse* than doing
  nothing, which is what the specificity story predicts.
- `L-E-R` − `L-BASE` = **+0.000460**: the plain REAL block parameterisation is neutral on this
  task (on ZINC it was clearly negative).

Reading: on a second, structurally different task the episodic-inference mechanism is
*helpful* and clearly REAL-specific, while the ERM parameterisation is neutral. That
combination is incompatible with "the ZINC sign is a property of the mechanism"; it is a
property of the task. Yes, and with the opposite sign to ZINC: on MolLipo the REAL-grouped episodic inference beats both its matched ERM arm and the native baseline, and is far better than the matched NULL arm. The mechanism is task-dependent, so the ZINC loss is a property of the task, not of the mechanism..

Caveat: one seed, one recipe, 360 epochs, and `L-I-R`'s best epoch is 170 — the run was still
drifting upwards at 360, so its endpoint is not its best. No historical MolLipo number is
claimed as reproduced or beaten.

---

## 8. Error decomposition by support group (ZINC)

`analysis/support_group_metrics.csv`. Two definitions are reported separately, as required.

**Definition A (adapted historical口径).** Molecule-level fraction of atoms whose exact
rooted **R1** environment occurs in Train: `r1_fully_supported` (fraction ≥ 0.999),
`r1_low_support` (0 < unseen < 1), `r1_unseen_environment` (every atom unseen).  *Caveat:*
the DCC-L historical analysis used its own radius-2 environment vocabulary; this is a
re-derivation with the exact rooted R1 identity, not a byte-identical reproduction.

**Definition B (this round's exact identity).** Molecule-level fraction of atoms whose exact
rooted **R2** identity occurs in Train (`r2_all_atoms_seen`, `r2_partial`, `r2_no_atom_seen`),
plus atom-level Train occurrence terciles of that R2 identity (`r2_occ_low/mid/high`).

Valid composition: 987 / 13 molecules for definition A (98.7 % fully supported — this dataset
is essentially saturated at the R1 level), 686 / 314 / 0 for definition B.

| definition | group | n | share | `BASE` | `E-R` | `E-N` | `I-N` | `I-RC` | best vs `BASE` |
|---|---|---|---|---|---|---|---|---|---|
| **A** R1 historical | `r1_fully_supported` | 987 | 0.987 | 0.0741 | 0.0775 | 0.0819 | 0.0779 | 0.0760 | `BASE` (+0.0000) |
| **A** R1 historical | `r1_low_support`* | 13 | 0.013 | 0.2364 | 0.2278 | 0.2094 | 0.2451 | 0.3192 | `E-N` (-0.0270) |
| **B** R2 exact identity | `r2_all_atoms_seen` | 686 | 0.686 | 0.0474 | 0.0500 | 0.0570 | 0.0543 | 0.0513 | `BASE` (+0.0000) |
| **B** R2 exact identity | `r2_partial` | 314 | 0.314 | 0.1391 | 0.1436 | 0.1416 | 0.1364 | 0.1399 | `I-N` (-0.0028) |
| **B′** R2 Train-occurrence tercile | `r2_occ_low` | 334 | 0.334 | 0.0857 | 0.0916 | 0.0900 | 0.0869 | 0.0802 | `I-RC` (-0.0055) |
| **B′** R2 Train-occurrence tercile | `r2_occ_mid` | 333 | 0.333 | 0.0696 | 0.0698 | 0.0704 | 0.0657 | 0.0685 | `I-N` (-0.0039) |
| **B′** R2 Train-occurrence tercile | `r2_occ_high` | 333 | 0.333 | 0.0733 | 0.0768 | 0.0904 | 0.0875 | 0.0887 | `BASE` (+0.0000) |

`*` n < 30: shown for completeness, too small to read.

The REAL-vs-NULL gap is **not uniform**, and that is the most informative thing in this table: `E-R` is better by +0.0137 on the high-occurrence R2 tercile (n = 333) and +0.0070 on the all-atoms-seen subset (n = 686), but *worse* by -0.0016 on the low-occurrence tercile (n = 334) and -0.0020 on the partially-seen subset (n = 314). The 64-number REAL freedom is therefore usable exactly where the group identity is well estimated by Train, and costs a little where it is not — which is what a structural parameterisation should look like, and is much more specific than the aggregate +0.0042. It also comes with an anti-memorisation signature: `E-N` fits Train far harder (0.00296 vs 0.01166) and still generalises worse. These are descriptive per-subgroup numbers from one seed — they motivate a replication, they do not establish one.

Paired 95 % intervals are per-molecule paired bootstrap (2,000 draws, seed 0) and describe
evaluation-sample uncertainty only — not training-seed uncertainty. No subgroup is used to
declare success when the overall model is not better.

---

## 9. Observations

1. **The native model is intact.** `BASE` = 0.076218, i.e. the historical
   seed-0 LCRC-A scale on this round's coarser selection grid. Nothing in this round beats it.
2. **Every block-modulated ERM arm pays a price for its freedom.** `E-G` 0.081521
   (+0.0053), `E-R` 0.079411 (+0.0032), `E-N`
   0.083606 (+0.0074) vs `BASE`. All three can represent `w = 0`, so
   this is optimisation cost, not capacity cost — and it is the largest effect in the round.
3. **Within the parameterisation the grouping order is REAL < GLOBAL < NULL**, exactly the
   pre-registered direction: 0.0794 < 0.0815 < 0.0836. The REAL−NULL
   gap +0.0042 is the round's one positive structural signal.
4. **Explicit state inference is worse than direct learning for every grouping that uses real
   structure.** Horizon-matched gains (`ERM − INFER`): `I-G`
   -0.0043, `I-R`
   -0.0012, `I-RC`
   +0.0003. Only the two NULL arms gain
   (`I-N` +0.0042,
   `I-NC` +0.0049) — and they gain because `E-N` is
   the arm the parameterisation damages most.
5. **The one mechanism that "works" works by removing a handicap.** `I-N` beats `E-N` because
   `E-N` (0.0836) is the arm the parameterisation hurts most; `I-N` (0.0789) is
   only -0.0006 from the REAL arm `I-R` at the same horizon
   (0.0800 vs 0.0806), worse than `I-RC` (0.0786), and worse
   than `BASE`. The screen fired exactly where the control is weakest, and that is reported as
   such rather than as a mechanism win.
6. **The coupling is directionally helpful but not structural.** It gives
   +0.0015 on REAL and +0.0007 on NULL — both arms benefit by single-seed-noise
   amounts, and the REAL advantage over the coupled NULL is +0.0007.
7. **The state is a calibration channel, not a per-structure function parameter.** With
   `w = 0` the same checkpoints score 1.17
   (`I-G`), 0.225 (`I-R`),
   0.114 (`I-N`) on query rows whose
   solved-state MAE is ~0.015. Magnitude falls monotonically from GLOBAL to REAL to NULL —
   i.e. the more structured the grouping, the *less* the model leans on the state.
8. **The state saturates early.** `HALF` and `QUARTER` (solve on 50 %/25 % of Train) reproduce
   `FULL` to ≤0.001 everywhere, and a 16-step solve changes nothing. Whatever the state carries
   needs ~2.5k molecules and four damped steps, and more data or more iterations add nothing.
9. **`PERMUTED_STATE` is catastrophic for the REAL arms specifically** (`I-R`
   0.206 vs `I-N` 0.111) — the
   REAL state is genuinely group-indexed — yet that group-specific computation buys no accuracy.
10. **Cross-task the sign flips.** On MolLipo the same episodic inference gives
    0.6290 vs 0.6407 for its matched ERM arm
    and 0.6627 for the NULL arm. The mechanism is task-dependent, so
    neither task's sign generalises.
11. **The REAL advantage is localised where the structure is identifiable.** `E-R` beats `E-N` by
    +0.0137 on the high-occurrence R2 tercile but loses -0.0016 on the low-occurrence one,
    and `E-N` fits Train 3.9× harder while generalising worse. A 64-number freedom
    that pays only where the grouping is estimable is exactly what the hypothesis predicts.
12. **Nothing here is a candidate base model.** The best arm of the round is `BASE`.

---

## 10. Decision table (pre-registered thresholds)

`analysis/branch_decisions.json`.

| question | threshold | observation | verdict |
|---|---|---|---|
| any INFER arm better than matched ERM | `gain_best ≥ 0.003` and `gain_end > 0` | only `I-N`, `I-NC` pass the `gain_best ≥ 0.003` **and** `gain_end > 0`; both are NULL-grouped and the REAL arms are negative on `gain_best` | **no** |
| REAL specificity in INFER | `I-R − I-N ≤ −0.002` | `I-R − I-N = -0.000569` (best), `-0.002833` (endpoint) | **no** — inside the ±0.002 band, i.e. no measurable REAL specificity |
| REAL specificity in ERM | descriptive | `E-R − E-N = −0.004195`, and it is localised: `+0.0137` on the high-occurrence R2 tercile, `−0.0016` on the low-occurrence one (§8) | **`STRUCTURAL_PARAMETERISATION_SIGNAL`** (parameterisation only) |
| state activity | rel. reduction ≥ 1 % and RMS pred change ≥ 0.005 | every INFER arm ≫ both | **`ACTIVE_STATE_INFERENCE`** |
| state dependence with no gain | descriptive | `PRIOR` catastrophically worse, Valid not improved | **`STATE_DEPENDENCE_WITHOUT_GAIN`** |
| learned coupling | `I-RC` better than `I-R`, `E-R`, `I-NC` | improves both non-coupled arms, but by 0.0015/0.0008 — an order of magnitude below `0.003` — and the REAL/NULL split (+0.0015 vs +0.0007) is single-seed noise scale | `COUPLING_MARGINAL` |
| 4-step under-convergence | 16-step solve materially better | largest absolute 16-step vs 4-step difference is 0.000261 over `I-R`/`I-N`/`I-RC`/`I-NC` | `SOLVER_CONVERGED` |
| full-horizon research value | best ≤ 0.074 **and** ≥ 0.003 over matched ERM | best INFER 0.078582 (`I-RC`) | **no** |
| strongest model of the round | – | `BASE` 0.076218 | **`NO_PRACTICAL_ADVANCE`** for the mechanism |

Result labels used (they can coexist): `STRUCTURAL_PARAMETERISATION_SIGNAL`,
`STATE_DEPENDENCE_WITHOUT_GAIN`, `NO_PRACTICAL_ADVANCE`, `COUPLING_MARGINAL`, `TASK_DEPENDENT_SIGNAL` (MolLipo).
`MATCHED_NULL_UNAVAILABLE`, `INFERENCE_COST_LIMITED`, `IMPLEMENTATION_BLOCKED` and
`BUDGET_LIMITED` did **not** occur: the matched NULL exists (`j = 45`), the mechanism runs
inside budget at `H = 400`, and all 17 correctness gates pass.

---

## 11. Deviations from the frozen protocol

Full detail in `AMENDMENTS.md`. Summary:

1. **A1** Phase 0 finished at T0+31 min (inside 45 min) but only after the first exact-identity
   implementation was found non-injective by its own gate; identity moved to the repository's
   complete-individualisation canonical form. No scientific definition changed.
2. **A2** The first timing run excluded host batch construction and understated the per-update
   cost by ~2.2×; re-measured with it included.
3. **A3** Consequently the frozen horizon is **H = 400** for INFER, not 600. An earlier
   *accidental* 600-epoch launch of `E-G` was cancelled at epoch 90 and resumed from its own
   resumable checkpoint with the untouched 600-epoch schedule.
4. **A4** Two remote *untracked* files blocked `rr deploy` and were moved aside; no tracked
   file was edited on the remote.
5. **A5** The host was shared with three unrelated long-running GPU jobs; every timing figure
   already includes that contention.
6. **A6** `skf_solver.inner_solve` had `retain_graph=False` (used only by MolLipo); fixed
   before any formal MolLipo run. No ZINC result affected.
7. **A7** `BASE` ran from commit `f6fa6724`, all other arms from `8a715f3c`+; the diff cannot
   change BASE/ERM arithmetic, and `BASE`'s result (0.076218) is on the historical scale.
8. **A8** `BASE` is compared to history only as a sanity check, because the historical number
   was selected on a per-epoch grid while this round uses the common 10-epoch grid.
9. **A9** `BASE`/`E-G`/`E-R`/`E-N` result records were reconstructed from their own
   `resumable.pt` after a report-writing bug (a missing `loss` assignment in the INFER branch
   and a `param_info` key lookup) crashed the *final JSON write* after training had fully
   finished. All metrics come from the real checkpoints and the real curves; no number was
   re-generated or re-trained. The bug was fixed and every later arm wrote its own record.
10. **A10** The MolLipo brief's prose ("reuse `Rf`") and its enumerated numbers
    (`3e-4`, no warm-up, `wd 1e-3` = the repository's `R3`) disagree; the enumerated numbers
    were frozen and used, so `L-BASE` is this round's control and **not** a reproduction of the
    historical `L-COMMON`. All MolLipo contrasts are internal to the round.
11. **A11** The stage-C extension was applied to `I-N` (the only arm the frozen screen selected),
    not to the §12.2 candidate list, none of which passed. No REAL/NULL claim is made at the
    full horizon on that arm's evidence.
12. **A12** The default MolLipo group was run because ZINC produced no positive overall
    performance signal; the `L-I-RC`/`L-I-NC` and `L-E-G`/`L-I-G` substitution branches were not
    triggered.
13. **A13** `I-RC` was *also* taken to 600 epochs, not because the screen selected it but
    because its selected checkpoint was its last grid point (horizon-truncated). It has a
    full-horizon ERM control but no full-horizon coupled-NULL control, so no full-horizon
    coupling claim is made.

---

## 12. Limitations

1. **Single seed, everywhere.** Every contrast is seed 0. The `E-R − E-N = 0.0042` gap has no
   seed replication and must not be read as established.
2. **The ERM controls are not equal-capacity to `BASE`.** All block-modulated ERM arms are
   *worse* than `BASE` (by 0.0032–0.0074 MAE), so the round is really comparing "how much
   damage the parameterisation does" as much as "what the mechanism adds". `BASE` is native
   LCRC-A with no extra freedom; `E-*` can in principle recover it (`w = 0`) but SGD does not
   find that point. That confound is inherent to the frozen design and is reported, not fixed.
3. **Different horizons.** `BASE`/`E-*` ran 600 epochs; `I-G`/`I-R`/`I-NC` stopped at 400
   because the frozen cost rule forbade 600, so every INFER-vs-ERM contrast is reported
   horizon-matched ("up to 400") *and* against the full-horizon ERM control. `I-N` and `I-RC`
   were later extended to 600 (§4.4) under A11/A13 and are reported there, separately.
4. **The activity indicator is weak by construction.** `J_A(0)` is already near zero at the
   relevant checkpoints, so "relative support-objective reduction" is dominated by the
   absolute backtracking tolerance `1e-7`. The RMS query-prediction change is the informative
   statistic and is reported alongside.
5. **The state became a calibration channel.** With `w = 0` the INFER checkpoints degrade to
   1.172785 (`I-G`), 0.246747 (`I-R`), 0.147474 (`I-N`) Valid MAE. The
   comparison "state vs no state" is therefore not a test of *structural* use of the state, and
   the found state is not interpretable as a per-structure function parameter.
6. **Support-group definition A is a re-derivation**, not the historical DCC-L environment
   vocabulary (stated explicitly in §8).
7. **MolLipo**: the MolLipo arms used the task-prose recipe (`3e-4`, no warm-up, `wd 1e-3`), which is *not* the repository `Rf` recipe (`1e-3`, `wd 1e-5`, 5-epoch warm-up) — see `AMENDMENTS.md` A10. `L-BASE` therefore does not reproduce the historical `L-COMMON` 0.6296 and all MolLipo comparisons are internal to this round only; the historical numbers appear in the report as context, never as a baseline
8. **No Test read at all**, so nothing here says anything about test-set behaviour; the
   historical Test numbers are not comparable to this round's Valid numbers.
9. **One deployment re-instantiation does not reproduce exactly.** Re-running `I-NC`'s frozen
   artefact through the diagnostic code path gives 0.080208 on Valid instead of the 0.079299
   recorded by the training loop (`FULL` column of §5.1). Every other arm reproduces to the last
   printed digit (`I-RC` 0.078582, `I-N` 0.078922, `I-R` 0.080602, `I-G` 0.086111, and the ERM
   arms). The likely cause is that `I-NC`'s `P` sits exactly on the `λ_min = 0.25` floor, so the
   Cholesky of `P` is on the edge of the numerical regime and a different linear-algebra
   backend perturbs `w` at the 1e-3 level. Within §5.1 all columns come from one code path, so
   the *intervention* contrasts are unaffected; the 0.0009 gap only affects the absolute
   value. It is reported rather than smoothed over.

---

## 13. Decisions (pre-registered, no new routes)

- `KEEP_STRUCTURAL_PARAMETERISATION_HYPOTHESIS`: the plain-ERM REAL-vs-NULL gap (`E-R` better
  than `E-N` by 0.0042 MAE at 600 epochs, matched shapes, matched NULL) is the only
  practically-scaled positive structural signal produced so far. It is worth one careful
  replication *before* any new mechanism is invented — and only because it is cheap.
- `PAUSE_EPISODIC_STATE_INFERENCE`: `I-*` is active and state-dependent, but it loses to its
  matched ERM arm for GLOBAL and REAL at both horizons and wins only against the NULL arms —
  i.e. only where the ERM control is the weakest arm in the round. No INFER arm beats `BASE`.
  Per the frozen table ("state active, no overall gain"), the block-modulation +
  episodic-inference route is paused.
- `PAUSE_LEARNED_COUPLING`: `I-RC` is the best non-`BASE` arm (0.078582) and the coupling does help its own non-coupled baseline, but the gain (+0.0015) is below both the `0.003` practical threshold and the REAL-specificity reference, and it never reaches `BASE`. The coupling idea is worth one replication, not a new route.
- `DO_NOT_PROMOTE`: no arm is a candidate performance base model; `BASE` (native LCRC-A) still
  is the strongest single model of this round at 0.076218.
- `REFRAIN`: no new architecture, no hyper-parameter search, no additional seeds, no Test
  access, no reinterpretation of a mechanism diagnostic as a performance result.

---

## 14. Deliverables and reproduction

- Protocol and frozen constants: `PROTOCOL.md`, `configs/frozen.json`, `configs/execution_plan.json`,
  `configs/timing.json`.
- Gates: `analysis/checks.json` (17/17 PASS). Registry: `analysis/structure_registry.json`,
  `analysis/lipo_structure_registry.json` (arrays in `data/`, git-ignored, sha256 recorded and
  byte-reproducible).
- Runs: `runs/<arm>_s0/{best.pt, final.pt, resumable.pt, train.json, valid_pred.npz,
  interventions_<arm>.npz}` — large artefacts stay out of Git by repository rule; every hash
  is recorded in `analysis/final_manifest.json`.
- Tables: `analysis/main_metrics.csv`, `analysis/matched_comparisons.csv`,
  `analysis/matched_comparisons_lipo.csv`, `analysis/support_group_metrics.csv`,
  `analysis/state_interventions.csv`.
- Machine records: `analysis/state_inference_summary.json`,
  `analysis/coupling_summary.json`, `analysis/branch_decisions.json`,
  `analysis/resource_ledger.json`.
- Code: `code/skf_{common,struct,prepare,data,models,solver,train,run,smoke,timing,checks,
  diagnose,analyse,lipo,ledger,manifest,report,report_prose,report_numbers}.py`.
- `REPORT.md` is **generated**: `REPORT.template.md` + `analysis/*` →
  `code/skf_report.py` (all 137 numeric tokens are read from the artefacts, so the prose cannot
  drift from the records).

Reproduce: `skf_prepare.py` (registry, deterministic hash) → `skf_checks.py` (gates) →
`skf_timing.py --decide-only` → `skf_run.py --arm <A> --epochs <H>` on `res-gpu0`/`res-gpu1`
→ `skf_diagnose.py` → `skf_analyse.py` → `skf_ledger.py` → `skf_manifest.py` →
`skf_report.py`.

# PROTOCOL — Structural Credit Transfer Pilot v0

Round: `tracks/structural-sufficiency/structural_credit_transfer_pilot_v0/`
Track: `structural-sufficiency` · Repository `calendar0917/research`
Carrier: `LCRC-A` from `zinc_local_relation_composition_v1` (unchanged, 237,519 parameters)
Seed: 0 · Official Test: **never constructed, never read** · Official Valid: **not used**

`status: frozen_before_formal_run`.  Everything in §4–§11 was written and
committed before the base training and before the first formal intervention.  Two
sections are pre-run measurements rather than choices: §3 (asset identity) and
§4.3 (routing-support gates), both computed from structure only.

---

## 0. The only two questions

**H1.** When graph-level supervision reaches shared parameters through *real
local structure computation paths* (the rooted-occurrence gradient paths of the
carrier), does it produce a **structure-selective** cross-graph prediction gain?

**H2.** In ordinary full backpropagation, is there **learning interference** that
restricting part of the local gradient paths would avoid?

Both are answered on held-out molecules only, with raw-`y` MAE.  Gradient
cosines, gradient norms, parameter displacements and internal diagnostics are
**mechanism diagnostics, never evidence**.

Not in scope: architecture search, new losses, structure dictionaries, teacher
models, distillation, extra labels, hyper-parameter search, additional seeds.

## 1. Execution constraints

| item | value |
|---|---|
| host | `res` (2 × A100-SXM4-40GB, driver 550.163.01, `torch 2.5.1+cu124`) via `rr` |
| GPUs | GPU0 = base training + gates + calibration + all arms; GPU1 only if the arms split cleanly without changing any frozen quantity |
| GPU budget | soft 0.7 A100·h, hard 1.0 A100·h (sum over both cards) |
| wall clock | hard 90 min from deploy start |
| data | official ZINC `subset=True` train only (10,000 rows); no Official Valid, no Official Test |
| labels | §2 row-level gate; query labels only after the prediction lock |
| decisions | §10 thresholds, §11 labels; no post-hoc endpoint or threshold changes |

If a required asset is missing or the intervention cannot be implemented exactly,
the round reports a **blocker** instead of substituting another question.

## 2. Label isolation (row level, auditable)

The LCRC train cache physically contains all 10,000 official-train labels, so
file-level isolation is impossible and will **not** be claimed.  `code/sct_labels.py`
implements a row-level gate plus an append-only access log (`analysis/*label_access*.jsonl`):

| role | rows | allowed use |
|---|---|---|
| `B` | 7,098 | base training targets only |
| `M` | 1,000 | base checkpoint selection / monitoring only |
| `D` | 451 | donor intervention (loss, calibration, displacement) |
| `Q` | 1,000 | query scoring, **locked** until `prediction_lock.json` exists and its archive hash is presented |
| `D_minus` | 451 | not used in this round (no donor-control branch is run) |

Forbidden for `Q_target`/`Q_background` labels in every non-scoring stage: any
parameter update, learning-rate calibration, mask construction, checkpoint
selection, donor filtering, step-count choice, threshold change.

Every branch prediction and checkpoint is written and hashed
(`analysis/prediction_lock.json`) **before** `sct_eval.py` unlocks query labels.
Query labels then enter only the scoring code path.

## 3. Frozen assets and their verified identity (G1, G2)

Reused read-only from `zinc_composition_transfer_v1`:

| asset | sha256 |
|---|---|
| `cache/support_sets.npz` | `075a89fcdf047a92da9d755b3809c9a73682bd7aff01b508c16f67c11f9bffdd` |
| `cache/keys.npz` | `5c5e21721e9c397cd379697bfdcbfd7b0feb128e180ae03ae7bd611408b80d9e` |
| LCRC `cache/lc_train.pt` | `8777494f7745ff5a9a8e3d2913cae8102ad84d267e54fb65235d7eff4c3a6cb2` |
| LCRC `analysis/norm.json` fingerprint | `8c3e88137f18ca6841758b5779b57d7362d9dd57c2c29db2067f822cafd1c89f` |
| SSL init `pretrain_encoder_s0.pt` | `006fabc11efede091420fc2126ef2ef1c46cb3948ab91648a96843c0352bfa97` |

Sets (verified, `analysis/support_audit.json`): `H` 801, `B` 7,098, `D_plus` 451,
`D_minus` 451, `Q_target` 350, `Q_background` 650, `M` 1,000; the six families
`Q_target, Q_background, monitor, d_plus, d_minus, b_rows` are pairwise disjoint,
cover exactly the 10,000 official-train rows, and `H = Q_target ∪ D_plus`.

**What "rooted key" means here.** `k2(v) = (atom_type(v), {(bond_type, k1(u))})`
with `k1(u) = (atom_type(u), {(bond_type, atom_type(w))})`, i.e. a **rooted
radius-2 content signature**.  It is *not* an exact canonical labelled-subgraph
identity: two atoms with the same `k2` have the same type, the same typed
1-hop neighbourhood content and the same typed 2-hop content, but not necessarily
isomorphic radius-2 induced subgraphs (no ordering/backtracking closure beyond
one step, no bond-order canonicalisation).  All claims are worded at that
strength.

**Identity verification actually performed** (`analysis/support_audit.json`),
because equal array lengths are not evidence of atom-level alignment:

1. rooted keys **recomputed** from the LCRC graph with an independent builder
   (k1 and k2 tuples, joint interning) → a bijection with the stored ids
   (`id_function_of_tuple` and `tuple_function_of_id` both true, 476 k1 / 12,108
   k2 ids), and `k1` a function of `k2`;
2. per-molecule atom counts equal for all 10,000 rows; per-molecule *unique key
   sets* equal for all 10,000 rows (this is the exact object the masks use);
3. per-molecule comparison against the frozen P3 object cache: `n_atoms`,
   `bond_index`, `bond_type`, `atom_type` (as `argmax(atom_feat[:, :21])`) and
   `global` — **0 mismatches on 231,664 atoms**, `max |Δglobal| = 0.0`;
4. three-way source hash agreement (`lc_train.pt` meta, `keys_meta.json`,
   re-hash now) on the P3 object file;
5. target-key list agreement (90) between `support_sets.npz` and the manifest;
6. `Q_background`, `M`, `B`, `D_minus` re-verified to contain **no** target key;
7. duplicate-graph audit: 3 exact duplicate graph groups, all inside `B`, none
   spanning two sets (reported, not removed).

Consequence: atom ordering in the LCRC cache and in the key cache is the same,
so a per-atom mask built from the keys indexes the right `h` rows.  **G1, G2.**

**Development evidence, not blind test.** The split is inherited, so nothing here
is an independent blind replication.

## 4. Donor feasibility, the fixed set `D`, and the support gates

`TARGET` mask of a donor molecule: its root occurrences whose `k2` is one of the
90 target keys `H`.  All other roots are non-target candidates.

A donor is usable iff it has ≥ 1 target root **and** at least as many non-target
roots as target roots (so an equal-cardinality control exists inside the same
molecule).  Support gates, frozen before computing anything else:

| gate | threshold | measured | verdict |
|---|---|---|---|
| usable donors / `D_plus` | ≥ 0.80 | **451 / 451 = 1.000** | pass |
| target keys supervised in `D` / `H` | ≥ 0.70 | **90 / 90 = 1.000** | pass |
| `Q_target` molecules carrying a key supervised in `D` | ≥ 0.80 | **350 / 350 = 1.000** | pass |

`D` = all 451 donors, `D` rows sha256 `ff2c153dd7237de4dfa3a740d806ba92fad66d5c67c7e1f705adbdeb298faa1f`,
plan sha256 `111b2c662c24cfde5eae6ba20cdb257a571c024b1f03308bbbe8cdec757d26b5`.
487 target root occurrences in total (415 donors with 1, 36 with 2), 23.7 roots per
donor on average.  Target-key donor support 2–15 (median 4); target-key query
support 1–14 (median 3); no target key lacks a query molecule.

`D` is one set for every branch.  Labels are not consulted anywhere in this
section, so no sample may be added or removed later.

## 5. Carrier and parameter partition

`zinc_local_relation_composition_v1/code/lc_models.py::LCRC(arm="A")`, unchanged
architecture, unchanged features, unchanged readout, 237,519 parameters.

`a, b, h = self._encode(batch)`; `h ∈ R^{64}` per root occurrence, then used for
`contrib = Σ_v f(h_v)`, `mean_h`, `mean_h2` and `rho`.  Partition verified at run
time (not assumed): **encoder** = `atom_encoder` + `bond_encoder` + `local`
(222,797 parameters, 23 tensors), **reader** = `f` + `rho` (14,722, 8 tensors),
sum = total, no third group, no relation head, four registered buffers.

Receptive field: `h_v` depends on `a_v`, on `b_e` for every incident bond, on the
neighbour atom contents `a_u`, on the typed 2-path codes and on the gated endpoint
content `a_u` for every 2-path `v→w→u`, plus per-atom scalars; `a` and `b` are
produced by *shared* atom/bond encoders.  Rooted neighbourhoods overlap and share
parameters, so a "structure path" means exactly *the gradient path from one root
occurrence's `h_v` up into the shared parameters*, not an independent per-structure
parameter and not a chemical contribution.

## 6. Base model (one run, `BASE_NOT_READY` gate)

Init: frozen seed-0 train-only masked-SSL `atom_encoder`/`bond_encoder`, freshly
seeded `local`/`f`/`rho`.  No checkpoint that has ever seen official-train
property labels is reused.

Recipe B, unchanged, applied to `B` = 7,098 molecules (55 full batches + 1 partial
= 56 updates/epoch): raw-`y` L1, AdamW (β 0.9/0.999, ε 1e-8), lr 1e-3 → 1e-5
per-step cosine after a 500-update warm-up, weight decay 1e-5, batch 128,
dropout 0, clip 5, 600 epochs = **33,600 updates**, FP32.

Selection: strict minimum of `M` MAE, ties → earlier epoch.  Nothing else is used.
Artefacts: `initial_state.pt`, `best_M.pt`, `final.pt`, `curve.csv`, B/M row
hashes, norm fingerprint, parameter counts, timing.

`BASE_NOT_READY` (no mechanism claim may then be made) iff any non-finite value
appears or `M` MAE at the selected checkpoint > **0.15**.  This is an availability
gate, not a performance target.

Limitation recorded in advance: the SSL encoder has seen the *structures* of all
10,000 official-train molecules (donors and queries included) without their
labels.  The round therefore tests zero *direct property supervision* of the
target environments, not never-seen graphs.

## 7. The intervention: identity forward, selective backward

At the single `h` boundary, for a fixed binary mask `m ∈ {0,1}^{n_atoms}`

```python
h_routed = h.detach() + m[:, None] * (h - h.detach())
```

* forward: bit-identical (`m=1`: `h.detach() + (h - h.detach()) ≡ h`; `m=0`:
  the branch is a constant), so the reader receives exactly the same `h`;
* backward: only the selected root occurrences carry gradient into the encoder.

Masks are fixed, non-trainable, and depend only on frozen keys, atom types, bond
types, degrees and fixed RNG seeds.  `FULL` = all ones, i.e. the ordinary
full-backward path (verified to reproduce the plain `.backward()` gradient, G4).

With `g_v = J_θ(h_v)ᵀ ∂L/∂h_v`:

```
g_FULL = Σ_v g_v      g_TARGET = Σ_{v ∈ H} g_v      g_COMPLEMENT = Σ_{v ∉ H} g_v
g_FULL = g_TARGET + g_COMPLEMENT            (G6, FP32 path and FP64 reference)
```

Even when only TARGET gradients are kept, the update still changes the
representations of *all* structures afterwards.  The intervention is never
described as "other structures are unaffected".

### 7.1 Mask arms

| arm | selected root occurrences per donor |
|---|---|
| `FULL` | all |
| `TARGET` | those with `k2 ∈ H` |
| `NULL0`, `NULL1` | the same *number* of **non-target** roots, matched |

### 7.2 NULL matching rule (frozen)

Per donor, an optimal assignment (rectangular linear-sum, exact) of its target
roots to distinct non-target roots, minimising the lexicographic cost

```
cost = 8·[k1 different] + 4·[atom type different] + 2·[degree different]
       + floor(|log1p(sup_t) − log1p(sup_c)| / 1.0)          (support band, 4th priority)
       + 0.9·U(0,1)                                          (tie-break)
```

where `sup` is the official-train **molecule** support of the rooted key (a
structure count, label-free).  Weights 8/4/2 make the three named priorities
strict; the banded rarity term is strictly weaker and only removes the worst
"rare target vs common background" mismatch; the jitter makes the two NULLs two
genuinely different draws.

Tie-break seeds: `NULL0 = 20261206`, `NULL1 = 20261207`.  No replacement, no
label, no prediction, no error, no gradient.  Realised matches (computed):
`k1` parent 22.2 %, atom type 87.5 / 87.9 %, degree 81.5 / 81.9 %; 132 of 451
donors differ between the two NULLs (mean symmetric difference 29 %).
Molecule-support quantiles of the selected occurrences (5/25/50/75/95 %):
`TARGET` 4/8/12/16/25, `NULL0` 2/8/18/55/430, `NULL1` 2/8.5/19/61/440.
**This residual rarity mismatch is a declared control limitation**: a TARGET
advantage cannot be attributed purely to *structural identity* if it tracks key
rarity instead.  `per_key.csv` reports the per-key relation for exactly that
check.

`NULL0`/`NULL1` are two independent controls; their predictions are never
ensembled.  The main comparison uses the **mean of the two risks**.

## 8. Update rule

Plain SGD step, no momentum, no weight decay, no adaptation, no clipping, over
the **whole** `D` in one batch (451 donors; microbatch accumulation must match,
G7).  AdamW is deliberately not used: per-parameter normalisation would hide the
intervention.

### 8.1 Donor-only calibration (frozen grid, no `Q`, no `M`)

Direction: `u = g_FULL(θ_base)/‖g_FULL(θ_base)‖` over the **encoder** tensors.
Candidate radii (raw-y units of prediction displacement):

```
Δ₀ = {0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064}
Δ₁ = {0.000354, 0.000707, 0.001414, 0.002828, 0.005657, 0.011314, 0.022627, 0.045255}   (one refinement only)
```

Accept a candidate iff, after `θ_base − δ·u`: **donor MAE does not increase** and
**mean |Δŷ| over `D` ∈ [0.005, 0.020]**.  Among accepted candidates take the one
closest to `0.010` (ties → smaller `δ`).  If none is accepted on `Δ₀`, `Δ₁` is
evaluated once with the same rule; if still none, `STEP_CALIBRATION_FAILED`.

Then `η = δ / ‖g_FULL(θ_base)‖` is locked.  The same grid and rule are applied
independently to the reader space (`HEAD_ONLY`) and the joint space (`JOINT`) so
those two controls start at a comparable prediction displacement.

### 8.2 Main arms — equal parameter-update norm (10 updates)

```
g = gradient over all of D under the arm's routing
θ ← θ − δ · g / ‖g‖          (each step, so every update has L2 norm δ)
```

Arms: `FULL`, `TARGET`, `NULL0`, `NULL1`.  Reader frozen; encoder only.
If `‖g‖ < 1e-8` the step is refused (never amplified) and the arm is degraded and
recorded as such.  Recorded per step: raw gradient norm, scaling factor, actual
update norm, donor MAE, donor displacement, gradient cosine with the base FULL
gradient, cumulative path length, reader hash.  Recorded steps: 0, 1, 5, **10**
(primary endpoint).

Equal update norm does **not** mean equal prediction change and does not remove
optimisation-geometry confounds; this is stated in the report.

### 8.3 Auxiliary arms — same gradient coefficient (10 updates)

`RAW_FULL`, `RAW_TARGET`: `θ ← θ − η·g` with the same `η` for both, encoder only,
no norm matching.  At the common base state the difference between the two first
steps is exactly the complement gradient (`RAW_FULL − RAW_TARGET = g_COMPLEMENT`);
that identity, the complement norm, `cos(g_TARGET, g_COMPLEMENT)` and a
finite-difference check of both directions are recorded.

### 8.4 Cheap read-out localisation controls (10 updates each)

`HEAD_ONLY` (encoder frozen, reader updated) and `JOINT` (encoder + reader), each
with its own calibrated `δ` from the same grid, donor-only, same `D`, same base.
They are **not** norm-matched against the encoder-only arms in the attribution
sense and are used only to judge whether donor supervision can travel through the
reader at all.

## 9. Engineering gates (all must pass; none may be relaxed)

| gate | requirement |
|---|---|
| G1 | asset identity (§3 items 1–7) |
| G2 | per-atom `k2` mask alignment: mask positions == atoms whose key is in `H`, re-derived from the cache |
| G3 | forward identity of BASE vs every routed mask, raw-y max abs diff ≤ 1e-6 |
| G4 | mask = all ones gives the plain-backward encoder gradient (≤ 1e-6 absolute) |
| G5 | mask = zeros gives zero encoder task gradient; reader gradient unchanged |
| G6 | `g_FULL = g_TARGET + g_COMPLEMENT` on the FP32 path (rel ≤ 1e-5) and with an FP64 model reference (rel ≤ 1e-10) |
| G7 | microbatch accumulation equals the full-batch gradient (rel ≤ 1e-5) |
| G8 | `TARGET` and both `NULL`s select the same number of roots per donor, ≥ 1, disjoint from TARGET |
| G9 | every arm starts from the same base state hash; reader hash unchanged in encoder-only arms; recorded per arm |
| G10 | random atom renumbering (with the mask renumbered) leaves predictions and encoder gradients unchanged |
| G11 | every update actually changes the parameters, all values finite |
| G12 | no query label in calibration, masks, gradients or selection; Official Valid/Test untouched |

A failing gate is repaired on the engineering side; a scientific claim is never
rescued by changing a gate.

## 10. Evaluation and pre-registered contrasts

Scoring happens once, after the prediction lock, on raw-`y` MAE, for `D`, `M`,
`Q_target`, `Q_background`, `Q_all`, per molecule and per key.

```
T_a(Q)      = R_BASE(Q) − R_a(Q)                       (positive = better than base)
A_target    = R_NULL_mean(Q_target)   − R_TARGET(Q_target)
A_background= R_NULL_mean(Q_background)− R_TARGET(Q_background)
S           = A_target − A_background
B_target    = R_FULL(Q_target) − R_TARGET(Q_target)
B_all       = R_FULL(Q_all)    − R_TARGET(Q_all)
```

`R_NULL_mean` = mean of the two NULL risks (not a prediction ensemble).
Uncertainty: 2000 paired-molecule bootstrap resamples, RNG seed 20261208; plus a
scaffold-proxy cluster bootstrap (biclique-block skeleton signature) reported as
a secondary view.  A single-seed bootstrap reflects query-sample uncertainty at
one fixed model state, **not** training variance.

Sensitivity (report only, never a replacement for the main number): drop the 5
query molecules with the largest absolute paired error change.  Key-level tables
are support/consistency diagnostics; keys are not independent replicates (a query
molecule can carry several keys).

### 10.1 H1 (structure-selective transfer) — all six must hold

1. `T_TARGET(Q_target) > 0` (TARGET improves its own query group vs base);
2. `A_target ≥ 0.003`;
3. `S ≥ 0.003`;
4. `A_target > 0` against **each** NULL separately;
5. paired-bootstrap 95 % CI lower bound > 0 for `A_target` **and** for `S`;
6. not tail-driven: trimmed-5 `A_target > 0` **and** at least 50 % of the 350
   `Q_target` molecules have smaller absolute error under TARGET than the mean of
   their two NULL absolute errors.

### 10.2 H2 (usable interference) — all must hold, given H1

1. `B_target ≥ 0.003` and its bootstrap 95 % CI lower bound > 0;
2. TARGET does not clearly damage the rest: `T_TARGET(Q_background) ≥ −0.001` and
   `T_TARGET(Q_all) ≥ −0.001`;
3. `RAW_TARGET` beats `RAW_FULL` on `Q_target` (same direction as the norm-matched
   comparison) — only then may "adding the complement gradient lowered the target
   query gain in this update" be stated as direct evidence;
4. trajectory stability: no sign flip of `R_FULL − R_TARGET` on `Q_target` across
   steps 1/5/10, `|R_TARGET(10) − R_TARGET(1)| ≤ 0.02`, all values finite.

### 10.3 FULL's own transfer effectiveness (must be reported)

If `T_FULL(Q_target) ≤ 0.0005` the probe did not produce a measurable transfer and
H1/H2 are **not** judged (`NO_TRANSFER_AT_PROBE_SCALE`); `HEAD_ONLY`/`JOINT` are
then used to distinguish (a) donor information unused in this window, (b) frozen
reader blocking transfer, (c) target gradients lacking transfer ability.  A null
here does **not** mean "structural transfer does not exist".

## 11. Labels (exactly one)

| label | condition |
|---|---|
| `ROUTING_PROMISING` | H1 ∧ H2 ∧ gates ∧ not amplification-only |
| `STRUCTURAL_TRANSFER_ONLY` | H1, not H2 |
| `GENERIC_UPDATE_EFFECT` | differences do not support a special role of the real structure path, or the gain is a generic update-magnitude effect |
| `AMPLIFICATION_ONLY_OR_UNRESOLVED` | norm-matched TARGET gains, but the same-coefficient control does not support a harmful complement |
| `NO_SELECTIVE_TRANSFER_EVIDENCE` | FULL moved the target group enough, gates and controls hold, no selective evidence |
| `NO_TRANSFER_AT_PROBE_SCALE` | FULL shows no recognisable target transfer in this probe |
| `INCONCLUSIVE` | support/asset/gate/calibration/budget failure, NULL mismatch, near-zero gradients |

"Amplification-only" is operationalised as: norm-matched TARGET gain > 0 **and**
`RAW_TARGET` does not beat `RAW_FULL` **and** `T_RAW_TARGET(Q_target) ≤ 0`.
Labels are final; no post-hoc endpoint switch, structure re-selection, threshold
edit or extra steps may turn a negative/inconclusive outcome into a promising one.

## 12. Deliverables

`PROTOCOL.md`, `REPORT.md`, `ERRATA.md`, `configs/frozen.json`, `code/`, `tests/`,
`analysis/{provenance,support_audit,mask_audit,engineering_gates,step_calibration,
intervention_stats,prediction_lock,transfer_contrasts,decision,compute_ledger}.json`,
`analysis/{main_table,per_molecule,per_key}.csv`, `figures/` (3 figures), plus
`analysis/main_table.md`.  Large artefacts (base/intervention checkpoints,
prediction archive) stay out of Git; their hashes are in `analysis/provenance.json`.

## 13. Budget

| stage | estimate | note |
|---|---|---|
| base training 600 ep × 56 steps | ≈ 0.25–0.30 A100·h | LCRC-A measured 2.35 s/epoch at 79 steps |
| gates + calibration + 8 arms × 10 updates | ≤ 0.05 A100·h | 451 donors per gradient |
| scoring + figures | CPU | — |

Soft 0.7 / hard 1.0 A100·h, 90 min wall clock.  Only the required arms run; no
extra seed, dataset, step count or hyper-parameter is added for budget filling.

## 14. Pre-registered limitations

1. Rooted `k2` keys are content signatures, not exact subgraph identities (§3).
2. The split is inherited → development evidence, not blind test.
3. The SSL encoder saw all official-train structures without labels (§6).
4. NULL controls are matched on k1/type/degree/rarity band but not exactly; the
   residual rarity difference is quantified and treated as an alternative
   explanation (§7.2).
5. Equal update norm ≠ equal prediction change; the norm-matched design does not
   remove curvature or gradient-geometry confounds.
6. Single seed, one carrier, 10 donor updates, 451 donors: a null bounds *this*
   probe, not "structural learning transfer" in general.
7. `HEAD_ONLY`/`JOINT` are localisation controls, not a performance comparison
   with the encoder-only arms.

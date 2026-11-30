# SPBA-v0 — Structural Predictive Bottleneck Audit

Round: `structural-predictive-bottleneck-audit-v0`
Track: `structural-sufficiency`
Dataset: `ogbg-mollipo` (official scaffold split)
Revision base: `371988fc`
Status: protocol frozen **before** any formal training run of this round.

This round is an **audit**, not a new architecture. No new model family, no new
feature, no new dictionary, no new chemistry coupling is introduced. Every formal
arm is an existing frozen implementation driven by one unified training recipe so
that the four historical model families become comparable coordinates.

---

## 1. Labels and splits (hard contract)

| set | rows | role in this round | label use |
|---|---:|---|---|
| D_fit | 2659 | only fitting set | mean/std scaler, losses |
| D_check | 701 | primary research evaluation | evaluation only |
| Official Train | 3360 | per-epoch monitoring | contains D_check -> never read as clean fit error |
| Official Valid | 420 | checkpoint selection | selection only |
| Official Test | 420 | **never touched** | no label, no metric, no structure statistic in any report |

Safety entry point: `code/spba_common.py::build_allowed_label_asset()`. The only
label container in the repository (`lcrc_lipo_context_small_s0_v1/data/labels_v1.npz`)
carries all 4200 labels. Phase 0 reads it **once**, verifies it against the raw OGB
`graph-label.csv.gz` for the allowed rows, writes
`data/labels_allowed.npz` containing **only** `train ∪ valid` row ids, and asserts
that every test row is absent. Every later module loads only that file. No module
in this round can construct a test-row label vector.

Splits:
- D_fit / D_check: `understandable_structural_knowledge_v0/data/internal_splits.npz`
  (`lipo_fit`, `lipo_check`, `lipo_fold`).
- Official Train/Valid rows: `lcrc_lipo_context_small_s0_v1/data/split_v1.json`.
- Fixed D_fit scaffold folds: `lipo_fold` in `{0,1,2}` (expected 886/886/887).
- D_check and Valid are reused development splits. No blind-test claim is made.

## 2. Frozen structural assets

CHECK vocabulary (`USK-v0` frozen D_fit-only vocabulary):
- COARSE 411 + FULL 1116 = 1527 columns, plus 2 standardised size terms = **1529**.
- `NORM`: `x_s(G) = n_s(G) / sqrt(max(N_G, 1))`.
- size terms: `log1p(n_atoms)`, `log1p(n_bonds)` standardised on D_fit and clipped at ±10.

Vocabulary, keys, occurrence maps, size scaler and `full_parent` map are loaded
read-only from `understandable_structural_knowledge_v0/data/lipo_design_cf_fitvocab_v1.npz`.
Nothing is rediscovered and nothing is selected on D_check/Valid performance.

## 3. Unified training recipe (all P1/P2 formal arms)

| item | value |
|---|---|
| optimiser | AdamW |
| peak / min lr | 3e-4 / 1e-5 |
| weight decay | 1e-4 |
| batch | 64 molecules |
| schedule | 5 warmup epochs then cosine to min lr |
| epochs | exactly 240 (no per-arm early stopping) |
| gradient clip | 5.0 |
| target | original label, z-scored with **D_fit** mean/std only; metrics reported in original units |
| batch order | one shared epoch-wise permutation of D_fit row indices, `default_rng(seed+101)`, identical for every arm |
| seed | 0 |
| per-epoch evaluation | D_fit, D_check, Official Train, Official Valid (all rows every epoch) |
| checkpoint | minimum Official Valid RMSE, ties -> earliest epoch; final epoch also kept |
| dropout | 0.1 (unchanged per family) |

Rationale: the historical recipes differed (TDSS/SCGL: AdamW 1e-3, no scheduler,
240 epochs; R2/RICE: AdamW 3e-4 with warmup+cosine and early stopping). The unified
recipe removes that difference. Historical native-recipe results are kept in a
separate table and are **not** replaced.

If measured throughput forced a change it would have to be frozen for the whole
matched group *before* launch. It did not: the group fits in the GPU budget at 240 epochs.

## 4. Arms

### Phase 0 (COUNT input-standardisation, isolation experiment)

| arm | input | everything else |
|---|---|---|
| `COUNT-NORM-LEGACY` | NORM design 1529, no further scaling | 1529→128→128→1, ReLU, dropout 0.1, AdamW 1e-3, wd 1e-4, batch 128, 240 epochs, clip 5, no scheduler |
| `COUNT-Z-LEGACY` | identical NORM design, then D_fit column z-score over all 1529 columns, constants → 0 | identical |

Both share one initialisation and one batch order. This isolates only the extra
column standardisation. Legacy recipe is used here on purpose: the goal is to
reproduce the historical TDSS-vs-SCGL difference, not to change it.

### Phase 1 (unified protocol)

| arm | model |
|---|---|
| `P-COUNT` | frozen NORM design, two-layer 128 MLP, no extra column scaling |
| `P-GINE0` | frozen GINE atom encoder + mean readout, **zero** GINEConv layers |
| `P-GINE2` | frozen GINE, 2 GINEConv layers, hidden 128 |
| `P-GINE5` | frozen GINE, 5 GINEConv layers, hidden 128 |
| `P-R2` | frozen GWIC `SENTENCE_BASE`, `use_words=False` (416,177 params) |
| `P-RICE-RAW` | frozen RICE `RICE_RAW` |
| `P-RICE-CUM` | frozen RICE `RICE_CUMULANT` (shares all 129,198 params with RAW) |

The GINE implementation is *imported* from `understandable_structural_knowledge_v0/code/usk_models.py`
(`usk_models.GINE`), never re-implemented. `P-GINE0` is the same class with
`layers=0` and the unused bond path removed so that no inactive parameter is
counted. GINE0/2/5 share one deterministic per-module initialisation: every named
module is initialised from its own seeded generator, so `atom_emb`, `atom_lin`,
`bond_*` and `head` are bit-identical across depths (verified by hash).

### Phase 4 arms (R2 mechanism)

| arm | change |
|---|---|
| `R2-EARLY` | per-molecule mean of the pre-backbone root feature broadcast to every root, then the identical backbone + graph readout |
| `R2-UNBIND` | inside each molecule, the S2 block `[path_sum, content_sum]` is cyclically shifted among roots sharing the full 9-column atom attributes |
| `R2-GLOBAL-ONLY` | conditional: h graph blocks fixed to zero, original a/b/g bypass and reader kept |

`R2-EARLY` deletes root-to-root feature variation, so it is not a strict
reordering of the same computation. It is a controlled comparison of "keep and
process each local object" vs "aggregate first".

### Phase 5 arm (conditional)

`RICE-CUM-LOW`: order-3/4 pooled response channels fixed to zero in both training
and evaluation, count channels kept. Started only if CUM beats RAW by the
pre-declared margin *and* the frozen high-order block interventions are non-trivial.

## 5. Phase 2 — GINE layer audit (frozen P-GINE5 best checkpoint)

Eval mode, dropout off, BatchNorm statistics frozen. For every allowed row export
`h_v^(0..5)`, where `h^(0)` is the atom encoder + `atom_lin` output and `h^(l)` is
the state **after** the residual update of layer `l`. Define
`g_l = mean_v h_v^(l)`, `u_l(v) = h_v^(l) - h_v^(l-1)`, `Δg_l = mean_v u_l(v)`,
so `g_5 = g_0 + Σ_l Δg_l`.

Gates: (a) exported layers reproduce the production forward, (b) `g_5`
recomposition error, (c) `head(g_5)` equals the real prediction, (d) atom-permutation
invariance, (e) single-molecule vs batched invariance. Tolerances are recorded from
the actual dtype/scatter behaviour, not assumed.

Frozen interventions on the pooled state only (not a true layer deletion):
`drop Δg_l`, `mean-replace Δg_l` with the D_fit mean, delete layers 3–5 increments,
delete layers 1–2 increments. The text never calls the resulting error change the
"independent causal contribution" of a layer.

Frozen prefix readers: 128→64→1 head trained on `g_l` only (encoder frozen),
D_fit fit, Valid selection, ≤120 epochs, AdamW 1e-3 wd 1e-4, same init and batch
order for every `l`; plus a ridge variant with trace-scaled effective degrees of
freedom selected on the fixed D_fit scaffold folds.

## 6. Phase 3 — recursive computation identity

`c_v^0 = tuple(atom_attrs_v)`;
`c_v^l = (c_v^{l-1}, sorted multiset of (bond_attrs_uv, c_u^{l-1}) for u in N(v))`.

Interning is exact (tuple keys, per-layer namespace, no short hashes). These keys
are *edge-attribute-aware recursive computation dependencies*; they are **not**
complete rooted induced-subgraph identities, and the report says so every time.

Checks: within-key hidden-state variance / max and P99 deviation, cross-molecule
consistency, per-layer Fit/Check/Valid support. Then exact reconstruction
`g_l(G) = Σ_s n_s(G)/N_G · H_l(s)`, D_fit-only dictionary coverage (seen / unseen /
rare mass, RARE = 1–5 D_fit scaffolds, COLD = 0), frozen state-table substitution
(`KEY-MEAN`, `KEY-PARENT` using same-layer conditional means and recursive
shallow fallback) evaluated at `l=5` with the original head and at `l=2` with the
frozen prefix reader, and a D_fit-only recursive key count reader (sparse ridge /
linear kernel, fit-only centering, trace normalisation, unpenalised intercept,
df grid {100,300,600,1000}, identical scaffold folds, multi-level bags as an equal-weight
average of non-degenerate per-level kernels).

## 7. Phase 4 — R2 binding

The pre-backbone root feature is audited block by block before any intervention.
`R2-EARLY` / `R2-UNBIND` are implemented as a subclass of the frozen
`GwicModel` whose `SENTENCE_BASE` path is verified bit-identical to the frozen
`forward` on the same batch before any variant is used.

`R2-UNBIND` validity gate (checked **before** training): every block multiset and
every graph mean preserved, report the fraction of roots whose S2 content actually
changed, report whether the joint `x_v` row multiset changed, and require ≥20% of
evaluated molecules to show a non-trivial joint-row change. If the gate fails the
arm is labelled `ROOT_BINDING_NULL_WEAK` and is not trained. The intervention is
never strengthened after seeing predictive performance.

Frozen-checkpoint checks: EARLY, UNBIND, a whole-`x_v`-row permutation negative
control (must be numerically identical), and readout block substitution with the
D_fit mean for {h_sum,h_mean,h_std}, {a,b bypass}, {graph scalars}.

## 8. Phase 5 — RICE factorisation

Mathematical verification of `Φ(S,v) = Σ_{T⊆S, v∈T} κ(T,v)` on the real support
lattice against the independent brute-force reference (all real internal bonds,
shared-node correspondence, root identity, connected-subset enumeration, exact
energy contraction, shapes, permutation invariance, raw/cum parameter ledger).
No new chemical potential is introduced. Latent κ is never described as a measured
physical energy.

## 9. Phase 6/7 — decomposition and support

Paired squared-error decomposition
`gain = 2 e_B d_T - d_T² = (y-p_B)² - (y-p_T)²` with the pointwise identity
verified; gross-positive and negative mass reported separately from net gain.
Error complementarity across COUNT / R2 / RICE-CUM / GINE5. Gap closure in both
RMSE and MSE form, never mixed, and only where the denominator is positive and
not near zero.

Support strata use D_fit-only statistics with D_fit-frozen thresholds. Groups with
n<30 molecules or <10 scaffolds are descriptive only.

## 10. Phase 8 — cross-fitting (conditional, pre-declared)

Fixed 3 D_fit scaffold folds, 2 folds fit / 1 fold never in loss, scaler,
category support or selection. Checkpoint selection on Official Valid, D_check
never used for fitting or selection. OOF exists because the frozen vocabulary is
built from all D_fit structures — therefore the OOF is labelled
`label-free-transductive-vocabulary` and is **not** called full external
generalisation. If the 160-epoch budget variant is used it is frozen for every
fold before launch and reported separately from the 240-epoch main table.

## 11. Statistics

Paired scaffold-cluster bootstrap, 1000 draws, same draw for every contrast,
`gain = RMSE_baseline - RMSE_candidate` (positive = candidate better). The
bootstrap measures evaluation-sample uncertainty only, never training-seed variance.
Extra seeds are bought only when the pre-declared decision thresholds are met
(|Δ RMSE| ≥ 0.02 on D_check, no obvious Valid reversal, intervention effective).

## 12. Negative-result discipline

Weak manipulation → `weak manipulation`, never "mechanism has no value".
Frozen dependency without held-out gain → `dependency without predictive value`.
Large fit gap with insufficient optimisation → `optimisation/capacity unresolved`.
A non-significant difference is never reported as equivalence.

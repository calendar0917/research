# PROTOCOL — Partial Structural Supervision Transfer v0

Round: `partial-structural-supervision-transfer-v0` · track `structural-sufficiency`
Repository: `calendar0917/research` · host: `res` (`a100-2`, 2 × A100-SXM4-40GB)
Seed: 0 only · Official Test: never read, predicted or evaluated.

Two independent parts:

* **A** — read-only PCBA diagnosis of the fixed S2 holdout `H` (no training).
* **B** — ZINC partial-structural-supervision transfer (the main experiment).

The research design, all definitions, thresholds and decision rules below are
those fixed by the round instruction. The implementation in `code/` is a literal
transcription; no threshold, donor count, structural definition, arm, recipe or
metric was changed after seeing any audit or evaluation number. The only
implementation choices made before anything ran were the integer conventions of
`floor` pools (written below) and tie-breaks.

Chronology (also in `analysis/run_manifest.json`):

1. this protocol + frozen code + tests are committed;
2. part A is executed (CPU only, no training);
3. part B.1 (partial environments) and B.2 (support audit + B6 gates) are
   executed on CPU **before any GPU job**;
4. only if every B6 gate passes: the two supervised runs (one per GPU);
5. predictions are frozen and hashed, then analysed.

---

## 0. Reused assets (read-only)

| asset | source | identity check |
|---|---|---|
| PCBA split / Train+Valid labels (Test NaN) | `lcrc_pcba_scale_pilot_v1/analysis/` | historical sha256 as recorded by `pit_common` |
| 716-d PCBA structure CSR + scaler + vocab | `pcba_zero_target_support_transfer_v1/` | CSR identity `b4434bf0…`, scaler `20451a13…` |
| PCBA `H = [205,289,319,323,428,473,485,654]` + `π` | `pcba_structural_identity_transfer_pilot_v0/` | `π` `826894a5…`, `E_source` `7743bdd3…` |
| PCBA SOURCE/TARGET/REAL final checkpoints | `pcba_structural_identity_transfer_pilot_v0/analysis/checkpoints` | stored `e_sha256` re-hashed; SOURCE pinned to `7743bdd3…` |
| ZINC `k1`/`k2` keys, support sets, manifest | `zinc_composition_transfer_v1/cache` | `keys.npz` `5c5e2172…`, `support_sets.npz` matching the committed manifest |
| P3-Null model + frozen seed-0 SSL encoder | `zinc_recipe_trunk_v2/ad2_models.py`, `.../pretrain_encoder_s0.pt` | parameter count 413,505; encoder sha256 recorded by the trainer |
| data cache, collate/evaluate, Recipe B | `zinc_arch_discovery_v1` | unchanged, imported read-only |

Historical direct-supervision anchors (F_plus 0.082321 / F_minus 0.124316 /
Q_background 0.101440 / 0.100407) are reported for context only. This round has
a different training-set construction, so they are **not** a matched control.

**SSL disclosure.** The frozen seed-0 P3 encoder was pre-trained with masked
atom/bond reconstruction on the official-train 10k structures only
(`labels_read: false` in `bjoc_full10k_pretraining_transfer_v1/pretraining_seed0.json`).
It therefore has seen the *unlabelled graphs* of the H, Q and M molecules. No
property label of those molecules was ever visible to it. This round tests zero
*direct property supervision* of the complete target environments, not
first-ever structural contact.

---

## A. PCBA read-only diagnosis

### A.1 Scope

No training, no checkpoint selection, no new data. The three existing final
checkpoints are used as they are:

| checkpoint | panel scored | panel size |
|---|---|---|
| SOURCE | original source panel (`SOURCE_final.pt['tasks']`) | 90 tasks |
| TARGET | original target panel | 16 tasks |
| REAL | original target panel | 16 tasks |

Evaluation set: the **9,163** Official Valid molecules that contain at least one
`H` type (`valid_M` of the zero-target-support round).

### A.2 Variants (inference ablations of `E` only)

For each checkpoint, three weight variants of the same checkpoint:

* `NATIVE` — unchanged;
* `H_ZERO` — only the 8 `H` rows set to exactly 0;
* `H_PERM` — only the 8 `H` rows permuted with the **original** seed-0 `π`:
  `E'[h] = E[π[h]]` for `h ∈ H` (π maps H onto H).

The read-out, all non-`H` rows, the input matrix, the vocabulary and the scaler
are untouched. Only inference is run; these are model-dependent ablations, not
retrained performance increments and not estimates of a training-time gain.

### A.3 Fixed reporting rules

* scoreable task = ≥ 20 positives **and** ≥ 20 negatives inside the 9,163
  molecules of that panel; the same scoreable set is used for all three variants
  of the same checkpoint (it depends on labels only);
* report macro AP (mean of per-task AP), per-task AP and Δ, masked BCE over
  observed cells, and the actual logit differences (`mean|Δ|`, `max|Δ|`,
  fraction of differing cells);
* count-equivalence inside `H`: build the 8 molecule-count vectors over the
  9,163 molecules and group identical vectors;
* report whether `π` stays inside those classes (only re-orders equivalent
  directions) or crosses them.

### A.4 Answers sought

1. does the source model itself use `H` information with predictive value?
2. after `H` was learned directly on the target task, is there a measurable
   predictive dependence on `H`?
3. can the previous zero-support failure still be explained by `H` being
   unimportant to the model?

If a checkpoint is missing: record the missing asset and stop A. No retraining.
Resource cap: 10 minutes.

---

## B. ZINC partial structural supervision transfer

### B.1 Sets (all from the historical Official-Train 10k split)

`H` = the original 90 radius-2 target keys · `Q_target` = 350 · `Q_background` =
650 · `M` = 1,000 · `F_minus` = 7,549. `U = F_minus`; no molecule of `U`
contains any complete `H` key. `H`, `Q`, `M` are not re-selected and not
re-split. `Q_target`/`Q_background` were already used for historical
development: this is not an independent blind evaluation. Official Valid (1,000
rows) is a secondary development evaluation only and is never used for
checkpoint selection.

### B.2 Partial environments (fixed definition)

Historical keys, re-verified at content level (id→content single-valued,
content→id injective, `k1` a function of `k2`):

```
k1(v) = (atom_type(v), sorted[(bond_type(v,u), atom_type(u))])
k2(v) = (atom_type(v), sorted[(bond_type(v,u), k1(u))])
```

For a target key `h = k2(root)` with `d = deg(root)` real branch records:

```
p = (k1(root), sorted(branch_multiset(root) minus exactly one branch))
```

Enumerate one deletion per **distinct** branch value and deduplicate; `d = 1`
keys get no partial environment and are excluded from the partial-support
statistics only (they stay in `H` and in the complete `Q_target` evaluation).
A molecule `G` contains `p` iff some real atom `v` of `G` has `k1(v) = k1(root)`
and `branch_multiset(v) = branch_multiset(p) ⊎ {one branch}`. No synthetic graph
and no recombination of branches from unrelated atoms is used. Renumbering and
edge reordering must not change the key content (checked on 25 molecules).

### B.3 Score, donor pools, matching

With `P_h` = the partial environments of `h` that occur in ≥ 1 `U` molecule
(keys with `P_h = ∅` do not enter these statistics) and `DF_U(p)` = number of
`U` molecules containing `p`:

```
score(G) = Σ_h mean_{p ∈ P_h} [ I(p ∈ G) / DF_U(p) ]
```

1. order `U` by `score` descending, row id ascending;
2. PART pool = first `floor(0.25 · 7549) = 1887` rows;
   CONTROL pool = last `floor(0.50 · 7549) = 3774` rows;
3. covariates: `log1p(atoms)`, `log1p(ring_rank)`, `log1p(bonds)`,
   `ring_rank/atoms`, top-6 atom-type fractions, top-24 k1 fractions
   (top-6/top-24 selected by frequency inside `U`), plus
   `target_parent_atom_frac` (fraction of atoms whose k1 is a root parent of a
   target key) and `n_distinct_target_parents`;
4. mean/std fitted on `U` only, zero-variance columns dropped;
5. PART candidates consumed in sorted order, each takes the nearest unused
   CONTROL candidate by standardised Euclidean distance, ties → smaller row id;
6. exactly 451 pairs → `D_PART`, `D_CONTROL`; `B0 = U \ (D_PART ∪ D_CONTROL)`;
   `F_PART = B0 ∪ D_PART`, `F_CONTROL = B0 ∪ D_CONTROL` (7,098 each).

No label, model error or evaluation value enters this construction, and the
construction is not modified after any result.

### B.4 Pre-training gates (B6)

```
R_h = exp( mean_{p ∈ P_h} log( (1 + DF_F_PART(p)) / (1 + DF_F_CONTROL(p)) ) )
```

All must hold:

1. ≥ 30 target keys with non-empty `P_h`;
2. those keys cover ≥ 150 `Q_target` molecules;
3. complete target-key support strictly 0 in `F_PART` and `F_CONTROL`;
4. median `R_h` ≥ 1.20;
5. ≥ 60 % of evaluable keys have `R_h > 1`;
6. median |SMD| ≤ 0.10 and max |SMD| ≤ 0.35 over the donor covariates;
7. equal training-set sizes and no row overlap with `Q_target`/`Q_background`/`M`.

Additionally reported (not gated): donor score distributions, per-`h` support
change, original k1-parent support differences, global atom/bond/ring/k1/k2
support differences, and the number of structural types gained/lost between the
two training sets.

If any gate fails → `COMPONENT_SUPPORT_INTERVENTION_INSUFFICIENT`, no training,
no threshold relaxation, no donor-search. That outcome would not falsify the
knowledge-composition hypothesis.

### B.5 Conditional training (only if all gates pass)

Both arms use the historical Recipe B platform with `P3NullModel` (413,505
parameters) and the shared frozen seed-0 SSL encoder, from the **same supervised
initial state** (fresh build, seed 0, no historical supervised checkpoint).

| item | value |
|---|---|
| training set | `F_PART` / `F_CONTROL` (7,098 rows each) |
| batch | 128 molecules, the historical `zct_support.fit_batches` donor-slot schedule |
| steps/epoch | `ceil(7098/128) = 56` |
| epochs | 600 → 33,600 updates |
| loss | raw-`y` L1 |
| optimiser | AdamW, lr 1e-3 → 1e-5 (cosine), 500-update linear warm-up, wd 1e-5, betas (0.9,0.999), eps 1e-8 |
| gradient | FP32, clip 5, dropout 0 |
| selection | argmin **M** MAE, strict `<`, earlier epoch on a tie |
| checkpoints | `best_M.pt` and `final.pt` (epoch 600) |

Both arms see the same `B0` rows in the same order at the same positions and the
same 451 donor slots per epoch; only the donor identities differ. Verified at
run time: identical initial-state hash, identical update count, identical
per-epoch batch-size signature and identical `B0` order, and training-mode vs
evaluation-mode forward equality on a fixed batch.

### B.6 Evaluation and statistics (frozen before training)

Primary: `Q_target` MAE. Secondary: `Q_background`, `M`, Official Valid overall,
Official Valid with / without any complete `H` key.

```
Δ_target      = MAE_PART(Q_target)     − MAE_CONTROL(Q_target)
Δ_background  = MAE_PART(Q_background) − MAE_CONTROL(Q_background)
DID           = Δ_target − Δ_background          (negative = PART better)
```

Also reported: paired per-molecule absolute-error differences, 2,000-replicate
paired molecule bootstrap intervals, per-target-key error differences and the
improved-key share, the same statistics after removing the 5 largest absolute
paired differences, best-`M` vs final-checkpoint direction agreement, and the
relation between per-key intervention strength `R_h` and per-key improvement.
Different target keys share molecules, so per-key numbers are descriptive, not
independent-sample tests. No stratification, no structural redefinition and no
checkpoint re-selection after seeing the evaluation.

### B.7 Decision rule

`PARTIAL_SUPERVISION_TRANSFER_PROMISING` requires **all** of:

* `Δ_target ≤ −0.010`;
* `DID ≤ −0.007`;
* the paired molecule bootstrap interval of `Δ_target` excludes 0;
* the improvement survives removal of the 5 largest absolute paired differences;
* the final checkpoint has `Δ_target` in the same direction;
* every intervention and execution check passed.

`GENERIC_DATA_SELECTION_GAIN` if target and background improve about equally
(both `< 0`, `|DID| < 0.5·|Δ_target|`). `NO_CLEAR_PARTIAL_SUPERVISION_TRANSFER`
if the intervention is sufficient but no clear target-specific improvement
appears. `INCONCLUSIVE` if the result is mixed or a mechanism/execution check
fails. No extra training is added for any outcome.

---

## C. Limits and boundaries

* Part A is model-dependent ablation evidence, not a retrained performance gain.
* `Q_target` and `Q_background` are historical development sets; the design
  answer is not a blind confirmation.
* "Partial supervision" here means *molecule-level support* of a true partial
  environment, not per-branch labels.
* Official Test is out of scope for this round.
* Resource caps: A ≤ 10 min wall, B ≤ 1.2 A100 GPU-hours, total wall ≤ 75 min.

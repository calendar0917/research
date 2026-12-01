# PROTOCOL — Crossed Structural Supervision Transfer v0

Round: `crossed-structural-supervision-transfer-v0` · track `structural-sufficiency`
Repository: `calendar0917/research` · host `res` (`a100-2`, 2 × A100-SXM4-40GB)
Seed: 0 only · Official Test: never read, predicted or evaluated.

This round asks one question only:

> Under the condition that the complete target structures receive **no direct
> supervision**, does changing the real correspondence between partial
> structural supervision and the target structures produce a **bidirectional,
> target-specific** predictive benefit?

The research design, definitions, thresholds and decision rules are those fixed
by the round instruction. The implementation is a literal transcription; no
threshold, donor count, structural definition, arm, recipe or metric was changed
after seeing any audit or evaluation number. Implementation conventions that the
instruction leaves implicit (tie-breaks, RNG call order, top-k definitions,
standardisation population) are written down in §10 **before** execution.

Chronology (enforced by commits and file hashes):

1. this protocol, the round-local code, the config and the tests are committed;
2. the CPU structural feasibility search runs and writes
   `analysis/feasibility_attempts.json`; if the first fully passing attempt does
   not exist within 8 attempts / 15 minutes, the round stops with
   `CROSSED_INTERVENTION_INFEASIBLE` and **no GPU job is launched**;
3. the CPU pre-training verification writes `analysis/preflight.json` and is
   committed before any GPU job;
4. only if both are `PASS`: two supervised runs are launched in parallel on
   GPU0 (arm A) and GPU1 (arm B);
5. all four checkpoints are evaluated, aligned predictions are frozen and
   hashed **before** any query/valid label is read by the analysis;
6. the frozen predictions are analysed, the report is written, and the
   artefacts are committed.

No new donor search after training, no extra seed, no retraining of the SSL
encoder, no ensemble/stacking/distillation/residual model, no PCBA work, and no
modification of any historical file.

---

## 0. Reused assets (read-only)

| asset | location | identity requirement |
|---|---|---|
| radius-1/radius-2 keys | `zinc_composition_transfer_v1/cache/keys.npz` | sha256 `5c5e2172…`; 489 k1 / 12,583 k2; train atom slice 231,664 |
| historical support sets | `zinc_composition_transfer_v1/cache/support_sets.npz` | sha256 `075a89fc…` = manifest `npz_sha256`; 90 H keys, 7,549 `U_old`, 1,000 M |
| support manifest | `zinc_composition_transfer_v1/analysis/support_manifest.json` | sha256 `6f0ae407…`; H-key train support reproduced from `keys.npz` |
| v0 partial-environment cache | `partial_structural_supervision_transfer_v0/cache/partial_envs.npz` | sha256 `6789015…`; per-array content hashes equal the committed `partial_definitions.json`; `df_U` recomputed from `mol_ptr`/`mol_pid` |
| frozen ZINC graph cache | `zinc_arch_discovery_v1/cache/ad_train.pt`, `ad_valid.pt` | unchanged; train label-bytes sha256 `f0222d20…` |
| P3-Null model | `zinc_recipe_trunk_v2/ad2_models.P3NullModel` | 413,505 parameters |
| frozen seed-0 masked-SSL encoder | `tracks/structure-contribution/results/bjoc_full10k_pretraining_transfer_v1/pretrain_encoder_s0.pt` | sha256 `006fabc1…` |
| Recipe B and `fit_batches` | `ad_train.py`, `zct_support.py`, `zct_train.py` | imported read-only, unchanged |

The v0 partial cache is used because it already contains the **complete**
partial-environment universe obtained by scanning every atom of all 10,000
official-train molecules; the new candidate partials are looked up by content
and are therefore identical to a fresh scan. Every array identity is checked.

**Leakage disclosure.** The frozen seed-0 SSL encoder was pre-trained with
masked atom/bond reconstruction on the official-train 10k structures only
(`labels_read: false`). It has therefore seen the **unlabelled graphs** of all
official-train and official-valid molecules, including `Q_A`, `Q_B`,
`Q_background`, `M` and the Official Valid groups. No property label of those
molecules is visible to it. This round tests the absence of direct *property*
supervision of the complete target structures, not first-ever structural
contact. `Q_A`/`Q_B` molecules may also have participated in earlier training
rounds; they are a new structural holdout, **not** an independent blind test.

---

## 1. Fixed structural definitions

```
k1(v) = (atom_type(v), sorted[(bond_type(v,u), atom_type(u))])
k2(v) = (atom_type(v), sorted[(bond_type(v,u), k1(u))])
```

For a complete environment `h = k2(root)` with root degree `d ≥ 2`, its partial
environments are obtained by deleting exactly one branch from the root's
neighbour-branch multiset and keeping the root k1 identity:

```
P(h) = { (k1(root), sorted(branches(root) minus exactly one branch)) }
```

enumerated over the **distinct** branches and deduplicated. `P(h)` only uses
branches of the same real root; no synthetic graph is built and no branches
from unrelated atoms are combined. `h` is a nested local structural signature,
not a claim about induced-subgraph isomorphism.

The content-level `k2` of every observed key is recomputed from the graph and
must equal the stored key id assignment; the same is checked for `k1` and for
the root `k1` of every `k2`. A fixed 10-molecule relabelling/edge-order
invariance check must leave the `k1`/`k2` content unchanged.

---

## 2. Candidate keys (§5 of the instruction)

Historical sets: `H_old` = the 90 target `k2` keys; `M` = the 1,000 monitor
molecules; `U_old` = `F_minus` (7,549 molecules, disjoint from `Q_target`,
`Q_background` and `M`).

A candidate `k2` key `h` in the official-train structures must satisfy:

1. `h ∉ H_old`;
2. root degree ≥ 2;
3. official-train molecule-level DF in `[5, 25]`;
4. at least 5 molecules of `U_old` contain `h`;
5. the root `k1(h)` is present in at least 50 official-train molecules;
6. `h` does not occur in any `M` molecule.

No property label, model prediction, historical error or Valid value is used.

## 3. Pairing and the attempt procedure

Construct 40 distinct `(h_A, h_B)` pairs. Each pair must have

* identical root `k1`;
* `U_old`-support ratio `max/min ≤ 2`;
* `P(h_A) ∩ P(h_B) = ∅` (no identical partial key);
* no complete key reused across pairs;
* at most 4 pairs per root `k1`.

For `attempt = 0 … 7`:

1. sort candidates by key ID;
2. draw the candidate order with `numpy.random.default_rng(20261201 + attempt)`;
3. process not-yet-paired keys in that order;
4. among eligible unpaired partners choose the one with the smallest
   `|log(support_U_old(h)/support_U_old(g))|`; ties by partner key ID ascending;
5. draw `u = rng.random()` once per accepted pair; `u < 0.5` makes the processed
   key A and the partner B, otherwise the reverse;
6. stop at 40 pairs.

`H_A`/`H_B` therefore have identical root-`k1` multisets by construction. The
first attempt that passes **every** gate of §7 is selected; the procedure never
selects on any predictive quantity. All attempts are run before training and all
gate records are kept.

## 4. Query sets and the common training candidate pool

For a candidate pair set:

* `Q_A` = all `U_old` molecules containing ≥1 `H_A` key and **no** `H_B` key;
* `Q_B` = all `U_old` molecules containing ≥1 `H_B` key and **no** `H_A` key;
* molecules containing both groups are excluded from the primary evaluation;
* `Q_A`, `Q_B` must each have 150–400 molecules and a size ratio ≤ 1.5.

`Q_background`: from the `U_old` molecules containing no complete key of
`H_union = H_A ∪ H_B`, draw 500 with the independent fixed RNG
`default_rng(20261301 + attempt)` (`rng.choice` without replacement on the
ascending eligible row list), then sort.

`U` = **all** official-train molecules except

* `M`,
* `Q_background`,
* every molecule that contains **any** complete key of `H_union` (not only
  `Q_A`/`Q_B`).

All molecules of the historical `Q_target`/`Q_background` that contain no
`H_union` key may enter `U`. No complete `H_union` key is supported in either
training arm.

## 5. Group-specific partial support and the contrast score

```
P_A_all = union_{h∈H_A} P(h)
P_B_all = union_{h∈H_B} P(h)
P_h = P(h) \ P_B_all   for h ∈ H_A
P_h = P(h) \ P_A_all   for h ∈ H_B
```

then remove `p` with `DF_U(p)=0`. A key with non-empty `P_h` is **evaluable**.
`DF_U` is the molecule-level document frequency inside the new training pool
`U`.

```
score_j(G) = mean_{h∈H_j, evaluable} mean_{p∈P_h} [ I(p occurs in G) / DF_U(p) ]
contrast(G) = score_A(G) - score_B(G)
```

* A donor pool: molecules with `contrast > 0`, sorted by contrast descending,
  ties by row ID ascending, first 650;
* B donor pool: molecules with `contrast < 0`, sorted by contrast ascending,
  ties by row ID ascending, first 650.

If either pool has fewer than 451 molecules the attempt fails.

## 6. Symmetric donor matching

Match 451 pairs.

Covariates (all structure-only):

1. the historical `pst_support` covariate family: `log1p(atoms)`,
   `log1p(ring rank)`, `log1p(bonds)`, `ring_rank/atoms`, the six most frequent
   atom-type fractions, the 24 most frequent `k1` fractions, and the target
   parent statistics (`fraction of atoms whose k1 is a root k1 of a target key`,
   `number of distinct target parent k1` in the molecule);
2. number of distinct `k2` keys in the molecule;
3. number of distinct `k2` keys with `DF_U < 5`;
4. mean `log1p(DF_U)` over the molecule's distinct `k2` keys;
5. for `Q_A` and `Q_B` separately: maximum `k2`-set Jaccard similarity and mean
   of the 5 largest Jaccard similarities.

The top atom/k1 columns and every standardisation use the **new `U`** only.
When computing any Jaccard similarity, the complete `H_union` keys are removed
from all molecule/query/training sets. No target label, prediction, embedding or
property distance is used.

All covariates are standardised over `U`; zero-variance columns are dropped. The
squared Euclidean distance between standardised A-pool and B-pool molecules is
sorted ascending, ties by A row ID then B row ID; pairs are consumed greedily
while both endpoints are unused, until 451 pairs.

`D_A`, `D_B` are the selected donors in matching order; `B0 = U \ (D_A ∪ D_B)`;
`F_A = B0 ∪ D_A`, `F_B = B0 ∪ D_B`. The donor order is saved; training passes
`D_A`/`D_B` in that order so pair `i` occupies the same donor slot in both arms.

## 7. CPU feasibility gates (all computed before any property result)

### 7.1 Target and supervision support

* 40 complete keys in each of `H_A`, `H_B`;
* identical root-`k1` multiset;
* `Q_A`/`Q_B` size and ratio requirements of §4;
* ≥25 evaluable target keys per group;
* the evaluable keys cover ≥80 % of the corresponding query molecules (a
  molecule is covered if it contains at least one partial `p` of an evaluable
  key of that group);
* complete `H_union` support in `F_A`, `F_B` (and `B0`) is exactly 0;
* equal training-set sizes, each ≥6,000 molecules;
* zero overlap of every training set with `Q_A`, `Q_B`, `Q_background`, `M`.

### 7.2 Bidirectional composition intervention

For `h ∈ H_A`:

```
R_A(h) = exp( mean_{p∈P_h} log( (1+DF_F_A(p)) / (1+DF_F_B(p)) ) )
```

and for `h ∈ H_B` the analogous `R_B(h)` with `F_B`/`F_A` exchanged. Require
`median R_A ≥ 1.20`, `median R_B ≥ 1.20`, and ≥70 % of each group's evaluable
keys with `R > 1`.

The audit also reports, per group, the new supervised support relative to `U`,
the number of partials that were zero-supported in `B0` and become supported by
the group's donors, and the support actually provided by the **opposite**
donors.

### 7.3 General structural matching

Using `U` standard deviations for the matching covariates:

* median absolute standardised mean difference (SMD) between `D_A` and `D_B`
  ≤ 0.10;
* maximum absolute SMD ≤ 0.35;
* relative difference of distinct `k2` type counts between `F_A`/`F_B` ≤ 3 %;
* relative difference of distinct `k2` type counts between `D_A`/`D_B` ≤ 15 %.

Relative difference = `|a-b| / max(a,b)`. `H_union` complete keys are excluded
from the type inventories.

### 7.4 Query-set general structural coverage

For `Q_A` and `Q_B` separately, with `H_union` complete keys excluded:

* per query molecule, the mean over its remaining `k2` types of
  `DF_training(k)/|training set|`;
* per query molecule, maximum `k2`-set Jaccard similarity to a training-set
  molecule;
* per query molecule, mean of the 5 largest `k2`-set Jaccard similarities.

For each metric the absolute difference of the `F_A`/`F_B` group means must be
≤ 0.02. Per-molecule absolute-difference medians and 90th percentiles are also
reported; these are not gated but must be shown.

### 7.5 Stop rule

The first attempt passing all gates is used. All attempt records are kept. If
none of the 8 attempts passes, or the CPU search exceeds 15 minutes, the verdict
is `CROSSED_INTERVENTION_INFEASIBLE`; thresholds, donor count, definitions and
training are not changed. That verdict is not evidence against the structural
transfer hypothesis.

## 8. Formal training (only after every CPU gate passes)

| Arm | training set | seed | GPU |
|---|---|---:|---|
| A | `F_A` | 0 | GPU0 |
| B | `F_B` | 0 | GPU1 |

Recipe B, exactly as historical:

* `P3NullModel`, 413,505 parameters, frozen seed-0 masked-SSL encoder;
* 600 epochs, batch 128, `ceil(7381/128) = 58` steps/epoch,
  `600 × 58 = 34,800` updates;
* AdamW, linear warm-up 500 updates, cosine LR 1e-3 → 1e-5, wd 1e-5,
  betas (0.9, 0.999), eps 1e-8, grad clip 5;
* raw-`y` L1 loss;
* the historical `fit_batches` donor-slot schedule (6,930 B0 rows + 451 donor
  slots per epoch, same B0 order in both arms, paired donors in the same slot);
* single best-M checkpoint by `M` MAE (strict `<`, earlier epoch on ties) plus
  the epoch-600 final checkpoint.

Only the data inputs, set sizes and output paths change; the model forward is not
modified. No `Q_A`/`Q_B`/`Q_background`/Official Valid label is used for
training, normalisation or checkpoint selection. Official Valid labels are not
read during training.

## 9. Evaluation

After both runs: freeze all four checkpoints and aligned predictions, hash
them, then compute query results.

Sets: `Q_A`, `Q_B`, `Q_background`, `M`, Official Valid all, Valid containing
`H_A` and not `H_B`, Valid containing `H_B` and not `H_A`, Valid containing
both, Valid containing neither. Valid small subgroups are reported with their
support and never used for checkpoint selection.

Primary metrics (best-M; final is the stability diagnostic):

```
d_A = MAE(A,Q_A) - MAE(B,Q_A)
d_B = MAE(B,Q_B) - MAE(A,Q_B)
CROSS = (d_A + d_B) / 2
d_background = MAE(A,Q_background) - MAE(B,Q_background)
```

Both query deltas negative is the expected crossed pattern.

Statistics:

* 2,000 paired-molecule bootstrap replicates for `d_A` (seed 0) and `d_B`
  (seed 13);
* `CROSS` bootstrap (seed 1) resamples `Q_A` and `Q_B` independently in every
  replicate while keeping the two model predictions paired within each group;
* `d_background` paired bootstrap (seed 29);
* report the fraction of improved molecules in each query group;
* remove the 5 molecules with the largest absolute paired difference in each
  query group and recompute `d_A`, `d_B`, `CROSS`;
* per key report the corresponding-group delta and improved fraction;
* for keys supported by ≥5 query molecules and evaluable, report the improved
  share and the Spearman correlation between `R_h` and improvement;
* report the realised label distribution of `D_A`, `D_B` (plus `B0`, `F_A`,
  `F_B`) **only as a post-hoc confounding diagnostic**;
* report the descriptive Spearman relation between the per-query-molecule
  general-`k2` similarity difference (`F_A` vs `F_B`) and the paired error
  improvement.

Keys share molecules and are not independent samples. Bootstrap quantifies
molecule sampling only, not training randomness. No additional post-hoc
subgroup or analysis model is added.

## 10. Implementation conventions (fixed before execution)

* **Tie-breaks.** Pair selection: smallest `|log support ratio|`, then partner
  key ID ascending. Donor-pool ranking: contrast descending/ascending, then row
  ID ascending. Donor matching: distance ascending, then A row ID, then B row
  ID. Key ordering everywhere else: ascending numeric ID.
* **Pair RNG.** One `default_rng(20261201+attempt)` per attempt: first
  `permutation(n_candidates)` for the processing order, then one `random()` draw
  per accepted pair for A/B orientation (no draw for failed partners).
* **Background RNG.** `default_rng(20261301+attempt)`, one
  `choice(eligible, 500, replace=False)` call on the sorted eligible row IDs,
  then sort the selected rows.
* **Jaccard.** Set intersection over `k2` ids after removing every complete
  `H_union` key; `J = |A∩B| / |A∪B|`; empty union gives 0. "Top 5" means the 5
  largest Jaccard values (zeros included when fewer than 5 are positive).
* **SMD.** `mean(D_A covariate) - mean(D_B covariate)` in `U` standard-deviation
  units, on the standardised columns that survive zero-variance removal.
* **Coverage.** A query molecule is covered by a group when its partial-`pid`
  set intersects the union of the evaluable `P_h` of that group.
* **Training schedule check.** The donor permutation is the second
  `rng.permutation` call of `default_rng([seed, epoch, 7])` (the first one
  permutes B0), matching `zct_support.fit_batches` exactly.
* **Bootstrap implementation.** `rng.integers(0, n, size=(2000, n))` per group;
  `CROSS` draws both group index arrays per replicate. Fixed seeds as in §9.
* **Decision order.** `CROSSED_TRANSFER_PROMISING` if all of: best-M
  `d_A ≤ -0.005`, best-M `d_B ≤ -0.005`, `CROSS ≤ -0.007`, CROSS 95 % CI
  excludes 0, both top-5-removed deltas negative, final `d_A` and `d_B`
  negative, all intervention and execution checks pass. Otherwise:
  `GENERIC_DONOR_ADVANTAGE` if one arm is better on both query groups and on the
  background (`d_A<0, d_B>0, d_background<0` or the mirror image);
  `ONE_SIDED_TRANSFER` if exactly one query delta reaches −0.005 and the other
  is > −0.005; `NO_CLEAR_CROSSED_TRANSFER` if both query deltas are ≥ 0;
  `INCONCLUSIVE` otherwise (weak/mixed effects, best/final conflict, execution
  limitation).
* **Annotations.** `BACKGROUND_IMBALANCE` if `|d_background| > 0.005`;
  `VALID_GENERALIZATION_UNSUPPORTED` if the Valid `H_A`-only delta (A−B) and the
  Valid `H_B`-only delta (B−A) are not both negative; `VALID_SUPPORT_INSUFFICIENT`
  if either target Valid subgroup has <30 molecules.
* **Boundary.** Official Valid is a secondary development evaluation. `Q_A`,
  `Q_B` and `Q_background` are new structural holdouts but their molecules may
  have been used in earlier rounds. `Q_background` is the background control;
  `M` is the checkpoint-selection monitor and an additional diagnostic.

## 11. Resource budget

* 2 × A100-SXM4-40GB, two formal supervised runs, seed 0 only.
* GPU budget 1.2 A100 GPU-hour; target wall clock 45–60 min, hard cap 75 min.
* CPU structural search ≤ 15 min.
* No extra training regardless of result.

## 12. Deliverables

`PROTOCOL.md`, `REPORT.md`, all attempt records, `H_A`/`H_B`, partial
definitions, molecular sets and donor pairs, `support_audit.json`,
`matching_audit.json`, `checks.json`, `run_manifest.json`, and — only if the CPU
gates pass — the two arms' best-M/final checkpoints, training curves, frozen
predictions and statistical results, plus reproducible code and tests.

If the CPU gates fail, the round delivers the feasibility record and the
`CROSSED_INTERVENTION_INFEASIBLE` verdict only.

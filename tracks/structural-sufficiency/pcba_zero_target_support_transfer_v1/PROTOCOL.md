# PROTOCOL — PCBA Zero-Target-Support Structural Transfer v1

Round: `pcba-zero-target-support-transfer-v1`
Track: `structural-sufficiency`
Predecessor: `pcba_structural_identity_transfer_pilot_v0` (final commit
`fb58098c673cb9e7a6ae38f53360b8a72e411576`)
Status: **frozen before any formal training step** (this file is committed
together with the implementation, before the two formal arms are run, and it is
never edited afterwards).

---

## 1. Question and boundary

Single question:

> For a structural type that is **completely absent from the target
> supervision** but **already learned by the source tasks**, does real source
> knowledge improve prediction on new molecules?

In scope: implementing, executing, verifying and pre-declared analysis of the
structural holdout protocol below.

Not in scope / forbidden in this round:

* seed 1 or any extra seed;
* any additional experiment, structural family, model width, network module,
  dataset, ensemble, teacher, distillation or residual model;
* retraining SOURCE or the previous round's TARGET / REAL / NULL;
* using Valid labels, Valid predictions, per-task historical gains or model
  errors for holdout selection;
* grading thresholds after seeing results;
* Official Test access (never read, predicted or evaluated).

The previous round's numbers (TARGET 0.102830, REAL 0.106425, NULL 0.103055)
are reported read-only and are **not** a direct control for the new label
protocol. The previous round's `INCONCLUSIVE` decision is not modified.

---

## 2. Reused assets and identity gates

All assets come from the predecessor round or from the historical
`lcrc_pcba_scale_pilot_v1` artefacts it used. This round never writes into a
historical directory.

| asset | expected identity |
|---|---|
| official split (Train 350,343 / Valid 43,793 / Test 43,793) | `pcba_split.json` SHA256 `581712293885237e3acd63f03680b13c405029ae9f9963674a5477749f576263` |
| Train/Valid labels, Test rows NaN | `pcba_labels_trainvalid.npy` SHA256 `5c3b5fbe642d80113522832fe01090097b860010868c59f8696bc247d5027d01` |
| historical structure cache | spec `lipo_v1`, hash `7270f7677b349a46bb193174381abcb84f14d1b4f83bd1362d4aa20389a515ee` |
| 716-d structure CSR (Train+Valid) | CSR identity SHA256 `b4434bf09407e243a730b9a4b0c9e7d1ce594f377976804d432b2816a8a32e8b` |
| 5-d auxiliary scaler | `analysis/scaler.json` SHA256 `20451a133a7420d8cf71e683e5e0f631948a739ef14da6eb595336775b00c35f` |
| S2 vocabulary keys | key-list SHA256 `e9110946cb66c7dc71ea54251098c1bc7d4933746d8491fa8465460f8aa54d87` |
| original 10 % target budget rows | `label_budget_rows.npz` SHA256 `9f28c1448578515ec02b109f9e7d0c035173093c74ca8183a007a145778a5e8c` |
| SOURCE final embedding `E_source` | tensor SHA256 `7743bdd30d9be91b3681269f0ce980f029aa40ee65fe5087b6d07f2c35125822` |
| original permutation `π` | array SHA256 `826894a5d5198eece9cdee92b8f1bce69c71abce04010bfd9e783e65f63aaf46` |
| original `E_source[π]` | tensor SHA256 `d605cba6514f5c069fe8dba723fbf538bdcf548f861f3fdd14a99ff897f5a4de` |
| `E_init` (`N(0,0.05)`, torch seed 0) | tensor SHA256 `97fe30b3152080218256332164d6b1fef7463c5ad466275f0a7d287c2d08f625` |
| target head init (`xavier_uniform_`, seed 0, bias 0) | weight `0d98e31d160a4f47d77b80d94e9d3739ce52e11e483a056306783eecfb2c38c3`, bias `f5a5fd42d16a20302798ef6ed309979b43003d2320d9f0e8ea9831a92759fb4b` |

`zst_prep.py` deterministically rebuilds the vocabulary, the 716-d CSR, the
source/target supervision, the scaler and the original label-budget row lists
from the historical cache plus official Train, then requires every recorded
SHA256 above to match. It also requires:

* the stored `π` to be reproduced by the predecessor's recorded block rule;
* the audit's S2 `blocks` to equal the rebuilt blocks (family, bucket, block
  index, member sets);
* `E_source.pt` to contain both `E_source` and `E_init` with the hashes above;
* `E_null.pt` to be exactly `E_source[π]`.

If any critical asset cannot be reproduced, the run stops and reports
**ASSET_BLOCKED**; nothing is trained.

---

## 3. Holdout set H

The predecessor's S2 permutation is a partition of all 569 recorded S2 types
into **complete multi-element blocks**. Every complete multi-element S2 block is
one candidate holdout `H`. There are 76 such blocks (sizes 3–9). No type is
selected individually, no block is subdivided, and no new permutation is built.
`H` is stored as the sorted set of global S2 addresses.

Purely Train-side quantities (official Train structure counts, the original
10 % target-budget row lists and their labels, and the source-supervision
*observation mask* — never source label values in the statistic itself):

| symbol | definition |
|---|---|
| `M_H` | official Train molecules with `count_s > 0` for at least one `s ∈ H` |
| `frac(H)` | `|M_H| / 350343` |
| `src_support(s)` | number of distinct official Train molecules that (i) have at least one observed source-panel label and (ii) have `count_s > 0` |
| `mass_ratio(m)` | `Σ_{s∈H} count_s(m) / Σ_{s∈S2 recorded} count_s(m)` for `m ∈ M_H` (recorded in-vocabulary S2 counts; the denominator is positive on `M_H` by construction) |
| `med_mass(H)` | median of `mass_ratio(m)` over `m ∈ M_H` |
| in/out budget support | original per-task 10 % budget cells whose molecule is in / outside `M_H` |

A candidate is **eligible** only if all five conditions hold:

1. `0.10 ≤ frac(H) ≤ 0.30`.
2. `src_support(s) ≥ 100` for every `s ∈ H`.
3. `med_mass(H) ≥ 0.05`.
4. At least 12 of the 16 target tasks have **inside** `M_H` at least 10 budget
   positives and 100 budget negatives.
5. After deleting every budget label of every `m ∈ M_H`, **all 16** tasks keep
   at least 25 positives and 500 negatives.

Selection: among eligible candidates, the one with the smallest
`|frac(H) − 0.20|`; ties are broken by `(bucket, block_index)` ascending.
Exactly one `H` is selected. All 76 candidate records (including ineligible
ones) and the chosen record are written to `analysis/holdout_selection.json`.
No condition may be relaxed afterwards. If no candidate is eligible, the run
stops with **HOLDOUT_SUPPORT_INSUFFICIENT** and nothing is trained.

---

## 4. Target supervision with zero H support

Starting from the original target budget tensor `y` (350343 × 16, values
`{0,1,NaN}`):

```
y_h[m, :] = NaN    for every m ∈ M_H
y_h[m, j] = y[m, j] otherwise
```

No label is re-drawn, no unselected target label is used, and no source label is
added. The target training pool is the set of Train rows with at least one
finite entry of `y_h`. Both formal arms use the **same** `y_h` tensor and the
same pool; its SHA256 and per-task support are recorded.

Required verification before training:

* every `s ∈ H` has zero occurrences in every pool molecule (CSR check);
* per H type, the number of pool molecules with target supervision and
  `count_s > 0` is exactly 0;
* pool size, per-task positive/negative counts, and removed-cell counts match
  the selection record;
* source supervision is byte-identical to the predecessor's
  `supervision_source.npz` and contains no target-task column;
* Valid rows are not in any training tensor or pool.

---

## 5. Model and frozen-row mechanism

Exactly the predecessor model, no extra module:

```
h      = SiLU(X @ E)                       # X: 716-d scaled structure counts
logits = Linear(concat(h, size5))          # [133, 16]
```

`E_eff = E_frozen + E_free`, where

* `E_frozen` is a **fixed buffer**, zero except on the `|H|` rows, which hold
  the arm's chosen initial rows;
* `E_free` is the only E parameter, zero on `H` rows at initialisation and
  trained everywhere else.

Thus the H rows of `E_eff` are bitwise the chosen initial vectors at every
update, independent of AdamW weight decay (decay acts on `E_free`, whose H rows
are identically zero). The read-out is the predecessor `Linear` with the
predecessor seed-0 Xavier init and zero bias. Trainable parameters are only
`E_free` (708 effective rows) and the read-out.

Every training step asserts and records:

* `E_free[H]` is exactly zero and `E_free.grad[H]` is exactly zero;
* the batch contains no H feature address;
* after each epoch, `E_eff[H]` is bitwise equal to the initial H rows.

If any of these fails, the run stops (implementation bug), not a scientific
result.

---

## 6. Formal training: exactly two arms

| arm | `E` initialisation | frozen H rows |
|---|---|---|
| **H-REAL** | predecessor `E_source` | `E_source[H]` |
| **H-TARGET** | predecessor `E_init` | `E_init[H]` |

Shared recipe (identical to the predecessor target recipe):

| item | value |
|---|---|
| epochs | 15 |
| batch | 1,024 molecules, one fixed epoch order (RNG seed 0) |
| optimiser | AdamW, peak LR 1e-3, floor 1e-4, weight decay 1e-3, betas (0.9, 0.999), eps 1e-8 |
| schedule | epoch-1 linear warm-up 1e-4 → 1e-3, then cosine 1e-3 → 1e-4, per step |
| precision | FP32, TF32 disabled |
| clipping | global gradient norm 5 |
| loss | masked observed-entry BCE (mean over observed cells) |
| checkpoints | epochs 1, 5, 10, 15; epoch 15 is the fixed primary result |
| selection | none; Valid is never used to pick a checkpoint |
| head init | predecessor seed-0 Xavier weight, zero bias, identical for both arms |
| data | same `y_h`, same pool, same batch order, same update count |

Execution: GPU0 = H-REAL, GPU1 = H-TARGET, two processes on `res`. Only these
two training trajectories are run.

---

## 7. Zero-extra-training controls

From the **H-REAL epoch-15 checkpoint** only:

* **H-NULL**: replace the `|H|` rows of `E` by `E_source[π(s)]`; since `H` is a
  complete permutation block, `π(H) = H` and no other row is touched.
* **H-ZERO**: replace the `|H|` rows of `E` by exact zeros.

All other tensors (708 non-H E rows, read-out weight, bias) are copied
bitwise. No control is trained and no prediction is combined across models.

Required gates:

1. H-REAL / H-NULL / H-ZERO tensors are bitwise equal outside the H rows.
2. The multiset of H row vectors is identical between H-REAL and H-NULL.
3. `π` restricted to `H` is a bijection with no fixed point.
4. H-REAL, H-NULL, H-ZERO produce bitwise identical logits on **every** target
   training-pool molecule (the training function is unchanged).
5. They produce bitwise identical logits on every Valid molecule without H.
6. On representative H-containing molecules, each model's sparse
   `EmbeddingBag` forward equals its dense `X @ E` forward (independent formula
   check), and H-REAL vs H-NULL prediction differences are recorded.

Failure of gates 1–5 is an implementation defect. It is repaired if possible;
otherwise the run reports **MECHANISM_INVALID** and makes no transfer claim.

---

## 8. Evaluation (Official Valid only)

Groups:

* **PRIMARY** — Valid molecules with at least one recorded H occurrence
  (`M_H^valid`).
* **FULL** — all 43,793 Official Valid molecules.
* **NO-H** — Valid molecules with no H occurrence.

Primary scorable task set: tasks with at least 20 observed positives **and** 20
observed negatives among PRIMARY molecules. All four models use the same set.
Fewer than 8 scorable tasks ⇒ PRIMARY is `SUPPORT_INSUFFICIENT`; H and the
thresholds are not changed.

Reported for every model and group: macro AP, per-task AP, masked BCE, and
positive/negative support. FULL also reports the macro over the same
PRIMARY-scorable task subset and the macro over all tasks that are scorable on
FULL.

Main contrasts on PRIMARY: H-REAL − H-NULL, H-REAL − H-ZERO, H-REAL −
H-TARGET; per-task differences, median difference, improved/degraded task
counts, and leave-one-task-out macro ranges.

On PRIMARY, per-molecule-task paired BCE differences are summarised separately
for observed positives and observed negatives (mean, median, number of cells,
fraction of cells where H-REAL has lower BCE).

Pre-declared descriptive mass strata (no post-hoc groups, no threshold change):
`(0, 5%)`, `[5%, 10%)`, `≥ 10%` of the molecule's recorded S2 occurrence mass
carried by H. A stratum's macro AP is estimated only if at least 8 tasks have
≥ 20 positives and ≥ 20 negatives inside that stratum; otherwise only support
and per-task records are reported (`SUPPORT_INSUFFICIENT` for that stratum).

Also reported: readable definition of every H type, Train document frequency,
source support, zero target supervision support, and Valid occurrence counts.

---

## 9. Decision labels (fixed before results)

`ZERO_SUPPORT_TRANSFER_PROMISING` requires **all** of:

1. PRIMARY macro AP: H-REAL − H-NULL ≥ 0.005 **and** H-REAL − H-ZERO ≥ 0.005;
2. both per-task median differences > 0;
3. both leave-one-scorable-task-out macro ranges strictly positive;
4. every asset, zero-support, freezing, variant and equivalence gate passes.

`CORRECT_ALIGNMENT_WITHOUT_INCREMENT`: gates pass, H-REAL − H-NULL > 0, but
H-REAL − H-ZERO ≤ 0.

`NO_CLEAR_ZERO_SUPPORT_TRANSFER`: interventions and support sufficient but no
clear positive dual-control signal above (neither of the previous two).

`INCONCLUSIVE`: support insufficient, execution limitation, or results mixed
in a way that blocks the above (it does not upgrade any claim).

`MECHANISM_INVALID`: the H-REAL/NULL/ZERO training-function or tensor identity
gates fail and cannot be repaired inside the budget.

The label applies only to the current source representation, this `H` and this
16-task panel; it says nothing about "all structural knowledge".

Additional descriptive reporting (never part of the decision): whether H-REAL
beats H-TARGET, and the gain/cost on FULL.

---

## 10. Deliverables and execution

`PROTOCOL.md`, `REPORT.md`, `analysis/holdout_selection.json`,
`analysis/holdout_mask.json`, `analysis/asset_identity.json`, both formal
training checkpoint sets, both control variant checkpoints and predictions,
`analysis/main_metrics.csv`, `analysis/per_task_metrics.csv`,
`analysis/analysis.json`, `analysis/checks.json`, `analysis/run_manifest.json`,
code and tests.

Execution: committed revision deployed with `rr` to `res` (2×A100-40GB);
GPU0 and GPU1 for the two arms. Wall-clock target 30–45 min, hard limit 60 min,
GPU budget ≤ 0.5 A100 GPU-hour. After reporting, the round stops; no follow-up
experiment is designed.

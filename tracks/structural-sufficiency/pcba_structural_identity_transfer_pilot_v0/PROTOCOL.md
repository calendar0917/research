# PROTOCOL — PCBA Structural Identity Transfer Pilot v0

Round: `pcba-structural-identity-transfer-pilot-v0`
Track: `structural-sufficiency`
Status: frozen before any formal training step (this file is committed together
with the implementation, before the four arms are run).

---

## 1. Question and scope

Does a basic structural representation learned from **other tasks' real labels**
improve target-task property prediction on unseen molecules when the target
supervision is scarce, and is the gain specific to **real structural identity
alignment** rather than to matched random correspondence?

Three separated questions:

1. does source-task supervision produce a useful transfer initialisation?
2. does real structural identity correspondence add value beyond a matched
   random correspondence?
3. does any such gain appear on molecules whose target structural support is
   thin?

Not in scope: fixed local-property contributions, MMP construction, chemical
causality, unique identifiability of structural knowledge, Official Test.

## 2. Fixed data boundary

* Dataset `ogbg-molpcba`, official Train 350,343 / Valid 43,793 / Test 43,793
  (437,929 rows), 128 binary tasks, official scaffold split.
* Split rows are read from the historical
  `lcrc_pcba_scale_pilot_v1/analysis/pcba_split.json`
  (`OGB GraphPropPredDataset.get_idx_split()`); the index arrays are re-hashed
  and must equal the historical `index_sha256` values before anything else runs.
* Labels come from the historical artefact
  `lcrc_pcba_scale_pilot_v1/analysis/pcba_labels_trainvalid.npy`
  (SHA256 `5c3b5fbe…`), whose Test rows are already NaN. Only Train/Valid rows
  are ever indexed. The official Test labels are never read, predicted or
  evaluated, and `mapping/mol.csv.gz` is never opened (for `ogbg-molpcba` it
  contains the task label columns).
* `NaN` = unobserved. A missing cell is never used as a negative label.
* All vocabulary / scaler / task selection statistics use Official Train only.
  Official Valid is used only for evaluation (`development evaluation`).

## 3. Structure families (fixed)

Decoded from the frozen historical cache
`lcrc_pcba_scale_pilot_v1/cache/pcba_v1` (`lipo_v1`, spec hash `7270f767…`).
The integer-code semantics are the historical formulas, not re-interpreted here:

| family | key | historical formula |
|---|---|---|
| A  | `(atom_type)` | cache `atom_type` |
| S1 | `(root_atom_type, nbr_code)` | `nbr_code = atom_type[nbr]*5 + (bond_type-1)` |
| S2 | `(root_atom_type, path_cat, path_end63, path_closure)` | `path_cat = atom_type[middle]*25 + (bt1-1)*5 + (bt2-1)`, `path_end63 = atom_type[end]*5 + (bt2-1)` |

EXACT = collision-free within the discrete attributes stored by that cache; it
is **not** a full OGB-attribute graph identity. Rooted direction and
multiplicity are preserved; no motif re-enumeration, no ring objects, no WL.

Vocabulary: document frequency over Train molecules (a molecule counts once).
A keeps all Train-seen types; S1 keeps DF ≥ 10 up to 1,024; S2 keeps DF ≥ 10 up
to 4,096; overflow (if any) is truncated by Train DF descending, canonical key
ascending. No feature hashing. Families use disjoint address spaces.

Inputs: `x_s(G) = count_s(G) / sqrt(max(n_atoms(G),1))` plus a fixed 5-d
auxiliary block `[log1p(n_atoms), log1p(n_bonds), unrecorded_A, unrecorded_S1,
unrecorded_S2]` (unrecorded counted as occurrences and divided by
`sqrt(n_atoms)`), standardised with Train-only mean/std (zero-variance → scale 1).

## 4. Target panel and 10 % label budget

* Candidates: task ≠ 94, Train observed positive ≥ 500 and negative ≥ 5,000.
* Candidates sorted ascending, `numpy.random.default_rng(0).choice(16,
  replace=False)`, then sorted ascending. Fewer than 8 → `TARGET_SUPPORT_INSUFFICIENT`.
* Budget per task: `floor(0.1 * n_class)` positives and negatives drawn without
  replacement from the official Train observed rows, RNG
  `default_rng(1000 + task_id)` (positives first, then negatives); row lists and
  their SHA256 are recorded. Only these cells are visible to the target arms.

## 5. Source panel

Non-target tasks, task 94 excluded, Train observed positive ≥ 100 and negative
≥ 500. Near-duplicate control uses **only** the sampled 10 % target budget labels
against the same molecules of a candidate source task: 2×2 table, positive-set
Jaccard, phi. A source task is excluded when joint positive support ≥ 20 **and**
(Jaccard ≥ 0.5 **or** |phi| ≥ 0.8). Every pair and every low-support undecidable
pair is recorded. < 32 remaining → `SOURCE_PANEL_INSUFFICIENT`. This is a
near-duplicate control, not a proof of biological task independence.

## 6. Model (fixed)

```
h = silu(X @ E)                 # X: sparse scaled structure-count matrix, E: [D,128]
z = Linear(concat(h, size5))    # [133, n_task]
```

No hidden layer, attention, gate, GNN, dropout or normalisation. `E ~ N(0,0.05)`
with torch seed 0; read-out `xavier_uniform_` (seed 0), bias 0. Trainable
parameters are only `E` and the read-out. Dense matmul and the equivalent
`EmbeddingBag(per_sample_weights)` path are both implemented and checked for
numerical equality.

## 7. Arms (exactly four)

| arm | E initialisation | supervision |
|---|---|---|
| SOURCE | `N(0,0.05)` seed0 | all observed Train entries of the source panel |
| TARGET | same `N(0,0.05)` seed0 | only the fixed 10 % target budget |
| REAL   | final `E_source` | only the fixed 10 % target budget |
| NULL   | `E_source[π]` | only the fixed 10 % target budget |

T/R/N share identical inputs, masks, batch order, update count, optimiser state
(fresh) and read-out initial tensors; nothing is frozen. Only `E_source` is
transferred (no heads, logits, optimiser or scheduler state).

## 8. NULL permutation π

Per family: bucket by `floor(log2(Train DF))`; within a bucket order by mean
normalised non-zero count then canonical key; consecutive blocks of 8 (a
trailing single-element block merges into the previous block); each block is
randomly permuted with `default_rng(0)` and composed into one cycle (no fixed
point). Singleton buckets stay fixed and are reported. `E_null[s] =
E_source[π(s)]`; X and the vocabulary are untouched. π is built from Train-only
statistics and never from target labels, predictions, gradients or Valid data.

Minimum intervention strength (engineering gates): ≥ 70 % of recorded S2 Train
occurrence mass and ≥ 50 % of all recorded Train occurrence mass must move its
address; otherwise the run is labelled `NULL_INTERVENTION_WEAK` and no claim
about identity specificity is made.

## 9. Training recipe (one seed, seed 0)

| item | value |
|---|---|
| batch | 1,024 molecules |
| optimiser | AdamW, peak LR 1e-3, wd 1e-3, betas (0.9,0.999), eps 1e-8 |
| schedule | per-step: epoch-1 linear warm-up 1e-4→1e-3, then cosine 1e-3→1e-4 |
| clipping | gradient norm 5 |
| precision | FP32, TF32 disabled |
| loss | masked observed-entry BCE (mean over observed cells), no re-weighting, no oversampling |
| epochs | SOURCE 8, TARGET/REAL/NULL 15 (see §10) |
| checkpoints | target arms epoch 1/5/10/15; SOURCE 1/4/8 |
| selection | fixed final epoch; no Valid-based epoch selection |

Macro AP is reported on the fixed final epoch; other checkpoints are
learning-curve diagnostics only.

## 10. Pre-declared short schedule (only if pre-check predicts overrun)

If the measured pre-check throughput predicts that the normal schedule cannot
finish inside the wall-clock budget, a single short schedule is used for **all**
arms before any formal step: SOURCE 4, TARGET/REAL/NULL 8 epochs, target
checkpoints 1/4/8. The switch and the throughput prediction are recorded. No
extension, extra seed, or hyper-parameter scan is allowed afterwards.

## 11. Pre-run truthfulness checks (implemented, results in `analysis/`)

1. SOURCE supervision contains no target-task column (and task 94 nowhere).
2. T/R/N share one byte-identical mask tensor.
3. T/R/N share one structure CSR (hash).
4. Read-out initial tensors identical across T/R/N.
5. REAL loads the final `E_source` (hash equality), NULL loads exactly
   `E_source[π]` (multiset/Frobenius equality, family/bucket preservation).
6. Optimiser state starts empty; `E` and the read-out both receive updates.
7. NaN labels never enter the BCE (checked against an independent reference).
8. Train-mode and eval-mode forward agree at equal weights.
9. Checkpoint save/reload reproduces predictions bitwise.
10. Sources of the source-panel macro AP and the constant-prevalence baseline are
    recorded; macro AP must exceed constant prevalence by ≥ 0.02 or the run is
    flagged `SOURCE_LEARNING_WEAK`.

## 12. Structure-support analysis (pre-registered, no extra training)

For every target task and every recorded S2 type:
`source-support` = distinct Train molecules with ≥ 1 source-task observed label
containing the type; `target-support` = distinct Train molecules of that task's
fixed 10 % budget containing the type. A type is *source-rich / target-rare*
when `source-support ≥ 20 and target-support < 5`.

Per Valid molecule: fraction of its recorded S2 occurrence mass carried by such
types. `TARGET-RARE` = ratio ≥ 0.10; `OTHER` = ratio < 0.10; molecules with no
recorded S2 occurrence are reported separately. Per task and group, AP is
computed for T/R/N and enters the macro average only when that group has ≥ 20
positives and ≥ 20 negatives. Thresholds are frozen here; no post-hoc subgroups.

## 13. Decision labels (resource decision rules, not significance tests)

* `IDENTITY_TRANSFER_PROMISING`: REAL−TARGET ≥ 0.005 and REAL−NULL ≥ 0.005
  macro AP, both high-support (Valid positive ≥ 20 and negative ≥ 20) subset
  deltas positive, both per-task medians positive, both leave-one-task-out
  macro ranges strictly positive, source learning and NULL intervention valid.
* `GENERIC_TRANSFER_OR_UNRESOLVED`: REAL/NULL may beat TARGET but REAL shows no
  clear extra advantage.
* `ALIGNMENT_WITHOUT_PRACTICAL_GAIN`: REAL > NULL but not > TARGET.
* `NO_USEFUL_TRANSFER_SIGNAL`: no practically useful positive transfer after
  valid source learning and sufficient NULL intervention.
* `INCONCLUSIVE`: cache/execution/source/NULL-intervention/support/budget
  problems, or results between the above.

## 14. Implementation mapping

| stage | file | output |
|---|---|---|
| asset verify, panel, vocab, CSR, supervision | `code/pit_prep.py` | `analysis/{data_audit,structure_precheck,task_panel,label_budget,vocab,scaler,checks,prep_identity}.json`, `cache/*` |
| engine + truthfulness selftest | `code/pit_train.py --mode selftest` | `analysis/selftest.json` |
| throughput smoke (not a model trajectory) | `code/pit_train.py --mode smoke` | `runs/smoke_*.json` |
| arms | `code/pit_train.py --mode train --arm {S,T,R,N}` | `runs/<arm>/…` |
| NULL permutation | `code/pit_transfer.py --build` | `analysis/permutation_audit.json`, `runs/NULL/E_null.pt` |
| unified Valid evaluation | `code/pit_evaluate.py` | `analysis/valid_eval.json`, `analysis/pred_*_valid.npy` |
| comparisons / support / decision | `code/pit_analyze.py` | `analysis/{main_metrics.csv,per_task_metrics.csv,analysis.json,structure_support.json,run_manifest.json}` |

Execution: committed revision deployed to `res` (2×A100-40GB) with `rr`;
GPU0/GPU1 used for two arms in parallel. Large caches, run artefacts and
checkpoints stay git-ignored; small JSON/CSV reports are committed.

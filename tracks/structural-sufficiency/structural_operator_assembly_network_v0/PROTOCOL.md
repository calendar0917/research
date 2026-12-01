# PROTOCOL — SOAN v0 full-data architecture exploration

Status: **frozen before formal training**. This file is the pre-registered
protocol for the two formal runs. It is not modified in response to Valid
results. Any unavoidable engineering deviation is appended to §11 with its
effect and timing, and is also recorded in `analysis/run_manifest.json`.

Protocol id: `soan-v0` (version `soan-v0.1-2026-12-02`).
Experiment directory: `tracks/structural-sufficiency/structural_operator_assembly_network_v0/`.

---

## 1. Question and scope

Question: does computing **real rooted radius-2 induced structures** as local
ordered-pair operators, assembling them at their true graph positions, and then
running full-graph relation algebra improve full-data ZINC regression over an
equally parameterised direct full-graph relation model?

Two arms only:

| arm | description |
|---|---|
| `SOAN_s0` | local exact-structure operators (blocks 1–2), true-position assembly, full-graph blocks 3–4 |
| `FLAT_s0` | all four blocks directly on the full-graph ordered-pair tensor |

Single seed `0`. No third arm, no hyperparameter search, no seed extension, no
radius/layer change, no PCBA, no automatic next-round design.

This round is a new independent architecture exploration, not an improvement of
a historical model and not a mechanism diagnosis.

---

## 2. Data

* Official PyG ZINC `subset=True`.
* Full Official Train: 10,000 molecules.
* Full Official Valid: 1,000 molecules.
* Official Test: **not accessed**, not predicted, not scored. The code refuses
  `split="test"`.
* Raw labels, raw-y MAE.
* No 4k/8k/reduced supervision; no sample weights; no label transform.
* Row identity is the positional PyG index. Data/label row alignment is checked
  in `analysis/checks.json`.

### 2.1 Structure cache

For each atom `v` of each Train/Valid molecule, extract the rooted radius-2
induced subgraph exactly as in `DESIGN.md` §1. All roots are kept. Exact type
identity is VF2-confirmed rooted attributed induced-graph isomorphism; 1-WL is
only a candidate bucket. The Train-first catalogue is extended by Valid-only
types; Valid-only content is encoded by the shared `PairEncoder` and never by a
type embedding. Each instance stores its original row, root, type id and true
local-to-global node mapping.

Cache paths (git-ignored, rebuilt from the official split):

```
cache/soan_train.pt
cache/soan_valid.pt
cache/soan_catalog.pt
cache/init_state.pt
```

`a_r` is computed from the full Train split only, before training, as the mean
true pair count per group per molecule, floored at 1. It is frozen in
`analysis/frozen_stats.json`.

---

## 3. Models

Exactly as `DESIGN.md` §§2–5. Hyperparameters are not tuned:

* pair width 96; contraction rank 48; FFN hidden 192; 4 independent blocks;
* atom/bond/distance/shell embedding widths 32/8/16/8;
* one shared `PairEncoder` for local and full-graph pairs;
* final reader `1160 -> 192 -> 128 -> 1`;
* total 512,753 parameters; effective 512,753 (SOAN) / 512,729 (FLAT, 24
  unused shell-row parameters).

Both arms use the same model class, the same complete state dict, the same
optimizer definition and the same batch plan. There is no local scalar readout,
no atom/bond backbone, no attention/softmax/message passing and no second
prediction branch.

---

## 4. Training recipe (identical for both arms)

* Seed 0, set before model construction. The frozen initial state is built once
  from the seed-0 FLAT construction and loaded strictly by both arms.
* Full 10,000 Train molecules.
* 600 epochs; batch size 128; `drop_last=False`; 79 steps/epoch; 47,400 updates.
* Raw-y L1 loss.
* AdamW: peak LR 1e-3, min LR 1e-5, weight decay 1e-5, betas (0.9,0.999),
  eps 1e-8.
* 500-update linear warm-up, then per-step cosine decay over the fixed
  47,400-update horizon.
* Global gradient-norm clip 5.0 after backward, before `optimizer.step()`.
* Dropout 0.
* No EMA, soup, SWA, averaging, ensemble, distillation or residual correction.
* Each epoch evaluates the **complete** Official Valid split in eval mode and
  records raw-y MAE.
* Checkpoint selection: strict `<` on Valid MAE; ties keep the earlier epoch.
  Save `best.pt`. Save `final.pt` after epoch 600. `last.pt` is a recovery aid.
* Train MAE in the final table is recomputed at the frozen best checkpoint in
  eval mode.

### 4.1 Batch plan and bucketing

To keep the GPU phase within the hard budget, both arms use one deterministic
graph-size-bucketed plan:

* sort the 10,000 Train rows by atom count (stable tie-break by row id);
* 78 batches of 128 plus one 16-molecule batch (`drop_last=False`);
* the 16-molecule window rotates through the size-sorted list by epoch;
* within each full batch molecules are shuffled;
* batch order is shuffled per epoch;
* the plan depends only on `n_atoms`, epoch and a fixed plan seed, not on labels
  or Valid.

Sample count and supervision weight are unchanged. The exact per-epoch plan
hashes are frozen in `analysis/batch_plan.json`; formal runs verify them before
training. Local structures are grouped by **exact** local size, so local blocks
see no padding; this is an efficiency choice, not a change to the local object.

---

## 5. Pre-training checks (gate)

The formal runs start only if `analysis/checks.json` has `n_fail = 0` for the
same config, cache and initial-state hashes. The checks are:

1. PyG row ids and labels match the cache for Train and Valid.
2. Extracted instances match a direct induced-subgraph reference (nodes, root,
   shell, induced bonds, induced local distances).
3. Exact type identity and instance mappings: content under the mapping, root
   at local index 0, VF2 isomorphism, and WL buckets that are split by exact
   non-isomorphism.
4. Small-graph local operator + full assembly matches a naive per-instance dense
   `P_s` reference for `A`, `C`, `X0`, group counts and empty-group readout
   semantics.
5. Within-batch type reuse vs per-instance local computation: forward, `A`, `C`
   and parameter-gradient agreement (including multiplicity).
6. Atom renumbering, edge order, legal automorphism mappings and batch
   regrouping invariance.
7. Padding invariance: a molecule alone vs in a batch with a larger molecule.
8. Every real diagonal and physical bond has `C >= 1` in Train and Valid.
9. Train-only types have positive Train support; Valid-only types have zero
   Train support and no type-id embedding exists; unseen content changes the
   local operator.
10. Both arms have identical initial state dicts, parameter names/shapes,
    optimizer configuration/order, batch-plan hashes and update count; the
    measured effective parameter difference is the 24 unused FLAT shell rows.
11. A real forward/backward has finite loss and gradients, all four blocks have
    non-zero gradients, the SOAN assembly path has non-zero gradient, and the
    SOAN shell rows 0–2 receive gradient while FLAT's do not.
12. Checkpoint save/reload reproduces predictions exactly.

FP32 invariance target is `1e-5`. The observed maximum errors are reported in
`analysis/checks.json`; a value above target is investigated, not hidden by
loosening the check. No check is extended into a new mechanism study.

---

## 6. Formal runs and compute budget

Host `res` (single box, 2 × A100-SXM4-40GB), two parallel process jobs:

```
rr run res soan0-soan --pool res-gpu0 --result .../runs/SOAN_s0 -- \
  python .../code/soan_runner.py train --arm soan --device cuda:0

rr run res soan0-flat --pool res-gpu1 --result .../runs/FLAT_s0 -- \
  python .../code/soan_runner.py train --arm flat --device cuda:1
```

Budget: 4 A100 GPU-hours total; formal GPU phase hard cap 120 minutes of wall
time with both arms running in parallel. Short timing pre-runs are allowed and
are reported separately. Formal training uses the full 10k Train split and the
full 600-epoch horizon. Training data is never reduced for speed, and the
architecture/horizon is never changed after seeing Valid.

If the short pretest shows that two 600-epoch trajectories cannot finish within
the hard cap, the result is reported as `COMPUTE_BLOCKED` with measured cost and
the bottleneck; no reduced-data or shortened-horizon performance claim is made.

If a formal run has a non-finite value, OOM, or an unrecoverable engineering
error, it is stopped and disclosed; there is no silent retry with a changed
recipe.

---

## 7. Evaluation

Primary metric: best Valid raw-y MAE. Also report:

* best epoch, final Valid MAE, Train MAE at the frozen best checkpoint (eval
  mode);
* SOAN − FLAT best-Valid difference and 2,000 paired molecule bootstrap
  resamples (seed 0, percentile 95% interval);
* best/final direction consistency;
* both training curves;
* GPU-hours, wall time, inference ms/molecule, peak GPU memory;
* local exact-type reuse ratio (dataset and within-batch);
* Valid group MAEs:
  * **exact local identity**: all local rooted structures seen in Train vs at
    least one Valid-only exact structure;
  * **historical k2 identity** (supplementary, descriptive): old radius-2
    nested-content key absent from Train for any atom, reproduced from the
    frozen old definition and cross-checked against the historical reference
    flag where available.

No Valid molecule is removed. Tail-excluded MAE is not substituted for the
overall metric. Historical references are read-only and annotated as
non-matched (different architectures, SSL/recipes, parameter counts).

---

## 8. Decision rules (promotion, not statistical significance)

* `STRONG_ARCHITECTURE_SIGNAL`: SOAN best Valid MAE ≤ 0.070, SOAN − FLAT ≤
  −0.003, final-checkpoint direction consistent, and all checks pass.
* `PROMISING_ARCHITECTURE`: SOAN best Valid MAE ≤ 0.073, SOAN better than FLAT,
  no obvious training anomaly or single-checkpoint fluke.
* `COMPETITIVE_WITHOUT_ASSEMBLY_ADVANTAGE`: SOAN ≤ 0.073 but FLAT equal or
  better.
* `NO_PERFORMANCE_ADVANCE`: SOAN > 0.073 with no other promotion condition.

These are development rules, not a significance test. If SOAN beats FLAT but is
still behind historical strong models, only the relative mechanism benefit is
reported; it is not promoted to a next-generation main model.

---

## 9. Traceability demonstration

No new training or probe. Three Valid molecules are selected by a fixed row
hash (`sha256("soan-v0-trace-" + row)`), and for each we report:

* real rooted structure types, exact Train support and seen/unseen status;
* the original node pairs covered by each local operator;
* examples of different local structures assembling to the same full-graph
  position, with their contributions;
* an independent recomputation of the assembled relation tensor and its
  agreement with the real forward;
* the same seen type appearing in different molecules with identical local
  operator content/numerics.

Latent channels are not interpreted as physical properties or causal
contributions. If performance is poor, no additional explanatory study is
added.

---

## 10. Outputs

```
DESIGN.md
PROTOCOL.md
REPORT.md
configs/soan_v0.json
code/soan_common.py
code/soan_data.py
code/soan_model.py
code/soan_batch.py
code/soan_train.py
code/soan_runner.py
code/soan_checks.py
code/soan_analysis.py
tests/test_soan_cpu.py
analysis/main_metrics.csv
analysis/checks.json
analysis/run_manifest.json
analysis/prep.json
analysis/frozen_stats.json
analysis/init_state.json
analysis/batch_plan.json
analysis/timing_*.json
analysis/valid_group_metrics.csv
analysis/bootstrap.json
analysis/traceability.json
analysis/predictions_valid_best.csv
runs/SOAN_s0/{best.pt,final.pt,curve.csv,train.json,score.json,predictions/}
runs/FLAT_s0/{...}
```

Checkpoints, predictions and caches are produced by the runs and kept in the
experiment directory; their SHA256 values and the final commit are recorded in
`analysis/run_manifest.json`.

---

## 11. Deviations / engineering notes (append-only)

1. **Graph-size bucketing** replaces a plain global shuffle for both arms. It
   changes batch composition/order, not sample count or supervision weight. It
   is explicitly allowed by the task and is identical for both arms.
2. **Exact-size local grouping** avoids padding inside local blocks. The local
   operator is mathematically identical; only kernel shapes change.
3. **Representative local order**: each exact type stores one representative
   local order (root at index 0). Instance assembly uses a VF2-confirmed mapping
   from that order to true global nodes. Automorphisms are handled by operator
   equivariance, checked explicitly.
4. **Shell parameters in FLAT**: the state dict is fully shared. FLAT uses only
   shell index 3, so 24 shell-row parameters are ineffective and reported; they
   are not padding or disguised capacity.
5. **Build time**: the structural cache is label-free and built before the two
   formal runs. It is not part of the formal GPU training cost.

# PROTOCOL — Structural Function Scope Learning, Quick Pilot v0

**Round id:** `structural_function_scope_pilot_v0`
**Reference revision:** `1f992af7`
**Track dir:** `tracks/structural-sufficiency/structural_function_scope_pilot_v0/`
**Status:** protocol frozen before the first formal arm run (gates recorded in
`results/gates/`).
**Seed:** 0 only. **Splits:** official Train / Valid only; Official Test is
never constructed and is refused at runtime (`sfs_common.TestAccessGuard`).

---

## 1. Question

Does letting the local nonlinear computation learn *which structural input
scope* each hidden unit depends on improve whole-graph property prediction?
And does the **real** structural grouping of those inputs carry more learning
value than an arbitrary grouping of the same size?

This is an exploration of structural function-dependency constraints. It does
**not** claim to have discovered an independent chemical computation law.

## 2. Data and carriers

| task | data | recipe owner | encoder / readout |
|---|---|---|---|
| ZINC | official Train10000 / Valid1000 | `zinc_local_relation_composition_v1` (`lc_train.RECIPE`, arm A) | LCRC-A native `f`/`rho`, masked-SSL atom/bond encoders |
| MolLipo | official Train3360 / Valid420 | `common_readout_confirmation_v1` (`crc_common.RECIPES['Rf']`, unit `L-native`) | C1 local trunk (`NO_BOND_MEAN`) + native `f`/`rho` (`cr_models.ArmA`) |

Recipes are inherited verbatim, nothing re-tuned:

* **ZINC** — 600 epochs, batch 128, AdamW(lr 1e-3, wd 1e-5), 500-update linear
  warm-up then per-step cosine to 1e-5, **raw-y L1**, clip 5, no dropout,
  `torch.randperm(generator=manual_seed(101))` reshuffled every epoch,
  79 steps/epoch, 47 400 updates.
* **MolLipo** — 360 epochs, batch 128, AdamW(betas 0.9/0.999, eps 1e-8, wd
  1e-5), peak 1e-3 → min 1e-5 with a **5-epoch** warm-up then per-step cosine,
  **standardised-target MSE**, clip 5, trunk dropout 0.10,
  `numpy.default_rng(0).permutation` every epoch, 27 steps/epoch, 9 720 updates.

No supervised checkpoint is loaded; no structural features, auxiliary
supervision, GNN, teacher, corrector or fusion model is added.

## 3. The single object of study

```
z = SiLU(W x + b),   h = LayerNorm(B z + c),   W in R^{192 x in_dim}
```

Only the *effective connection range of the first layer* `W` is touched. Every
other computation and parameter stays as inherited.

Three real input-column sets, fixed from the **actual forward concat order** and
verified on runtime tensors by `sfs_scope.verify_columns` (gate G2), never from
a previous report:

| group | ZINC (529 cols) | MolLipo C1 (433 cols) |
|---|---|---|
| A | atom encoding `[0:96]` + atom scalars `[520:529]` (105) | `[0:96]` + `[424:433]` (105) |
| B | `b_sum [96:192]` + `b_mean [192:288]` + `nbr [288:320]` (224) | `b_sum [96:192]` + `nbr [192:224]` (128) |
| C | `path_agg [320:424]` + `content_agg [424:520]` (200) | `path_agg [224:328]` + `content_agg [328:424]` (200) |

ZINC keeps the inherited `b_mean`; MolLipo C1 has no `b_mean` and none is
added. These are data-flow groups of real computation inputs — not an
information-theoretic R0/R1/R2 isolation.

## 4. Three arms

* **BASE** — the untouched native model.
* **REAL-SCOPE** — projection over the three real column groups.
* **NULL-SCOPE** — `numpy.default_rng(20261203).permutation(in_dim)`, then split
  the permuted column order by the three REAL group sizes. The input, the
  forward and the column order inside `x` are untouched; only which columns are
  constrained together changes.

REAL and NULL have identical group sizes; all three arms share the native
initialisation, prefix and batch order.

## 5. The rule

1. Prefix: train the native model for **60 epochs (ZINC) / 36 epochs
   (MolLipo)** and save the complete model + optimizer + RNG (+ scheduler-free)
   state. All three arms fork from that one prefix.
2. At the fork, and after **every** AdamW update: for each input-column group
   `j`, keep the **144** hidden-unit row blocks with the largest
   `||W[r, cols_j]||_2` and set the other **48** row blocks exactly to zero
   (ties → ascending hidden-unit index).
3. Discovery phase uses the normal dense linear forward; zeroed weights still
   receive gradient and may re-enter the next projection's active set. AdamW
   moments are **not** reset during discovery.
4. At 50 % of the native horizon (**epoch 300** ZINC / **180** MolLipo) the
   current mask is frozen: from then on weights *and* the corresponding AdamW
   moments outside the mask are forced to zero after every update.
5. BASE never projects. Learning rate, schedule, batch plan, loss, readout and
   regularisation are unchanged; no sparsity search, no extra penalty.

REAL and NULL each remove exactly **25 % of the connection slots** of `W`
(ZINC 25 392 of 101 568; MolLipo 20 784 of 83 136). Dense FLOPs are not reduced.

This is a projection-style AdamW heuristic: no optimal discrete solve and no
preconditioned proximal optimizer is claimed.

## 6. Pre-training gates (`results/gates/gates.json`)

G1 BASE == historical model (forward, parameter count, initialisation)
G2 A/B/C are the real forward blocks and partition all columns with no overlap
G3 REAL and NULL see identical inputs; only the grouping differs
G4 every group mask keeps exactly 144 complete row blocks
G5 REAL and NULL remove exactly the same number of slots (25 %)
G6 in discovery a zeroed weight receives gradient and can re-enter
G7 in the frozen phase inactive weights and moments stay exactly zero
G8 a frozen unit excluded from a group is invariant to that group
G9 atom renumbering, batch composition and checkpoint replay
G10 no official Test data enters the process (runtime file guard)

## 7. Evaluation

Native full horizon, full Valid every epoch.

* Primary metric: **ZINC raw MAE**, **MolLipo raw RMSE** (as in their own rounds).
* Report best / final / last20 with the matching Train metric.
* Scope record: per-group hidden-unit counts, epoch-to-epoch mask churn, the
  mask at freeze and the dependency range re-derived from the final weights,
  the histogram over "reads 3 / 2 / 1 / 0 groups", and the actual prediction
  participation of full-scope vs partial-scope units.
* Hidden units are never interpreted as functional groups.

## 8. Decision rule

A signal exists only if REAL beats **both** BASE and NULL on the primary metric.
Practical reference improvement: ZINC 0.003 MAE, MolLipo 0.02 RMSE. The
`final` and `last20` horizons decide whether a best-checkpoint difference is
noise. Pre-registered readings:

* REAL > NULL but not > BASE → the real grouping only reduces constraint damage;
* REAL and NULL both > BASE → generic sparsity, structural specificity not shown;
* REAL clearly > both **and** genuinely diverse dependency ranges → worth more work;
* the mask degenerates into plain width reduction → the intended scope discovery
  was not realised;
* no practical gain on both tasks → stop this projection implementation; no
  sparsity rate, grouping or seed is added.

A single seed is route screening only.

## 9. Budget

Two A100-40GB on `res` (`res-gpu0`/`res-gpu1`), GPU target 2 h, hard 3 h, wall
clock hard 2 h. Timing is measured (`results/gates/timing.json`) before the
formal arms; if both tasks cannot finish, the complete ZINC contrast is kept and
no isolated MolLipo candidate is started.

## 10. Deliverables

`REPORT.md`, frozen config (`configs/pilot_v0.json`), gates, learning curves,
per-molecule valid predictions, mask/scope records, resource ledger, checkpoint
provenance and the final commit SHA.

No follow-up architecture is proposed and no extra experiment is run.

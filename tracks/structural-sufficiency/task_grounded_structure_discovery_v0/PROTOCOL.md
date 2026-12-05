# PROTOCOL — task_grounded_structure_discovery_v0

Round: `tracks/structural-sufficiency/task_grounded_structure_discovery_v0/`
Protocol id: `tgsd-v0`. Frozen before the first formal OOF training run.
This is a targeted mechanism-validation round, not a new-model round.

## 0. Single question

Can the actual prediction computation of an existing task model identify real
structural types whose removal harms the real task, and are those types more
valuable than support-matched random structure types on held-out molecules?

No new encoder, reader, shared basis or structural computation module is
designed.  No Teacher, no R2 fusion, no vocabulary expansion, no low-label arms,
no hyper-parameter search, no additional seed.

## 1. Data, model and budget

Reused unchanged:

* isolated MolLipo Train cache and the frozen D0 (`60ac13c0…2559e`) / D1
  (`c94e2d4b…b6bee`) scaffold splits, 2 856 Fit / 504 Dev each;
* the complete ALL rooted 1–5 node enumeration, CORE/ALL dictionaries, role
  identity, instance mapping and one common ALL-Fit basis;
* the CACHE-LEGACY assets of `structure_preserving_shared_computation_v0`:
  ALL word counts, LOG transform, GLOBAL-128, hidden 64, K = 4, original
  LN/SiLU/dropout, SN-V reader, original calibration and recipe.

Historical D0/D1 Dev RMSE of the reused complete-Fit checkpoint: **0.5926 /
0.6295**.  All formal candidate models use the complete Fit labels.  Official
Valid and Official Test are forbidden and are never constructed, read or
evaluated.

Resources: seed 0, two independent A100 GPUs available.  Wall-clock target
30–60 min, hard cap 90 min; GPU target ≤ 0.3 A100·h, hard cap 0.5.  No experiment
is added to exhaust the budget.

## 2. Frozen candidate registry

Candidates are ALL dictionary types of size 3–5 that are **not** CORE types, with

* Fit molecule document frequency DF ≥ 20;
* Fit scaffold document frequency ≥ 10;
* an exact recoverable map from the type to all of its rooted roles.

Only Fit rows are used to build the registry.  No candidate is added later and
the support floor is never relaxed.

Frozen registries (label-free preflight, `code/tg_assets.py`):

| split | types | size 3 / 4 / 5 | registry sha256 |
|---|---:|---|---|
| D0 | 2 793 | 185 / 784 / 1 824 | `06c1069aac5d30ee21d4494c160cc37824ad1898113daf1ba57738cb0203c622` |
| D1 | 2 822 | 186 / 786 / 1 850 | `3c8902ed1244fa0e4fec91e08e746a6629ab1c7bd34c49120d6732fcfa695bbd` |

## 3. Fixed cross-fitting

D0 Fit is partitioned into three fixed Bemis–Murcko-scaffold-grouped folds:
sorted unique scaffold keys → `default_rng(20261124).permutation(len(scaffolds))`
→ greedy whole-scaffold assignment to the fold with the currently smallest
molecule count (ties by fold index).

| split | fold sizes (molecules) | fold scaffolds | fold sha256 |
|---|---|---|---|
| D0 | 949 / 965 / 942 | 453 / 452 / 449 | `115ba72e88f07e3c72f49f6a15c4dcbf596ac676621705e020dcdae42e8a7116` |
| D1 | 951 / 951 / 954 | 463 / 478 / 377 | `e68889db5cc12f708075d5fcff6ba5e17a82131aaa6240a6c7ebf0ec1fb9b55c` |

For each fold, one CACHE-LEGACY model is trained on the other two folds' labels
and the third fold is used only for contribution measurement.  D0 trains to
**epoch 174**, D1 to **epoch 107**, both with cosine horizon 360, no early stop,
no checkpoint selection on OOF or Dev.  The complete current Fit may build the
unsupervised dictionary/basis; **OOF is label isolation, not complete structural
asset isolation**.  Every Fit molecule's contribution is measured by the model
that did not train on its label.

## 4. Real-structure intervention and contribution

For a type `s` with rooted-role set `R(s)` and a molecule containing it:

```
q_minus_s = q - U[:, R(s)] @ D[R(s), :]
```

All rooted roles of the type and all of its occurrences are removed; every other
role count and every parameter is unchanged.  The complete model is run in
`eval` mode; no first-order gradient approximation is used.

Per molecule, in original label units:

```
delta_pred  = pred_original - pred_masked
contribution = (y - pred_masked)^2 - (y - pred_original)^2
```

A positive contribution means keeping the type helps the current task
prediction.  This is an intervention on structural features, not a deletion of
physical atoms and not a chemical causal claim.  Only molecules that actually
contain the type are intervened on; sparse indices and batched full forwards are
used.

## 5. Frozen selection rule

Per type, aggregate OOF contributions with molecules equally weighted and with
scaffolds equally weighted (mean of within-scaffold means).  Also compute the
10 % two-sided trimmed mean of the scaffold means and the three fold means.

```
score_s = m_s / (m_s + 10) * trimmed_scaffold_mean_contribution_s
```

where `m_s` is the number of independent Fit scaffolds.  A type is eligible only
if at least two fold means are positive and `score_s > 0`.  The 32 eligible types
with the largest score are selected (ties by size, node_code, edge_code).  The
rule is not changed by Dev.  If fewer than 32 types are eligible the round stops
with `INSUFFICIENT_SUPPORT`.

## 6. Frozen matched random controls

Three control sets of 32 types are built with fixed seeds **1703 / 1704 / 1705**
from the same eligible candidate pool, excluding the discovered types.  Each set
has exactly the discovered size composition (3 / 4 / 5 counts).  Matching uses
only label-free Fit support statistics: molecule DF, scaffold DF, rooted-role
count, occurrence mass, root atom coverage and molecule coverage, through a
seeded support-stratified nearest-neighbour draw with a 0.02 jitter.  No task
contribution and no Dev information is used.

Acceptance: the relative difference between the control set and the discovered
set is ≤ 15 % for **total rooted roles, total occurrence mass, root-union
coverage and molecule-union coverage**.  Up to 200 seeded assignment attempts
per control are allowed.  Otherwise the round stops with `INSUFFICIENT_MATCH`;
the tolerance is not relaxed.

The discovered list, all three control lists and their hashes are frozen in
`analysis/selection_{split}.json` before any Dev intervention.

## 7. D0 Dev validation

Only after the selection file exists and its hash verifies, use the already
completed complete-Fit CACHE-LEGACY checkpoint (best epoch 174).  It is a
historical Dev-selected checkpoint, so this is development exploration, not a
blind confirmation.

Arms, all on the same frozen model with no extra training:

| arm | intervention |
|---|---|
| `FULL` | original q |
| `REMOVE-DISC` | remove all roles of the 32 discovered types |
| `REMOVE-MATCH-1/2/3` | remove all roles of each matched set |

Metrics:

```
harm_disc  = RMSE(REMOVE-DISC) - RMSE(FULL)
harm_match = mean_j RMSE(REMOVE-MATCH-j) - RMSE(FULL)
discovery_gain = harm_disc - harm_match
```

Report per-molecule MSE differences, actual coverage, per-type Dev
contributions, and paired scaffold bootstrap 95 % CIs (2 000 resamples, seed
1703).  The random sets are compared individually and by their mean only; no
ensemble model is built.

D0 advances only if

* `harm_disc ≥ 0.015`;
* `discovery_gain ≥ 0.015`;
* at least two of the three matched directions are positive
  (`harm_disc > harm_match_j`).

Otherwise the round ends.  No other score, structure count or intervention
strength is tried.

## 8. D1 confirmation

Only if D0 advances.  Repeat the complete discovery independently inside D1 Fit:
D1 candidate registry and folds, its own three OOF models, D1 epoch 107, the same
selection and matching rules, and D1's own complete-Fit checkpoint.  Do not
transfer the D0 list (D0 Fit may contain D1 Dev molecules).  D1 must pass the same
harm/discovery-gain gate; report the actual magnitude.  D0/D1 are reused
development splits and are not independent blind tests.

## 9. Stage 2: same-architecture structural value

Only if both D0 and D1 Stage-1 gates pass.  D0 trains exactly three arms:

* `CORE`;
* `CORE+DISC` (CORE roles plus all roles of the 32 discovered types);
* `CORE+MATCH` (CORE roles plus all roles of matched set 1, fixed in advance).

All arms:

* use the same ALL-Fit basis and the same architecture / parameter count;
* keep the CORE role set exactly identical;
* clone the same calibrated ALL-LEGACY initial trainable state;
* use the same complete Fit labels, recipe, batch order and seed;
* differ only in the accessible real structural role set.

Record best Dev RMSE, training curves and matched differences.  Advance only if
`CORE+DISC` improves over both `CORE` and `CORE+MATCH` by ≥ 0.015.  If it does
and budget allows, repeat the three arms on D1 with D1's independently discovered
list.  No hyper-parameter, epoch or architecture adjustment is allowed.

## 10. Correctness checks

1. Data, dictionary, role and atom identity.
2. OOF label isolation and scaffold isolation.
3. All rooted roles of a type are removed, all occurrences covered.
4. Cache subtraction equals re-constructed sparse input.
5. Intervention on a type absent from a molecule leaves the prediction unchanged.
6. Frozen model parameters unchanged; checkpoint replay passes.
7. Matched-control support and coverage are credible.
8. Dev did not participate in discovery.
9. No Teacher, Official Valid or Official Test access.

Any key failure means no scientific conclusion.

## 11. Deliverables

`PROTOCOL.md`, `configs/experiment.yaml`, source and tests, frozen candidate
registry, folds, selection and hashes, `analysis/checks_*.json`, OOF contribution
tables, matched-control tables, Dev validation and paired bootstrap, Stage-2
results if reached, representative real-structure cases, actual cost, `REPORT.md`.

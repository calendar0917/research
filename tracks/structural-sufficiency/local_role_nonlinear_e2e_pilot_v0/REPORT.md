# REPORT — local_role_nonlinear_e2e_pilot_v0

- Round: `tracks/structural-sufficiency/local_role_nonlinear_e2e_pilot_v0/`
- Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen in commit
  `a2e15b1e` before any training.
- Timing estimator correction (code only, no model/recipe change):
  commit `0e010392`. Accepted timing precheck: commit `039ebbc1`
  (`rr run` `nlre-timing2-20261204-235705-425581a8`, exit 0).
- Formal training revision: `039ebbc11a4263dcd1e5f99e2babd720fe4f5010`
  (four units, one per arm, all exit 0; no code change during or between
  units). Analysis-only fixes after training are listed under deviations.
- Execution regime: `res` / `a100-2`, pool `res-gpu1`, one
  NVIDIA A100-SXM4-40GB, driver `550.163.01`, torch `2.5.1+cu124`, CUDA 12.4,
  Python 3.12.14, process backend. All four arms and the historical s0
  references were run on this same regime.
- Data: isolated MolLipo Train/Valid cache (3,360 / 420 molecules,
  90,514 / 11,467 atoms), sha256
  `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`.
  Frozen SRR-v0 role-count cache `8178ebc1…`, dictionary npz `0eebb62d…`,
  content `82fc1fa7…`, role registry `e75ea37a…`, all re-verified by
  recomputation in `analysis/checks_post.json`.
  **Official Test was never constructed, read or evaluated**;
  `test_accessed=false` in every record.
  **No Teacher checkpoint, pseudo-label, distillation signal or Teacher
  prediction was read**; `teacher_accessed=false` and the runtime open audit
  contains only the frozen inputs, the round's own caches and SRR code.
- Budget: accepted precheck `0.1118 A100·h`; actual four-arm cost
  **`0.138669 A100·h`** (hard cap `0.15`, target `0.08` not met).

**One-sentence conclusion.** Replacing `X_G A` by a minimal per-atom nonlinear
role map does **not** break the graph-level-supervision bottleneck: with the
frozen 360-epoch recipe all three main arms drive Train RMSE to `0.117–0.160`
while Final Valid RMSE rises to `0.793–0.906` (Best Valid, descriptive only,
`0.736–0.777` at epochs 29–44), the de-organised `PERM` control is not
significantly worse than `NL-R32-LOG` (`+0.0191`, 95% CI `[−0.0646, +0.1105]`), and the frozen rule returns
**`BRANCH_B_E2E_OVERFIT_BOTTLENECK`**.

---

## 1. Main result

Seed 0, MolLipo Official Train / Valid, frozen 360-epoch recipe, no early
stopping. Deltas are Final Valid RMSE minus the frozen historical s0 reference
(positive = worse than the reference).

| arm | Params | Train@final | Best Valid (epoch) | Final Valid | Last20 Valid | Δ vs DICT-COUNT s0 | Δ vs RAW-GNN-V s0 | A100·h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NL-R16-RAW` | 19,477 | 0.116531 | 0.777046 (29) | **0.905522** | 0.905663 | +0.122753 | +0.276006 | 0.0317 |
| `NL-R32-LOG` | 35,877 | 0.159871 | 0.748708 (34) | **0.816727** | 0.816403 | +0.033958 | +0.187212 | 0.0350 |
| `NL-R64-LOG` | 68,677 | 0.151008 | 0.736165 (44) | **0.793373** | 0.793427 | +0.010604 | +0.163858 | 0.0373 |
| `NL-R32-LOG-PERM` | 35,877 | 0.037012 | 0.817648 (7) | **0.835830** | 0.836789 | +0.053061 | +0.206314 | 0.0346 |

Frozen historical references (same regime, not retrained; Valid RMSE raw):

| reference | Params | Train@final | Best Valid | Final Valid | Last20 Valid |
|---|---:|---:|---:|---:|---:|
| `RAW-GNN-V` s0 | 464,646 | 0.129035 | 0.603747 | 0.629515 | 0.626065 |
| `DICT-V` s0 | 7,145 | 0.475088 | 0.760587 | 0.787536 | 0.787570 |
| `DICT-COUNT` s0 | 196,225 | 0.057430 | 0.771956 | 0.782769 | 0.782229 |

The frozen Teacher probe `MLP(X_G)` (`0.6551`) is a reference coordinate only;
it was never loaded, trained against or used for selection.

Reading of the table:

- No arm reaches the `0.680` level required by branch A. The best **Final** is
  `NL-R64-LOG` at `0.793373`, still `+0.0106` worse than `DICT-COUNT` and
  `+0.1639` worse than `RAW-GNN-V`.
- The **Best** checkpoints are better than the Final ones by `0.057–0.128`:
  `NL-R64-LOG` `0.736165`, `NL-R32-LOG` `0.748708`, `NL-R16-RAW` `0.777046`.
  Descriptively these are `−0.0466`, `−0.0341`, `−0.0057` vs `DICT-COUNT` Final,
  but they are still `+0.1067…+0.1475` worse than `RAW-GNN-V` Best and above
  the Teacher-probe coordinate `0.6551`. The protocol has no early stopping and
  no Valid-based recipe selection, so Best is descriptive only and is not the
  branch criterion.
- `NL-R16-RAW` has the weakest Final (`0.905522`) despite no `log1p` and no
  dropout; it overfits the fastest in Valid, while `NL-R64-LOG` degrades least.
- All three main arms satisfy the overfit signature: Train@final `< 0.35`
  (`0.1165 / 0.1599 / 0.1510`) and Final Valid `> 0.720`
  (`0.9055 / 0.8167 / 0.7934`).

## 2. `NL-R32-LOG` vs the de-organised `NL-R32-LOG-PERM` control

Paired per-graph Valid bootstrap, 2,000 resamples, seed `1703`, same resampled
rows for both arms:

- `R_PERM − R_LOG = +0.019103`, 95% CI `[−0.064608, +0.110521]`,
  fraction of resamples with positive delta `0.640`.
  The point estimate is in the expected direction (real cross-role
  co-occurrence helps) but is below the frozen `+0.030` threshold and the CI
  includes 0: **not significant**.
- Last20 Valid: `0.816403` (LOG) vs `0.836789` (PERM), difference `+0.020386`.
- Best Valid: `0.748708` (LOG) vs `0.817648` (PERM), difference `+0.068940`
  (descriptive only, different epochs: 34 vs 7).
- Train@final: `0.159871` (LOG) vs `0.037012` (PERM); the de-organised control
  fits the training graphs even harder, consistent with the overfitting story.

**PERM intervention strength** (`analysis/permutation_checks.json`, all Train
and Valid graphs): graph-level role totals `b_G` are preserved exactly
(`max |Δb| = 0`), and all per-group per-column multisets are unchanged
(17,936 Train groups / 2,263 Valid groups checked, 0 failures). The
off-diagonal `X_G^T X_G` co-occurrence, restricted to pairs positive before
permutation, changes by:

| split | pairs compared | median relative change | mean | p90 | fraction pairs changed >1e-3 |
|---|---:|---:|---:|---:|---:|
| Train (global) | 66,434 | **0.549020** | 2.1909 | 4.25 | 94.34% |
| Valid (global) | 55,430 | **0.500000** | 0.8827 | 1.667 | 86.11% |
| Train (per-graph pooled) | 7,979,076 | **0.470588** | 0.4672 | 1.00 | 52.47% |
| Valid (per-graph pooled) | 957,402 | **0.500000** | 0.4660 | 1.00 | 52.96% |

The co-occurrence diagonal is exactly unchanged (`max |Δ| = 0`), nnz is
preserved, and 3,359/3,360 Train graphs and 420/420 Valid graphs have a changed
role matrix. The intervention is therefore strong; the absence of a significant
LOG-vs-PERM gap is not due to a weak control.

## 3. Correctness checks

All checks pass; the complete machine record is `analysis/checks_post.json`.

1. **Assets / zero Teacher / no Test.**
   - isolated cache, SRR role-count cache, dictionary npz, dictionary content
     and role-registry hashes all match; the dictionary content/role hashes were
     independently recomputed from `dictionary_v1.npz`.
   - neither cache contains a Test-like key; every run records
     `test_accessed=false`, `teacher_accessed=false`.
   - the runtime open audit of all four training processes lists only the
     isolated cache, the SRR cache/dictionary/manifest, the round's own PERM
     cache/manifest and the timing summary, plus SRR code bytecode. No Teacher,
     pseudo-label or Test path appears.
2. **Strict per-atom locality.** For 10 deterministic Valid graphs and target
   atoms, perturbing all non-target atoms' `X_G` rows leaves the target atom's
   `z_v` unchanged with **exactly `0.0`** maximum absolute difference in all
   four arms; perturbing the target row changes it (`max |Δz_v| =
   2.1035 / 2.1803 / 2.6295 / 2.6863` for R32-LOG / PERM / R16-RAW / R64-LOG).
   There is no cross-atom path in the model.
3. **PERM preservation.** Re-verified from the frozen `data/perm_v1.npz` after
   training: `b_G` max absolute difference `0` on Train and Valid (both direct
   sums and a fresh reconstruction from the CSR), 0 multiset failures, exactly
   preserved nnz, co-occurrence changes as in Section 2.
4. **Checkpoint replay.** Loading each `checkpoint_final.pt` and recomputing
   Valid predictions gives `|ΔRMSE| = 7.0e-10 / 1.9e-9 / 1.0e-8 / 1.3e-10`
   (R16 / R32 / R64 / PERM), all `< 1e-6`; row ids align. Maximum per-graph
   prediction difference in the CPU replay is `≤ 1.16e-6`.
5. **Frozen recipe consistency.** The per-epoch batch-order hash is
   `85582e73fe41b9e3…` for all four arms and equals the SRR-v0 `DICT-V` s0
   batch-order hash; `NL-R32-LOG` and `NL-R32-LOG-PERM` have bit-identical
   local-map and predictor initial states; parameter counts are exactly
   `19,477 / 35,877 / 68,677 / 35,877`.

## 4. Bootstrap comparisons (Final Valid RMSE)

Positive delta means the first arm is worse. 2,000 resamples, seed 1703.

| comparison | delta | 95% CI | fraction > 0 |
|---|---:|---:|---:|
| `NL-R32-LOG-PERM − NL-R32-LOG` | +0.019103 | [−0.064608, +0.110521] | 0.640 |
| `NL-R16-RAW − RAW-GNN-V` | +0.276006 | [+0.181408, +0.362392] | 1.000 |
| `NL-R32-LOG − RAW-GNN-V` | +0.187212 | [+0.098974, +0.271170] | 1.000 |
| `NL-R64-LOG − RAW-GNN-V` | +0.163858 | [+0.086101, +0.239735] | 1.000 |
| `NL-R32-LOG-PERM − RAW-GNN-V` | +0.206314 | [+0.137354, +0.276029] | 1.000 |
| `NL-R16-RAW − DICT-COUNT` | +0.122753 | [+0.007680, +0.222178] | 0.981 |
| `NL-R32-LOG − DICT-COUNT` | +0.033958 | [−0.072289, +0.121288] | 0.763 |
| `NL-R64-LOG − DICT-COUNT` | +0.010604 | [−0.079596, +0.089642] | 0.641 |
| `NL-R32-LOG-PERM − DICT-COUNT` | +0.053061 | [+0.001352, +0.108890] | 0.980 |

`NL-R64-LOG` is numerically closest to `DICT-COUNT`, but its CI includes 0 and
its point estimate is worse; `NL-R16-RAW` is significantly worse than
`DICT-COUNT` (CI low `+0.0077`), while `NL-R32-LOG` and `NL-R64-LOG` are worse
but not significantly. All four arms are significantly worse than `RAW-GNN-V`
on Final.

## 5. Branch decision (frozen rule)

- **A conditions:** `min(main Final) = 0.793373 > 0.680` → false;
  `R_PERM − R_LOG = +0.019103 < +0.030` and its 95% CI includes 0 → false.
  `BRANCH_A_E2E_PROMISING` not satisfied.
- **B conditions:** all three main arms have Train@final `< 0.35`
  (`0.116531 / 0.159871 / 0.151008`) and Final Valid `> 0.720`
  (`0.905522 / 0.816727 / 0.793373`) → true.
- **C:** not applicable.

**Unique label: `BRANCH_B_E2E_OVERFIT_BOTTLENECK`.**

## 6. Cost and timing

| item | value |
|---|---:|
| timing precheck (accepted, cold-start corrected) | 0.111848 A100·h |
| timing precheck, naive wall/epochs (same run) | 0.251976 A100·h |
| first precheck, fully cold-inflated (attempt 1) | 0.282475 A100·h → `COMPUTE_BLOCKED` |
| actual `NL-R16-RAW` | 0.031692 A100·h |
| actual `NL-R32-LOG` | 0.035038 A100·h |
| actual `NL-R64-LOG` | 0.037343 A100·h |
| actual `NL-R32-LOG-PERM` | 0.034596 A100·h |
| **total actual (4 arms)** | **0.138669 A100·h** |

The hard cap `0.15 A100·h` was respected (`0.1387 < 0.15`); the target
`0.08 A100·h` was **not** met. The first two-epoch estimate was `0.2825` because
a two-epoch window charges the one-time CUDA/import cold start to every epoch
(first epoch 1.03 s, steady-state epochs 0.22–0.30 s). The estimator was
corrected before training, the first attempt is preserved in
`analysis/timing_attempt1/`, and both the naive and corrected totals are in
`analysis/timing_summary.json`. The actual cost is consistent with the
corrected estimate (`0.112` predicted vs `0.139` actual, the difference being
per-process startup and run-to-run evaluation variance).

## 7. Deviations, execution notes and unresolved items

**Deviations / execution notes**

- Before deploying to `res`, the remote compute checkout had a tracked
  modification in `shared_slot_operator_pilot_v0/analysis/stage_ledger.json`
  and an untracked `failure_cases.json` collision. The modified ledger content
  was byte-identical to local commit `1d2ff3ce` (sha256 `667a466d…`), and the
  untracked failure-case file was byte-identical to the local committed file
  (sha256 `229149e0…`); both were restored/removed on the compute copy only.
  No evidence was lost; the local Git history is unchanged.
- The timing estimator was changed after the first precheck (documented above).
  Model, arms, data, loss, optimiser, schedule, epochs, batch order and all
  scientific definitions are unchanged.
- `nl_analyze.py` was corrected after training for stored-prediction key names
  and the bootstrap pair key. This is analysis-only code; it does not enter any
  training record, and every run's `code_hashes` still match commit `039ebbc1`
  exactly (`git.dirty=true` in `run.json` is untracked-only: run outputs).
- No new arm, no multi-seed, no hyper-parameter search, no early stopping, no
  Test access, no Teacher use.

**Unresolved items**

- The Best-Valid checkpoints (`0.7362–0.7770`, epochs 29–44) are better than
  `DICT-COUNT` Final, but the frozen protocol does not allow early stopping or
  Valid-based recipe selection. Whether that early-epoch level can be retained
  by a legitimate regulariser / schedule / longer warm-up is **not tested here**
  and must not be inferred from this pilot.
- `NL-R64-LOG` is the least-overfit arm but is still `+0.0106` worse than
  `DICT-COUNT` at Final and `+0.1639` worse than `RAW-GNN-V`; whether more
  width or a different local map would change the sign is unresolved.
- The LOG-vs-PERM comparison is not significant (`+0.0191`, CI includes 0), so
  this single-seed pilot does not establish that real cross-role co-occurrence
  is the limiting factor; the Best-Valid gap (`+0.0689`) is only descriptive.
- The frozen role space remains 1,018 strict radius-2 roles from 501
  dictionary types; this pilot does not test whether the coverage limit, the
  pure graph-level loss, or both cause the final overfitting.
- The `0.08 A100·h` target was not met (`0.1387` actual); the `0.15` hard cap
  was met.

## 8. Artifacts

- `PROTOCOL.md`, `configs/experiment.yaml`
- `code/` (`nl_common`, `nl_data`, `nl_models`, `nl_prepare`, `nl_train`,
  `nl_checks`, `nl_analyze`, `nl_figures`, `nl_run`), `tests/` (5 CPU tests)
- `data/perm_v1.npz` (sha256
  `bf3bdea266ca5fa2ad9ca7d55d24c6189ab560b3052fad7dcb235b6371477209`) +
  `data/perm_manifest.json` (bit-reproducible on regeneration)
- `analysis/timing_attempt1/`, `analysis/timing/`,
  `analysis/timing_summary.json`, `analysis/permutation_checks.json`,
  `analysis/prepare.json`, `analysis/checks_post.json`,
  `analysis/results.json`, `analysis/comparisons.json`,
  `analysis/main_table.{json,csv,md}`, `analysis/figure.json`
- `results/<arm>_s0/`: `curve.csv`, `checkpoint_final.pt`,
  `checkpoint_best.pt`, `final_predictions.npz`, `best_predictions.npz`,
  `run.json`, `trajectory.json`
- `figures/training_curves.png` (sha256 `952050a3…`)

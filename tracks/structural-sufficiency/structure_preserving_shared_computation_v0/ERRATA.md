# ERRATA — structure_preserving_shared_computation_v0

No historical file, result or conclusion is rewritten. Sections: (1) verified
issues of the two preceding rounds that this round had to check, (2) deviations
and repairs of this round, (3) numerical facts kept for traceability.

## 1. Preceding-round issues (verified, not rewritten)

| # | Verified issue | This round |
|---|---|---|
| 1 | `shared_structural_computation_generalization_v0` (sscg) calibrated REAL and NULL arms separately, so the post-calibration `B` matrices were not identical even though the pre-calibration parameters were | no NULL arm was run in the end (the Task C gate did not fire, §2.7). The P0 cache path clones the **post-calibration** state of the historical model (`B = b_gen`, bias, LN, output projection, reader), and `sp_p0.equivalence` verifies the identity to 0.0 |
| 2 | `scg_stageA.ridge_solve` still unpacks LSMR as `(x, itn, normar, …)`; SciPy returns `(x, istop, itn, normr, normar, norma, conda, normx)` | `sp_stageA.ridge_solve` implements the correct 8-tuple read for every solve and records `istop / iterations / norm_a / cond_a / relative_residual`. `scg_stageA` itself is untouched |
| 3 | `full_ego_seen` in sscg means "all candidate sub-structures are Fit-seen", not "the complete ego is isomorphic to a seen ego" | the name is not reused; this round makes no coverage-class claim |
| 4 | An R² from an unconverged LSMR solve is not a lower bound on generalisation | every solve reports `istop`; unconverged solves are labelled "lower bound" in the report (Task A `EXACT` on RAW-SCALED with α = 0.01 and D1 `FULL-DESC`) |
| 5 | sscg Stage A compared `ALL-RIDGE` on RAW counts with `ALL-SHARED-LINEAR` on RAW-SCALED counts | Task A applies one common transform family (RAW / RAW-SCALED / LOG) and reports each transform separately, so this confound is removed |

## 2. Deviations and repairs of this round

1. **Task A dense inner iteration budget.** The frozen rule is
   Fit-internal scaffold 85/15 α selection with `maxiter = 1500` (inner) and
   `maxiter = 4000` (full). To keep the round inside the wall-clock target, designs
   with dimension > 256 (only `FULL-DESC`, dim 1071) used `maxiter = 600`
   (inner) and `2000` (full); shared (≤ 128) and sparse `EXACT` designs kept the
   frozen budgets. α grids, atol and the selection criterion are unchanged.
   `FULL-DESC` solves report `istop = 7` on some channels → labelled lower bound.
2. **Task A transform coverage.** `EXACT`, `FULL-DESC`, `GLOBAL-128` were run on
   RAW / RAW-SCALED / LOG on D0 as frozen. On D1 the protocol only requires
   `EXACT, GLOBAL-128, FULL-DESC, SIZE-128, OCC-128`; they were run on RAW.
3. **`EXACT|RAW-SCALED` α selection.** The inner grid selected α = 0.01, whose
   inner solves did not converge (`istop = 7`). The full-Fit solve at α = 0.01
   also reports `istop = 7` on all channels; its R² is reported as a lower bound.
4. **Hybrid residual initialisation bug (found by the unit test).**
   The first `b_D0_SHARED+DIRECT` run initialised `A_res = D B_legacy[:, :4]`
   instead of exactly zero (`sp_model.copy_legacy_state` treated every direct arm
   the same). The engineering check "initial prediction without residual equals
   the shared baseline" failed in `tests/test_sp_units.py`. The arm was **re-run
   from scratch** after fixing the code (zero residual): Dev 0.6112 / Fit 0.3079
   at epoch 72 (buggy run: 0.6084 / 0.3591 at epoch 43, kept only here). No other
   arm was affected; the conclusion (residual hurts) is unchanged and is now
   reported from the correct run.
5. **Basis files are host-local.** `data/<split>/bases.npz` is git-ignored and was
   built independently on the analysis host (D0 sha `e67dc09d…`, D1 `…`) and on
   the compute host (D0 sha `10f15af9952d8965…`, D1 `6fd9e53d…`). The SIZE-128
   diagnostic is identical to all printed digits on both hosts
   (`column_gram` 233.03126424965956, `row_sq_norm_std` 4.9891408…,
   allocation `[16,24,24,32,32]`); only last-bit LAPACK differences remain, which
   changes the file hash. Task A (local) and Task C (remote) therefore use the
   same construction rule, not the same bytes. `analysis/basis_D0.json` is
   untracked because it is written by a host-local job (the tracked copy is
   `analysis/basis_D0_analysis_host.json`); the remote copy was moved to
   `/tmp/spsc_basis_D0_remote.json` before deploying.
6. **Pull artifact (not a scientific deviation).** The first `rr pull` captured
   `b_D1_SHARED-LIN` while that arm was still training; a later pull copied with
   `--no-clobber`, which kept the stale epoch-174 checkpoint next to the final
   epoch-262 `run.json`. The directory was re-pulled with overwrite. All 20 final runs
   were then checked for `RMSE(pred) == run.json best` (0 mismatches).
7. **Task C TAIL-NULL not executed.** The pre-registered rule required a D0 gain
   ≥ 0.015 over `GLOBAL-128`; the best D0 alternative (`OCC-128`) gained
   +0.0018, so no NULL was built and no dimension/PCA parameter was re-tuned.
8. **Official Valid not read.** No candidate satisfied the promotion gate
   (D0 **and** D1 positive, mean gain ≥ 0.015 **and** a pre-registered mechanism
   control). `OCC-128` is positive on both splits (+0.0018 / +0.0287, mean
   +0.0153) but the D0 task-C gate that would have produced its TAIL-NULL did not
   fire, so the arithmetic mean is not backed by a semantic control; reading
   Valid would have produced an uninterpretable capacity number. This is a
   deliberate gate interpretation, not an oversight. Official Test was never
   constructed.
9. **R2 fusion (optional branch) not executed.** Gate required a clearly valuable
   new shared representation; none was established (`OCC-128` is split-dependent,
   `FULL-DESC` is a capacity diagnostic only). Also no remaining wall-clock
   margin after Task A.
10. **λ = 0.1 ridge control not executed.** The trigger was "clearly lower Fit
    but worse Dev *and* within 0.02 of the baseline". `DIRECT-RIDGE` is 0.066
    behind the baseline on D0, so the trigger did not fire.
11. **Task A D1 interruption and resume.** The first D1 process computed
    `FULL-DESC`, `EXACT` and `GLOBAL-128` (values in `analysis/taskA_D1.log`) and
    then hit a missing local `data/D1/bases.npz` at the `SIZE-128` case. The
    bases were built locally and the D1 run was restarted with incremental JSON
    writing in the order `SIZE, OCC, GLOBAL, EXACT, FULL-DESC`; it was stopped
    after `EXACT` so that the D0 run could finish inside the wall clock. The final
    `analysis/taskA_D1.json` therefore contains `SIZE-128`, `OCC-128`,
    `GLOBAL-128` and `EXACT`; the D1 `FULL-DESC` value (0.5996 / 0.5632, α = 1,
    `istop = 2–7`, 964 s) is reported from the first pass and marked as such.
    No number was changed or re-selected.
12. **Task C `FULL-DESC` parameter count.** 72 069 parameters vs 11 717 for the
    128-d arms; reported as a capacity diagnostic only, as frozen.

## 3. Numerical facts kept for traceability

* `EXACT|RAW` on D0 reproduces the previous round's `ALL-RIDGE` anchor exactly:
  Fit R² 0.9934, Dev R² 0.9586 (`istop = 2`, α = 1).
* P0: `LEGACY-EXACT` (historical sparse code, read-only import) D0 Dev 0.5893
  (best epoch 173, the historical best epoch); `CACHE-LEGACY` 0.5926;
  `CACHE-PREACT` 0.6414, i.e. exactly the sscg `ALL-REAL` number (0.6414).
  D1 `CACHE-LEGACY` 0.6295 vs historical 0.6305.
* Sparse vs cached path (float64 check, `analysis/p0_equivalence_D0.json`):
  parameter identity 0.0, forward max |Δ| 3e-9, gradient max |Δ| 1.1e-7
  (relative 2.5e-7, q stored in float32), first AdamW step max |Δ| 6.9e-9,
  post-step forward max |Δ| 3.4e-9 → `pass = true`.
* Checkpoint replay: re-running `predict` from every `checkpoint_best.pt`
  reproduces `run.json → best.dev_rmse_raw` to < 1e-7 for all 20 runs.

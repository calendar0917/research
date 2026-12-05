# ERRATA — shared_structural_computation_generalization_v0

This file records (a) the verified implementation issues of the previous round,
(b) every deviation of this round from its own frozen protocol, and (c) the
corrections applied.  No historical file, result or conclusion is rewritten.

## 1. Previous round (`structural_role_sharing_route_8h_v0`, srsr-v0)

Verified by reading `code/rs_prepare.py`, `rs_data.py`, `rs_struct.py`,
`rs_model.py`, `rs_alllinear.py` and the saved assets.  The distinction between
"what was actually executed", "what the protocol intended" and "what this round
defines" is kept explicit.

| # | Actually executed | Protocol intent | This round |
|---|---|---|---|
| 1 | `rs_prepare.prepare` called `S.build_descriptors(d)` separately for CORE and ALL, so CORE had its **own** SVD basis over 1 013 roles | one common ALL-Fit basis | one `D_ALL` over 29 828–31 108 roles; `D_CORE = D_ALL[core_role_ids]`, `D_TAIL = D_ALL[tail_role_ids]`, no CORE SVD, no renormalisation.  Checked in `scg_checks.check_shared_basis`. |
| 2 | `rs_data.load_split` applied only `log1p(X)` (or `raw`); the `rms` transform required a CORE-only `col_rms` cache and was never used for ALL | common per-size scale | `s_k = max(1, sqrt(mean_v n_vk²))` from ALL Fit instances; `LOG`, `SCALED-LOG`, `RAW-SCALED`; identical scale for CORE/TAIL.  Checked by exact recomputation (`check_scale`). |
| 3 | `rs_model.forward` "early" branch aggregated `atom_pre` and applied LN+SiLU without `self.drop`; the local branch applied `Dropout(0.2)` | identical local regularisation | C3 runs LOCAL-S and EARLY-S with local dropout **0 in both** arms and the same reader dropout.  Checked in `check_local_early_dropout`. |
| 4 | `rs_alllinear.solve` unpacked `lsmr` as `res[1]=itn, res[2]=normar…`; in SciPy the tuple is `(x, istop, itn, normr, normar, norma, conda, normx)`.  The reported R² was always computed from `design @ coef`, so the R² values themselves are unaffected | correct diagnostics | `scg_stageA.ridge_solve` reads `istop, itn, normar, normA, condA, normx` at indices 1–6 and records `converged = istop ∈ {1,2}`. |
| 5 | `rs_alllinear._load_teacher` did `{k: handle[k] for k in handle.files}`, i.e. it read the Valid response keys as well | Train-only whitelist | `scg_common.teacher_load` opens only the explicitly allowed keys (`train_z`, `train_atom_ptr`, `train_row_id`, `train_n_atoms`, `train_atom_row`, `schema`, `k`, `z_sha256`). |

Consequences that are **new facts of this round**, not retroactive invalidations:

* The common basis costs CORE representation quality: the previous CORE-specific
  basis produced `SHARE-LIN-REAL` Dev 0.6261/0.6164 (D0/D1), while the same arm on
  `D_CORE = D_ALL[core]` reaches 0.6851/0.6468.  The ALL arm simultaneously
  improves relative to CORE in both splits, which is the comparison the previous
  round could not make under one basis.
* The per-size scale is not neutral: `SCALED-LOG` is 0.06–0.08 RMSE worse than
  `LOG` for every repeated arm on both splits.

## 2. Deviations of this round

1. **Stage A α-selection budget.**  The pre-registered 85/15 Fit-internal split is
   unchanged, but the inner solves used `atol = 1e-6`, `maxiter = 1500` (the
   frozen full-Fit solves use `atol = 1e-9…1e-10`, `maxiter = 4000`).  Reason:
   wall clock.  The selected α is 1.0 for both CORE and ALL on both splits.
2. **Shared-linear pseudo-inverse.**  The first Stage A pass used
   `numpy.linalg.lstsq(rcond=None)`.  On D1 with size ≤ 2 roles this produced a
   numerically unstable coefficient vector (Dev R² −2.58e7).  The shared linear
   arms were recomputed with a fixed relative cutoff `rcond = 1e-6` (truncated
   pseudo-inverse, the same cutoff for every shared arm).  The A2 value changes by
   < 1e-3; the unstable ladder entry is preserved in
   `analysis/stageA_D1.json → ladder[1].shared_linear_dev_r2_mean_previous`.
3. **Stage D matching strata.**  Matching of TASK / FREQ / RANDOM uses
   (size × Fit-DF **decile**) instead of quartile; quartiles produced a 2.6× root
   coverage imbalance.  With deciles the residual imbalance is 2.0× (TASK 6.3 %
   vs FREQ 12.9 % on D0), reported in §D of the report.  The NULL permutation
   keeps the (size × root class × DF quartile) hierarchy from the protocol.
4. **Stage D candidate screen thresholds** are the pre-registered ones
   (`|median corr| ≥ 0.05`, robust ≥ 0.02, ≥ 2/3 folds same sign, DF ≥ 10,
   ≥ 3 scaffolds); they were fixed in `PROTOCOL.md` before the run.
5. **Stage D OOF** trains with `early_stop=False`, `stop_at=124`, cosine horizon
   360.  Dev rows remain labelled in the data object (they are not the held-out
   fold) but no Dev quantity is used for stopping or selection.
6. **B4** ran on D0 only, as the protocol allows: no D0 arm improved on
   `ALL-REAL` (best B4 arm `ALL-SCORE` 0.6468 vs 0.6414), so the locked pair was
   not repeated on D1.
7. **C3** ran after the main C/B comparison rather than before it, on D0 only.
   With the measured gain (+0.2049 for LOCAL-S) the D1 replication condition
   (≥ 0.03) is met, but it was not executed for budget reasons; this is a
   missing confirmation, not a negative result.
8. **Seed 1 replication was run post-hoc.**  The pre-registered trigger (both
   splits positive at threshold) fired for `REAL_TAIL_INCREMENT_SIGNAL`, so the
   core triad `CORE-REAL / ALL-REAL / TAIL-NULL` was repeated with seed 1 on both
   splits (6 runs, 0.0786 A100·h).  It was executed **after** the final queue was
   locked and the one-shot Valid evaluation had completed, so it does not feed
   the final stop-epoch rule of the protocol (§11: the two-seed median would only
   apply to a pre-lock replication).  The result is reported as a robustness
   check only; no model, epoch or queue entry was changed afterwards.  The
   `REAL_TAIL_INCREMENT_SIGNAL` judgment is **not** threshold-gated on the seed-1
   run (the gate was already met at seed 0); it is reported because 4/4
   (seed × split) directions are positive.
9. **Stage E (R2 fusion)** was not executed.  The gate *allowed* it (best
   dictionary model 0.076/0.056 behind R2_REF on D0/D1, and Stage B/C gave a
   positive structural signal), but the remaining wall clock after the locked
   final queue was insufficient for importing the frozen `SENTENCE_BASE`,
   parameter-index verification, four arms and a D1 replication.  No claim about
   the fusion is made in either direction.
10. **Final Valid evaluation encoding bug.**  The first evaluation pass read the
    *Train* `q` cache for the two vocabulary arms (`vocab_task`, `vocab_task_null`)
    instead of building `q` from the Valid counts (the two other families build
    from Valid counts and were unaffected).  That pass produced RMSE 1.6317 /
    1.6614.  The encoder was fixed (`scg_assets.combined_q(..., valid=True)`
    rebuilds the vocabulary `q` from Valid counts), the models and the queue lock
    were **not** changed, and the evaluation was repeated once.  The reported
    values (0.7425 / 0.7263) come from the fixed encoder.  Consequence: the Valid
    label array was opened twice (both times after the lock); `final_official_valid.json` now records both passes under
    `evaluation_history` (`label_reads` is per process; two processes read once each).  This is a correction of an evaluation bug, not a
    model adjustment, and it is disclosed here because it touches the one-shot
    discipline.
11. **Deployment hygiene.**  `analysis/valid_encoding.json` and
    `analysis/final_official_valid.json` are written by the remote evaluation job;
    they were briefly tracked and then untracked so that later deploys would not
    collide with the remote's untracked copies.  Both files are re-added to git in
    the closing commit; no scientific content changed.
12. **The 0.6850 (previous round) and 0.6295 (RAW-GNN-V) numbers are performance
    coordinates from different recipes**, not paired comparisons.  In particular
    the previous round calibrated the generated first-layer weights to
    `1/sqrt(3P)` (CORE W row RMS 0.0181), while this round uses one common
    preactivation-RMS = 1.0 rule (CORE 0.223, ALL 0.159).  The subsequent
    LayerNorm makes the two close to function-class equivalent, but the
    optimisation trajectories differ, so the CORE regression cannot be attributed
    to the common basis alone.  Within this
    round all comparisons share one basis, one recipe, one reader and one input
    transform family.

## 3. Numerical facts kept for traceability

* The previous-round full-Train CORE/ALL content hashes are reproduced exactly
  (`c42b74f5…`, `78470441…`); D0/D1 too.
* The ALL descriptor basis computed here matches the previous-round *function*
  output exactly and the previous-round *saved* basis to `max |Δ| = 7e-9`
  (per-role cosine 1.0) — float32 storage, not a different construction.
* Remote and local `q` caches are bit-identical for all five final variants
  (`q_sha256` in each `run.json`).
* The first-layer decomposition is exact to 3e-6 for both traced arms (CORE and
  ALL) after using the *total* transform value per (atom, role) entry; the
  marginal `log1p(x) − log1p(x−1)` is used only for the masking intervention.

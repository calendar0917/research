# ERRATA — task_grounded_structure_discovery_v0

Append-only record.  No historical result is rewritten.

## 1. Protocol deviations

### 1.1 Stage-2 D1 was launched before the D0 Stage-2 gate was read

The protocol says Stage 2 starts with the three D0 arms and proceeds to D1 only
if `CORE+DISC` improves over both `CORE` and `CORE+MATCH` by ≥ 0.015.  The D0 and
D1 Stage-2 jobs were launched concurrently on the two GPUs.  D0 then failed its
gate (`CORE 0.6291`, `CORE+DISC 0.6361`, `CORE+MATCH 0.6409`), while the already
launched D1 arms returned `CORE 0.6362`, `CORE+DISC 0.6169`,
`CORE+MATCH 0.6390`.

Consequence: **the D1 Stage-2 arms are out-of-protocol and are not used to
establish Stage-2 success.**  The locked Stage-2 verdict is D0 `FAIL`; the D1
numbers are reported only as an exploratory appendix.  Their scaffold-bootstrap
CIs include zero for both gains.

## 2. Implementation defects found and repaired before any Dev result

### 2.1 Scaffold-equal aggregation included empty scaffold-id bins

`np.bincount` over sparse scaffold ids created empty bins.  Averaging over all
bins (instead of the non-empty scaffolds only) made the 10 % trimmed scaffold
mean exactly zero for every type; the first D0 discovery run therefore returned
`INSUFFICIENT_SUPPORT` with 0 eligible types.  Fixed by mapping scaffold ids to
contiguous codes before `bincount`; a unit test now covers the empty-bin case.
The D0 selection was rerun before any Dev intervention.

### 2.2 Absent-type check compared standardised and raw predictions

The initial discovery diagnostic compared the model's standardised output with
the OOF prediction in raw label units (max |Δ| 2.43).  Fixed by applying the
fold's `label_mean/std`.  The corrected check is 1.4e-7 on Dev and 2.4e-7 on Fit.
The selection was rerun before Dev.

### 2.3 Missing terminal Dev atom pointer

The Dev predictor built a pointer array of length `n_dev` and read `ptr[g+1]`,
which failed at the last molecule.  Fixed by appending the terminal offset.

### 2.4 Recipe-fidelity check was too strict

The round retrains the complete-Fit CACHE-LEGACY arm to epoch 174 and compares
it with the frozen checkpoint.  Epoch-1 training loss is **identical**
(0.9328093373), and two GPU reruns gave retrained Dev RMSE 0.59524 and 0.59486
vs the frozen 0.59258 (+0.00267 / +0.00228), but the state dict differs
(max |Δ| 0.23–0.38) because GPU reduction
order is not bitwise reproducible over 174 epochs.  The check now requires the
epoch-1 loss, the functional Dev result (≤ 0.01) and checkpoint replay
(≤ 1e-5), and reports the state difference as a diagnostic.  This is a check
definition, not a result change.

### 2.5 Remote worktree hygiene

Running the label-free preflight and checks rewrote tracked analysis JSON files
on the compute host (timestamps only).  Those generated copies were pulled,
recorded in the local commit, and the remote tracked files were restored before
deployment.  No research data or result was altered.

## 3. Scope notes

* OOF is **label isolation**, not complete structural-asset isolation: the ALL
  dictionary and basis come from the whole current Fit, as pre-registered.
* A structural intervention is a model intervention, not a chemical deletion or
  a causal claim.
* D0 and D1 are reused development splits; neither is a blind test.
* The discovered set is not the result of an unrestricted automatic structure
  search; it is the top 32 of the frozen 2 793 (D0) / 2 822 (D1) candidate
  library.

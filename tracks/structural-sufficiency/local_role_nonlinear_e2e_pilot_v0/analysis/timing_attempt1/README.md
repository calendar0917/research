# Timing precheck attempt 1 (naive wall-clock estimator)

This snapshot is kept as evidence of the first two-epoch precheck, run at
commit `a2e15b1e` (`rr run` `nlre-timing-20261204-235231-9e026c9b`).

- Estimator: `wall_seconds_including_setup / 2 * 360` per arm.
- Result: `0.2825 A100·h` → `COMPUTE_BLOCKED` (hard cap 0.15).
- Cause of the overestimate: a two-epoch window charges the one-time
  CUDA/import/process cold start to every epoch. The first epoch of the first
  arm took 1.03 s while its second epoch took 0.32 s; the other arms'
  steady-state epochs were 0.29–0.31 s. The per-arm wall/epoch values and the
  full epoch detail are in this directory.

The estimator was replaced (code-only change, commit `0e010392`) by a
cold-start-corrected model: measured fixed setup + steady-state epoch time ×
360, charging the maximum measured setup to each formal arm because each arm
runs in its own process. The precheck was rerun at that commit; the accepted
summary is `../timing_summary.json` (`0.1118 A100·h`, PASS under the 0.15 hard
cap, above the 0.08 target). Model, arms, data, recipe and the frozen protocol
are unchanged by this correction.

Keep this directory: it is the audit trail for the corrected estimator.

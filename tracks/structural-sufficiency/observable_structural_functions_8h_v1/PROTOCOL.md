# PROTOCOL — observable_structural_functions_8h_v1

Round: `observable_structural_functions_8h_v1`  ·  protocol id `osf8h-v1`
Base revision: `9934383b94666dbdec28acee75fc79f16764401b` (branch
`exp/observable-structural-functions-8h-v1`, worktree `/home/calendar/code/research-osf8h`).
Hand-over wall clock: 2026-12-03T15:38:56Z (2026-12-03T23:38:56+08:00).

## 1. Data boundary

The only real input is
`tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
(SHA-256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`,
Official Train 3360 / Valid 420, no Test row). It is read through
`rspl_data.load_real` (read-only reuse) and every label read goes through
`osf_common.LabelStore`, which enforces a per-stage row whitelist and appends to
`analysis/label_access.jsonl`.

Stages and permissions:

| stage | may read Train labels of | may read Valid labels |
|---|---|---|
| `stage` (D) | SourceFit, SourceDev, D support, D query | no |
| `predict-e` | SourceFit, SourceDev, E support | no |
| `score-e` | E support, E query | no |
| `full-train` | all 3360 Train rows (only after `analysis/E_SEALED.json`) | official evaluation only |

The split manifest `reuse_driven_structural_program_learning_v0/analysis/split_manifest.json`
is used as-is: **its `*_rows` are array row indices into the Train block**, not
official `row_id`s (this is the convention of the historical code,
`rspl_run.py`). SourceFit 2027, SourceDev 226, each D/E family 32 support and 32
query rows; support always the first `k` rows in the locked order.

Official Test is never opened; no OGB dataset object is constructed.

## 2. Structural records

Five species (W split by centre degree into W0 = degree 2 and W1 = degree ≥ 3):

* `V` one record per atom, fields = all 9 OGB atom categories;
* `E` two directed records per physical bond, fields = src atom, dst atom, bond;
* `W` one record per unordered neighbour pair of a centre, fields =
  `(end0, centre, end1, bond0, bond1)`, the basis averaged over the reversed
  role assignment so a symmetric direction is one instance;
* `P5` (edges `01,12,23,34`) and `T5` (`01,02,03,34`) every induced 5-node
  occurrence.  **Role pairing fix**: for one ordered mapping list every
  mapping's own key is computed and only mappings whose own key equals the
  minimum are kept (the old code zipped an unordered set of mappings with a
  differently ordered key list).  A node set is one instance whose
  (weight, weighted value) pair is the average over the legal mappings.

Base weights are species-uniform: every present species owns an equal total
base weight and instances are uniform inside a species; symmetric directions and
legal role mappings do not add mass.  `P5`/`T5` read the *same* `W` function
table; anchor positions are 2 (P5) and 0 (T5).

## 3. Model

For record `r` and channel `j`: positive split basis
`phi_r = softmax(R x_r / sqrt(L))`, local coefficients
`d_rj = phi_r . d_j`, `n_rj = phi_r . n_j`, context
`a_rj = base_r * softmax_j(S b_r)`, prediction

    yhat_G = sum_rj a_rj n_rj / sum_rj a_rj d_rj .

`R` is derived per `(bank, field-id, output column)` from a stable seed-0 stream
(shared fields share coefficients across scope candidates).  `S` is a fixed
seed-0 Gaussian divided by `sqrt(10)`.  `b` = log(1+atoms), log(1+bonds),
log(1+anchor degree), fractions of atoms at distance exactly 2 / 3 / >=4 or
unreachable from the anchor, and the graph degree-1/2/3/≥4 fractions,
standardised with **fit-row** statistics only (zero variance -> 0, clipped ±4).

Aggregation row `A_G` (one row per graph, 448 coefficient positions):
`A_G = M_G / (M_G d_prev)`, so `A_G d_prev = 1`, `yhat = A_G n / A_G d` and
`H_G = [A_G, -y_G A_G]`.  Operation-0 `P5`/`T5` mass flows back to the two real
`W` calls (half each) with the **`P/T` record's own anchor context**.

## 4. Fitting

Stage 1 (frozen `A`): three bounded weighted LS rounds on the source-fit rows,
  `min mean_G (M_G.(n - y_G d))^2 / (M_G d_prev)^2 + 1e-4 (||n||^2 + ||d-1||^2)/P`,
  `1/4 <= d <= 4`, `|n| <= 8d`, `mean_G A_G d = 1`, FP64.  The inequalities are
  structural (sigmoid/tanh reparametrisation, 0.1 % margin) and the single
  linear scale row is a quadratic penalty plus an exact final common scale
  (the model is homogeneous of degree one, so predictions are unchanged).
  L-BFGS-B is the solver; the residual of the scale row and the box violation
  after the exact rescale are recorded (< 1e-15 and 0.0 in every round).
  The best *actual* ratio MSE over {init, round 1..3} is kept.
Stage 2 (frozen basis/context/coefficients): the shared four-component
  operation mixture `pi` on the SourceFit rows, 3 IRLS rounds, ridge 1e-3.

Synthetic clean fits use the specified null-space SVD + feasible projection
(`osf_synth.fit_clean`); the rank/threshold diagnostics use unregularised SVD.

## 5. Adaptation arms (target side)

`POINT` fits `lambda in Delta^3` on the support labels, options
`0 = source generic record`, `1/2/3 = max/min/product`, ridge `alpha`.
`alpha in {1e-3, 1e-2, 1e-1}` is fixed once by the D1/D2 POINT mean at
k = 8,16,32 (ties to larger).  `CARRY` adds at most
`J = min(3, floor(k/8))` generalised-eigen directions of the target `B` matrix
against the source equation matrix `L`, with the scale tangent and the source
loss constraint `<= nominal + 0.01 sigma_fit^2`; `FREE-DIR` is the same fit with
the first `J` right singular directions of `B`.  `FRESH` refits the H-internal
old values from scratch (shared across equal `phi` groups) from the support
labels only.  `REWIRE` uses the alternative call pairings, `GLOBAL3` replaces
every instance of the family's template.  `ZERO` is the unchanged source
prediction and is the k = 0 entry of every arm.

## 6. Decision rules (locked before E)

* alpha: as above.
* candidate exclusion: SourceDev worse than the best candidate by > 0.03 raw.
* main adaptation: `CARRY` only if it beats `POINT` by >= 0.005 on the D1/D2
  k = 8,16,32 mean **and** at least one family has a non-zero admissible
  direction; otherwise `POINT`.
* candidate priority FIXED > LOCAL > JOINT > FT, then smaller scope; candidates
  within 0.005 prefer the earlier one.
* E thresholds: main vs ZERO >= 0.02 on `M_a` (E1/E2 x k=8,16,32 equal weight),
  vs the strongest same-start control >= 0.015, both families positive; the
  few-label claim needs both families within 0.01 of the better of REP/FRESH at
  32; the CARRY claim needs >= 0.01 better than POINT and FREE-DIR with source
  drift <= 0.02.
* full performance: `<= GX best + 0.020` (and `<= GX last20 + 0.020` when a
  trajectory exists).

All of these flags are written to `analysis/freeze.json` before E scoring.

## 7. Reproduce

```
# synthetic gate (independent generator, CPU)
python code/osf_synth.py                       # writes analysis/synth_gate.json
# correctness checks
python code/osf_checks.py                      # writes analysis/checks.json
# discovery (reads D query labels, never E)
python code/osf_run.py stage-d
# freeze + one-shot E predictions + seal
python code/osf_e.py all-but-score
# independent scoring (only command that reads E query labels)
python code/osf_e.py score
# full Official Train (after the seal)
python code/osf_full.py fixed
python code/osf_full.py gx
python code/osf_full.py competitiveness
```

Remote execution uses `rr` (host `res`, pool `res-gpu0`), commit-bound.

## 8. Post-hoc deviations (recorded after execution, not part of the freeze)

1. `osf_e.py predict` hard-codes `Scope("arms", "arms")` and does **not** read
   `freeze.json["scope"]`. The nine-row scope table was added after the first D run,
   so E executed under the fixed double-arm scope while the freeze record names the
   selected `arm/centre` scope (SourceDev 1.0296 vs 1.0280). Every reported conclusion
   is scope-invariant; E was not regenerated because that would have re-used already
   scored query labels.
2. The E seal was written twice (`2ef4c40c…`, then `28a2156f…`). The prediction arrays
   are bit-identical (the score matches to 15 significant digits); only the embedded
   `frozen` block changed (scope field). E query labels were therefore read twice after
   a seal, with identical predictions and no selection between them.
3. The D stage was run twice (`arms/arms` then the selected `arm/centre`); conclusions
   identical (`analysis/d_stage.json` is the second run).
4. Extension A (local joint fine-tuning) was rule-triggered but not executed: the round
   forbids inheriting historical weights and has no neural arm trained on the same Fit
   labels inside the budget. Recorded in `analysis/freeze.json`.
5. `load_stage` eagerly read the E query labels (3 times, in the predict path) before narrowing
   the store to support rows. The labels were never used by any computation, and
   `osf_e.py verify-predictions` recomputes all 52 sealed predictions with
   `with_query_labels=False` and reproduces them bit for bit
   (`analysis/E_verify_no_query_labels.json`). The access-control claim is therefore
   post-hoc verified rather than guaranteed by construction.
6. The GX full-Train reproduction lands 0.032 (best) above the historical seed-0 record
   despite the same recipe, seed and data sha; cause not identified.

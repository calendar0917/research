# ERRATA — discovered_structure_necessity_audit_v0

Append-only.  No scientific result is rewritten.

## 1. First Experiment-A jobs stopped after training on an over-strict batch-order hash

The first D0/D1 jobs (`dsna-a-d0`, `dsna-a-d1`, commit `c59f809b`) trained all
six arms, then raised `batch order differs` while assembling the report.  The
cause is benign: early stopping gives the three arms different `epochs_run`, so
their full `batch_order_sha256` (a hash of the concatenated epoch permutations)
must differ even though the per-epoch permutations are identical.  No result
JSON was written and no arm was re-trained.

The check was replaced by (a) recomputing the RNG's epoch permutations and
matching each arm's full hash, and (b) comparing the common epoch prefix.  The
already trained checkpoints were reused with `--reuse` (`dsna-a2-d0` /
`dsna-a2-d1`, commit `a5a34a68`).  The six arms are exactly the first-run
checkpoints; the reuse script only recomputes metrics.

## 2. Signed response convention

The protocol's response is `delta = pred_full - pred_masked`, so that the
requested identity

```
C = (y - pred_masked)^2 - (y - pred_full)^2
  = 2 (y - pred_full) delta + delta^2
```

holds exactly.  An earlier draft used the opposite sign; it was corrected
before the final B runs.  All committed B results use `pred_full - pred_masked`
and the decomposition closes to < 1e-14.

## 3. Scope of the core count identity

`core_without_extension = 0` is a statement about the **target-extension
molecules**, not about all Fit molecules.  The common core occurs 358/361 times
in Fit (D0/D1), while the target scope contains 348/352 of those occurrences;
10/9 core occurrences lie in molecules outside the three fixed extension types.
This distinction is kept in REPORT and the JSON.

## 4. D0 alone reaches the numerical necessity threshold; the global gate does not

D0 has `harm_retrain = 0.0167` and `specificity = 0.0178`, both just above
0.015, but D1 is negative on both.  The per-split check therefore records
`retrained_necessity: true` for D0; the pre-registered cross-split gate in
`analysis/necessity_gate.json` is **false**.  The global verdict is
`NOT_ESTABLISHED`; the per-split flag is not a round conclusion.

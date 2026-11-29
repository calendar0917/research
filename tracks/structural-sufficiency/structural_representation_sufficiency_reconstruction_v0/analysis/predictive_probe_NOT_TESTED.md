# Phase 3 — NOT_TESTED

Status: **`NOT_TESTED__NO_SUPPORTED_MISSING_INFORMATION_FEATURE`**

The conditional task probe (COUNT-BASE / COUNT-PROXY / INSTANCE-REAL) was **not executed**.
The frozen entry gates require a residual organisation feature with

* real variation inside D_fit,
* >= 30 D_fit molecules with a non-zero value,
* >= 10 D_fit scaffolds supporting it,
* not explained by the Phase-1B count formulas.

The largest residual (`R_missing[216->280]`, the unlisted 4-node union type of the 216->280
containment relation) has **23** D_fit molecules and **17** D_fit scaffolds, i.e. it fails the
molecule gate. All other residuals are smaller (7 / 3 / 2 / 0 molecules). No label, prediction
or Test row was read to reach this decision.

Consequences, stated explicitly so nothing is over-read:

* no `predictive_probe_metrics.csv` numbers exist; the CSV carries an explicit `NOT_TESTED`
  status and empty metric columns rather than fabricated values;
* no `TASK_RELEVANT_MISSING_INFORMATION` label and no `NO_DETECTED_TASK_VALUE` label;
* 0.0 of the 0.5 A100-hour budget was used; no GPU job was launched;
* the count-only ridge diagnostic in `organisation_recovery.json` (counts -> `R_missing`) is a
  *recoverability* diagnostic, not a task probe, and is labelled as such.

Machine-readable record: `analysis/predictive_probe_contrasts.json`
(`training.started = false`, full gate table, frozen arm/recipe definition).

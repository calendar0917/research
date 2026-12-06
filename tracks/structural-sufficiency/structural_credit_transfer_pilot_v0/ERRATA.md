# ERRATA — Structural Credit Transfer Pilot v0

Deviations from `PROTOCOL.md` (all before the affected formal run) and from the task's
written instruction list, plus the engineering fixes that were needed. Nothing here changes a
pre-registered threshold, contrast or endpoint after seeing a query label.

Ordered by when it happened.

---

## E1. The LCRC train cache is byte-different on the compute host but content-identical

**Symptom.** The first base-training launch aborted in `sct_common.load_lcrc_train()` with
`sha256 mismatch: 1aef7f21… != 8777494f…`. The remote cache file was re-saved by a different
torch build (the file is git-ignored, so each machine keeps its own copy).

**Diagnosis.** `content_fingerprint` (a hash of every array's dtype, shape and bytes) is
`ded004e8a0c03af31413b0f8d0e8223d80c6ba424a2cbd34db42e16c9b85459b` on **both** machines,
identical to the value frozen by `zinc_local_relation_composition_v1`. Labels hash
`f0222d20…` and the P3 `object_source` hash `14326a7a…` also agree.

**Fix.** Asset gates now pin **array/state content**, not file bytes: `keys.npz`
(`892a29e3…`), `support_sets.npz` (`3105f0ea…`), `lc_train.pt` (`ded004e8…`), and the SSL
encoder **state** hash (`8f98c5e7…`). Both the observed file sha and the expected values are
recorded in `analysis/asset_fingerprint.json` and `analysis/provenance.json`. The
atom-level identity audit (G1/G2) is unchanged and re-derives every rooted key from the graph
anyway.

**Effect on the science.** None: the graphs, features, labels and keys are byte-identical.
Recorded so that nobody later mistakes the file hashes for tampering.

## E2. `model.initial_state_sha256` in the base record is a *file* hash

The field held the sha256 of `initial_state.pt` (serialisation-dependent), not the parameter
hash that the freeze asserts. Renamed to `initial_state_file_sha256` and paired with
`initial_state_parameter_hash` (`11c698ae…`, the value asserted against
`configs/frozen.json`). The assertion itself was active during the run and passed, so the base
model provably started from the frozen initialisation.

## E3. The NULL matching rule has four criteria, not three

The instruction lists three priorities (k1 parent, root atom type, degree) and a label/prediction
-blind rule. Implemented as written for the first three (binary terms with weights 8/4/2, so the
order is strict) **plus** a fourth, strictly weaker, banded rarity term
`floor(|log1p(sup_target) − log1p(sup_candidate)| / 1.0)`, and a 0.9 uniform jitter that only
breaks exact ties. Frozen in `PROTOCOL.md` §7.2 before the intervention.

**Why.** With only the three stated criteria the controls are badly rarity-mismatched: median
official-train molecule support of the selected keys is 73 (mean 476) versus 12 for `TARGET`, so a
`TARGET` advantage could have been "rare versus common environment" rather than "target versus
non-target". With the banded term the medians are 18/19 versus 12.

**Measured consequence and its cost.** `k1`/type/degree match rates are unchanged (22.2 % /
87.5 % / 81.5 %). The band was chosen (1.0 in log1p space, i.e. ≈2.7× in molecule count) to leave
genuine randomness: the two NULLs select different roots on **132 of 451** donors (mean symmetric
difference 29 %). A finer continuous term made the two NULLs nearly identical (15/451), which
would have collapsed them into one deterministic control.

**Residual limitation.** The rarity distributions still differ (`TARGET` q50/q75/q95 =
12/16/25; `NULL0` = 18/55/430). Reported in PROTOCOL §7.2 and REPORT §4 Q3; the data show no
relation between key support and the per-key contrast (ρ = 0.08, p = 0.45), so it does not
rescue or create the result either way.

## E4. Gate tolerances (G4, G10)

* **G4** (mask = all ones must reproduce the plain-backward encoder gradient): the identity is
  exact in exact arithmetic, but the extra identity consumer changes float32 accumulation order,
  giving 3e-8 absolute on a gradient norm of 39.5. The tolerance was set to 1e-6 absolute
  (≈7.5e-10 relative) instead of 1e-12, and the relative value is recorded.
* **G10** (atom renumbering invariance): CUDA `index_add` accumulates with atomics, so a
  renumbered graph cannot be bitwise identical. The comparison is relative to the largest
  gradient entry with a 1e-4 bound; the measured values are recorded in
  `analysis/engineering_gates.json`.

Neither gate was relaxed after seeing a scientific result; both were edited before the gates were
first executed on the GPU, and both remain far tighter than any effect discussed in the report.

## E5. Missing `cache/plan.npz` on the compute host

The routing plan is git-ignored and was only built locally, so the first mechanism launch died on
a missing file. Fixed by running `sct_assets.py --stage all` first **inside the same job**, i.e.
the plan is now rebuilt from the frozen assets on the machine that uses it. The rebuild produced
an identical `D` (rows sha256 `ff2c153d…`), identical NULL selections (`NULL0_vs_NULL1` 132/451)
and identical support-gate values; only the timestamp and the recorded commit differ between the
local and remote copies of `analysis/mask_audit_plan.json`.

## E6. Scoring ran on the compute host, not locally

`sct_eval.py` unlocks query labels only when it is handed the sha256 of the sealed prediction
archive, which lives on the machine that wrote it. The scoring job therefore ran on `res`
(`res-local` pool, CPU only) and the tables/figures were pulled afterwards. The lock, the archive
hash and the label-access log are unchanged by this; the eval run's own access log is
`analysis/eval_label_access.jsonl` (`unlock` then `read` for `Q_target`/`Q_background` only).

## E7. Analysis-only additions after the freeze

`sct_figure.py`, `sct_supplement.py` and `sct_ledger.py` were written after the freeze. They read
only frozen artefacts, compute no new endpoint, and cannot alter a registered number.
`sct_supplement.py` originally bootstrapped the `FULL − NULL` margin with independent index sets;
it was corrected to the paired-by-molecule bootstrap used by the registered contrasts (the
unpaired value is kept in the file as `ci_unpaired_reference` for transparency).

## E8. G11 is recorded as a derivation, not as an inline gate boolean

`analysis/engineering_gates.json` runs before the arms exist, so it can only leave
`G11_update_and_finiteness` as a pointer. The check is re-derived from the committed arm
records by `sct_supplement.g11()` and stored as
`analysis/supplementary.json → G11_derivation` (all eight arms: completed, every logged step
finite, every update norm equals the calibrated `δ` to ≤ 7.3e-8 relative, encoder changed exactly
for the arms that update it, reader bitwise frozen exactly for the arms that freeze it).
`G12` is evidenced by the three append-only label-access logs (only `D` before the lock, `Q`
only after).

## E9. Remote checkout housekeeping

`rr deploy` refused twice because the compute copy held untracked files that are now tracked
(`.rr-dirty-backup-20261206/`, and this round's own analysis outputs). They were verified by
sha256 (or, for the round's own outputs, copied to `.rr-keep-20261206/`) and moved aside; the
incoming committed versions replaced them. No tracked file was edited on the remote.

---

## Nothing else deviated

* No Official Valid or Test read; no Teacher; no distillation; no extra labels.
* No hyper-parameter search, no extra seed, no extra dataset, no extra step count.
* `D`, the target keys, the `NULL` controls, `δ`, `η`, the bars and the labels were fixed before
  the first formal run and are unchanged in `configs/frozen.json`.
* The primary endpoint stayed step 10; steps 1 and 5 are reported only as trajectory diagnostics.

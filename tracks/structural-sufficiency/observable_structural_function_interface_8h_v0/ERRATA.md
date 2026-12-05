# ERRATA

Round `observable_structural_function_interface_8h_v0`.

## E1 — remote worktree had two modified tracked files before the round

At T0 the `res` checkout was dirty in

* `tracks/structural-sufficiency/quadratic_structural_response_pilot_v0/analysis/replay.json`
* `tracks/structural-sufficiency/quadratic_structural_response_pilot_v0/results/resource_ledger.json`

They were regenerated on the compute host by a previous round's run. To keep the
repository's "remote checkout is a compute copy" rule without discarding those
bytes, they were copied to `/home/hxy/cy/research/.rr-dirty-backup-20261206/`
(untracked) and only then restored to the committed revision so that `rr deploy`
could proceed. No scientific file was modified or deleted.

## E2 — graph caches prepared on the workstation, not on the compute host

`rdkit` is an optional `lipo` extra in `pyproject.toml` and is deliberately not
installed in the compute environment. The three graph caches
(`lipo.pt`, `zinc.pt`, `panel.pt`) were therefore built locally by the committed
code (`code/run_prep.py`) and shipped to `res`. The remote bootstrap
(`code/run_bootstrap.py --skip-prep`) recomputes and verifies every cache
SHA-256 against `analysis/support_audit.json` before any training starts, and the
same hash is recorded inside each arm's `metrics.json`. No training input was
generated or altered on the compute host.

## E3 — `reasm_graph` is not used as a cell filter

SFEC marks `reasm_graph = -1` ("not evaluated") for 98.8% of the 1M cells
(57,873 of 4,824,824 are `1`). Treating `-1` as a failure would have discarded
almost the whole crossed-function universe. Reassembly is instead verified
directly on every selected cut: all 7,164 panel fragments and all 3,306 MolLipo
cuts and all 9,190 ZINC cuts pass the independent `Assemble(C,S,attachment)`
check (nodes once, edges once with bond attributes, both dummies carry the cut
bond type, all node attributes preserved).

## E4 — the panel fell back to K=2

K=3 (four references) failed the frozen support gate
(Fit 166 < 512, Monitor 39 < 128, Check 43 < 128), so the single permitted
fallback selected three references with the same rule before any label read:
`*C`, `*CC`, `*C(C)C`. K was fixed at 2 afterwards and never revisited.

## E5 — "each cell corresponds to exactly one distinct full-molecule identity"

This was implemented literally as cell multiplicity == 1 (one distinct
molecule identity per retained `(C,S,bond)` cell). The consequence is a 7,164-cell
panel (1,191 contexts) rather than the 3,072-context cap. All support gates still
pass, and the panel keeps 3,591 non-reference cells with 39 sufficiently
supported non-reference structures in Fit.

## E6 — pooled-dropout module stayed active during evaluation (fixed, re-run)

`osfi_train.run_arm` created the pooled-representation `Dropout(p)` in the
training loop and passed it to the evaluation helper as a separate module. The
helper called `model.eval()`, which does not reach a module that is not part of
the model, so MolLipo evaluation (p = 0.10) sampled dropout and *checkpoint
selection used a noisy Dev score*. ZINC used p = 0 and is unaffected.

Fix: the dropout is registered as a model submodule (`model.drop = dropout`) and
the evaluation helper also calls `dropout.eval()`; evaluation is now bitwise
deterministic (repeat-evaluation max |Δ| = 0.0, verified). All six branch A arms
were re-executed with the fixed code in one revision. The first-pass MolLipo
artefacts are kept under `results/branchA_pass1_dropout_bug/` with a README.
The ZINC arms are *not* bitwise reproducible across the two passes: their first
six epochs agree to ~1e-8 and they diverge from about epoch 7–10, i.e. the two
passes are different kernel/runtime states of the same recipe, not the same
arithmetic trace. The reported ZINC coordinates are the re-run; the first-pass
BIND-minus-MEAN gain was 0.2216 against 0.2236 in the re-run (0.9 % relative),
and the per-arm best-MAE difference is 1.3 %–5.4 %. That run-to-run spread is
reported in the ledger and is larger than several thresholds in this round, so
it is a limitation of the single-seed ZINC evidence, not only of the MolLipo
fix. No threshold, metric definition, split, seed or model was changed; the
oracle screen and the panel freeze are untouched by this bug.

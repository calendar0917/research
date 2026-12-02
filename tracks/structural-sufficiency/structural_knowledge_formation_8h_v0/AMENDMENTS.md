# AMENDMENTS — deviations from the frozen protocol, in order of appearance

Everything here is recorded *before* the affected results were read, and is
reported again in `REPORT.md` §"Deviations".

## A1. Phase-0 overrun

T0 was 2026-12-02T16:32Z (2026-12-03 00:32 host time, `+08:00`).  `analysis/checks.json`
(17/17 PASS) was produced at host time 01:03, i.e. T0+31 min, inside the 45-minute target
but later than the intended freeze because the first exact-identity implementation used
`pynauty.certificate` on the coloured incidence graph and was found **not injective with
respect to the colouring** (a gate caught it: two different rooted R2 egos with different
atom-colour multisets produced identical certificates, 738 conflicting train atoms,
`r1_r2_conflicts = 799`).  The identity definition was therefore moved to the repository's
own complete-individualisation canonical form
(`structure_context_support_v1/code/attributed_canon.py`), which *is* exact; the incidence
graph + `pynauty` path is retained only as an independent invariance cross-check.  No
scientific definition changed: the protocol asked for an exact canonical certificate of a
root-distinguished attributed induced ego, and that is what is now used.

## A2. The first timing measurement omitted host batch construction

`skf_timing.time_outer` originally started the clock *after* `lc_data.collate`.  For a
237k-parameter model whose per-update GPU work is ~14 ms, host collate is ~17 ms, so the
measurement understated the real per-update cost by ~2.2x (BASE measured 0.0145 s/update;
the real training loop runs at ~0.027 s/update).  The measurement was re-run with the
batch construction inside the timed region (`configs/timing.json`,
`configs/timing_measured_incl_build` content folded into `configs/timing.json`,
`note` field), giving ERM 0.0316 s and INFER 0.1350 s per outer update (ratio 4.28).

## A3. Horizon: H = 400, not 600

The corrected timing makes the largest feasible `H` under the frozen inequality
`1.20*(4 ERM full + 5 INFER to H + grid evals) + consumed <= 10.5 A100·h` equal to **400**
(H=600 would project 13.0).  `configs/execution_plan.json` and `configs/timing.json`
record the full horizon table.  Consequences:

* `BASE`, `E-G`, `E-R`, `E-N` run the full 600 epochs (they are cheap: 0.42 A100·h each).
* `I-G`, `I-R`, `I-N`, `I-RC`, `I-NC` run the common horizon **H = 400**.
* Stage C (extension to 600) is therefore still meaningful and is decided by the frozen
  stage-C screen.

An earlier deploy mistakenly launched `E-G`/`E-R`/`E-N`/`I-R` with `--epochs 600`.  It was
cancelled after ~90 `E-G` epochs; `E-G` was then resumed from its own resumable checkpoint
(epoch 90) with the same 600-epoch LR schedule, so the horizon and schedule are unchanged.
The cancelled run cost is charged to the budget ledger.

## A4. Remote working-tree hygiene

Two deploy attempts were blocked by **untracked** files in the remote compute checkout:
`common_readout_cross_dataset_v0/analysis/test_freeze_reverify.json` (a stale copy of a
*committed* historical file) and, later, `structural_knowledge_formation_8h_v0/configs/
timing.json` + `analysis/timing.json` written by the timing job into tracked paths.  They
were moved aside on the remote (`*.remote-untracked-20261202.bak`, `/tmp/skf_remote_stale/`)
or removed.  No tracked scientific file was edited on the remote.  Lesson applied
afterwards: formal jobs write only under `runs/` (git-ignored) and results are pulled.

## A5. The host is shared with unrelated GPU jobs

`nvidia-smi` showed three long-running `Graph_mae/train_100node_*.py` processes that are
**not** part of this round, occupying both A100s for the whole session.  All timings and
wall-clock figures in this round are therefore measured under contention; the per-update
costs used for the horizon decision already include it.  Memory stayed below 2 GiB per GPU
(no OOM risk, no stacking of my own formal runs on one device).

## A6. `inner_solve` shared-helper fix

The shared `skf_solver.inner_solve` helper (used by the MolLipo stage) passed
`retain_graph=False` to `torch.autograd.grad(..., create_graph=True)`, which frees the
second-order graph and breaks the unrolled outer backward.  The ZINC INFER path uses
`episode_solve`, which never had this flag, so no ZINC result is affected.  Fixed before
any formal MolLipo run.

## A7. Two ZINC ERM arms ran from an earlier commit

`BASE` ran from commit `f6fa6724`; all other arms run from `8a715f3c` or later.  The diff
between them is confined to `skf_timing.py`, `skf_diagnose.py` and the INFER-only loss
statement in `skf_train.py`; the BASE/ERM arithmetic is byte-identical (verified by the
`BASE` result landing at 0.076218, within noise of the historical 0.076582).

## A8. ZINC `theta` initialisation is *not* the historical per-epoch-evaluated checkpoint selection

`BASE` and every other arm use the same 10-epoch grid, but the historical LCRC-A number
(0.076582) was selected on a **per-epoch** Valid grid.  `BASE` is therefore compared to
history only as a sanity check, and all formal contrasts are made against this round's own
`BASE` / `E-*` arms on the identical grid.

## A10. MolLipo hyper-parameters: the brief's prose and its enumerated numbers disagree

Section 13.2 of the task says "reuse the historical L-COMMON `Rf` recipe" and then lists
`3e-4 → 1e-5 per-step cosine, no warm-up, weight decay 1e-3`.  In the repository,
`gr_common.RECIPES["Rf"]` is `peak 1e-3, min 1e-5, weight decay 1e-5, 5-epoch linear
warm-up`, while `3e-4 / 1e-3 / no warm-up` is `RECIPES["R3"]`.  The enumerated numbers were
frozen in `configs/frozen.json` **before** training and were kept, because the round's
contrasts are all internal to it.  Consequence, stated in the report as a limitation:
`L-BASE` (0.641154) is the round's own matched control and is **not** a replication of the
historical `L-COMMON` seed-0 number (0.629572, `Rf`, per-epoch selection grid); the
historical MolLipo numbers are quoted for context only.

## A11. Stage C: the horizon extension was applied to `I-N`, not to `I-G`/`I-R`/`I-RC`

Section 12.2 names `I-G`, `I-R`, `I-RC` as the extension candidates.  At `H = 400` **none of
them** passes the frozen screen, but the screen *did* fire for the third §12.1 pair:
`I-N` is 0.080033 against `E-N`'s horizon-matched 0.084217 (`gain_best = +0.004184`,
`gain_end = +0.004283`), and `E-N` already runs the full 600 epochs, so the paired control
exists.  The extension was therefore applied to `I-N` only (400 → 600, resumed from its own
resumable checkpoint with optimizer/RNG/plan/LR schedule restored).  No arm in the named
candidate list was extended, and no REAL/NULL claim is made at the full horizon.

## A12. MolLipo arm set

The default MolLipo group (`L-BASE`, `L-E-R`, `L-I-R`, `L-I-N`) was executed because ZINC
produced no positive overall performance signal, which is exactly the §13.3 branch
("ZINC 全部无正性能信号，但数学实现有效，且预算允许，仍执行默认 MolLipo 组").  The
`L-I-RC`/`L-I-NC` substitution branch and the `L-E-G`/`L-I-G` branch were not triggered:
`I-RC` did not beat `I-R` and `E-R` *and* `I-NC` (see `analysis/branch_decisions.json`), and
the only screen that fired at `H` was on the NULL arm, which is not a §13.3 trigger.

## A13. `I-RC` also taken to 600 epochs (not screen-selected)

`I-RC` is the best non-`BASE` arm of the round (0.079143) and its *selected* checkpoint is its
**last** grid point (epoch 400), i.e. the frozen horizon truncates it while it is still
improving — the same condition that §12.2's under-convergence escape clause uses for `H ≤ 200`.
It was therefore resumed 400 → 600 from its own `resumable.pt` (optimizer, RNG, plan and LR
schedule restored), after `I-N`'s extension, on the other GPU.

Scope of the claim, fixed before the run: `I-RC`@600 may be compared to `E-R`@600 (a
full-horizon ERM control exists), but **not** to `I-NC` (which stopped at 400), so nothing in
this round establishes a full-horizon *coupling* effect. `I-NC` was not extended, and no other
arm was.

## A14. Diagnostics re-run on the extended checkpoints; one deployment re-instantiation does not reproduce

After A11/A13 the formal artefacts for `I-N` and `I-RC` are their `H = 600` checkpoints, while
`I-G`/`I-R`/`I-NC` remain at `H = 400` (their final horizon).  `skf_diagnose.py` was therefore
re-run for `I-N` and `I-RC` on the 600-epoch checkpoints and those two rows of
`analysis/state_inference_summary.json` / `analysis/state_interventions.csv` were replaced, so
that every diagnostic row refers to that arm's *own final artefact* (the 400-epoch snapshots are
kept as `runs/i_n_s0/*.H400`).

While merging, one reproducibility defect surfaced: re-instantiating `I-NC`'s frozen artefact
through the diagnostic code path gives Valid 0.080208 instead of the 0.079299 recorded by the
training loop, while every other arm reproduces to the last printed digit.  `I-NC`'s `P` sits
exactly on the `λ_min = 0.25` floor, so its Cholesky is on the edge of the numerical regime and a
different linear-algebra backend perturbs `w`.  It is recorded as a limitation (§12.9) rather
than smoothed over; within `state_interventions.csv` all columns share one code path, so the
intervention contrasts are unaffected.

## A15. `REPORT.md` is generated from `REPORT.template.md`

To guarantee that no number in the prose can drift from the records, the report is rendered by
`code/skf_report.py` from `REPORT.template.md` plus `analysis/*`; all 139 `{{TOKEN}}` markers are
resolved from artefacts (an unresolved marker is a hard error).  The template is committed next
to the rendered report.

## A16. Gate re-verification kept separate from the pre-training record

The 17 gates were re-run after the round finished, on a different machine (the workstation, not
`res`), to check that nothing in the final code had drifted.  Verdicts are identical (17/17) and
both hashes (`eee1af30…` registry, `11c698ae…` initial `theta`) match to the byte; only last-digit
round-off in G13/G14/G15 and the wall time differ.  The re-run is written to
`analysis/checks_reverify_cpu.json` and **`analysis/checks.json` is left exactly as produced
before formal training**, so the "gates passed before any training" provenance cannot be
confused with a post-hoc check.  Both gate runs are CPU-only (`cuda_available: false`), which is
why the residual differences are run-to-run kernel nondeterminism rather than a device change.

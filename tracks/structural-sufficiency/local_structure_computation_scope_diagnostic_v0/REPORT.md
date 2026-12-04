# REPORT — local_structure_computation_scope_diagnostic_v0

- Round: `tracks/structural-sufficiency/local_structure_computation_scope_diagnostic_v0/`
- Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen in commit
  `22ea925a007b624279de072b63bc2fb788f1a5f4`
- Check/infrastructure fix commit: `8052d9b5be949725243fb262097ccd60c3d8540c`
- Formal training ran on revision `8052d9b5be94` (no code change during any unit)
- Execution regime: `res` / `a100-2`, A100-SXM4-40GB ×2, driver 550.163.01,
  torch 2.5.1+cu124, process backend. GPU0 was occupied by an unrelated
  external process (98% utilization, 21 GB) for the whole window; **every unit
  ran sequentially on the idle GPU1** (`CUDA_VISIBLE_DEVICES=1`).
- Data: isolated MolLipo Train/Valid cache (sha256 `f737da46…`), Train 3360 /
  Valid 420, Train 90,514 / Valid 11,467 real root atoms. **Official Test was
  never constructed, read or evaluated** (`test_accessed=false` everywhere).
- Three formal units completed (seed 1, 360 epochs each): `CLEAN-s1`, `RAW-s1`,
  `CLEAN-V-s1`. `LOCAL-s1`, `INHERITED-NS-s1`, `RAW-R3-s1` were not started
  because the frozen gate did not trigger them.

**One-sentence conclusion.** On the second seed the strong CLEAN performance
replicates at the historical strong coordinates (Final 0.6124, Last20 0.6121)
but *not* at the 0.5657 level, and the large RAW loss disappears (RAW − CLEAN =
−0.0017 Final / −0.0013 Last20, far below the 0.030 trigger), so per the frozen
rules the input-scope diagnosis (LOCAL, stereo deletion, radius 3) stops;
disabling the learned pooling Q under SN-V keeps the arm within the 0.020
margin and at the strong coordinates (Final 0.6193, Last20 0.6184).

---

## 1. Stage A — seed-1 replication of CLEAN and RAW

Both arms share the same seed-1 untrained encoder
(`30a21d58d6e9…`), the same seed-1 reader (`6e41ecaff3d3…`), the same
orthonormal K=4 projection (`beb8360abc42…`) and the same 360-epoch batch order
(`359c135511da…`), all different from the historical seed-0 streams
(`c95e551d…`, `2d15bc42…`, `85582e73…`).

| Arm | Seed | Radius | Input | Reader | Train@final | Best (epoch) | Final | Last20 | A100 h |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| CLEAN-s1 | 1 | 2 | INHERITED 60+13 | SN-D | 0.106430 | 0.592078 (164) | 0.612419 | 0.612104 | 0.2029 |
| RAW-s1 | 1 | 2 | RAW 28+5 | SN-D | 0.126320 | 0.600798 (260) | 0.610712 | 0.610795 | 0.2080 |
| CLEAN-V-s1 | 1 | 2 | INHERITED 60+13 | SN-V | 0.104335 | 0.606798 (251) | 0.619268 | 0.618369 | 0.2079 |

Parameters 464,646 per arm (encoder 340,485 + reader 123,649 + W 512); K=4 with
no 128-dimensional bypass (`analysis/checks_pretrain.json`, groups 2/4).

### 1.1 Fixed reference check

| Coordinate | Threshold | CLEAN-s1 | Pass |
|---|---:|---:|---|
| Final ≤ | 0.625781 | 0.612419 | **yes** |
| Last20 ≤ | 0.623320 | 0.612104 | **yes** |

**`STRONG_CLEAN_REPLICATED`.** CLEAN-s1 stays competitive with the historical
strong model. It does **not** reproduce the 0.5657-level E4-CLEAN result: the
stricter history-plus-0.020 coordinates (Final ≤ 0.585739, Last20 ≤ 0.584007)
are both missed, and its Best (0.5921) is 0.0406 worse than seed 0's Best
(0.5515).

### 1.2 Fixed gap check

Δ_RAW = R_RAW − R_CLEAN:

| Metric | CLEAN-s1 | RAW-s1 | Δ_RAW |
|---|---:|---:|---:|
| Final | 0.612419 | 0.610712 | **−0.001707** |
| Last20 | 0.612104 | 0.610795 | **−0.001308** |

Both differences are below 0.030 (and negative, i.e. RAW is marginally
*better*): **`RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE`**.

Paired per-Valid-row bootstrap (2000 resamples, seed 1703, official row ids,
Final raw-target RMSE difference; Δ = R_RAW − R_CLEAN, positive = RAW worse):
point −0.001707, 95% CI **[−0.045481, +0.041767]**, P(Δ>0) = 0.440. The CI is
reported as required and does not replace the fixed 0.030 gate.

### 1.3 Seed 0 versus seed 1

| Arm | Seed | Best | Final | Last20 |
|---|---:|---:|---:|---:|
| CLEAN (E4-CLEAN / CLEAN-s1) | 0 | 0.551457 | 0.565739 | 0.564007 |
| CLEAN (E4-CLEAN / CLEAN-s1) | 1 | 0.592078 | 0.612419 | 0.612104 |
| RAW (RAW4 / RAW-s1) | 0 | 0.609289 | 0.641820 | 0.639754 |
| RAW (RAW4 / RAW-s1) | 1 | 0.600798 | 0.610712 | 0.610795 |
| RAW − CLEAN | 0 | +0.057832 | **+0.076081** | **+0.075747** |
| RAW − CLEAN | 1 | +0.008720 | **−0.001707** | **−0.001308** |

Two seeds only; no cross-seed distribution is estimated. The CLEAN seed-0 → 1
change is +0.0467 Final / +0.0481 Last20; the RAW change is −0.0311 / −0.0290,
so the seed-to-seed variation of these arms is of the same order as the
seed-0 CLEAN/RAW difference itself.

## 2. Stage B1 — transparent second-moment readout (CLEAN-V-s1)

Only Q is removed (S, M, V, T kept; no Global; no replacement operator). Q is
exactly zero before the predictor and its parameters receive exactly zero
gradient (post-training check: NaN Q parameters, prediction difference 0.0,
`q_gradient_max_abs = 0.0`; `CLEAN-s1` reacts to the same perturbation).

| Comparison | ΔFinal | ΔLast20 | ΔBest | Final 95% CI | P(Δ>0) |
|---|---:|---:|---:|---|---:|
| CLEAN-V-s1 vs CLEAN-s1 | +0.006849 | +0.006265 | +0.014720 | [−0.021008, +0.035552] | 0.666 |

Both point estimates are inside the 0.020 band →
**`MOMENT_READER_WITHIN_MARGIN`**; CLEAN-V-s1 also sits at the strong
coordinates (Final 0.619268 ≤ 0.625781, Last20 0.618369 ≤ 0.623320). Per the
fixed readout rule this is positive evidence that a simple second-moment
readout without learned pooling is a viable direction under this configuration.
It is **not** evidence that Q is useless in general, that the end-to-end model is
fully interpretable, that V is the only necessary readout, or any formal
statistical equivalence.

## 3. Stage B2 / Stage C — not triggered

| Gate | Value | Verdict |
|---|---|---|
| CLEAN strong coordinates | Final 0.612419 / Last20 0.612104 | pass |
| RAW gap ≥ 0.030 Final **and** Last20 | −0.001707 / −0.001308 | **fail** |

The frozen rule allows `LOCAL-s1` only when both Stage-A conditions hold, and
Stage C only after a completed LOCAL-s1 with `RESIDUAL_GAP_REMAINS`. Therefore:

- `LOCAL-s1` — **skipped** (`SKIPPED_GATE_RAW_GAP_NOT_REPLICATED`). Δ_local,
  Δ_residual and η are not computed (the η denominator gate failed).
- `INHERITED-NS-s1` — **skipped** (`SKIPPED_GATE_LOCAL_NOT_TRIGGERED`). No
  stereo-deletion cost can be reported.
- `RAW-R3-s1` — **skipped** (`SKIPPED_GATE_LOCAL_NOT_TRIGGERED`). No radius-3
  performance or scope-recovery statement can be made.

No extra seed, arm, radius, feature group or readout was run. Machine-readable
gate record: `analysis/stage_ledger.json`, `analysis/metrics.json`
(`flags.decision` = case **B**).

### 3.1 Implemented but untrained (available for a future triggered round)

`LOCAL-s1`, `INHERITED-NS-s1` and `RAW-R3-s1` are implemented and their
pre-training correctness checks pass on the frozen revision
(`analysis/checks_pretrain.json`, groups 5, 11, 12):

- **L1 ego = whole molecule:** the ego-local recomputation reproduces the
  inherited `atom_feat` / `atom_scalar` / `bond_feat` exactly (0.0 max abs
  difference over 540 molecules).
- **L2 outside-ball invariance:** adding an outside-outside bond and changing an
  outside atom's label leaves the target root state at 0.0 while an inside-ball
  label change moves it by 0.168 (eval mode, fixed weights).
- **L3 atom renumbering:** mapped root responses differ by ≤1.8e-7.
- **L4 standalone ego:** deleting every atom outside the ball changes the root
  response by ≤1.2e-7.
- **L5 inherited derived-cache perturbation:** randomising the molecule-level
  derived arrays and scalars changes the LOCAL root state by ≤1.2e-7 while
  CLEAN changes by 1366.
- **L6 same physical atom in different egos:** verified to carry different
  derived descriptors (e.g. atom 1 of a Valid molecule: `log1p_n_d2` 0.0 vs
  1.0986 in two different root egos).
- **R3:** radius-3 outside-ball invariance 0.0 with inside-ball sensitivity 0.120.

These are infrastructure results only; no performance claim is made for them.

## 4. Input audit and disabled paths

Node input 60 (51 atom features + 9 scalars), edge input 13 (audited from the
built models, not from comments). Enabled columns: CLEAN/CLEAN-V 60+13, RAW
28+5, INHERITED-NS 60+8, LOCAL 60+8 (stereo disabled). Full table:
`code/lscd_common.py:input_audit_rows` and `analysis/checks_pretrain.json`
group 5.

- Disabled Global: exact zero before the predictor in every arm; NaN and random
  Global perturbations leave predictions unchanged (0.0), while the same encoder
  with a FULL reader reacts (`max_abs_diff > 1e-6`). Re-verified on all three
  trained checkpoints (`analysis/checks_post.json`, group `global`).
- Disabled Q in CLEAN-V-s1: exact zero block, NaN-Q invariance 0.0, zero Q
  gradient. `CLEAN-s1` is sensitive to the same perturbation, so the test
  discriminates.
- RAW columns: every non-whitelist node/bond column is exact zero at the encoder
  input; enabled columns are non-zero.

## 5. Correctness checks

`analysis/checks_pretrain.json` (remote GPU, commit `8052d9b5`, 13.3 s):
**12/12 groups PASS** — data identity/no Test/seed-1 batch order
(`359c135511da…`), shared seed-1 initial states, radius-2 and radius-3 geometry
and root/edge mapping, K=4 with no bypass, actual input masks, disabled
Global/Q paths, gradients on every enabled path, root-only BN and shared
dropout, eval batch independence, historical replay, LOCAL correctness, radius-3
correctness.

`analysis/checks_post.json` (remote GPU, commit `8052d9b5`, 79 s): **4/4 groups
PASS**. Every final checkpoint replays its stored Train/Valid predictions
(max raw difference ≤1.34e-6; RMSE difference ≤7.8e-9; row ids identical), and
the input/mask, Global-free and Q-free invariants hold on the trained weights.

Historical replay (`checks_pretrain.json` group 10) reproduces the stored
GX-EGO2-s0 readout, and the seed-0 `E4-CLEAN` / `RAW4` checkpoints re-evaluated
through this round's builder give their historical Final metrics exactly.

## 6. No-training structure coverage (auxiliary)

`analysis/structure_coverage.{json,csv}`; no target is used.

Ego size (Train / Valid):

| Radius | Ego nodes mean | median | max | Ego bonds mean | max |
|---|---:|---:|---:|---:|---:|
| 2 | 6.23 / 6.27 | 6 | 13 / 12 | 5.35 / 5.43 | 13 / 12 |
| 3 | 9.35 / 9.42 | 9 | 20 / 22 | 9.15 / 9.28 | 22 / 23 |

Ego-computed value equals the complete-molecule value (Train+Valid pooled,
fraction equal), by stratum:

| Field | r | root | d1 | d2 | d3+ |
|---|---:|---:|---:|---:|---:|
| degree (decoded) | 2 | 1.000 | 1.000 | **0.144** | — |
| log1p_n_d2 / log1p_n_paths2 | 2 | 1.000 | **0.122** | **0.152** | — |
| in_ring | 2 | 0.445 | 0.367 | 0.343 | — |
| min_ring_size | 2 | 0.445 | 0.367 | 0.343 | — |
| ring_bond_fraction | 2 | 0.420 | 0.344 | 0.318 | — |
| degree (decoded) | 3 | 1.000 | 1.000 | 1.000 | **0.264** |
| log1p_n_d2 / n_paths2 | 3 | 1.000 | 1.000 | **0.336** | **0.300** |
| in_ring | 3 | 0.999 | 0.917 | 0.776 | 0.549 |
| ring_bond_fraction | 3 | 0.999 | 0.884 | 0.718 | 0.477 |

Ring blocks (inherited biconnected-block definition; fraction of
(root, ring-block) pairs whose whole block lies inside the root ego):

| Ring block size | r=2 | r=3 |
|---|---:|---:|
| 3 / 4 / 5 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| 6 | **0.0003** | **1.000** |
| 7+ | 0.0041 | 0.306 |
| all | **0.0921** | **0.7680** |

Reading: the radius-2 ego truncates degree and ring/path statistics for atoms at
distance 2 and for ring blocks of size ≥ 6, and radius 3 leaves the distance-3
shell truncated. This is structural bookkeeping only; it is **not** evidence that
any of these fields carry the predictive difference, and no arm was run to test
it.

## 7. Cost

| Item | Wall-derived A100·h |
|---|---:|
| CLEAN-s1 | 0.2029 |
| RAW-s1 | 0.2080 |
| CLEAN-V-s1 | 0.2079 |
| Formal units total | **0.6188** |
| Timing prechecks (5 × 2 epochs, weights discarded) | 0.0053 |
| Pre-training checks (99 s) + post checks (79 s) | ~0.0494 |
| Two failed starts (device bug 86 s; missing RAW timing precheck 19 s) | ~0.0292 |
| **Recorded total** | **~0.703** |

Budget: target 1.45, hard cap 1.80 A100·h. **Well inside both.** All formal
units ran on GPU1, which was exclusive; GPU0 stayed occupied by an unrelated
process and was never used. Wall clock: checks 1.6 min, CLEAN-s1 12.5 min,
RAW-s1 12.8 min, CLEAN-V-s1 12.8 min, post 1.3 min; coverage analysis 4.4 min
local CPU (within the 30-minute CPU target, run only as auxiliary analysis).

## 8. Fixed interpretation

- **Case B.** CLEAN reaches the historical strong Final/Last20 coordinates on
  seed 1, but the large seed-0 RAW loss does not repeat
  (`RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE`). Per the frozen rules the RAW
  loss is not treated as established, the input-scope diagnosis stops after
  CLEAN-V, and no further structural-range arm is run.
- CLEAN-s1 is competitive with the historical strong model but does **not**
  reproduce the 0.5657-level seed-0 result; those two statements are separate
  and both are reported.
- CLEAN-V keeps performance within the 0.020 point band and at the strong
  coordinates, so the round reports positive evidence for a transparent
  second-moment readout under this configuration. It does not claim Q is
  generally unnecessary, nor statistical equivalence.
- No statement is made about H2 (sufficient raw radius-2 information) or H3
  (insufficient structure range) from the arm results, because the gated arms
  that would test them were not allowed to train. The auxiliary coverage numbers
  describe how often ego-local recomputation differs from the complete-molecule
  value; they are not a mechanism attribution.

## 9. Interpretation boundaries

- Two seeds only. The observed seed-0 vs seed-1 change for both CLEAN and RAW is
  of the same order as the seed-0 CLEAN/RAW difference; no cross-seed
  distribution, variance component or significance is estimated.
- All CIs resample the 420 Official Valid rows (2000 resamples, seed 1703). They
  are not training repeats, and bootstrap resample count is not a seed count.
- Valid has been used across several diagnostic rounds and is not an independent
  final generalisation confirmation.
- The 0.020 band and the 0.030 gap threshold are frozen practical decision
  thresholds, not statistical equivalence or significance tests.
- RAW keeps explicit aromaticity, formal charge and hydrogen labels; locality is
  relative to those labels.
- K=4 does not prove four is minimal, and the absence of Global does not make the
  local inputs molecule-local in the INHERITED arms.
- The LOCAL path is implemented and checked but was never trained; no
  performance statement about explicit ego-local computation is made.
- No cross-dataset claim, no radius-4/5 extension, no additional readout search.

## 10. Direct answers

1. **CLEAN strong performance on seed 1?** At the practical strong coordinates,
   yes: Final 0.612419 ≤ 0.625781 and Last20 0.612104 ≤ 0.623320
   (`STRONG_CLEAN_REPLICATED`). At the historical 0.5657 level, no: Final is
   0.0467 higher and Best 0.592078 vs 0.551457.
2. **Large RAW loss repeated?** No. RAW − CLEAN = −0.001707 Final / −0.001308
   Last20 (CI [−0.045481, +0.041767]), far below the 0.030 trigger
   (`RAW_GAP_NOT_REPLICATED_AT_PRACTICAL_SCALE`). On seed 1 RAW is marginally
   better than CLEAN.
3. **CLEAN-V keeps performance?** Yes within the frozen margin: +0.006849 Final
   / +0.006265 Last20 vs CLEAN-s1, CI [−0.021008, +0.035552], and both its
   Final and Last20 are at the strong coordinates
   (`MOMENT_READER_WITHIN_MARGIN`).
4. **How much did LOCAL recover inside radius 2?** Not measured — LOCAL-s1 was
   not trained because the RAW-gap gate did not trigger. Δ_local, Δ_residual and
   η are not computed.
5. **Cost of removing stereo?** Not measured. `INHERITED-NS-s1` was skipped
   (`SKIPPED_GATE_LOCAL_NOT_TRIGGERED`).
6. **Does radius 3 recover performance?** Not measured. `RAW-R3-s1` was skipped
   (`SKIPPED_GATE_LOCAL_NOT_TRIGGERED`).
7. **Which results support computation-shortfall vs structure-range
   explanations?** Neither is supported with arm evidence. The seed-1 data show
   the RAW loss is not stable, and the coverage analysis shows radius-2 egos
   truncate degree/ring/path statistics for distance-2 atoms and ≥6-rings
   (radius 3 covers those but not the distance-3 shell) — a structural fact that
   could matter, but with no trained arm testing it, it is not evidence for a
   performance explanation.
8. **Still indistinguishable?** H2 vs H3 (raw-radius-2 sufficiency vs range
   insufficiency), the role of stereo, and any explicit-computation gain are
   unresolved because their arms were gated off. Also, the 0.5657-level CLEAN
   performance is not established as seed-stable.
9. **Completed / skipped / unfinished:** completed `CLEAN-s1`, `RAW-s1`,
   `CLEAN-V-s1` (360 epochs each). Skipped by gate: `LOCAL-s1`,
   `INHERITED-NS-s1`, `RAW-R3-s1`. No unit was started and left unfinished; no
   partial run is reported as a result.
10. **Cost and limits:** ~0.703 A100·h recorded (0.6188 formal), inside the 1.45
    target / 1.80 hard cap. Limits: one new seed with no training-repeat
    distribution, Valid-only bootstrap, a single dataset, prechecks/analysis
    only for LOCAL and radius 3, and no causal or information-theoretic reading
    of the coverage numbers.

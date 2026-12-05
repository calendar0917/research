# PROTOCOL — structure_preserving_shared_computation_v0

Frozen **before** the first formal training run. Research-context baseline:
`bf75fa21ebf0a715e906322891aba17cd3ed94f3`. Round type: quick idea validation,
not a full paper experiment. Wall clock target 60–90 min, hard cap 2 h; GPU
target ≤ 1 A100·h, hard cap 2 A100·h.

## 0. Core question

**Shared computation is not the same as fixed low-dimensional compression.**
How can the shared structural law be computed while keeping the differences
between real structures that matter for prediction?

Sub-questions: Q1 where exactly does the response capacity of the shared
representation get lost; Q2 can the complete role space carry a learnable 4-d
local response on its own, and does it complement the shared nonlinear
computation; Q3 does a better fixed shared description space both preserve
structure information and improve downstream prediction.

Out of scope (not run): low-label regimes, higher structure orders, new
vocabulary discovery, large seed replication, free architecture search.

## 1. Data and identity

* Isolated cache `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`,
  sha256 `f737da46…dd38c4` (Train 3 360 / 90 514 atoms, Valid 420 / 11 467).
* Frozen D0 (`60ac13c0…2559e`) and D1 (`c94e2d4b…b6bee`) scaffold splits,
  2 856 Fit / 504 Dev each. D0 = primary exploration, D1 = confirmation only.
* CORE/ALL dictionaries, role enumeration, descriptors, root orbit, role identity
  and null hierarchy are inherited unchanged from the previous rounds (imported
  read-only; per-split ALL role counts and descriptor basis re-verified by hash).
* Teacher cache (`shared_slot_operator_pilot_v0/data/teacher_z_v1.npz`) is read
  **only** by the isolated Task A entry point, Train keys only, and never enters
  any task model (no init, input, supervision, structure selection or promotion).
* **Official Test: forbidden** (never constructed, read or evaluated).
  **Official Valid: read once, only after the final queue lock**, and only if the
  gate in §8 is met.
* All scales, descriptors, bases, target standardisation and checkpoint selection
  come from the current Fit split only. Models are trained on the complete Fit
  label set.

## 2. P0 — restore the historical strong baseline

Historical reference: `structural_role_sharing_route_8h_v0` ALL/SHARE-LIN-REAL,
LOG input, ALL descriptor basis, hidden 64, K=4, LN+SiLU, local dropout 0.2,
SN-V compact reader, original recipe → D0/D1 Dev **0.5936 / 0.6305**.
Reproduction target: |D0 Dev − 0.5936| ≤ 0.02.

| arm | definition |
|---|---|
| `LEGACY-EXACT` | historical sparse X path and historical init, run by the historical `rs_train.train` (read-only import) |
| `CACHE-LEGACY` | cached `q = U D`, initial state **copied** from the calibrated historical model (B, bias, LN, output projection, reader) |
| `CACHE-PREACT` | same initial direction, only the scale changed to preactivation RMS = 1 |

Original calibration: `RMS(W) = 1/sqrt(3P)`, P = ALL roles. CACHE-LEGACY copies
the calibrated `B = D^T W` (identical 128×64 tensor, since D has orthonormal
columns), not a re-drawn random seed. Forward / gradient / first-optimizer-step
equality of the sparse and cached paths is verified in float64
(`analysis/p0_equivalence_D0.json`); float32 storage of `q` is the recorded
residual difference.

If the historical number is not recovered within 0.02: one documented repair
retry at most; otherwise the round's actual matched baseline is used and the
reproduction failure is reported. Default recipe for every later arm is the
CACHE-LEGACY one (`RMS(W)=1/sqrt(3P)` on the respective basis).

## 3. Task A — where the shared response loses capacity (CPU, isolated)

Frozen Teacher response, D0 Fit/Dev molecule split, Ridge/LSMR linear response.

| representation | definition |
|---|---|
| `EXACT` | complete X (P ALL roles) |
| `FULL-DESC` | XF, untruncated six-block descriptor matrix |
| `GLOBAL-128` | XD, historical 128-d ALL SVD basis |
| `SIZE-128` | per-size SVD blocks, dimensions `[16,24,24,32,32]`, concatenated as separate coordinates, block-sparse P×128, leftover dimensions redistributed to larger sizes, overall mean row squared norm 1 |
| `OCC-128` | top 128 right singular directions of `G = log1p(X_fit) F`, mapped to role space `orth(F V)`, historical row-norm rule |
| `RANDOM-128` | fixed seed 1703 random role projection, column-orthonormal, same dimension and overall norm |

RAW counts for all representations; `RAW`/`RAW-SCALED` (Fit-only per-size scale)
/`LOG` additionally for EXACT, FULL-DESC, GLOBAL-128. One stable solve rule:
Fit-internal scaffold 85/15 split (seed 1703) over the fixed α grid
`[0.01, 1, 100, 1000]`, then the full-Fit solve; sparse LSMR with correct
`(x, istop, itn, normr, normar, norma, conda, normx)` unpacking and no dense
normal equations; truncated pseudo-inverse (rcond 1e-6) additionally reported for
the 128-d shared representations. Outputs: Fit/Dev R², response MSE, effective
rank, condition number, dimension, solver status. D1 repeats EXACT, GLOBAL-128,
FULL-DESC, SIZE-128, OCC-128.

Task A is mechanism analysis only; no GPU arm is selected by Teacher score.

## 4. Task B — direct four-dimensional response of the complete role space

`U = log1p(X)`, `q = U D`, all arms keep K=4 and the SN-V reader.

| arm | local computation |
|---|---|
| `SHARED-NL` | `W2 Dropout(SiLU(LN(qB + b))) + b2` (= CACHE-LEGACY, not re-trained) |
| `SHARED-LIN` | `q M + c`, M 128×4, penalty `0.01‖DM‖_F²/4` |
| `DIRECT-LIN` | `U A + c`, A P×4, no extra L2 |
| `DIRECT-RIDGE` | `U A + c`, A P×4, penalty `0.01‖A‖_F²/4` |
| `SHARED+DIRECT` | `z_shared + U A_res`, A_res zero-init, penalty `0.01‖A_res‖_F²/4` |

Init contract: `A_init = D M_init`, `M_init = B_legacy[:, :4]` (first four columns
of the calibrated SHARED-NL weight), so SHARED-LIN and DIRECT-LIN/RIDGE start from
the same local response; SHARED+DIRECT clones the complete SHARED-NL initial state
and adds a zero residual (initial predictions identical, A_res must receive a
nonzero gradient).

Strict RAW additive diagnostic on D0: `RAW-SHARED-LIN`, `RAW-DIRECT-RIDGE`,
`RAW-SHARED-NL` — raw integer X, no log1p, no per-size scale, local dropout 0,
same effective-coefficient init and the same `0.01‖·‖_F²/4` penalty in the two
linear arms.

λ is not tuned. Only if a regularised arm has clearly lower Fit but worse Dev and
is within 0.02 of the baseline is **one** λ = 0.1 control allowed.

Judgments: `DIRECT_RESPONSE_SIGNAL` = gain(DIRECT-RIDGE over SHARED-LIN) ≥ 0.025;
`DIRECT_COMPLEMENTS_SHARED` = gain(SHARED+DIRECT over SHARED-NL) ≥ 0.015;
`ADDITIVE_LOCAL_RESPONSE_SIGNAL` = RAW-DIRECT-RIDGE within 0.02 of RAW-SHARED-NL
and clearly better than RAW-SHARED-LIN. Not all need to hold.

## 5. Task C — better fixed shared description spaces

Fixed LOG input, ALL dictionary, hidden 64, K=4, LN+SiLU, local dropout 0.2, SN-V
reader. D0 arms: `SIZE-128`, `OCC-128`, `FULL-DESC` (+ `GLOBAL-128` =
CACHE-LEGACY). The two 128-d alternatives must have identical parameter counts to
GLOBAL-128; FULL-DESC is a capacity diagnostic only.

Init: real bases use the original generated-W RMS rule. Arms of the same
dimension share the same initial B direction and reader state; the reported
`q RMS`, `W RMS` and preactivation RMS make the calibration visible. NULL arms
clone the calibrated REAL state of the corresponding role (different basis rows,
same role set) — no second calibration.

If a 128-d candidate improves D0 by ≥ 0.015 over GLOBAL-128, the D0-best gets a
TAIL-NULL: CORE descriptor rows exactly preserved, TAIL rows permuted by the
inherited strong NULL rule, same role counts / parameter count / row multiset /
init; intervention strength and q-covariance change are reported. No NULL for
every candidate. If neither 128-d candidate improves, no dimension or PCA
parameter is re-tuned.

## 6. Recipe (identical for all task models)

AdamW, batch 128, peak lr 1e-3, min lr 1e-5, warmup 5 epochs, cosine horizon
360, wd 1e-5, clip 5.0, Fit-only target standardisation, min epochs 80,
patience 50, seed 0, Dev-RMSE checkpoint selection. D0/D1 share the rule.
Caching `q` only removes the sparse matmul; model computation, sample weights and
optimizer updates are unchanged. All curves, Best/Final/Fit@Best and cost are
recorded.

## 7. Evaluation

Primary metric raw-target RMSE. Key contrasts use 2 000 paired
molecule/scaffold-cluster bootstrap resamples, seed 1703,
`gain = RMSE(control) − RMSE(candidate)`. D1 confirms only locked candidates
(≤ 6 new models: the best Task B mechanism family with its matched control, the
best Task C representation with its NULL, common baselines).

## 8. Promotion and Official Valid

A new candidate reaches full-Train + one-shot Official Valid only if it is
positive against the round's fair baseline on **both** D0 and D1, mean gain
≥ 0.015, and no correctness/stability failure. At most three models (best
candidate, direct matched baseline, necessary mechanism/semantic control). Valid
labels are read once after the queue lock; encodings are verified without labels
first (Valid row ids, atom pointers, hash, manual mini-batch replay).

Otherwise no Valid read and the round ends on D0/D1 evidence.

## 9. Correctness checks

Data/split/atom identity; Fit-only dictionary/basis/scale/target; Teacher entry
isolated; no Test and no early Valid access; sparse vs cached forward/gradient
equality; REAL/NULL post-calibration parameter identity; CORE/TAIL permutation
scope; explicit direct-response formula; residual init equivalence and gradient;
SIZE/OCC dimension, rank and scale; atom renumbering invariance; checkpoint
replay; LSMR diagnostics; complete Fit labels.

## 10. Deliverables

`PROTOCOL.md`, `configs/experiment.yaml`, code + tests, `analysis/main_table.csv`,
representation diagnostics JSON, initialisation-recovery analysis, paired
bootstraps, `REPORT.md`, `ERRATA.md`, curves and three core figures.
Unrun branches are marked UNKNOWN.

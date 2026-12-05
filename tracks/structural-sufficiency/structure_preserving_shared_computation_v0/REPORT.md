# REPORT — structure_preserving_shared_computation_v0

Round: `tracks/structural-sufficiency/structure_preserving_shared_computation_v0/`
Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen before the first formal
training run. Research-context baseline: `bf75fa21`. Round type: quick idea
validation (not a paper experiment). Corrections and deviations: `ERRATA.md`.

Execution regime: `res` (hostname `a100-2`), 2 × NVIDIA A100-SXM4-40GB, driver
`550.163.01`, torch `2.5.1+cu124`, CUDA 12.4, Python 3.12.14, `rr` process
backend, pools `res-gpu0` / `res-gpu1`. Training revisions: `ffe41a4` (D0
batches), `a51a0c2` (D1 batch), `efc8784` (hybrid re-run). Task A, the basis
construction and all analysis are local CPU (16 cores).

Data: isolated MolLipo Train/Valid cache
`common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, sha256
`f737da46…dd38c4`. Frozen D0 `60ac13c0…2559e` / D1 `c94e2d4b…b6bee`
(2 856 Fit / 504 Dev each). ALL role counts, descriptors, role identity and the
null hierarchy are inherited read-only from `shared_structural_computation_
generalization_v0` (role counts, `x_ptr/x_idx/x_val` verified identical to the
`structural_role_sharing_route_8h_v0` assets; descriptor basis equal to 7e-9).
**Official Test was never constructed, read or evaluated.** **Official Valid was
not read** (no candidate passed the promotion gate, see §7).

Cost: 20 final run directories (14 D0 + 6 D1) plus one hybrid re-run after the
init repair, **4 069 epochs, 0.1495 A100·h** of a ≤ 1 A100·h target. Wall clock
from kickoff to final analysis ≈ 80 min (Task A CPU solves, 69 min of CPU time,
ran in parallel with training).

---

## 0. Front-page answers

**1. Can the historical strong baseline be recovered, and how much of the
performance regression is the initialisation scale?**
**Yes, to 0.001.** The historical `ALL/SHARE-LIN-REAL` (0.5936 D0 / 0.6305 D1)
reproduces as **0.5893** with the untouched historical sparse code and as
**0.5926 / 0.6295** through the cached `q = U D` path. Switching only the
calibration rule to the recent preactivation-RMS = 1 gives **0.6414**, exactly the
number the previous round reported for that arm. So the *entire* 0.048
regression of that round is the **initialisation scale**, not the basis (both
rounds use the same ALL basis; paired bootstrap for preact − legacy = **−0.0488**
[−0.0759,−0.0218]). Sparse and cached paths agree on forward (3e-9), gradients
(2.5e-7 relative) and the first optimizer step (7e-9) in a float64 test.

**2. Where does the shared representation lose linear response capacity: SVD,
the descriptor construction, or something still unidentified?**
**Almost all of it in the descriptor construction; the 128-d width is not the
problem, the *allocation* of the 128 coordinates is.** Complete role space
`EXACT` reaches Fit/Dev R² **0.9934 / 0.9586** on D0 (0.9935 / 0.9577 on D1,
reproducing the previous round's anchor exactly). The untruncated descriptor
matrix `FULL-DESC` (1 071 columns) reaches **0.602 / 0.557** — a loss of ≈ 0.40
Dev R² from using the six fixed descriptor blocks instead of the exact roles.
But a 128-dimensional basis that keeps the same descriptor rows and only
re-allocates the coordinates per structure size (`SIZE-128`) reaches
**0.588 / 0.549**, statistically the same as the untruncated matrix, while the
historical global SVD (`GLOBAL-128`) reaches **0.494 / 0.450** and a random
128-d projection **0.310 / 0.291**. So the descriptor aggregation is the dominant
loss, the *global* SVD mixes that information away (≈ 0.10 Dev R²), and a
per-size allocation of the same width recovers it almost entirely. None of this
transfers to the downstream task (§5).

**3. Can the complete role space carry a learnable 4-d local response, and does
it beat the shared linear response?**
**Yes, decisively, and it replicates.** `DIRECT-RIDGE` (P×4 = 119 312 role
parameters) **0.6590** vs `SHARED-LIN` **0.9077** on D0 (**+0.2487**
[+0.1818,+0.3135]); D1 **0.6870 vs 0.8779** (**+0.1910** [+0.1219,+0.2564]).
The shared linear arm is *representation-bound*: its Dev RMSE 0.9077 implies an
explained variance of 0.441 against the raw graph label (std 1.214), essentially
the same fraction that its own coordinates linearly contain of the Teacher
response (0.449) — two different targets, but the same ceiling. The direct arm
is *supervision-bound*: its local Teacher response is 0.96 linearly explained, so
a graph model that inherited that fraction would sit near 0.25 RMSE, and
graph-level training reaches 0.66.

**4. Can an additive local response of the complete real structure approach the
nonlinear task model?**
**On D0 almost, on D1 no.** With strict RAW counts and no local dropout,
`RAW-DIRECT-RIDGE` 0.6589 vs `RAW-SHARED-NL` 0.6497 (**−0.0092**, inside the
pre-registered ±0.02 band) and far better than `RAW-SHARED-LIN` 0.8983
(+0.2394). On D1 the same pair is 0.7013 vs 0.6312 (**−0.0701**
[−0.1211,−0.0170]), outside the band. `ADDITIVE_LOCAL_RESPONSE_SIGNAL` is
therefore **D0-positive, D1-not-established**.

**5. Are the 4-d direct response and the shared nonlinear computation
complementary?**
**No.** `SHARED+DIRECT` (shared nonlinear map cloned from the baseline + a zero
initialised P×4 residual) reaches **0.6112** vs **0.5926** for the baseline
(**−0.0187**). The residual is heavily *used* (18.8 % of the local response norm;
disabling it at the best checkpoint raises Dev RMSE from 0.611 to 0.946) and it
overfits immediately (best epoch 72, Fit 0.308 vs Dev 0.611). Extra role-specific
freedom on top of the shared nonlinearity is not what is missing.

**6. Do the alternative fixed shared spaces improve downstream performance?**
**Not at the pre-registered threshold — and the response-optimal representation is
the task-worst.** D0 over `GLOBAL-128` (0.5926): `SIZE-128` 0.6051 (**−0.0125**),
`OCC-128` 0.5908 (**+0.0018**), `FULL-DESC` 0.5891 (**+0.0035**). `OCC-128` is
positive on D1 too (0.6008 vs 0.6295, **+0.0287** [+0.0024,+0.0554]), i.e.
split-dependent, and no D0 candidate reached the 0.015 gate that would have
created a TAIL-NULL. The ordering of the same arms by *linear Teacher response*
is almost the reverse of their downstream ordering: `SIZE-128` is +0.099 Dev R²
better than `GLOBAL-128` for the response yet 0.0125 RMSE worse downstream,
while `FULL-DESC` recovers ≈ 0.10 Dev R² and buys only 0.0035. **Response
capacity and downstream performance are dissociated.**

**7. Does the best mechanism gain keep its direction on D1?**
**Yes.** `DIRECT_RESPONSE_SIGNAL` (≥ 0.025) holds with **+0.249 / +0.191** on
D0/D1 and the D1 CI excludes 0. The other two B signals do not survive
(complementarity negative on D0, additive signal loses on D1).

**8. What is the single most valuable next direction?**
**Supervision/regularisation of the direct 4-d role response, not a new
basis.** The complete role space provably carries the response (linear Teacher
R² 0.96, direct ridge 0.66 vs its 0.25 ceiling), the compressed linear map cannot
use it (0.91), and adding the same freedom on top of the shared nonlinear map
hurts. What is missing is a principled, support-aware estimator of `A` (partial
pooling / hierarchical shrinkage across size × root class × Fit-DF) trained
graph-level, plus a capacity-matched test of the descriptor space. No further
vocabulary, width or seed expansion.

---

## 1. What was built and verified

Code (`code/`): `sp_common.py` (identity/IO, representation registry),
`sp_basis.py` (SIZE-128 / OCC-128 / RANDOM-128 construction + diagnostics),
`sp_model.py` (five local-response arms, SN-V reader unchanged), `sp_train.py`
(frozen recipe, cached `q`, padded sparse gather), `sp_batch.py` (resumable
driver, historical arm dispatch), `sp_p0.py` (P0 equivalence), `sp_stageA.py`
(Task A isolated Teacher diagnostic), `sp_analysis.py` (tables, paired
bootstraps, gates, checkpoint probes), `sp_figures.py`. Tests:
`tests/test_sp_units.py` (**7 pass**, 46 s).

Checks actually executed:

1. Inherited assets: `x_ptr/x_idx/x_val` identical to the previous two rounds'
   D0 files; D0/D1 split identity asserted by hash on every load.
2. Basis construction: 4 bases × (29 828 roles × 128) with mean squared row norm
   1.0 (< 1e-6), no zero rows, column rank 128, column Gram condition 1.0000001;
   `SIZE-128` allocation `[16,24,24,32,32]`, per-size numerical ranks
   20/73/169/208/246 (no leftover redistribution needed); `OCC-128` top-128
   spectral ratio 1.4e5.
3. Init contract: `‖(D M) − A‖∞ < 1e-6` between `SHARED-LIN` and `DIRECT-*`
   (`test_init_contract`), i.e. identical initial local response.
4. Hybrid: initial prediction equals the shared baseline exactly, and `A_res`
   receives a non-zero gradient (`test_hybrid_initial_equivalence_and_gradient`).
   This test **caught a real bug** (residual not zero-initialised, `ERRATA` §2.4);
   the affected arm was re-run.
5. Direct-response formula: `U A + c` matches an explicit per-atom segment sum to
   1e-5 (`test_direct_formula`).
6. TAIL-NULL scope: CORE basis rows byte-identical, TAIL row multiset preserved
   (`test_tail_null_scope`); no NULL arm was run (gate did not fire).
7. Atom renumbering invariance for a hybrid arm on `SIZE-128`
   (`test_atom_permutation_invariance`, 1e-5).
8. Teacher isolation: `sp_model.py`, `sp_train.py`, `sp_batch.py` contain no
   Teacher reference (`test_task_models_never_touch_teacher`); the only Teacher
   reader is `sp_stageA.py`, whitelisted Train keys, and it never feeds a model.
9. Sparse vs cached equivalence (P0, float64): parameter identity 0.0, forward
   3e-9, gradients 1.1e-7 (relative 2.5e-7), first AdamW step 6.9e-9, post-step
   forward 3.4e-9.
10. Checkpoint replay: re-running `predict` from every `checkpoint_best.pt`
    reproduces `run.json → best.dev_rmse_raw` to < 1e-7 for all 20 final runs.
11. Full Fit labels in every arm (`fit_graphs = 2 856`, `n_fit_atoms = 76 713`);
    no Test key and no Valid key touched (`test_accessed=false` in every run).
12. LSMR diagnostics: 8-tuple read (`istop, itn, normr, normar, norma, conda,
    normx`), `cond_a`, relative residual and convergence flag per channel.

---

## 2. P0 — baseline recovery and the comparison口径 repair

| arm | D0 Dev (best ep) | D1 Dev | params | note |
|---|---:|---:|---:|---|
| historical `ALL/SHARE-LIN-REAL` | 0.5936 (173) | 0.6305 | 11 717 | reference |
| `LEGACY-EXACT` (historical sparse code) | **0.5893** (173) | – | 11 717 | Δ −0.0043 |
| `CACHE-LEGACY` (`q = U D`, cloned state) | **0.5926** (174) | **0.6295** (107) | 11 717 | Δ −0.0010 / −0.0010 |
| `CACHE-PREACT` (preact RMS = 1) | 0.6414 (204) | – | 11 717 | = previous round exactly |

Paired bootstraps (D0, 2 000 resamples, seed 1703; molecule / scaffold-cluster):

| contrast | gain | molecule CI | scaffold CI |
|---|---:|---|---|
| `CACHE-PREACT − CACHE-LEGACY` | **−0.0488** | [−0.0759,−0.0218] | [−0.0864,−0.0137] |
| `LEGACY-EXACT − CACHE-LEGACY` | +0.0033 | [−0.0086,+0.0162] | [−0.0114,+0.0164] |

Reading: the cached path is a faithful reparameterisation (copying the
*calibrated* `B = D^T W` is exact because `D` has orthonormal columns), the
historical number reproduces within 0.001, and the previous round's 0.048
regression is fully attributable to the change from `RMS(W) = 1/√(3P)` to
preactivation RMS = 1. The two initialisations are not function-class equivalent
for an optimisation trajectory: the baseline's effective `W` RMS is 0.0033 at
init and grows to 0.042 at the selected epoch, i.e. the historical rule is an
order of magnitude too small and the network spends training repairing it.
Subsequent arms use the CACHE-LEGACY recipe (`RMS(W) = 1/√(3P)` on their basis).

---

## 3. Task A — where the linear response is lost (isolated Teacher diagnostic)

Fit on the 2 856 Fit molecules, evaluated on the 504 Dev molecules; the target
is the frozen Teacher's per-atom four-channel response (standardised on Fit
atoms). α from a Fit-internal scaffold 85/15 split on a fixed grid, then the
full-Fit LSMR solve. `EXACT` is the complete ALL role space; `FULL-DESC` the
untruncated six-block descriptor matrix; the rest are 128-d role-space factors.

**D0** (Fit 76713 atoms / Dev 13801 atoms; teacher sha `8be72112cae1b0cb…`, atom/row identity verified)

| representation | transform | dim | α | Fit R² | **Dev R²** | Dev MSE | solver | rank / cond |
|---|---|---:|---:|---:|---:|---:|---|---|
| `EXACT` | RAW | 29828 | 1 | 0.9934 | **0.9586** | 0.0411 | conv | sparse: not enumerated (LSMR `cond_a` 30.6) |
| `EXACT` | RAW-SCALED | 29828 | 0.01 | 0.9943 | **0.9570** | 0.0427 | **istop 7 (lower bound)** | sparse: not enumerated (LSMR `cond_a` 130.6) |
| `EXACT` | LOG | 29828 | 1 | 0.9917 | **0.9599** | 0.0398 | conv | sparse: not enumerated (LSMR `cond_a` 33.6) |
| `FULL-DESC` | RAW | 1071 | 0.01 | 0.6020 | **0.5569** | 0.4406 | **istop 7 (lower bound)** | 276/1071, **rank-deficient** (cond ≈ 1e18) |
| `FULL-DESC` | RAW-SCALED | 1071 | 0.01 | 0.6146 | **0.5689** | 0.4287 | **istop 7 (lower bound)** | 276/1071, **rank-deficient** (cond ≈ 1e18) |
| `FULL-DESC` | LOG | 1071 | 0.01 | 0.6003 | **0.5702** | 0.4270 | **istop 7 (lower bound)** | 279/1071, cond 6444045755661665280.0 |
| `GLOBAL-128` | RAW | 128 | 1 | 0.4944 | **0.4500** | 0.5470 | conv | 128/128, cond 461.4 |
| `GLOBAL-128` | RAW-SCALED | 128 | 0.01 | 0.5342 | **0.4920** | 0.5051 | conv | 128/128, cond 1599.3 |
| `GLOBAL-128` | LOG | 128 | 1 | 0.4945 | **0.4490** | 0.5479 | conv | 128/128, cond 287.3 |
| `SIZE-128` | RAW | 128 | 0.01 | 0.5884 | **0.5487** | 0.4484 | conv | 128/128, cond 1265.9 |
| `OCC-128` | RAW | 128 | 1 | 0.5332 | **0.4933** | 0.5039 | conv | 128/128, cond 134.8 |
| `RANDOM-128` | RAW | 128 | 100 | 0.3101 | **0.2913** | 0.7047 | conv | 128/128, cond 5.6 |

**D1** (same construction; RAW counts only, as frozen)

| representation | dim | α | Fit R² | **Dev R²** | solver | rank / cond |
|---|---:|---:|---:|---:|---|---|
| `EXACT` | 29420 | 1 | 0.9935 | **0.9577** | conv | sparse: not enumerated |
| `FULL-DESC` | 1071 | 1 | 0.5996 | **0.5632** | **istop 2/7 (lower bound)** | 1071 dims, numeric rank 276 (D0) |
| `GLOBAL-128` | 128 | 1 | 0.4924 | **0.4598** | conv | 128/128, cond 458.7 |
| `SIZE-128` | 128 | 0.01 | 0.5866 | **0.5458** | conv | 128/128, cond 1254.2 |
| `OCC-128` | 128 | 100 | 0.5299 | **0.5102** | conv | 128/128, cond 134.2 |

D1 `FULL-DESC` was solved in the first pass of the same code (α = 1, `istop = 2–7`, 964 s) and is cited from that log; the batch then hit a missing local basis file before the two cheap 128-d cases and was resumed with incremental JSON writing, so `FULL-DESC` is not in the final D1 JSON (`ERRATA` §2.12).


Reading (each point is a statement about the *linear* function family only):

* **Identity anchor.** `EXACT|RAW` reproduces the previous round's `ALL-RIDGE`
  exactly (0.9934 / 0.9586 D0, 0.9935 / 0.9577 D1, α = 1, converged), so the
  role-count construction in this round is the same object.
* **The descriptor construction is the dominant loss.** Moving from 29 828 exact
  roles to the 1 071 descriptor directions drops Dev R² by ≈ 0.40 on both splits.
  Whatever the six blocks encode, it is not a basis for the role-space response.
* **The 128-d width is not the loss; the global allocation is.** `SIZE-128`
  (same descriptor rows, coordinates split by structure size) is statistically
  indistinguishable from the untruncated matrix (`0.549` vs `0.557` on D0,
  `0.546` vs `0.563` on D1) while `GLOBAL-128` (one SVD over all sizes) loses a
  further ≈ 0.10. Per-size coordinates preserve directions that the global SVD
  mixes into a common 128-d space.
* **The descriptor matrix is itself redundant.** Its numeric rank is only
  **276** of 1 071 columns (the six blocks are not independent), and it is
  numerically rank-deficient (cond ≈ 1e18), which is why α = 0.01 was selected and
  the LSMR solves hit their iteration limit. A 128-coordinate per-size basis
  therefore captures *most* of the 276 effective directions — the "128-d
  bottleneck" is not a real loss once the allocation is right.
* **Occupancy helps, randomness hurts.** `OCC-128` (directions weighted by the
  actual `log1p(X_fit)F` atom distribution) is +0.043/+0.050 over `GLOBAL-128`;
  a random 128-d projection is −0.16. The descriptor geometry carries real
  information about the response, and where the projection is fitted matters.
* **Input transform matters much less than representation.** `EXACT` LOG
  (0.9599) ≈ RAW (0.9586) > RAW-SCALED (0.9570); for `GLOBAL-128`,
  RAW-SCALED (0.4920) > RAW (0.4500) ≈ LOG (0.4490). The per-size scale buys the
  global basis +0.042 Dev R² but is known (previous round) to hurt the downstream
  task by 0.05–0.08 RMSE — another response/task dissociation.
* **Convergence caveat.** `FULL-DESC` selected α = 0.01 and its solves hit
  `istop = 7` (iteration limit), so 0.557 / 0.563 are lower bounds; the gap to
  `EXACT` (0.40) is far outside any plausible convergence correction. The
  `EXACT|RAW-SCALED` α = 0.01 solve is also unconverged (0.9570, lower bound).

**Answer to Q1.** The loss is located in the descriptor aggregation (≈ 0.40 Dev
R²) and, secondarily, in using one global SVD to allocate 128 coordinates
(≈ 0.10); the role space itself is not the limit for a linear response and the
128-d width is not either, provided the width is allocated per structure size.
The remaining 0.04 to the perfect linear fit is the only part that is "still
unidentified".

**But none of this predicts downstream performance** (§5): the response-optimal
128-d basis (`SIZE-128`) is the task-worst arm, and the untruncated matrix buys
+0.0035 RMSE where it buys +0.10 response R².

---

## 4. Task B — the direct four-dimensional response of the complete role space

LOG input, `q = U D`, K = 4, SN-V reader, identical reader/pooling for all arms.

| arm | local computation | params | best ep | Fit@best | **D0 Dev** | D1 Dev |
|---|---|---:|---:|---:|---:|---:|
| `SHARED-NL` | `W2 Drop(SiLU(LN(qB+b)))+b2` | 11 717 | 174 | 0.4027 | **0.5926** | **0.6295** |
| `SHARED-LIN` | `qM+c` (+`0.01‖DM‖²/4`) | 4 041 | 326 | 0.8200 | 0.9077 | 0.8779 |
| `DIRECT-LIN` | `UA+c` | 122 841 | 16 | 0.3037 | 0.7301 | – |
| `DIRECT-RIDGE` | `UA+c` (+`0.01‖A‖²/4`) | 122 841 | 77 | 0.2650 | **0.6590** | **0.6870** |
| `SHARED+DIRECT` | `z_shared + UA_res`, `A_res=0` | 131 029 | 72 | 0.3079 | 0.6112 | – |

Strict RAW additive diagnostic (integer counts, no log1p, no per-size scale,
local dropout 0, identical effective-coefficient init):

| arm | best ep | Fit@best | **D0 Dev** | D1 Dev |
|---|---:|---:|---:|---:|
| `RAW-SHARED-LIN` | 284 | 0.7841 | 0.8983 | 0.8411 |
| `RAW-DIRECT-RIDGE` | 43 | 0.3384 | **0.6589** | 0.7013 |
| `RAW-SHARED-NL` | 91 | 0.4686 | **0.6497** | **0.6312** |

Paired bootstraps (D0 unless stated):

| contrast | gain | molecule CI | scaffold CI |
|---|---:|---|---|
| `DIRECT-RIDGE − SHARED-LIN` | **+0.2487** | [+0.1818,+0.3135] | [+0.1574,+0.3449] |
| `DIRECT-LIN − SHARED-LIN` | +0.1776 | [+0.1099,+0.2441] | [+0.0729,+0.2840] |
| `SHARED+DIRECT − SHARED-NL` | **−0.0187** | [−0.0590,+0.0210] | [−0.0623,+0.0259] |
| `RAW-DIRECT-RIDGE − RAW-SHARED-LIN` | +0.2394 | [+0.1761,+0.2973] | [+0.1559,+0.3203] |
| `RAW-SHARED-NL − RAW-DIRECT-RIDGE` | −0.0092 | [−0.0580,+0.0418] | [−0.0672,+0.0490] |
| D1: `DIRECT-RIDGE − SHARED-LIN` | **+0.1910** | [+0.1219,+0.2564] | – |
| D1: `RAW-SHARED-NL − RAW-DIRECT-RIDGE` | −0.0701 | [−0.1211,−0.0170] | – |

Checkpoint probes (best epoch, Dev atoms):

| quantity | `SHARED-LIN` | `DIRECT-LIN` | `DIRECT-RIDGE` | `SHARED+DIRECT` |
|---|---:|---:|---:|---:|
| local response RMS | 0.011 (W) | 0.110 | 0.087 | 0.439 shared / 0.094 residual |
| low-DF role weight norm | 0.0206 | 0.0383 | **0.0096** | 0.0096 |
| high-DF role weight norm | 0.0195 | 0.0314 | **0.0238** | 0.0271 |
| zero-weight roles | 0 | 0 | 0 | 0 |
| residual share of the response | – | – | – | **18.8 %** |
| Dev RMSE with residual disabled | – | – | – | **0.946** (Δ +0.335) |

Reading:

* The shared linear arm is *representation-bound*: its Dev R² against the Teacher
  through `q` is 0.449, which predicts a graph-level RMSE ≈ 0.90 — exactly what it
  reaches. Adding 128×4 free coordinates cannot help; the information is not in
  `q`.
* The direct arm uses the complete role space and improves by 0.25 RMSE, but it
  is *supervision-bound*: its local Teacher ceiling corresponds to RMSE ≈ 0.25,
  and it stops at 0.66 with the best epoch at 77 (Fit 0.265). The 4-d local map
  is real and learnable; graph-level labels are the limiting factor.
* Ridge on `A` is what makes the direct arm usable at all: it shrinks low-support
  roles 2.5× relative to high-support roles and buys +0.071 over the
  unregularised arm (whose best epoch is 16). This is the only place in the round
  where ordinary first-layer L2 does something large.
* The hybrid residual *is* used (17.7 % of the local response; removing it costs
  0.28 RMSE) but it is Fit-specific: it lowers Fit from 0.403 to 0.308 while
  raising Dev from 0.593 to 0.611. Extra role-specific freedom is not the missing
  ingredient.
* The RAW comparison shows the additive direct response nearly matching the
  nonlinear shared model on D0 (−0.009), so a counting-based additive local law
  is *almost* sufficient on one split; D1 rejects the equality (−0.070).

---

## 5. Task C — do better fixed shared spaces help?

LOG input, hidden 64, K = 4, LN+SiLU, local dropout 0.2, 11 717 parameters for
every 128-d arm (only `FULL-DESC` has 72 069).

| representation | dim | q RMS | W RMS | best ep | Fit@best | **D0 Dev** | Δ vs GLOBAL | D1 Dev | Δ vs GLOBAL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GLOBAL-128` | 128 | 0.629 | 0.00334 | 174 | 0.4027 | **0.5926** | – | 0.6295 | – |
| `SIZE-128` | 128 | 0.955 | 0.00334 | 120 | 0.4913 | 0.6051 | −0.0125 [−0.0474,+0.0220] | – | – |
| `OCC-128` | 128 | 0.629 | 0.00334 | 259 | 0.3520 | 0.5908 | +0.0018 [−0.0245,+0.0289] | **0.6008** | **+0.0287** [+0.0024,+0.0554] |
| `FULL-DESC` | 1 071 | 0.856 | 0.00334 | 226 | 0.4305 | 0.5891 | +0.0035 [−0.0246,+0.0311] | – | – |

* No candidate reached the 0.015 D0 gate, so no TAIL-NULL was built and no
  dimension allocation or PCA parameter was re-tuned (protocol §5).
* `SIZE-128` is the clearest dissociation of the round: it is the **best** 128-d
  representation for the linear Teacher response (Dev R² 0.5487 vs 0.4500 for
  `GLOBAL-128`, +0.099) and yet the **worst** downstream arm (0.6051). Keeping
  per-size coordinates as separate blocks preserves response information that a
  single global SVD mixes away, but it does not help — and slightly hurts —
  graph-level learning (q RMS 0.955 vs 0.629, block-sparse per-role support).
* `OCC-128` — the basis built from the *actual* Fit-atom occupancy rather than
  from dictionary entries — is the only candidate that is positive on both
  splits, but its D0 gain is +0.0018 and it is +0.0287 on D1. Direction is
  consistent; magnitude is not established, and without a NULL the gain cannot be
  attributed to real structural semantics.
* `FULL-DESC` is the capacity diagnostic and it settles the compression question
  in the negative: removing the 128-d bottleneck entirely recovers ≈ 0.10 Dev
  Teacher R² over `GLOBAL-128` (§3) but buys only +0.0035 Dev RMSE — about the
  same downstream gain as `OCC-128`, which does not recover that response
  capacity at all. Downstream, the 128-d compression is **not** the bottleneck.

---

## 6. Verdicts

| judgment | value | evidence |
|---|---|---|
| `P0_BASELINE_RECOVERED` | **TRUE** | 0.5926 / 0.6295 vs 0.5936 / 0.6305; sparse path 0.5893 |
| `REGRESSION_DUE_TO_INIT_SCALE` | **TRUE** | preact − legacy = −0.0488 [−0.0759,−0.0218] = the whole previous-round gap |
| `REPRESENTATION_LOSS_LOCATED` | **TRUE (descriptor ≫ SVD)** | Task A: EXACT 0.96 vs FULL-DESC 0.56 vs GLOBAL 0.45 (Dev R²) |
| `DIRECT_RESPONSE_SIGNAL` | **TRUE** | +0.2487 (D0) and +0.1910 (D1) over `SHARED-LIN`, both CIs exclude 0 |
| `DIRECT_COMPLEMENTS_SHARED` | **FALSE** | −0.0187; residual used (18.8 %) but overfits (best ep 72) |
| `ADDITIVE_LOCAL_RESPONSE_SIGNAL` | **D0-positive, D1-not-established** | −0.0092 (D0, inside ±0.02) vs −0.0701 (D1) |
| `TASK_C_128D_CANDIDATE` | **FALSE** | best D0 +0.0035 < 0.015 gate; `OCC-128` +0.0018/+0.0287 split-dependent |
| `COMPRESSION_IS_DOWNSTREAM_BOTTLENECK` | **FALSE** | `FULL-DESC` +0.0035 while recovering ≥ 0.11 Teacher R² |
| `PERFORMANCE_ADVANCE` | **FALSE** | best Dev 0.5891 vs baseline 0.5936 (+0.0045), below the 0.015 gate |
| `STRUCTURAL_SEMANTICS_ESTABLISHED` | **UNKNOWN** | no NULL arm was triggered (Task C gate) |

---

## 7. Official Valid, R2 fusion and other unrun branches

* **Official Valid: NOT READ.** At most one candidate (`OCC-128`) is positive on
  both splits, mean +0.0153, but the task-C gate that would have created its
  TAIL-NULL (D0 ≥ 0.015) did not fire, so a Valid number would be a capacity
  coordinate without a semantic control, at 0.6–0.7σ of the Dev noise. Recorded
  as a deliberate gate interpretation (`ERRATA` §2.8), not as a missed step.
* **TAIL-NULL**: not executed (gate). **λ = 0.1 ridge control**: not triggered
  (`DIRECT-RIDGE` is 0.066 behind the baseline). **R2 fusion**: not executed
  (needs a clearly valuable new shared representation; none established).
* **Task C `OCC-128` D1 result** is reported as a confirmation only; it did not
  change any model, epoch or claim.

---

## 8. Cost, runs, failures

* 20 final runs + 1 re-run, **0.1495 A100·h**, 4 069 epochs, 0.1 s/epoch steady
  state on the fast path (`FULL-DESC` ≈ 0.2 s/epoch). CPU: bases 6 s/split,
  Task A **3 548 s (D0, 12 designs) + ≈ 570 s (D1, 4 designs)**, i.e. 69 min of
  CPU wall time (`EXACT` 266–426 s per transform, `FULL-DESC` 615–695 s per
  transform on D0, partly unconverged).
* `rr` runs: `sps-prep`, `sps-clean`, `sps-p0b-D0` (failed on a missing constant),
  `sps-p0b-D0b`, `sps-c-D0` (failed on the same constant), `sps-c-D0b`, `sps-d1`,
  `sps-hybridfix`; all final runs exit 0.
* Failures and repairs: (i) `sp_common` did not re-export `ADAM_BETAS/ADAM_EPS`,
  so the first D0/C attempts failed before any epoch — fixed and re-run;
  (ii) the hybrid residual was not zero-initialised — caught by the unit test,
  arm re-run; (iii) a `--no-clobber` pull kept a stale D1 checkpoint next to a
  final `run.json` — re-pulled with overwrite, all 20 triples verified consistent;
  (iv) `analysis/basis_D0.json` was written by a host-local job and briefly made
  the remote worktree dirty — untracked, remote copy moved aside.

---

## 9. Honest limitations

1. Single seed, 504-molecule Dev. CIs for the main contrasts are ±0.03–0.07, so
   the `OCC-128` (+0.0018/+0.0287) and `FULL-DESC` (+0.0035) results are within
   noise; only `DIRECT_RESPONSE_SIGNAL` is CI-separated on both splits.
2. `DIRECT-LIN`/`DIRECT-RIDGE` were not repeated on D1 for `DIRECT-LIN` (the
   regularised arm was); `SHARED+DIRECT` was not repeated on D1 because its D0
   sign was negative.
3. Local and compute-host basis files are numerically but not bit-wise identical
   (`ERRATA` §2.5), so Task A (Teacher) and Task C (downstream) are matched by
   construction rule, not by bytes.
4. Task A's `FULL-DESC` solves are partly unconverged (`istop = 7`) and are lower
   bounds; the `EXACT|RAW-SCALED` α = 0.01 solve is also unconverged.
5. The direct arms start from a matched but small initial response
   (`M_init = B_legacy[:, :4]`, `‖DM‖` RMS 0.0033). Training rescales it, but the
   initial transient differs from the shared nonlinear arm, which sees an
   LN-normalised preactivation. The RAW trio (preactivation-calibrated) is the
   scale-controlled comparison, and it reproduces the same ordering.
6. Teacher-response capacity (Task A) is measured against a frozen Teacher whose
   own held-out generalisation is not independent of this data; the numbers are
   *proxy* response ceilings, not task ceilings.
7. No NULL arm, no low-label arm, no K sweep, no seed replication: all
   pre-registered as out of scope or gated off.

---

## 10. Where the evidence points

1. **The complete role space is the only place the local response actually
   lives.** A 4-d linear map over 29 828 roles beats the 128-d shared linear map
   by 0.19–0.25 RMSE and closes to within 0.01 of the nonlinear shared model on
   D0; the compressed map is at its representation ceiling. Any future explicit
   structure model should treat the full role space as the response carrier.
2. **The bottleneck moved from representation to supervision/regularisation.**
   The direct map's own ceiling is ≈ 0.25 RMSE but it stops at 0.66; the hybrid
   experiment shows that simply adding the same freedom on top of the shared
   nonlinearity makes things worse. The next controlled step is a *support-aware
   estimator* of `A` — hierarchical/partial pooling across size × root class ×
   Fit-DF, or an explicit support-conditioned shrinkage schedule — evaluated
   against the same matched baselines. This is the single recommended direction.
3. **Stop:** new fixed bases for downstream performance (`SIZE-128` worse,
   `OCC-128` and `FULL-DESC` within noise; the 128-d compression is not the
   bottleneck), extra residual freedom at K = 4, and further vocabulary or width
   expansion.
4. **Open question this round could not answer:** whether the real-vs-null
   distinction of the *direct* role response exists at all. It requires a
   support-matched NULL for `DIRECT-RIDGE`, which was outside the round's scope.

---

## 11. Artifact index

* `PROTOCOL.md`, `configs/experiment.yaml`, `configs/batch_p0b_D0.json`,
  `configs/batch_c_D0.json`, `configs/batch_d1.json`, `configs/batch_fix.json`,
  `.gitignore`
* `code/` (9 modules), `tests/test_sp_units.py` (7 tests)
* `analysis/`: `p0_equivalence_D0.json`, `basis_D0_analysis_host.json` (the tracked copy of the host-local
  diagnostics),
  `taskA_D0.json`, `taskA_D1.json`, `main_table.csv/.json`,
  `comparisons_D0.json`, `comparisons_D1.json`, `gates.json`, `probes_D0.json`,
  `batch_*.json(l)`, `figures.json`
* `results/<name>/`: `run.json`, `trajectory.json`, `curve.csv`,
  `checkpoint_{best,final}.pt`, `{best,final}_predictions.npz` (git-ignored;
  pulled from the compute host)
* `figures/`: `fig1_representation_response_D0.png`,
  `fig1_representation_response_D1.png`, `fig2_arms_D0.png`,
  `fig3_residual_usage.png`

**Reproduce**

```bash
cd tracks/structural-sufficiency/structure_preserving_shared_computation_v0/code
uv run python sp_basis.py --split D0            # + --split D1
uv run python sp_p0.py --split D0               # sparse/cached equivalence
uv run pytest -q ../tests/test_sp_units.py
uv run python sp_stageA.py --split D0           # isolated Teacher diagnostic
# GPU batches go through rr only:
#   rr run res sps-p0b-D0b --pool res-gpu0 -- python .../sp_batch.py --config .../batch_p0b_D0.json
#   rr run res sps-c-D0b   --pool res-gpu1 -- python .../sp_batch.py --config .../batch_c_D0.json
#   rr run res sps-d1      --pool res-gpu0 -- python .../sp_batch.py --config .../batch_d1.json
uv run python sp_analysis.py --probe && uv run python sp_figures.py
```

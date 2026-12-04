# REPORT — structural_role_sharing_route_8h_v0

Round: `tracks/structural-sufficiency/structural_role_sharing_route_8h_v0/`
Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen before the first
formal training run. Research-context baseline: `1a55b0d7`.

Execution regime: `res` (hostname `a100-2`), two `NVIDIA A100-SXM4-40GB`,
driver `550.163.01`, torch `2.5.1+cu124`, CUDA 12.4, Python 3.12.14, `rr`
process backend, pools `res-gpu0` / `res-gpu1` (one sequential arm batch per
GPU). Training revision: each batch's commit is recorded in its `rr` metadata
(the run ids are listed in §11); analysis and report revision: the closing
commits.

Data: isolated MolLipo Train/Valid cache
`common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, sha256
`f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`.
**Official Test was never constructed, read or evaluated** (`test_accessed=false`
everywhere). Official Valid was encoded once, after the final queue was locked,
and evaluated once (§9).

Scaler/identity anchors: full-Train CORE rebuild reproduces the historical
dictionary exactly — **501 types / 1018 roles**, content sha256
`82fc1fa74ace…`, role registry sha256 `e75ea37a…`; the round's CORE/ALL assets
are identical on the local analysis host and the compute host (x-cache sha256
`f50e250f249e…` / `ec3f0004f5ef…`).

---

## 0. Front-page answers

**1. Does the "attributes generate dictionary weights" idea work?**
**Partially, and not as a performance win in the end-to-end task.** A generator
`W[p] = g(role_p)` built from the real structure of role `p` is *much* better
than a size/DF-matched random correspondence
(`SLOT-REAL 0.6409` vs `SLOT-NULL 0.7347`, gain **+0.0938** [+0.0567,+0.1296];
`SHARE-LIN-REAL 0.6261` vs `SHARE-LIN-NULL 0.6505`, **+0.0244**
[−0.0065,+0.0539]), but it does **not** beat independent free weights on the
same input (`0.6261` vs `FREE-LOG 0.6137`, Δ **−0.0124** [−0.0480,+0.0223]).
On Official Valid the full-Train version of the best shared model reaches
**0.6850** vs `0.7463` for the free baseline and `0.8484` for its matched null.

**2. If it works, why — is real structural semantics beyond random sharing and
plain regularisation?**
Within the D0/CORE screen: yes, the semantics matter — real descriptors beat
the matched NULL and the data-driven low-rank `XPCA` basis
(`0.6261` vs `0.6876`, **+0.0615** [+0.0266,+0.0964]), and ordinary first-layer
`L2` regularisation does essentially nothing (`FREE-LOG-RIDGE0.01` **+0.0015**
[−0.0039,+0.0066]). Quantitatively, the shared generator maps descriptor
geometry into weight geometry (Spearman 0.311 between descriptor cosine and
weight cosine) while the null destroys it (0.005). **But this specificity does
not replicate on D1** (§6), so it is not a stable mechanism claim.

**3. If not, where does it fail — representation, sharing constraint,
optimisation, capacity, coverage or supervision?**
The *representation* is not the limiting factor for explaining the Teacher
response: with the untruncated role space the unregularised linear solve
reaches standardised Teacher **R² 0.9950** (lower bound; LSMR hit its iteration
limit) vs **0.8206** for the 1018-role CORE space (§3.3). The failure is in the
**capacity/bias trade-off of the shared parameterisation for the downstream
graph-level task**: the compressed generator has 11.7k–20.9k parameters and
cannot match the free map's Fit (best-epoch Fit 0.43 vs 0.23), and adding
role-specific residual freedom (HYBRID) makes it worse, not better
(`0.6168` vs `0.5936` in ALL). What remains **indistinguishable** is whether a
better shared functional form (still fixed low-rank, but with more structure
than one linear SVD basis) would close the gap; this round does not separate
"shared function class too weak" from "graph-level supervision cannot use it".

**4. Does sharing improve limited-label and low-support generalisation?**
**Limited labels: yes, strongly.** With the full Fit dictionary but nested
scaffold subsets of labels, `SHARE-LIN-REAL` beats `FREE-LOG` by **+0.0605**
[+0.0193,+0.1041] at 25 % (714 labels) and **+0.0690** [+0.0333,+0.1036] at
50 % (1 428 labels), and beats the matched NULL by +0.0369 / +0.0436; at 100 %
the advantage disappears (−0.0124). **Low-support structures: no.** On the
bottom-20 % mean-DF Dev molecules the real shared model is *worse* than the
free map (0.6090 vs 0.5981), so the label-efficiency gain is not explained by
low-support roles.

**5. Does complete real structure coverage matter?**
**For the representation, yes; for downstream Dev performance, split-dependent.**
ALL-SEEN with the same shared generator improves D0 by **+0.0325**
[+0.0001,+0.0650] (`0.6261 → 0.5936`) and beats the ALL-SEEN null by +0.1154;
but on D1 the same move is **−0.0142** [−0.0573,+0.0266], and with free weights
coverage expansion is catastrophic (−0.0937 D0, −0.0744 D1). `COVERAGE_LIMITED`
is therefore reported as **UNSTABLE / not established across splits**.

**6. Do local structure organisation and local nonlinearity add value?**
**Local per-atom nonlinearity: decisively yes and it replicates.**
`LOCAL-S 0.6146` vs `EARLY-S 0.7521` (**+0.1375** [+0.0946,+0.1876], D0) and
`0.6292` vs `0.7190` (**+0.0898** [+0.0454,+0.1327], D1). **The local second
moment `V`: no.** `LOCAL-V` vs `LOCAL-S` is +0.0009 [−0.0157,+0.0182] (D0) and
−0.0084 (D1). **Real cross-role co-occurrence: yes** — the de-organised `PERM-V`
input is far worse (0.7215 vs 0.6137, +0.1078), even though PERM creates 8.6×
more unique local rows (70 407 vs 8 163), i.e. uniqueness is not the mechanism.

**7. Best performance and the gap to fair baselines / strong references.**
Best D0 Dev: **0.5936** (`SHARE-LIN-REAL`, ALL-SEEN, 11 717 parameters).
Best D1 Dev: **0.6164** (same family, CORE). Historical same-split reference
`R2_REF` D0/s0 = **0.5477** (SAME_SPLIT_REFERENCE, not re-run); `G_EGO2_5`
0.5161. Official Valid (one-shot, locked): **0.6850** for that model,
`FREE-LOG` 0.7463, `LOCAL-S` 0.7602, null 0.8484, versus historical Valid
coordinates `RAW-GNN-V` 0.6295, Teacher probe 0.6551, `DICT-COUNT` 0.7828,
NLRE arms 0.793–0.906. So the best explicit dictionary model in this round is
trained in **0.070 A100·h** and clearly the best dictionary model so far, but it
is still 0.0459 behind the same-split R2 reference and 0.0555 behind
RAW-GNN-V on Valid; it misses the ≤0.68 absolute coordinate by 0.0050.

**8. Can credible real structural contribution rules be found from the actual
computation?**
**Yes for traceability, only partially for "rules".** First-layer
decomposition is numerically exact (`max |Σ_p U_v[p]W[p] + b − a_v| = 6e-8`),
whole-graph replay from the decomposed items is exact, and deleting one *real*
occurrence changes the prediction by 0.050–0.074 on average. But contributions
are **distributed**: high-attribution occurrences change the prediction only
1.1–1.6× more than size/DF-matched random occurrences, and a role's
prediction-level effect direction has cosine 0.59–0.67 across different
molecules (i.e. real context dependence). Real sharing makes role effects more
context-stable (0.671) than free weights (0.588); this is a genuine,
reproducible observation about the learned function, not a chemical claim.

**9. Are there structural-discovery leads worth pursuing?**
Only weak ones. ALL-SEEN helps in one split and hurts in the other; the
residual/role-specific branch hurts; label efficiency is the only place where
real sharing shows a large, consistent, CI-separated effect. The most
promising lead is **not** "more structures" but "shared structure priors under
label scarcity", plus the fixed-role-count bottleneck diagnosis: the model's
unique local rows (8 163 for 90 514 Fit atoms) collapse 18.9 % of Dev atoms
into rows shared with a different complete ego.

**10. What should be studied next, and what should stop?**
Stop: adding capacity (K=32 hurts), adding role-specific residual weights
(hurts), free weights over expanded role spaces (hurts), and any further
"bigger MLP over more role counts" search. Continue: (a) label-efficient
training with structural generators (the only reproducible gain), (b) the
task-conditioned residual discovery question (Q7), which was **not executed**
because the coverage branch did not provide a stable positive and the
pre-registered condition was not met, and (c) a supervised
response-alignment objective (Q6), also **not executed** (condition not met).
Suggested single next question: *does a structurally generated role function
preserve its label-efficiency advantage when the label budget is the only
variable and the dictionary is held fixed across seeds?* (multi-seed, 2 splits).

---

## 1. What was built and what was verified

Code: `code/rs_common.py` (constants/identity/IO), `rs_struct.py` (Fit-only
CORE/ALL dictionaries, sparse role counts, descriptors, null permutation, SLOT
tensors), `rs_prepare.py` (per-split assets, Valid encoding), `rs_data.py`
(sparse batches, exact prediction), `rs_model.py` (all arms),
`rs_train.py`/`rs_batch.py` (recipe, early stopping, fixed-epoch final runs),
`rs_checks.py`, `rs_p0.py`, `rs_alllinear.py`, `rs_trace.py`, `rs_analyze.py`,
`rs_evidence.py`, `rs_figures.py`, `rs_final.py`. Tests: `tests/test_rs_units.py`
(9 CPU tests, pass).

Checks (`analysis/checks_D0.json`, 20 checks, **all pass**; thresholds in
`PROTOCOL.md` §14): cache/split identity, no Test key, Fit-only dictionary
(all 499 D0 CORE keys are reachable in the Fit enumeration; no zero-DF role),
sparse X equals an independent dense `srr_match` reference on 60 graphs
(max diff 0.0), atom-renumbering invariance (20 graphs, 0.0), CORE/ALL shared
role counts identical (1 013 shared roles, 0.0), REAL/NULL parameter match
(20 870 = 20 870), init weight RMS matched to the free init (0.01814 vs
0.01809, 0.3 %), SLOT online/materialised equality (0.0), sparse-vs-dense
forward (1.8e-7), strict per-atom locality (other-atom change exactly 0.0,
target change 0.249), ridge/hybrid penalty reaches the intended parameters,
all parameters finite and updated, checkpoint replay (0.0), test/teacher flags
false, and the PERM audit gate.

PERM audit (`analysis/p0_perm_D0.json`): 99.97 % of graphs changed, per-group
per-column multisets exactly preserved, nnz preserved, graph-level role totals
max |Δ| = 0, diagonal of the co-occurrence matrix unchanged, off-diagonal
median relative change **0.546** (94.3 % of pairs change >1e-3) → a strong
intervention, not a weak null.

---

## 2. Structural assets (Fit-only, per split)

| split | CORE types | CORE roles | ALL types | ALL roles | Fit graphs | Dev graphs |
|---|---:|---:|---:|---:|---:|---:|
| D0 | 499 | 1 013 | 17 474 | 29 828 | 2 856 | 504 |
| D1 | 499 | 1 016 | 17 205 | 29 420 | 2 856 | 504 |
| full Train | **501** | **1 018** | 18 240 | 31 108 | 3 360 | – |

The full-Train CORE rebuild reproduces the historical identity. Descriptor
basis: 6 fixed blocks, raw dim 1 051–1 142, numerical rank ≥ 128 → q = 128 for
every CORE/ALL asset; the matched NULL changes 98.2–99.9 % of role rows with
median real-vs-null descriptor cosine **0.02** (**not** `WEAK_NULL`).

Coverage classes (matched instance mass, Fit / Dev):

| split | CORE Fit | truncated Fit | never Fit | CORE Dev | truncated Dev | never Dev |
|---|---:|---:|---:|---:|---:|---:|
| D0 | 60.08 % | 39.92 % | 0 % | 58.79 % | 40.33 % | 0.88 % |
| D1 | 59.80 % | 40.20 % | 0 % | 60.14 % | 38.66 % | 1.20 % |

Support and local-row statistics (D0 / D1): role Fit molecule DF median 316 /
317, 10th percentile 144 / 145; 99.2 % / 99.6 % of CORE roles occur in Dev;
**X rows are massively collapsed** — 90.98 % / 90.20 % of Fit atoms are repeats
of another atom's row, only 8 163 / 7 550 unique rows for 76 713 / 77 028 Fit
atoms; 18.9 % / 18.8 % of Dev atoms have a row shared with an atom whose
complete radius-2 ego differs (up to 18 / 20 distinct egos per row). This is
the concrete "+1018 roles is lossy" evidence (Q4/Q5).

---

## 3. P0 low-cost learning references

### 3.1 Kernels (D0, λ grid 1e-3/1e-2/1e-1/1, Fit-only normalisation)

| representation | dims | λ* | best Dev RMSE | best linear-kernel RMSE |
|---|---:|---:|---:|---:|
| BAG (role counts/√N + N, log N) | 1 015 | 0.01 (RBF) | **0.6714** | 0.8184 (λ=1) |
| HIST-X (exact local X row histogram) | 7 609 | 0.001 (RBF) | 0.8545 | 1.1432 |
| HIST-EGO (rooted radius-2 WL ego histogram) | 10 238 | 0.01 (RBF) | 0.8865 | 1.1168 |

Preserving the *local structural distribution* (HIST-X) is **much worse** than
the simple graph-level role bag, and complete ego identity (HIST-EGO) is worse
still. Kernel ridge is not a better learning-efficiency route than the neural
free map (0.6137). Effective Φ *identity* is not where the information is.

### 3.2 PERM fingerprint audit (D0)

| quantity | real X | PERM X |
|---|---:|---:|
| unique local rows | 8 163 | **70 407** |
| row repeat fraction | 0.910 | 0.222 |
| singleton row fraction | 0.392 | **0.963** |
| molecules with a unique row histogram | 0.972 | 1.000 |
| mean pairwise Jaccard of molecule row sets | 0.0229 | 0.0030 |

De-organising the per-atom rows makes local rows 8.6× more unique — and the
model is much worse (`PERM-V 0.7215` vs `0.6137`). "Make every training row
unique" is **not** a viable account of why explicit structure fails.

### 3.3 ALL-LINEAR Teacher diagnostic (isolated, `analysis/all_linear.json`)

Separate entry point; never used for any model choice. Same real 1–5-node
rooted instances, unregularised sparse LSMR on standardised Teacher responses
(4 channels, intercept):

| design | shape | nnz | zero cols | LSMR | standardised R² (mean) | per-channel |
|---|---:|---:|---:|---|---:|---|
| CORE | 90 514 × 1 019 | 899 417 | 0 | **converged** (istop=2, ~2 990 it) | **0.8206** | 0.811/0.768/0.857/0.847 |
| ALL-SEEN | 90 514 × 31 109 | 1 432 779 | 0 | istop=**7** (4 000-iteration limit, rel. residual 5.7e-2/9.7e-2) | **0.9950** (lower bound) | 0.997/0.991/0.997/0.996 |

CORE AX = 0.8206 reproduces the historical X-LINEAR R² **exactly**, which is an
identity anchor for the role-count construction. The untruncated space is a
**lower bound** of 0.9950 and is *not* claimed as the optimal linear limit
(LSMR did not converge). Exact-X group-mean ceilings: CORE 0.9639 (historical
96.7 %), ALL 1.000. Old SHARED-ALL (not converged) 0.6944, old MLP 0.9515.

**Reading:** the truncated role space loses a large amount of *linearly
recoverable* Teacher information; coverage, not the linear/shared algebra, is
the representation-side bottleneck. It does **not** follow that downstream task
Dev error must improve — §5.2 shows it does not, stably.

---

## 4. Stage A — clean baselines and the supervised gap (D0/CORE)

| arm | params | best ep | Fit (best) | **Dev best** | Dev final | last-20 Dev | A100·h |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LINEAR` (X→4) | 7 129 | 82 | 0.5736 | 0.7094 | 0.7627 | 0.7431 | 0.054 |
| `COUNT` (SRR DICT-COUNT) | 195 265 | 8 | 0.4358 | 0.6912 | 0.7097 | 0.7102 | 0.006 |
| `FREE-LOG` | 68 357 | 78 | 0.2520 | **0.6137** | 0.6667 | 0.6466 | 0.013 |
| `FREE-RMS128` | 133 381 | 38 | 0.2497 | 0.6576 | 0.7015 | 0.6982 | 0.037 |
| `FREE-LOG-RIDGE0.01` | 68 357 | 78 | 0.2618 | **0.6122** | 0.6617 | 0.6469 | 0.053 |
| `FREE-LOG-RIDGE0.1` | 68 357 | 104 | 0.2574 | 0.6136 | 0.6674 | 0.6511 | 0.016 |

Paired bootstraps (2 000, seed 1703; molecule / scaffold-cluster 95 % CI):
FREE-LOG − LINEAR **+0.0957** [+0.0579,+0.1327]; − COUNT **+0.0775**
[+0.0359,+0.1201]; − FREE-RMS128 **+0.0439** [+0.0146,+0.0735].
Ridge: **+0.0015** [−0.0039,+0.0066] and **+0.0001** [−0.0212,+0.0211].
**Q1 partial answer:** free local nonlinearity (not width, not input scaling,
not first-layer L2) is what closes most of the gap between a role bag and a
local map; ordinary regularisation is essentially inert here.

---

## 5. Stage B — structurally generated role weights (D0)

### 5.1 CORE

| arm | params | best ep | Fit (best) | Dev best | Δ vs FREE | Δ vs matched control |
|---|---:|---:|---:|---:|---:|---:|
| `SHARE-LIN-REAL` | 11 717 | 124 | 0.4298 | 0.6261 | −0.0124 [−0.0480,+0.0223] | **+0.0244** vs NULL [−0.0065,+0.0539]; **+0.0615** vs XPCA [+0.0266,+0.0964] |
| `SHARE-LIN-NULL` | 11 717 | 151 | 0.3865 | 0.6505 | −0.0368 | — |
| `SHARE-LIN-XPCA` | 11 717 | 56 | 0.4671 | 0.6876 | −0.0739 | — |
| `SLOT-REAL` | 20 870 | 254 | 0.5398 | 0.6409 | −0.0272 [−0.0723,+0.0200] | **+0.0938** vs SLOT-NULL [+0.0567,+0.1296] |
| `SLOT-NULL` | 20 870 | 161 | 0.5934 | 0.7347 | −0.1210 | — |

**Screen verdict:** `SHARE-LIN-REAL` is **not** better than FREE-LOG
(Δ = −0.0124, CI includes 0), so the pre-registered
`STRUCTURAL_SHARING_SCREEN_POSITIVE` criterion (REAL − FREE ≥ 0.02) is **not
met**. Real descriptors do, however, beat the matched NULL and the data-driven
`XPCA` basis, so this is **not** `GENERIC_REGULARIZATION_ONLY`. The correct
label for the screen is **`SHARING_CAPACITY_OR_BIAS_LIMITED` with a
structural-specificity component** (Fit-at-best 0.430 vs FREE 0.252 shows the compressed
generator cannot use its capacity the way free weights do).

The B4 residual gate was **not** triggered in D0/CORE (REAL is within 0.020 of
FREE but is *worse* on bottom-20 % DF molecules: 0.6090 vs 0.5981). Because the
D0 ALL-SEEN model *did* exceed +0.015 vs FREE, the hybrid pair was still run in
the ALL mode to test complementarity:

| arm (ALL-SEEN) | params | best ep | Dev best | comparison |
|---|---:|---:|---:|---|
| `HYBRID-REAL` | 1 920 709 | 103 | 0.6168 | −0.0232 vs `SHARE-LIN-REAL` [−0.0587,+0.0128] (Fit@best 0.2344) |
| `HYBRID-NULL` | 1 920 709 | 88 | 0.6235 | REAL − NULL **+0.0067** [−0.0190,+0.0329] (Fit@best 0.2374) |

Role-specific residual freedom destroys most of the shared gain: the pure
shared model (`0.5936`) is the best configuration.

### 5.2 Coverage (ALL-SEEN) — Q4

| arm | CORE Dev | ALL Dev | Δ (ALL−CORE) | CORE params | ALL params |
|---|---:|---:|---:|---:|---:|
| `SHARE-LIN-REAL` | 0.6261 | **0.5936** | **+0.0325** [+0.0001,+0.0650] (scaffold CI [−0.0088,+0.0722]) | 11 717 | 11 717 |
| `SHARE-LIN-NULL` | 0.6505 | 0.7090 | −0.0584 [−0.1021,−0.0164] | 11 717 | 11 717 |
| `FREE-LOG` | 0.6137 | 0.7074 | −0.0937 [−0.1338,−0.0536] | 68 357 | 1 912 517 |
| `SLOT-REAL` | 0.6409 | 0.6277 | +0.0132 [−0.0241,+0.0476] | 20 870 | 20 870 |

The shared generator is the *only* arm that can exploit the 29× larger role
space; the free map collapses because its parameter count explodes. The gain
is real but **fragile** (molecule CI starts at +0.0001; scaffold CI includes 0)
and it reverses on D1 (§6).

`ALL-OPEN` was **not executed**: the never-seen-in-Fit instance mass is only
0.88 % (D0) / 1.20 % (D1) of Dev instances, i.e. below any detectable effect,
and the protocol allows skipping when the shared function's OOV path would only
move such a small mass. Reported as UNKNOWN, not as evidence against unseen
structures.

---

## 6. Stage C — composition, local response, and the D1 replication

### 6.1 Composition (D0/CORE, then D1/CORE)

| contrast | D0 gain (95 % CI) | D1 gain (95 % CI) |
|---|---:|---:|
| `LOCAL-S` vs `EARLY-S` (per-atom nonlinearity before pooling) | **+0.1375** [+0.0946,+0.1876] | **+0.0898** [+0.0454,+0.1327] |
| `LOCAL-V` vs `LOCAL-S` (second moment) | +0.0009 [−0.0157,+0.0182] | see below |
| `LOCAL-V` vs `EARLY-S` | +0.1384 [+0.0977,+0.1847] | — |
| `PERM-V` vs `LOCAL-V` (real co-occurrence) | −0.1078 (PERM 0.7215 vs 0.6137) | not run (gate uses D0) |

`LOCAL-V` and `LOCAL-S` are statistically indistinguishable (D1: `LOCAL-S`
0.6292 vs `FREE-LOG` 0.6208, −0.0084). **Local nonlinear composition is the one
large, cross-split-consistent mechanism**; the local *second moment* is not,
and real co-occurrence is needed by the free map.

### 6.2 Response-dimension bottleneck (C3)

| arm | CORE Dev | ALL Dev |
|---|---:|---:|
| `FREE-LOG-K32` | 0.6368 (vs 0.6137 at K=4, −0.0231) | — |
| `SHARE-LIN-REAL-K32` | 0.6350 (vs 0.6261, −0.0089) | 0.6031 (vs 0.5936, −0.0095) |

Widening the local response **hurts** in both families. The K=4 bottleneck is
not binding; the problem is not "too few local response channels".

### 6.3 D1 (second frozen split, independent dictionaries/scales)

| arm | D1 Dev best | D0 Dev best | direction |
|---|---:|---:|---|
| `FREE-LOG` | 0.6208 | 0.6137 | base |
| `SHARE-LIN-REAL` | **0.6164** | 0.6261 | small gain on D1, small loss on D0 |
| `SHARE-LIN-NULL` | 0.6158 | 0.6505 | **REAL − NULL = −0.0006** on D1 (vs +0.0244 on D0) |
| `LOCAL-S` | 0.6292 | 0.6146 | — |
| `EARLY-S` | 0.7190 | 0.7521 | composition effect replicates |
| `SHARE-LIN-REAL` ALL | 0.6305 | 0.5936 | **coverage effect reverses** |
| `FREE-LOG` ALL | 0.6951 | 0.7074 | — |
| `SHARE-LIN-NULL` ALL | 0.6662 | 0.7090 | — |

The D1 null is equally strong (98.2 % of role rows permuted, median descriptor
cosine 0.013), so the disappearance of the REAL>NULL gap is a genuine
**replication failure**, not a weak control. D0's positive specificity signal
(CI already crossing 0) is therefore reported as **unstable**.

Seed-1 replication was **not** run: the protocol allows it only when the core
mechanism gap is ≥ 0.03 *and* D0/D1 conflict; the D0 REAL−NULL gap is 0.0244, so
the fixed trigger did not fire.

---

## 7. Stage D — label efficiency (D0, nested scaffold subsets)

| labels | graphs | FREE-LOG | SHARE-LIN-REAL | SHARE-LIN-NULL | REAL−FREE (95 % CI) | REAL−NULL |
|---|---:|---:|---:|---:|---:|---:|
| 25 % | 714 | 0.9007 | **0.8402** | 0.8771 | **+0.0605** [+0.0193,+0.1041] | +0.0369 |
| 50 % | 1 428 | 0.8063 | **0.7373** | 0.7809 | **+0.0690** [+0.0333,+0.1036] | +0.0436 |
| 100 % | 2 856 | 0.6137 | 0.6261 | 0.6505 | −0.0124 [−0.0480,+0.0223] | +0.0244 |

Dictionary, descriptors, scales and the training recipe are identical across
the three budgets; only the labelled rows and the target scaler change;
unselected Fit labels are erased to NaN before any use (checked in
`rs_train.py`). **Q3 answer:** sharing does improve label efficiency — the
advantage grows monotonically as labels shrink and is CI-separated at both
25 % and 50 %, while the matched null's gain over FREE is smaller and not
separated. It does **not** come from low-support roles (§4 of the front page).

Stages **D2** (response-alignment supervision) and **D3** (task-conditioned
structure discovery) were **not executed**: both are conditional on evidence
that did not appear (D2 on a general Fit/Dev generalisation failure with a
verifiable matched-pair catalogue; D3 on a stable coverage gain). Q6 and Q7 are
reported as **UNKNOWN**.

---

## 8. Stage E — exact trace, intervention and reuse

`analysis/trace_*.json`, `intervention_*.json`, `role_consistency_*.json`;
figure `figures/structure_contribution_trace.png`.

* **Exact decomposition.** For 18 molecules per model (6 lowest-error, 6
  highest-error, 6 highest truncated-mass — not only successes),
  `Σ_p U_v[p]W[p] + b` matches the model's first-layer activation to
  **6e-8–9e-8**, and the replay from the decomposed per-instance items matches
  the model prediction to **< 1e-6** (`replay_pass=true` for FREE-LOG,
  SHARE-LIN-REAL (CORE and ALL), LOCAL-S).
* **Real-occurrence intervention** (decrement every role-count entry produced
  by one *real* matched occurrence, recompute the full forward):

| model | mean |Δpred| high-attribution | mean |Δpred| matched random | ratio |
|---|---:|---:|---:|
| `FREE-LOG` | 0.0563 | 0.0520 | 1.08 |
| `SHARE-LIN-REAL` (CORE) | 0.0496 | 0.0319 | 1.56 |
| `LOCAL-S` | 0.0743 | 0.0478 | 1.55 |

  Contributions are **distributed**; no single occurrence dominates, and the
  distance between "high" and "random" is modest. The intervention is a
  representation-evidence mask, not a chemical edit.
* **Reuse / context.** Within a role, the first-layer contribution direction is
  mechanically fixed (cosine 1.0 by construction), but the **prediction-level**
  effect direction varies across contexts: mean cosine 0.588 (FREE-LOG), 0.602
  (NULL), **0.671** (REAL). Descriptor geometry is encoded in the weight
  geometry only for REAL sharing (Spearman 0.311 vs 0.005). Same topology with
  different attributes therefore gets different weights that follow the
  descriptor, but the *task* effect of that role is still context-dependent.
* No claim of chemical causality is made: structure identity, activation
  traceability, model dependence, task contribution and chemical meaning are
  reported separately.

---

## 9. Full-Train final and one-shot Official Valid

`analysis/final_queue_lock.json` was written **before** any full-Train training
and contains the four candidates selected by the D0 rules (best absolute, its
matched null, the fair free baseline, the composition representative) with the
D0-selected stop epochs. Final runs use the original 360-epoch cosine horizon
and stop at the locked epoch (no early stopping, no Valid read).

| candidate | mode | stop epoch | params | Fit RMSE | **Official Valid RMSE** | Valid MAE |
|---|---|---:|---:|---:|---:|---:|
| `ALL/SHARE-LIN-REAL` | ALL | 173 | 11 717 | 0.4267 | **0.6850** | 0.5119 |
| `CORE/FREE-LOG` | CORE | 78 | 68 677 | 0.2668 | 0.7463 | 0.5736 |
| `CORE/LOCAL-S` | CORE | 82 | 68 677 | 0.2623 | 0.7602 | 0.5750 |
| `ALL/SHARE-LIN-NULL` | ALL | 156 | 11 717 | 0.4782 | 0.8484 | 0.6365 |

Historical Valid coordinates (not re-run, different protocol identities):
RAW-GNN-V 0.6295, Teacher probe 0.6551, DICT-COUNT 0.7828, DICT-V 0.7875,
NLRE arms 0.793–0.906. The round's best model is the strongest **explicit
dictionary** model recorded in this track, but it remains 0.0555 behind
RAW-GNN-V, 0.0300 behind the Teacher probe and misses the ≤0.68 coordinate by
0.0050. Official Valid has been reused repeatedly in this track, so this is
**development evidence**, not blind confirmation. No further training was
started after this evaluation.

Residual fusion with R2 (`ŷ = ŷ_R2 + ρ_dictionary`) was **not executed**: it
requires verifiable Fold-out-of-fit R2 predictions inside Fit, and no such
asset was available within the wall-clock budget; the matched-random residual
control would have been mandatory, so a partial run would not have been
interpretable. Reported as UNKNOWN.

---

## 10. Route labels (independent, not mutually exclusive)

* `PERFORMANCE_ADVANCE` — **NO** (0.6850 > 0.68 absolute coordinate; but it *is*
  the best dictionary model of the track and beats its fair free baseline by
  0.0613 on Valid).
* `STRUCTURAL_SHARING_SUPPORTED_SCREEN` — **NO** (D0 REAL−NULL +0.0244 with a CI
  that includes 0; D1 REAL−NULL −0.0006).
* `GENERIC_REGULARIZATION_ONLY` — **NO** (REAL beats XPCA by +0.0615 with a CI
  above 0; the RIDGE controls do nothing).
* `COVERAGE_LIMITED` — **UNSTABLE / NO** (D0 +0.0325, D1 −0.0142).
* `LOCAL_COMPOSITION_SIGNAL` — **YES** (`LOCAL-S` ≫ `EARLY-S` on both splits,
  +0.1375 / +0.0898).
* `LABEL_EFFICIENCY_SIGNAL` — **YES** (+0.0605 at 25 %, +0.0690 at 50 %,
  CI-separated, REAL > NULL > FREE).
* `TASK_CONDITIONED_DISCOVERY_SIGNAL` — **UNKNOWN** (branch not executed).
* `UNRESOLVED_OR_NO_ADVANCE` — **PARTIAL** for absolute performance; see the
  stop recommendation in §0.10.

---

## 11. Cost, runs and failures

* **42 formal GPU runs** (30 D0, 8 D1, 4 full-Train), **5 907 epochs total**,
  **0.9328 A100·h** (`analysis/budget.json`; target ≤12, hard cap 14). Wall
  clock from kickoff to the one-shot Valid evaluation ≈ **1 h 50 min**.
  Timing was measured per arm from the 0.3–0.4 s/epoch steady-state rate on the
  fast GPU and 1.2–1.5 s/epoch on the contended GPU0; the first `rr` job
  (`srsr-a-gpu0`) shows the cold-start plus contention, no estimator was
  changed after the fact.
* CPU: Fit-only preparation 65.6 s (D0), 121.3 s (D1), 126.1 s (TR) locally and
  the same three jobs on the compute host; P0 support/perm audits 1–8 s each;
  the ALL-LINEAR solve 4 m 37 s (CPU, isolated); kernels 4 min; traces and
  interventions < 1 min each.
* All `rr` runs: `srsr-prep-D0/D1/TR`, `srsr-a-gpu0/1`, `srsr-b-gpu1`,
  `srsr-c1-gpu0`, `srsr-c2-gpu1`, `srsr-c2perm-gpu1`, `srsr-c3-k32-gpu0`,
  `srsr-b4-hybrid-gpu1`, `srsr-d-le-gpu1`, `srsr-d-le50-gpu1`,
  `srsr-d1-gpu1`, `srsr-d1all-gpu0`, `srsr-permbuild`,
  `srsr-final-gpu1`, `srsr-final2-gpu1`, `srsr-final3-gpu0`; all exit 0.

**Failures and repairs (all logged, no scientific definition changed):**

1. `PERM-V` first failed because `data/D0/perm_x.npz` existed only on the
   analysis host; fixed by generating it on the compute host
   (`srsr-permbuild`) and re-running the arm successfully.
2. Two `rr run` submissions were refused as `dirty_local` because analysis JSON
   was regenerated between commits; fixed by committing the analysis artefacts
   before launching (no run was started with uncommitted code).
3. One commit (`adc52222`) accidentally tracked run checkpoints and batch
   ledgers; a follow-up commit removed them from tracking and added a
   round-level `.gitignore` (history is not rewritten; the artefacts remain in
   Git history but not in the tree).
4. `rr deploy` initially refused to merge because the compute copy carried the
   previous round's untracked NLRE result files; every file was verified
   byte-identical to the committed local copy, moved aside on the compute copy
   only, and the deploy then succeeded.
5. Early trace/intervention code double-applied `log1p` (it read already
   transformed cache values); the trace replay check caught it
   (`replay_pass=false`), the code was fixed to read raw counts, and every
   trace now passes exactly. Analysis-only; no trained model changed.
6. The first evidence-matrix run compared `CORE` to `ALL` inside the same mode
   and reported a zero gain; the comparison function was corrected to compare
   across modes, and all coverage numbers were re-derived.

**Deviation from the protocol as frozen:** `ALL-OPEN`, stage D2, D3, the
R2 residual fusion and the seed-1 replication were not executed; each
conditional is documented above with its trigger status. `K32` was run on both
CORE and ALL. `HYBRID` was run in ALL mode only (the D0/CORE residual gate was
not met; the ALL REAL arm met the ≥0.015 gate against the CORE free baseline).

---

## 12. Honest limitations

1. Single seed, two splits of the same official Train pool, small Dev (504).
   Molecule bootstrap CIs at this size are ±0.04–0.07 wide for the main
   contrasts; the D0 REAL−NULL CI includes 0.
2. Dev-based checkpoint selection is used for every model; it is fair across
   arms but inflates absolute Dev numbers relative to a fixed-epoch reading.
3. The best model's advantage over the null is not replicated on D1, so the
   structural-specificity claim rests on one split (and on the final
   full-Train Valid reading, which was not used for selection but is *not* a
   blind test in this track).
4. ALL-SEEN linear solve is **not converged** (LSMR iteration limit); 0.9950 is
   a lower bound, not a linear ceiling. The CORE solve is converged.
5. The HYBRID/ALL pair has 1.92 M parameters and required a residual penalty;
   its failure says nothing about residual freedom under a different schedule.
6. The ALL-OPEN and R2-fusion diagnostics are missing, so "unseen structure at
   encoding time" and "dictionary residual on top of R2" remain UNKNOWN.
7. Official Valid has been read many times in this track; the 0.6850 number is
   development evidence under repeated-use conditions.
8. Kernels are a reference, not a tuned competitor (fixed λ grid, one RBF
   bandwidth rule, no feature selection).

---

## 13. Where the evidence points (next scientific route)

1. **The fixed-role-count route should stop being expanded.** K32 hurts,
   residual freedom hurts, free weights over ALL-SEEN hurt, and the
   frequency-truncation question is answered on the representation side
   (0.8206 → ≥0.9950) while the downstream Dev/Valid benefit is not stable.
2. **The one reproducible asset is the shared structural prior under label
   scarcity** (+0.06 RMSE at 25–50 % labels, twice CI-separated, REAL > NULL >
   FREE). The next experiment is a multi-seed, two-split label-budget study
   with the dictionary held fixed, not another architecture search.
3. **Local nonlinear composition is real and cheap** (+0.14 / +0.09); it should
   be treated as a fixed component of any future explicit-structure model, not
   a variable.
4. **The remaining open bottleneck is supervision, not representation**: with
   full coverage the local linear map already explains 99.5 % of the Teacher
   response, yet the task model's Dev error stays at 0.59–0.62 and Valid at
   0.69. Q6 (response-alignment supervision) and Q7 (task-conditioned residual
   discovery) are the two UNKNOWN questions worth a controlled follow-up; both
   require a verifiable Fit-only matched-pair / residual catalogue that this
   round did not have.

---

## 14. Artifact index

* `PROTOCOL.md`, `configs/experiment.yaml`, `.gitignore`
* `code/` (13 modules), `tests/` (9 CPU tests)
* `analysis/`: `checks_D0.json`, `p0_support_{D0,D1}.json`, `p0_perm_D0.json`,
  `p0_kernels_D0.json`, `all_linear.json`, `main_table.{json,csv,md}`,
  `comparisons_D0_D1.json`, `support_stratification.json`,
  `role_consistency_D0_CORE.json`, `trace_*.json`, `intervention_*.json`,
  `evidence_matrix.json`, `final_queue_lock.json`,
  `final_official_valid.json`, `valid_predictions_*.npz`,
  `valid_encoding.json`, `budget.json`, `figures.json`
* `results/{D0,D1,TR}/{CORE,ALL}/<arm>_s0*/`: `run.json`, `trajectory.json`,
  `curve.csv`, `checkpoint_{best,final}.pt`, `{best,final}_predictions.npz`
  (git-ignored; pulled from the compute host)
* `figures/`: `training_curves_D0_CORE.png`, `arm_comparison_D0.png`,
  `support_strata_D0.png`, `coverage_core_vs_all.png`,
  `label_efficiency_D0.png`, `structure_contribution_trace.png`,
  `evidence_matrix.png`

**Reproduce:**

```bash
cd tracks/structural-sufficiency/structural_role_sharing_route_8h_v0/code
uv run --project /home/calendar/code/research python rs_prepare.py --split D0
uv run --project /home/calendar/code/research python rs_checks.py --split D0
uv run --project /home/calendar/code/research python rs_p0.py --task all --splits D0
uv run --project /home/calendar/code/research python rs_analyze.py --task all --splits D0,D1
uv run --project /home/calendar/code/research python rs_evidence.py
uv run --project /home/calendar/code/research python rs_figures.py
uv run --project /home/calendar/code/research python rs_alllinear.py
# training runs go through rr only (see §11 for the exact experiment names)
```

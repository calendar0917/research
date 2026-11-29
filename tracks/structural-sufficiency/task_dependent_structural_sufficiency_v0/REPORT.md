# REPORT — Task-Dependent Structural Sufficiency v0

Round ID: `task-dependent-structural-sufficiency-v0` · seed 0 · dataset: ogbg-mollipo only.
Protocol and frozen configuration: `PROTOCOL.md`, `configs/frozen.json`.
Machine-readable results: `analysis/`.

## 0. Executive summary

The round isolates **supervision resolution** on one dataset, one frozen split and one frozen
1527-column structural vocabulary. Three model families (ADD, MLP, GINE) were trained on
three targets derived from the same D_fit labels: **CONT** (original logD), **Q4** (four
D_fit interval means) and **Q2** (two D_fit interval means). Nine formal trajectories, seed 0,
240 epochs each, no architecture or hyper-parameter search.

The main observations are:

1. **Frozen models are good at coarse ranking and weak at local resolution.** On D_check
   the frozen CHECK models have q50 AUC 0.86–0.90 and Spearman 0.72–0.80, but direction
   accuracy on same-Q4 pairs is only 0.59–0.62 and on pairs with |ΔlogD| ≤ 0.25 it is
   0.52–0.55. ADD is below MLP on quantitative error (RMSE 0.807 vs 0.743) and on global
   ordering, but the two are close at the coarsest threshold. GINE is better than MLP mainly
   on quantitative error and moderate/large property differences, not on the smallest
   differences.
2. **The ADD–MLP skill gap grows with supervision resolution.** D_check skill gap
   MLP−ADD: Q2 +0.057, Q4 +0.059, CONT +0.092; official Valid: Q2 +0.049, Q4 +0.116,
   CONT +0.120. The CONT−Q2 interaction is +0.034 (95% cluster CI −0.017…+0.089) on
   D_check and +0.071 (+0.010…+0.138) on Valid. The direction is consistent; the primary
   split CI crosses zero.
3. **The GINE–MLP skill gap also grows point-wise with resolution, but is not statistically
   established.** D_check: Q2 +0.021, Q4 +0.060, CONT +0.076; Valid: Q2 +0.017, Q4 +0.046,
   CONT +0.061. The Q2 gap CI crosses zero on both splits, and the CONT−Q2 interaction CI
   crosses zero. Q4 already unlocks most of the graph advantage on D_check.
4. **Supervision resolution changes the learned ordering information, especially for the
   more expressive families.** Within each family, Q2 < Q4 < CONT for q50 AUC, macro AUC,
   Spearman, same-Q4 direction accuracy and raw-logD RMSE, with one small exception for ADD
   on Valid where Q4 ≈ CONT. GINE CONT reaches q50 AUC 0.927 / Spearman 0.857 on D_check;
   GINE Q2 only 0.867 / 0.734. Q2 is not random, but it discards fine ordering.
5. **The models mostly know the direction of moderate/large changes and fail on amplitude
   and local differences.** On D_check count-neighbour pairs, ADD's amplitude ratio is
   0.66 and MLP's 0.84; on all pairs, direction accuracy rises from 0.54 at |Δ|≤0.25 to
   0.96 at |Δ|>2. The six structural cases show correct directions but strongly compressed
   magnitudes for large changes, and count-identical collisions where ADD/MLP cannot
   represent any difference at all.
6. **A capacity/optimisation explanation remains open.** ADD underfits every target
   (D_fit native MSE 0.281 CONT vs MLP 0.084 and GINE 0.051) and compresses prediction
   amplitude. The precision-dependent compute gap is therefore consistent with, but not
   uniquely attributable to, a limit of independent additive structural computation.

Labels assigned (not mutually exclusive): **A** (precision-dependent computation,
directional/moderate), **B** (precision-dependent graph advantage, point-direction only,
not statistically established), **C** (ranking sufficient / quantification weak),
**D** (supervision resolution effect), **F** (calibration/generalisation unresolved),
**G** (inconclusive single seed). **E** is not selected as the main label because the
direction is consistent, but E describes the Q4 and graph-gap uncertainty.

## 1. Execution, budget and deviations

The planned remote hosts were unreachable when the round started:

* `rr doctor res` and `rr doctor res-2` both failed at SSH;
* the jump host `pve-old.yulinsec.cn` did not resolve;
* direct `121.48.165.123:6003` timed out.

No remote job was launched and **0 A100·h** was used. All nine arms were trained on the local
CPU host (16 cores, `torch 2.5.1+cu124`, CUDA unavailable, `torch.set_num_threads(8)`).
This is one internal execution regime for all new arms. Formal training wall clock was
**31.1 min** (sum of the nine arm wall clocks). A deterministic second pass repeated the same
nine recipes solely to persist final-epoch weights (`<arm>_final.pt`), because the first pass
saved best-epoch weights plus both best/final predictions. For A-Q2 and G-Q2 the best
checkpoint hashes, prediction files and full curves were bit-identical after the repeat;
every arm reproduced its best epoch and metrics. The second pass added 25.7 min, so
cumulative training was 56.8 min and the round wall clock was about 1 h 51 min at final
verification, below the 3 h hard limit. The estimated CPU usage is about 7.6 core-hours at
8 threads (reported in `analysis/provenance.json`); it is not the A100-h budget.

A 2-epoch throughput smoke was run before the formal matrix (ADD ≈0.1–0.4 s/epoch, MLP
≈0.03 s/epoch, GINE ≈1.8 s/epoch). All arms completed 240 epochs. G-Q4 was slower
(13.9 min vs ~7.4 min for G-CONT/G-Q2) because of host load, not a different recipe.

The historical GPU checkpoints are used only as frozen references. On official Valid the
CONT replication is close to the historical CHECK numbers (ADD 0.8609 vs 0.8615; MLP 0.7504
vs 0.7490), while D_check MLP differs (0.7176 vs 0.7427) because the selected checkpoint
differs; therefore no conclusion below compares new D_check numbers directly to the
historical D_check numbers. All controlled comparisons are within this round.

## 2. Phase 0 — asset verification

`analysis/verification.json`: **64/64 pre-training gates pass**, then delivery gates are
appended after analysis.

Verified: 4200 graphs; 9 atom and 3 bond fields; raw OGB logD identity; official
3360/420/420 and D_fit 2659 / D_check 701 disjoint union; CHECK vocabulary 411 COARSE +
1116 FULL and 1529 design columns; every vocabulary column supported on D_fit; exact
integer count recovery (max error 7.1e-15); the CHECK NORM design is identical to the USK
design used by the frozen checkpoints (max difference 0.0); frozen CHECK ADD/MLP predictions
are reproduced from their checkpoints (max difference < 7e-7); frozen metrics in the brief
are reproduced exactly.

One correction: `structural_knowledge_validity_representation_v1/analysis/main_metrics_lipo.csv`
repeats the HIV parameter counts (37459 for ADD, 549505 for MLP) on Lipo rows. Recounted
from the actual state dicts:

| model | trainable parameters | state tensors (incl. buffers) |
|---|---:|---:|
| CHECK ADD-NORM | 13,762 | 15,291 (`active` buffer) |
| CHECK MLP-NORM | 212,481 | 212,481 |
| MAIN ADD-NORM | 14,707 | 16,341 |
| MAIN MLP-NORM | 225,921 | 225,921 |
| L-GINE | 315,009 | 317,584 |

The historical L-GINE used 200 epochs; this round uses 240 for every family so the three
supervision targets share one recipe. No historical GINE number is used as a matched
baseline.

## 3. Phase A — what the frozen models already show

### 3.1 Frozen thresholds and support

D_fit raw labels only: q25 = 1.435, q50 = 2.38, q75 = 3.1 (numpy linear interpolation).
Q2 is `y ≤ 2.38` / `y > 2.38`; Q4 uses the three cut points. Five D_fit labels lie exactly
at q50 and 43 exactly at q75; they stay in the lower interval. No row-ID splitting.

| split | n | Q2 low/high | Q4 bins |
|---|---:|---|---|
| D_fit | 2659 | 1331 / 1328 | 665 / 666 / 669 / 659 |
| D_check | 701 | 391 / 310 | 205 / 186 / 171 / 139 |
| official Valid | 420 | 204 / 216 | 102 / 102 / 105 / 111 |

D_fit interval means: Q2 1.22780 / 3.15982; Q4 0.51914 / 1.93539 / 2.75221 / 3.57361.

### 3.2 Frozen multi-scale metrics

Primary held-out columns: CHECK on D_check, MAIN on official Valid. (MAIN D_check is
in-sample and is shown only in the CSV with `IN_SAMPLE_FIT`.)

| scope / split | model | RMSE | MAE | q50 AUC | macro AUC | Spearman |
|---|---|---:|---:|---:|---:|---:|
| CHECK / D_check | ADD-NORM | 0.8069 | 0.6234 | 0.869 | 0.878 | 0.749 |
| CHECK / D_check | MLP-NORM | 0.7427 | 0.5430 | 0.902 | 0.902 | 0.797 |
| CHECK / D_check | XGB-NORM | 0.8313 | 0.6482 | 0.859 | 0.858 | 0.716 |
| MAIN / Valid | ADD-NORM | 0.8470 | 0.6598 | 0.868 | 0.851 | 0.709 |
| MAIN / Valid | MLP-NORM | 0.7156 | 0.5431 | 0.917 | 0.898 | 0.796 |
| MAIN / Valid | L-GINE | 0.6449 | 0.4981 | 0.931 | 0.917 | 0.831 |

The coarse AUC is high for every model. The quantitative and global-ordering gaps are
larger than the coarse-AUC gaps: CHECK ADD−MLP RMSE 0.064, Spearman 0.048, q50 AUC 0.033;
MAIN ADD−MLP RMSE 0.131, Spearman 0.087, q50 AUC 0.049; MAIN MLP−GINE RMSE 0.071,
Spearman 0.035, q50 AUC 0.014.

`analysis/frozen_prediction_resolution.csv` has all thresholds, Q4-bin bias/RMSE/residual
variance, prediction and label standard deviations. `analysis/figures/tdss_fig1_frozen_resolution.png`
is the coarse-to-fine curve.

### 3.3 Pair resolution

Direction accuracy by true |ΔlogD| (D_check for CHECK; Valid for MAIN):

| group | n (D_check) | ADD | MLP | XGB | n (Valid) | ADD | MLP | GINE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| (0, 0.25] | 28,026 | 0.536 | 0.552 | 0.537 | 10,206 | 0.520 | 0.537 | 0.543 |
| (0.25, 0.5] | 28,363 | 0.610 | 0.642 | 0.603 | 10,140 | 0.605 | 0.633 | 0.649 |
| (0.5, 1] | 51,457 | 0.705 | 0.755 | 0.690 | 18,466 | 0.689 | 0.738 | 0.759 |
| (1, 2] | 76,119 | 0.843 | 0.882 | 0.816 | 26,700 | 0.830 | 0.884 | 0.908 |
| >2 | 60,463 | 0.956 | 0.959 | 0.942 | 22,072 | 0.934 | 0.968 | 0.985 |
| cross-Q2 | 121,210 | 0.869 | 0.902 | 0.859 | 44,064 | 0.868 | 0.917 | 0.931 |
| same-Q2, different Q4 | 61,899 | 0.783 | 0.806 | 0.741 | 22,059 | 0.709 | 0.758 | 0.790 |
| same Q4 | 62,241 | 0.590 | 0.617 | 0.590 | 21,867 | 0.597 | 0.611 | 0.624 |

The ADD–MLP gap is largest in the 0.5–1 and 1–2 bands (0.039–0.054) and shrinks to
0.016 at |Δ|≤0.25. The GINE–MLP gap is largest in the 0.5–1 and 1–2 bands (0.021–0.024)
and is 0.006 at |Δ|≤0.25. The smallest differences are near chance for all models.
`analysis/frozen_prediction_pair_resolution.csv` includes 1000-draw paired scaffold-cluster
CIs, amplitude ratios and pair/molecule support; `tdss_fig3_pair_resolution.png` plots the
controlled-arm version.

### 3.4 Local structural pairs

`analysis/local_resolution.json` contains the fixed SKR-v1 MMP pools and the deterministic
count-neighbour sets (same atom count, different molecule, L2 over the 1527 NORM coordinates,
ascending distance then hash, no reuse).

* CHECK held-out: 337 count-neighbour pairs (674 molecules) and 365 MMP pairs (274 molecules).
* MAIN Valid held-out: 198 count-neighbour pairs (396 molecules) but only 10 MMP pairs;
  the latter is `LOCAL_RESOLUTION_SUPPORT_LIMITED`.
* Count-neighbour small-|Δ| subset (|Δ|≤0.25): ADD direction 0.418, MLP 0.468, XGB 0.563
  (79 pairs); the corresponding MMP subset: ADD 0.558, MLP 0.553, XGB 0.504 (113 pairs).
  On Valid small count-neighbour pairs: ADD 0.521, MLP 0.562, GINE 0.542 (24 pairs).
* There is no consistent ADD-specific local disadvantage. Support is small and the NN
  small subset is the one place ADD is below chance; this is reported as descriptive.

Cases 1–2 in `analysis/structural_cases.md` are count **collisions** (distance 0 or
numerical 0.003; zero count difference). ADD/MLP produce exactly the same prediction for
both molecules, while GINE produces a small but non-zero difference. This is the
representation limit measured by SRSR-v0, not an optimisation failure.

## 4. Phase B/C — supervised resolution intervention

### 4.1 Formal matrix

All nine arms completed 240 epochs, batch 128, AdamW lr 1e-3, wd 1e-4, clip 5, dropout 0.1,
seed 0, D_fit only. The only intentional within-family change is the target. ADD used the
frozen SKR-v1 additive factory, MLP the frozen 1529→128→128→1 factory, GINE the USK factory
(9 atom / 3 bond embeddings, 5 layers, hidden 128, mean pool). Checkpoint selection was
minimum official-Valid RMSE on each arm's own native target; ties earlier. D_check/Test never
selected.

| arm | best epoch | params | first-pass wall (min) | D_check native RMSE | D_check raw RMSE | Valid native RMSE |
|---|---:|---:|---:|---:|---:|---:|
| A-Q2 | 26 | 13,762 | 0.5 | 0.8135 | 0.9346 | 0.7834 |
| A-Q4 | 47 | 13,762 | 0.9 | 0.8106 | 0.8322 | 0.8470 |
| A-CONT | 40 | 13,762 | 0.6 | 0.8079 | 0.8079 | 0.8609 |
| M-Q2 | 18 | 212,481 | 0.2 | 0.7799 | 0.9076 | 0.7537 |
| M-Q4 | 39 | 212,481 | 0.2 | 0.7619 | 0.7957 | 0.7542 |
| M-CONT | 19 | 212,481 | 0.2 | 0.7176 | 0.7176 | 0.7504 |
| G-Q2 | 46 | 315,009 | 7.3 | 0.7670 | 0.8634 | 0.7429 |
| G-Q4 | 103 | 315,009 | 13.9 | 0.7089 | 0.7305 | 0.7143 |
| G-CONT | 158 | 315,009 | 7.4 | 0.6332 | 0.6332 | 0.6874 |

Best-vs-final: final checkpoints differ from best in several arms (e.g. A-CONT 0.834 vs
0.808; G-Q2 0.813 vs 0.767; M-Q4 final 0.743 vs best 0.762). No conclusion below depends on
the difference; both are in `main_metrics.csv`.

### 4.2 Skill and gaps

Skill is `1 − MSE_r(model)/MSE_r(D_fit target mean)` on the same molecules. Different
targets have different variances and Bayes risks; skill is a within-target relative scale,
not a common difficulty scale. Raw MSE and constant baselines are in
`analysis/precision_interactions.json`.

| split | target | ADD skill | MLP skill | GINE skill | gap MLP−ADD [95% CI] | gap GINE−MLP [95% CI] |
|---|---:|---:|---:|---:|---|---|
| D_check | Q2 | 0.291 | 0.348 | 0.369 | +0.057 [+0.006,+0.108] | +0.021 [−0.043,+0.092] |
| D_check | Q4 | 0.491 | 0.550 | 0.611 | +0.059 [+0.020,+0.099] | +0.060 [+0.023,+0.112] |
| D_check | CONT | 0.565 | 0.657 | 0.733 | +0.092 [+0.060,+0.136] | +0.076 [+0.046,+0.118] |
| Valid | Q2 | 0.342 | 0.391 | 0.409 | +0.049 [−0.014,+0.114] | +0.017 [−0.071,+0.104] |
| Valid | Q4 | 0.439 | 0.555 | 0.601 | +0.116 [+0.061,+0.179] | +0.046 [−0.015,+0.108] |
| Valid | CONT | 0.500 | 0.620 | 0.681 | +0.120 [+0.073,+0.169] | +0.061 [−0.003,+0.120] |

Interactions (`Gap(CONT) − Gap(Q2)`):

| split | compute | graph |
|---|---:|---:|
| D_check | +0.034 [−0.017,+0.089] | +0.055 [−0.008,+0.120] |
| Valid | +0.071 [+0.010,+0.138] | +0.044 [−0.060,+0.146] |

Q4 interactions: compute CONT−Q4 +0.032 (D_check) / +0.004 (Valid); graph +0.016 / +0.015.
Q4 is intermediate but not a clean second point: on D_check the Q4 compute gap is close to
Q2, while on Valid it is close to CONT.

### 4.3 Target-independent common metrics

Every arm evaluated on the original logD labels, same D_check molecules:

| arm | q50 AUC | macro AUC | Spearman | same-Q4 direction | raw RMSE |
|---|---:|---:|---:|---:|---:|
| A-Q2 | 0.831 | 0.839 | 0.669 | 0.556 | 0.9346 |
| A-Q4 | 0.866 | 0.875 | 0.741 | 0.579 | 0.8322 |
| A-CONT | 0.869 | 0.878 | 0.751 | 0.591 | 0.8079 |
| M-Q2 | 0.853 | 0.854 | 0.697 | 0.562 | 0.9076 |
| M-Q4 | 0.891 | 0.890 | 0.770 | 0.590 | 0.7957 |
| M-CONT | 0.910 | 0.908 | 0.811 | 0.621 | 0.7176 |
| G-Q2 | 0.867 | 0.871 | 0.733 | 0.578 | 0.8634 |
| G-Q4 | 0.902 | 0.911 | 0.815 | 0.604 | 0.7305 |
| G-CONT | 0.927 | 0.927 | 0.857 | 0.648 | 0.6332 |

The pattern is monotone Q2 < Q4 < CONT for MLP and GINE on every displayed metric. ADD
improves from Q2 to Q4, but on Valid its Q4 and CONT values are nearly equal (q50 AUC 0.870
vs 0.863; Spearman 0.707 vs 0.699; same-Q4 0.586 vs 0.589); ADD saturates at Q4 on Valid.
The same table for Valid is in `analysis/common_metrics.csv`.

Common-metric gaps between families also grow with resolution, independently of target units:
MLP−ADD q50 AUC 0.022 (Q2), 0.025 (Q4), 0.040 (CONT) on D_check; GINE−MLP same-Q4 direction
0.016, 0.014, 0.027. GINE−MLP raw RMSE gap is 0.044, 0.065, 0.084. The graph gap is already
positive at Q2 in these target-independent metrics, unlike the near-zero Q2 native-skill gap.

### 4.4 Diagnostics and the capacity confound

| arm | D_fit native MSE | D_check native MSE | check−fit | check pred std |
|---|---:|---:|---:|---:|
| A-Q2 | 0.358 | 0.662 | 0.304 | 0.621 |
| A-Q4 | 0.316 | 0.657 | 0.342 | 0.859 |
| A-CONT | 0.281 | 0.653 | 0.372 | 0.939 |
| M-Q2 | 0.093 | 0.608 | 0.516 | 0.732 |
| M-Q4 | 0.051 | 0.581 | 0.530 | 0.967 |
| M-CONT | 0.084 | 0.515 | 0.431 | 1.059 |
| G-Q2 | 0.275 | 0.588 | 0.313 | 0.804 |
| G-Q4 | 0.110 | 0.503 | 0.392 | 1.039 |
| G-CONT | 0.051 | 0.401 | 0.350 | 1.138 |

ADD has a much worse D_fit fit than MLP/GINE on every target and a smaller check−fit gap;
it is underfitting rather than overfitting. MLP has the largest check−fit gap. Prediction
standard deviation is compressed for ADD (0.62–0.94) relative to the raw label standard
deviation 1.21. Therefore the compute gap can be described as “MLP can fit and generalise
more of the continuous target”, but not as a pure structural-interaction effect. Capacity,
initialisation/optimisation and regularisation are not matched and are not identifiable
from this matrix.

## 5. Phase D — six structural cases

Selection was frozen from structure and labels only before new errors were inspected
(`analysis/case_selection.json`). Six D_check cases:

| # | rule | true ΔlogD | count L1 change | ADD CONT Δ | MLP CONT Δ | GINE CONT Δ |
|---:|---|---:|---:|---:|---:|---:|
| 1 | count neighbour, small | −0.05 | 0 (collision) | 0.000 | 0.000 | +0.033 |
| 2 | count neighbour, small | +0.18 | 0 (collision) | 0.000 | 0.000 | +0.022 |
| 3 | count neighbour, large | −2.45 | 22 | −2.387 | −1.617 | −0.401 |
| 4 | count neighbour, large | +3.39 | 40 | +0.337 | +0.533 | +0.722 |
| 5 | MMP, Cl vs F | +0.77 | 14 | +0.252 | +0.307 | +0.305 |
| 6 | MMP, F vs NO2 | +0.36 | 21 | −0.056 | −0.223 | +0.467 |

The two small-|Δ| count neighbours are count collisions: the 1527-column count vector is
identical, so ADD and MLP cannot represent a difference; GINE sees the raw graph but still
produces only a small difference. In the large-change cases all families often get the
direction right but compress the magnitude; case 3 is an exception where ADD is closest to
the true change. The MMP cases all get the direction right and under-predict the amplitude.
The ADD-CONT per-structure contribution decomposition closes to ≤2.1e-7 in original logD
units for all six cases (`analysis/structural_cases.md`). Contributions are arithmetic, not
chemical causal effects.

## 6. Answers to the nine required questions

### Q1. Frozen models: coarse vs global vs local vs quantitative

**Observation.** All frozen models have high coarse discrimination (q50 AUC 0.86–0.93)
and moderate-to-high global ordering (Spearman 0.70–0.83). Local ordering is much weaker:
same-Q4 direction 0.59–0.62 and |Δ|≤0.25 direction 0.52–0.55. Quantitative errors differ
more between models (RMSE 0.63–0.86).

**Interpretation.** The learned structural knowledge is sufficient for separating broad
lipophilicity regimes and for ranking obviously different molecules, but not for fine
within-regime ordering or exact magnitudes. “Good AUC” does not imply fine structural
resolution.

**Competing explanation.** Pair-level direction accuracy is bounded by measurement noise
and by the absence of repeated assays; small |Δ| pairs may not be chemically resolvable.
No noise floor is assumed here.

**Decision.** Treat coarse discrimination, global ordering and local quantification as
separate evaluation axes in every future structural-knowledge claim.

### Q2. Where is the ADD–MLP gap?

**Observation.** On frozen CHECK, ADD−MLP is 0.064 RMSE, 0.048 Spearman, 0.033 q50 AUC.
The pair gap is largest at |Δ| 0.5–1 (0.050) and 1–2 (0.039), smaller at |Δ|≤0.25 (0.016).
On new D_check arms the skill gap is 0.057 (Q2), 0.059 (Q4), 0.092 (CONT), and the raw-RMSE
gap is 0.027, 0.036, 0.090.

**Interpretation.** The ADD limitation is primarily quantitative/global and mid-resolution,
not only the coarsest class boundary. At the smallest differences the gap shrinks because
both models are close to chance.

**Competing explanation.** ADD has 13.8k trainable parameters vs 212k for MLP, worse D_fit
fit in every target, and compressed output amplitude. The gap is not identified as a pure
“independent structural functions cannot represent interactions” effect.

**Decision.** Do not attribute the gap to structure interactions without a capacity- and
optimisation-matched additive control.

### Q3. Where is the MLP–GINE gap?

**Observation.** On frozen MAIN Valid, GINE−MLP is 0.071 RMSE, 0.014 q50 AUC, 0.035
Spearman. Pair direction gains are 0.006 at |Δ|≤0.25, 0.021 at 0.5–1, 0.024 at 1–2 and
0.017 at >2. In the new matrix GINE−MLP skill gap is 0.021 (Q2), 0.060 (Q4), 0.076 (CONT)
on D_check; Q2 is not distinguishable from zero.

**Interpretation.** The graph advantage is concentrated in quantitative error and
moderate/large property differences, not in the finest local resolution. It appears once
the target carries four levels or continuous values, not with the two-level target.

**Competing explanation.** GINE has 315k parameters, a different inductive bias and a much
lower D_fit error; the gain is not evidence that count vectors lose a specific piece of
information. Count collisions (cases 1–2) show a representation limit, but the overall
GINE advantage is broader than collisions.

**Decision.** Keep GINE as a representation/inductive-bias reference, not as a causal
decomposition of “information lost by counts”.

### Q4. Does Q2/Q4/CONT change relative advantage?

**Observation.** The MLP−ADD skill gap increases from Q2 to CONT on both splits
(+0.057→+0.092 D_check; +0.049→+0.120 Valid). The GINE−MLP gap increases point-wise
(+0.021→+0.076; +0.017→+0.061), but the Q2 CI includes zero and the interaction CI crosses
zero. Q4 is intermediate for the graph gap; for the compute gap it is near Q2 on D_check
and near CONT on Valid.

**Interpretation.** The relative value of a more expressive predictor is larger when the
supervision target preserves fine numerical information. Q2 supervision compresses the
differences between families; CONT exposes them.

**Competing explanation.** Q2 and CONT have different target variance and Bayes risk; a
smaller skill gap at Q2 can arise because both models approach the coarser target's ceiling.
Target-independent common metrics also show a growing MLP−ADD and GINE−MLP gap, which makes
a pure scale artefact less likely, but does not remove the different-Bayes-risk caveat.

**Decision.** Retain A (directional) and D; do not claim a universal monotone law from one
dataset and one seed.

### Q5. Does continuous supervision improve within-interval resolution?

**Observation.** Within each family, same-Q4 direction accuracy rises from Q2 to CONT:
ADD 0.556→0.591, MLP 0.562→0.621, GINE 0.578→0.648 on D_check. q50 AUC, macro AUC,
Spearman and raw RMSE improve in the same direction for MLP/GINE; ADD improves from Q2 to
Q4 but is nearly flat from Q4 to CONT on Valid. Q2 arms are not random: their q50 AUC is
0.83–0.87 and their cross-Q2 direction accuracy is 0.83–0.88.

**Interpretation.** Continuous supervision carries ordering information that a two-level
target does not directly supervise; MLP and GINE exploit it, ADD much less. Q4 recovers
much of the gain, so the largest loss is between Q2 and Q4, not between Q4 and CONT.

**Competing explanation.** Part of the gain is simply more informative labels; whether the
model uses the information or fits the target scale is not fully separable. ADD's flat
Q4→CONT behaviour is consistent with its underfitting.

**Decision.** For fine-resolution structural claims, use continuous or at least four-level
supervision; do not use a binary threshold as a proxy for fine knowledge.

### Q6. Do structural-count models have extra difficulty on small true differences?

**Observation.** On D_check count-neighbour pairs with |Δ|≤0.25 (79 pairs), direction
accuracy is ADD 0.418, MLP 0.468, XGB 0.563; on MMP small pairs (113 pairs) it is
0.558/0.553/0.504. On Valid small count-neighbour pairs (24 pairs): ADD 0.521, MLP 0.562,
GINE 0.542. The two small-|Δ| cases are count collisions where ADD/MLP have exactly zero
difference.

**Interpretation.** Small differences are hard for every model; the count representation
has a hard limit when the counts collide. There is no consistent, adequately powered
evidence that ADD is specifically worse than MLP on all small chemical changes.

**Competing explanation.** Support is small (24–113 pairs), pair selection is not a
probability sample, and small ΔlogD may be assay noise. The below-chance ADD value on one
subset can be sampling noise.

**Decision.** Mark local small-Δ claims `LOW_SUPPORT` / descriptive. Use collisions as a
representation diagnostic, not as a general chemical-resolution estimate.

### Q7. Can scale, capacity, regularisation or optimisation explain the gaps?

**Observation.** Yes, partly. ADD has 13.8k parameters, a D_fit native MSE of 0.281 (CONT)
vs 0.084 (MLP) and 0.051 (GINE), and prediction std 0.94 vs label std 1.21. Its check−fit
gap is smaller than MLP's. MLP has the largest check−fit gap. The additive model also has
hand-set knots and contribution dropout. Capacity and optimisation are not matched.

**Interpretation.** The data are consistent with two non-exclusive stories: (i) additive
independent computation cannot represent the required joint structure; (ii) a small,
underfitted additive model with compressed amplitude is simply weaker. This round cannot
separate them.

**Competing explanation.** A larger additive model or longer/better optimisation might close
part of the gap; conversely, a capacity-matched MLP might not preserve its advantage. Both
are untested by design.

**Decision.** Label F. The next experiment must include a capacity/optimisation-matched
additive control before any structural-mechanism claim.

### Q8. How much does this support the HIV/regression hypothesis?

**Observation.** Within Lipo, changing only supervision resolution changes the relative
advantage of ADD, MLP and GINE. The ADD disadvantage and the GINE advantage are smallest
for the two-level target and largest for continuous logD.

**Interpretation.** This supports a **task-resolution-dependent structural sufficiency**
hypothesis: a coarse binary activity task and a continuous physicochemical regression task
can require different structural precision. It is consistent with the HIV-vs-Lipo
motivation, but Lipo Q2 is not HIV: the labels, assay, class balance, molecule set and
evaluation metric differ.

**Competing explanation.** The effect may be dataset-specific, target-variance-driven, or a
capacity artefact. One seed and one dataset cannot establish a cross-task law.

**Decision.** Do not extrapolate to HIV biology. The defensible statement is: “within Lipo,
supervision resolution changes which model family is relatively better”, not “HIV needs
coarser structure knowledge than Lipo”.

### Q9. What should be studied next?

**Observation.** The largest unresolved issue is F: ADD underfits and compresses amplitude,
so the precision-dependent compute gap is confounded with capacity/optimisation. The second
confirmed need is local amplitude: all models get moderate/large directions right but
under-predict magnitudes and fail on small differences.

**Decision.** Main next direction: a **capacity- and optimisation-controlled additive vs MLP
test at Q2 vs CONT**, with a fixed additive basis enlarged until D_fit fit parity is reached,
and with amplitude calibration reported separately from ordering. Alternative: a
**resolution-matched HIV replication** of the Q2/Q4/CONT manipulation, only if new HIV
training is authorised; it would test transfer of the resolution effect rather than assume
it. No new complex architecture is proposed.

## 7. Labels and confidence

| label | status | basis |
|---|---|---|
| **A. PRECISION_DEPENDENT_COMPUTATION** | supported, moderate | MLP−ADD skill gap Q2<Q4<CONT on both splits; CONT−Q2 +0.034 (D_check, CI crosses 0) and +0.071 (Valid, CI excludes 0); target-independent gaps agree |
| **B. PRECISION_DEPENDENT_GRAPH_ADVANTAGE** | point-direction only, not established | GINE−MLP gap Q2<Q4<CONT point-wise; Q2 CI includes 0; CONT−Q2 CI crosses 0; Q4 already large on D_check |
| **C. RANKING_SUFFICIENT_QUANTIFICATION_WEAK** | supported | high AUC/Spearman vs same-Q4 0.56–0.65, small-Δ 0.52–0.55, amplitude ratios 0.66–0.84, case compression |
| **D. SUPERVISION_RESOLUTION_EFFECT** | supported, family-dependent | Q2<Q4<CONT for AUC/Spearman/same-Q4/raw RMSE in MLP/GINE; ADD saturates at Q4 on Valid |
| **E. NO_CLEAR_PRECISION_DEPENDENCE** | not selected as main | direction is consistent; but Q4 split-inconsistency and graph CI overlap mean a null cannot be rejected |
| **F. CALIBRATION_OR_GENERALISATION_UNRESOLVED** | co-supported | ADD underfits every target; capacity/optimisation unmatched; amplitude compressed |
| **G. INCONCLUSIVE_SINGLE_SEED** | co-supported | one seed; bootstrap is evaluation-set only; primary D_check interaction CI crosses zero |

## 8. Limitations

* Remote GPU execution was unavailable; all new arms are local-CPU. Within-round comparisons
  are internally consistent, but new CPU and historical GPU numbers are different regimes.
* One seed. The 1000-draw bootstrap is evaluation-set uncertainty, not training randomness.
* D_check was inspected in earlier rounds; it is an internal check, not a pristine blind
  test. Official Valid was used for checkpoint selection; it is same-direction support, not
  independent confirmation.
* Q2/Q4 are squared-loss scalar targets, not calibrated classifiers. Q2/Q4 native RMSE and
  skill are not comparable in absolute difficulty to CONT.
* Capacity, parameter count, initialisation scale, regularisation and optimisation are not
  matched across families. F remains open.
* Count-neighbour pairs are a representation neighbourhood, not a chemical one. The small-Δ
  subsets have low support (24–113 pairs); the Valid MMP pool has 10 pairs.
* Cases 1–2 are count collisions; they are informative about representation limits but not
  about the models' ability to resolve a count-visible difference.
* Official Test was evaluated only as a terminal report; it was not used for selection,
  thresholds or case choice.

## 9. Reproduction

```bash
cd tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0
uv run python code/phase0_verify.py
uv run python code/phaseA_frozen.py
for arm in A-Q2 A-CONT M-Q2 M-CONT G-Q2 G-CONT A-Q4 M-Q4 G-Q4; do
  OMP_NUM_THREADS=8 uv run python code/phaseB_train.py --arm "$arm" --epochs 240 --threads 8
done
uv run python code/phaseC_eval.py
# RDKit drawing needs the host X libraries; without them the case SMILES/cores still render.
LD_LIBRARY_PATH=<nix libX11/libXext/libSM/libICE/libxcb/libXau/libXrender paths> \
  uv run python code/phaseD_cases.py
uv run python code/make_figures.py
uv run python code/final_verify.py
```

Training commit: `b6364f6c93c3c8af04a0a18c94822ed1283652bd`. The exact artifact hashes are in
`analysis/provenance.json`. `analysis/verification.json` records both the 64 Phase-0 gates
and the delivery gates.

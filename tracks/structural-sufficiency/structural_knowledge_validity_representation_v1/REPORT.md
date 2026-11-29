# Structural Knowledge Validity & Representation v1 — Report

Round ID: `structural-knowledge-validity-representation-v1` · seed 0 · predecessor
`understandable_structural_knowledge_v0` @ `e0e993e6` · code commit at training
`66bb0f9d` · all Test numbers are `EXPOSED_DEVELOPMENT_TEST`.

## 0. Bottom line

The round corrects the previous evaluation and endpoint errors, then asks a narrower
question: once normalisation, endpoint identity and pair support are fixed, is the limit of
readable structural knowledge really the additive readout or the normalised representation?

**The biggest change in understanding is negative and structural.** The 2×2 does not
identify a representation/readout winner on held-out local change. NORM is ahead on global
performance (HIV AUC 0.819 vs 0.797 Valid, 0.799 vs 0.765 Test; Lipo RMSE 0.761 vs 0.789
Test), though only the Test intervals exclude zero; RAW does not improve held-out pair
direction (HIV 0.524 vs 0.577; Lipo 0.856 vs 0.873), and RAW is *less* stable across folds
(cross-fold value-std ratio 1.14 HIV / 1.05 Lipo). The MLP readout beats the additive readout strongly **in-sample** (HIV +6.7 pp, Lipo
+8.1 pp on D_check with MAIN models), but that advantage vanishes or reverses on genuinely
held-out molecules (HIV −3.4 pp, Lipo +1.7 pp). The honest route is **E —
representation-or-data limit unresolved**, with **B — readout-limitation signal** as a
secondary, in-sample-only observation.

**What is readable.** Structure functions are real and stable: HIV col 1900 (the exact
molecule-set identity of historical col 2811) has a monotone contribution from −0.24 at
count 1 to −0.83 at count 2+, and HIV col 3718 (identity of historical col 2230) goes to
−0.95 at count 2+. But every D_check molecule supporting either structure is inactive
(y=0): these are inactivity/background markers, not positive activity rules. Lipo columns
95/208 show a monotone negative association with logD (mean 2.14/2.19 → 1.28/1.35 →
0.87/0.92), but they co-occur at r=0.72 and are size-correlated, so the association is not
a single-structure rule. No repeated transformation reaches the frozen held-out support
target. There is at least one readable Lipo association; there is no validated positive HIV
rule.

**Prior conclusions that no longer hold.** (i) Normalisation is not the main reason the
structure ranking looked informative; removing the norm term changes held-out direction by
only 1–7 pp. (ii) The historical HIV columns are not “supported actions” in the positive
sense; they are stable inactivity markers. (iii) The previous family-failure ranking is not
stable (mean absolute rank change ≈94 positions after the true-count correction) and should
not be used as a priority list.

**Next priority.** Stop searching for a representation/readout winner on this endpoint.
Build a powered, size-stratified, molecule-disjoint local-change evaluation first; only
then retest additive vs joint readout. Details and the fallback are in `NEXT_DIRECTION.md`.

## 1. What this round corrected

`PREVIOUS_ROUND_ERRATA.md` records E1–E7. The corrections actually applied here:

* **Evaluation identity (E1).** Every pair row carries `IN_SAMPLE_FIT`, `INTERNAL_CHECK`,
  `HELD_OUT_MOLECULE(D_CHECK_INSPECTED)`, `VALID_SELECTED`, or `EXPOSED_DEVELOPMENT_TEST`.
  D_fit-only models supply the genuine held-out-molecule comparison; D_check is
  `INTERNAL_CHECK` because it was inspected in the previous round.
* **True COUNT-ALL / SIZE-ONLY (E2).** A real `SIZE-ONLY` arm uses only
  `[log1p(n_atoms), log1p(n_bonds)]`; it is not COUNT-ALL.
* **No rerun of the GINE intervention (E3).** The old REALPAIR/NULLPAIR result remains
  `NOT_TESTED` for the additive readout; this round does not reuse it.
* **Integer counts (E4).** Every changed-structure and family statement is computed from
  exact integer counts; norm-only changes are a separate quantity.
* **Complete endpoint records (E5).** Each MMP endpoint stores
  `(graph_id, fragment_key, fragment_heavy, core_key, attachment_atom, cut_bond,
  fragment_attachment_atom, reconstructed)`, is reconstructed from core+fragment, and is
  swapped as a unit. HIV: 240,435 cuts, **0** bad reconstructions. Lipo: 25,496 cuts,
  **782** bad reconstructions excluded.
* **Family invariance is not identification (E6).** Family totals are reported as algebraic
  quantities, not as causal single-structure effects.
* **No D_check selection (E7).** CHECK models use D_fit only; official Valid selects
  checkpoints; D_check never selects.

Two implementation bugs found during the round were fixed and are disclosed in §12: Lipo
predictions had been stored in standardised target units, and the decomposition closure
needed vectorisation plus a transpose.

## 2. Data, pools and verification

| item | HIV | Lipo |
|---|---:|---:|
| molecules (official) | 41,127 (33,901/4,113/4,113) | 4,200 (3,360/420/420) |
| D_fit / D_check | 25,534 / 7,367 | 2,659 / 701 |
| MMP cuts | 240,435 | 25,496 |
| bad reconstructions | 0 | 782 (excluded) |
| Train pairs / discordant | 21,622 / 1,093 | 3,261 / 1,695 at \|Δy\|≥0.5 |
| D_fit pairs / discordant | 14,719 / 795 | 2,523 / 1,306 at \|Δy\|≥0.5 |
| D_check pairs / discordant | 4,412 / 149 | 365 / 173 at \|Δy\|≥0.5 |
| Valid / Test pairs | 151 / 172 | 10 / 31 |

Pools are built independently: cuts filtered first, then a per-core cap of 64 by fixed
unordered graph-ID hash, then one row per unordered graph pair keeping the largest common
core. Orientation is total `(fragment_heavy, fragment_key, graph_id)`. Full rules and file
hashes are in `analysis/mmp_hiv.json`, `analysis/mmp_lipo.json`, and
`configs/frozen.json`.

**Verification: 71/71 Phase-0 gates pass** (`analysis/verification.json`): official IDs,
labels, SMILES and splits; atom/bond counts; vocabulary and FULL→COARSE map; exact integer
recovery; `X_norm*sqrt(N)=count`; `X_raw*sqrt(N_ref)=count`; identical nonzero pattern;
parent containment; frozen ADD-NN reproduction (AUC 0.819096916 exactly); D_fit/D_check/fold
partitions. The frozen SFL checkpoint is reproduced, not retrained.

## 3. Global 2×2

Official Valid/Test, MAIN models (official Train, Train vocabulary):

| dataset | arm | Valid | Test |
|---|---|---:|---:|
| HIV (AUC ↑) | ADD-NORM | **0.8191** | **0.7992** |
| HIV | ADD-RAW | 0.7973 | 0.7646 |
| HIV | MLP-NORM | 0.8189 | 0.7844 |
| HIV | MLP-RAW | 0.7996 | 0.7708 |
| HIV | SIZE-ONLY | 0.6877 | 0.7084 |
| Lipo (RMSE ↓) | ADD-NORM | 0.8470 | 0.7611 |
| Lipo | ADD-RAW | 0.8524 | 0.7894 |
| Lipo | MLP-NORM | **0.7156** | 0.6702 |
| Lipo | MLP-RAW | 0.7307 | **0.6675** |
| Lipo | SIZE-ONLY | 1.1705 | 1.0737 |

Paired bootstrap contrasts (95% CI; for RMSE a positive difference is worse):

* HIV `ADD-RAW − ADD-NORM`: −0.022 [−0.045, +0.0003] Valid; −0.035 [−0.057, −0.014] Test.
* HIV `MLP-NORM − ADD-NORM`: −0.0002 [−0.028, +0.029] Valid; −0.015 [−0.034, +0.004] Test.
* Lipo `ADD-RAW − ADD-NORM`: +0.005 [−0.032, +0.037] Valid; +0.028 [+0.003, +0.053] Test.
* Lipo `MLP-NORM − ADD-NORM`: −0.131 [−0.182, −0.084] Valid; −0.091 [−0.133, −0.051] Test.

So NORM is the retained representation; RAW has no global advantage. The MLP’s large Lipo
advantage is real on the official split, but it comes with much lower Train RMSE (0.108 vs
0.533 for ADD), i.e. it is fitting the seen molecules much more tightly. On HIV the additive
and joint readouts are statistically indistinguishable at the selected checkpoints.

D_check, using D_fit-only CHECK models (held-out molecules, but D_check was previously
inspected):

| dataset | ADD-NORM | ADD-RAW | MLP-NORM | MLP-RAW | SIZE-ONLY | XGB-NORM |
|---|---:|---:|---:|---:|---:|---:|
| HIV AUC ↑ | 0.7471 | 0.7208 | **0.7837** | 0.7307 | 0.6273 | 0.7816 |
| Lipo RMSE ↓ | 0.8069 | 0.8642 | **0.7427** | 0.7445 | 1.1841 | 0.8313 |

Reference models are frozen and were not tuned here. On HIV official Valid, H-GINE 0.8421
and LCRC-A 0.8365 are above the explicit arms; on Test, XGB-ALL 0.8174 is strongest. On Lipo
Test, L-GINE 0.6876 is better than the MLP 0.6702, so the “MLP wins Lipo” statement is
relative to the additive/COUNT family, not to the best frozen reference.

## 4. Held-out local change

Direction accuracy on corrected MMP pairs; ties score 0.5; HIV uses all discordant pairs,
Lipo uses `|Δy| ≥ 0.5`.

| scope / pool | dataset | ADD-NORM | ADD-RAW | MLP-NORM | MLP-RAW | SIZE-ONLY | XGB |
|---|---|---:|---:|---:|---:|---:|---:|
| CHECK / D_check (held out) | HIV | **0.577** | 0.524 | 0.544 | 0.503 | 0.503 | 0.574 |
| CHECK / D_check (held out) | Lipo | 0.873 | 0.856 | 0.890 | **0.902** | 0.572 | 0.786 |
| MAIN / D_check (in-sample) | HIV | 0.604 | 0.624 | 0.671 | **0.705** | 0.490 | 0.899 |
| MAIN / D_check (in-sample) | Lipo | 0.919 | 0.902 | **1.000** | **1.000** | 0.503 | 0.942 |

Key contrasts:

* HIV held-out `ADD-RAW − ADD-NORM`: −0.054 [−0.114, +0.008]; `MLP-NORM − ADD-NORM`:
  −0.034 [−0.113, +0.049].
* Lipo held-out `ADD-RAW − ADD-NORM`: −0.017 [−0.051, +0.006]; `MLP-NORM − ADD-NORM`:
  +0.017 [−0.020, +0.064]; `MLP-RAW − ADD-RAW`: +0.046 [+0.005, +0.101].
* HIV in-sample `MLP-NORM − ADD-NORM`: +0.067 [−0.007, +0.142]; Lipo +0.081
  [+0.047, +0.120].

The in-sample/held-out split is the central result. The joint readout can fit the seen
edits better, especially on Lipo; it does not carry that advantage to molecules neither arm
saw. HIV held-out additive direction is barely above chance and its CI includes 0.47; after
molecule-disjoint selection only 40 HIV pairs remain and ADD-NORM drops to 0.450 while
MLP-NORM is 0.550. The pair-connected-component bootstrap gives 30 HIV clusters; this is
`INSUFFICIENT_SUPPORT` for a readout ranking, not a confirmed negative.

Size strata (CHECK / D_check, held out):

| dataset | model | same N | \|ΔN\|=1 | \|ΔN\|≥2 |
|---|---|---:|---:|---:|
| HIV direction | ADD-NORM | 0.500 | 0.542 | 0.696 |
| HIV direction | MLP-NORM | 0.500 | 0.508 | 0.630 |
| HIV direction | SIZE-ONLY | 0.500 | 0.525 | 0.478 |
| Lipo diff-MAE | ADD-NORM | 0.395 | 0.458 | 0.589 |
| Lipo diff-MAE | MLP-NORM | 0.390 | 0.449 | 0.546 |
| Lipo direction | SIZE-ONLY | 0.029 | 0.644 | 0.544 |

Cross-size pairs are easier for the explicit models on HIV, but SIZE-ONLY does not explain
them (0.478 at |ΔN|≥2). On Lipo, SIZE-ONLY has essentially no within-size signal (0.029) but
gets 0.64/0.54 across sizes; explicit structure still improves the MAE within every stratum.

## 5. Normalisation mechanism

The exact per-pair decomposition is
`Δz = Δsize + Σ_s Δ_count_s + Σ_s Δ_norm_s`, with the prescribed half-sum split. Closure is
≤1.3×10⁻⁶ on all reported runs (`analysis/normalisation_diagnostics.json`).

| run | mean \|Δcount\| | mean \|Δnorm\| | mean norm-only structures | direction original | direction without norm |
|---|---:|---:|---:|---:|---:|
| HIV CHECK / D_check | 1.366 | 0.226 | 62.5 | 0.577 | 0.537 |
| HIV MAIN / D_check | 1.340 | 0.216 | 63.3 | 0.604 | 0.638 |
| Lipo CHECK / D_check | 1.019 | 0.201 | 64.3 | 0.873 | 0.861 |
| Lipo MAIN / D_check | 1.055 | 0.208 | 65.7 | 0.919 | 0.919 |

The frozen arithmetic removal corrects 9 and breaks 15 HIV held-out pairs; in-sample it
corrects 12 and breaks 7. Lipo has 0 corrected / 2 broken held-out, and 0/0 in-sample. The
norm term is a real part of the computation, but it is not what makes or breaks the local
direction. This is route **C — normalisation interpretation only**, not a hidden causal
driver.

## 6. Function stability in physical-count coordinates

Three D_fit scaffold folds, ADD-NORM vs ADD-RAW matched; fixed horizons (HIV 7 epochs, Lipo
120), no selection on the held-out fold or D_check. Vocabulary is
`D_FIT_VOCAB_TRANSDUCTIVE_FOLD_DIAGNOSTIC`.

| dataset | primary structures | NORM xfold std | RAW xfold std | ratio RAW/NORM | NORM wins | RAW wins |
|---|---:|---:|---:|---:|---:|---:|
| HIV | 2,564 | 0.277 | 0.321 | 1.136 | 1,472 | 1,092 |
| Lipo | 575 | 0.326 | 0.340 | 1.047 | 304 | 271 |

RAW does **not** improve cross-fold function stability. The median global direction agreement
is 1.0 for both arms (the functions are mostly monotone), so direction agreement alone is not
a useful discriminator; the value-std ratio is. D_check contribution std is essentially
identical between arms (ratio 0.999 HIV / 1.001 Lipo), which says the instability is a
function of the fit, not of the representation scale. Route **F — stability not bottleneck**.

## 7. Repeated transformations

Four transformations per dataset were discovered on D_fit under the frozen criteria (≥20
pairs, ≥5 cores, ≥10 molecule-disjoint), then evaluated on D_check/Valid/Test. No
transformation reaches the frozen 10-direction held-out support; all are
`TRANSFORMATION_SUPPORT_INSUFFICIENT`.

| dataset | transformation | D_check pairs | discordant directions | ADD-NORM | MLP-NORM | XGB | SIZE-ONLY |
|---|---|---:|---:|---:|---:|---:|---:|
| HIV | `[1*]Cl>>[1*]OC` | 130 | 7 | 0.571 | 0.714 | 1.000 | 0.429 |
| HIV | `[1*]C>>[1*]Cl` | 93 | 5 | 0.800 | 0.800 | 0.800 | 0.000 |
| HIV | `[1*]O>>[1*]OC` | 79 | 0 | — | — | — | — |
| HIV | `[1*]C>>[1*]c1ccccc1` | 12 | 0 | — | — | — | — |
| Lipo | `[1*]C>>[1*]CC` | 7 | 2 | 0.500 | 1.000 | 1.000 | 1.000 |
| Lipo | `[1*]Cl>>[1*]F` | 6 | 4 | 1.000 | 1.000 | 1.000 | 0.000 |
| Lipo | `[1*]C>>[1*]F` | 3 | 0 | — | — | — | — |
| Lipo | `[1*]C>>[1*]OC` | 3 | 2 | 0.500 | 1.000 | 0.500 | 0.500 |

The point estimates are illustrative, not confirmatory. `Cl>>OC` is the only HIV
transformation with more than five evaluable directions, and its explicit-model accuracies
(0.57–0.71) are below XGB-ALL (1.00) on 7 pairs; that is a case-file observation, not a
validated rule. The all-pairs Lipo transformations are dominated by same-size pairs and have
too few discordant directions to separate chemistry from size.

## 8. Real cases

`analysis/knowledge_cases.md` contains 8 HIV and 4 Lipo cases selected deterministically by
category and hash, never by Test. Categories: `NORM_wrong_RAW_right`,
`NORM_right_RAW_wrong`, `both_ADD_fail_MLP_succeeds`, `all_models_fail`, `same_size_pair`,
`different_size_pair`, plus deterministic fills. Each case records the corrected endpoint
records, SMILES, common core, replacement fragments, attachment atom/cut bond, all seven
model signs, the exact additive decomposition, top changed structures, competing
explanations and a reading.

Representative held-out examples:

* **HIV pair 1904**, A `COc1ccc(N2C(=O)C3c4[nH]c5ccccc5c4C4CCC(C(C)(C)C)CC4C3C2=O)cc1`
  (y=1) vs B `CCC(C)(C)C1CCC2c3c([nH]c4ccccc34)C3C(=O)N(c4ccc(OC)cc4)C(=O)C3C2C1`
  (y=0), replacement `C` vs `CC`; ADD-NORM −4.806/−4.786 (wrong), ADD-RAW −5.320/−5.389
  (right), MLP-RAW right, XGB-NORM right. The decomposition is size +0.070, count −0.171,
  norm +0.121.
* **HIV pair 3909**, `Br` vs `OC`; ADD-NORM right, ADD-RAW wrong, MLP-NORM/RAW right,
  XGB wrong. Top count change is a size-4 structure at count 2→0.
* **Lipo pair 288**, amide vs sulfone; ADD-NORM wrong, ADD-RAW right, MLP wrong, XGB wrong.
  This is the cleanest “NORM-wrong/RAW-right” Lipo case.
* **Lipo pair 9**, `NCC=C` vs `N(CC)CC`; all four explicit arms are wrong or mixed, MLP
  right; size-only also right, so the case does not isolate readout.
* **HIV pair 3607**, ethyl vs propyl; all four explicit arms wrong, XGB-NORM right. A
  counterexample to “the explicit models can read every alkyl edit”.
* **HIV pair 171**, same-size `p-Tol` vs `m-Cl-phenyl`; ADD wrong, MLP right, size-only tie.
  A same-size counterexample where the joint readout helps.

No case is presented as causal; the case file is a diagnostic gallery, not a claim that the
selected pair is representative of its category.

## 9. What knowledge is actually readable

### 9.1 Historical columns are real, stable, and inactive

The MAIN and CHECK vocabularies serialise canonical keys differently, so direct key lookup
of historical columns 2811/2230 into the CHECK vocabulary found **no hits**. Identity was
tested label-blind by exact binary support over all 7,367 D_check molecules:

* MAIN col **2811** = CHECK col **1900** exactly (150 D_check molecules; no other exact
  hit). It is a size-4 motif, D_fit support 414 molecules / 247 scaffolds, cross-fold value
  std 0.061, contribution −0.238 at count 1 and −0.831 at count 2+. **Every supporting
  D_check molecule has y=0.**
* MAIN col **2230** = CHECK cols **3717** and **3718** (identical 25-molecule support; 3717
  is the size-2 parent of 3718). The size-3 col 3718 has D_fit support 139/74 and
  contribution −0.948 at count 2+. **Every supporting D_check molecule has y=0.**

This is the strongest single correction in the knowledge section: the two “strong supported
actions” from USK-v0 are not positive activity rules. They are stable, readable
inactivity/background markers. Their negative contribution is consistent with inactivity,
but the data cannot distinguish “the structure causes inactivity” from “the structure is
common in the inactive scaffold class”.

### 9.2 New D_fit candidates

The deterministic candidate rule was: primary support, ≤50% D_fit presence, ≥20 real D_fit
pair changes, rank by actual D_fit contribution RMS, take the best of two distinct COARSE
families. This yields HIV cols **3087** (size-4) and **1174** (size-3), and Lipo cols **95**
(size-4) and **208** (size-3). They are strong functions (HIV RMS 0.797/0.590; Lipo
0.357/0.323) and cross-fold stable (HIV value-std 0.160/0.136; Lipo 0.098/0.072), but:

* HIV 3087: only 29 supporting D_check molecules (1 at count 1, 28 at count 2+), **all
  y=0**; co-occurs with col 3086 at r=0.97.
* HIV 1174: 39 supporting D_check molecules at count 2+, **all y=0**; co-occurs with col
  1172 at r=1.00.
* Lipo 95: 73 supporting D_check molecules; mean logD 2.14 → 1.28 → 0.87; co-occurs with
  col 615 at r=0.74 and col 208 at r=0.72.
* Lipo 208: 117 supporting D_check molecules; mean logD 2.19 → 1.35 → 0.92; co-occurs with
  col 615 at r=0.82 and col 95 at r=0.72.

The HIV “new” candidates are not new chemistry; they are further inactive-background
functions. The Lipo candidates give the only positive knowledge statement of the round: a
monotone negative association with logD, stable across folds and visible on held-out
molecules. It is not a single-structure rule because of co-occurrence and size confounding.

### 9.3 Corrected family table

Recomputing family failure from true integer counts changes the ordering materially: mean
absolute rank change is **93.8** positions (max 216), and the corrected top families are
col 553 (0.750, n=24), 36/188 (0.679, n=28), 35/186/543/546 (0.654, n=26). The previous
ordering was not a stable priority list. HIV CHECK-vocabulary pairs are also heavily
out-of-vocabulary: mean 20.9 OOV structural keys per D_check pair (median 18), 131.8 per
MAIN/check pair. OOV mass is part of why a single additive vocabulary cannot be read as a
complete explanation.

## 10. HIV vs Lipo

HIV is a classification endpoint with a weak, noisy local-change signal; Lipo is a
regression endpoint with a much stronger, smoother local-change signal. The same 2×2 gives
different answers:

* On HIV, additive NORM is the best explicit global arm (AUC 0.819) and is statistically
  tied with MLP-NORM; held-out pair direction is near chance (0.577, CI includes 0.47) and
  the molecule-disjoint subset is 0.45. HIV is the `INSUFFICIENT_SUPPORT` / unresolved case.
* On Lipo, MLP-NORM is much better globally (RMSE 0.716 vs 0.847) and slightly better on
  held-out pairs (0.890 vs 0.873, n.s.), while ADD-NORM is already strong (0.873). Lipo is
  the “readout capacity helps, but not proven as the held-out bottleneck” case.
* Normalisation behaves similarly on both: NORM wins the global Test comparison and does
  not improve held-out pair direction. Stability is not improved by RAW on either.
* The readable knowledge is asymmetric: Lipo gives a monotone negative logD association;
  HIV gives stable inactivity/background functions and no positive rule.

Lipo’s historical scaffold overlap (Train∩Valid 9, Train∩Test 3) is reported, not repaired;
it is a caveat on the absolute Lipo numbers, not on the within-round 2×2 contrast.

## 11. Route decision

The route labels used in `analysis/knowledge_ledger.json` are defined there. The overall
decision is:

**E — `REPRESENTATION_OR_DATA_LIMIT_UNRESOLVED`**, with secondary **B —
`READOUT_LIMITATION_SIGNAL`**, and constraints **C — normalisation interpretation only**,
**F — stability not bottleneck**, **G — knowledge only partly readable**.

Why not B alone: the MLP advantage is in-sample and disappears/reverses held out; the
held-out CIs are too wide (HIV 149 pairs/30 components; 40 after molecule-disjoint
selection; Lipo 173 directions). Why not C alone: normalisation is a real term but removing
it changes direction by only 1–7 pp. Why not F: stability is similar or worse for RAW, so it
does not explain the residual failure. Why not G alone: there is one readable Lipo
association; the failure is not total unreadability.

The 12-question ledger answers each question with a route, evidence, confidence and
falsifier. Q1/Q11 = A/D (representation/size effects); Q2/Q4/Q10 = C (normalisation
interpretation); Q3/Q5 = B/E (readout signal vs unresolved); Q6 = F; Q7/Q9 = G; Q8/Q11 = D;
Q12 = E.

## 12. Deviations, bugs and limitations

**Disclosed implementation bug — Lipo prediction units.** The first training code saved
`pred_best` in standardised target units for Lipo. `skr_common.train_arm` now multiplies by
the Fit target std and adds the mean before saving; the already-pulled Lipo prediction files
were converted retroactively. XGB-NORM was already in original logD units and was not
converted. All Lipo metrics in this report are original-unit RMSE/MAE; a delivery check
asserts the prediction means are in the logD range.

**Disclosed implementation bug — decomposition closure.** The first per-pair decomposition
densified the full structure matrix per pair (timeout) and passed size terms in the wrong
orientation. It now caches the CSR matrix and uses `sz.T`; closure is ≤1.3×10⁻⁶.

**Cross-vocabulary key alignment.** The protocol asked for alignment “by canonical key”.
The MAIN and CHECK keys use different serialisations, so direct key lookup found zero hits.
Identity was instead established by exact binary support over 7,367 D_check molecules, which
is label-free and stronger than a string match for these two columns. This is documented in
`analysis/knowledge_candidates.json` under `historical_alignment`; no identity is assumed
for any other column.

**Conditional RAW-RMS not run.** The protocol allowed one `ADD-RAW-RMS` only if HIV
ADD-RAW showed a material gain (≈0.01 AUC / ≈3 pp direction). It did not: HIV ADD-RAW lost
0.022 Valid AUC and 0.035 Test AUC, and held-out pair direction was 0.524 vs 0.577 for
NORM. No scaling/N_ref/exponent scan was run.

**Other limitations.** Single seed; fixed short horizons; D_check was inspected in the
previous round and is `INTERNAL_CHECK`, not pristine; Test is exposed and development-only;
the per-core cap of 64 limits pair diversity; HIV pair support is small and OOV-heavy; Lipo
official split has historical scaffold overlap; no new GNN or dataset; no causal claim for
any structure. The two Lipo candidates’ co-occurrence means the negative association cannot
be assigned to a single column.

## 13. Compute and wall clock

* Remote A100: **0.226 A100·h** total (HIV 8m59s × 1 GPU + Lipo 4m36s × 1 GPU, run
  concurrently on `res-gpu0`/`res-gpu1`); no other GPU runs.
* Wall clock: **≈1.6 h** from round start (~07:35) to delivery (≈09:12); 1.3 h after the
  first commit at 07:52. This includes local pair construction, CPU references, analysis and
  figures. Well under the 4 h hard limit.
* Local CPU only for MMP extraction, XGB/linear references and analysis; no local OOM. The
  two remote jobs exited 0 and ran on `torch 2.5.1+cu124`, driver 550.163.01, A100-SXM4-40GB.
* Exact run records and per-file hashes: `analysis/compute.json`, `analysis/provenance.json`.

## 14. Deliverables

* `PROTOCOL.md`, `PREVIOUS_ROUND_ERRATA.md`, `configs/frozen.json`
* `analysis/verification.json` (71/71), `analysis/delivery_verification.json`
* `analysis/main_metrics.csv`, `analysis/pair_metrics.csv`,
  `analysis/size_group_metrics.csv`, `analysis/representation_contrasts.json`
* `analysis/normalisation_diagnostics.json`, `analysis/function_stability.csv`,
  `analysis/transformations.json`, `analysis/real_structural_change.json`
* `analysis/knowledge_candidates.json`, `analysis/knowledge_cases.md`
* `analysis/knowledge_ledger.json`, `analysis/provenance.json`, `analysis/compute.json`
* `analysis/figures/fig1_global_2x2.png` … `fig5_decomposition_intervention.png`
* `runs/` checkpoints, predictions and curves (git-ignored; hashes in provenance)
* `NEXT_DIRECTION.md`

All numbers above are generated from the committed code and the frozen artefacts; the
figures are regenerated by `code/make_figures.py`, and the ledger by
`code/make_ledger.py`.

# SKAG-Scout-v0 — REPORT

Round `structural_knowledge_accumulation_scout_v0` · track `structural-sufficiency`
· reference commit `764fab27` · seed 0. Lipo uses the 3780 allowed rows; MolHIV
uses the 37014 Official Train ∪ Valid rows. Official Test was never read,
predicted, evaluated, or used for any vocabulary, scaler or statistic.

Single seed. Every number is a development number on repeatedly used splits.
Nothing here is a confirmation.

---

## 0. Headline

| Question | Answer | Label |
|---|---|---|
| Q1 Does the truncated (TAIL) vocabulary add value once the corrector is fitted on the same base-model distribution it is applied to? | **No TAIL-specific value.** Matching removes the previous TAIL>CORE advantage: TAIL and CORE are now indistinguishable and both give only a small generic check gain that does not transfer to Valid. | `DISTRIBUTION_MISMATCH_NOT_SUFFICIENT` |
| Q2 Does lifting the FULL-vocabulary truncation on MolHIV have learning value? | **No.** H-ALL is −0.0058 Valid AUC relative to H-FROZEN (CI [−0.036, +0.024]); the only positive epoch is the isolated epoch-1 point (+0.0052). AP is +0.0143 but also unstable. | `NO_INCREMENTAL_LIBRARY_SIGNAL` |
| Q3 Which support/coverage facts should enter the long run? | The frozen vocabulary retains 81.7 % of Train and 75.2 % of Valid FULL occurrence mass. 4.7 % of Valid occurrences are **truly unseen** in Train (10,266 types); the rest of the "outside vocabulary" mass is Train-visible but was truncated. A supported expansion (16,516 types) is *worse* than both H-FROZEN and H-ALL. | No expansion signal |

Overall: **`NO_INCREMENTAL_LIBRARY_SIGNAL`**. Do **not** start a 7–8 h residual /
vocabulary scan in this direction. See `LONG_RUN_HANDOFF.md`.

---

## 1. Route A — distribution-matched per-model correction

### 1.1 Design executed

For fold model `f_i` (trained on the other two folds), the corrector is fitted on
fold `i` alone, with target `r_i = y − f_i`; three correctors are fitted
separately, applied to their own model, and the three corrected predictions are
averaged. Fixed df = 100, kernel centring and trace normalisation on the
correction fold only, size scaler refitted on the correction fold only.
Structural intensity 0.5 is the pre-declared main result; 1.0 is sensitivity.
A-BASE reproduces the SPKF ensemble exactly (0.6682837338705778 /
0.7281216422256928, bit-identical to `p_ensemble`).

### 1.2 Results (RMSE check / Valid; 701 / 420 rows)

| arm | check | Valid | correction RMS (check/Valid) | net SSE gain check |
|---|---:|---:|---:|---:|
| A-BASE | 0.668284 | 0.728122 | 0 / 0 | 0 |
| A-BIAS | 0.669639 | 0.728531 | 0.015 / 0.015 | −1.27 |
| A-CAL | 0.681056 | 0.732566 | 0.109 / 0.105 | −12.08 |
| A-CORE@s05 | **0.662619** | **0.727700** | 0.043 / 0.044 | +5.29 |
| A-TAIL@s05 | 0.663955 | 0.728383 | 0.036 / 0.034 | +4.04 |
| A-JOINT@s05 | 0.662540 | 0.727785 | 0.037 / 0.035 | +5.36 |
| A-CORE@s10 | 0.658566 | 0.729508 | 0.086 / 0.087 | +9.04 |
| A-TAIL@s10 | 0.660448 | 0.729697 | 0.073 / 0.064 | +7.30 |
| A-JOINT@s10 | 0.657758 | 0.728638 | 0.075 / 0.068 | +9.78 |

Previous pooled corrector for comparison (same base, same splits):
CAL+TAIL 0.660569 / 0.744744, CAL+JOINT 0.655400 / 0.745214. The Valid
degradation of the pooled arms (−0.017 … −0.018) disappears once the corrector is
matched to its base model; the per-model arms are Valid-neutral. So the
distribution mismatch **was** real and did explain the Valid damage — but fixing
it does not produce a structural gain.

Paired scaffold bootstrap (1000 draws, gain = RMSE baseline − candidate):

| contrast | split | gain | 95 % CI | p(gain>0) |
|---|---|---:|---|---:|
| TAIL@s05 vs BASE | check | +0.0043 | [+0.0021, +0.0065] | 1.00 |
| TAIL@s05 vs BASE | Valid | −0.0003 | [−0.0032, +0.0026] | 0.43 |
| TAIL@s05 vs BIAS | check | +0.0057 | [+0.0036, +0.0077] | 1.00 |
| TAIL@s05 vs CORE@s05 | check | **−0.0013** | [−0.0036, +0.0011] | 0.12 |
| TAIL@s05 vs CORE@s05 | Valid | −0.0007 | [−0.0044, +0.0028] | 0.35 |
| JOINT@s05 vs BASE | check | +0.0057 | [+0.0035, +0.0080] | 1.00 |
| JOINT@s05 vs BASE | Valid | +0.0003 | [−0.0030, +0.0035] | 0.58 |
| JOINT@s05 vs CORE@s05 | check | +0.0001 | [−0.0015, +0.0018] | 0.51 |
| CORE@s05 vs BIAS | check | +0.0070 | [+0.0042, +0.0100] | 1.00 |
| CAL vs BASE | check | −0.0128 | [−0.0208, −0.0038] | 0.00 |

At the pre-declared main intensity, every structural arm is better than BASE on
check by 0.004–0.006, but **none is better than BASE on Valid** and **TAIL is not
better than CORE** (point estimate is slightly worse). At intensity 1.0 the check
gain roughly doubles and the Valid loss grows (TAIL 0.7297, JOINT 0.7286): a
bias-variance trade, not structural information.

### 1.3 Per-fold direction consistency

| fold | base check / Valid | TAIL@s05 check / Valid | JOINT@s05 check / Valid |
|---|---:|---:|---:|
| 0 | 0.7446 / 0.7910 | 0.7359 / 0.7814 | 0.7301 / 0.7821 |
| 1 | 0.7161 / 0.7987 | 0.6888 / 0.7933 | 0.6860 / 0.7903 |
| 2 | 0.7553 / 0.7756 | 0.7405 / 0.7690 | 0.7358 / 0.7620 |

TAIL improves **all three fold models on both splits** (Δcheck −0.009, −0.027,
−0.015; ΔValid −0.010, −0.005, −0.007). This is the strongest positive fact in
Route A: the correction is not one lucky fold. But the same holds for CORE
(which is on average the best arm), so the effect is generic kernel smoothing of
single-model residuals, not evidence about discarded structures. The ensemble
gain is much smaller than the per-fold gains because the three fold models'
errors are already averaged.

Correction-vs-|error| correlation: TAIL +0.035, CORE −0.083, JOINT −0.0002 —
no arm is correcting the largest residuals specifically.

### 1.4 Decision

`DISTRIBUTION_MISMATCH_NOT_SUFFICIENT`. The previous failure was not caused by
the base/corrector mismatch alone; removing it leaves a small, Valid-neutral,
structure-agnostic gain. Do not spend the long run on more residual-corrector
engineering. Fold `i` is in-sample for its own corrector, so this is not a nested
cross-validation and cannot by itself establish an out-of-sample increment.

---

## 2. Route B — legal MolHIV entry and Train-only structure registry

- Allowed rows: 37014 = 32901 Train + 4113 Valid; Test intersection empty.
- Labels: OGB raw `graph-label.csv.gz`, row-index extraction of allowed rows;
  cross-checked against `sav1_inputs.npz['y'][allowed]` (index extraction). The
  round stores only a 37014-vector; no 41127-length label vector exists in any
  round artefact.
- Rebuilt frozen counts match `design_CF` to float32 round-off (max |Δ| 1.9e-6
  coarse, 9.5e-7 FULL; zero/nonzero pattern mismatch 0) — the historical
  canonical mapping and count definition are reproduced.
- Sparse records: 3,056,860 `(molecule,type)` entries but **5,420,485 physical
  occurrences**; count values, not nnz, are the occurrence mass.
- FULL types: 71,674 total across all rows, **53,831 Train-visible** (not
  71,674). Frozen 3,652 are a strict Train-visible subset. TAIL = 50,179 types;
  CORE ∩ TAIL = ∅, CORE ∪ TAIL = Train-visible.
- H-ALL: 754 COARSE unchanged + 3,652 frozen FULL + 50,179 TAIL; 54,585 columns.
  H-SUPPORTED: 16,516 TAIL types with Train doc-freq ≥5 and scaffold-freq ≥3
  (20,922 columns). Size features: Train-only log1p(n_atoms), log1p(n_bonds)
  mean/std, clip 10. Counts: `count/sqrt(max(n_atoms,1))`.
- Local and remote asset builds are byte-identical (labels, all three caches,
  registry).

### 2.1 Coverage / support diagnostics

| FULL occurrence mass | Train | Valid |
|---|---:|---:|
| frozen 3,652 types | 81.69 % | 75.16 % |
| TAILTrain-visible types | 18.31 % | 24.84 % |
| truly unseen types | — | 4.69 % (29,351 occurrences / 10,266 types) |

| Train support group | types | Train occurrences | Valid occurrences |
|---|---:|---:|---:|
| 1–2 scaffolds | 30,242 | 85,398 | 15,479 |
| 3–5 scaffolds | 8,229 | 71,023 | 11,551 |
| 6–15 scaffolds | 6,826 | 157,626 | 27,095 |
| ≥16 scaffolds | 4,882 | 460,996 | 71,869 |

The key diagnostic is that "outside the frozen vocabulary" is **not** "unseen in
training": 95.3 % of Valid FULL occurrence mass uses Train-visible types, and
only 4.7 % is truly unseen. Any future claim about "new structures" must separate
these two quantities. Per-molecule TAIL mass (raw counts): Train mean 23.6
(median 18, 1.1 % zero), Valid mean 30.6 (median 26, 0.7 % zero).

---

## 3. Route B — MolHIV main contrast

| Arm | FULL types | Parameters | Train AUC/AP | Valid AUC/AP | Best epoch | Wall | GPU peak alloc |
|---|---:|---:|---:|---:|---:|---:|---:|
| H-FROZEN | 3,652 | 580,993 | 0.9210 / 0.5174 | **0.8416** / 0.3502 | 2 | 65.8 s | 37.7 MB |
| H-ALL | 53,831 | 7,003,905 | 0.9080 / 0.4838 | 0.8358 / **0.3645** | 1 | 82.9 s | 150.5 MB |
| H-SUPPORTED | 20,168 | 2,695,041 | 0.9024 / 0.4747 | 0.8323 / 0.3576 | 1 | 81.7 s | 70.2 MB |

Both arms trained the full pre-declared 50 epochs; the epoch curves are
complete. The models overfit very fast (Train AUC → 0.999 by epoch 50), and the
best Valid checkpoints are at epoch 1–2. Fixed-epoch Valid AUC:

| epoch | FROZEN | ALL | SUPPORTED |
|---|---:|---:|---:|
| 1 | 0.8306 | 0.8358 | 0.8323 |
| 2 | **0.8416** | 0.8303 | 0.8311 |
| 5 | 0.8240 | 0.7984 | — |
| 10 | 0.8325 | 0.7969 | 0.7954 |
| 20 | 0.8097 | 0.7966 | 0.7994 |
| 50 | 0.8076 | 0.7900 | 0.7956 |

`gain_AUC = AUC_ALL − AUC_FROZEN = −0.0058` (95 % paired scaffold bootstrap CI
[−0.0359, +0.0236], p(gain>0) = 0.63).
`gain_AP = +0.0143` (CI [−0.0175, +0.0463], p = 0.81).
H-SUPPORTED − H-FROZEN: AUC −0.0093 [−0.0411, +0.0224], AP +0.0074.
H-SUPPORTED − H-ALL: AUC −0.0035 [−0.0162, +0.0060], AP −0.0069 [−0.0151,
−0.0003].

The only positive H-ALL signal is the single epoch-1 point (+0.0052 AUC, +0.0215
AP); it reverses at epoch 2 (−0.0113 AUC) and stays negative at epochs 5, 10, 20,
50. The gate requires both a ≥0.005 gain and a learning curve that is not an
isolated epoch, so `HIV_EXPANDED_LIBRARY_PROMISING` is **not** met. Supported
expansion is not better than either reference: `SUPPORTED_EXPANSION_SIGNAL` is
**not** met.

Pre-training function preservation is verified on CPU: shared parameters are
bit-identical, every TAIL weight is exactly zero, and the maximum logit
difference on 128 molecules is 0.0. (The `pretrain_logit_sha256` recorded by the
GPU runs differs between processes because cuSPARSE reductions are not
bit-reproducible; it is not used as evidence.)

### 3.1 Is TAIL actually used?

Zeroing all TAIL inputs of the frozen H-ALL checkpoint: logit RMS change 0.665
(max |Δ| 4.04), Valid AUC 0.8358 → 0.8245 (−0.0113), AP 0.3645 → 0.3298
(−0.0347). Yes, the model relies on TAIL.

Per support group (ablate only that group):

| group | types | ΔAUC | ΔAP | contribution norm | corr(mass, abs Δlogit) |
|---|---:|---:|---:|---:|---:|
| 1–2 scaffolds | 30,242 | −0.0042 | −0.0051 | 0.059 | 0.82 |
| 3–5 scaffolds | 8,229 | +0.0013 | −0.0020 | 0.076 | 0.77 |
| 6–15 scaffolds | 6,826 | +0.0045 | −0.0035 | 0.259 | 0.76 |
| ≥16 scaffolds | 4,882 | +0.0005 | −0.0157 | 0.874 | 0.71 |

The reliance is concentrated in the high-support groups (contribution norm grows
with support), and within every group per-molecule mass correlates strongly with
the ablation effect. Ablating low-support groups slightly *improves* AUC while
hurting AP — consistent with noise-fitting rather than a clean gain. This is a
dependency diagnostic on a frozen model, not a generalisation result and not a
chemical claim.

### 3.2 Which molecules change?

Valid molecules split by label-free TAIL mass (zero / low / high, threshold =
Train median of nonzero raw TAIL count = 18):

| group | n | pos | FROZEN AUC/AP | ALL AUC/AP | mean paired BCE (ALL−FROZEN) |
|---|---:|---:|---:|---:|---:|
| zero | 28 | 0 | — | — | −0.0174 (descriptive only) |
| low | 1,324 | 21 | 0.8034 / 0.2612 | 0.7752 / 0.2372 | **+0.0219** (ALL worse) |
| high | 2,761 | 60 | 0.8553 / 0.3906 | **0.8598 / 0.4269** | **−0.0417** (ALL better) |

H-ALL helps the tail-rich molecules and hurts the tail-poor ones, roughly
cancelling on the full Valid set. This is a real adaptation pattern worth a
controlled follow-up, but with 21/60 positives in the low/high groups and one
seed it is descriptive only.

---

## 4. Resource use

3 GPU arms on `res` A100-SXM4-40GB (driver 550.163.01, torch 2.5.1+cu124),
FROZEN on gpu0 and ALL on gpu1 in parallel, SUPPORTED afterwards on gpu0.
Measured total GPU time 230.4 s = **0.064 GPU-hours** (cap 2.0). Peak GPU
allocation 150.5 MB (H-ALL). Epoch = 128 train batches of 256 plus full
Train/Valid evaluation; median epoch 1.0–1.5 s. Route A (three 3,780×3,780
kernels, 3×3 correctors) took 43 s of CPU in the final verification run (6 s on
an idle machine); the HIV asset build took 5.4 s local / 8.7 s remote. No OOM, no truncated arm.

---

## 5. Verification

49 automated checks pass (`analysis/verification.json`): allowed row ids and
label container; Test intersection empty; bundle label cross-check on allowed
rows only; registry sizes and disjointness; frozen ⊂ Train-seen;
supported-rule; cache prefix/subset identity; local vs remote asset hashes;
Route A BASE reproduction, per-fold μ, reported RMSE and bootstrap
reproducibility; HIV metric recomputation from row predictions; best-epoch =
first argmax; checkpoint/prediction hashes; checkpoint replay (<1e-5 on CPU);
pre-training function preservation; TAIL-usage record; bootstrap reproducibility;
no round file holds a 41127-length label vector; branch labels present; GPU hours
under cap.

---

## 6. Limitations

- Single seed. MolHIV best checkpoints at epoch 1–2 mean the main contrast is a
  transient; the ±0.02 bootstrap intervals are far wider than the point estimate.
- H-FROZEN/H-ALL/H-SUPPORTED change columns, parameters and support
  distribution together, so they cannot isolate the causal effect of
  low-support identities. The supported arm is a screen, not an experiment.
- Route A fold `i` is in-sample for its own corrector; only D_check/Valid are
  external. This is not nested cross-validation, and the pooled-vs-per-model
  comparison is descriptive.
- The MolHIV count MLP overfits quickly under the historical recipe; this round
  reports that fact rather than re-tuning the recipe (tuning would be a new
  method study).
- The 4.7 % truly unseen Valid mass cannot be predicted by any Train-visible
  vocabulary; this round measures it, it does not solve it.

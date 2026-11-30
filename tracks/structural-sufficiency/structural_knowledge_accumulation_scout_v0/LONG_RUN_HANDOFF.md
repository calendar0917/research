# SKAG-Scout-v0 — LONG-RUN HANDOFF

Round `structural_knowledge_accumulation_scout_v0`, seed 0, reference commit
`764fab27`. Both pre-declared routes are **negative for incremental library
expansion**:

- Route A → `DISTRIBUTION_MISMATCH_NOT_SUFFICIENT`
- Route B → `NO_INCREMENTAL_LIBRARY_SIGNAL`
- Overall → `NO_INCREMENTAL_LIBRARY_SIGNAL`

**Do not launch the planned 7–8 h residual-corrector / vocabulary-expansion scan.**
It would repeat a contrast this round already resolved in the negative, at much
higher cost and with the same confounds.

If the researcher still wants a long run in this area, at most the two
*prerequisite* mainlines below are defensible. Neither is a licence to simply
enlarge the vocabulary.

---

## 1. Mainline 1 (diagnostic): is the small matched correction real out of sample?

**Evidence.** With the corrector fitted on the same base-model distribution it is
applied to, every one of the three fold models improves on both D_check and Valid
(TAIL Δcheck −0.009 / −0.027 / −0.015, ΔValid −0.010 / −0.005 / −0.007). The
ensemble gain is much smaller (+0.0043 check, −0.0003 Valid) and CORE matches or
beats TAIL (TAIL−CORE −0.0013 check [−0.0036, +0.0011], −0.0007 Valid
[−0.0044, +0.0028]). So there is a real, small, **structure-agnostic** smoothing
signal, and the previous TAIL>CORE result does not survive distribution matching.

**Competing explanations not excluded.**
1. Fold `i` is used to fit the corrector for `f_i`; its errors are not
   out-of-sample for that corrector. No nested cross-fit was run.
2. The gain is shrinkage of single-model residuals toward the mean; a
   size-only or random-column kernel with the same df may reproduce it.
3. Fixed df = 100 and intensity 0.5 were pre-declared but not tuned; the
   intensity-1.0 sensitivity roughly doubles the check gain and the Valid loss.
4. One seed, one dataset, one base architecture.

**Required controls before any long run.** Nested cross-fit (fit the corrector on
a subset of the correction fold disjoint from the evaluation rows); a matched
random-column kernel and a size-only kernel at the same df; compare against a
plain same-architecture 3-model ensemble, not against a pooled OOF corrector;
report the intensity curve without selecting on D_check/Valid.

**Reusable assets.** `runs/lipo_matched_correction.npz` (per-fold correctors,
predictions, μ/calibration), `code/routeA_matched.py`, the SPKF fold checkpoints
and predictions, `analysis/lipo_matched_correction.csv`,
`analysis/paired_contrasts.json` (family `lipo-matched`). CPU-only; no GPU needed.

---

## 2. Mainline 2 (diagnostic): why H-ALL helps tail-rich and hurts tail-poor molecules

**Evidence.** H-ALL is −0.0058 Valid AUC vs H-FROZEN overall, but the effect is
strongly heterogeneous: on Valid molecules with high label-free TAIL mass,
H-ALL AUC/AP 0.8598/0.4269 vs 0.8553/0.3906 and mean paired BCE −0.0417 (ALL
better); on low-TAIL-mass molecules 0.7752/0.2372 vs 0.8034/0.2612 and +0.0219
(ALL worse). Zeroing TAIL in the H-ALL checkpoint changes logits by RMS 0.665 and
costs 0.0113 AUC / 0.0347 AP, with contribution norms growing from 0.06 (1–2
scaffolds) to 0.87 (≥16 scaffolds). So the model does use the expansion, but it
trades performance between molecule strata.

**Competing explanations not excluded.**
1. Best checkpoint is epoch 1 for ALL/SUPPORTED and epoch 2 for FROZEN; the
   contrast is a transient and the epoch curve is not flat.
2. H-ALL has 12× the parameters of H-FROZEN; the "gain" may be capacity, not
   structure identity.
3. The low/high groups differ in atom count (24.2 vs 29.6), positive count
   (21 vs 60), and scaffold composition; the molecule split is descriptive.
4. One seed; the H-SUPPORTED arm (16,516 high-support types) is *worse* than both
   references, so "more high-support types" is not automatically better.

**Required controls before any long run.** ≥3 seeds; evaluate at fixed epochs
(e.g. 1 and 10) as well as best-epoch; a parameter-matched control that adds the
same number of columns but with zeroed or randomly permuted TAIL support; the
low/high molecule split pre-registered on Train-only quantities; a proper
support-threshold curve only after the parameter-matched control.

**Reusable assets.** `runs/hiv-{frozen,all,supported}/{best.pt,curve.npz,predictions.npz,report.json}`,
`data/hiv_{core,all,supported}_sparse.npz`, `data/hiv_type_registry.npz`,
`data/hiv_labels_allowed.npz`, `analysis/hiv_main_metrics.csv`,
`analysis/hiv_tail_dependency.json`, `analysis/hiv_inventory_coverage.json`,
`code/routeB_train.py` (one arm per invocation), `code/phase0_hiv_assets.py`.

---

## 3. Facts the next round should reuse

- The legal entry is settled: 37,014 allowed rows, labels from OGB raw by row
  index, only a 37,014-vector stored, no Test use. Local and remote asset builds
  are byte-identical.
- The vocabulary question is now quantified: frozen 3,652 FULL types retain
  81.7 % / 75.2 % of Train/Valid FULL occurrence mass; 4.7 % of Valid occurrences
  (29,351; 10,266 types) are **truly unseen** in Train, while the remaining
  outside-vocabulary mass is Train-visible but truncated. Never report 71,674 as
  the Train-visible type count; the correct number is 53,831.
- Sparse nnz ≠ occurrence mass: 3,056,860 (molecule,type) entries vs 5,420,485
  physical occurrences.
- The 50-epoch count-MLP recipe overfits almost immediately (Train AUC 0.999,
  Valid AUC peaks at epoch 1–2). Any future arm must report fixed-epoch numbers.

## 4. Measured throughput and memory (res A100-SXM4-40GB)

| arm | columns | nnz | first-layer params | total params | median epoch | wall (50 ep) | peak GPU alloc / reserved |
|---|---:|---:|---:|---:|---:|---:|---:|
| H-FROZEN | 4,406 | 3.60 M | 564,352 | 580,993 | 1.25 s | 65.8 s | 37.7 / 44.0 MB |
| H-ALL | 54,585 | 4.24 M | 6,987,264 | 7,003,905 | 1.59 s | 82.9 s | 150.5 / 182.0 MB |
| H-SUPPORTED | 20,922 | 4.16 M | 2,678,400 | 2,695,041 | 1.57 s | 81.7 s | 70.2 / 86.0 MB |

Total GPU time 230.4 s = 0.064 GPU-hours (cap 2.0). Regime: process backend,
driver 550.163.01, torch 2.5.1+cu124, CUDA 12.4. Two arms in parallel on gpu0 /
gpu1. Epoch = 128 train batches of 256 + full Train/Valid evaluation. No OOM.
Route A is CPU-only and took 43 s (three 3,780×3,780 kernels, 3×3 correctors).

## 5. Do not repeat

1. Pooling OOF residuals from different base models and applying the corrector
   to an ensemble (the previous round's mismatch; this round fixed it).
2. More residual-corrector variants (MLP, extra kernels, df scans) before the
   nested cross-fit and random-column controls exist.
3. Treating the 50-epoch H-ALL best-epoch number as evidence for or against
   expanded libraries; it is an early transient.
4. Scanning support thresholds: the one pre-declared supported set is worse than
   both references.
5. Reporting "new structures" from anything that does not separate the 4.7 %
   truly unseen Valid mass from the 24.8 % Train-visible-but-truncated mass.
6. Any test-split use. Test remains terminal.

## 6. Bottom line

The structural-increment question is not answered positively by either route at
this budget. The honest long-run decision is **no long run in this direction**
until the two prerequisite controls above are passed. A different long-run
question should be designed by the researcher (for example: what target or
supervision would make the 4.7 % truly unseen Valid mass learnable), not by
extending the current vocabulary or corrector.

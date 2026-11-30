# SPKF-Scout-v0 — REPORT

Round `structure_preserving_knowledge_factorisation_scout_v0` · track `structural-sufficiency`
· base commit `a7afb45b` · seed 0 · Lipo, 3780 allowed rows (official Train ∪ Valid), Test untouched.

Single seed. Every number below is a development number on repeatedly used splits
(D_check / Official Valid); nothing here is a confirmation.

---

## 0. Headline

| Question | Answer | Verdict |
|---|---|---|
| Q1 Can the learned computation survive a fixed low-rank split by real type order? | The task function survives, the *function itself* does not: r = 32 keeps label RMSE within +0.011 / +0.006 but moves predictions by 0.094 / 0.140 RMSE | `LOW_RANK_SENSITIVE` (fidelity) with small task degradation |
| Q2 Do real coarse-parent families carry the learned computation better than matched random families? | No. Real families are worse than all three matched random groupings on activation *and* prediction fidelity; check-split label RMSE is worse by 0.051 [0.030, 0.073] | `GENERIC_COMPRESSION_ONLY` → stop the semantic-sharing route |
| Q3 Does the exception budget matter? | Yes for every grouping (+0.011 activation RMSE), equally for real and random; it does not rescue the real-family deficit | `EXCEPTIONS_NEEDED` (generic, not family-specific) |
| Q4 Do the vocabulary-truncated size-3/4 types add out-of-sample value? | Partial. TAIL consistently beats the CORE kernel (+0.016…+0.028, CI > 0 in both bases and both splits), but no corrected arm beats the uncalibrated fold ensemble on Valid | `TAIL_COMPLEMENT_SIGNAL` (qualified), **not** `TAIL_PERFORMANCE_PROMISING` |
| Q5 Which findings are knowledge, which are only compression/performance? | Only the performance/robustness findings are usable; no evidence for real-structure knowledge sharing | See §7 |

---

## 1. Q1 — Can the learned computation be preserved at fixed low rank?

**Observation.** First-layer preactivation split by real type order (verified: the 636 primitive
columns are exactly orders 1–2), per-order D_fit activation PCA, downstream reader frozen.

A-INV-MEAN (main), check / valid label RMSE 0.7322 / 0.7767:

| arm | first-layer params | activation rel. err (check) | prediction RMSE vs original (check) | label RMSE check | label RMSE valid |
|---|---:|---:|---:|---:|---:|
| ORIGINAL | 183,296 | 0 | 0 | 0.7322 | 0.7767 |
| R128 | 249,216 | 0 | <1e-7 | 0.7322 | 0.7767 |
| R32 | 62,688 | 0.2287 | 0.0944 | 0.7436 (+0.0114) | 0.7853 (+0.0086) |
| R8 | 16,056 | 0.4866 | 0.3532 | 0.7983 (+0.0661) | 0.8115 (+0.0348) |
| W-SVD32 | 183,168* | 0.4095 | 0.1214 | 0.7383 (+0.0061) | 0.7891 (+0.0124) |

*\*W-SVD32 is a rank control, not a storage control: the truncated weight is materialised as a
dense 128×d_k matrix, so its stored size equals the original. As a factorisation it would need
32·d_k + 128·32 parameters per order.*

A-INV-NORM (supplementary), check / valid 0.6878 / 0.7273: R32 prediction fidelity 0.1401,
label 0.6942 / 0.7309 (+0.0064 / +0.0036); R8 fidelity 0.3666, label 0.7293 / 0.7689;
W-SVD32 fidelity 0.1723, label 0.7032 / 0.7472. R128 is exact for every order.

Per-order singular spectra (D_fit-centred `Z_k = X_k W_k^T`, 128 columns): effective rank is
69 (order 1, atoms), 128, 128, 128 for A-INV-MEAN (70 / 128 / 128 / 128 for A-INV-NORM) — only the
atom block is genuinely rank-deficient, which is why R128 is exact and why R128 costs more
parameters than ORIGINAL (it stores a 128-column basis plus the projected weight per order).
The top-32 subspace nevertheless carries only 88 % / 65 % / 61 % / 64 % of the total singular mass
(order 1/2/3/4), so 35–42 % of the spectral mass of the *full-rank* motif blocks sits outside r = 32.

Single-order localisation (compress exactly one order at r = 32, others exact), check prediction
fidelity: order1 0.0122, order2 0.0394, order3 0.0500, order4 0.0451 (MEAN); 0.0193 / 0.0564 /
0.0740 / 0.0735 (NORM). No single order dominates — the 0.094–0.140 full-R32 deviation is the
compounding of four medium-sized losses, not one catastrophic block.

**Interpretation.** A fixed rank-32 projection per order roughly halves the representable
spectral mass of the first layer. The *label* function is largely preserved (≤ +0.011 RMSE on
≈ 1.21 label sd), but the prediction function is not: 0.094–0.140 RMSE against a prediction sd of
about 1.08. The approximation error is mostly orthogonal to the label direction, which is why the
task numbers look much better than the fidelity numbers. This is a real, if narrow, result: the
previous C-FREE-TABLE failure cannot be blamed on "32 dimensions are too few" *per se* — but it
also cannot be explained away by "the learned computation is intrinsically 32-dimensional".

**Competing explanation.** Training the low-rank reader from scratch (as C-FREE-TABLE did) differs
from post-hoc compression in optimisation, not only in capacity; a 0.09 deviation in a frozen
function says nothing directly about trainability. Data-weighted PCA beats non-data-weighted
weight SVD at the same rank (0.0944 vs 0.1214, and 0.1401 vs 0.1723), so part of the compression
loss is a *choice of basis*, not an intrinsic information limit.

**Limitation.** One checkpoint per model, one seed, one dataset, no retraining after compression,
and the size pathway was kept uncompressed by design. "Task RMSE barely moves" is measured on
heavily reused development splits.

**Decision.** Keep low-rank factorisation as a *tool* (it is a cheap, honest way to build
constrained-parameter readers), do not treat it as evidence about structure knowledge, and do not
start a rank-scanning campaign. If pursued, the long-run question is "which parameterisation and
training path preserve the function", not "what is the intrinsic dimension".

---

## 2. Q2 — Do real structure families carry the shared computation?

**Observation.** Teacher A-INV-NORM; only its 795-type size-3/4 contribution is replaced by
family counts (223 real coarse-parent families after re-canonicalisation; 98 singletons; largest
family 69; 697 shareable types; 4 attribute-erased topologies). Non-data-weighted; no labels.

| arm | df | cond(Gram) | A params | act. RMSE check | prediction fidelity check | prediction fidelity valid | label RMSE check | label RMSE valid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| REAL-FAMILY | 219.7 | 146,816 | 28,544 | 0.0243 | 0.4176 | 0.4065 | 0.7379 | 0.7603 |
| RANDOM-FAMILY s0 | 222.2 | 43,356 | 28,544 | 0.0222 | 0.4013 | 0.3966 | 0.7239 | 0.7965 |
| RANDOM-FAMILY s1 | 222.0 | 56,533 | 28,544 | 0.0208 | 0.3389 | 0.3539 | 0.6995 | 0.7676 |
| RANDOM-FAMILY s2 | 222.1 | 24,245 | 28,544 | 0.0206 | 0.3533 | 0.3699 | 0.7302 | 0.7681 |
| REAL+EXCEPTION20 | 370.7 | 1,580,361 | 48,896 | 0.0136 | 0.2756 | 0.2590 | 0.7165 | 0.7388 |
| RANDOM s0+EXCEPTION20 | 369.5 | 117,915 | 48,896 | 0.0127 | 0.2441 | 0.2309 | 0.6993 | 0.7270 |
| RANDOM s1+EXCEPTION20 | 367.6 | 1,327,727 | 48,896 | 0.0121 | 0.2432 | 0.2359 | 0.6879 | 0.7345 |
| RANDOM s2+EXCEPTION20 | 375.6 | 165,076 | 48,896 | 0.0127 | 0.2425 | 0.2219 | 0.7016 | 0.7306 |

The random intervention is strong, not a null: 93.5 / 94.5 / 93.5 % of the 795 types change
family (11 stratification cells, 3 of them singletons), so `SEMANTIC_NULL_WEAK` does **not** apply.
The 1,000-draw paired scaffold bootstrap on check gives REAL−random mean label RMSE **−0.0509
[−0.0728, −0.0301]** (p(gain>0) = 0.00), i.e. real families are reliably *worse*; individually
REAL is worse than s1 with the CI excluding zero and worse than s0/s2 with the CI crossing zero.
On Valid the sign of REAL vs s0 flips (s0 is the worst random there), so the ordering among
random assignments is itself unstable, while REAL is worse than every one of them on check.

**Interpretation.** Coarse-parent families do *not* provide a privileged basis for distilling the
already-learned computation. The opposite ordering is more consistent with the observation that
attribute-variant members of one coarse parent receive *distinguishable* first-layer weights — the
network has learned to separate what the coarse parent merges, so forcing one shared vector per
parent destroys exactly the distinctions the reader uses.

**Competing explanation (important, and not resolved here).** The matched-random design holds
family sizes, topology composition per family and support-bin composition fixed, but it cannot
hold the *collinearity* of within-family counts: members of a real parent co-occur in the same
molecules, so the centred Gram of real family counts is 3–6× more ill-conditioned
(146,816 vs 24,245–56,533). With λ fixed at 1e-4 × mean eigenvalue — the protocol's requirement —
the more ill-conditioned design receives relatively stronger damping on its informative
directions. So the observed deficit is a *medley* of (a) the semantic mismatch above and (b)
conditioning. Separating them needs a conditioning-matched control (e.g. an explicit condition
or effective-ridge penalty match), which this round did not run.

**Limitation.** Only the size-3/4 block is substituted; primitive/size pathways stay exact, so the
reader can partially route around the substitution. One teacher, one seed, one dataset, 223
families with a very skewed size distribution (98 singletons, 2 families ≥ 60 members), and a
single fixed exception budget. The high/low support split showed *no* systematic difference
(per-type error 0.0194 high vs 0.0192 low support for REAL), so the deficit is not a
low-support phenomenon.

**Decision.** Stop the "real family as a shared computation unit" route. Do **not** build a new
semantic-sharing network on coarse-parent families. This is a statement about this sharing
mechanism on this teacher, not a proof that no structural sharing exists.

---

## 3. Q3 — Are a few exact type exceptions needed?

**Observation.** With a fixed 159-type exception budget (20 % of the 795, selected by the
D_fit normalised-correlation score), the activation RMSE falls 0.0243 → 0.0136 for REAL
(−0.0107) and 0.0206–0.0222 → 0.0121–0.0127 for the randoms (−0.0088…−0.0095). Prediction
fidelity falls from 0.34–0.42 to 0.24–0.28. Label RMSE on check recovers to 0.6879–0.7165
against the teacher's 0.6878 — one random arm reproduces the teacher's task number exactly while
still deviating 0.243 in prediction space.

**Interpretation.** The family-only representation is far too coarse; a fifth of the types carry
most of the residual, and both real and random groupings benefit by the same absolute amount. So
`EXCEPTIONS_NEEDED` is supported as a *generic* approximation fact, not as evidence that real
types have special residual content. It also means the family-only arms are not a fair "can
families express the computation" test — they are a "how much of the computation is family-shared"
measurement, and the answer is: little.

**Competing explanation.** The exception budget was fixed a priori and identical for all arms, but
the *selected* types depend on each grouping's residual, so the comparison is "same-size budget",
not "same content". With 159 free 128-d coordinates the model spends 20 % of the parameter budget
on exactly the types that are hardest for the family layer to express, which mechanically favours
whichever grouping is already worse. We do not use that arm to rank groupings.

**Decision.** Record `EXCEPTIONS_NEEDED` as generic; do not build an exception-aware sharing model
on top of a mechanism that already fails the family-only contrast.

---

## 4. Q4 — Do the vocabulary-truncated structures add out-of-sample value?

**Observation.** CORE = the 1431 FROZEN columns; TAIL = the 9545 ALL-SEEN size-3/4 types absent
from FROZEN, aligned by canonical keys (CORE∩TAIL = ∅, CORE∪TAIL = ALL-SEEN, every TAIL type occurs
in D_fit, identical n/√N scaling). Three OOF core models reproduce the A-INV-NORM recipe
(240 epochs, batch 64, AdamW 3e-4 → 1e-5, wd 1e-4, warmup 5, cosine, clip 5, seed 0) on the frozen
3-fold scaffold partition; held-out-fold labels never enter the loss or the checkpoint choice
(best epochs 99 / 39 / 93; held-out RMSE 0.7807 / 0.7602 / 0.7860; fold-train RMSE
0.1159 / 0.2068 / 0.1273).

Calibration on D_fit OOF: a = 0.2418, b = 0.8959; r_oof RMS = 0.7679. Fixed df = 300 correctors
(effective df 300.0 in every arm).

| base | arm | check RMSE | valid RMSE | check MAE |
|---|---|---:|---:|---:|
| ensemble | BASE | **0.6683** | **0.7281** | 0.4949 |
| ensemble | CAL | 0.6803 | 0.7327 | 0.5058 |
| ensemble | CAL+CORE | 0.6766 | 0.7640 | 0.4980 |
| ensemble | CAL+TAIL | 0.6606 | 0.7447 | 0.4872 |
| ensemble | CAL+JOINT | 0.6554 | 0.7452 | 0.4829 |
| full | BASE (= A-INV-NORM) | 0.6878 | 0.7273 | 0.5074 |
| full | CAL | 0.6870 | 0.7218 | 0.5113 |
| full | CAL+CORE | 0.7112 | 0.7808 | 0.5280 |
| full | CAL+TAIL | 0.6864 | 0.7521 | 0.5102 |
| full | CAL+JOINT | 0.6827 | 0.7539 | 0.5066 |

Key paired contrasts (gain = RMSE_baseline − RMSE_candidate, positive = candidate better):

| contrast | split | gain | 95 % CI | p(gain>0) |
|---|---|---:|---|---:|
| ens CAL+TAIL vs CAL | check | +0.0197 | [0.0098, 0.0297] | 1.00 |
| ens CAL+TAIL vs CAL+CORE | check | +0.0160 | [0.0053, 0.0272] | 1.00 |
| ens CAL+JOINT vs CAL+CORE | check | +0.0212 | [0.0126, 0.0306] | 1.00 |
| ens CAL+JOINT vs CAL+CORE | valid | +0.0188 | [0.0005, 0.0375] | 0.98 |
| ens CAL+JOINT vs A-INV-NORM | check | +0.0324 | [0.0157, 0.0508] | 1.00 |
| ens CAL+JOINT vs A-INV-NORM | valid | −0.0179 | [−0.0436, 0.0086] | 0.09 |
| full CAL+TAIL vs CAL+CORE | check | +0.0248 | [0.0137, 0.0360] | 1.00 |
| full CAL+JOINT vs CAL+CORE | valid | +0.0270 | [0.0090, 0.0450] | 1.00 |
| full CAL+TAIL vs CAL | check | +0.0005 | [−0.0120, 0.0112] | 0.52 |
| full CAL+TAIL vs CAL | valid | −0.0303 | [−0.0502, −0.0129] | 0.00 |
| full CAL+JOINT vs A-INV-NORM | valid | −0.0265 | [−0.0441, −0.0103] | 0.00 |

Two facts must be separated:

1. **TAIL > CORE is consistent.** Adding TAIL to CAL beats adding CORE by +0.016…+0.028 in both
   bases and both splits, with the CI above zero for JOINT everywhere. The CORE correction is
   actively harmful for the full-model base (0.6870 → 0.7112 check, 0.7218 → 0.7808 valid).
2. **Nothing is shown to beat the strongest base.** Every corrected arm is worse than the
   uncalibrated ensemble BASE on Valid (0.7281 → 0.7447–0.7452) and the ensemble BASE itself
   already beats the full A-INV-NORM model on check (0.6683 vs 0.6878). CAL+TAIL/JOINT beat the
   full model on check (+0.0324) but lose on Valid (−0.0179).

**Interpretation.** The TAIL kernel carries information the CORE kernel does not, and the CORE
kernel — which must fit a residual produced by a *single-fold* model — is the wrong object to add
to a *full-data* prediction. The gain is therefore evidence that a second learner on the full
structure inventory helps, not evidence that "truncated structures are chemical knowledge".

**Competing explanation (the dominant one).** Calibration and the corrector are both fitted on
*single-model* OOF residuals, while the ensemble base has visibly lower variance. The slope
b = 0.8959 is the right slope for a single fold model and the wrong slope for the ensemble
(CAL degrades the ensemble, 0.6683 → 0.6803), and the residual corrector inherits the same
distribution mismatch. A correct test needs the base predictor whose residual distribution the
corrector was fitted on — i.e. per-model cross-fitting with the base fixed to one predictor type.
The ensemble's advantage (a three-model average) is also not attributable to TAIL at all.

**Limitation.** OOF residuals are used both to fit and to initialise the correction; this round
does not provide a strictly independent nested OOF for the residual model, so all tail gains are
descriptive. Single seed, one corrector family (three fixed kernels, one fixed df), and Valid was
used for per-fold checkpoint selection, so it is not clean for this contrast.

**Decision.** `TAIL_COMPLEMENT_SIGNAL` is **qualified support**, not `TAIL_PERFORMANCE_PROMISING`.
Do not build a more complex residual MLP. A follow-up that keeps the base predictor fixed and
uses a nested cross-fit is the only defensible next step.

---

## 5. Q5 — Compression/performance versus structural knowledge

| finding | status |
|---|---|
| rank-32 per-order projection preserves the Lipo task but not the learned function | **compression / parameterisation** only |
| data-weighted PCA beats weight-SVD at equal rank | compression tool, useful, no knowledge claim |
| real coarse-parent families are worse than matched randoms at carrying the learned computation | **negative structural-knowledge** evidence (with a conditioning caveat) |
| exception budget recovers a large part of the approximation, equally for all groupings | generic approximation fact |
| TAIL beats CORE as a residual basis | **performance** signal, mechanism not identified |
| no corrected arm beats the uncalibrated ensemble on Valid | performance ceiling not established |

No result in this round supports a specific real-structure knowledge-sharing mechanism.

---

## 6. Verification performed

`analysis/verification.json`: split sizes 2659/701/3360/420, 3780 allowed rows hashed, no Test row
in any split map, fold sizes [886, 886, 887]; FROZEN design 3780×1433 with 1431 structure columns
and 636 primitive columns exactly equal to orders 1–2, order blocks disjoint, size-3/4 occurrences
137,621; ALL-SEEN 10,976 columns / 9,545 TAIL types, key-aligned (not index-aligned), CORE∩TAIL = ∅,
CORE∪TAIL = ALL-SEEN, all TAIL types present in D_fit, 793 frozen size-3/4 columns bit-identical in
the two inventories; 70 evaluation-only columns zeroed (asserted zero in the built design);
A-INV-MEAN and A-INV-NORM checkpoint replay max |Δ| < 1e-6 against the committed predictions, with
the real parameter names and `fc1.weight` shapes recorded; per-fold OOF exclusion (0 held-out rows
in every fold's training set, all 2,659 rows get exactly one OOF prediction); scaler fit scopes;
real/random grouping integrity (93–94 % of types move; same-family pair retention identical by
construction); actual ranks per order; every reported number recomputed by `verify_report.py`.

---

## 7. What this round does and does not settle

Settles: the real-family sharing mechanism fails its own matched-random control on Lipo with a
frozen teacher; low-rank post-hoc compression of the learned first layer is task-safe but not
function-preserving; the tail kernel is a better residual basis than the core kernel under an
OOF-fit corrector.

Does not settle: whether the real-family deficit is semantics or conditioning (needs a
conditioning-matched control); whether TAIL has value once the base predictor's residual
distribution matches the corrector's fit distribution (needs a nested cross-fit); anything about
other seeds, other teachers, or MolHIV.

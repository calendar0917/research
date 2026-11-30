# LSCF-v0 — Local Structural Compositional Function Learning

Round `local-structural-compositional-function-learning-v0`, track
`structural-sufficiency`, `ogbg-mollipo`, seed 0, base revision `5bc1ffed`.
One seed, one pre-registered protocol, no hyperparameter search, no test data.

**Bottom line.** The shared-local-scalar idea does not survive this first
implementation. On both frozen GINE states and the non-message-passing R2
encoder, `mean_v f(h_v)` is clearly worse than `f(mean_v h_v)`; the matched
end-to-end pairs reproduce the same direction. For the real basic structures,
using the frozen FULL size-3/4 content gives a small positive D_check signal
over primitives (+0.0145, below the pre-registered 0.02 threshold, Valid +0.057),
but the matched bag-order control `MOTIF-EARLY` is better than `MOTIF-LOCAL`
(0.8827 vs 0.9096). All Phase-C arms are far from `P-COUNT` (0.7232). This is a
negative result for *local composition*, not evidence that the structures are
meaningless.

## 1. What was actually run

Frozen assets (read-only): USK-v0 D_fit vocabulary (411 COARSE + 1116 FULL; 795
FULL size-3/4 types), SPBA splits/scaffolds/folds, SPBA `P-GINE2` / `P-R2` best
checkpoints and row-level predictions, recursive-key cache. Official Test was
never read, predicted or scored; every metric path rejects a test row.

| family | arms | recipe |
|---|---|---|
| A frozen | A-LINEAR, A-POST, A-LOCAL | ridge / reader (120 ep, lr 1e-3) |
| A end-to-end | A-GINE2-POST, A-GINE2-LOCAL | unified 240 ep |
| B frozen | B-POST, B-LOCAL | reader |
| B end-to-end | B-R2-POST, B-R2-LOCAL | unified 240 ep, h_v path only |
| C | C1 MOTIF-LOCAL, C2 MOTIF-EARLY, C3 PRIMITIVE-LOCAL | unified 240 ep, 60,897 params |
| E | FULL+COARSE vs recursive L0–L2 ridge | CPU, same fair protocol |

Training used the SPBA unified recipe (AdamW 3e-4→1e-5 cosine, 5 warmup epochs,
batch 64, wd 1e-4, clip 5, dropout 0.1, shared D_fit batch order, per-epoch
fit/check/train/valid evaluation, Official-Valid checkpoint). No arm received a
different budget. The frozen readers use the pre-registered 120-epoch reader
recipe.

## 2. Verification and engineering gates

`analysis/verification.json` contains the actual values.

* 4200 graphs; allowed rows 3780; D_fit 2659 / D_check 701 / Train 3360 / Valid
  420; fit-check and train-valid overlaps 0; label test intersection 0; no finite
  label outside allowed rows.
* Label asset = SPBA `labels_allowed.npz`, 3780 rows, sha256
  `d8f9c63d…c58087d2`; official Test rows absent.
* Frozen vocabulary FULL keys carry 9 atom attributes and 3 bond attributes;
  node widths 2/3/4, edge widths present in all edge-bearing keys.
* Checkpoint replay: P-GINE2 max abs prediction difference 8.64e-7 (D_check RMSE
  0.642350 vs reference 0.642350); P-R2 max abs difference 1.44e-6 (D_check RMSE
  0.6991733 vs 0.6991733). Both are float32 accumulation differences, not
  different predictions.
* Inventory gates (all passed):
  * atom-relabelling invariance, 120 molecules, 0 mismatches, 0 length differences;
  * root canonicalisation, 6572 entries checked against direct physical
    re-enumeration, 0 missing descriptors, 17 independent brute-force
    permutations, 0 mismatches;
  * weight conservation: per-type rooted weight min=max=1.0; per-order mass
    error 4.3e-14;
  * local sums vs independent dense loop: max 8.9e-16; EARLY vs independent
    bag calculation: max 1.4e-13; LOCAL prediction decomposition: max 6.3e-7 in
    std units (checkpoint trace: 2.9e-6 within-signature q deviation);
  * C1/C2/C3 initialisation hashes identical
    (`03e7664c…f57cb`);
  * the Phase-C parameter roots are exactly `encoder`, `f`, `bias`; no GINE/R2
    state or hidden input exists in the model.

## 3. Main results (D_check primary; official Valid for selection)

| arm | D_check RMSE | D_check MAE | Valid RMSE | Fit RMSE | best ep | params |
|---|---:|---:|---:|---:|---:|---:|
| P-COUNT (ref) | 0.7232 | 0.5233 | 0.7541 | 0.2144 | 41 | 212,481 |
| P-GINE2 (ref) | 0.6423 | 0.4882 | 0.6928 | 0.3038 | 135 | 164,865 |
| P-GINE5 (ref) | 0.6344 | 0.4733 | 0.6890 | 0.2034 | 216 | 315,009 |
| P-R2 (ref) | 0.6992 | 0.5156 | 0.6695 | 0.3551 | 57 | 416,177 |
| A-LINEAR | 0.7085 | 0.5503 | 0.7739 | 0.4553 | – | 129 |
| A-POST | **0.6174** | 0.4736 | 0.6899 | 0.2907 | 35 | 8,321 |
| A-LOCAL | 0.7062 | 0.5447 | 0.7617 | 0.5049 | 3 | 8,321 |
| A-GINE2-POST | **0.6131** | 0.4638 | 0.6641 | 0.2747 | 185 | 164,865 |
| A-GINE2-LOCAL | 0.7020 | 0.5201 | 0.7741 | 0.4105 | 130 | 164,865 |
| B-POST | 0.7306 | 0.5460 | 0.7289 | 0.4150 | 112 | 6,273 |
| B-LOCAL | 0.7760 | 0.5919 | 0.7649 | 0.6231 | 18 | 6,273 |
| B-R2-POST | **0.6704** | 0.4885 | 0.6993 | 0.2753 | 126 | 319,152 |
| B-R2-LOCAL | 0.7530 | 0.5597 | 0.7797 | 0.3302 | 114 | 319,152 |
| C1 MOTIF-LOCAL | 0.9096 | 0.6796 | 0.8509 | 0.7001 | 214 | 60,897 |
| C2 MOTIF-EARLY | **0.8827** | 0.6795 | 0.8317 | 0.6630 | 240 | 60,897 |
| C3 PRIMITIVE-LOCAL | 0.9241 | 0.7085 | 0.9081 | 0.8127 | 227 | 60,897 |

Paired scaffold-cluster bootstrap (1000 draws; gain = RMSE_baseline − RMSE_candidate):

| contrast | split | gain | 95% CI | P(gain>0) |
|---|---|---:|---|---:|
| A-LOCAL vs A-POST | check | −0.0888 | [−0.1245, −0.0495] | 0.00 |
| A-GINE2-LOCAL vs A-GINE2-POST | check | −0.0890 | [−0.1140, −0.0619] | 0.00 |
| A-GINE2-LOCAL vs P-GINE2 | check | −0.0597 | [−0.0901, −0.0302] | 0.00 |
| B-LOCAL vs B-POST | check | −0.0454 | [−0.0825, −0.0017] | 0.02 |
| B-R2-LOCAL vs B-R2-POST | check | −0.0827 | [−0.1124, −0.0466] | 0.00 |
| C1 vs C2 (composition) | check | −0.0269 | [−0.0642, +0.0183] | 0.13 |
| C1 vs C3 (motif content) | check | +0.0145 | [−0.0119, +0.0490] | 0.84 |
| C1 vs C3 (motif content) | valid | +0.0572 | [+0.0177, +0.0953] | 1.00 |
| C1 vs P-COUNT | check | −0.1864 | [−0.2717, −0.0855] | 0.00 |
| C1 vs P-GINE2 | check | −0.2673 | [−0.3408, −0.1840] | 0.00 |

The corresponding Valid contrasts are in `analysis/paired_contrasts.json`; all
local-vs-post directions are also negative on Valid.

## 4. Phase A — GINE local scalar diagnostic

* Frozen states: A-POST reaches 0.6174 / 0.6899, better than the historical
  P-GINE2 (0.6423 / 0.6928) under the reader recipe. This is a reader-training
  effect, not a capacity effect: the reader and the original GINE head have the
  same parameter count (8,321). The matched A-LOCAL is 0.7062 / 0.7617. The linear reader
  (0.7085 / 0.7739; df 100) is at the LOCAL level, not the POST level.
* End-to-end matched pair: A-GINE2-POST 0.6131 / 0.6641, A-GINE2-LOCAL
  0.7020 / 0.7741. The encoder initialisation is bit-identical to P-GINE2 for
  both arms (atom/bond encoder hashes match the historical report); only the
  graph head was replaced. The pair is internally strict; against the historical
  P-GINE2 it is non-strict because the head is new.
* Interpretation: for these states the predictive information is carried by a
  **global nonlinear combination**, not by an independent per-atom scalar.
  A-LINEAR being at the LOCAL level suggests the local scalar route is not
  rescued by adding nonlinearity per root alone (the frozen LOCAL has the
  nonlinearity and is no better than linear).
* Caveat: dropout acts on different numbers of objects in POST vs LOCAL (one
  graph vector vs all roots), so this is a computational comparison, not a
  purely mathematical operator-order identity.

## 5. Phase B — without message passing

* Frozen P-R2 `h_v`: B-POST 0.7306 / 0.7289, B-LOCAL 0.7760 / 0.7649.
* End-to-end with only the h_v path: B-R2-POST 0.6704 / 0.6993,
  B-R2-LOCAL 0.7530 / 0.7797.
* Both new R2 arms remove the historical h_sum/h_std, raw atom/bond and graph
  scalar bypasses, so the comparison to P-R2 (0.6992 / 0.6695) is not a readout-only
  comparison. The matched POST/LOCAL pair is the valid evidence for the ordering.
* Interpretation: the POST > LOCAL ordering is not created by message passing.
  The R2 h_v state is weaker than the GINE state under the same reader recipe
  (B-POST 0.7306 vs A-POST 0.6174), and the LOCAL arm loses even more.

## 6. Phase C — real basic-structure composition

Inventory (allowed rows only): 101,981 atoms, 111,146 physical bonds (all kept
as primitives), 137,621 real occurrences of frozen FULL size-3/4 types, 258,271
size-3/4 occurrences outside the frozen vocabulary (65.2% OOV mass; 12,318 OOV
types observed). 795/795 frozen size-3/4 types actually occur. 695,498 rooted
objects, 3,257 unique rooted descriptors, 636 primitive content types. Root
histogram 1:101,981 / 2:327,158 / 3:223,179 / 4:43,180. Motif atom coverage
0.897 (fit) / 0.883 (check); bond coverage 0.825 / 0.816. The model uses all real
occurrences of the frozen types, not a CODE-COVER subset; no COARSE duplicates;
size-5/6 cycle objects are excluded by the pre-declared scope.

Results: C1 0.9096 / 0.8509, C2 0.8827 / 0.8317, C3 0.9241 / 0.9081.
All three share the same architecture, parameter count (60,897), initialisation
and budget. C2 is a genuine bag over the same rooted content: its pooled input
equals `Σ_v z_v / N` by the independent bag calculation (max error 1.4e-13).

* Gate-MOTIF: C1 better than C3 by +0.0145 on D_check (CI includes 0), +0.0572
  on Valid (CI excludes 0). Direction is positive, magnitude is below the
  pre-registered 0.02 resource threshold. → **not passed** as specified.
* Gate-COMPOSITION: C1 is *worse* than C2 by 0.0269 on D_check and 0.0191 on
  Valid. → **failed**.
* Gate-PERFORMANCE: C1 is far from P-COUNT (0.9096 vs 0.7232, gain −0.1864),
  from B-R2-LOCAL (0.7530) and P-GINE2 (0.6423). → **failed**.

Frozen removal: dropping size-3/4 objects from the frozen C1 model gives
D_check 1.4705 (vs 0.9096) and Valid 1.2491. This is a **distribution-shift
diagnostic**, not a causal chemical effect; the retrained primitive-only model
(C3, 0.9241) is the learning-benefit comparison, and it is only slightly worse
than C1.

Local composition signatures (label-free exact tuples of order, rooted content
id and weight): 9,711 unique signatures, 7,729 seen in D_fit; 2,921 seen with ≥3
D_fit molecules, 4,808 with <3; check-split unseen root mass 8.87%, Valid 10.91%.
All component motif types are D_fit-seen by construction, so this measures
compositional novelty, not novel motif types.

## 7. Phase E — shallow vocabulary control (CPU)

Same allowed rows, D_fit-only support, `n/sqrt(N)`, fit centring, trace
normalisation, fixed scaffold folds, df grid {100,300,600,1000}, equal-weight
L0–L2 kernels; size mix 0.5/0.5 when present.

| representation | size | selected df | CV | D_check | Valid |
|---|---|---:|---:|---:|---:|
| FULL+COARSE | no | 300 | 0.7642 | 0.7680 | 0.7950 |
| FULL+COARSE | yes | 300 | 0.7685 | 0.7695 | 0.7961 |
| recursive L0–L2 | no | 1000 | 0.7393 | 0.6763 | 0.7580 |
| recursive L0–L2 | yes | 1000 | 0.7408 | 0.6745 | 0.7580 |

Paired: recursive beats FULL+COARSE by +0.0917 D_check [0.0706, 0.1117] without
size and +0.0950 [0.0740, 0.1150] with size; Valid +0.0370 [−0.0083, 0.0789].
Adding the size kernel changes little (FULL+COARSE −0.0015, recursive +0.0018;
both CIs include 0). The previous SPBA comparison is therefore not overturned by
the normalisation/size-feature issue: recursive identity depth carries a large
advantage over the shallow FULL+COARSE bag. This is a statement about deep
recursive identity, not about local composition.

## 8. Conditional branches

* **Phase D (K=4) not launched.** The trigger was the scalar form being clearly
  limited *and* a positive non-MP local signal. Here the composition gate is
  negative (LOCAL < EARLY) and the motif-content gain is below the 0.02
  threshold; K=4 would test a different hypothesis (finite-dimensional graph
  response) and was excluded by the pre-registered rules and the remaining
  budget. `analysis/branch_decisions.json` records `K4_NOT_TRIGGERED`.
* **Ensemble contrast not executed.** No remaining budget; the single-seed
  Phase-C contrasts already determine the branch. No ensemble result is claimed.
* No new vocabulary, no additional GINE arm, no hyperparameter search.

## 9. The six required questions

**1. Can GINE's predictive ability be retained by a shared local scalar
function?**
*Observation*: frozen A-LOCAL 0.7062 vs A-POST 0.6174; matched e2e
A-GINE2-LOCAL 0.7020 vs POST 0.6131. *Interpretation*: no, not by an independent
per-root scalar; the global nonlinear combination is needed. *Competing
explanation*: dropout placement, and the scalar head's extra capacity changes
the POST baseline relative to historical P-GINE2. *Limitation*: one seed, one
state layer, one hidden width; no K-scan. *Decision*: do not pursue GINE further;
the result is a constraint on the local-scalar form, not an invitation to build
a better GNN.

**2. Does the same local-function form work without message passing?**
*Observation*: B-R2-POST 0.6704 vs B-R2-LOCAL 0.7530; frozen B 0.7306 vs 0.7760.
*Interpretation*: the POST > LOCAL ordering survives without MP; the non-MP
h_v state is weaker overall. *Competing explanation*: the R2 state may be
information-limited for a scalar summary (the historical P-R2 used bypasses
that were deliberately removed). *Limitation*: same seed, one state width.
*Decision*: `NON_MP_ENCODER_LIMITED`; the local function is not the only problem.

**3. Can the discovered real basic structures form effective shared local
computation?**
*Observation*: C1 0.9096, C3 0.9241, C2 0.8827; C1 is far from COUNT 0.7232.
*Interpretation*: there is a small positive content signal over primitives but
no competitive absolute performance. *Competing explanation*: the frozen
vocabulary covers only 34.8% of real size-3/4 occurrences and the D_fit-only
support caps many types; the shared content encoder may simply lack the identity
resolution. *Limitation*: no size-5/6 objects, single seed, one descriptor
encoder width. *Decision*: `STRUCTURE_CONTENT_SIGNAL_ONLY`; do not promote this
model to a main line.

**4. Under the same inventory, is local composition better than full-graph
bag-style processing?**
*Observation*: C2 EARLY 0.8827 beats C1 LOCAL 0.9096 (gain −0.0269 check,
−0.0191 Valid). *Interpretation*: no; for this inventory and encoder, pooling
the content before the nonlinearity is better. *Competing explanation*: the
root-addressed representation duplicates content across roots and the per-root
nonlinearity may destroy additive signal; the result is specific to this
descriptor/encoder. *Limitation*: the bag reference is a content bag, not a
complete graph-isomorphism invariant; no K4 test. *Decision*: `LOCAL_COMPOSITION`
is not supported by this round.

**5. Can the model use seen basic structures to handle unseen complete local
compositions?**
*Observation*: 8.87% (check) / 10.91% (Valid) of roots have a signature not
present in D_fit, while every motif type in them is D_fit-seen. *Interpretation*:
the model is formally exposed to compositional novelty, but this round does not
show that it exploits it — C2 already beats C1 overall. *Competing explanation*:
the unseen mass is small and concentrated in rare/terminal environments.
*Limitation*: no stratified "seen-only vs unseen-composition" error comparison
with enough support; single seed. *Decision*: treat compositional novelty as an
open diagnostic, not a demonstrated capability.

**6. Which results advance basic-structure learning, and which only inform GINE
or generic local computation?**
*Advances the structure goal*: the real occurrence/root/descriptor inventory,
its invariance and conservation gates, the exact bag equivalence, the
label-free local-composition signatures, and the measured (weak) content signal.
*Only informs reference computation*: A-LINEAR/POST/LOCAL and the GINE/R2 pairs;
these say that pooled nonlinearity matters and that local scalar summaries lose
information. They do not say anything about the value of our discovered
structures. The Phase-E recursive-vs-FULL result is evidence about recursive
identity depth, not about composition.

## 10. Limitations and resource accounting

* Single seed; CIs describe evaluation-sample uncertainty, not training
  stability. No multi-seed matrix, no hyperparameter search.
* The FULL vocabulary is frozen from D_fit with support rules; 65.2% of real
  size-3/4 occurrences are OOV and unused. The inventory is therefore a
  supported subset, not all real structure.
* C1/C2/C3 use the same 132-d input; C3's inactive size-3/4 blocks are exactly
  zero. The C1−C3 difference changes both the structure range and the active
  pathway, so it is not a pure "motif learning" effect.
* The frozen-removal diagnostic is distribution-shifted and is not causal.
* Exact per-root contributions are computational traces of a root-local
  composition; they are not chemical properties of a motif.
* Official Test was never read. D_check and Valid are reused development
  splits, not blind tests.
* Wall time: phase 0 ~2 min; Phase C ~16 min (three arms, GPU0); Phase A+B
  ~46 min (GPU1); Phase E ~5 min CPU; analysis/figures ~3 min. Total GPU time
  ≈ 0.26 + 0.76 = 1.02 GPU-hours on `res` A100s (well under the 4 GPU-hour soft
  cap), two GPUs, 240 epochs for every new end-to-end model. Actual wall clock,
  including data/inventory build and analysis, was longer than the 1–2 h target;
  no long job was started after the budget conversation.

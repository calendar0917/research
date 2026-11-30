# SPKF-Scout-v0 — Structure-Preserving Knowledge Factorisation (protocol)

Round: `structure_preserving_knowledge_factorisation_scout_v0`
Track: `structural-sufficiency` · reference commit `a7afb45b` · seed 0
Budget: ~50–60 min target, hard stop T0+65 min, GPU ≤ 2 h, no new formal training after T0+45 min.

## Question

Q1 Can the computation already learned by a strong exact-count model be preserved under a
fixed low-rank factorisation of the *learned* first layer?

Q2 Are real coarse-parent structure families better suited to carry that shared computation
than support/topology-matched random families?

Q3 Do the real size-3/4 structures dropped by the frozen vocabulary provide out-of-sample
predictive increment beyond the strong count model?

Q4 Which findings justify a 7–8 h long-run task, and which routes stop?

## Data

Lipo `ogbg-mollipo`, the 3780 allowed rows only (official Train ∪ Valid). D_fit 2659 /
D_check 701 / Official Train 3360 / Official Valid 420. Test labels, structures and
predictions are never touched. D_check and Valid are repeatedly used development
evaluations, not independent blind tests. Every fit, factorisation, calibration and
parameter choice uses D_fit information only; ranks, family groupings, exception budgets
and ridge λ are fixed a priori and never selected on D_check/Valid.

## Route A1 — low-rank factorisation of the learned first layer (CPU)

Exact frozen model A-INV-MEAN (main) / A-INV-NORM (supplementary). The first-layer
preactivation is split by real type order using the verified inventory `type_order`
(after asserting that the 636 primitive columns are exactly order 1–2), not by assuming
column ranges:

```
u(G) = b + W_size x_size(G) + sum_{k=1..4} W_k x_k(G)
Z_k = X_k W_k^T  on D_fit,  mu_k = mean_Dfit(Z_k)
z'_k(G) = mu_k + P_r [ W_k x_k(G) - mu_k ],   P_r = V_r V_r^T (top-r right singular vectors)
```

Arms: ORIGINAL, R128 (full-rank positive control), R32, R8, W-SVD32 (non-data-weighted
rank-32 SVD of W_k). All downstream parameters frozen. The size pathway is never
compressed. If R32 prediction fidelity is poor, one extra single-order localisation pass
(compress exactly one W_k at r=32, all others exact) localises the loss; no combination
enumeration. Gates: `LOW_RANK_RECOVERABLE` if R32 check/valid prediction-RMSE ≤ 0.05 and
task-RMSE degradation ≤ ~0.02; otherwise `LOW_RANK_SENSITIVE`. A rank is never chosen by
looking at evaluation labels.

## Route A2 — do real structure families carry the shared computation? (CPU)

Teacher: A-INV-NORM. Only the 795 FULL size-3/4 contribution Z_motif = X_motif W_motif^T is
approximated; the primitive (size-1/2) contribution, the size pathway and the whole
downstream reader stay exactly as learned. No real labels are used to fit anything here.

Real families: coarse projection (atom columns 0,3,7; bond column 0) of each FULL canonical
key, **re-canonicalised**, giving a parent identity that need not exist in the 411-column
COARSE vocabulary. Family-only model `Z'_motif = C_P A + a` with
`C_P(G,g) = Σ_{s∈g} x_s(G)` and a multi-output ridge (D_fit centring, unpenalised
intercept, λ = 1e-4 × mean non-zero centred-Gram eigenvalue — identical rule for every
arm). Exception arm: the same model plus the highest-scoring 159 exact type columns
(score = norm of the centred count column's normalised correlation with the family-only
D_fit activation residual; rule and budget identical for real and random).

Three fixed random assignments (seeds 0/1/2) permute family labels **within**
(size × attribute-erased topology × D_fit scaffold-support-bin) cells, which preserves
family sizes and each family's topology/order and support-bin composition. Changing-type
fraction and original same-family pair retention are recorded; `SEMANTIC_NULL_WEAK` is
flagged if almost nothing actually moves.

Arms: REAL-FAMILY, RANDOM-FAMILY×3, REAL-FAMILY+EXCEPTION20, RANDOM-FAMILY+EXCEPTION20×3.
Reported: first-layer activation fidelity, final prediction fidelity, real-label RMSE,
parameter/representation budget, REAL vs matched random, family-only→exception gain, and
high/low-support approximation error. `STRUCTURED_SHARING_SIGNAL` needs check
prediction-fidelity RMSE at least 10 % and 0.01 absolute better than the random mean, with
no clear reversal on Valid.

## Route B — out-of-sample value of the truncated structures (GPU + CPU)

CORE = the 1431 FROZEN columns; TAIL = the 9545 ALL-SEEN size-3/4 types that are not in
FROZEN, aligned by real canonical keys (CORE∩TAIL = ∅, CORE∪TAIL = ALL-SEEN, every TAIL
type occurs in D_fit, same n/sqrt(N) normalisation).

Three OOF core models: the original A-INV-NORM architecture/recipe (240 epochs, batch 64,
AdamW peak 3e-4 → min 1e-5, wd 1e-4, warmup 5, cosine, clip 5, seed 0) trained on the
frozen 3-fold scaffold partition. Target scaler and unsupported-column zeroing are
fold-local; the held-out fold never enters the loss or the checkpoint selection
(Official Valid selects it). Every D_fit row therefore has exactly one prediction from a
model that never saw its label: `p_oof`. D_check/Valid get both `p_ensemble` (mean of the
three fold models) and `p_full` (the existing SUCB full-D_fit model).

Calibration control: `p_cal = a + b·p_oof` fitted on D_fit OOF only; `r_oof = y - p_cal`.
CPU ridge on `r_oof` with kernels K_CORE (CORE counts + the 2 size features), K_TAIL
(TAIL counts) and K_JOINT = 0.5·K_CORE + 0.5·K_TAIL, each centred and trace-normalised on
D_fit, fixed effective df 300, no search. Arms: BASE, CAL, CAL+CORE, CAL+TAIL, CAL+JOINT,
applied unchanged to both base predictions.

`TAIL_COMPLEMENT_SIGNAL` needs a ≥ ~0.015 check-RMSE gain of a TAIL-using corrector over
CAL+CORE with no clear Valid reversal, over and above simple calibration, and the same
direction for `p_full` and `p_ensemble`. If only the fold-ensemble version moves, the
training-size / predictor-distribution explanation is kept.

## Contrasts

Every core contrast is a 1000-draw paired scaffold-cluster bootstrap with the same split
and the same draw; gain = RMSE(base) − RMSE(candidate), positive = candidate better.
Single seed: the intervals reflect evaluation-sample uncertainty only.

## Verification

Original checkpoint replay, per-row OOF training exclusion, scaler fit scope, real and
random family grouping integrity, actual ranks, every reported number, absence of Test
access, wall/GPU budget, and a clean committed tree.

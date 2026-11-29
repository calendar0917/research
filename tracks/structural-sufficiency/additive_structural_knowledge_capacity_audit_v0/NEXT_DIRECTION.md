# NEXT_DIRECTION — Additive Structural Knowledge Capacity Audit v0

## Primary direction: support-aware shared univariate structural functions

**What to build.** One function family per structural *family/granularity* (the COARSE
families and their FULL children already exist in the frozen vocabulary), estimated
jointly across its members with (i) a per-structure amplitude and shape shrinkage driven
by the structure's support on the training rows, and (ii) an explicit decomposition of
each structure's function into "shared shape" + "structure-specific deviation", so that
the deviation is only allowed to grow where support permits. Selection stays
D_fit-internal; evaluation stays D_check/Valid with the same scaffold bootstrap; the
complexity control stays the effective-df/ridge framework of this round (so that a gain
cannot be a capacity artefact).

**What it would change.** This round showed that the additive space has *no* in-sample
expressivity problem (floor 0.00066 vs 0.0841 for the trained MLP) and that the
limitation is transfer: 34.9 % of the saturated indicators occur exactly once, a molecule
carries 6.3 singleton indicators on average, and adding hinges or cross-products makes
held-out prediction worse. If a shared family recovers held-out prediction at the same
effective df, the conclusion changes from "independent additive functions cannot
transfer" to "independent functions are data-starved per structure and the deficit is
estimable by sharing". If it does not, the honest conclusion is that this coordinate
system carries no further transferable additive signal at this sample size, and the
track should stop spending rounds on additive structure knowledge.

**Why this and not a bigger model.** The failure mode measured here is variance per
structure (support), not representational capacity; a shared parameterisation attacks
exactly that term while leaving the family and the coordinates untouched.

**Pre-registered questions for that round**

1. At matched effective df, does shared shape improve D_check/Valid skill over ADD-4 on
   molecules whose structures have median support ≤ 3? (Subgroup analysis by support,
   fixed before fitting.)
2. Does the improvement come from structures whose function is *nearly* a scaled version
   of a sibling's (measurable: the deviation norm of the additive fit)?
3. Does the shared family reduce the fine-residual error (R) or only the coarse part (C)?

**Bounds to carry over.** Same dataset, vocabulary, split, seed; no new relations or
context features; no keyed interpolation on unseen values; the saturated design must not
be used as a predictor; every comparison at matched effective df; a null result closes
the additive-knowledge line.

## Alternative (only if the primary is blocked): fine-residual as its own supervision

R accounts for 66–87 % of the squared error and is explained at only 0.05–0.22 EV by
every family tested, with the sole reproducible edge belonging to the neural joint model
(+0.035 to +0.089 skill over the additive R component, at the edge of the practical
0.02–0.03 logD reference). A dedicated study of R — including whether R is predictable
at all beyond label noise and whether the Q2 threshold construction injects structure
into R — would settle whether the remaining gap is a supervision-resolution question
rather than a structural-knowledge question. It is the alternative because it changes
what we think the target is, not what the model is, and because the current evidence for
a joint-computation advantage on R is only borderline.

## Not proposed

Bigger independent function spaces, deeper additive variants, relation/pair modules, and
any interaction search. This round found no held-out gain from joint cross-column
computation over the best additive model, and a clear loss from richer independent
functions; proposing more of either would be an unmotivated capacity increase.

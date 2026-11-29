# NEXT_DIRECTION — after Structural Knowledge Transfer Validation v0

Round `structural-knowledge-transfer-validation-v0` (predecessor commit `54714e9e`).

## What this round settles

The frozen structural-count representation plus independent additive structural functions
has now been tested at the one thing it was supposed to be good for: sharing knowledge
between real, semantically related structures when a structure lacks training support.
The answer is negative at the level that matters. Real semantics do not beat the
independent arm, do not beat support-only shrinkage, and do not beat a
support/topology-matched random permutation on held-out prediction. The low-support
contribution that the shared prior produces is real and slightly more useful than a random
one, but the coarse-parent part carries all of that signal (the fine attribute-graph part
dilutes it), and the effect is ~0.015 gain per affected molecule with no global RMSE
improvement and no consistency across folds. COLD exposure is structurally limited
(0/1/2 types, 20 molecules), so that specific question remains unresolved — but it cannot
rescue a global result that is already slightly worse than the independent baseline.

Combined with the predecessor rounds (capacity far above need, training interpolation
without transfer, support fragments of 3–20 scaffolds per FULL type, no benefit from more
knots, joint products or global calibration), the current line of work has reached a
coherent stopping point.

## Decision

**Pause the frozen-count / independent-additive structural knowledge route.** Do not spend
another round on sharing weights, similarity matrices, support thresholds, knots, basis
richness, extra relational features or joint additive terms for this representation. The
evidence is that the limitation is not the sharing prior — it is that a per-structure
scalar function is not identifiable from graph-level supervision when the structure is
observed in only a handful of scaffolds, and a semantic prior can only redistribute an
unidentifiable quantity, not identify it.

## Return to the original goal

The long-term goal is: *discover structural objects that recur across graphs and learn
structural knowledge that can be understood, accumulated, shared, transferred and used for
prediction — while keeping the real structural objects and their instance organisation.*

This round's negative result points at a missing ingredient that is not model capacity:
**object-level identification**. The next work should ask how to obtain evidence about a
structural object's role from the way it occurs in real instances, rather than how to
smooth its scalar function.

Three directions that stay inside the original goal and do not repeat the stopped route:

1. **Define and measure the identification target before any model.**
   For a set of real structural objects (the frozen FULL types are adequate), quantify how
   much of an object's contribution can be identified from the available supervision: e.g.
   resample the fitting molecules, re-estimate the object's contribution with the same
   frozen machinery, and measure the stability of its sign and amplitude; or measure how
   much of the object's total label association is shared with its co-occurring objects.
   This is a measurement round, not a new model, and its output is a coverage criterion
   (how many instances per object are needed before "knowledge" about it can even be
   claimed). Predecessor assets already contain the needed ingredients (instance caches,
   MMP/attachment pairs, scaffold folds, the exact ablation/closure machinery).

2. **Use instance organisation as the supervision source.**
   The repository already builds real molecule pairs that isolate a local structural change
   (MMP cores, attachment events, structural neighbours). Instead of asking a graph-level
   model to infer per-structure effects, ask whether the *difference* between two instances
   can be attributed to the objects that actually differ, with the same exact structural
   vocabulary and no new descriptors. If object-level differences are not identifiable even
   under matched-instance contrasts, that is a stronger and more useful negative result
   than another sharing variant.

3. **Make transfer a declared property of the object, not of the kernel.**
   When an object is held out, state in advance what "the knowledge transferred" would mean:
   which instances carry the object, what prediction change is expected, and what practical
   threshold (logD units) counts as success. The frozen ablation/closure instrument from
   this round can measure it without refitting. A round that cannot reach the pre-declared
   coverage should be reported as inconclusive rather than tuned.

## What to keep from this line

* The frozen CHECK design, the 3 scaffold folds, the exact canonical keys and the
  label-free semantic descriptors (they are correct objects; the sharing experiment failed,
  not the object identification).
* The kernel/ridge harness with exact additive closure and the fixed feature-ablation
  instrument; they are the right measurement tools for any future object-level claim.
* The negative results themselves: `SEMANTIC_PRIOR_UNSUPPORTED`,
  `LOCAL_TRANSFER_WITHOUT_GLOBAL_GAIN`, `COARSE_FAMILY_SHARING_ONLY`,
  `COLD_TRANSFER_SUPPORT_LIMITED`. A future proposal that re-enters this space must explain
  why it is not a re-parameterisation of the same unidentifiable quantity.

## Do not do

* Do not add knots, richer bases, joint/relational cross terms, or more complex additive
  models on the same 1529 frozen columns.
* Do not search new support weights, sharing weights, similarity kernels or support
  thresholds.
* Do not claim that "structural knowledge transfer" is impossible in general; this round
  only shows that one pre-registered semantic prior on one frozen count representation has
  no predictive value.
* Do not use Test or repeated D_check tuning to reverse the decision.

## Stop rule for the next step

One focused identification/measurement round. If object-level quantities (sign, amplitude,
or an instance-level contrast effect) cannot be shown to be stable across resamples under
matched-instance supervision, stop the count-based structural knowledge route entirely and
re-plan from the graph-representation side instead of continuing to refine this one.

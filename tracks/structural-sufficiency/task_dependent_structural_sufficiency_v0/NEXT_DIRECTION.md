# NEXT DIRECTION — TDSS-v0

## Main direction: separate structural computation from capacity/optimisation at fine resolution

**Why this follows from the round.** The clearest result is a resolution-dependent MLP−ADD
skill gap (D_check +0.057 Q2 → +0.092 CONT; Valid +0.049 → +0.120), but ADD also underfits
every target (D_fit native MSE 0.281 CONT vs 0.084 MLP), has 15× fewer parameters, and
compresses prediction amplitude. The observed gap therefore cannot yet be attributed to
independent additive structural computation rather than capacity or optimisation. This is the
main unresolved threat (label F), and it is a prerequisite for any mechanism claim about
structure knowledge.

**Frozen question.** At Q2 and CONT, with the same D_fit rows, frozen CHECK vocabulary,
targets, batch order and 240-epoch horizon, does a *capacity- and optimisation-matched*
additive model close the gap to MLP on held-out D_check?

**Design sketch (one small, pre-registered experiment).**

* Keep the additive form and the frozen 1529-column input; increase only the additive basis
  capacity (e.g. more knots per active column or a fixed-width shared knot bank) until D_fit
  native MSE is within a pre-declared band of the MLP arm's D_fit MSE.
* Train on Q2 and CONT only (the two ends), same seed, same batch order, same target
  standardisation.
* Primary: D_check native-target skill gap and *raw-logD* RMSE/MAE; secondary: same-Q4
  direction accuracy and amplitude ratio. Official Valid remains the selection split.
* Success criterion: if the matched additive model removes most of the CONT−Q2 interaction,
  the precision dependence is a capacity/optimisation effect; if the interaction survives,
  independent additive computation is a genuine limit at fine resolution.
* Stop rule: no hyper-parameter scan beyond the pre-declared capacity ladder; if no rung
  reaches the fit band, report `CAPACITY_MATCH_NOT_ACHIEVED` and stop.

This is not a new complex architecture. It is the smallest control needed to make the
round's central contrast interpretable.

## Alternative direction: resolution-matched HIV replication

If new HIV training is authorised, repeat only the two-end manipulation (Q2 vs CONT) with
ADD and MLP on the frozen HIV split, using a binary target derived from the same labelling
rule as HIV and a continuous proxy where available. The question is whether the *direction*
of the resolution interaction transfers across tasks, not whether Lipo explains HIV biology.
This is lower priority because it adds a cross-dataset comparison before the within-Lipo
capacity confound is resolved.

## Not proposed

No new attention/relation module, no new vocabulary, no additional seeds in this round, and
no threshold/class expansion to search for a more favourable trend. The local-resolution
failure should first be measured with the existing probes (MMP and count-neighbour pairs)
rather than addressed by a larger model.

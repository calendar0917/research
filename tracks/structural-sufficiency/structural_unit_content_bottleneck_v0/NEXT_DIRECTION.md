# NEXT_DIRECTION — SUCB-v0

Route labels: **I (content parameterisation limited)**, **II (vocabulary
truncation limited)**, **VI (unresolved low-dimensional projection / reader)**.
Not III (structural-unit limitation): the truncation-free bag is within 0.037
check RMSE of shallow recursive L0–L2 (0.011 under equal-weight kernels).
Not IV: local composition shows no increment beyond the broader seen vocabulary.

## What is now settled

1. The 1431-type basic inventory carries strong predictive signal. Exact counts
   on exactly this inventory reach D_check 0.6878–0.7322, versus 0.8827 for
   `MOTIF-EARLY`; the loss is downstream of the counted inventory.
2. 98.47% of the 65.2% "outside vocabulary" occurrence mass is training-seen
   types (9,545 types); truly unseen types contribute 1.53%. The earlier
   "unseen structures" framing was mostly a vocabulary-selection statement.
3. Keeping all D_fit-seen size-3/4 types improves the ridge by 0.0685 check /
   0.0433 CV / 0.0223 Valid and nearly closes the gap to recursive L0–L2. The
   fixed 795-type vocabulary is a demonstrably costly bottleneck.
4. A free per-type table improves C2 by 0.109 check, so shared content
   parameterisation matters; but it remains 0.042 behind exact counts and is
   worse on Valid. Sharing is not the only limitation.
5. Local composition (exact signatures / vector early-vs-local) shows no
   incremental value once vocabulary coverage is matched; the current content
   path prevents both vector arms from approaching exact counts.

## What to investigate next (not a model specification)

* **Sharing computation without erasing type distinctions.** The evidence
  favours a mechanism that preserves per-type identity where the task needs it,
  while sharing the content mapping elsewhere. The free-table arm is a diagnostic,
  not a proposed final representation; the open question is how to regularise,
  shrink or partially share type-specific content instead of either one shared
  encoder or one independent vector per type.
* **What to keep from the 10,340 seen size-3/4 types.** Coverage, not model
  capacity, is the actionable axis, but A-ALL-NORM shows that blanket retention
  under the same dense reader does not transfer the ridge gain (7× width/params,
  worse check and Valid). The next question is selection/support-aware shrinkage
  of real structures, with an explicit control for capacity.
* **Separate 132-d projection from reader/optimisation.** C-FREE-TABLE changes
  the table, head input and weight-decay targets together. The residual 0.042
  gap to exact counts is not attributable to any one of these; an unresolved
  question is whether the bottleneck is the 132-d local summary, the graph-level
  reader, or optimisation/regularisation of the shared path.
* **Local composition, only after the content path is competitive.** The current
  EARLY/LOCAL vector pair and exact-signature bag do not justify further local
  composition work while both remain far from exact-count readers. A negative
  result here does not rule out composition in a better content representation.

## Constraints to carry forward

* Official Test remains terminal and unread; D_check/Official Valid are
  development evidence.
* Single-seed route decisions; the 0.03/0.04/0.05 margins are exploratory.
* Ridge vocabulary support is D_fit-only but transductive over the full D_fit;
  do not present it as fully independent OOF discovery.
* Do not interpret exact-count performance as a theoretical information lower
  bound, or model-dependent structure effects as chemistry.

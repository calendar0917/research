# NEXT_DIRECTION — one direction only

**Family-level structure functions (FAMILY-FUNCTION v1): move the knowledge unit from a
column to its equivalence class, and require *out-of-family* prediction to carry it.**

## Why this is the single next step

Three facts from this round point at the same defect.

1. The counterfactual is exact and negative for single columns: shifting weight between a
   parent and its children changes a COARSE contribution by a median 0.42 while the family
   total changes by ≤ 1e-6, and the prediction does not move at all (`dz_abs_p95 ≈ 1e-6`).
   The split of a family's effect into "parent" and "child" parts is a convention of the
   optimiser, not an identified quantity.
2. Redundancy is not a corner case: 36 exact duplicate groups, 680 high-correlation pairs,
   11.4% of active columns touched, 85.4% of parent families have uncovered parent mass.
3. The additive model is the weakest arm exactly where local edits matter
   (direction accuracy 0.62 on the molecule-disjoint pool vs 0.92 for XGB-ALL), and the
   attachment-environment probe adds nothing beyond matched marginals (≤1.5% relative BCE,
   below the 2% bar). So neither "more context" nor "more columns" is the missing piece.

If a family's effect is only identified as a total, then the honest knowledge unit is a
function of the family's aggregate, and its value must be demonstrated *outside* the family
that produced it.

## The single experiment

1. **Freeze the equivalence classes.** For every COARSE parent with FULL children, define the
   family bundle `F = {parent} ∪ children`. Keep only families with ≥ 2 members and ≥ 200
   Train molecules. This yields a disjoint partition of the design (no column in two families).
2. **Re-parameterise once.** Replace each family's individual columns by two numbers per
   molecule: the family total `T_F` and the parent share `s_F` (parent count / family total,
   undefined when total = 0). One additive model, same knot recipe, same D_fit / D_check /
   fold protocol. Nothing else changes.
3. **Three pre-registered gates.**
   * *Identifiability*: a read-only counterfactual on the new parameters must leave `f(T_F)`
     invariant under any split between parent and children that preserves `T_F`
     (closure error ≤ 1e-5). Expected to pass by construction — this is the control, not the
     result.
   * *Stability*: family functions must be at least as stable as the single-column functions
     of the current round (shape distance median ≤ 0.095, direction agreement ≥ 0.82 on the
     same three folds). If they are not, the aggregation destroys information and the
     direction stops here.
   * *Out-of-family prediction* (the actual test): fit on D_fit, then predict the sign of
     `Δy` for MMP pairs whose **entire** changed-structure mass lies in families that were
     never used in fitting (held-out families, not held-out molecules). Gate: ≥ 0.60
     direction accuracy with ≥ 100 such pairs, and ≥ 3 pp better than a size-only baseline.
     This is the only gate that cannot be satisfied by re-shuffling attribution.
4. **Reject condition.** If the third gate fails, the conclusion is that structural knowledge
   in this representation is family-local and does not transfer across families; the next
   round should then test a *relational* unit (family pair co-occurrence) rather than a
   per-family one.

## Cost and scope

Reuses the frozen SGA-v1 bundle, the registries, the parent map and the additive recipe.
No new data, no new vocabulary, no GNN. Estimated 3–4 h wall clock and < 2 A100·h on one GPU
(the design is 4408 → ~600 columns, so a full fold sweep is minutes). One seed, three folds,
same bootstrap units (core clusters, scaffold clusters).

## What this direction deliberately does not do

* no new attention or context encoder (the 2B probe says the context margin is empty at this
  support);
* no attempt to rescue single-column attributions by better regularisation;
* no new dataset (Lipo stays the auxiliary check; no ZINC training).

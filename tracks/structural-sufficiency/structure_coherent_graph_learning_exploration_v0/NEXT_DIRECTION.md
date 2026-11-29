# Next direction — after the structure-coherent exploration (v0)

Round `structure-coherent-graph-learning-exploration-v0`. Recommendation derived from the
measured outcomes in `REPORT.md`; all thresholds were fixed in `PROTOCOL.md` §10 before any
model was trained.

---

## 1. The decision in one line

**Close the "pairwise structure-coherent organisation as a feature" line for
`ogbg-mollipo`.** It is not that the machinery failed — the machinery passed every gate — but
that the quantity it measures is not what this task rewards, and three independent arms
(scalar features, role fields, reference experience) each lose to the plain count bag by
0.14–0.25 RMSE while a frozen message-passing baseline is 0.115 RMSE *better* than counts.

## 2. Why this is a real negative and not a bug

Four observations, each with a negative control already in hand:

1. **A-vs-C is null with matched fields and a shared candidate pool.** 0.9479 vs 0.9472
   (D_check) for identical 736-dimensional field lists on `π_A` and `π_C`. If the reader
   cannot separate "maximise atom agreement" from "maximise preserved fragments", the
   distinction does not exist in these pairs: `π_A ≠ π_C` in 5 % of pairs, `corr(C, C-on-π_A)
   = 0.9988`.
2. **Erasure improves the role reader.** `B-ROLE-C-ERASE` 0.8811 vs `B-ROLE-C` 0.9156
   (CI on the MSE difference excludes zero), while predictions move by 0.23 RMSE. Erasure
   strength is 0.2794 relative Frobenius over 874 non-trivial groups — this is a strong
   manipulation whose direction is wrong for the hypothesis.
3. **The reference-similarity ordering that does look better is beaten by counts anyway.**
   Static coherent Top-3 is the best of four rankings (0.146 RMSE better than Morgan, 0.025
   better than BAG) yet 0.29 RMSE worse than the count design, and its convex hull (47–49 %
   coverage, hull excess 0.34–0.40) forbids parity irrespective of weighting.
4. **The branch trigger was a comparator artefact.** −3.69 % vs Morgan but +0.22 % vs the
   count bag and −0.9 pp same-bag accuracy. The rule `ALIGNMENT_TASK_SIGNAL` should be
   amended to require improvement over **BAG** (not only Morgan) and must include the
   same-bag subpopulation, otherwise it will fire on any dataset where fingerprints are weak.

## 3. What would have to be true for a follow-up to be worth GPU hours

Register these as *preconditions*, not as hopes:

* **P1 — the task must be one where fragment identity is provably insufficient.** Concretely:
  there exists a pair of molecules with identical FULL count vectors but different targets,
  and the size of that same-bag/different-label stratum is large enough to measure. In this
  round: 32 same-bag pairs among 134 400, **0** of them non-identical, 5 % of pairs with any
  non-trivial organisation difference. With 701 D_check molecules that stratum is ~35
  molecules, where the paired bootstrap half-width is 0.22–0.27 RMSE
  (`analysis/subgroup_power.json`): only a subpopulation effect larger than ~0.25 RMSE would
  have been visible. The hypothesis is not testable here at any seed count.
* **P2 — the organisation signal must be separable from the count similarity before training.**
  A label-free pre-check: on the same-bag stratum, does the coherent rule order references
  better than the bag rule? Here it orders them 0.9 pp *worse*. Run this check first; it costs
  seconds and would have saved the round's GPU time.
* **P3 — the read-out must not be reference averaging.** Route C's ceiling is the convex hull
  of 12 reference labels; it was reached at 47 % coverage. Any reference-experience design on
  this dataset needs ≥ 20 references per query or a residual head, neither of which this
  protocol allowed.

If P1 is false (as here), the honest move is to stop rather than to search for a
representation that passes an ever-weaker bar.

## 4. If the line is reopened, the specific experiment to run

Not "more arms". One experiment that discriminates the surviving hypothesis — *GNNs use
organisation in a way that pairwise fragment preservation does not capture*:

1. Take the frozen GINE-CONT checkpoint and the count-only MLP.
2. Freeze both, and measure their prediction sensitivity to an organisation-only perturbation:
   for each molecule, rewire bonds while preserving (a) the FULL count vector exactly and
   (b) atom attributes. A model that uses organisation must change its prediction; a model
   that reads only counts cannot. This is a *test of the representation gap itself* and needs
   no training, only inference on ~500 D_check molecules.
3. Only if the GNN is sensitive and the count model is not, ask what local object carries the
   sensitivity (2-hop neighbourhood counts, ring-membership patterns, …) and register *that*
   object — with an erasure positive control and ≥ 3 seeds; the measured 3-seed spread is
   0.003 RMSE for the count reader and 0.011–0.022 for the reference families, so effects
   below ~0.03 need a paired within-seed design.

## 5. Protocol lessons for this track (apply to the next round's freeze)

1. **Scale the ridge grid to the design dimension.** A frozen grid of λ ≤ 0.1 on 1529
   standardised columns is an under-regularised regime; the fact that it was frozen made the
   registered numbers uninformative (D_check 1.33 vs 0.77 at λ = 300). Freeze the grid as
   `λ ∈ {1e-3, 1e-2, 1e-1, 1, 10, 100, 1000} · n_features/n_rows` instead of absolute values.
2. **Register erasure *and* a positive control.** A null erasure result is only interpretable
   next to a manipulation that is known to hurt (e.g. permuting role fields across landmarks,
   or erasing the count bag itself). This round measured erasure strength but had no arm in
   which erasure was expected to hurt.
3. **Put the label-free separability check before the branch.** `π_A` vs `π_C` agreement, the
   same-bag stratum size and the same-bag ranking accuracy took 8 s to compute and predicted
   every downstream null.
4. **Report seed spread for every family, not just the champion.** The post-hoc 3-seed
   replicas (0.003 for the count reader, 0.011–0.022 for the reference families) changed the
   interpretation of two results in this round — the A-vs-C null survived, the erasure effect
   shrank to the noise scale. A single-seed round cannot make either statement, so a 3-seed
   replicate of 3–4 sentinel arms (≈ 10 GPU-minutes) should be part of the protocol, not an
   afterthought. Note also that a 0.031 difference between *different implementations* of the
   same design is not seed noise; cross-implementation differences must be measured
   separately.
5. **Keep the deliverables that worked.** The frozen occurrence/traceability audits, the
   exhaustive small-graph optimality audit, the shared candidate pool, and the
   permutation-invariance suite are reusable and cheap; carry them forward unchanged.

## 6. Where the value of this round actually landed

* A verified, reusable **structure-matching substrate**: real occurrences, exact legality,
  permutation-invariant canonicalisation, one shared pool, 7.5 pairs/cpu-s, 134 k pairs in
  217 s, 0 timeouts, within ~1 % of exhaustive optimum on audited graphs.
* A **quantified negative** for the track's central premise on Lipo: organisation, as
  measurable by pairwise fragment-preserving matching, is worth ≤ 0 RMSE over counts, and the
  representation gap to message passing (0.115) is untouched.
* A **discriminating diagnostic** (same-bag ranking accuracy + erasure direction) that any
  future round in this track should run before committing compute.

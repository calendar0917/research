# NEXT DIRECTION

Round outcome: `COMPOSITION_UNRESOLVED` + `NO_JUSTIFIED_NEW_MODEL`. The round closed the
composition question for *count-level product items* on `ogbg-mollipo`: B/E/F are positionally
nested (`n_B_extended = n_E`, `#(B with F) = n_F`, H determined by the marginals), a matched
co-occurrence control is indistinguishable from true containment, and a fixed additive surrogate
of the same 1529 design columns already reaches D_check fidelity 0.547 against the frozen MLP
(0.743 y-RMSE) — i.e. most of what the MLP knows is expressible additively.

So the open question is no longer "does composition exist" but **"where exactly does additivity
fail, and is that failure a small, nameable set of structural columns?"**.

---

## Primary direction — Structural nonlinearity localisation v0

**One-line claim to test.** The frozen MLP's advantage over ADD-NORM is carried by a small number
of design columns whose logD response is genuinely non-monotone (knots), not by interactions
between columns.

**Why this is the right next step.**
* It follows directly from §7: support-RMS P-ADD at λ = 0.02 nearly closes the gap. If the residual
  gap lives in a few columns, that is a *chemical* statement (which substructures have a curved
  logD response) rather than an architectural one.
* It is purely diagnostic. No new network, no new dataset, no Test use, no vocabulary change.
* It produces a ranking that is falsifiable with the existing assets in < 60 min CPU.

**Design (all D_fit-only fitting and selection; D_check only for the final read-out).**
1. For each of the 1529 frozen design columns `s`, fit two nested surrogates on D_fit:
   `M0(s)` = support-RMS piecewise basis **without** the four knots on `s` (linear in `s`, knots on
   all other columns unchanged), and `M1(s)` = the full basis. Use the same λ = 0.02 and the same
   scaffold-grouped 5-fold CV split as this round (frozen in config).
2. `Δ(s) = CV-RMSE(M0) − CV-RMSE(M1)` on D_fit. Rank by `Δ(s)`. Report the top 25 columns with
   their decoded canonical keys and their chemical reading.
3. **Pre-registered prediction**: the top-ranked columns are not B, E or F. If B, E or F are in the
   top 10, the composition story survives in a different form and this direction is revised.
4. **Second prediction**: the columns with the largest `Δ(s)` are those whose D_fit support is
   concentrated in the acid/ester regime (i.e. their nonzero entries co-occur with `n_F = 1`).
   Test with a support-weighted correlation between `Δ(s)` and the fraction of `s`'s nonzero D_fit
   molecules that carry F.
5. **Aggregation**: fit one surrogate that keeps knots only on the top-`k` columns, `k ∈ {0, 5,
   10, 25, 50}`, again CV-selected on D_fit. Report the frontier of CV-RMSE vs `k`. A steep
   frontier (most of the gain at small `k`) is the positive result.

**Falsification / stop conditions.**
* If `Δ(s)` is flat (max `Δ(s) < 2×` the CV noise across folds), stop: additivity failure is
  distributed, no column-level explanation, and the direction is dead.
* If the frontier needs `k > 100` to recover half the P-ADD→MLP fidelity gap, stop: the failure is
  high-dimensional and the honest conclusion is "the MLP's advantage is not localisable".
* If the top columns are dominated by size terms or by columns with < 30 D_fit nonzero entries,
  stop: the ranking is support-driven, not chemistry-driven.
* If the surrogate with `k = 25` matches the full 6932-column surrogate on D_check fidelity
  (within 0.01 RMSE), that is a *positive* result and the deliverable is the 25-column list plus a
  chemical reading of each.

**Budget.** ≤ 90 min CPU, 0 GPU, no new data, no remote jobs. Output: `PROTOCOL.md`,
`analysis/nonlinearity_ranking.csv`, `analysis/knot_frontier.json`, ≤ 3 figures, `REPORT.md`.
Risk: the nested fits are 1529 × 2 ridge solves on a reusable eigendecomposition — the machinery
already exists in `code/skc_common.py` (`ridge_system` / `ridge_fit_system`), so this is
mechanical. Memory is bounded by the same 6932-column basis used here.

**What this direction deliberately does not do.** No new model class, no interaction search, no
FAMILY-FUNCTION, no MMP, no Test-based selection, no HIV transfer.

---

## Optional backup — Instance-coverage encoder probe

Only if the primary fails its stop conditions *and* there is budget left.

**Claim.** The instance organisation that §9 shows exists for generic relations (2–3 L instances
can share one S; coverage is not count-determined) is usable by a model that consumes *instance
sets*, not counts.

**Design.** Replace each design column `s` with three predictors: `n_s`, `distinct-covered_s`,
`max-multiplicity_s` (all integer, all derived from the same enumeration). Fit the *same*
support-RMS ridge surrogate with these three features per column for ≤ 25 columns (the ones with
the largest D_fit coverage variance). Compare D_check fidelity and y-RMSE against the count-only
surrogate **with the same number of parameters** (so the comparison is not capacity).

**Why it is only a backup.** It edges toward a new representation, and this round's §8 result
(CONTAIN ≈ COOCCUR) is weak evidence that instance structure will not help. It also needs care to
avoid the "equal parameters" trap. It stays count-level and ridge-only, so it does not violate the
current round's forbiddens, but it is a representation change and should be its own round.

**Stop condition.** If the 3-feature replacement does not beat the count-only surrogate by > 0.01
RMSE on D_check fidelity with equal parameter counts, close the instance-organisation line for
`ogbg-mollipo` entirely.

---

## What not to do next

* Do **not** build a composition/interaction architecture on the strength of §7 alone: the
  surrogate that matched the MLP was additive.
* Do **not** re-run the containment probe with more relations: 11 usable relations gave a
  0.0019 RMSE effect, and the anchor is structurally degenerate, so more relations buy nothing.
* Do **not** treat H10 (19 / 38 / 5 molecules, +0.98 / +0.48 / +0.24 MSE change on
  D_check / D_fit / Valid) as a finding yet. The sign replicates on all three populations but the
  support is tiny. It is a hypothesis with a specific, testable form: *extension without the acid
  edge is where the MLP's nonlinearity lives*. The primary direction tests exactly that at column
  level, and the per-column support fraction in step 4 is the direct test.

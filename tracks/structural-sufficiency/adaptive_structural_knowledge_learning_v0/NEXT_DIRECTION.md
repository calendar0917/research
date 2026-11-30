# NEXT_DIRECTION — after ASKL-v0

Written against `REPORT.md` in this directory. Everything here is a proposal, not a
result. The round's decisive evidence is:

* the frozen inventory is sufficient (`A-ALL ≈ A-CORE` on both tasks);
* explicit L2 on the structure columns is the only intervention that improved
  **both** D_check and Official Valid on **both** tasks;
* the identifiable conditional-detail parameterisation beats its same-information
  RAW twin on both tasks and both seeds (HIV), but never beats the L2 champion;
* resolution schedules, task-selected detail budgets and pair supervision add
  nothing measurable.

That pattern says the binding constraint is the **estimation of the structural
coefficient block**, not the amount or resolution of structural knowledge. The
next round should attack that directly and cheaply.

---

## 1. Is the L2 gain variance reduction, or identifiability? (highest value)

The B-RAW vs B-DETAIL result proves that collinearity *inside* the design
(`W_C + W_M + W_F` is only identified up to within-family shifts) changes what the
model learns, at identical information and identical initial function. The L2 gain
could be the same phenomenon seen from the other side: a penalty on collinear
columns is an implicit reparameterisation.

**Design (2×2, all on the existing frozen assets, ~1 GPU-h).**
Factor A: parameterisation ∈ {collinear flat (`W_C, W_M, W_F`), identifiable
(`W_C, r_M, r_F`)}. Factor B: penalty ∈ {none, L2 0.0015 on all structure
columns}. Four arms per dataset, seed 0, frozen recipe/epochs.

**Pre-declared prediction.** If identifiability is the mechanism, the identifiable
no-penalty arm should already capture most of the L2 gain, and adding L2 on top
should add little (`identifiable+none ≈ identifiable+L2 > collinear+L2 >
collinear+none`). If it is variance, `collinear+L2 ≈ identifiable+L2` and the
parameterisation only matters at the RAW end.

**Gate.** A `PARAMETERISATION_NOT_IDENTIFIABILITY` route label requires
`identifiable+none − collinear+none` ≥ half of `collinear+L2 − collinear+none` on
both datasets with the same sign on Official Valid.

## 2. Replace the binary detail budget by a per-type shrinkage

11.3 asks "which fine identities deserve their own coordinate" with a hard
`K = n/2` cut. The frozen refinement cases show the utility is strongly
type-specific and mixed in sign, which a binary cut throws away. A continuous
version is cheaper and better posed: give each fit-visible fine type a
multiplicative gate `g_f ∈ [0,1]` on its detail coordinate, with an L1 (or
horseshoe) penalty on `g`, and read the fitted gates out as the budget.

**Design.** One B-DETAIL model per dataset, 2 penalty strengths, seed 0; report the
gate distribution, the implied effective number of detail coordinates, and paired
contrasts against B-DETAIL and against the 11.3 binary arms (if those land
positive). No epoch search, no threshold sweep.

**Kill criterion.** If the gates concentrate at 1 (no sparsity) or the paired
contrast against B-DETAIL has the wrong sign on Official Valid, the per-type budget
line is closed for good.

## 3. The HIV fitting window is the real anomaly

HIV check AUC peaks at epoch 1–2 for every unpenalised arm and decays by ~0.06
within 20 epochs, while Lipo is stable from epoch 30. That is not just overfitting
in the usual sense: the frozen inventory is fixed, the model is small, and the
decay is monotone. Two cheap tests:

1. **Annealed L2**: keep L2 small for the first epochs and raise it later (or the
   reverse), to see whether the peak can be moved later without losing the early
   value. This distinguishes "L2 helps by slowing memorisation" from "L2 helps by
   shrinking a specific subspace".
2. **Replicate at 5× the epoch budget** with early stopping on a *third* scaffold
   fold of D_fit (not D_check), to check the L2 gain is not an artefact of the
   50-epoch budget interacting with the cosine schedule.

**Gate.** Only promote if the annealed/early-stopped variant beats A-CORE-L2 on
D_check *and* is not worse on Official Valid.

## 4. Close or confirm the multi-resolution line with one light schedule

The ERASE control shows that the RESOLUTION-vs-ERASE contrast is a retained-mass
contrast (0.90 vs 0.71), so the current design cannot separate "granularity helps"
from "removing structure hurts". One run settles it: a schedule with retained mass
**0.97** (state probabilities 0.70/0.27/0.03, i.e. almost no coarsening). If the
light schedule still shows no gain over B-DETAIL, the line is closed; if it does,
the effect is a small-perturbation regulariser rather than a resolution mechanism.

**Cost.** One arm per dataset (~25 min GPU total). Do this before any larger
multi-resolution study.

## 5. What not to do again

* Do not expand the inventory or add capacity: `A-ALL ≈ A-CORE`, and the 10.9M B
  arms never lead. Any future round that reports a gain from more columns or a
  bigger head should be treated as suspect unless it also reports the
  A-CORE-L2 baseline.
* Do not use structural dropout as a regulariser (both tasks clearly worse, and it
  removes real mass).
* Do not add pair/comparison objectives on these two tasks; REAL ≈ POINT and NULL
  is worse, so the objective only transmits pair quality. If comparison
  supervision is revisited, it needs a task where the *contrast* is the label
  (e.g. matched molecular pairs with measured Δ), not a side loss.
* Do not treat OPEN>CLOSED on Lipo as evidence for coarse fallback: HIV disagrees
  in sign, and the affected mass is 1–3 %.
* Do not select on D_check alone, and do not assume the check gain is an upper
  bound on the real gain: on Lipo the L2 gain is −0.026 RMSE on D_check but
  −0.057 on Official Valid (i.e. *larger* out of split), while on HIV the
  inventory contrast flips sign in AP between the two splits. Report both, and
  prefer mechanisms whose sign agrees on both.

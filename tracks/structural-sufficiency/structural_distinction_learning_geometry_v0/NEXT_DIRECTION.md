# NEXT_DIRECTION — after SDLG-v0

## What the evidence now supports

1. **Reliable base:** an exact-count single reader over a real, fit-visible
   structural inventory with an explicit first-layer L2. HIV: frozen CORE
   inventory; Lipo: primitives + full fit-visible FULL inventory. No new
   mechanism is needed to reach the current best single-model numbers.
2. **RAW/DETAIL:** the historical RAW comparison was invalid. After repair,
   DETAIL has no cross-task advantage. Lipo's old gain is withdrawn; HIV keeps
   only a weak, non-confirmed early-epoch direction.
3. **Coarse-family sharing is not the right prior.** A trace-matched,
   spectrum-matched distinction/common prior along real coarse-parent families
   did not beat plain L2, and on HIV was worse than matched random families.
   On Lipo, real families were slightly better than random but still not better
   than L2. The group mechanism was correctly implemented and strongly
   intervened, so this is a substantive negative rather than an engineering
   failure.

## What not to do next

- Do not scan λ, the 3:1 ratio, family size cut-offs or alternative coarse
  projections for this prior. The pre-defined test was negative.
- Do not resume multi-resolution schedule / parameterisation scans as a route to
  performance. The one plausible historical gain was an execution confound.
- Do not add GNNs, message passing, teachers, distillation, ensembles or residual
  correction.
- Do not reinterpret weight rows or family means as chemical properties.

## Recommended next phase: learnability and supervision of distinctions

The remaining question is not whether to *smooth* real families, but whether the
within-family distinctions can be *learned and predicted* with suitable
supervision. Concrete pre-registered questions for the next short round:

1. **Is within-family contrast predictable from structure alone?** Freeze the
   Lipo A-ALL-L2 model and measure how much of the per-molecule response
   difference between same-coarse-parent FULL types is explained by a
   label-free linear map of their exact-count features. Use scaffold-held-out
   D_check only; no new capacity on the predictive path.
2. **Does supervision at the distinction level beat plain L2?** Compare the
   same base reader with (a) plain L2, (b) an auxiliary *prediction* target built
   from observed within-family response differences in D_fit, and (c) a
   permutation control with identical target statistics. This changes only the
   training signal, not the model class or inference.
3. **Support-conditioned learnability.** For the HIV CORE inventory, stratify
   the same question by D_fit scaffold support and test whether any gain survives
   in the 3–15 support range, where the previous prior was weakest.
4. **Task-dependence.** Replicate the two strongest single models
   (HIV CORE-L2, Lipo ALL-L2) under the corrected execution entry before adding
   any new signal, so future comparisons inherit a verified baseline.

Success criteria should be pre-registered as paired scaffold-bootstrap gains over
the exact same base model, with a NULL arm that changes only the supervision
assignment. If distinctions are not learnable beyond noise, the route should move
from "structure learning" to "what supervision makes structural distinctions
identifiable", rather than to more architectural complexity.

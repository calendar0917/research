# Next direction — LSCF-v0

Status: single-seed feasibility round. See `REPORT.md` and
`analysis/branch_decisions.json` for the frozen decision rules and the actual
numbers (this file records the research consequence, not a new protocol).

## What this round establishes

1. **Scalar local response is not free.** On frozen GINE states, replacing
   `f(mean_v h_v)` with `mean_v f(h_v)` loses a large amount of D_check accuracy;
   the matched end-to-end pair reproduces the same direction. The predictive
   content of those states is carried by a globally pooled nonlinear
   combination, not by an independent per-atom scalar.
2. **The same ordering holds without message passing.** The frozen and
   end-to-end R2 pairs show the same POST > LOCAL direction (magnitude from the
   actual reports), so message passing is not what creates the gap.
3. **Real basic-structure content has a small positive signal, but local
   composition did not beat the matched bag-order control.** `MOTIF-LOCAL` is
   slightly better than `PRIMITIVE-LOCAL` on D_check, but `MOTIF-EARLY` is
   better than `MOTIF-LOCAL`. All three are far from `P-COUNT`.
4. **The frozen FULL size-3/4 inventory is sparse in coverage terms:** about
   65% of real size-3/4 occurrences in the allowed rows are outside the frozen
   vocabulary, and ~9%/11% of D_check/Valid roots have a complete local
   composition signature never seen in D_fit. Individual motif types are
   D_fit-seen by construction; the novelty is compositional.

## What NOT to do next

* Do not "fix" this by enlarging GINE or adding message passing; GINE was only a
  diagnostic. A GINE result is not evidence about our discovered structures.
* Do not add a graph-level bypass or graph-scalar features to rescue
  MOTIF-LOCAL: that would erase the scientific question of §6/§9.
* Do not scan K=2/8/16/32 or add disentanglement losses on a single weak seed.
* Do not call the exact per-root decomposition a chemical explanation.

## Recommended next research move (one option at a time)

**Option 1 (preferred if the structure route is kept): content function, not
new relations.** Hold the bag-order comparison fixed and improve the *shared
content function* on the same inventory: e.g. a slightly deeper deterministic
descriptor encoder, or learning on a denser D_fit vocabulary support without
using D_check. The test remains `MOTIF-EARLY` vs the same inventory with a
nonlinear pooled content readout; only claim composition if the matched LOCAL
arm wins after the content function is no longer the bottleneck.

**Option 2: diagnose why EARLY wins.** The EARLY bag is a shared content
encoder over rooted descriptors with a global mean. Determine whether the loss
of LOCAL comes from (a) root-level nonlinearity destroying additive signal,
(b) the root-addressing/weighting scheme, or (c) the pooling of many weak
per-root signals. This is a controlled linear/quadratic decomposition, not a new
architecture.

**Option 3 (if the goal shifts back to prediction): use real structures as a
statistical basis, not as a computation graph.** Phase E confirms that the
recursive-key bag is far stronger than the shallow FULL+COARSE bag under a fair
ridge protocol (`analysis/recursive_key_control.csv`). That is evidence about
identity depth, not about local composition. If the next round needs a strong
baseline, build on the recursive-key representation and keep the structure
question as a separate diagnostic.

Do not start more than one of these without a new frozen protocol.

# Next direction

Round `structural-representation-sufficiency-reconstruction-v0`. The recommendation below is
derived only from this round's observations. It is deliberately *not* "a bigger model".

## Main direction — contextualise the *selected* occurrence, not the dictionary

**Observation that forces it.** In this round the frozen FULL dictionary reached 98.5 % atom and
95.4 % bond coverage of every molecule, the sparse cover reconstructed all 4200 graphs exactly at
0.204× the atom-record cost with edge multiplicity 0.98, and yet the *only* structural
information that the complete count vector demonstrably loses is exactly the **sharing
structure between two occurrences** — an S instance lying in two L instances (the `K2` union
types that are not in the vocabulary: 9, 78, 14, 8, 2 incidences) — plus 32 count-identical
pairs that differ only in which unlisted 3–4-node subgraph exists. Everything else the counts
appear to lose, they already recover (344/344, 341/355, 3082/3082 of `K2` from listed union
types).

**Concrete next round.** Keep the frozen dictionary and the frozen CHECK MLP. Change only the
*object*: represent a molecule by its CODE-COVER occurrence set, and for every selected
occurrence attach an explicit, label-blind **occurrence context profile** computed from the real
graph — which slots carry external bonds, the bond type and neighbour degree at each port,
whether the occurrence lies in a ring system, and, for the (at most a few) slots shared with
another selected occurrence, the identity of the sharing partner's motif. Freeze the profile
definition before any training. Then evaluate, at matched input width and with the identical
training recipe, three inputs: (i) the frozen count input, (ii) the count input plus the
*aggregated* context profile (so the test is about the object, not the architecture), (iii) the
count input plus a matched null profile of the same dimension and sparsity. All construction,
folding and selection stay D_fit-only and label-blind, and the arm comparison must use the
paired scaffold bootstrap already used in this track.

**Why this is not PSCD again.** PSCD learned its own dictionary by graph BPE and evaluated a
*self-contained* port reader on a compressed code; its deficit was the frequency-driven
abstraction of the primitive itself (`+0.232` MAE vs raw). Here the dictionary is frozen,
verified and label-blind, the code is a *near-disjoint* cover rather than a learned
tokenisation, and the question is narrower: does the per-occurrence boundary context that the
cover already contains carry task value beyond the counts and beyond a matched null? A negative
answer is cheap and closes the "occurrence object" line for good; a positive answer gives a
readout-ready structural object with a measured 4.9× smaller record.

**Pre-registered acceptance.** Promote only if the context arm beats *both* the count arm and the
matched null on official Valid with a paired scaffold-bootstrap interval excluding zero, and if
the gain is not concentrated in fewer than ~20 molecules. Otherwise record the negative and stop
the occurrence-object line.

## Alternative (one only) — repair the vocabulary where the round found the hole

**Observation.** All 32 count-identical pairs and **101 of the 111** residual union incidences come
from 4-node types that are *in the frozen enumeration family* but below the vocabulary
document-frequency threshold (`IN_FAMILY_NOT_IN_VOCAB`: 9 for 104→145, 14 for 0→90, 78 for
216→280); the other 10 are 5-node non-cycle unions the family cannot represent at all
(`OUTSIDE_ENUM_FAMILY`: 8 for 690→818, 2 for 0→90).

**Cheap backup round.** Add exactly those unlisted 4-node types that appear in a D_fit
structure-only criterion (no labels), keeping the frozen count construction and the existing
ADD/MLP readouts, and re-measure: does the count representation become injective on the 32
pairs, and does the *task* error move? Expected value is low — the empirical collision floor is
0.013 RMSE and the biggest residual has 23 D_fit molecules — so this should be run only if the
main direction is blocked, and it must be reported as a vocabulary repair, not as a modelling
result.

## Do not do

No new GNN/attention/relation module, no re-discovery of a dictionary by BPE, no
task-driven dictionary objective, no MMP expansion, no knot localisation, no multi-seed
architecture search. Nothing in this round supports any of them.

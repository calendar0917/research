# Structural Representation Sufficiency & Reconstruction v0 — PROTOCOL

Round `structural-representation-sufficiency-reconstruction-v0` · seed 0 · predecessor
`structural-knowledge-composition-v0` @ `a5ec1c16` · dataset `ogbg-mollipo` only.

This document is the protocol of record for the round: the frozen configuration is
`configs/frozen.json`, written before any phase script was run for the reported numbers.
It is a representation-audit round, not an architecture round.

## 1. Question

The frequent-attributed-subgraph count representation is a fixed dictionary plus
`count/sqrt(N)` plus two size terms. Which real structural composition information does it
omit, which of the apparently omitted information is in fact recoverable from the larger
structures that *are* in the dictionary, and can a lossless composition code be built from
the same dictionary at a defensible cost?

## 2. Assets (frozen, reused, never re-derived)

| asset | role |
|---|---|
| `usk/data/lipo_design_cf_fitvocab_v1.npz` | CHECK design, 411 COARSE + 1116 FULL + 2 size = 1529 |
| `usk/data/internal_splits.npz` | D_fit 2659 / D_check 701 (a partition of official Train) |
| `msds_enum.py` | real instances of size-2/3/4 connected induced subgraphs and chordless 5/6-cycles |
| `skc_common.py` | loader, exact integer count recovery, frozen NORM design, frozen predictions |
| `skc/analysis/instance_relations*.json`, `composition_candidates.json` | historical relation records and the 11 usable containment relations |
| `skr/runs/lipo/check/*` | frozen ADD-NORM / MLP-NORM / XGB-NORM / SIZE-ONLY predictions |

D_fit / D_check labels are `INTERNAL_CHECK` history, not a clean blind test. Official Test is
`EXPOSED_DEVELOPMENT_TEST`: it may be reported, never used for a decision. The historical
scaffold overlap warning for Lipo stands and is not repaired.

## 3. Phase 0 — correctness (gates only)

Atoms: 9 OGB fields; bonds: 3 fields; physical bonds deduplicated by `(min,max)`; integer
counts recovered by `round(value*sqrt(N))`; `count/sqrt(N)` must reproduce the frozen design
exactly; every frozen structure column's count must equal an independent re-enumeration;
every focal relation is resolved by **canonical attributed key**, columns are only locators.

## 4. Phase 1A — collisions and the finite-sample error floor

Three identities per molecule: **G-FULL** (full attributed graph isomorphism), **R0-COUNT**
(the 1527 integer counts), **R0-MODEL** (`n_atoms, n_bonds` + the counts) and the realised
float design row. WL hashes bucket; isomorphism decides; hash equality is never an
isomorphism claim. For every group `C` of identical model inputs the empirical floor is
`RMSE_floor = sqrt(sum_C SSE_C / n)` with `SSE_C` around `mean_y_C`, decomposed into
within-graph-identity label variation and the extra error of merging distinct graphs.
Finite-sample only; never called Bayes error. Nearest-neighbour pairs (identical `n_atoms`,
structure-block L2-normalised distance, labels never used for selection, no molecule reuse,
≤ 20 pairs per pool) are reported as cases, not as proof.

## 5. Phase 1B — is the organisation already in the counts?

For S → L (real induced containment), `m(s) = #{l : s ⊂ l}`, `K_j = sum_s C(m(s), j)`,
`covered = sum_s 1[m(s)>0]`, `covered = K1 - K2 + K3 - K4`. Every `(s, {l_1..l_j})` union is
canonicalised at the relation granularity. A union type `U` that is in the frozen vocabulary
gets the fixed combinatorial coefficient `c_(S,L,j,U)` (combinations inside the canonical U
graph whose union is all of U), so `K_j^known = sum_U c_U * n_U`; the identity
`K_j = K_j^known + K_j^unknown` is verified molecule by molecule. `R_missing = covered -
covered^known` is signed when the recovery is partial, and is reported as a count expression,
not as an instance count. `j <= 4`; tails are reported, not extrapolated.
A fixed count-only ridge (full frozen NORM input, D_fit-only standardisation, λ = 1.0,
scaffold-grouped 5-fold OOF) diagnoses whether the complete counts can linearly recover
`R_missing`; this reads no label.

## 6. Phase 2 — composition, decoding, cost

Shared dictionary = frozen CHECK FULL vocabulary; each entry stores canonical atom tuples,
canonical typed physical bonds and canonical slot identities. Composition record
`C(G) = (N, O, R_V, R_E)` with explicit slot→vertex mappings. Three codes, same varint field
stream: CODE-ATOM, CODE-ALL (every real FULL-vocabulary instance), CODE-COVER (deterministic
greedy on positive net byte benefit, tie-break canonical key then node tuple, stop when no
positive benefit, no threshold scan). Decoding must reproduce the original attributed graph
exactly and independently of the source graph. Costs are serialised bytes, with the
dictionary reported separately (incremental and amortised). Occurrence counts are a
structural-state proxy, not a measured speed-up. Permutation check: ≥ 50 molecules × 3
relabels, distinguishing decode invariance, composition invariance and byte invariance.

## 7. Phase 3 — conditional task probe

Entry gates: D_fit variation, ≥ 30 D_fit molecules with non-zero residual, ≥ 10 D_fit
scaffolds, not explained by the verified count formulas, no instance/key error. At most 6
features, ordered by D_fit support only. Arms COUNT-BASE / COUNT-PROXY / INSTANCE-REAL, same
width, same initial weights, same batch order, same dropout stream, 240 epochs, AdamW
lr 1e-3 wd 1e-4, batch 128, clip 5, no scheduler, no early stop, checkpoint on official Valid
RMSE. If no feature passes, record `NO_SUPPORTED_MISSING_INFORMATION_FEATURE` and start no
training — a model is not trained for a feature that does not exist.

## 8. Exit labels (independent, may co-occur)

`COUNT_COLLISION_CONFIRMED`, `LOCAL_ORGANISATION_ALREADY_ENCODED`,
`STRUCTURAL_INFORMATION_MISSING`, `TASK_RELEVANT_MISSING_INFORMATION`,
`NO_DETECTED_TASK_VALUE`, `RECONSTRUCTIBLE_BUT_REDUNDANT`, `REUSABLE_SPARSE_COMPOSITION`,
`REPRESENTATION_READER_UNRESOLVED`, `NO_JUSTIFIED_NEW_ARCHITECTURE`.
A label that requires a trained probe is not emitted unless the probe ran.

## 9. Budget and forbidden work

Wall clock target 150 min, hard 180 min; new tasks stop at minute 150. CPU first; conditional
probe on `res` GPU0/1 with a 0.5 A100·h hard cap (0 used, the gate failed). Not done: graph-BPE
re-learning, PSCD port reader, new GNN/Transformer/attention, FAMILY-FUNCTION,
knot-localisation, RAW normalisation, MMP expansion or pair supervision, large relation
search, higher-order interaction grids, multi-seed, extra datasets, Test-based selection.

# SCGL-v0 — PROTOCOL (frozen before formal model training)

Round ID: `structure-coherent-graph-learning-exploration-v0`
Repository: `calendar0917/research`, starting reference commit `8750d6ff`
Freeze timestamp: 2026-11-29T20:10Z (before any reader was trained for this round)
Seed: 0. Target: `ogbg-mollipo`. The Official Test split is never scored in this round.

This file records exactly what was implemented and frozen. Everything below was fixed
*by construction* (documented in `code/`) and, where a choice had to be made at runtime,
by a rule that reads no property label. Deviations and their reasons are recorded in
`REPORT.md` §Deviations.

---

## 1. Data and frozen assets

| asset | source | role |
|---|---|---|
| molecules / labels / official scaffold split | `data/ogb/ogbg_mollipo` (via `understandable_structural_knowledge_v0`) | primary data |
| internal split `lipo_fit` (2659) / `lipo_check` (701) | `understandable_structural_knowledge_v0/data/internal_splits.npz` | D_fit fit scope, D_check diagnosis |
| CHECK vocabulary COARSE 411 / FULL 1116 (1527 columns) | `lipo_design_cf_fitvocab_v1.npz` | frozen structure dictionary |
| real induced instances (all five frozen families) | `structural_representation_sufficiency_reconstruction_v0/data/instances_v1.npz` | every real occurrence with slot→physical atom order |
| frozen `lipo_fold` (3 scaffold folds of D_fit) | `internal_splits.npz` | ridge CV only |
| historical matched baselines | `task_dependent_structural_sufficiency_v0/runs/{M-CONT,G-CONT,A-CONT}` | COUNT-MLP / GINE coordinates, recomputed from the actual prediction files |

`x_s(G) = n_s(G)/sqrt(N_G)` with **integer** `n_s` (recovered exactly: max abs error
7.1e-15). All standardisation, vocabulary and reference selection use D_fit only.

## 2. Structure objects

`GraphObject(row)` contains the original attributed graph (9 atom / 3 bond columns), the
**exact whole-graph canonical order**, and **every real FULL-vocabulary occurrence**
(not only the CODE-COVER subset): canonical FULL key id, canonical slot → physical atom
map, induced physical edges, atom→occurrence and edge→occurrence indexes, and the
residual atoms/edges.

Canonicalisation is individualisation–refinement on the attributed graph itself
(atom colours = full 9-column rows, bond colours = full 3-column rows), taking the
minimum certificate over every individualisation branch, so the canonical form is a
complete invariant of the attributed graph. `pynauty` was tried first and rejected: its
`canon_label` is not a consistent relabelling across atom renumberings (verified
empirically), so it could not serve as a canonical atom order.

## 3. Matching

Partial injection `π: V_G' → V_H'`. Compatibility is the **coarse attributed induced
correspondence**: atom coarse columns `(0,3,7)`, bond coarse column `(0)`; adjacency
presence must agree on every mapped pair and coarse bond attributes must agree on every
mapped physical edge. Differences in the remaining full-attribute columns are recorded,
not forbidden.

Objectives (weights fixed a priori, no property label anywhere):

```
a_coarse(π) = 2 (n_atoms + n_edges) / (N_G+N_H+E_G+E_H)
a_full(π)   = 2 (n_full_equal_atoms + n_full_equal_edges) / (N_G+N_H+E_G+E_H)
A(π)        = 0.5 a_coarse + 0.5 a_full
m(π)        = 2 n_matched_FULL_occurrences / (n_occ_G + n_occ_H)
C(π)        = 0.5 A + 0.5 m           (falls back to A when either side has no occurrence)
U(π)        = 2 (unique covered atoms + unique covered edges) / (N_G+N_H+E_G+E_H)
C_COVER(π)  = 0.5 A + 0.5 U
```

A FULL occurrence counts as matched only when all of its nodes are mapped, the image is
a real occurrence of the identical canonical FULL key, and the correspondence preserves
all 9/3 columns and the internal bonds. Verified `n_matched ≤ M_BAG` for every pair.

Search (identical budget for both searches):

* SEARCH-A: up to 32 legal single-atom seeds, ranked by coarse-class rarity then local
  signature agreement, expanding on `A`.
* SEARCH-C: up to 16 single-atom seeds + up to 16 real FULL-motif seeds (every
  attribute-preserving correspondence between two real occurrences of the same FULL key,
  capped at 8 per occurrence pair, larger and rarer types first), expanding on `C`.
* beam width 8, ≤ 4096 candidate-addition attempts per search, ≤ 8 kept maps per search,
  per-state candidate cap 32 (ranked by exact bond-attribute agreement on the mapped
  attachment, then canonical index; identical for A and C), 180 s per-pair watchdog.
* Frontier-first growth; when no legal adjacent extension exists, other components /
  non-adjacent growth is allowed.
* Search direction: expand the graph with the lexicographically smaller canonical
  certificate (ties: smaller graph, then row id), so swapping G and H re-solves exactly
  the same search.
* Shared pool `Π_pool = SEARCH-A maps ∪ SEARCH-C maps`; `π_A = argmax A`,
  `π_C = argmax C`, `π_COVER = argmax C_COVER`, `m_best = max m` are all selected from
  that same pool (ties: higher other objective, then larger physical coverage, then
  canonical lexicographic map).

Permutation and swap invariance, identity, exhaustive-optimality and no-map behaviour are
gated in `analysis/verification.json` / `analysis/solver_audit.json`.

## 4. Landmark bank (Route A/B reference coordinates)

32 D_fit landmarks, `distance = 0.5 (1 − structure-count Dice) + 0.5 (1 − Morgan r2
Tanimoto)`, first = approximate medoid (minimum mean distance), then deterministic
farthest-first preferring a new Murcko scaffold within 5 % of the maximum distance.
Frozen once in `analysis/landmark_manifest.json`; never re-selected. All 4200 rows are
then matched against the same 32 landmarks (`cache/landmark_pairs.npz`).

## 5. Route A feature families

Per landmark: `Z_BAG` (count Dice FULL, count Dice COARSE+FULL, five size-bucket Dice,
Morgan, size ratio/contrast, empty flag), `Z_ATOM` (π_A atom/edge alignment statistics,
no motif identity), `Z_A-MOTIF` and `Z_C-MOTIF` (**identical field list**, 23 fields per
landmark, on π_A resp. π_C). `NORM COUNT` = the frozen 1529-column design. Arms use one
reader and one recipe; no count features are concatenated by default.

Ridge diagnostic: fit-only standardisation, unpenalised intercept, objective
`mean squared error + λ||w||²`, frozen 3 scaffold folds, λ ∈ {1e-4,1e-3,1e-2,1e-1}
(ties → stronger penalty). Because this λ grid turns out to be 3–4 orders of magnitude
too small after standardisation, the frozen-grid numbers are reported as the primary
(registered) diagnostic and a documented extended grid is reported separately as a
*diagnostic*, never used for arm selection.

## 6. Route B role fields

Indexed by landmark canonical addresses (atom 9 fields, bond 5 fields, occurrence 4
fields; definitions in `code/scg_role.py`). Projection reader:
`Linear(d_l,64) → ReLU → concat → Linear(64·L,128) → ReLU → Linear(128,128) → ReLU → 1`,
applied identically to every Route B arm (chosen because the concatenated field is
15 055-dimensional, far above the 2 M first-layer limit). `B-ROLE-C-ERASE` replaces each
occurrence field by its within-(landmark, FULL type) mean; `B-ATOM` zeroes the occurrence
block of π_A. Erasure strength is measured, and `ROLE_ERASURE_WEAK` is declared if the
groups are mostly trivial.

## 7. Route C (conditional)

12 references per query from the frozen retrieval rule; static top-3 uniform baselines
(BAG, MORGAN, ATOM, COHERENT) and learned scorers with the frozen
`Linear(d,32)-ReLU-Linear(32,32)-ReLU-Linear(32,1)` softmax weighting; no temperature or
K scan; reference labels never enter the scorer; convex-hull limits reported.

## 8. Training recipe (all neural arms)

seed 0, AdamW lr 1e-3, weight decay 1e-4, batch 128, dropout 0.1, grad clip 5, ≤ 240
epochs, no scheduler, no early stopping, D_fit mean/std target standardisation, logD
reported, every epoch evaluates D_fit / D_check / Official Train / Official Valid in full,
checkpoint = minimum Official Valid RMSE (ties: earliest epoch). D_check never selects.
Matched arms share the initialisation seed, batch order and step count.

## 9. Statistics

Paired scaffold-cluster bootstrap (1000 draws, seed 0, same draws for both arms of a
contrast) on the evaluation molecules. Single seed: reported intervals describe
evaluation-sample uncertainty, not training-seed variation. All conditional branches are
exploratory.

## 10. Branch rules (fixed)

* `ALIGNMENT_ACTIVE` = engineering gates pass AND (≥ 20 % of query-reference pairs show a
  non-trivial organisation difference OR ≥ 10 % of queries change their Top-3 reference
  set).
* `ALIGNMENT_TASK_SIGNAL` = COHERENT Top-3 mean |Δy| improves by ≥ 3 % versus BAG or
  MORGAN with no split reversal.
* `MOTIF_OVER_ATOM_SIGNAL` = ≥ 2 % Top-3 improvement versus ATOM or ≥ 3 pp same-bag
  ranking accuracy.
* Route C is attempted only when ALIGNMENT_ACTIVE holds and (TASK_SIGNAL or
  MOTIF_OVER_ATOM_SIGNAL).
* Route D requires a meaningful Route A/B motif-alignment signal (or ≥ 20 % of pairs with
  clearly different legal maps) and ≥ 90 min remaining.
* Route E1 (Official-Train refit) requires a champion improving ≥ 0.025 RMSE over the
  matched COUNT baseline with no Valid reversal, or D_check ≤ 0.70 / Valid ≤ 0.73.
* Route E2 (MolHIV) only after a clear Lipo signal and a positive light HIV mechanism
  diagnostic, never as a timing filler.
* Anything not started is reported as *not started* with its blocker, never as a failed
  model.

## 11. Post-hoc notes (do not modify the frozen rules above)

Written after the results were known; none of these changed a run, an arm or a branch
decision. They are recorded so a reader can distinguish "the protocol was wrong" from "the
protocol was followed and the answer is negative".

* **Unregistered diagnostic arms.** `COUNT+BAG-MLP`, `COUNT+ATOM-MLP`, `COUNT+CMOTIF-MLP`
  (count design concatenated with one landmark family) were run *after* the registered Route A
  arms and are labelled `secondary-diagnostic` in `analysis/main_metrics.csv`. Their spreads
  (0.728–0.741 vs 0.749 for the plain count reader) are inside the single-seed spread
  (0.031 RMSE between two identical-recipe count runs) and are not evidence of an effect.
* **Extended ridge grid.** `analysis/routeA_ridge_extended.json` exists because the frozen
  λ ∈ {1e-4 … 1e-1} grid is 3–4 orders of magnitude too small for 1529 standardised columns
  and 2659 rows. The registered grid remains the primary diagnostic; the extended grid never
  selects an arm. `REPORT.md` §4 states this explicitly.
* **Canonicalisation.** The round began with `pynauty`, whose `canon_label` semantics turned
  out not to be permutation-invariant in this attributed setting. A custom
  individualisation–refinement routine replaced it before any cache was built; the substitution
  is recorded in `analysis/verification.json` (`canonicalisation`) and in `REPORT.md` §2.
* **Instance cache location.** `instances_v1.npz` lives in the predecessor round's `data/`
  directory, which this repository's `.gitignore` excludes. A byte-identical copy is committed
  under `cache/` and used when the origin is absent (GPU host has no RDKit and no data files);
  the SHA-256 of both is compared whenever the origin exists
  (`analysis/provenance.json`, `scg_common.INSTANCE_INSTALL`).

# Structure-coherent graph learning — exploration report (v0)

Round `structure-coherent-graph-learning-exploration-v0`
Track `structural-sufficiency` · target `ogbg-mollipo` · seed 0
Protocol frozen at `2026-11-29T20:10Z` (`PROTOCOL.md`, sha256 in `analysis/provenance.json`).
This document reports **D_fit / D_check / Official Valid** only; the Official Test labels of
`ogbg-mollipo` were never read.

---

## 1. Question

A molecule can be represented by *how many* in-vocabulary structural fragments it contains
(the count bag used by every predecessor round) or by *how those fragments are organised*:
which atom of the query corresponds to which atom of a reference, and whether whole
fragments survive that correspondence. The count bag is permutation-blind by construction,
so it cannot see organisation at all. The round asks whether organisation carries learning
value on `ogbg-mollipo` once it is represented honestly — real FULL-vocabulary occurrences,
one globally consistent atom map per pair, a shared candidate pool for all objectives — and
whether that value survives the two obvious confounds: it might be pure re-encoding of
counts, or it might be pure idiosyncretic noise.

Three routes were pre-registered to answer this:

* **Route A** — landmark-anchored scalar features per (query, reference) pair: count
  similarity (`Z_BAG`), atom-agreement statistics (`Z_ATOM`), and two *identical-field-list*
  motif families (`Z_A-MOTIF` on the max-`A` map, `Z_C-MOTIF` on the max-`C` map). The
  contrast A-MOTIF vs C-MOTIF isolates "organisation as measured by atom agreement" from
  "organisation as measured by preserved fragment occurrences".
* **Route B** — for each landmark atom/bond/occurrence, does this address hold a role
  (mapped, agreed, occurrence-preserved) or not? Role fields are indexed by canonical
  addresses and consumed by a projection reader; a frozen erasure arm replaces each
  occurrence field with its within-type mean.
* **Route C** (conditional) — reference experience: retrieve 12 D_fit references by a
  frozen rule and either average their labels (static top-1/top-3) or learn a softmax
  weighting from the route's own pair evidence.

A branch rule fixed in advance decided whether Route C/D were even attempted.

---

## 2. What was built, and what was verified before any model saw a label

**Frozen data views.** 4200 molecules (2659 D_fit, 701 D_check, 420 Official Train, 420
Official Valid), 1529-column NORM count design (`[size(2) | count/√N_atoms]`, 411 COARSE +
1116 FULL types), 3 frozen scaffold folds over D_fit (`lipo_fold`). All fitting uses D_fit
only; Official Train is a second held-out split; checkpoints are selected on Official Valid.

**Structure objects.** Every in-vocabulary FULL occurrence is materialised with its physical
atom and bond ids (277 166 occurrences over 4200 molecules; median 66 per molecule, max 194;
molecule sizes 7–115 atoms). A pair view exposes occurrences, attributes and bonds in a
canonical slot order. Canonicalisation is an own individualisation–refinement procedure; the
`pynauty` `canon_label` route was **rejected** after it failed permutation invariance.

**Matching.** `SEARCH-A` maximises atom agreement `A = 0.5·a_coarse + 0.5·a_full`;
`SEARCH-C` maximises fragment preservation `C = 0.5·A + 0.5·m`, with `m` the
occurrence-weighted matched fraction and `U`/`C_COVER` the unique-coverage variant. Both
searches enumerate real occurrence correspondences as seeds, run a bounded beam
(beam 8, ≤4096 attempts, 32 seeds for A, 16+16 for C, 180 s watchdog), and contribute to a
**single shared candidate pool** from which `π_A` (max `A`) and `π_C` (max `C`) are selected —
so the A-vs-C contrast never reflects a difference in search space. Solve direction is
chosen by canonical certificate; all returned maps are oriented query→reference.

**Engineering gates (all 18 pass; `analysis/verification.json`, `analysis/final_gates.json`).**
Design rebuild equals the frozen asset (max abs error 0.0; integer counts recovered to
7e-15). Every occurrence edge is traceable (0 bad). Occurrence multiset equals the stored
counts on all 4200 molecules (0 mismatches). 900/900 frozen instance keys reproduced after
canonical-form comparison. Canonicalisation permutation-invariant 100/100. Identity map gives
`A=C=m=1` 20/20. Permutation and swap invariance 100/100 each. A synthetic shared-atom
conflict is correctly rejected (no illegal identity). A pair with no compatible occurrence
reports `NO_MAP` rather than fabricating one. Exhaustive small-graph audit (30 pairs): the
bounded search's `A` is within 1.04 % (mean relative) of the exhaustive optimum, max 16.7 %,
and no pair was budget-limited. Throughput 7.47 pairs/cpu-s (p99 0.42 s), traced peak 16 MB
per solve.

**Landmark bank and pair cache.** 32 label-free landmarks (medoid + farthest-first with a
new-scaffold preference; mean nearest distance 0.8136, all distinct scaffolds), then every
one of the 4200 molecules against all 32 landmarks: 134 400 pairs, 217 s wall (2614 CPU·s,
14 workers), mean 889 attempts per search, **0 timeouts** (`analysis/landmark_cache.json`).

---

## 3. Alignment diagnostic and the branch that was taken

255 queries (128 D_check + 128 Official Valid), 12 frozen references each, 3060 solved pairs
(`analysis/alignment_statistics.json`):

| quantity | value |
|---|---|
| pairs with a non-trivial organisation difference | 0.050 |
| pairs where `π_A ≠ π_C` | 0.050 |
| queries whose Top-3 reference set changes | 0.647 |
| Top-3 mean \|Δy\|: COHERENT vs **MORGAN** | **−3.69 %** |
| Top-3 mean \|Δy\|: COHERENT vs BAG | +0.22 % |
| Top-3 mean \|Δy\|: COHERENT vs ATOM | +1.29 % |
| same-bag pair ranking accuracy: BAG / ATOM / COHERENT | 0.5126 / 0.5027 / **0.4935** |
| corr(`C`, `C`-on-`π_A`) | 0.9988 |
| corr(`m`, `U`) | 0.90 |
| mean bag-excess norm of pairs (share ≥ 0.2) | 0.143 (31.8 %) |

Branches: `ALIGNMENT_ACTIVE = true` (64.7 % Top-3 change), `ALIGNMENT_TASK_SIGNAL = true`
(−3.69 % vs Morgan, no split reversal), `MOTIF_OVER_ATOM_SIGNAL = false` (+1.29 % vs ATOM,
same-bag accuracy −0.9 pp). Route C was therefore attempted; Route D was not, because its
precondition ("≥ 20 % of pairs with clearly different legal maps") is measured at 5 %.

**The diagnostic already contains the round's conclusion in miniature.** The only ≥3 %
signal comes from comparing against a *Morgan-fingerprint* ranking; against the count bag the
coherent rule changes almost nothing (+0.22 %), and on pairs with *identical* count bags —
exactly the pairs where organisation should matter — the coherent rule orders references
0.9 pp **worse** than the bag rule. `C` and `C`-on-`π_A` correlate at 0.9988, i.e. the
motif-aware search is not finding a materially different correspondence; and `m` is 90 %
correlated with unique coverage `U`, so "matched occurrences" mostly counts the same atoms
twice.

---

## 4. Route A — landmark-anchored features

Ridge (frozen λ grid as registered) and the neural reader (frozen recipe). D_check / Official
Valid RMSE (lower is better); the count bag is the reference coordinate.

| arm | input | ridge (frozen λ) | MLP (240 ep) |
|---|---|---|---|
| COUNT-MLP | NORM count design (1529) | (ridge: A-COUNT-RIDGE 1.3260 / 1.5955) | **0.7485 / 0.7871** |
| COUNT-MLP (TDSS M-CONT, reused) | same design, historical file | — | 0.7176 / 0.7504 |
| COUNT-MLP (3-seed mean, §4a) | same design, seeds 0/1/2 | — | 0.7450 ± 0.0033 / 0.7856 ± 0.0029 |
| A-BAG-MLP | count Dice to 32 landmarks (352) | 1.0846 / 1.0128 | **0.8865 / 0.8941** |
| A-ATOM-MLP | `π_A` alignment statistics (448) | 1.1992 / 1.0754 | 0.9847 / 0.9514 |
| A-A-MOTIF-MLP | motif family on `π_A` (736) | 1.1224 / 1.0138 | 0.9479 / 0.9449 |
| A-C-MOTIF-MLP | **same fields** on `π_C` (736) | 1.1433 / 1.0239 | 0.9472 / 0.9363 |
| A-COUNT-RIDGE, extended λ = 300 (secondary) | NORM count | 0.768 / 0.838 | — |

Paired scaffold-cluster bootstrap (1000 draws, seed 0) on MSE differences, D_check:

| contrast | Δ RMSE (a − b) | 95 % CI on MSE difference |
|---|---|---|
| COUNT-MLP vs A-C-MOTIF-MLP | −0.1986 | [−0.4926, −0.1823] |
| A-BAG-MLP vs A-C-MOTIF-MLP | −0.0607 | [−0.2091, −0.0074] |
| A-ATOM-MLP vs A-C-MOTIF-MLP | +0.0375 | [−0.0515, +0.2054] |
| A-A-MOTIF-MLP vs A-C-MOTIF-MLP | +0.0007 | [−0.1177, +0.0944] |

Four readings, in order of confidence:

1. **The count bag wins by a wide margin.** Every landmark-anchored family loses 0.14–0.24
   RMSE to the 1529-column count design under the identical reader, recipe and fit scope.
   The CI excludes zero by a wide margin.
2. **Count similarity is the best landmark feature.** `Z_BAG` (bag-level Dice to landmarks)
   beats every alignment-based family, including the motif families, by 0.06–0.10 D_check
   RMSE (`A-BAG` vs `A-C-MOTIF` CI excludes zero, and the seed-matched Δ is negative in all
   three seeds, −0.058…−0.075).
3. **The A-vs-C contrast is null.** Identical field lists on the max-`A` map and on the
   max-`C` map give 0.9479 vs 0.9472 (D_check) with a CI straddling zero: the two
   organisation objectives produce features the reader cannot distinguish; across three seeds
   the sign flips (+0.0007, +0.0148, −0.0147). This is consistent with `π_A ≈ π_C` in 95 % of
   pairs and `corr(C, C-on-A) = 0.9988`.
4. **Ridge on the frozen λ grid is not an informative comparator.** With 1529 standardised
   columns and 2659 rows, λ ≤ 0.1 is 3–4 orders of magnitude too small: the count design
   overfits to a D_check RMSE of 1.33. The registered numbers are reported as such; the
   extended grid is labelled `analysis/routeA_ridge_extended.json` and is explicitly
   secondary.

Enhancement arms (`COUNT+` = count design concatenated with one family) were run as a
**diagnostic only** — they are not registered arms. D_check / Valid: `COUNT+BAG`
0.7281 / 0.7727, `COUNT+ATOM` 0.7400 / 0.7852, `COUNT+CMOTIF` 0.7410 / 0.7834 versus
`COUNT-MLP` 0.7485 / 0.7871. The differences are 0.007–0.020 RMSE, i.e. of the same order as
the seed spread of the reference families measured in §4a (sd 0.011–0.022), and must not be
read as an effect.

---

### 4a. Seed variability (post-hoc diagnostic, not a registered arm)

Four to six arms were repeated at seeds 1 and 2 with the identical recipe and feature
matrices (`code/run_gpu_seeds.sh`, `analysis/seed_spread.json`), so that the single-seed
contrasts above can be read against the training-seed spread of the same code.

| arm | seeds | D_check RMSE (mean ± sd) | range | Official Valid (mean ± sd) |
|---|---|---|---|---|
| COUNT-MLP | 0,1,2 | 0.7450 ± 0.0033 | 0.0065 | 0.7856 ± 0.0029 |
| B-ROLE-C-ERASE | 0,1,2 | 0.8785 ± 0.0030 | 0.0058 | 0.9201 ± 0.0043 |
| A-BAG-MLP | 0,1,2 | 0.8934 ± 0.0152 | 0.0280 | 0.8842 ± 0.0120 |
| B-ROLE-C | 0,1,2 | 0.9059 ± 0.0136 | 0.0253 | 0.9271 ± 0.0018 |
| A-C-MOTIF-MLP | 0,1,2 | 0.9579 ± 0.0106 | 0.0212 | 0.9355 ± 0.0092 |
| A-A-MOTIF-MLP | 0,1,2 | 0.9582 ± 0.0217 | 0.0396 | 0.9408 ± 0.0060 |
| A-ATOM-MLP | 0,1,2 | 0.9864 ± 0.0040 | 0.0074 | 0.9585 ± 0.0061 |

Seed-matched Δ RMSE (positive = first arm worse), per seed:

| contrast | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| COUNT-MLP − A-BAG-MLP | −0.1380 | −0.1665 | −0.1408 | −0.1484 |
| COUNT-MLP − A-C-MOTIF-MLP | −0.1986 | −0.2240 | −0.2162 | −0.2130 |
| A-BAG-MLP − A-C-MOTIF-MLP | −0.0607 | −0.0575 | −0.0754 | −0.0645 |
| **A-A-MOTIF-MLP − A-C-MOTIF-MLP** | **+0.0007** | **+0.0148** | **−0.0147** | **+0.0003** |
| A-ATOM-MLP − A-C-MOTIF-MLP | +0.0375 | +0.0226 | +0.0253 | +0.0284 |
| B-ROLE-C-ERASE − B-ROLE-C | −0.0345 | −0.0326 | −0.0150 | −0.0274 |

What changes and what does not:

* The count reader is **very stable** (sd 0.003): the 0.031 D_check difference to the
  historical TDSS `M-CONT` file is a cross-implementation difference (design/training code),
  not seed noise. Contrasts of 0.06+ are outside seed variability for this recipe.
* The **A-vs-C null is confirmed at the seed level**: the difference changes sign
  (+0.0007, +0.0148, −0.0147) and averages +0.0003. This is the round's cleanest negative.
* **BAG over MOTIF is robust**: all three seeds are negative (−0.058…−0.075).
* **The atom-agreement family is the weakest, and stably so**: 0.9864 ± 0.0040 despite the
  checkpoint landing at epoch 10 / 239 / 40 in the three seeds, and it is 0.023–0.038 worse
  than the motif family in every seed. The family ordering
  `BAG (0.893) < MOTIF-A (0.958) ≈ MOTIF-C (0.958) < ATOM (0.986)` is therefore not a
  checkpoint accident.
* **Erasure still helps in every seed** (−0.0345, −0.0326, −0.0150), but the effect size is
  comparable to the role reader's own seed sd (0.014), so the correct statement is "the
  direction is stable, the magnitude is at the noise scale", not "erasure improves the reader
  by 0.03".

## 5. Route B — role fields

15 055-dimensional role matrix (per landmark: 9 atom fields, 5 bond fields, 4 occurrence
fields addressed by canonical atom/bond/occurrence slots), consumed by a per-landmark
projection reader (`Linear(d_l,64)-ReLU → concat → 128/128/1`, 1 244 481 parameters for all
arms). Erasure strength is real, not nominal: 874 within-(landmark, FULL type) groups,
relative Frobenius change 0.2794, 35.2 % of groups contain repeats, and 31/32 landmarks
carry at least one repeated type (mean 20.5 % of occurrences in a repeated type).

| arm | D_check RMSE | Official Valid RMSE |
|---|---|---|
| B-ATOM (occurrence block zeroed) | 0.9154 | 0.9349 |
| B-ROLE-A (roles from `π_A`) | 0.8891 | 0.9305 |
| B-ROLE-C (roles from `π_C`) | 0.9156 | 0.9288 |
| B-ROLE-C-ERASE (role content replaced by type mean) | **0.8811** | **0.9205** |

| contrast | Δ RMSE (a − b) | 95 % CI on MSE difference |
|---|---|---|
| B-ROLE-A vs B-ROLE-C | −0.0265 | [−0.0998, −0.0004] |
| B-ATOM vs B-ROLE-C | −0.0002 | [−0.0720, +0.0786] |
| B-ROLE-C-ERASE vs B-ROLE-C | −0.0345 | [−0.1123, −0.0170] |
| COUNT-MLP vs B-ROLE-C | −0.1671 | [−0.3971, −0.1537] |

**Erasure does not hurt — it helps.** Replacing every occurrence-role field by its type mean
lowers D_check RMSE by 0.0345 (CI on the MSE difference excludes zero) while predictions move
by 0.23 RMSE on D_check on average (corr 0.976). A representation whose role content is removable with
a *gain* is not being used for the task; what survives is the per-landmark type/size summary
that erasure preserves. The role-vs-atom contrast is essentially null, and both are far worse
than counts. `ROLE_ERASURE_WEAK` is **false** — the negative result is not an artefact of weak
erasure.

---

## 6. Route C — reference experience

3780 queries (fit + check + valid), 12 references each (45 360 pairs), retrieved by the frozen
top-6-count-Dice / top-6-Morgan rule with the query's own scaffold family excluded for D_fit
queries. Static arms average reference labels; learned arms fit a softmax over the route's
pair evidence (D_fit queries only, 240 epochs, checkpoint on Official Valid).

| arm | D_check | Official Valid |
|---|---|---|
| C-ATOM-LEARNED | **0.9363** | 0.9645 |
| C-BAG-LEARNED | 0.9532 | 0.9635 |
| C-COHERENT-LEARNED | 0.9769 | 0.9703 |
| C-*-FIXED-ALL12 (uniform over all 12; identical for every rule) | 1.0238 | 1.0333 |
| C-COHERENT-FIXED-TOP3 | 1.0379 | 1.0393 |
| C-ATOM-FIXED-TOP3 | 1.0510 | 1.0457 |
| C-BAG-FIXED-TOP3 | 1.0631 | 1.0831 |
| C-MORGAN-FIXED-TOP3 | 1.1839 | 1.1758 |
| C-MORGAN-FIXED-TOP1 | 1.4856 | 1.5009 |

* In the **static** regime the coherent rule is the best of the four rankings and beats the
  Morgan ranking by 12 % (0.146 RMSE); it also edges BAG by 2.4 %. So the coherent score is a
  genuinely better *similarity* than a fingerprint similarity.
* In the **learned** regime the ordering flips: the atom-agreement evidence generalises best,
  the coherent evidence worst (+0.041 vs atom). Learned weighting beats the corresponding
  static top-3 in every family (0.061 for coherent, 0.110 for BAG, 0.115 for ATOM), so the
  loss is in the evidence, not the architecture.
* Every learned Route C arm is 0.19–0.23 RMSE worse than the count bag. Reference-label transfer on
  this dataset is simply much weaker than a linear/MLP read-out of the count design.
* Convex-hull limits: only 47–49 % of D_check queries have their target inside the top-3
  reference range (chance for a 3-point bracket), and the mean hull excess is 0.34–0.40, so
  reference averaging is bounded well above the count bag regardless of weighting.

---

## 7. Routes D and E: not triggered

* **Route D** (candidate-map banks): precondition is "a meaningful Route A/B motif-alignment
  signal **or** ≥ 20 % of pairs with clearly different legal maps". Route A/B show no motif
  signal (`MOTIF_OVER_ATOM_SIGNAL = false`, A-vs-C null) and the measured share is 5 %.
  Not attempted.
* **Route E1** (Official-Train refit): requires a champion improving ≥ 0.025 RMSE over the
  matched COUNT arm. No arm improves over COUNT at all. Not attempted.
* **Route E2** (MolHIV): only after a clear Lipo signal. Not attempted.

---

## 8. What the evidence supports

1. **The structure-coherent machinery is correct and cheap enough to be usable.** Real
   occurrences, exact legality, permutation-invariant canonicalisation, one shared candidate
   pool, 7.5 pairs/cpu-s, 134 k pairs in 217 s, zero timeouts, and a bounded search within
   ~1 % (mean) of exhaustive optimum on audited graphs.
2. **On `ogbg-mollipo`, organisation adds nothing over the count bag, and the aligned
   organisation signal is not distinguishable between objectives.** Every coherent arm loses to
   the count design; the best reference-based feature family is plain count similarity; the
   motif-aware search picks essentially the atom-search map; erasing role content *improves*
   the role reader.
3. **The representation gap to message passing is untouched.** The frozen GINE-CONT
   coordinate is 0.6332 / 0.6874, the count bag 0.7485 / 0.7871, every structure-coherent arm
   0.88–0.98 / 0.89–0.97. Nothing in this round narrows the 0.115 D_check gap between counts
   and a graph network; if organisation is what a GNN uses, it is not the organisation this
   round can measure.
4. **The registered "alignment signal" was an artefact of the Morgan comparator.** Against a
   Morgan ranking the coherent rule looks 3.7 % better; against the count bag it is +0.2 %,
   and on same-bag pairs — the only place organisation can matter — its ordering is worse.
   The branch rule fired; the follow-up experiments then showed the signal does not survive.
5. **Reference experience is the wrong read-out for this dataset.** Static coherent retrieval
   is the best of the reference rankings yet still 0.29 RMSE behind counts, and its convex
   hull alone forbids parity.

## 9. Limitations and threats to validity

* The registered arms are single-seed (0). The intervals in §4–§6 are therefore
  evaluation-sample uncertainty from a paired scaffold bootstrap, **not** training-seed
  variability. §4a supplies seed spread for six arms post hoc: sd 0.003–0.022 D_check, so
  contrasts below ~0.03 are not interpretable even though several are listed with CIs. Arms
  without a seed replicate (A-ATOM, Route C, `COUNT+*`) have no seed-noise estimate at all.
* One task, one dataset (`ogbg-mollipo`), 4200 molecules, 1529 count columns. A negative
  result here does not generalise to tasks where fragment identity is less informative
  (e.g. tasks driven by long-range or 3-D structure, or datasets with far larger molecules).
* The landmark bank is label-free but arbitrary (32 references); reference-based features are
  a similarity summary, not a graph kernel. A different bank size or distance could move
  Route A by a few hundredths of RMSE — but not by the 0.14–0.24 required to beat counts.
* **The null is a whole-population statement.** Every D_check molecule contributes to every
  RMSE, and at n = 701 the paired bootstrap half-width is 0.05–0.06 RMSE, so differences of
  0.14–0.21 are resolved. But if an organisation-specific effect existed *only* on the 5 % of
  molecules whose organisation actually differs from their reference, the effective sample
  would be ~35 molecules, where the same bootstrap gives a half-width of 0.22–0.27 RMSE
  (`analysis/subgroup_power.json`). A subpopulation effect smaller than ~0.25 RMSE would not
  have been detectable; what this round excludes is a *population-level* gain, and the
  population-level statement is the one the branch rules were written against.
* The bounded search is not exact; on small audited graphs the mean gap is 1 %, but large
  molecules rely on the beam. `C_COVER` was carried through as the coverage-corrected control
  and did not change any conclusion.
* Ridge on the frozen λ grid is dominated by under-regularisation; it is reported for
  completeness, and no arm selection uses it.
* Role erasure is a group-mean broadcast, not an information-theoretic removal; it removes
  *which occurrence/atom* the field belongs to, not the existence of roles. The conclusion is
  correspondingly narrow: address-specific role content is not used, not "roles are useless".

## 10. Reproduction

```bash
cd tracks/structural-sufficiency/structure_coherent_graph_learning_exploration_v0/code
uv run python phase1_audit.py        # gates, canonicalisation, exhaustive small-graph audit
uv run python phase1b_alignment.py   # alignment diagnostic + branch decisions
SCG_WORKERS=14 uv run python phase2_cache.py     # landmark bank + 4200x32 pair cache
uv run python phase3_routeA.py       # ridge diagnostics (frozen grid + extended grid)
uv run python phase5_routeC.py       # reference-experience arms (local, 12 workers)
uv run python phase6_cases.py        # qualitative cases
uv run python seed_spread.py         # post-hoc 3-seed replicas (runs/lipo_seed{1,2})
uv run python subgroup_power.py      # minimum detectable effect at 5 % stratum size
uv run python final_analysis.py      # tables, contrasts, gates, provenance, manifest
uv run python verify_artefacts.py    # 16 checks: hashes, recomputed metrics, gates, no test use
```
GPU arms run through `rr` (two A100-40GB, process backend, pools `res-gpu0`/`res-gpu1`):
`code/run_gpu_a.sh` (Route A + COUNT), `code/run_gpu_b.sh` (Route B),
`code/run_gpu_a2.sh` (enhancement diagnostic). Every arm is ≤ 240 epochs and ≤ 22 s on GPU
(Route B 109 s), so the whole neural programme is ~12 GPU-minutes; the wall clock went into
pair solving, not training.

Artefacts: `analysis/main_metrics.csv` (all 35 arms, all splits),
`analysis/paired_contrasts.json` (34 contrasts + gap closure),
`analysis/routeA_ridge.json` / `routeA_ridge_extended.json`, `analysis/routeC_reference.json`,
`analysis/role_binding_audit.json`, `analysis/structural_cases.md`,
`analysis/final_gates.json` (18/18), `analysis/provenance.json`, `run_manifest.json`.

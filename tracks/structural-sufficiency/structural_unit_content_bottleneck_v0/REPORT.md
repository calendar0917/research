# SUCB-v0 — Structural Unit and Content Bottleneck

Round `structural_unit_content_bottleneck_v0`, track `structural-sufficiency`,
`ogbg-mollipo`, seed 0, base revision `bb181ab6`. One seed, no architecture or
hyper-parameter search, no new GINE/R2/attention, no Official Test access.

**Bottom line.** The discovered basic inventory is not the weak link: exact
counts on the *same* 1431-type inventory reach D_check 0.7322 (mean-normalised)
and 0.6878 (sqrt-normalised + size), versus 0.8827 for the shared-content
`MOTIF-EARLY`. A free per-type table recovers 0.109 of that gap, so shared content
encoding is one real bottleneck, but it still trails exact counts by 0.042.
Frequency truncation is also costly: keeping all D_fit-seen size-3/4 types improves
the ridge by 0.0685 check / 0.0433 CV / 0.0223 Valid, and the truncation-free bag
nearly ties the shallow recursive L0–L2 representation (0.0371 check; 0.0108 with
equal-weight kernels). This supports route labels **I (content parameterisation
limited)** and **II (vocabulary truncation limited)**, with **VI (unresolved
low-dimensional projection / reader)** still open; the structural-unit label III
is *not* established at the pre-registered 0.04 threshold.

## 1. Execution and verification

| item | value |
|---|---|
| GPU | `res`, A100-SXM4-40GB, driver 550.163.01, torch 2.5.1+cu124 |
| GPU-hours (measured) | 0.4306 / 3.0 cap; 6 training arms, parallel GPU0/GPU1 |
| formal seed | 0, one run per arm |
| Official Test | structures filtered out on load; no label read/predicted/scored |
| verification | `analysis/verification.json`, all assertions passed |
| failed launch | one A-ALL-NORM launch aborted in the cache loader before training (NameError); fixed, no result used, formal run recorded |

Verified before any model: 3780 allowed rows, D_fit 2659 / D_check 701 / Train
3360 / Valid 420, folds 886/886/887; size-1 occurrences = 101,981 atoms; size-2 =
111,146 physical bonds; size-3/4 = 137,621 frozen occurrences; P-COUNT /
MOTIF-LOCAL / PRIMITIVE-LOCAL historical predictions reproduce their reported
RMSE; C2 checkpoint replay max abs difference 1.33e-6 (check 0.8826975 vs
0.8826975); FULL+COARSE design matches the frozen `count_design_norm` (max diff
3.8e-7, float32). FROZEN-INV is a strict sub-vocabulary of ALL-SEEN-INV; the 795
common columns are identical molecule-by-molecule; each of the 395,892 real
size-3/4 instances is counted exactly once. There are 70 primitive type columns
with zero D_fit occurrence (evaluation mass: 67 check / 40 valid occurrences);
they are zeroed in every design rather than left to untrained reader weights.

## 2. Inventory coverage: what the 65.2% actually is

`analysis/inventory_coverage.json`. Categories are exact type membership, not
instances: FROZEN = in the 795-type vocabulary; SEEN-BUT-EXCLUDED = type occurs
in D_fit but was filtered out; TRULY-UNSEEN = never occurs in D_fit.

| split | size-3/4 instances | FROZEN | SEEN-BUT-EXCLUDED | TRULY-UNSEEN |
|---|---:|---:|---:|---:|
| all allowed | 395,892 | 137,621 (34.8%) | 254,311 (64.2%) | 3,960 (1.0%) |
| D_fit | 283,021 | 99,203 (35.1%) | 183,818 (64.9%) | 0 |
| D_check | 67,704 | 23,085 (34.1%) | 42,526 (62.8%) | 2,093 (3.1%) |
| Official Valid | 45,167 | 15,333 (33.9%) | 27,967 (61.9%) | 1,867 (4.1%) |

Outside the frozen vocabulary, **98.47% of occurrences are training-seen types**
(254,311/258,271), represented by 9,545 distinct types; only 2,773 types are
truly unseen and they contribute 1.53% of outside mass. On D_check, 3,534
seen-but-excluded types appear in all 701 molecules / all 319 scaffolds, while
truly-unseen types appear in 268 molecules / 158 scaffolds. The earlier 65.2%
"unseen" reading was therefore dominated by **vocabulary selection, not unseen
structure**.

## 3. Main metrics

Full table: `analysis/main_metrics.csv`; contrasts: `analysis/paired_contrasts.json`.

| Arm | Inventory | Normalisation | Reader | Params/df | Fit | CV | Check | Valid |
|---|---|---|---:|---:|---:|---:|---:|---:|
| P-COUNT (ref) | FULL+COARSE 1527 | n/√N + size | MLP 128×2 | 212,481 | 0.2144 | – | 0.7232 | 0.7541 |
| MOTIF-EARLY (ref) | FROZEN 1431 | n/N | shared enc +132 | 60,897 | 0.6630 | – | 0.8827 | 0.8317 |
| MOTIF-LOCAL (ref) | FROZEN 1431 | n/N | per-atom scalar | 60,897 | 0.7001 | – | 0.9096 | 0.8509 |
| PRIMITIVE-LOCAL (ref) | primitives | n/N | per-atom scalar | 60,897 | 0.8127 | – | 0.9241 | 0.9081 |
| A-INV-MEAN | FROZEN 1431 | n/N | MLP 128×2 | 199,937 | **0.1298** | – | **0.7322** | 0.7767 |
| A-INV-NORM | FROZEN 1431 | n/√N + size | MLP 128×2 | 200,193 | **0.0820** | – | **0.6878** | **0.7273** |
| B-FROZEN | FROZEN 1431 | n/√N | ridge | df 300 | 0.6063 | 0.8020 | 0.7826 | 0.8065 |
| B-ALL | ALL-SEEN 10976 | n/√N | ridge | df 600 | 0.4628 | 0.7587 | 0.7140 | 0.7841 |
| B-ORIGINAL | FULL+COARSE 1527 | n/√N | ridge | df 300 | 0.5862 | 0.7602 | 0.7680 | 0.7950 |
| B-RECURSIVE | L0–L2 13922 | n/√N | ridge | df 1000 | 0.3364 | **0.7324** | **0.6769** | **0.7583** |
| A-ALL-NORM | ALL-SEEN 10976 | n/√N + size | MLP 128×2 | 1,421,953 | 0.0974 | – | 0.7098 | 0.7661 |
| C-FREE-TABLE | FROZEN 1431 | n/N | free 32-d/type | 54,369 | 0.4685 | – | 0.7738 | 0.8490 |
| D-SIGNATURE | root signatures 7729 | n/√N | ridge | df 1000 | 0.3713 | 0.8133 | 0.7959 | 0.8409 |
| D-JOINT | 0.5 FROZEN + 0.5 SIG | n/√N | ridge | df 1000 | 0.3440 | 0.7547 | 0.7081 | 0.7895 |
| EARLY-VECTOR | FROZEN 1431 | n/N | ρ(F(mean z)) | 65,090 | 0.5735 | – | 0.8084 | 0.8017 |
| LOCAL-VECTOR | FROZEN 1431 | n/N | ρ(mean F(z)) | 65,090 | 0.6000 | – | 0.8000 | 0.7924 |

Sensitivity (equal block/layer kernels, no weight search): B-FROZEN-EQUALBLOCK
0.8150 check / 0.8299 CV; B-ALL-EQUALBLOCK 0.7127 / 0.7573; B-RECURSIVE-EQUALLY
0.7020 / 0.7429. The ALL-vs-recursive gap is 0.0108 under equal weighting and
0.0371 under concatenation; the truncation gain is 0.102 under equal blocks.
Every ridge selects the lowest CV df; B-RECURSIVE sits at the grid ceiling 1000.

## 4. Four core questions

### Q1. Can exact counts on the same inventory recover the LSCF loss?

* **Observation.** A-INV-MEAN: fit 0.1298, check 0.7322, Valid 0.7767 vs
  MOTIF-EARLY fit 0.6630, check 0.8827, Valid 0.8317. Check gain +0.1505
  (paired scaffold bootstrap 95% CI [+0.0791, +0.2119]). A-INV-NORM: check
  0.6878, Valid 0.7273 vs P-COUNT 0.7232 / 0.7541 (check gain +0.0354; CI
  [−0.0044, +0.0744], crossing zero). A-INV-NORM is 0.0444 better than
  A-INV-MEAN on check (CI [+0.0089, +0.0754]) and 0.0493 on Valid.
* **Interpretation.** With the inventory held fixed, independent exact counts
  restore and exceed the predictive performance of the historical shallow
  readers. The inventory carries substantial task signal; the historical loss
  was in how the content was encoded and aggregated, not in a lack of structure.
* **Competing explanation.** The exact reader changes several things at once:
  no shared content function, 3.3× more parameters, a different aggregation, and
  (for A-INV-NORM) sqrt normalisation plus size features. The comparison isolates
  the *input information*, not one mechanism. A-INV-MEAN vs A-INV-NORM changes
  normalisation **and** size features together; A-INV-NORM-NOSIZE was not run
  because the pre-registered gate did not require it. Against P-COUNT the reader
  activation/dropout differs (historical SiLU/no dropout vs pre-registered
  ReLU/dropout), so that contrast is a route check, not a strict matched pair.
* **Limitation.** One seed; D_check/Official Valid have been reused across the
  programme; exact-count readers cannot assign learned weights to types absent
  from D_fit (the zeroed mass is tiny here).
* **Decision.** Content parameterisation is a competitive bottleneck. Do not
  discard the inventory; the next question is how to share computation while
  keeping the type distinctions that matter.

### Q2. Of the 65.2% outside mass, how much is truncation vs truly unseen?

* **Observation.** 258,271 outside-frozen occurrences = 254,311
  SEEN-BUT-EXCLUDED (98.47%) + 3,960 TRULY-UNSEEN (1.53%). Per split:
  D_check 42,526 vs 2,093; Valid 27,967 vs 1,867. The 9,545 excluded types are
  present in every D_check molecule and every D_check scaffold.
* **Interpretation.** The frozen frequency filter removed mostly training-visible
  structure, not unavoidable novelty. A coverage argument based on "unseen
  structures" overstates the limitation of the current structural definition.
* **Competing explanation.** Occurrence mass is not equal to usable signal: many
  excluded types are rare (low molecule/scaffold support) and may be noise.
  Coverage is also a transductive, label-free statement about the inventory, not
  proof that every excluded type helps prediction.
* **Limitation.** Type support is counted without labels; no causal claim about
  individual structures.
* **Decision.** Vocabulary selection is an actionable lever; blanket retention is
  not automatically justified (see Q3's MLP result).

### Q3. After removing frequency truncation, how far is the small-subgraph bag from shallow recursive structure?

* **Observation.** B-ALL check 0.7140 / CV 0.7587 / Valid 0.7841 vs B-RECURSIVE
  0.6769 / 0.7324 / 0.7583: gap 0.0371 check (below the 0.04 route threshold),
  0.0263 CV, 0.0258 Valid. Under equal block/layer kernels the gap is 0.0108
  check. Truncation gain FROZEN→ALL is 0.0685 check, 0.0433 CV, 0.0223 Valid
  (equal-block: 0.1020 check). B-ALL also beats B-ORIGINAL (0.7140 vs 0.7680)
  and is statistically indistinguishable from D-JOINT (0.7081).
* **Interpretation.** Frequency screening discarded real predictive structure.
  Once all D_fit-seen size-3/4 types are kept, the bag is close to (concat) or
  essentially tied with (equal weighting) the shallow recursive L0–L2
  representation. The structural-unit limitation (III) is not established at the
  pre-registered 0.04; the remaining difference is small and kernel-weighting
  sensitive.
* **Competing explanation.** B-RECURSIVE chooses df 1000, the grid ceiling, and
  has 13,922 columns vs 10,976; its apparent advantage may be a regularisation /
  capacity artefact rather than a better information unit. ALL and RECURSIVE have
  different identity definitions and feature geometry, so equality of RMSE does
  not imply the same information. The vocabulary is built from full D_fit
  structures (label-free transductive preprocessing), not per-fold.
* **Limitation.** Fixed df grid; single seed; ridge only, so this is not a claim
  about neural readers.
* **Decision.** Route II is supported. Do **not** continue tuning content
  encoding of the 795-type vocabulary as if coverage were adequate. However, the
  follow-up dense MLP on ALL (A-ALL-NORM 0.7098 / 0.7661) did **not** transfer
  the ridge gain and was worse than A-INV-NORM on both check and Valid, with 7×
  the input width/parameters. The next step must be selection/sharing of useful
  real structures, not indiscriminate vocabulary expansion.

### Q4. Is there a reason to continue shared content encoding or local composition?

* **Observation.** C-FREE-TABLE check 0.7738 vs MOTIF-EARLY 0.8827 (gain
  +0.1089, CI [+0.0359, +0.1711]) but 0.0416 worse than A-INV-MEAN (CI
  [+0.0143, +0.0677]) and 0.0173 worse than MOTIF-EARLY on Valid (CI includes
  zero). D-JOINT improves over B-FROZEN by 0.0744 check / 0.0473 CV (CI
  [+0.0499, +0.1005]) but is only 0.0059 better than B-ALL (CI [−0.0106, +0.0220]),
  and D-SIGNATURE alone is worse than B-FROZEN. LOCAL-VECTOR 0.8000 vs
  EARLY-VECTOR 0.8084 (gain +0.0085, CI [−0.0244, +0.0374]); both are 0.068–0.076
  worse than A-INV-MEAN.
* **Interpretation.** Replacing the shared content computation with free per-type
  vectors recovers a large part of the C2 loss, so the shared encoder is a genuine
  bottleneck. It does not reach exact counts, and its Valid result reverses, so
  the 132-d projection / reader / regularisation remains a live competing
  limitation (VI). The apparent local-composition gain over FROZEN is explained
  by vocabulary coverage: D-JOINT ≈ B-ALL, and the vector pair shows no clear
  local-vs-early ordering. Current local composition therefore has no
  demonstrated incremental value beyond simply keeping more real structures.
* **Competing explanation.** C-FREE-TABLE changes parameter count (45,792 table
  vs 52,320 encoder), weight-decay targets and the sharing constraint all at once;
  the D-JOINT/B-ALL equality uses different kernels and df at the grid ceiling;
  exact signatures may fragment. The vector pair removes the scalar bottleneck but
  still shares one content encoder, so it cannot rescue a lossy content path.
* **Limitation.** Single seed; all differences are development-split estimates;
  no embedding-width or reader scan by protocol.
* **Decision.** Continue research on *how to share computation while preserving
  necessary structural distinctions* (e.g. selection/shrinkage of type-specific
  content, not a free ID table as an end state). Do not prioritise the current
  scalar/vector local-composition path until the content representation is
  competitive with exact counts. Exact-count performance is not a theoretical
  information bound; the negative local-composition result does not prove that
  composition is useless.

## 5. Route labels and budget

`analysis/branch_decisions.json`:

* **I_CONTENT_PARAMETERISATION_LIMITED** — same-inventory exact counts beat the
  shared-content reader by 0.1505 check; free table recovers 0.1089 of it.
* **II_VOCABULARY_TRUNCATION_LIMITED** — ALL-SEEN beats FROZEN by 0.0685 check
  with CV/Valid support; 98.47% of outside mass is seen-but-excluded.
* **VI_UNRESOLVED_LOW_DIM_OR_READER** — the free table remains 0.0416 behind
  exact counts and does not improve Valid; projection/reader/regularisation are
  not separated.
* Not III: ALL-vs-recursive gap 0.0371 < 0.04, and 0.0108 under equal kernels.
* Not IV: no local-composition increment beyond the broader seen vocabulary.
* Not V: two actionable findings.

Cost: 0.4306 GPU-hours (cap 3). CPU-local: verification, coverage, all ridge and
signature diagnostics. No Test access at any point.

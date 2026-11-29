# Structural case studies

Round `structure-coherent-graph-learning-exploration-v0`. Deterministic selections from `cache/landmark_pairs.npz` (134400 pairs, 32 landmarks); no case was chosen by hand.

Reading note: `A` and `C` are both evaluated on the single pooled map reported for that pair (`pi_C`, i.e. the map that maximises `C`), so `C >= 0.5*A` holds by construction but `C` can be below `A` when the map trades atom agreement for preserved occurrences. `pi_A` is the pool's max-`A` map; `identical maps` says whether the two searches selected the same correspondence.

## nearest_non_identical

* query `3879` -> reference `675` (atoms 21/21, bonds 22/22, 29/31 FULL occurrences)
* targets 3.10 / 3.10
* A=0.8837 C=0.9252 C-on-A=0.9252 m=0.9667 U=0.8372 C_COVER=0.8605 (attempts 733/722, 0.007 s)
* matched nodes: pi_A 20, pi_C 20; identical maps: True
* pi_A dominant types: size-3x7, size-2x6, size-3x6, cycle-6x6, size-2x5, size-2x4, size-4x4, size-3x3
* pi_C dominant types: size-3x7, size-2x6, size-3x6, cycle-6x6, size-2x5, size-2x4, size-4x4, size-3x3
* legality: pi_A ok=True, pi_C ok=True

## organisation_sensitive_gap

* query `2111` -> reference `4089` (atoms 16/17, bonds 18/19, 42/65 FULL occurrences)
* targets 2.90 / 1.02
* A=0.5143 C=0.5001 C-on-A=0.5001 m=0.486 U=0.5143 C_COVER=0.5143 (attempts 738/775, 0.004 s)
* matched nodes: pi_A 9, pi_C 9; identical maps: True
* pi_A dominant types: size-2x9, size-4x4, size-4x4, size-2x3, size-2x3, size-3x3, size-3x3, size-4x3
* pi_C dominant types: size-2x9, size-4x4, size-4x4, size-2x3, size-2x3, size-3x3, size-3x3, size-4x3
* legality: pi_A ok=True, pi_C ok=True

## weak_motif_support

* query `3592` -> reference `12` (atoms 115/8, bonds 118/8, 178/16 FULL occurrences)
* targets -0.94 / -0.08
* A=0.0643 C=0.0579 C-on-A=0.0579 m=0.0515 U=0.0562 C_COVER=0.0602 (attempts 307/305, 0.004 s)
* matched nodes: pi_A 5, pi_C 5; identical maps: True
* pi_A dominant types: size-2x3, size-3x3, size-2x2, size-4x2, cycle-6x2, size-2x1, size-2x1, size-2x1
* pi_C dominant types: size-2x3, size-3x3, size-2x2, size-4x2, cycle-6x2, size-2x1, size-2x1, size-2x1
* legality: pi_A ok=True, pi_C ok=True

## coherent_vs_bag_top3

* query `4105` (target 2.41); largest Top-3 replacement among 4200 cached queries
* Top-3 by BAG score: [2270, 4187, 1089]
* Top-3 by COHERENT score: [1195, 3077, 3353]
* reference-target means 2.72 vs 1.10 (|delta| 1.62); overlap 0/3


# Structural cases — real molecules, real instances, real residuals

Generated from `analysis/representation_costs.json` (CODE-ATOM / CODE-ALL / CODE-COVER) and `analysis/organisation_recovery.json` (union-type recovery). Every occurrence listed is a real induced subgraph of the frozen families whose FULL attribute key is a frozen CHECK FULL vocabulary entry. Nothing here is sampled from a model.

## A. Composition cases (CODE-COVER, decoder output verified)

### best_sparse_gain — graph 3872 (D_check), 17 atoms / 19 bonds

`N(c1ccccc1)c2ncnc3ccccc23`

* candidates: 44 real vocabulary instances; selected: 4
* bytes: CODE-ATOM 251 → CODE-ALL 224 → CODE-COVER 34
* residual: 0 vertices [], 0 physical bonds
* node coverage 1.000, edge coverage 1.000, edge multiplicity mean 1.05 (CODE-ALL: 4.74)

| motif id | size | canonical slots → molecule vertices | template |
|---:|---:|---|---|
| 309 | 6 | `[16, 7, 11, 9, 8, 10]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 4, 6: 2} |
| 379 | 6 | `[11, 16, 12, 15, 13, 14]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 6} |
| 465 | 3 | `[1, 7, 0]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 6: 1} |
| 515 | 6 | `[1, 2, 6, 3, 5, 4]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 6} |

### heavy_overlap — graph 4141 (D_fit), 34 atoms / 38 bonds

`Oc1cc(ccc1NC(=O)CN2CCOCC2)c3cccc4C(=O)C=C(Oc34)N5CCOCC5`

* candidates: 104 real vocabulary instances; selected: 14
* bytes: CODE-ATOM 499 → CODE-ALL 523 → CODE-COVER 82
* residual: 0 vertices [], 0 physical bonds
* node coverage 1.000, edge coverage 1.000, edge multiplicity mean 1.03 (CODE-ALL: 5.58)

| motif id | size | canonical slots → molecule vertices | template |
|---:|---:|---|---|
| 49 | 4 | `[8, 1, 6, 7]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 3, 6: 1} |
| 140 | 3 | `[8, 10, 11]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 6: 1} |
| 202 | 2 | `[8, 9]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 308 | 6 | `[27, 17, 21, 18, 20, 19]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 6} |
| 375 | 3 | `[22, 25, 24]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 377 | 4 | `[17, 3, 2, 4]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 4} |
| 378 | 4 | `[3, 6, 4, 5]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 4} |
| 488 | 3 | `[21, 22, 23]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 7: 1} |
| 499 | 3 | `[25, 27, 26]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 7: 1} |
| 514 | 2 | `[1, 2]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 564 | 2 | `[25, 28]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |
| 614 | 2 | `[1, 0]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 883 | 6 | `[29, 33, 30, 32, 28, 31]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 4, 6: 1, 7: 1} |
| 886 | 6 | `[12, 16, 13, 15, 11, 14]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 4, 6: 1, 7: 1} |

### many_residual_edges — graph 1397 (official_valid/test), 100 atoms / 103 bonds

`CC[C@H](C)[C@H](N)C1=N[C@@H](CS1)C(=O)N[C@@H](CC(C)C)C(=O)N[C@H](CCC(=O)O)C(=O)N[C@@H]([C@@H](C)CC)C(=O)N[C@H]2CCCCNC(=O)[C@H](CC(=O)N)NC(=O)[C@@H](CC(=O)O)NC(=O)[C@H](Cc3cnc[nH]3)NC(=O)[C@@H](Cc4ccccc4)NC(=O)[C@@H](NC(=O)[C@@H](CCCN)NC2=O)[C@@H](C)CC`

* candidates: 137 real vocabulary instances; selected: 56
* bytes: CODE-ATOM 1418 → CODE-ALL 697 → CODE-COVER 345
* residual: 1 vertices [7], 15 physical bonds
* node coverage 0.990, edge coverage 0.854, edge multiplicity mean 0.85 (CODE-ALL: 1.90)

| motif id | size | canonical slots → molecule vertices | template |
|---:|---:|---|---|
| 133 | 2 | `[25, 24]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 133 | 2 | `[49, 48]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 133 | 2 | `[57, 56]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 134 | 3 | `[19, 15, 14]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 136 | 4 | `[28, 23, 22, 21]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 3, 6: 1} |
| 148 | 3 | `[11, 9, 8]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 164 | 3 | `[36, 31, 30]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 6: 1} |
| 171 | 3 | `[36, 39, 38]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 6: 1} |
| 194 | 3 | `[11, 13, 12]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 194 | 3 | `[19, 21, 20]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 194 | 3 | `[28, 30, 29]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 200 | 3 | `[49, 51, 50]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 202 | 2 | `[25, 26]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 202 | 2 | `[36, 37]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 202 | 2 | `[57, 58]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 204 | 2 | `[25, 27]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 204 | 2 | `[57, 59]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 7: 1} |
| 251 | 3 | `[94, 40, 39]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 260 | 2 | `[53, 55]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 260 | 2 | `[71, 73]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 260 | 2 | `[82, 84]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 260 | 2 | `[86, 88]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 262 | 2 | `[45, 47]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 262 | 2 | `[61, 63]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 273 | 3 | `[45, 44, 46]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[53, 52, 54]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[61, 60, 62]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[71, 70, 72]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[82, 81, 83]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[86, 85, 87]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 273 | 3 | `[94, 93, 95]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 1, 6: 1, 7: 1} |
| 277 | 2 | `[6, 10]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 15: 1} |
| 515 | 6 | `[75, 76, 80, 77, 79, 78]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 6} |
| 520 | 4 | `[65, 66, 68, 67]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 3, 6: 1} |
| 538 | 3 | `[65, 68, 69]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 2, 6: 1} |
| 701 | 2 | `[16, 15]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 715 | 2 | `[16, 17]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 715 | 2 | `[16, 18]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 775 | 2 | `[23, 24]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 776 | 3 | `[89, 91, 90]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 820 | 2 | `[1, 0]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 820 | 2 | `[34, 35]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 820 | 2 | `[98, 99]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 823 | 3 | `[34, 33, 32]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 823 | 3 | `[98, 97, 96]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 824 | 3 | `[1, 3, 2]` | 3 nodes, 2 bonds, atomic-number-index histogram {5: 3} |
| 837 | 2 | `[56, 55]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 837 | 2 | `[74, 73]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 837 | 2 | `[89, 88]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 850 | 2 | `[48, 47]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 850 | 2 | `[64, 63]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 867 | 2 | `[91, 92]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |
| 877 | 4 | `[40, 43, 41, 42]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 4} |
| 982 | 2 | `[43, 44]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |
| 1029 | 2 | `[14, 13]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |
| 1060 | 2 | `[4, 5]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |

Residual physical bonds (kept explicitly in `R_E`):
* (2, 4) bond attrs [0, 0, 0]
* (4, 6) bond attrs [0, 0, 0]
* (6, 7) bond attrs [1, 0, 0]
* (7, 8) bond attrs [0, 0, 0]
* (9, 10) bond attrs [0, 0, 0]
* (31, 32) bond attrs [0, 0, 0]
* (47, 52) bond attrs [0, 0, 0]
* (55, 60) bond attrs [0, 0, 0]
* (63, 70) bond attrs [0, 0, 0]
* (64, 65) bond attrs [0, 0, 0]
* (73, 81) bond attrs [0, 0, 0]
* (74, 75) bond attrs [0, 0, 0]

### well_covered — graph 0 (D_fit), 24 atoms / 27 bonds

`Cn1c(CN2CCN(CC2)c3ccc(Cl)cc3)nc4ccccc14`

* candidates: 56 real vocabulary instances; selected: 10
* bytes: CODE-ATOM 354 → CODE-ALL 282 → CODE-COVER 65
* residual: 0 vertices [], 1 physical bonds
* node coverage 1.000, edge coverage 0.963, edge multiplicity mean 1.00 (CODE-ALL: 3.93)

| motif id | size | canonical slots → molecule vertices | template |
|---:|---:|---|---|
| 322 | 5 | `[18, 23, 2, 17, 1]` | 5 nodes, 5 bonds, atomic-number-index histogram {5: 3, 6: 2} |
| 378 | 4 | `[10, 13, 11, 12]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 4} |
| 378 | 4 | `[10, 13, 16, 15]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 4} |
| 379 | 6 | `[18, 23, 19, 22, 20, 21]` | 6 nodes, 6 bonds, atomic-number-index histogram {5: 6} |
| 564 | 2 | `[10, 7]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |
| 622 | 2 | `[13, 14]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 16: 1} |
| 815 | 4 | `[3, 5, 9, 4]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 3, 6: 1} |
| 875 | 2 | `[8, 9]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 2} |
| 890 | 4 | `[5, 6, 8, 7]` | 4 nodes, 3 bonds, atomic-number-index histogram {5: 3, 6: 1} |
| 1011 | 2 | `[0, 1]` | 2 nodes, 1 bonds, atomic-number-index histogram {5: 1, 6: 1} |

Residual physical bonds (kept explicitly in `R_E`):
* (2, 3) bond attrs [0, 0, 0]

## B. Organisation cases (what the counts cannot express)

### B208-E95 — S 3 nodes → L 4 nodes (COARSE)

* S instances 409, L instances 400, multiplicity histogram {'0': 9, '1': 400}
* K1 = 400 (= 1 × n_L exactly), K2 = 0, K3 = 0
* coverage: 400 S instances covered (400 by one L, 0 by 2+)
* union types: 0 ({}), combos {}
* K2 recovered from in-vocabulary larger structures: 0/0


### R1_104-145 — S 2 nodes → L 3 nodes (COARSE)

* S instances 3792, L instances 2174, multiplicity histogram {'0': 1627, '1': 2156, '2': 9}
* K1 = 2174 (= 1 × n_L exactly), K2 = 9, K3 = 0
* coverage: 2165 S instances covered (2156 by one L, 9 by 2+)
* union types: 1 ({'IN_FAMILY_NOT_IN_VOCAB': 1}), combos {'IN_FAMILY_NOT_IN_VOCAB': 9}
* K2 recovered from in-vocabulary larger structures: 0/9

* j=2: 4-node union type `IN_FAMILY_NOT_IN_VOCAB` ×9 combos. Example molecule 66, L node union [19, 20, 21, 25], shared S instance [19, 20]

### R2_690-818 — S 2 nodes → L 3 nodes (FULL)

* S instances 4183, L instances 2709, multiplicity histogram {'0': 1810, '1': 2045, '2': 320, '3': 8}
* K1 = 2709 (= 1 × n_L exactly), K2 = 344, K3 = 8
* coverage: 2373 S instances covered (2045 by one L, 328 by 2+)
* union types: 3 ({'IN_FROZEN_VOCAB': 2, 'OUTSIDE_ENUM_FAMILY': 1}), combos {'IN_FROZEN_VOCAB': 344, 'OUTSIDE_ENUM_FAMILY': 8}
* K2 recovered from in-vocabulary larger structures: 344/344

* j=2: 4-node union type `IN_FROZEN_VOCAB` ×291 combos. Example molecule 11, L node union [16, 3, 4, 15], shared S instance [3, 16]
* j=2: 4-node union type `IN_FROZEN_VOCAB` ×53 combos. Example molecule 297, L node union [5, 10, 11, 12], shared S instance [5, 11]
* j=3: 5-node union type `OUTSIDE_ENUM_FAMILY` ×8 combos. Example molecule 297, L node union [5, 6, 10, 11, 12], shared S instance [5, 11]

### R3_0-90 — S 2 nodes → L 3 nodes (COARSE)

* S instances 9225, L instances 3952, multiplicity histogram {'0': 5626, '1': 3248, '2': 349, '3': 2}
* K1 = 3952 (= 1 × n_L exactly), K2 = 355, K3 = 2
* coverage: 3599 S instances covered (3248 by one L, 351 by 2+)
* union types: 3 ({'IN_FAMILY_NOT_IN_VOCAB': 1, 'IN_FROZEN_VOCAB': 1, 'OUTSIDE_ENUM_FAMILY': 1}), combos {'IN_FAMILY_NOT_IN_VOCAB': 14, 'IN_FROZEN_VOCAB': 341, 'OUTSIDE_ENUM_FAMILY': 2}
* K2 recovered from in-vocabulary larger structures: 341/355

* j=2: 4-node union type `IN_FROZEN_VOCAB` ×341 combos. Example molecule 3, L node union [0, 1, 2, 3], shared S instance [1, 2]
* j=2: 4-node union type `IN_FAMILY_NOT_IN_VOCAB` ×14 combos. Example molecule 139, L node union [5, 6, 23, 8], shared S instance [6, 23]
* j=3: 5-node union type `OUTSIDE_ENUM_FAMILY` ×2 combos. Example molecule 442, L node union [32, 24, 25, 26, 31], shared S instance [25, 31]

### R4_925-786 — S 2 nodes → L 3 nodes (FULL)

* S instances 16511, L instances 3542, multiplicity histogram {'0': 9427, '1': 7084}
* K1 = 7084 (= 2 × n_L exactly), K2 = 0, K3 = 0
* coverage: 7084 S instances covered (7084 by one L, 0 by 2+)
* union types: 0 ({}), combos {}
* K2 recovered from in-vocabulary larger structures: 0/0


### R5_1042-1043 — S 2 nodes → L 3 nodes (FULL)

* S instances 11478, L instances 6167, multiplicity histogram {'0': 2226, '1': 6170, '2': 3082}
* K1 = 12334 (= 2 × n_L exactly), K2 = 3082, K3 = 0
* coverage: 9252 S instances covered (6170 by one L, 3082 by 2+)
* union types: 1 ({'IN_FROZEN_VOCAB': 1}), combos {'IN_FROZEN_VOCAB': 3082}
* K2 recovered from in-vocabulary larger structures: 3082/3082

* j=2: 4-node union type `IN_FROZEN_VOCAB` ×3082 combos. Example molecule 0, L node union [19, 20, 21, 22], shared S instance [20, 21]

### R6_216-280 — S 2 nodes → L 3 nodes (COARSE)

* S instances 23794, L instances 5094, multiplicity histogram {'0': 18778, '1': 4938, '2': 78}
* K1 = 5094 (= 1 × n_L exactly), K2 = 78, K3 = 0
* coverage: 5016 S instances covered (4938 by one L, 78 by 2+)
* union types: 1 ({'IN_FAMILY_NOT_IN_VOCAB': 1}), combos {'IN_FAMILY_NOT_IN_VOCAB': 78}
* K2 recovered from in-vocabulary larger structures: 0/78

* j=2: 4-node union type `IN_FAMILY_NOT_IN_VOCAB` ×78 combos. Example molecule 123, L node union [0, 1, 14, 15], shared S instance [1, 14]


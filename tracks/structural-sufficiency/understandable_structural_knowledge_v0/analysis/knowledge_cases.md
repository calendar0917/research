# Knowledge cases

One row per frozen case pair (single-cut MMP, label-blind construction). `dz` values are model predictions on the two molecules; `dy` is the label change. `additive decomposition` is exact: `dz = size-terms + count-change + norm-only`.

## HIV (13 cases)

| # | category | core | frag a -> b | dy | dz ADD-NN | dz XGB-ALL | verdict |
|---|----------|------|-------------|----|-----------|----------------|---------|
| 1 | additive_correct | `[1*]c1ccccc1SSc1ccccc1N` | `[1*]C(=O)O` -> `[1*]N` | +1.00 | +1.53 | +1.37 | additive follows the change |
| 2 | additive_correct | `[1*]CCCCCCCCCCCC(=O)O` | `[1*]C(=O)O` -> `[1*]SCC` | +1.00 | +0.28 | +0.69 | additive follows the change |
| 3 | additive_correct | `[1*]CCCCCCCC(=O)O` | `[1*]CC(=O)O` -> `[1*]CCCCBr` | +1.00 | +0.28 | +0.48 | additive follows the change |
| 4 | additive_wrong_strong_model_correct | `[1*]c1ncnc2sc(Nc3ccccc3)nc12` | `[1*]N` -> `[1*]O` | +1.00 | -0.35 | +0.18 | additive opposes the change |
| 5 | additive_wrong_strong_model_correct | `[1*][c-]1nc2ccccc2c(C)[n+]1=O` | `[1*]CSCCCC` -> `[1*]C` | -1.00 | +0.12 | -1.43 | additive opposes the change |
| 6 | additive_wrong_strong_model_correct | `[1*]SC[c-]1nc2ccccc2c(C)[n+]1=O` | `[1*]CCCC` -> `[1*]OCCO` | -1.00 | +0.27 | -0.31 | additive opposes the change |
| 7 | additive_wrong_strong_model_correct | `[1*]SC[c-]1nc2ccccc2c(C)[n+]1=O` | `[1*]CCCC` -> `[1*]C#N` | +1.00 | -0.32 | +1.15 | additive opposes the change |
| 8 | both_wrong | `[1*]c1c(OC)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1OC` | `[1*]OC` -> `[1*]O` | +1.00 | -0.20 | -0.11 | additive opposes the change |
| 9 | both_wrong | `[1*]c1cc(C(=O)Nc2ccc(C3=NCCN3)cc2)ccc1C(=O` | `[1*]Br` -> `[1*]SC` | -1.00 | +0.28 | +0.06 | additive opposes the change |
| 10 | both_wrong | `[1*]c1cc(C(=O)Nc2ccc(C3=NCCN3)cc2)ccc1C(=O` | `[1*]SC` -> `[1*]F` | +1.00 | -0.28 | -0.06 | additive opposes the change |
| 11 | same_transformation_different_direction | `[1*]c1ncnc2sc(Nc3ccccc3)nc12` | `[1*]N` -> `[1*]O` | +1.00 | -0.35 | +0.18 | additive opposes the change |
| 12 | same_transformation_different_direction | `[1*]c1ccc(-c2cc(=O)c3c(OC)c(OC)c(OC)cc3o2)` | `[1*]O` -> `[1*]OC` | -1.00 | -0.58 | -0.39 | additive follows the change |
| 13 | same_transformation_different_direction | `[1*]c1c(OC)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1OC` | `[1*]OC` -> `[1*]O` | +1.00 | -0.20 | -0.11 | additive opposes the change |

### HIV-01 — additive_correct

`[1*]c1ccccc1SSc1ccccc1N` with `[1*]C(=O)O` -> `[1*]N` (dy = +1.00).

- additive Δz = +0.858 = size +0.215 + count-change +0.630 + norm-only +0.013
- structures whose count changes: 40; structures that only shift through normalisation: 29
- largest count-change terms: FULL col 3043 (+0.242); FULL col 1723 (+0.144); FULL col 2529 (+0.126)
- largest norm-only terms: COARSE col 138 (-0.028); COARSE col 367 (+0.019); COARSE col 418 (-0.019)

### HIV-02 — additive_correct

`[1*]CCCCCCCCCCCC(=O)O` with `[1*]C(=O)O` -> `[1*]SCC` (dy = +1.00).

- additive Δz = +0.761 = size +0.000 + count-change +0.761 + norm-only +0.000
- structures whose count changes: 30; structures that only shift through normalisation: 0
- largest count-change terms: FULL col 2728 (+0.142); FULL col 1644 (+0.141); FULL col 1518 (+0.103)
- largest norm-only terms: 

### HIV-03 — additive_correct

`[1*]CCCCCCCC(=O)O` with `[1*]CC(=O)O` -> `[1*]CCCCBr` (dy = +1.00).

- additive Δz = +0.680 = size +0.072 + count-change +0.608 + norm-only +0.000
- structures whose count changes: 28; structures that only shift through normalisation: 0
- largest count-change terms: FULL col 765 (-0.179); FULL col 1471 (-0.174); FULL col 2728 (+0.166)
- largest norm-only terms: 

### HIV-04 — additive_wrong_strong_model_correct

`[1*]c1ncnc2sc(Nc3ccccc3)nc12` with `[1*]N` -> `[1*]O` (dy = +1.00).

- additive Δz = -0.016 = size +0.000 + count-change -0.016 + norm-only +0.000
- structures whose count changes: 26; structures that only shift through normalisation: 0
- largest count-change terms: COARSE col 541 (+0.103); COARSE col 490 (-0.096); FULL col 3075 (-0.090)
- largest norm-only terms: 

### HIV-05 — additive_wrong_strong_model_correct

`[1*][c-]1nc2ccccc2c(C)[n+]1=O` with `[1*]CSCCCC` -> `[1*]C` (dy = -1.00).

- additive Δz = -0.044 = size -0.444 + count-change +0.764 + norm-only -0.364
- structures whose count changes: 16; structures that only shift through normalisation: 50
- largest count-change terms: FULL col 2599 (+0.268); FULL col 1521 (+0.145); FULL col 773 (+0.094)
- largest norm-only terms: COARSE col 367 (-0.030); COARSE col 111 (-0.023); FULL col 2498 (-0.021)

### HIV-06 — additive_wrong_strong_model_correct

`[1*]SC[c-]1nc2ccccc2c(C)[n+]1=O` with `[1*]CCCC` -> `[1*]OCCO` (dy = -1.00).

- additive Δz = +0.108 = size +0.000 + count-change +0.108 + norm-only +0.000
- structures whose count changes: 26; structures that only shift through normalisation: 0
- largest count-change terms: FULL col 2599 (+0.268); COARSE col 227 (-0.193); FULL col 1521 (+0.145)
- largest norm-only terms: 

### HIV-07 — additive_wrong_strong_model_correct

`[1*]SC[c-]1nc2ccccc2c(C)[n+]1=O` with `[1*]CCCC` -> `[1*]C#N` (dy = +1.00).

- additive Δz = -0.096 = size +0.215 + count-change -0.441 + norm-only +0.130
- structures whose count changes: 17; structures that only shift through normalisation: 52
- largest count-change terms: FULL col 2599 (-0.268); FULL col 1521 (-0.145); FULL col 1222 (+0.101)
- largest norm-only terms: COARSE col 367 (+0.010); COARSE col 111 (+0.008); FULL col 2498 (+0.007)

### HIV-08 — both_wrong

`[1*]c1c(OC)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1OC` with `[1*]OC` -> `[1*]O` (dy = +1.00).

- additive Δz = -0.024 = size +0.088 + count-change -0.194 + norm-only +0.082
- structures whose count changes: 18; structures that only shift through normalisation: 75
- largest count-change terms: FULL col 2962 (+0.152); FULL col 1452 (-0.052); FULL col 769 (-0.048)
- largest norm-only terms: COARSE col 367 (+0.008); COARSE col 111 (+0.005); FULL col 1616 (+0.005)

### HIV-09 — both_wrong

`[1*]c1cc(C(=O)Nc2ccc(C3=NCCN3)cc2)ccc1C(=O)Nc1ccc(C2=NCCN2)cc1` with `[1*]Br` -> `[1*]SC` (dy = -1.00).

- additive Δz = +0.233 = size +0.078 + count-change +0.140 + norm-only +0.016
- structures whose count changes: 24; structures that only shift through normalisation: 100
- largest count-change terms: FULL col 1885 (-0.109); FULL col 909 (-0.085); COARSE col 594 (+0.076)
- largest norm-only terms: FULL col 2463 (+0.007); FULL col 2804 (-0.005); COARSE col 367 (+0.005)

### HIV-10 — both_wrong

`[1*]c1cc(C(=O)Nc2ccc(C3=NCCN3)cc2)ccc1C(=O)Nc1ccc(C2=NCCN2)cc1` with `[1*]SC` -> `[1*]F` (dy = +1.00).

- additive Δz = -0.099 = size -0.078 + count-change -0.006 + norm-only -0.016
- structures whose count changes: 25; structures that only shift through normalisation: 100
- largest count-change terms: FULL col 1885 (+0.109); FULL col 909 (+0.085); COARSE col 594 (-0.076)
- largest norm-only terms: FULL col 2463 (-0.007); FULL col 2804 (+0.005); COARSE col 367 (-0.005)

### HIV-11 — same_transformation_different_direction

`[1*]c1ncnc2sc(Nc3ccccc3)nc12` with `[1*]N` -> `[1*]O` (dy = +1.00).

- additive Δz = -0.016 = size +0.000 + count-change -0.016 + norm-only +0.000
- structures whose count changes: 26; structures that only shift through normalisation: 0
- largest count-change terms: COARSE col 541 (+0.103); COARSE col 490 (-0.096); FULL col 3075 (-0.090)
- largest norm-only terms: 

### HIV-12 — same_transformation_different_direction

`[1*]c1ccc(-c2cc(=O)c3c(OC)c(OC)c(OC)cc3o2)cc1` with `[1*]O` -> `[1*]OC` (dy = -1.00).

- additive Δz = -0.525 = size +0.086 + count-change -0.692 + norm-only +0.082
- structures whose count changes: 14; structures that only shift through normalisation: 76
- largest count-change terms: FULL col 2476 (-0.173); FULL col 2477 (-0.134); FULL col 2492 (-0.102)
- largest norm-only terms: COARSE col 367 (+0.008); COARSE col 111 (+0.005); FULL col 1616 (+0.005)

### HIV-13 — same_transformation_different_direction

`[1*]c1c(OC)cc2oc(-c3ccc(O)cc3)cc(=O)c2c1OC` with `[1*]OC` -> `[1*]O` (dy = +1.00).

- additive Δz = -0.024 = size +0.088 + count-change -0.194 + norm-only +0.082
- structures whose count changes: 18; structures that only shift through normalisation: 75
- largest count-change terms: FULL col 2962 (+0.152); FULL col 1452 (-0.052); FULL col 769 (-0.048)
- largest norm-only terms: COARSE col 367 (+0.008); COARSE col 111 (+0.005); FULL col 1616 (+0.005)

## Lipo (8 cases)

| # | category | core | frag a -> b | dy | dz L-ADD | dz L-JOINT | verdict |
|---|----------|------|-------------|----|-----------|----------------|---------|
| 1 | additive_correct | `[1*]c1ccc(S(=O)(=O)N2CCC[C@H](n3cc(C)c(=O)` | `[1*]OC` -> `[1*]C(=O)O` | -4.01 | -1.60 | -3.87 | additive follows the change |
| 2 | additive_correct | `[1*]c1ccc(S(=O)(=O)N2CCC[C@H](n3cc(C)c(=O)` | `[1*]CO` -> `[1*]C(=O)O` | -3.97 | -1.60 | -3.67 | additive follows the change |
| 3 | additive_correct | `[1*]n1cc(-c2cc(NC3CC3)n3ncc(C#N)c3n2)c2cc(` | `[1*]C` -> `[1*]CCC(=O)O` | -3.81 | -2.08 | -3.59 | additive follows the change |
| 4 | additive_wrong_strong_model_correct | `[1*]C[C@H]1CN(c2ccc(C3=CCS(=O)(=O)CC3)c(F)` | `[1*]n1cc(C)nn1` -> `[1*]n1nncc1F` | +2.29 | -0.18 | +2.28 | additive opposes the change |
| 5 | additive_wrong_strong_model_correct | `[1*][C@H]1C[C@@H](n2nnc3c(N[C@@H]4C[C@H]4c` | `[1*]C(N)=O` -> `[1*]O` | -1.92 | +0.19 | -1.90 | additive opposes the change |
| 6 | additive_wrong_strong_model_correct | `[1*][C@H]1C[C@@H](n2nnc3c(N[C@@H]4C[C@H]4c` | `[1*]C(N)=O` -> `[1*]OCCO` | +1.82 | -0.02 | +1.78 | additive opposes the change |
| 7 | additive_wrong_strong_model_correct | `[1*]CC(=O)N1CCN(c2ccc(Nc3nccc(-c4cnc(C)n4C` | `[1*]O` -> `[1*]N(C)C` | +1.62 | -0.43 | +1.34 | additive opposes the change |
| 8 | both_wrong | `[1*][C@H](CCN1CCC(N(CC)C(=O)Cc2ccc(S(C)(=O` | `[1*]c1cccc(F)c1` -> `[1*]c1cc(F)cc(F)c1` | -0.70 | +0.04 | +0.09 | additive opposes the change |

### Lipo-01 — additive_correct

`[1*]c1ccc(S(=O)(=O)N2CCC[C@H](n3cc(C)c(=O)[nH]c3=O)C2)cc1Oc1cccc(Cl)c1` with `[1*]OC` -> `[1*]C(=O)O` (dy = -4.01).

- additive Δz = -1.501 = size +0.007 + count-change -1.500 + norm-only -0.008
- structures whose count changes: 36; structures that only shift through normalisation: 121
- largest count-change terms: FULL col 648 (-0.383); COARSE col 211 (-0.257); FULL col 534 (-0.167)
- largest norm-only terms: COARSE col 65 (-0.005); FULL col 980 (-0.004); FULL col 1446 (+0.003)

### Lipo-02 — additive_correct

`[1*]c1ccc(S(=O)(=O)N2CCC[C@H](n3cc(C)c(=O)[nH]c3=O)C2)cc1Oc1cccc(Cl)c1` with `[1*]CO` -> `[1*]C(=O)O` (dy = -3.97).

- additive Δz = -1.367 = size +0.007 + count-change -1.361 + norm-only -0.013
- structures whose count changes: 19; structures that only shift through normalisation: 134
- largest count-change terms: FULL col 648 (-0.383); COARSE col 211 (-0.257); FULL col 534 (-0.167)
- largest norm-only terms: COARSE col 65 (-0.005); FULL col 980 (-0.004); FULL col 1446 (+0.003)

### Lipo-03 — additive_correct

`[1*]n1cc(-c2cc(NC3CC3)n3ncc(C#N)c3n2)c2cc(NC(C)=O)ccc21` with `[1*]C` -> `[1*]CCC(=O)O` (dy = -3.81).

- additive Δz = -1.555 = size +0.037 + count-change -1.521 + norm-only -0.071
- structures whose count changes: 20; structures that only shift through normalisation: 126
- largest count-change terms: FULL col 648 (-0.394); COARSE col 102 (-0.313); COARSE col 211 (-0.265)
- largest norm-only terms: COARSE col 248 (-0.018); FULL col 980 (-0.015); COARSE col 305 (+0.013)

### Lipo-04 — additive_wrong_strong_model_correct

`[1*]C[C@H]1CN(c2ccc(C3=CCS(=O)(=O)CC3)c(F)c2)C(=O)O1` with `[1*]n1cc(C)nn1` -> `[1*]n1nncc1F` (dy = +2.29).

- additive Δz = +0.801 = size +0.000 + count-change +0.801 + norm-only +0.000
- structures whose count changes: 32; structures that only shift through normalisation: 0
- largest count-change terms: FULL col 1123 (+0.311); FULL col 1338 (+0.145); FULL col 1349 (+0.122)
- largest norm-only terms: 

### Lipo-05 — additive_wrong_strong_model_correct

`[1*][C@H]1C[C@@H](n2nnc3c(N[C@@H]4C[C@H]4c4ccccc4)nc(SCCC)nc32)[C@H](O)[C@@H]1O` with `[1*]C(N)=O` -> `[1*]O` (dy = -1.92).

- additive Δz = +0.036 = size +0.015 + count-change +0.068 + norm-only -0.047
- structures whose count changes: 31; structures that only shift through normalisation: 110
- largest count-change terms: FULL col 1474 (+0.169); COARSE col 100 (+0.159); FULL col 1549 (-0.131)
- largest norm-only terms: COARSE col 321 (-0.006); COARSE col 93 (-0.005); COARSE col 59 (+0.005)

### Lipo-06 — additive_wrong_strong_model_correct

`[1*][C@H]1C[C@@H](n2nnc3c(N[C@@H]4C[C@H]4c4ccccc4)nc(SCCC)nc32)[C@H](O)[C@@H]1O` with `[1*]C(N)=O` -> `[1*]OCCO` (dy = +1.82).

- additive Δz = +0.160 = size +0.007 + count-change +0.175 + norm-only -0.022
- structures whose count changes: 36; structures that only shift through normalisation: 110
- largest count-change terms: COARSE col 100 (-0.294); COARSE col 97 (-0.170); FULL col 1549 (+0.145)
- largest norm-only terms: COARSE col 321 (-0.003); COARSE col 93 (-0.002); COARSE col 59 (+0.002)

### Lipo-07 — additive_wrong_strong_model_correct

`[1*]CC(=O)N1CCN(c2ccc(Nc3nccc(-c4cnc(C)n4C(C)C)n3)cc2)CC1` with `[1*]O` -> `[1*]N(C)C` (dy = +1.62).

- additive Δz = -0.242 = size +0.015 + count-change -0.218 + norm-only -0.038
- structures whose count changes: 18; structures that only shift through normalisation: 106
- largest count-change terms: FULL col 1315 (-0.110); COARSE col 101 (+0.098); FULL col 1320 (-0.086)
- largest norm-only terms: COARSE col 65 (-0.010); COARSE col 376 (+0.006); COARSE col 93 (-0.005)

### Lipo-08 — both_wrong

`[1*][C@H](CCN1CCC(N(CC)C(=O)Cc2ccc(S(C)(=O)=O)cc2)CC1)c1ccc(S(C)(=O)=O)cc1` with `[1*]c1cccc(F)c1` -> `[1*]c1cc(F)cc(F)c1` (dy = -0.70).

- additive Δz = +0.107 = size +0.020 + count-change +0.087 + norm-only +0.000
- structures whose count changes: 9; structures that only shift through normalisation: 82
- largest count-change terms: FULL col 1088 (+0.027); FULL col 1105 (-0.026); FULL col 980 (+0.025)
- largest norm-only terms: FULL col 843 (-0.003); COARSE col 222 (-0.003); COARSE col 220 (-0.003)

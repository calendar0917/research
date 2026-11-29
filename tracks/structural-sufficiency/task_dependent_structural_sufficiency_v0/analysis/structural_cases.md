# Structural cases — TDSS-v0

Selection was frozen from structure and labels only (`analysis/case_selection.json`), before any new-model error was inspected. All nine new arms were fitted on D_fit; these D_check molecules are held out for every new arm. Contributions are arithmetic decompositions of the additive CONT model, not chemical causal effects.

## Case 1 — nn_small_1

- rule: count-neighbour, |dy|<=0.25, ascending distance then hash
- rows: 420, 759; true ΔlogD = -0.050 (y = 2.410, 2.460)
- SMILES i: `COc1ccc2nc(N[C@H]3CCC[C@@H](C3)NCc4ccsc4)cc(C)c2c1`
- SMILES j: `COc1ccc2c(C)cc(N[C@H]3CCC[C@@H](C3)NCc4ccsc4)nc2c1`
- maximum common substructure (descriptive): `[#6]1:[#6]:[#6]:[#6]2:[#6](:[#6]:1):[#6](:[#6]:[#6](:[#7]:2)-[#7]-[#6]1-[#6]-[#6]-[#6]-[#6](-[#6]-1)-[#7]-[#6]-[#6]1:[#6]:[#6]:[#16]:[#6]:1)-[#6]` (25 atoms)
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_01.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| total L1 count change | | | | | 0 |

**Count collision:** the 1527-column CHECK count vector is identical for the two molecules; ADD and MLP therefore cannot represent any difference, while GINE still sees the raw attributed graph. This is the representation limit measured by SRSR-v0.

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | +0.000 | +0.000 (wrong) | +0.000 (wrong) |
| MLP | +0.000 | +0.000 (wrong) | +0.000 (wrong) |
| GINE | +0.033 | -0.001 (correct) | -0.027 (correct) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 1 / 1 | 1 / 1 | 2 / 2 | 1 / 1 |
| MLP | 1 / 1 | 1 / 1 | 2 / 2 | 1 / 1 |
| GINE | 1 / 1 | 0 / 0 | 2 / 2 | 1 / 1 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| (no non-zero count or contribution difference) | | | 0 |
| **sum** | | | **+0.00000** |
| observed CONT Δpred | | | +0.00000 |
| closure abs error | | | 0.00e+00 |

## Case 2 — nn_small_2

- rule: count-neighbour, |dy|<=0.25, ascending distance then hash
- rows: 471, 3024; true ΔlogD = +0.180 (y = 2.940, 2.760)
- SMILES i: `NC(=O)c1cnc(N[C@H]2CCCNC2)c3cc(sc13)c4ccc(F)c(Cl)c4`
- SMILES j: `NC(=O)c1cnc(N[C@H]2CCCNC2)c3cc(sc13)c4ccc(Cl)c(F)c4`
- maximum common substructure (descriptive): `[#7]-[#6](=[#8])-[#6]1:[#6]:[#7]:[#6](:[#6]2:[#6]:1:[#16]:[#6](:[#6]:2)-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1)-[#7]-[#6]1-[#6]-[#6]-[#6]-[#7]-[#6]-1` (25 atoms)
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_02.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| total L1 count change | | | | | 0 |

**Count collision:** the 1527-column CHECK count vector is identical for the two molecules; ADD and MLP therefore cannot represent any difference, while GINE still sees the raw attributed graph. This is the representation limit measured by SRSR-v0.

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | +0.000 | +0.000 (wrong) | +0.000 (wrong) |
| MLP | +0.000 | +0.000 (wrong) | +0.000 (wrong) |
| GINE | +0.022 | -0.037 (wrong) | -0.052 (wrong) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 1 / 1 | 0 / 0 | 2 / 2 | 1 / 1 |
| MLP | 1 / 1 | 0 / 0 | 2 / 2 | 1 / 1 |
| GINE | 1 / 1 | 0 / 0 | 2 / 2 | 0 / 0 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| (no non-zero count or contribution difference) | | | 0 |
| **sum** | | | **+0.00000** |
| observed CONT Δpred | | | +0.00000 |
| closure abs error | | | 0.00e+00 |

## Case 3 — nn_large_1

- rule: count-neighbour, |dy|>2, ascending distance then hash
- rows: 1121, 2105; true ΔlogD = -2.450 (y = -1.360, 1.090)
- SMILES i: `OC(=O)c1ccccc1O`
- SMILES j: `NC(=O)c1ccccc1O`
- maximum common substructure (descriptive): `[#6](=[#8])-[#6]1:[#6]:[#6]:[#6]:[#6]:[#6]:1-[#8]` (9 atoms)
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_03.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| `(((5, 5, 0), (5, 5, 1), (5, 5, 1), (6, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | 0 | 2 | -2 |
| `(((5, 5, 0), (5, 5, 1), (5, 5, 1), (7, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | 2 | 0 | +2 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (6, 0, 3, 5, 2, 0, 1, 0, 0)),` | size-2 | FULL | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (6, 0, 3, 5, 2, 0, 1, 0, 0), ` | size-3 | FULL | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-4 | FULL | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-4 | FULL | 1 | 0 | +1 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (7, 0, 2, 5, 1, 0, 1, 0, 0)),` | size-2 | FULL | 1 | 0 | +1 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-3 | FULL | 1 | 0 | +1 |
| total L1 count change | | | | | 22 |

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | -2.387 | -1.216 (correct) | -1.873 (correct) |
| MLP | -1.617 | +0.056 (wrong) | -0.085 (correct) |
| GINE | -0.401 | +0.815 (wrong) | +1.057 (wrong) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| MLP | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| GINE | 0 / 0 | 0 / 0 | 0 / 0 | 1 / 0 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (7, 0, 2, 5, 1, 0, 1, 0, 0)),` | size-2 | FULL | -0.80530 |
| `(((5, 5, 0), (7, 5, 0), (7, 5, 0)), ((0, 1, (0,)), (0, 2, (1` | size-3 | COARSE | -0.63981 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-3 | FULL | -0.40684 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-4 | FULL | -0.25623 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-4 | FULL | -0.23712 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (6, 0, 3, 5, 2, 0, 1, 0, 0)),` | size-2 | FULL | +0.12395 |
| `(((5, 5, 0), (5, 5, 1), (7, 5, 0), (7, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | -0.11657 |
| `(((5, 5, 0), (5, 5, 1), (7, 5, 0)), ((0, 1, (0,)), (0, 2, (0` | size-3 | COARSE | -0.10284 |
| `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (5, 0, 3, 5, 0, 0, 1, 1, 1), ` | size-4 | FULL | +0.05872 |
| `(((5, 5, 0), (5, 5, 1), (5, 5, 1), (7, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | -0.05629 |
| **sum** | | | **-2.38651** |
| observed CONT Δpred | | | -2.38651 |
| closure abs error | | | 1.62e-08 |

## Case 4 — nn_large_2

- rule: count-neighbour, |dy|>2, ascending distance then hash
- rows: 1852, 3360; true ΔlogD = +3.390 (y = 2.700, -0.690)
- SMILES i: `Cc1c(OCC(F)(F)F)ccnc1C[S+]([O-])c2nc3ccccc3[nH]2`
- SMILES j: `COCCCOc1ccnc(C[S+]([O-])c2nc3ccccc3[nH]2)c1C`
- maximum common substructure (descriptive): `[#6]-[#6]1:[#6](-[#8]-[#6]-[#6]):[#6]:[#6]:[#7]:[#6]:1-[#6]-[#16](-[#8])-[#6]1:[#7]:[#6]2:[#6](:[#7]:1):[#6]:[#6]:[#6]:[#6]:2` (22 atoms)
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_04.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (8, 0, 1, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | 3 | 0 | +3 |
| `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (8, 0, 1, 5, 0, 0, 2, 0, 0), ` | size-3 | FULL | 3 | 0 | +3 |
| `(((5, 5, 0), (8, 5, 0), (8, 5, 0)), ((0, 1, (0,)), (0, 2, (0` | size-3 | COARSE | 3 | 0 | +3 |
| `(((5, 5, 0), (8, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | 3 | 0 | +3 |
| `(((5, 5, 0), (5, 5, 0), (8, 5, 0)), ((0, 1, (0,)), (1, 2, (0` | size-3 | COARSE | 3 | 0 | +3 |
| `(((5, 5, 0), (5, 5, 0), (8, 5, 0), (8, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | 3 | 0 | +3 |
| `(((5, 5, 0), (5, 5, 0), (5, 5, 0), (7, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | 0 | 2 | -2 |
| `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0)),` | size-2 | FULL | 0 | 2 | -2 |
| total L1 count change | | | | | 40 |

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | +0.337 | +0.118 (correct) | +0.257 (correct) |
| MLP | +0.533 | +0.001 (correct) | +0.392 (correct) |
| GINE | +0.722 | -0.593 (wrong) | +0.543 (correct) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 1 / 0 | 1 / 1 | 2 / 0 | 2 / 2 |
| MLP | 1 / 0 | 1 / 1 | 2 / 0 | 2 / 2 |
| GINE | 1 / 0 | 0 / 1 | 2 / 0 | 2 / 1 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| `(((5, 5, 0), (5, 5, 0), (7, 5, 0)), ((0, 2, (0,)), (1, 2, (0` | size-3 | COARSE | -0.08599 |
| `(((5, 5, 0), (7, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | +0.08273 |
| `(((5, 5, 0), (5, 5, 0), (8, 5, 0), (8, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | +0.07092 |
| `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (8, 0, 1, 5, 0, 0, 2, 0, 0), ` | size-3 | FULL | +0.06839 |
| `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (8, 0, 1, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | +0.06758 |
| `(((5, 5, 0), (8, 5, 0), (8, 5, 0), (8, 5, 0)), ((0, 1, (0,))` | size-4 | COARSE | +0.06357 |
| `(((5, 5, 0), (8, 5, 0), (8, 5, 0)), ((0, 1, (0,)), (0, 2, (0` | size-3 | COARSE | +0.05807 |
| `(((5, 5, 0), (8, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | +0.05674 |
| `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (8, 0, 1, 5, 0, 0, 2, 0, 0), ` | size-4 | FULL | +0.05345 |
| `(((5, 0, 4, 5, 3, 0, 2, 0, 0), (7, 0, 2, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | -0.05248 |
| **sum** | | | **+0.33681** |
| observed CONT Δpred | | | +0.33681 |
| closure abs error | | | 2.06e-07 |

## Case 5 — mmp_pos

- rule: MMP pair, |dy|>=0.5, sha256(row-pair) order
- rows: 2091, 1773; true ΔlogD = +0.770 (y = 2.780, 2.010)
- SMILES i: `NC(=O)c1cnc(N[C@H]2CCCNC2)c3cc(sc13)c4ccc(Cl)cc4`
- SMILES j: `NC(=O)c1cnc(N[C@H]2CCCNC2)c3cc(sc13)c4ccc(F)cc4`
- MMP common core: `[1*]c1ccc(-c2cc3c(N[C@H]4CCCNC4)ncc(C(N)=O)c3s2)cc1`
- replacement i: `[1*]Cl`; replacement j: `[1*]F`
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_05.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| `(((5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (` | size-3 | COARSE | 2 | 0 | +2 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,))` | size-4 | COARSE | 0 | 2 | -2 |
| `(((5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | 0 | 2 | -2 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)` | size-4 | COARSE | 2 | 0 | +2 |
| `(((5, 5, 1), (16, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | 1 | 0 | +1 |
| `(((5, 5, 1), (8, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0))` | size-2 | FULL | 1 | 0 | +1 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (8, 0, 1, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | 0 | 1 | -1 |
| total L1 count change | | | | | 14 |

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | +0.252 | +0.208 (correct) | +0.273 (correct) |
| MLP | +0.307 | +0.427 (correct) | +0.705 (correct) |
| GINE | +0.305 | +0.193 (correct) | +0.122 (correct) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 1 / 0 | 0 / 0 | 2 / 1 | 1 / 1 |
| MLP | 1 / 0 | 0 / 0 | 2 / 1 | 1 / 0 |
| GINE | 1 / 0 | 0 / 0 | 2 / 1 | 0 / 0 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)` | size-4 | COARSE | +0.10386 |
| `(((5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (` | size-3 | COARSE | +0.09396 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 2, (3,)` | size-4 | COARSE | +0.09047 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0))` | size-2 | FULL | +0.08024 |
| `(((5, 5, 1), (16, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | +0.06856 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,))` | size-4 | COARSE | -0.04866 |
| `(((5, 5, 1), (8, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | -0.03884 |
| `(((5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | -0.03544 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (8, 0, 1, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | -0.03315 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 2, (3,))` | size-4 | COARSE | -0.02859 |
| **sum** | | | **+0.25240** |
| observed CONT Δpred | | | +0.25240 |
| closure abs error | | | 7.36e-08 |

## Case 6 — mmp_neg

- rule: MMP pair, |dy|<0.5, sha256(row-pair) order
- rows: 1449, 693; true ΔlogD = +0.360 (y = 3.600, 3.240)
- SMILES i: `Oc1cc(O)c2C(=O)C(=COc2c1)c3ccc(F)cc3`
- SMILES j: `Oc1cc(O)c2C(=O)C(=COc2c1)c3ccc(cc3)[N+](=O)[O-]`
- MMP common core: `[1*]c1ccc(-c2coc3cc(O)cc(O)c3c2=O)cc1`
- replacement i: `[1*]F`; replacement j: `[1*][N+](=O)[O-]`
- structure image: `tracks/structural-sufficiency/task_dependent_structural_sufficiency_v0/analysis/figures/tdss_case_06.png`

| structure column | family | granularity | count i | count j | Δcount |
|---|---|---|---:|---:|---:|
| `(((5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | 2 | 0 | +2 |
| `(((5, 5, 1), (5, 5, 1), (6, 6, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | 0 | 2 | -2 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,))` | size-4 | COARSE | 2 | 0 | +2 |
| `(((6, 0, 3, 6, 0, 0, 1, 0, 0), (7, 0, 1, 5, 0, 0, 1, 0, 0)),` | size-2 | FULL | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (6, 0, 3, 6, 0, 0, 1, 0, 0)),` | size-2 | FULL | 0 | 1 | -1 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (6, 0, 3, 6, 0, 0, 1, 0, 0), ` | size-3 | FULL | 0 | 1 | -1 |
| `(((6, 0, 3, 6, 0, 0, 1, 0, 0), (7, 0, 1, 4, 0, 0, 1, 0, 0)),` | size-2 | FULL | 0 | 1 | -1 |
| `(((6, 0, 3, 6, 0, 0, 1, 0, 0), (7, 0, 1, 4, 0, 0, 1, 0, 0), ` | size-3 | FULL | 0 | 1 | -1 |
| total L1 count change | | | | | 21 |

| model | CONT Δpred | Q2 Δpred (order) | Q4 Δpred (order) |
|---|---:|---|---|
| ADD | -0.056 | +0.022 (correct) | -0.062 (wrong) |
| MLP | -0.223 | -0.066 (wrong) | -0.193 (wrong) |
| GINE | +0.467 | +0.274 (correct) | -0.149 (wrong) |

Q2/Q4 interval prediction (nearest representative):

| model | true Q2 | pred Q2 | true Q4 | pred Q4 |
|---|---|---|---|---|
| ADD | 1 / 1 | 1 / 1 | 3 / 3 | 2 / 2 |
| MLP | 1 / 1 | 1 / 1 | 3 / 3 | 3 / 3 |
| GINE | 1 / 1 | 0 / 0 | 3 / 3 | 3 / 3 |

ADD-CONT contribution closure (top |Δ| columns):

| column | family | granularity | Δcontribution (original units) |
|---|---|---|---:|
| `(((5, 5, 1), (5, 5, 1), (6, 6, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | -0.11466 |
| `(((5, 5, 1), (6, 6, 0), (7, 5, 0)), ((0, 1, (0,)), (1, 2, (1` | size-3 | COARSE | -0.05205 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,))` | size-4 | COARSE | +0.04816 |
| `size:log1p_n_bonds` | size | SIZE | -0.04754 |
| `size:log1p_n_atoms` | size | SIZE | -0.04554 |
| `(((5, 5, 1), (8, 5, 0)), ((0, 1, (0,)),))` | size-2 | COARSE | +0.04287 |
| `(((5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 1, (3,)), (1, 2, (0` | size-3 | COARSE | +0.03872 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (8, 0, 1, 5, 0, 0, 2, 0, 0)),` | size-2 | FULL | +0.03850 |
| `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (8, 5, 0)), ((0, 2, (3,))` | size-4 | COARSE | +0.03321 |
| `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (6, 0, 3, 6, 0, 0, 1, 0, 0), ` | size-3 | FULL | -0.02869 |
| **sum** | | | **-0.05550** |
| observed CONT Δpred | | | -0.05550 |
| closure abs error | | | 4.73e-08 |


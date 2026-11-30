# SPBA-v0 structural cases

Each case is a row from `D_check` or `Official Valid` (the Official Test split is
never read). `unseen_mass_l5` is the fraction of the molecule's atoms whose level-5
recursive computation key never occurs in `D_fit`. `nearest_train_tanimoto` is the best ECFP4 Tanimoto to any *other* `D_fit` molecule.

## R2 gain over COUNT (largest 3)

| row | split | atoms | target | P-COUNT | P-R2 | P-GINE5 | R2-EARLY | R2-UNBIND | unseen l5 | max Tanimoto | scaffold support | scaffold |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 2400 | D_check | 20 | 1.530 | 1.856 (+0.326) | -0.841 (-2.371) | 1.299 (-0.231) | 0.782 (-0.748) | -0.138 (-1.668) | 1.00 | 0.22 | 0 | `c1ccc(C2=NCCO2)cc1` |
| 2122 | D_check | 28 | 1.870 | 3.141 (+1.271) | 0.630 (-1.240) | 2.066 (+0.196) | 2.131 (+0.261) | 0.811 (-1.059) | 1.00 | 0.24 | 0 | `O=C1C=CC2C(=C1)CCC1C3CCCC3CCC21` |
| 1107 | D_check | 15 | 1.180 | 1.850 (+0.670) | -0.312 (-1.492) | 1.773 (+0.593) | -0.053 (-1.233) | -0.081 (-1.261) | 0.93 | 0.42 | 0 | `c1ccccc1` |

## R2 loss against COUNT (largest 3)

| row | split | atoms | target | P-COUNT | P-R2 | P-GINE5 | R2-EARLY | R2-UNBIND | unseen l5 | max Tanimoto | scaffold support | scaffold |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1121 | D_check | 10 | -1.360 | -0.522 (+0.838) | 3.668 (+5.028) | 0.089 (+1.449) | 3.047 (+4.407) | 2.459 (+3.819) | 1.00 | 0.42 | 0 | `c1ccccc1` |
| 3592 | D_check | 115 | -0.940 | -1.621 (-0.681) | 0.609 (+1.549) | -1.251 (-0.311) | -2.262 (-1.322) | -2.861 (-1.921) | 0.93 | 0.25 | 0 | `O=C(CCc1c[nH]c2ccccc12)NCC(=O)NCC(=O)NC1COC(=O)C(CC(=O)c2ccc` |
| 1955 | D_check | 19 | 0.190 | -0.140 (-0.330) | 2.010 (+1.820) | 1.286 (+1.096) | 1.458 (+1.268) | 2.502 (+2.312) | 1.00 | 0.26 | 0 | `c1nc(Sc2cnc[nH]2)c2[nH]cnc2n1` |

## GINE5 gain over R2 (largest 3)

| row | split | atoms | target | P-COUNT | P-R2 | P-GINE5 | R2-EARLY | R2-UNBIND | unseen l5 | max Tanimoto | scaffold support | scaffold |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1121 | D_check | 10 | -1.360 | -0.522 (+0.838) | 3.668 (+5.028) | 0.089 (+1.449) | 3.047 (+4.407) | 2.459 (+3.819) | 1.00 | 0.42 | 0 | `c1ccccc1` |
| 3592 | D_check | 115 | -0.940 | -1.621 (-0.681) | 0.609 (+1.549) | -1.251 (-0.311) | -2.262 (-1.322) | -2.861 (-1.921) | 0.93 | 0.25 | 0 | `O=C(CCc1c[nH]c2ccccc12)NCC(=O)NCC(=O)NC1COC(=O)C(CC(=O)c2ccc` |
| 2548 | D_check | 26 | 3.280 | 1.415 (-1.865) | 2.373 (-0.907) | 0.585 (-2.695) | 2.846 (-0.434) | 2.621 (-0.659) | 0.27 | 0.79 | 0 | `c1ccc(-c2nc3cccnc3[nH]2)cc1` |

## UNBIND gain over bound R2 (largest 3)

| row | split | atoms | target | P-COUNT | P-R2 | P-GINE5 | R2-EARLY | R2-UNBIND | unseen l5 | max Tanimoto | scaffold support | scaffold |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 3592 | D_check | 115 | -0.940 | -1.621 (-0.681) | 0.609 (+1.549) | -1.251 (-0.311) | -2.262 (-1.322) | -2.861 (-1.921) | 0.93 | 0.25 | 0 | `O=C(CCc1c[nH]c2ccccc12)NCC(=O)NCC(=O)NC1COC(=O)C(CC(=O)c2ccc` |
| 1666 | D_check | 16 | -0.700 | 0.352 (+1.052) | 0.508 (+1.208) | -0.466 (+0.234) | -0.129 (+0.571) | -0.713 (-0.013) | 1.00 | 0.26 | 0 | `c1ccccc1` |
| 1121 | D_check | 10 | -1.360 | -0.522 (+0.838) | 3.668 (+5.028) | 0.089 (+1.449) | 3.047 (+4.407) | 2.459 (+3.819) | 1.00 | 0.42 | 0 | `c1ccccc1` |

## hardest molecules for every model (largest mean |error|, 3)

| row | split | atoms | target | P-COUNT | P-R2 | P-GINE5 | R2-EARLY | R2-UNBIND | unseen l5 | max Tanimoto | scaffold support | scaffold |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1425 | Official Valid | 36 | -0.040 | 3.216 (+3.256) | 4.133 (+4.173) | 4.226 (+4.266) | 3.696 (+3.736) | 4.084 (+4.124) | 0.89 | 0.27 | 0 | `O=c1c2sc(-c3ccccc3)cc2ncn1-c1ccc(OCCC2CC2)cc1` |
| 3360 | D_check | 25 | -0.690 | 2.760 (+3.450) | 2.307 (+2.997) | 2.218 (+2.908) | 2.958 (+3.648) | 2.075 (+2.765) | 1.00 | 0.32 | 0 | `c1ccc(C[SH+]c2nc3ccccc3[nH]2)nc1` |
| 1121 | D_check | 10 | -1.360 | -0.522 (+0.838) | 3.668 (+5.028) | 0.089 (+1.449) | 3.047 (+4.407) | 2.459 (+3.819) | 1.00 | 0.42 | 0 | `c1ccccc1` |

## Reading

Every case above sits at scaffold support 0 in `D_fit` with level-5 unseen mass
close to 1. That is not a property of the selected rows: 1120 of the 1121
evaluation molecules fall in the lowest `D_fit` scaffold-support tertile, so the
case tables cannot localise an advantage by support at all. What they do show is
that the spread between families on a *single* molecule is large (up to ~5 RMSE
units) and symmetric: R2 wins some molecules by more than 1.0 and loses others by
more than 1.5, at the same unseen mass and the same (zero) scaffold support.

So the family differences are not 'supported versus unsupported substructure'.
They are different local approximations disagreeing on individual molecules,
which is exactly the pattern that makes the paired-averaging gain in
`analysis/oof_complementarity.json` possible. Case tables are descriptive and
are not used to select any model or threshold.

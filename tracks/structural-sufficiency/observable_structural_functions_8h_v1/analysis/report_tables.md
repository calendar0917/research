### Synthetic gate (independent generator, seed 0)

sigma_y = 0.517373; passed = **True**

| scope | dev RMSE |
|---|---|
| 0,1,3 | 3.881e-07 **(true)** |
| 0,1,2,3 | 5.481e-06 |
| 0,1 | 4.478e-01 |
| 0,1,2 | 4.608e-01 |
| 0,3 | 4.730e-01 |
| 0 | 4.878e-01 |
| 0,2 | 4.918e-01 |
| 0,2,3 | 5.006e-01 |

table alignment: d err 7.33e-16, n err 1.02e-15; H rank 127 (null 1); forward vs enumeration 1.64e-15

| new connection | rank(8) | rank(32) | main RMSE/sigma | zero RMSE/sigma | oracle |
|---|---|---|---|---|---|
| chain2 | 3 | 3 | 1.80e-15 | 0.5024 | 8.06e-16 |
| chain2_leaf | 3 | 3 | 9.98e-16 | 0.2378 | 5.04e-16 |

| locked connection | main RMSE/sigma | FRESH RMSE/sigma | ZERO/sigma |
|---|---|---|---|
| chain3 | 8.83e-16 | 0.3464 | 0.4346 |
| chain3_leaf | 1.58e-15 | 0.7663 | 0.3988 |

unidentifiable world: mixed rank 127, blocked rank 124 (x10/÷10 {'blocked': [124, 124], 'mixed': [127, 127]}), block-scale residual max 1.69e-15, support labels identical True, cross-block query RMSE difference 0.0872 (0.168 sigma), feasible interval width 0.526, bridged rank 127, bridged query RMSE 1.04e-14 sigma

noise: observed RMSE 0.0252 vs clean 0.0100; misspecification (max(Y,c)) shadowed fractions high 0.75, low 0.25

| second source world | main RMSE | wrong-table RMSE |
|---|---|---|
| chain2 | 9.30e-16 | 0.6045 |
| chain2_leaf | 5.16e-16 | 0.5439 |

### Correctness checks

records ok = True, model ok = True, labels ok = True

forward vs M 1.7e-18, ratio vs explicit A 2.6e-18, scale invariance 5.2e-18, min denominator 0.9939, mixture-bound violations 0, reorder error 0.0e+00


### Real source model (FIXED, scope arms/arms)

SourceFit raw RMSE 1.0728, SourceDev raw RMSE 1.0280 (stage-1 only 1.0280); source pi = [1.0, 0.0, 0.0, 0.0]; alpha = 0.001

| family | method | k=0 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|
| D1 | ZERO | 1.2585 | — | — | — | — |
| D1 | POINT | 1.2585 | 1.2585 | 1.2585 | 1.2585 | 1.2585 |
| D1 | CARRY | — | 1.2585 | 1.2585 | 1.2585 | 1.2585 |
| D1 | FREE-DIR | — | 1.2585 | 1.2608 | 1.2730 | 1.2756 |
| D1 | REWIRE | — | 1.2781 | 1.2783 | 1.2783 | 1.2783 |
| D1 | GLOBAL3 | — | 1.2741 | 1.2741 | 1.2741 | 1.2741 |
| D1 | FRESH | — | 1.2602 | 1.2560 | 1.2555 | 1.2567 |
| D2 | ZERO | 1.2394 | — | — | — | — |
| D2 | POINT | 1.2394 | 1.2372 | 1.2372 | 1.2372 | 1.2394 |
| D2 | CARRY | — | 1.2394 | 1.2394 | 1.2394 | 1.2394 |
| D2 | FREE-DIR | — | 1.2394 | 1.2358 | 1.2386 | 1.2645 |
| D2 | REWIRE | — | 1.2402 | 1.2402 | 1.2402 | 1.2425 |
| D2 | GLOBAL3 | — | 1.2553 | 1.2394 | 1.3451 | 1.2394 |
| D2 | FRESH | — | 1.2904 | 1.2531 | 1.2424 | 1.2540 |

selection: {"alpha": 0.001, "candidate": "FIXED", "candidate_ranking": ["FIXED"], "carry_better": false, "d_carry_mean": 1.248966956832108, "d_point_mean": 1.2482356300245607, "excluded_candidates": {}, "ft_triggered": false, "local_joint_ft": "not executed (neural arms not trained in this budget)", "method": "POINT", "point_gain_vs_zero": {"D1": -2.6846968352127003e-08, "D2": -0.001462667038578817}, "source_dev_rmse_raw": 1.027978266853214, "stage1_relative_to_gx": null, "valid_carry_directions": false}


### Independent E (main = FIXED+POINT, alpha=0.001)

| family | method | k=0 | k=4 | k=8 | k=16 | k=32 |
|---|---|---|---|---|---|---|
| E1 | ZERO | 1.1068 | — | — | — | — |
| E1 | POINT | 1.1068 | 1.1062 | 1.1062 | 1.1049 | 1.1049 |
| E1 | CARRY | — | 1.1049 | 1.1049 | 1.1049 | 1.1049 |
| E1 | FREE-DIR | — | 1.1049 | 1.0905 | 1.0676 | 1.0762 |
| E1 | REWIRE | — | 1.1093 | 1.1093 | 1.1091 | 1.1105 |
| E1 | GLOBAL3 | — | 1.0598 | 1.0598 | 1.0598 | 1.0598 |
| E1 | FRESH | — | 1.0901 | 1.0747 | 1.0680 | 1.0741 |
| E2 | ZERO | 0.9962 | — | — | — | — |
| E2 | POINT | 0.9962 | 0.9962 | 0.9962 | 0.9962 | 0.9926 |
| E2 | CARRY | — | 0.9926 | 0.9926 | 0.9926 | 0.9926 |
| E2 | FREE-DIR | — | 0.9926 | 0.9600 | 0.9692 | 0.9653 |
| E2 | REWIRE | — | 1.0013 | 1.0013 | 1.0013 | 1.0013 |
| E2 | GLOBAL3 | — | 1.0029 | 0.9962 | 0.9703 | 0.9962 |
| E2 | FRESH | — | 1.0234 | 1.0099 | 1.0100 | 1.0080 |

criteria: {
 "M_main": 1.0501865915720998,
 "M_zero": 1.051504913937102,
 "gain_vs_zero": 0.001318322365002178,
 "gain_vs_best_control": -0.028692970247270466,
 "same_dose_pass": false,
 "beats_controls_pass": false
}

controls M: {"CARRY": 1.048748491262376, "FREE-DIR": 1.0214936213248293, "FRESH": 1.0407702611761047, "GLOBAL3": 1.0237063831323274, "POINT": 1.0501865915720998, "REWIRE": 1.055464905386978}

CARRY partial identification: {"M_carry": 1.048748491262376, "M_free": 1.0214936213248293, "M_point": 1.0501865915720998, "pass": false}

few-label: {"few_label_k16": false, "few_label_k4": false, "few_label_k8": false}

bootstrap_E1_main_vs_zero_k32: {"hi": -0.0005249505383343214, "lo": -0.0032816048444158363, "mean": -0.001855231249199289, "n_resamples": 2000}

bootstrap_E2_main_vs_zero_k32: {"hi": -0.0003638077319874118, "lo": -0.008094678341945747, "mean": -0.0038291373374269577, "n_resamples": 2000}


### Reachable amplitude (four vertices, frozen source model)

| row set | mean spread (std) | mean spread (raw) | oracle interval RMSE | zero RMSE |
|---|---|---|---|---|
| D1_query | 0.0227 | 0.0275 | 1.0269 | 1.0363 |
| D1_support | 0.0243 | 0.0296 | nan | nan |
| D2_query | 0.0244 | 0.0296 | 1.0116 | 1.0206 |
| D2_support | 0.0269 | 0.0327 | nan | nan |

### Full Official Train performance (after the E seal)

FIXED: Train RMSE 1.0760, Official Valid RMSE **1.0965** (unique bounded solution, no epochs)

GX-COMMON-FIXED-s0: best 0.6035 (epoch 127), final 0.6536, last20 0.6505, 0.300 A100-h


### GX source reference (SourceFit 2027 -> SourceDev 226)

best dev {'epoch': 78, 'rmse': 0.6004531867042097}, final 0.6406, last20 0.6435, 0.094 A100-h


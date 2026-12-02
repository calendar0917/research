# SCS v0 — core results (Valid, seed 0)

| Model | Best Valid MAE | Best Epoch | Final MAE | Eval Train MAE (best) | GPU-h |
|---|---|---|---|---|---|
| LCRC-A BASE | 0.078903 | 439 | 0.079353 | 0.008033 | 0.4050 |
| LCRC-A SCS | 0.079690 | 460 | 0.080124 | 0.008549 | 0.4143 |

SCS - BASE: best **+0.000787**, final **+0.000771**, last-20 mean **+0.000737**

Paired molecule bootstrap (2,000 resamples, best checkpoints): **+0.000787** [-0.005011, +0.008990]

| group | n | BASE MAE | SCS MAE | SCS-BASE |
|---|---|---|---|---|
| all | 1000 | 0.078904 | 0.079690 | +0.000787 |
| r2_seen | 749 | 0.054229 | 0.058605 | +0.004376 |
| r2_unseen | 251 | 0.152533 | 0.142610 | -0.009923 |
| ordinary_y_gt_-3 | 935 | 0.064213 | 0.062798 | -0.001416 |
| tail_y_le_-3 | 65 | 0.290214 | 0.322681 | +0.032467 |
| r2_unseen_ordinary | 225 | 0.135603 | 0.128266 | -0.007338 |
| r2_unseen_tail | 26 | 0.299038 | 0.266740 | -0.032297 |
| unseen_low | 88 | 0.102927 | 0.082833 | -0.020095 |
| unseen_mid | 81 | 0.107843 | 0.098077 | -0.009766 |
| unseen_high | 82 | 0.249913 | 0.250750 | +0.000837 |

Verdict: **NO_MATERIAL_ADVANCE** (all checks pass: True)

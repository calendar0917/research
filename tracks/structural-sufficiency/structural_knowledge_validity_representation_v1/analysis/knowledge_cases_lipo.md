# Knowledge cases — lipo

Held-out evaluation: D_check molecules; models are the D_fit-only `CHECK` arms.
All endpoint records are the corrected ones (attachment atom and cut bond are original-molecule indices).

## NORM_wrong_RAW_right — pair 288 (graphs 3414, 3373)

- A: `CNC(=O)c1cccc2c1c(Sc3ccc(Cl)cc3)c(C)n2CC(=O)O`  y=-0.89  N=26
- B: `Cc1c(Sc2ccc(Cl)cc2)c3c(cccc3n1CC(=O)O)S(=O)(=O)C`  y=0.58  N=26
- common core: `[1*]c1cccc2c1c(Sc1ccc(Cl)cc1)c(C)n2CC(=O)O`
- replacement A: `[1*]C(=O)NC` (4 heavy); B: `[1*]S(C)(=O)=O` (4 heavy)
- attachment/cut bond: A atom 4 bond 3; B atom 12 bond 21
- predictions: z_ADD-NORM=1.296/1.205, z_ADD-RAW=1.609/1.669, z_MLP-NORM=0.466/0.162, z_MLP-RAW=0.505/0.177, z_SIZE-ONLY=2.228/2.228, z_XGB-NORM=0.823/-0.155
- direction correct: ADD-NORM=0.00, ADD-RAW=1.00, MLP-NORM=0.00, MLP-RAW=0.00, SIZE-ONLY=0.50, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.000, count -0.091, norm 0.000
- top changed structures:
    - col 613 `(((5, 0, 3, 5, 0, 0, 1, 0, 0), (7, 0, 1, 5, 0, 0, 1, 0, 0)), ((0, 1, (1, 0, 1)),))` family size-2: count 2→1, Δcount 0.143, Δnorm 0.000
    - col 344 `(((5, 5, 1), (5, 5, 1), (15, 5, 0)), ((0, 1, (3,)), (1, 2, (0,))))` family size-3: count 4→6, Δcount 0.114, Δnorm 0.000
    - col 206 `(((5, 5, 0), (7, 5, 0)), ((0, 1, (1,)),))` family size-2: count 2→1, Δcount 0.111, Δnorm 0.000
    - col 1427 `(((5, 0, 4, 5, 3, 0, 2, 0, 0), (6, 0, 3, 5, 1, 0, 1, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 1→0, Δcount 0.110, Δnorm 0.000
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## both_ADD_fail_MLP_succeeds — pair 9 (graphs 298, 3745)

- A: `C[C@@](O)(C(=O)Nc1ccc(cc1Cl)S(=O)(=O)NCC=C)C(F)(F)F`  y=3.07  N=24
- B: `CCN(CC)S(=O)(=O)c1ccc(NC(=O)[C@@](C)(O)C(F)(F)F)c(Cl)c1`  y=3.66  N=25
- common core: `[1*]S(=O)(=O)c1ccc(NC(=O)[C@@](C)(O)C(F)(F)F)c(Cl)c1`
- replacement A: `[1*]NCC=C` (4 heavy); B: `[1*]N(CC)CC` (5 heavy)
- attachment/cut bond: A atom 13 bond 15; B atom 5 bond 4
- predictions: z_ADD-NORM=2.955/2.237, z_ADD-RAW=2.816/2.476, z_MLP-NORM=2.503/2.688, z_MLP-RAW=2.449/2.744, z_SIZE-ONLY=2.109/2.143, z_XGB-NORM=1.706/1.669
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=1.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.046, count -0.773, norm 0.009
- top changed structures:
    - col 1036 `(((5, 0, 3, 5, 1, 0, 1, 0, 0), (5, 0, 3, 5, 2, 0, 1, 0, 0)), ((0, 1, (1, 0, 0)),))` family size-2: count 1→0, Δcount -0.307, Δnorm -0.003
    - col 1231 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 0→2, Δcount 0.298, Δnorm -0.003
    - col 1274 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (6, 0, 3, 5, 1, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 1→0, Δcount 0.167, Δnorm 0.002
    - col 1275 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (6, 0, 3, 5, 1, 0, 2, 0, 0), (7, 0, 1, 5, 0, 0, 1, 0, 0), (15, 0, 4, 5, 0, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (1, 3, (0, 0, 0)), (2, 3, (1, 0, 0))))` family size-4: count 2→0, Δcount -0.149, Δnorm -0.002
- competing explanations: size/size-correlated signal alone gets the direction; joint readout recovers a direction the additive sum misses (interaction or capacity); multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## same_size_pair — pair 179 (graphs 2220, 1665)

- A: `CCc1ccc(CCNCCCSCCNC[C@H](O)c2ccc(O)c3NC(=O)Sc23)cc1`  y=0.86  N=32
- B: `O[C@@H](CNCCSCCCNCCc1cccc(Cl)c1Cl)c2ccc(O)c3NC(=O)Sc23`  y=2.2  N=32
- common core: `[1*]CCNCCCSCCNC[C@H](O)c1ccc(O)c2[nH]c(=O)sc12`
- replacement A: `[1*]c1ccc(CC)cc1` (8 heavy); B: `[1*]c1cccc(Cl)c1Cl` (8 heavy)
- attachment/cut bond: A atom 6 bond 5; B atom 12 bond 12
- predictions: z_ADD-NORM=0.807/1.571, z_ADD-RAW=0.786/1.622, z_MLP-NORM=0.780/1.970, z_MLP-RAW=0.907/1.823, z_SIZE-ONLY=2.273/2.273, z_XGB-NORM=1.038/1.753
- direction correct: ADD-NORM=1.00, ADD-RAW=1.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=0.50, XGB-NORM=1.00
- ADD-NORM decomposition: size 0.000, count 0.764, norm 0.000
- top changed structures:
    - col 1473 `(((5, 2, 4, 5, 1, 0, 2, 0, 0), (7, 0, 2, 5, 1, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 1→0, Δcount 0.217, Δnorm 0.000
    - col 276 `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (3,)), (2, 3, (0,))))` family size-4: count 0→4, Δcount 0.214, Δnorm 0.000
    - col 349 `(((5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (0,))))` family size-3: count 0→4, Δcount 0.188, Δnorm 0.000
    - col 277 `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 2, (3,)), (1, 2, (3,)), (2, 3, (0,))))` family size-4: count 0→2, Δcount 0.154, Δnorm 0.000
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## different_size_pair — pair 250 (graphs 3194, 3373)

- A: `Cc1c(Sc2ccc(Cl)cc2)c3c(Cl)cccc3n1CC(=O)O`  y=2.15  N=23
- B: `Cc1c(Sc2ccc(Cl)cc2)c3c(cccc3n1CC(=O)O)S(=O)(=O)C`  y=0.58  N=26
- common core: `[1*]c1cccc2c1c(Sc1ccc(Cl)cc1)c(C)n2CC(=O)O`
- replacement A: `[1*]Cl` (1 heavy); B: `[1*]S(C)(=O)=O` (4 heavy)
- attachment/cut bond: A atom 12 bond 12; B atom 12 bond 21
- predictions: z_ADD-NORM=1.980/1.205, z_ADD-RAW=2.227/1.669, z_MLP-NORM=1.141/0.162, z_MLP-RAW=1.607/0.177, z_SIZE-ONLY=2.131/2.228, z_XGB-NORM=0.657/-0.155
- direction correct: ADD-NORM=1.00, ADD-RAW=1.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=0.00, XGB-NORM=1.00
- ADD-NORM decomposition: size 0.134, count -0.902, norm -0.008
- top changed structures:
    - col 783 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 0, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (1, 2, (3, 0, 1)), (2, 3, (0, 0, 0))))` family size-4: count 2→0, Δcount 0.229, Δnorm 0.012
    - col 276 `(((5, 5, 1), (5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (3,)), (2, 3, (0,))))` family size-4: count 5→2, Δcount -0.140, Δnorm -0.008
    - col 349 `(((5, 5, 1), (5, 5, 1), (16, 5, 0)), ((0, 1, (3,)), (1, 2, (0,))))` family size-3: count 4→2, Δcount -0.107, Δnorm -0.008
    - col 344 `(((5, 5, 1), (5, 5, 1), (15, 5, 0)), ((0, 1, (3,)), (1, 2, (0,))))` family size-3: count 4→6, Δcount 0.118, Δnorm -0.018
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## Candidate structures

### (((5, 5, 0), (5, 5, 0), (7, 5, 0), (7, 5, 0)), ((0, 1, (0,)), (1, 2, (0,)), (1, 3, (1,)))) (column 95, family size-4)

- D_fit support 259 molecules / 113 scaffolds; pair recurrence 39; NORM amplitude 0.356; local direction agreement 1.00.
- D_check profile (NORM): {'0': {'n': 628, 'mean_y': 2.1371815286624205, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 71, 'mean_y': 1.2752112676056335, 'mean_contribution': -0.35929679562058375, 'count_median': 1}, '2+': {'n': 2, 'mean_y': 0.865, 'mean_contribution': -0.7151848500118492, 'count_median': 3}}
- co-occurring structures: col 615 r=0.74; col 208 r=0.72; col 91 r=0.46

### (((5, 5, 0), (7, 5, 0), (7, 5, 0)), ((0, 1, (0,)), (0, 2, (1,)))) (column 208, family size-3)

- D_fit support 463 molecules / 217 scaffolds; pair recurrence 94; NORM amplitude 0.302; local direction agreement 1.00.
- D_check profile (NORM): {'0': {'n': 584, 'mean_y': 2.1913698630136986, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 110, 'mean_y': 1.3472727272727272, 'mean_contribution': -0.32612747678195125, 'count_median': 1}, '2+': {'n': 7, 'mean_y': 0.9228571428571429, 'mean_contribution': -0.6822562871510841, 'count_median': 2}}
- co-occurring structures: col 615 r=0.82; col 95 r=0.72; col 178 r=0.50


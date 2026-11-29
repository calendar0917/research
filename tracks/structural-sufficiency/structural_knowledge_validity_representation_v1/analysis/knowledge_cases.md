# Knowledge cases — combined


All cases use corrected endpoints and D_fit-only CHECK models on D_check.


# Knowledge cases — hiv

Held-out evaluation: D_check molecules; models are the D_fit-only `CHECK` arms.
All endpoint records are the corrected ones (attachment atom and cut bond are original-molecule indices).

## NORM_wrong_RAW_right — pair 1904 (graphs 19902, 40378)

- A: `COc1ccc(N2C(=O)C3c4[nH]c5ccccc5c4C4CCC(C(C)(C)C)CC4C3C2=O)cc1`  y=1.0  N=34
- B: `CCC(C)(C)C1CCC2c3c([nH]c4ccccc34)C3C(=O)N(c4ccc(OC)cc4)C(=O)C3C2C1`  y=0.0  N=35
- common core: `[1*]C(C)(C)C1CCC2c3c([nH]c4ccccc34)C3C(=O)N(c4ccc(OC)cc4)C(=O)C3C2C1`
- replacement A: `[1*]C` (1 heavy); B: `[1*]CC` (2 heavy)
- attachment/cut bond: A atom 23 bond 23; B atom 2 bond 1
- predictions: z_ADD-NORM=-4.806/-4.786, z_ADD-RAW=-5.320/-5.389, z_MLP-NORM=-5.348/-5.300, z_MLP-RAW=-5.475/-5.799, z_SIZE-ONLY=-2.935/-2.882, z_XGB-NORM=-4.667/-4.734
- direction correct: ADD-NORM=0.00, ADD-RAW=1.00, MLP-NORM=0.00, MLP-RAW=1.00, SIZE-ONLY=0.00, XGB-NORM=1.00
- ADD-NORM decomposition: size 0.070, count -0.171, norm 0.121
- top changed structures:
    - col 934 `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 0→1, Δcount -0.139, Δnorm 0.001
    - col 936 `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (0, 2, (0, 0, 0))))` family size-3: count 0→2, Δcount -0.082, Δnorm 0.001
    - col 727 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 0→1, Δcount -0.046, Δnorm 0.001
    - col 3339 `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (5, 0, 4, 5, 1, 0, 2, 0, 1), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (0, 2, (0, 0, 0))))` family size-3: count 3→2, Δcount 0.034, Δnorm 0.002
- competing explanations: joint readout recovers a direction the additive sum misses (interaction or capacity); multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## NORM_right_RAW_wrong — pair 3909 (graphs 35640, 35641)

- A: `N#CC(=Cc1ccc(Br)cc1)c1nc(-c2cc3ccccc3oc2=O)cs1`  y=0.0  N=27
- B: `COc1ccc(C=C(C#N)c2nc(-c3cc4ccccc4oc3=O)cs2)cc1`  y=1.0  N=28
- common core: `[1*]c1ccc(C=C(C#N)c2nc(-c3cc4ccccc4oc3=O)cs2)cc1`
- replacement A: `[1*]Br` (1 heavy); B: `[1*]OC` (2 heavy)
- attachment/cut bond: A atom 7 bond 7; B atom 2 bond 1
- predictions: z_ADD-NORM=-4.475/-4.429, z_ADD-RAW=-4.505/-4.628, z_MLP-NORM=-4.732/-4.644, z_MLP-RAW=-5.504/-4.729, z_SIZE-ONLY=-3.117/-3.223, z_XGB-NORM=-3.992/-4.144
- direction correct: ADD-NORM=1.00, ADD-RAW=0.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=0.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.067, count -0.141, norm 0.121
- top changed structures:
    - col 1295 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (34, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 0)), (1, 2, (3, 0, 1))))` family size-4: count 2→0, Δcount 0.202, Δnorm 0.002
    - col 1210 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 4, 5, 3, 0, 2, 0, 0), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 1)), (2, 3, (0, 0, 0))))` family size-4: count 0→2, Δcount -0.111, Δnorm 0.002
    - col 999 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (0, 3, (0, 0, 1))))` family size-4: count 0→1, Δcount -0.097, Δnorm 0.001
    - col 998 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 1)), (1, 2, (3, 0, 1))))` family size-4: count 0→2, Δcount -0.092, Δnorm 0.001
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## both_ADD_fail_MLP_succeeds — pair 3913 (graphs 35643, 35641)

- A: `N#CC(=Cc1ccc(F)cc1)c1nc(-c2cc3ccccc3oc2=O)cs1`  y=0.0  N=27
- B: `COc1ccc(C=C(C#N)c2nc(-c3cc4ccccc4oc3=O)cs2)cc1`  y=1.0  N=28
- common core: `[1*]c1ccc(C=C(C#N)c2nc(-c3cc4ccccc4oc3=O)cs2)cc1`
- replacement A: `[1*]F` (1 heavy); B: `[1*]OC` (2 heavy)
- attachment/cut bond: A atom 7 bond 7; B atom 2 bond 1
- predictions: z_ADD-NORM=-4.407/-4.429, z_ADD-RAW=-4.460/-4.628, z_MLP-NORM=-4.540/-4.644, z_MLP-RAW=-5.438/-4.729, z_SIZE-ONLY=-3.117/-3.223, z_XGB-NORM=-3.810/-4.144
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=0.00, MLP-RAW=1.00, SIZE-ONLY=0.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.067, count -0.208, norm 0.120
- top changed structures:
    - col 3244 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (8, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (0, 3, (0, 0, 0))))` family size-4: count 1→0, Δcount 0.272, Δnorm 0.003
    - col 1210 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 4, 5, 3, 0, 2, 0, 0), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 1)), (2, 3, (0, 0, 0))))` family size-4: count 0→2, Δcount -0.111, Δnorm 0.002
    - col 999 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (0, 3, (0, 0, 1))))` family size-4: count 0→1, Δcount -0.097, Δnorm 0.001
    - col 998 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 1)), (1, 2, (3, 0, 1))))` family size-4: count 0→2, Δcount -0.092, Δnorm 0.001
- competing explanations: joint readout recovers a direction the additive sum misses (interaction or capacity); multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## all_models_fail — pair 4213 (graphs 38068, 36628)

- A: `CSC(SC)=C(C#N)C(=O)Nc1ccc(Cl)cc1`  y=1.0  N=18
- B: `COc1ccc(NC(=O)C(C#N)=C(SC)SC)cc1`  y=0.0  N=19
- common core: `[1*]c1ccc(NC(=O)C(C#N)=C(SC)SC)cc1`
- replacement A: `[1*]Cl` (1 heavy); B: `[1*]OC` (2 heavy)
- attachment/cut bond: A atom 14 bond 14; B atom 2 bond 1
- predictions: z_ADD-NORM=-5.021/-4.954, z_ADD-RAW=-4.024/-4.018, z_MLP-NORM=-4.480/-4.366, z_MLP-RAW=-7.367/-7.041, z_SIZE-ONLY=-3.663/-3.404, z_XGB-NORM=-4.420/-4.382
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=0.00, MLP-RAW=0.00, SIZE-ONLY=0.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.095, count -0.176, norm 0.147
- top changed structures:
    - col 846 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (0, 3, (0, 0, 0))))` family size-4: count 1→0, Δcount 0.198, Δnorm 0.003
    - col 845 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 0)), (1, 2, (3, 0, 1))))` family size-4: count 2→0, Δcount 0.161, Δnorm 0.004
    - col 1210 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 4, 5, 3, 0, 2, 0, 0), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 1)), (2, 3, (0, 0, 0))))` family size-4: count 0→2, Δcount -0.149, Δnorm 0.003
    - col 837 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (0, 0, 0))))` family size-3: count 2→0, Δcount 0.136, Δnorm 0.003
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: None of the four main readouts recovers the direction on this held-out pair.

## same_size_pair — pair 171 (graphs 3813, 17474)

- A: `CCOC(=O)C(=Cc1ccc(C)cc1)P(=O)(OCC)OCC`  y=1.0  N=22
- B: `CCOC(=O)C(=Cc1cccc(Cl)c1)P(=O)(OCC)OCC`  y=0.0  N=22
- common core: `[1*]C=C(C(=O)OCC)P(=O)(OCC)OCC`
- replacement A: `[1*]c1ccc(C)cc1` (7 heavy); B: `[1*]c1cccc(Cl)c1` (7 heavy)
- attachment/cut bond: A atom 6 bond 6; B atom 6 bond 6
- predictions: z_ADD-NORM=-3.065/-3.019, z_ADD-RAW=-3.575/-3.558, z_MLP-NORM=-3.537/-3.546, z_MLP-RAW=-2.445/-2.898, z_SIZE-ONLY=-2.700/-2.700, z_XGB-NORM=-3.475/-3.537
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=0.50, XGB-NORM=1.00
- ADD-NORM decomposition: size 0.000, count 0.045, norm 0.000
- top changed structures:
    - col 1020 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 3, (0, 0, 0)), (1, 2, (3, 0, 1))))` family size-4: count 2→0, Δcount 0.294, Δnorm 0.000
    - col 846 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (0, 3, (0, 0, 0))))` family size-4: count 0→1, Δcount -0.181, Δnorm 0.000
    - col 837 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (16, 0, 1, 5, 0, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (0, 2, (0, 0, 0))))` family size-3: count 0→2, Δcount -0.116, Δnorm 0.000
    - col 749 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1)), ((0, 1, (3, 0, 1)), (0, 2, (3, 0, 1)), (2, 3, (3, 0, 1))))` family size-4: count 4→2, Δcount 0.078, Δnorm 0.000
- competing explanations: joint readout recovers a direction the additive sum misses (interaction or capacity); multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## different_size_pair — pair 4373 (graphs 40864, 40858)

- A: `CC(=O)OCCCOCn1cc(C)c(=O)[nH]c1=O`  y=0.0  N=18
- B: `Cc1cn(COCCCO[Si](C)(C)C(C)(C)C)c(=O)[nH]c1=O`  y=1.0  N=22
- common core: `[1*]OCCCOCn1cc(C)c(=O)[nH]c1=O`
- replacement A: `[1*]C(C)=O` (3 heavy); B: `[1*][Si](C)(C)C(C)(C)C` (7 heavy)
- attachment/cut bond: A atom 3 bond 2; B atom 9 bond 9
- predictions: z_ADD-NORM=-2.638/-5.059, z_ADD-RAW=-2.009/-3.521, z_MLP-NORM=-2.843/-5.084, z_MLP-RAW=-3.951/-7.113, z_SIZE-ONLY=-3.663/-2.700, z_XGB-NORM=-2.541/-2.609
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=0.00, MLP-RAW=0.00, SIZE-ONLY=1.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.353, count -3.497, norm 0.724
- top changed structures:
    - col 467 `(((5, 5, 0), (7, 5, 0), (13, 5, 0)), ((0, 2, (0,)), (1, 2, (0,))))` family size-3: count 0→3, Δcount -0.408, Δnorm 0.031
    - col 469 `(((5, 5, 0), (5, 5, 0), (13, 5, 0)), ((0, 1, (0,)), (1, 2, (0,))))` family size-3: count 0→3, Δcount -0.388, Δnorm 0.029
    - col 3976 `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0), (13, 0, 4, 5, 0, 0, 2, 0, 0)), ((0, 2, (0, 0, 0)), (1, 2, (0, 0, 0))))` family size-3: count 0→2, Δcount -0.303, Δnorm 0.024
    - col 3974 `(((5, 0, 4, 5, 0, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0), (13, 0, 4, 5, 0, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (0, 2, (0, 0, 0))))` family size-3: count 0→3, Δcount -0.284, Δnorm 0.025
- competing explanations: size/size-correlated signal alone gets the direction; multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: None of the four main readouts recovers the direction on this held-out pair.

## fill — pair 3607 (graphs 32697, 28148)

- A: `CCc1cc(=O)oc2c3c(cc(OC(C)C)c12)OC(C)C(C)C3=O`  y=0.0  N=24
- B: `CCCc1cc(=O)oc2c3c(cc(OC(C)C)c12)OC(C)C(C)C3=O`  y=1.0  N=25
- common core: `[1*]Cc1cc(=O)oc2c3c(cc(OC(C)C)c12)OC(C)C(C)C3=O`
- replacement A: `[1*]C` (1 heavy); B: `[1*]CC` (2 heavy)
- attachment/cut bond: A atom 1 bond 0; B atom 2 bond 1
- predictions: z_ADD-NORM=-3.169/-3.230, z_ADD-RAW=-2.785/-2.871, z_MLP-NORM=-2.901/-2.990, z_MLP-RAW=-3.357/-3.713, z_SIZE-ONLY=-2.396/-2.611, z_XGB-NORM=-3.974/-3.768
- direction correct: ADD-NORM=0.00, ADD-RAW=0.00, MLP-NORM=0.00, MLP-RAW=0.00, SIZE-ONLY=0.00, XGB-NORM=1.00
- ADD-NORM decomposition: size 0.074, count -0.250, norm 0.115
- top changed structures:
    - col 956 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (1, 2, (0, 0, 0))))` family size-3: count 0→1, Δcount -0.179, Δnorm 0.003
    - col 1570 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0)), ((0, 1, (3, 0, 1)), (1, 2, (0, 0, 0)), (2, 3, (0, 0, 0))))` family size-4: count 0→1, Δcount -0.024, Δnorm 0.003
    - col 0 `(((5, 5, 0), (5, 5, 0)), ((0, 1, (0,)),))` family size-2: count 7→8, Δcount -0.019, Δnorm 0.002
    - col 1594 `(((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (1, 2, (0, 0, 0))))` family size-3: count 1→0, Δcount -0.012, Δnorm -0.000
- competing explanations: multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: None of the four main readouts recovers the direction on this held-out pair.

## fill — pair 3092 (graphs 28148, 33697)

- A: `CCCc1cc(=O)oc2c3c(cc(OC(C)C)c12)OC(C)C(C)C3=O`  y=1.0  N=25
- B: `CCCc1cc(=O)oc2c3c(cc(OC(C)CC)c12)OC(C)C(C)C3=O`  y=0.0  N=26
- common core: `[1*]C(C)Oc1cc2c(c3oc(=O)cc(CCC)c13)C(=O)C(C)C(C)O2`
- replacement A: `[1*]C` (1 heavy); B: `[1*]CC` (2 heavy)
- attachment/cut bond: A atom 14 bond 14; B atom 14 bond 15
- predictions: z_ADD-NORM=-3.230/-3.716, z_ADD-RAW=-2.871/-3.151, z_MLP-NORM=-2.990/-3.139, z_MLP-RAW=-3.713/-4.215, z_SIZE-ONLY=-2.611/-2.818, z_XGB-NORM=-3.768/-3.650
- direction correct: ADD-NORM=1.00, ADD-RAW=1.00, MLP-NORM=1.00, MLP-RAW=1.00, SIZE-ONLY=1.00, XGB-NORM=0.00
- ADD-NORM decomposition: size 0.072, count -0.679, norm 0.121
- top changed structures:
    - col 2177 `(((5, 0, 4, 5, 1, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)), (1, 2, (0, 0, 0))))` family size-3: count 0→1, Δcount -0.289, Δnorm 0.003
    - col 1693 `(((5, 0, 4, 5, 1, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0), (7, 0, 2, 5, 0, 0, 1, 0, 0)), ((0, 1, (0, 0, 0)), (0, 2, (0, 0, 0))))` family size-3: count 0→1, Δcount -0.179, Δnorm 0.002
    - col 727 `(((5, 0, 4, 5, 2, 0, 2, 0, 0), (5, 0, 4, 5, 3, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 1→2, Δcount -0.169, Δnorm 0.004
    - col 1005 `(((5, 0, 4, 5, 1, 0, 2, 0, 0), (5, 0, 4, 5, 2, 0, 2, 0, 0)), ((0, 1, (0, 0, 0)),))` family size-2: count 0→1, Δcount -0.043, Δnorm 0.000
- competing explanations: size/size-correlated signal alone gets the direction; multiple co-occurring structures change; single-column attribution is ambiguous; label noise or unobserved experimental condition remains possible
- reading: At least one of the four main readouts recovers the direction on this held-out pair; the model-level split, not a single structure, is the readable object.

## Historical structure identity

The MAIN and CHECK vocabularies serialise canonical keys differently; direct key lookup gives zero hits. The table below uses exact binary support over all 7,367 D_check molecules as a label-free identity test.

- MAIN col 2811 (support 150) -> CHECK columns [1900]
    - CHECK col 1900, family size-4, support 150: groups {'0': {'n': 7217, 'mean_y': 0.028405154496328112, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 85, 'mean_y': 0.0, 'mean_contribution': -0.23778436778357656, 'count_median': 1}, '2+': {'n': 65, 'mean_y': 0.0, 'mean_contribution': -0.8309748284272636, 'count_median': 2}}
- MAIN col 2230 (support 25) -> CHECK columns [3717, 3718]
    - CHECK col 3717, family size-2, support 25: groups {'0': {'n': 7342, 'mean_y': 0.027921547262326343, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 24, 'mean_y': 0.0, 'mean_contribution': -0.4610892671612385, 'count_median': 1}, '2+': {'n': 1, 'mean_y': 0.0, 'mean_contribution': -0.9440872996178762, 'count_median': 2}}
    - CHECK col 3718, family size-3, support 25: groups {'0': {'n': 7342, 'mean_y': 0.027921547262326343, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 0}, '2+': {'n': 25, 'mean_y': 0.0, 'mean_contribution': -0.9476291070045059, 'count_median': 2}}

## Candidate structures

### (((5, 0, 3, 5, 0, 0, 1, 1, 1), (5, 0, 3, 5, 1, 0, 1, 1, 1), (5, 0, 4, 5, 2, 0, 2, 0, 0), (6, 0, 3, 5, 0, 0, 2, 0, 1)), ((0, 1, (3, 0, 1)), (0, 2, (0, 0, 0)), (2, 3, (0, 0, 0)))) (column 3087, family size-4)

- D_fit support 162 molecules / 89 scaffolds; pair recurrence 113; NORM amplitude 0.391; local direction agreement 1.00.
- D_check profile (NORM): {'0': {'n': 7338, 'mean_y': 0.027936767511583537, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 1, 'mean_y': 0.0, 'mean_contribution': -0.4032164121648387, 'count_median': 1}, '2+': {'n': 28, 'mean_y': 0.0, 'mean_contribution': -0.8244454642773403, 'count_median': 2}}
- co-occurring structures: col 3086 r=0.97; col 3088 r=0.94; col 2096 r=0.49

### (((5, 0, 4, 5, 3, 0, 2, 0, 0), (7, 0, 1, 5, 0, 0, 1, 0, 0), (15, 0, 4, 5, 0, 0, 2, 0, 0)), ((0, 2, (0, 0, 0)), (1, 2, (1, 0, 0)))) (column 1174, family size-3)

- D_fit support 129 molecules / 74 scaffolds; pair recurrence 118; NORM amplitude 0.179; local direction agreement 1.00.
- D_check profile (NORM): {'0': {'n': 7328, 'mean_y': 0.027974890829694322, 'mean_contribution': 0.0, 'count_median': 0}, '1': {'n': 0}, '2+': {'n': 39, 'mean_y': 0.0, 'mean_contribution': -0.5457865307852893, 'count_median': 2}}
- co-occurring structures: col 1172 r=1.00; col 62 r=0.46; col 58 r=0.42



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


# Knowledge cases — Structural Knowledge Composition v0

Frozen category rule, then deterministic case pick inside D_check (INTERNAL_CHECK).
Cases only illustrate comparisons already made in `conditional_associations.json` and
`composition_candidates.json`; they never select a mechanism.

## B_present_E_absent — graph 2848

* SMILES: `CCNC(=O)OC[C@@H](C)N(c1cc(Cl)ccc1CO)S(=O)(=O)c2ccc(Cl)cc2`
* mol_id `CHEMBL402561`, split D_check, scaffold `O=S(=O)(Nc1ccccc1)c1ccccc1`, 29 atoms / 30 bonds
* true logD **3.400**; CHECK ADD-NORM 2.638; CHECK MLP-NORM 3.307; MLP−ADD +0.669
* surrogate P-ADD 2.690372516768514; P-CONTAIN 2.6469266966559717; P-COOCCUR 2.664606798335397  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: -0.055 / +0.000 / +0.000
* B instances (heavy-atom node ids): [[3, 4, 5]]
* E instances: []
* F instances (physical edge): []
* B state: `[{'nodes': [3, 4, 5], 'extended_by': [], 'F_inside': []}]`
* competitor evidence: same-scaffold peers mean y = 2.66 (n=9); size-matched (±2 atoms, ±2 bonds) mean y = 2.28 (n=716); true label at percentile 84 of 4200; |y−ADD| = 0.762, |y−MLP| = 0.093

## B_present_E_present — graph 3535

* SMILES: `CC(O)C(C)OC(=O)[C@@H]1CC2C(Cc3cn(C(C)C)c4cccc2c34)N(C)C1`
* mol_id `CHEMBL1184160`, split D_check, scaffold `c1cc2c3c(c[nH]c3c1)CC1NCCCC21`, 28 atoms / 31 bonds
* true logD **2.800**; CHECK ADD-NORM 1.880; CHECK MLP-NORM 2.292; MLP−ADD +0.412
* surrogate P-ADD 1.8303169049202948; P-CONTAIN 1.8576352273249772; P-COOCCUR 1.8947328603148592  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: -0.057 / -0.063 / +0.000
* B instances (heavy-atom node ids): [[5, 6, 7]]
* E instances: [[5, 6, 7, 8]]
* F instances (physical edge): []
* B state: `[{'nodes': [5, 6, 7], 'extended_by': [[5, 6, 7, 8]], 'F_inside': []}]`
* competitor evidence: same-scaffold peers mean y = 2.73 (n=1); size-matched (±2 atoms, ±2 bonds) mean y = 2.34 (n=905); true label at percentile 64 of 4200; |y−ADD| = 0.920, |y−MLP| = 0.508

## distinct_H_state — graph 918

* SMILES: `CCOC(=O)CN(c1ccccc1C)S(=O)(=O)c2ccc(Cl)cc2`
* mol_id `CHEMBL1536083`, split D_check, scaffold `O=S(=O)(Nc1ccccc1)c1ccccc1`, 24 atoms / 25 bonds
* true logD **4.030**; CHECK ADD-NORM 1.559; CHECK MLP-NORM 3.321; MLP−ADD +1.762
* surrogate P-ADD 1.6496155767457674; P-CONTAIN 1.6447788053200914; P-COOCCUR 1.633301063580431  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: -0.067 / -0.074 / +0.000
* B instances (heavy-atom node ids): [[2, 3, 4]]
* E instances: [[2, 3, 4, 5]]
* F instances (physical edge): []
* B state: `[{'nodes': [2, 3, 4], 'extended_by': [[2, 3, 4, 5]], 'F_inside': []}]`
* competitor evidence: same-scaffold peers mean y = 2.59 (n=9); size-matched (±2 atoms, ±2 bonds) mean y = 2.12 (n=618); true label at percentile 97 of 4200; |y−ADD| = 2.471, |y−MLP| = 0.709

## all_methods_fail — graph 3592

* SMILES: `CCCCCCCCCC(=O)N[C@@H](Cc1c[nH]c2ccccc12)C(=O)N[C@@H](CC(=O)N)C(=O)N[C@@H](CC(=O)O)C(=O)N[C@H]3[C@@H](C)OC(=O)[C@H](CC(=O)c4ccccc4N)NC(=O)[C@@H](NC(=O)[C@@H](CO)NC(=O)CNC(=O)[C@H](CC(=O)O)NC(=O)[C@@H](C)NC(=O)[C@H](CC(=O)O)NC(=O)[C@H](CCCN)NC(=O)CNC3=O)[C@H](C)CC(=O)O`
* mol_id `CHEMBL387675`, split D_check, scaffold `O=C(CCc1c[nH]c2ccccc12)NCC(=O)NCC(=O)NC1COC(=O)C(CC(=O)c2ccccc2)NC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC(=O)CNC1=O`, 115 atoms / 118 bonds
* true logD **-0.940**; CHECK ADD-NORM -3.942; CHECK MLP-NORM -2.135; MLP−ADD +1.807
* surrogate P-ADD 0.8533331773808353; P-CONTAIN 0.7467217567800566; P-COOCCUR 0.5364304761553474  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: -0.070 / -0.077 / -0.070
* B instances (heavy-atom node ids): [[36, 37, 38], [45, 46, 47], [78, 79, 80], [91, 92, 93], [112, 113, 114]]
* E instances: [[35, 36, 37, 38], [45, 46, 47, 48], [77, 78, 79, 80], [90, 91, 92, 93], [111, 112, 113, 114]]
* F instances (physical edge): [[36, 38], [78, 80], [91, 93], [112, 114]]
* B state: `[{'nodes': [36, 37, 38], 'extended_by': [[35, 36, 37, 38]], 'F_inside': [[36, 38]]}, {'nodes': [45, 46, 47], 'extended_by': [[45, 46, 47, 48]], 'F_inside': []}, {'nodes': [78, 79, 80], 'extended_by': [[77, 78, 79, 80]], 'F_inside': [[78, 80]]}, {'nodes': [91, 92, 93], 'extended_by': [[90, 91, 92, 93]], 'F_inside': [[91, 93]]}, {'nodes': [112, 113, 114], 'extended_by': [[111, 112, 113, 114]], 'F_inside': [[112, 114]]}]`
* competitor evidence: same-scaffold peers mean y = n/a (n=0); size-matched (±2 atoms, ±2 bonds) mean y = n/a (n=0); true label at percentile 1 of 4200; |y−ADD| = 3.002, |y−MLP| = 1.195

## largest_MLP_gain_clear_composition — graph 3148

* SMILES: `C1CCC(CC1)NC2CCCCC2`
* mol_id `CHEMBL1451838`, split D_check, scaffold `C1CCC(NC2CCCCC2)CC1`, 13 atoms / 14 bonds
* true logD **-0.380**; CHECK ADD-NORM 2.790; CHECK MLP-NORM 1.282; MLP−ADD -1.508
* surrogate P-ADD 2.068345373529922; P-CONTAIN 2.0769434200443033; P-COOCCUR 2.185264452811876  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: +0.000 / +0.000 / +0.000
* B instances (heavy-atom node ids): []
* E instances: []
* F instances (physical edge): []
* B state: `[]`
* competitor evidence: same-scaffold peers mean y = n/a (n=0); size-matched (±2 atoms, ±2 bonds) mean y = 1.25 (n=168); true label at percentile 4 of 4200; |y−ADD| = 3.170, |y−MLP| = 1.662

## fidelity_gain_without_y_gain — graph 4150

* SMILES: `Nc1ccc2cn[nH]c2c1`
* mol_id `CHEMBL594707`, split D_check, scaffold `c1ccc2[nH]ncc2c1`, 10 atoms / 11 bonds
* true logD **0.520**; CHECK ADD-NORM 1.641; CHECK MLP-NORM 1.364; MLP−ADD -0.277
* surrogate P-ADD 1.1032439462787473; P-CONTAIN 1.184626027340282; P-COOCCUR 1.1511209084185243  (DISTILL, λ=0.02, support_rms)
* ADD-NORM B/E/F contributions: +0.000 / +0.000 / +0.000
* B instances (heavy-atom node ids): []
* E instances: []
* F instances (physical edge): []
* B state: `[]`
* competitor evidence: same-scaffold peers mean y = 2.18 (n=8); size-matched (±2 atoms, ±2 bonds) mean y = 1.24 (n=85); true label at percentile 10 of 4200; |y−ADD| = 1.121, |y−MLP| = 0.844


# Structural cases (LSCF-v0)

## Case 1 — same basic structure, different local composition

Motif type `1000497` (frozen FULL size-3/4, D_fit support mass 5490).
- root in molecule 0: signature `14` with 4 rooted objects; orders {1: 1, 2: 2, 3: 1}
- root in molecule 4: signature `81` with 4 rooted objects; orders {1: 1, 2: 2, 3: 1}

## Case 2 — unseen complete local composition

Check-split root mass with a signature not present in D_fit: 0.0887. Every individual motif type in these signatures is in the frozen vocabulary (it was discovered from D_fit), so this is compositional novelty only.

Example molecule row 2055: root unseen fraction 0.857.
- root order composition {1: 1, 2: 3, 3: 3}; all component descriptors are D_fit-seen, the exact multiset is not.
- root order composition {1: 1, 2: 2, 3: 3}; all component descriptors are D_fit-seen, the exact multiset is not.

## Case 3 — what LOCAL and EARLY compute differently

Row 1666: C1 LOCAL = -4.2768, C2 EARLY = -1.5311, difference 2.7457; label -0.7000.
The molecule has 16 roots; the local response is computed per root before averaging, while EARLY applies the same function to the pooled 132-d composition.

## Case 4 — exact local contribution trace

Row 0: prediction = mu + sigma*b + sum_v contribution_v.
mu=1.2084, sigma*b=-0.0274, sum contributions=1.8769, prediction=3.0579.

| root | z order counts | contribution | top rooted content |
|---|---|---:|---|
| 14 | {1: 1, 2: 1} | +0.3584 | k1[Ssp+5deg1](); k2[Ssp+5deg1 BarRs+5deg3](Ssp+5deg1-BarRs+5deg3:B0) |
| 13 | {1: 1, 2: 3} | +0.3389 | k1[BarRs+5deg3](); k2[BarRs+5deg3 BarRsH1+5deg3](BarRs+5deg3-BarRsH1+5deg3:TRIPLE/cj) |
| 17 | {1: 1, 2: 2, 3: 3, 4: 1} | -0.3068 | k1[CarRs+5deg2](); k2[CarRs+5deg2 BarRs+5deg3](CarRs+5deg2-BarRs+5deg3:TRIPLE/cj) |
| 10 | {1: 1, 2: 3} | +0.2452 | k1[BarRs+5deg3](); k2[BarRs+5deg3 CRs+5deg3](BarRs+5deg3-CRs+5deg3:B0/cj) |

These cases are computational traces. A scalar response is not assigned a chemical interpretation.

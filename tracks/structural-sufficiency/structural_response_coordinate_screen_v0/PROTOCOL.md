# Structural Response Coordinate Screen v0

- Round: `structural_response_coordinate_screen_v0`
- Track: `tracks/structural-sufficiency/`
- Parent commit: `be3bbda8f2f158dd32172a417ad291801a1c26b8`
- Status of this file: **frozen before any panel label is read**. The panel
  construction below was exercised on structural (label-free) cache columns
  only. No target property value was used to choose a panel, a role, a context,
  a threshold, a control, or a judgement rule.

This round is CPU-only, at most 8 threads, no GPU, no neural network, no rank
search, no hyper-parameter search, no follow-up model. It reuses only the SFEC
v0/v1 PCQM4Mv2 Official Train 1M structural cache and the SFEC primary 64-S
set. Official Valid/Test structures and labels are not accessed. PCQM is not
re-scanned and no molecule is added.

The only substantive question is whether two real target-structure labels in
two environments determine a response coordinate that predicts the target
structure's full-molecule property in other environments.

---

## 0. Fixed inputs and data isolation

Read-only inputs:

| item | path |
|---|---|
| exact cells | `../structural_functional_equivalence_v0/data/cells_pcqm_train_1m.{npz,C.parquet,S.parquet,M.parquet,universe.npz}` |
| primary 64-S | `universe.npz::primary`, `universe.npz::rank` |
| official Train 1M row identities | `../lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_train1m/gids.npy` |
| cached official labels | `../structural_functional_equivalence_followup_v1/data/pcqm_labels.npy` (row-indexed `homolumogap`, eV) |

The label cache is opened with `numpy.load(..., mmap_mode="r")`. Only row
indices of selected panel molecules are read. The historical loader
`load_pcqm_labels_cached()` / `load_pcqm_labels()` is not called: no complete
CSV label vector is materialised. Every selected `row_id` must be a member of
the frozen official Train 1M `gids` array; this is asserted before any label is
read. Valid/Test labels are never read. The SFEC discovery/evaluation context
mask is **not** used as a selection rule: this round has its own panel-level
support/query split, and all used cells are official Train 1M cells. The SFEC
cut, port, bond-type and exact-key semantics are kept unchanged.

Each observation is a real complete molecule. The parent cache stores one
distinct molecule identity per exact `(C_id, S_id, bond_type)` cell; this is
verified, not assumed. A panel cell is rejected if it does not have exactly one
distinct molecule identity. No approximate structure matching is used: `C_key`
and `S_key` are the parent exact canonical keys, and `mol_id`/`mol_key` are the
parent exact full-molecule identities.

The panel manifest records `C_key`, `S_key`, `mol_id`, `mol_key`, `row_id`,
`bond_type=1`, `q_id`, `nS`, `nC`, and the panel-level access class. The access
class is:

- `reference`: A or B in any of C1–C5; usable for prediction.
- `target_support`: X in C1 or C2; usable for prediction.
- `target_query_locked`: X in C3, C4 or C5; not usable for any prediction
  parameter or choice, only for evaluation after all predictions are frozen.

No other panel's target label may help a panel. A/B reference labels in the
query environments are allowed by the task and are the reason this is a
conditional few-shot screen, not ordinary full-graph prediction and not global
zero-shot structural generalisation.

---

## 1. Panel construction (label-free, fixed hash)

### 1.1 Exact cells and support

Start from all rows with `train_mask`, `primary[S_id]` and `bond_type == 1`
(the 1M cache contains only bond type 1; this is asserted). De-duplicate rows
to one exact cell per `(C_id, S_id, bond_type)`. Require exactly one distinct
`mol_id` in each cell.

A context `C` is eligible if it contains at least three distinct primary
structures after this de-duplication. For each unordered triple of distinct
primary structures `{r1,r2,r3}` (ranks are the frozen SFEC ranks 0..63), let
`m(triple)` be the number of eligible exact contexts in which all three cell
types exist. Candidate triples require `m(triple) >= 5`.

### 1.2 Fixed ordering and roles

Let `key(r)` be the exact `S_key` string of primary rank `r`. For an unordered
triple, write its three keys in lexicographic order `k0 < k1 < k2` and form

```
triple_key = k0 + "|" + k1 + "|" + k2
H_triple   = SHA256("srcs-v0/triple|" + triple_key)
```

Candidate triples are processed in ascending `H_triple`; ties are broken by
`triple_key`. This ordering uses structural keys only.

Roles use the six permutations of the two lexicographically ordered key slots,
in this fixed order:

```
P = [(0,1,2), (0,2,1), (1,0,2), (1,2,0), (2,0,1), (2,1,0)]
H_role = SHA256("srcs-v0/perm|" + triple_key)
p      = P[int.from_bytes(H_role[:8], "little") % 6]
(A,B,X) = (k[p[0]], k[p[1]], k[p[2]])
```

Thus A/B/X roles are fixed by structural support and a fixed hash, never by a
property value.

For a triple, its shared exact contexts are ordered by

```
H_ctx = blake2b("srcs-v0/ctx|" + C_key, digest_size=8)  # little-endian uint64
```

ascending, with `C_id` as a deterministic tie-break. C1–C5 are the first five
accepted contexts in this order.

### 1.3 Greedy panel selection

Process candidate triples in `H_triple` order. For each triple, scan its shared
contexts in `H_ctx` order. A context is accepted only if:

1. it has not been used by an earlier panel;
2. all three exact cells `(C,A)`, `(C,B)`, `(C,X)` exist;
3. the three molecule identities are distinct;
4. none of the three molecules has been used by any earlier panel; and
5. the 15 molecules accumulated for this panel are all distinct.

The first five accepted contexts form one panel. Mark its five contexts and
fifteen molecules used, and move to the next triple. At most one panel is
formed per unordered triple. Stop after 300 panels or when candidate triples
are exhausted. There is no fallback that relaxes exact identity or enlarges the
cache. This deliberately makes every panel context-disjoint and
molecule-disjoint from every other panel; structural types still repeat, and
that repetition is reported.

Panel support gates:

- at least 50 panels;
- at least 20 distinct unordered structural triples;
- at least 10 distinct target X types.

If any gate fails, the decision is `INSUFFICIENT_PANEL_SUPPORT` and no real
label analysis is performed.

### 1.4 Structure repetition reporting

Panels are not independent structural types. The report records the number of
distinct A/B/X structures used, their frequencies as A, B and X, the number of
panels sharing at least one structure with another panel, the maximum number of
panels containing one structure, and the number of distinct unordered triples
and target types. The bootstrap unit is the panel (a distinct unordered
triple), not the structural type.

---

## 2. Fixed estimators

For a panel, write `y(Z,C)` for the full-molecule label of role `Z` in exact
context `C`, in eV. Define

```
d_B(C) = y(B,C) - y(A,C)
d_X(C) = y(X,C) - y(A,C)
```

C1 and C2 are the two support environments. C3, C4 and C5 are the query
environments. All methods use exactly the same panel, the same two X support
labels, and the same A/B labels. No query X label enters any parameter,
fallback decision, or method choice.

### 2.1 COORD (primary)

```
s       = d_B(C2) - d_B(C1)
beta    = (d_X(C2) - d_X(C1)) / s
alpha   = d_X(C1) - beta * d_B(C1)
yhat(C) = y(A,C) + alpha + beta * d_B(C)
```

Record `yhat_raw`. The stable version applies all three guards below:

- `abs(s) >= 0.20` eV;
- `abs(beta) <= 3`;
- `abs(d_B(C) - d_B(C1)) <= 3 * abs(s)` for the query point.

If any guard fails, or if any quantity is non-finite, the stable prediction is
the OFFSET-A prediction. These are this round's pre-set numerical protections,
not universal theoretical thresholds. The guard never reads the query X label.

### 2.2 OFFSET-A

```
delta_A = mean_{i=1,2} [ y(X,Ci) - y(A,Ci) ]
yhat(C) = y(A,C) + delta_A
```

### 2.3 OFFSET-B

```
delta_B = mean_{i=1,2} [ y(X,Ci) - y(B,Ci) ]
yhat(C) = y(B,C) + delta_B
```

### 2.4 ABS-A and ABS-B

Fit the target absolute property against the reference absolute property using
the two support observations:

```
ABS-A:  y_X(Ci) = a + b * y_A(Ci),  i=1,2
        yhat(C) = a + b * y_A(C)
ABS-B:  y_X(Ci) = a + b * y_B(Ci),  i=1,2
        yhat(C) = a + b * y_B(C)
```

The raw slope/intercept are recorded. The stable version uses the same three
guards and thresholds as COORD, with the corresponding absolute reference
coordinate in place of `d_B`:

- `abs(y_Z(C2)-y_Z(C1)) >= 0.20` eV;
- `abs(b) <= 3`;
- `abs(y_Z(C)-y_Z(C1)) <= 3 * abs(y_Z(C2)-y_Z(C1))`.

Failure falls back to the corresponding OFFSET (`ABS-A -> OFFSET-A`,
`ABS-B -> OFFSET-B`).

### 2.5 LOCAL-Q

`q(C)` is the parent `C.parquet::q_id`, the exact SFEC interface descriptor.
For a query environment `Cq`, if `q(Cq)` equals `q(C1)` or `q(C2)`, use the
mean of the matching support `d_X(Ci)` values; if both match, average both; if
neither matches, use OFFSET-A. No query X label is read.

---

## 3. Metrics

For every panel and every query `C3,C4,C5`, the error is
`e_m = yhat_m - y(X,C)`. The primary metric is absolute error MAE in eV.

Weightings, all reported for every method:

- **observation-equal**: every query observation has weight 1;
- **panel-equal**: average the three query absolute errors inside a panel, then
  average over panels;
- **target-type-equal**: average all observations of one target X type, then
  average over target types with equal weight.

For each weighting, also report RMSE. Report median absolute error for the
observation-equal view.

Paired comparisons use the same observation set:

```
diff(COORD, control) = |e_COORD| - |e_control|
```

Negative values mean COORD is better. Report the mean, median, the fraction of
observations where COORD is better, and a panel-cluster bootstrap 95% interval
(2,000 resamples, seed 0). Report relative MAE reduction
`1 - MAE_COORD / MAE_control` with the same bootstrap interval.

Additional required analyses:

1. **Coverage and fallback**: fraction of query observations with all COORD
   guards satisfied; fraction falling back to OFFSET-A; counts for denominator,
   slope, and query-range failures. Report the stable all-query result, the raw
   COORD result, and results on the common subset where COORD is actually
   enabled. Also report the panel subset where all three queries are enabled.
2. **Interpolation vs extrapolation**: classify a query as interpolation when
   `d_B(Cq)` lies inside the closed interval spanned by `d_B(C1)` and
   `d_B(C2)`, otherwise extrapolation. Report counts and MAE for each method in
   both classes.
3. **Per-target table**: one row per target X type with panel/observation
   counts, every method's MAE, paired difference versus the globally better
   OFFSET, relative reduction, and a panel-cluster bootstrap 95% interval for
   types with at least 5 panels.
4. **Reference sensitivity**: for every structure appearing as A, remove all
   panels where it is A and recompute; do the same for every structure
   appearing as B. Separately remove all panels where the most frequent
   reference structure (highest count as A or B; tie by `S_key`) occurs as A or
   B. Report the relative reduction versus the globally better OFFSET in every
   case.
5. **Leave-one-target-out**: for every X type, remove its observations and
   recompute the relative reduction. Also report each target type's share of
   the total absolute-error reduction, where the total is
   `sum(|e_offset|-|e_coord|)` over all observations.
6. **Composition-matched descriptive subset**: parse the selected `mol_key`
   strings and `S_key` strings with RDKit. Define the full-molecule formula by
   `rdMolDescriptors.CalcMolFormula`; define the fragment heavy-atom
   composition key as the multiset of `(atomic_number, formal_charge)` of all
   non-dummy atoms in the fragment, ignoring bond order and stereo. Report
   panels in which all 15 full-molecule formulas are identical and panels in
   which A/B/X fragment composition keys are identical. Compute the same
   metrics on these subsets; label them descriptive if they contain fewer than
   10 panels. No data are re-enumerated to increase this subset.
7. **Structure repetition**: the frequency and overlap statistics of Section
   1.4.

No correlation, R², low rank, or goodness-of-fit statistic is used as evidence
of success. The evidence is out-of-environment absolute prediction error
against the fixed controls.

---

## 4. Synthetic controls (never mixed with real labels)

**Positive control.** A numerical table with `y_A = (1,2,3,4,5)`,
`d_B = (0.20,0.70,0.45,0.90,1.00)`, `alpha = 0.37`, `beta = -1.40`, and
`d_X = alpha + beta*d_B` exactly. Then `y_B = y_A+d_B` and `y_X = y_A+d_X`.
COORD must recover `y_X` at C3–C5 to floating-point precision and be enabled
under the same guards.

**Negative control.** A numerical table with `y_A = (1,2,3,4,5)`,
`d_B = (0.20,0.90,0.50,1.10,0.70)`, and
`d_X = (0.10,0.80,1.80,-0.50,1.50)`. The two support points determine a COORD
line, but the three query responses are independent of that line. COORD is
allowed to be enabled, and must not beat the best simple control. This checks
that the screen does not assert an unconditional advantage.

Synthetic labels are evaluated by the same estimator functions but never enter
the real panel table, real metrics, or decision.

---

## 5. Decision rule

Data-isolation or identity failure (non-Train row id, a cell with more than one
molecule identity, a duplicate molecule inside a panel, cross-panel molecule or
context overlap, a non-finite label, or a target label used before predictions
are frozen) gives `INVALID_OR_BLOCKED`.

If panel support is insufficient (Section 1.3), the decision is
`INSUFFICIENT_PANEL_SUPPORT`; no label analysis is run.

Otherwise the decision is `COORDINATE_TRANSFER_SIGNAL` only if **all** of the
following hold:

1. `MAE_stable_COORD` is at least 15% lower than the better of OFFSET-A and
   OFFSET-B:
   `MAE_COORD <= 0.85 * min(MAE_OFFSET_A, MAE_OFFSET_B)`.
2. `MAE_stable_COORD` is strictly lower than each of ABS-A, ABS-B and LOCAL-Q
   on the same observation set.
3. The target-type-equal MAE of stable COORD is lower than the
   target-type-equal MAE of each of OFFSET-A, OFFSET-B, ABS-A, ABS-B and
   LOCAL-Q.
4. Improvement is not dominated by one target or one reference:
   - every leave-one-target-out relative reduction versus the better OFFSET is
     positive;
   - every leave-one-A-structure-out and leave-one-B-structure-out relative
     reduction is positive;
   - the largest single target type's share of total absolute-error reduction
     is below 0.50;
   - removing the most frequent reference structure leaves a positive relative
     reduction.
5. True COORD coverage is at least 0.50, where coverage is the fraction of all
   query observations whose three guards all pass and COORD is not replaced by
   OFFSET-A.

Otherwise the decision is `NO_SUPPORTED_COORDINATE_TRANSFER`.

The 15% line is this round's practical screen threshold, not a universal
statistical-significance threshold. Regardless of the outcome, this round stops
here: no rank-2, rank-4, or neural follow-up is started.

---

## 6. Deliverables and interpretation limits

Deliverables: this protocol, the minimal reproducible code, the panel
identity/split manifest, `metrics.json`, and `REPORT.md`.

A positive result would support only a conditional few-shot structural learning
pattern: the model is allowed to see the target X in two environments and the
reference A/B labels in all five environments. It is **not** ordinary
full-graph prediction and **not** global zero-shot structural generalisation.
A negative result does not prove that no structural response coordinate exists;
it only says this fixed two-label affine screen, on this exact-cell panel
support, did not beat the simple controls by the pre-set margin.

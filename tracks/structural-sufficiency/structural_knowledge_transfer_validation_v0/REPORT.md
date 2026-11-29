# REPORT — Structural Knowledge Transfer Validation v0

Round `structural-knowledge-transfer-validation-v0` · seed 0 · local CPU only, 0 A100·h ·
wall clock ≈ 1.5 min of compute for the complete re-run (target 60–90, hard 120) ·
predecessor `additive_structural_knowledge_capacity_audit_v0` @ `54714e9e`.

Every number below is produced by `code/phase0_verify.py`, `code/phaseA_semantics.py`,
`code/phaseC_main.py`, `code/phaseD_transfer.py`, `code/phaseE_cases.py`,
`code/make_figures.py`, `code/provenance.py`, `code/final_verify.py`. All 11 Phase-0 gates
and all 11 delivery gates pass (`analysis/verification.json`, `all_pass = true`). Units are
original logD unless stated. **D_check has been inspected in earlier rounds and is not an
independent blind test**; Test labels were never loaded. The historical reference models
were selected under different protocols (official Train for TDSS/GINE, D_fit for ADD-4) and
are disclosed as references only.

---

## 0. One-paragraph answer

The real, exactly computed structural semantics are a genuine block structure — the 1116
FULL types fall into 7 attribute-erased topology groups and 278 coarse families, and the
masked local-attribute relation is sparse but real (2074 non-zero pairs, 17 % of
within-family pairs, 182 isolated types). Sharing them in the frozen additive function
space **does not improve held-out prediction**. At the pre-registered fixed complexity
(df = 600) the independent arm is the best (D_check RMSE 0.8314); every sharing arm is
within +0.003 to +0.011 of it and all three random permutations are statistically
indistinguishable from the real semantics (REAL − mean(RANDOM) = +0.0037, 95 % CI
[−0.0014, +0.0079]). At the CV-selected complexity the three support-shrinkage arms land
at 0.8625–0.8627 because D_fit CV prefers df = 300 for them, a tie-level selection
difference that by itself creates a 0.03 held-out gap. The low-support diagnostics are the
one place where real structure matters: removing the fitted low-support contributions hurts
prediction, and the REAL prior makes those contributions more useful than random sharing
(+0.0148 per molecule, CI [+0.0047, +0.0256]) — but coarse-parent sharing is stronger still
(+0.0259 over random, and +0.0111 over REAL), and none of it improves the overall RMSE.
COLD exposure is structurally tiny (0/1/2 types per fold, 20 molecules in total) and its
direction is not fold-consistent. Labels: **`SEMANTIC_PRIOR_UNSUPPORTED`** for the global
predictive claim, with **`LOCAL_TRANSFER_WITHOUT_GLOBAL_GAIN`**,
**`COARSE_FAMILY_SHARING_ONLY`** (coarse parent carries the only local signal; the
fine-grained refinement dilutes it), **`COLD_TRANSFER_SUPPORT_LIMITED`** and
**`TRANSFER_TEST_INCONCLUSIVE`** for the COLD local block (20 molecules, wide intervals,
fold-inconsistent direction). The frozen
structural-count additive sharing route should be stopped.

---

## 1. Phase 0 — what was actually verified (11/11 gates)

| gate | result |
|---|---|
| NORM design identity | max abs diff 0 against the SKR design used by the frozen checkpoints; 4200 × 1529, sha256 `93295bfe…12707` |
| integer count recovery | `round(value·√N)` exact: max fractional error 7.1e-15, zero non-integer counts, round-trip 1.8e-15, 250 274 non-zero D_fit entries |
| labels / rows / folds | y identical to the design label vector; D_fit 2659, D_check 701, Valid 420; folds 886/886/887; zero scaffolds shared between folds |
| canonical keys | 1116 FULL + 411 COARSE keys parsed; exact canonical key invariant under renumbering for 1116/1116; 7 attribute-erased topology groups |
| parent mapping | all 1116 parents recovered by re-canonicalising the parsed FULL key with the coarse attribute columns; 278 distinct parents; 0 missing |
| atom / bond fields | 9 atom fields (atomic-number index = Z−1, chirality, degree, formal-charge index = charge+5, H count, radical electrons, hybridization index, aromatic, in-ring) and 3 bond fields (type, stereo, conjugated); coarse columns (0,3,7)/(0) reproduce every parent |
| ASKC ADD-4 restriction | the COARSE+size basis built on columns [0,413) is bit-identical to the restriction of the full ADD-4 basis (knots, scales, keep mask); width 2064 |
| historical metrics | all six quoted numbers reproduced to ≤3.2e-5 (ADD-CONT 0.8079/0.8609, ADD-4 0.8276/0.8668, ADD-16 0.9298/0.9303, ADD+JOINT 0.8634, MLP 0.7176/0.7504, GINE 0.6332/0.6874) |
| CHECK vocabulary support | every FULL type has ≥3 D_fit scaffolds (min 3, median 19); 147 types have ≤5, so D_check/Valid can only expose RARE, not true COLD, for the final model |
| asset hashes | design and `internal_splits.npz` match the frozen digests |
| Test untouched | 420 Test rows, none used for fitting or reporting; predictions are NaN on Test |

---

## 2. Phase A — the real semantic relation

**Construction.** Every FULL canonical key was parsed into its vertex set, true undirected
edges, 9 atom and 3 bond fields. Each vertex (edge) in turn had only its *non-coarse*
attribute slots replaced by a dedicated MASK value (99), everything else kept, and the
masked attributed graph was re-canonicalised with the existing exact routine. 1116 types
produce 3609 atom-mask and 2564 bond-mask descriptors over a vocabulary of 4707; no type
lacks a descriptor. `M = U Uᵀ` from the L2-normalised count vectors is PSD (min eigenvalue
0.221) with unit diagonal; `P = 1[parent equal]` is PSD; `S_REAL = 0.5P + 0.5M` is PSD
(min eigenvalue 0.112) with unit diagonal and row sums 1–39.3 (median 4.29).

| statistic | value |
|---|---|
| FULL types / coarse families / topology groups | 1116 / 278 / 7 |
| family size | max 69, median 2, mean 4.0, 116 singleton families |
| topology groups | `n2e1` 252, `n3e2` 459, `n3e3` 2, `n4e3 path` 246, `n4e3 star` 88, `cycle5` 28, `cycle6` 41 |
| M off-diagonal non-zero pairs | 2074 (density 3.3e-3; 17.1 % of the 12 102 within-family pairs) |
| M cross-parent pairs | **0** (maximum M on a cross-parent pair = 0.0) |
| isolated FULL types | 182 (16.3 %); 934 types have a fine-grained neighbour |
| non-zero M value quantiles | 0.045 / 0.30 / 0.52 (min / median / max) |

**A structural consequence that must be stated.** A masked descriptor keeps *all* coarse
attributes, so two structures can match only if their coarse-attributed graphs are
isomorphic, i.e. only if they already share a COARSE parent. `M` is therefore a strict
refinement *inside* `P`, never a new cross-family relation. `S_REAL` and `P` have identical
support; they differ only in how mass is distributed among family members (uniform for
`P`, similarity-weighted for `S_REAL`, with half of the family mass). This was verified,
not assumed: the maximum of `M` over cross-parent pairs is exactly 0.

**Example pairs** (from `semantic_graph_statistics.json`): two `n2e1` carbon structures with
the same parent whose only difference at the matched masked node is `is_in_ring` 0→1
(M = 0.516); a `n2e1` pair differing in `n_hydrogens` 1→2 (M = 0.516). These are exactly
the allowed local attribute differences.

**Random control.** Permutations are drawn inside (topology group × scaffold-support bin)
cells with seeds 0/1/2; cells have median size 19.5 and only 4–23 of 1116 structures fall
in singleton cells. 97.6–98.3 % of all FULL identities move, every real nearest neighbour
is retained only 6.1–7.9 % of the time, and the off-diagonal matrix difference has relative
Frobenius norm 1.33–1.34. At the *molecule-kernel* level the change is more modest
(off-diagonal Pearson 0.955–0.967, relative Frobenius 0.175–0.237), because the individual
`d_s` part and the diagonal dominate `K_FULL`. The null is strong at the relation level and
moderate at the kernel level; this limits power and is not evidence for the semantic prior.

---

## 3. Phase B/C — function space and the seven arms

FULL types of one topology group share one basis: a linear term plus hinges at the pooled
positive 25/50/75/90 % quantiles, each scaled by one pooled support-RMS per (group, basis)
— 35 basis functions in total (7 groups × 5) with 5384 of 5580 columns surviving duplicate
and zero filtering. A zero-support type keeps the group basis; no group was untransferable
in any fold. The COARSE+size branch is the ASKC ADD-4 construction, identical in every arm.
`d_s = h_s/(h_s+5)`, `A = diag(1/√(1+d_s))`; `R_IND = I`, `R_SUPPORT = diag(d_s)`,
`R_PARENT = A(D+P)A`, `R_REAL = A(D+S_REAL)A`, `R_RANDOM = A(D+ΠSΠᵀ)A`. The sharing
matrices have unit diagonal by construction (verified: max deviation < 1e-10); SUPPORT has
`d_s = 0` on COLD types and INDEPENDENT/SUPPORT give such types exactly zero coefficient.
`R = LLᵀ`; the factorised kernel matches the explicitly built `B R Bᵀ` to 1.7e-13 (relative
Frobenius 4.4e-16) on a fixed 150-row sample, and every kernel is PSD after clipping a
negative eigenvalue mass of 0.

Solver: fit-only centering, unpenalised intercept, trace-normalised centred kernel,
eigendecomposition, ridge in the eigenbasis. Maximum additive-closure error 6.1e-13; the
COLD and RARE ablation deltas close with the prediction difference to 6.5e-13. The FULL
branch carries 40.1 % (INDEPENDENT), 38.9 % (SUPPORT), 40.8 % (PARENT), 40.6 % (REAL) and
40.1–40.2 % (RANDOM) of the centred kernel trace — no arm-specific branch reweighting.

**CV and df selection (D_fit only).** Mean fold ratio `MSE_val / Var_target_train`:

| arm | CONT | selected | Q2 | selected |
|---|---|---|---|---|
| INDEPENDENT | 0.6939 / 0.5222 / 0.5143 / 0.7699 (100/300/600/1000) | 600 | 0.7866 / 0.7051 / 0.8935 / 1.7991 | 300 |
| SUPPORT | 0.6914 / 0.5221 / 0.5260 / 0.8015 | 300 | 0.7852 / 0.7053 / 0.9132 / 1.8725 | 300 |
| PARENT | 0.6828 / 0.5144 / 0.5249 / 0.8076 | 300 | 0.7787 / 0.6994 / 0.9164 / 1.9143 | 300 |
| REAL | 0.6869 / 0.5153 / 0.5153 / 0.7823 | 300 (tie) | 0.7813 / 0.6992 / 0.8994 / 1.8433 | 300 |
| RANDOM-0 | 0.6930 / 0.5244 / 0.5212 / 0.7720 | 600 | 0.7866 / 0.7082 / 0.9062 / 1.7907 | 300 |
| RANDOM-1 | 0.6925 / 0.5257 / 0.5207 / 0.7762 | 600 | 0.7850 / 0.7057 / 0.9032 / 1.8342 | 300 |
| RANDOM-2 | 0.6948 / 0.5249 / 0.5233 / 0.8070 | 600 | 0.7859 / 0.7050 / 0.9032 / 1.8778 | 300 |

Two facts matter for the interpretation. (i) df = 1000 is unstable for every arm (ratios
0.77–0.81 on CONT, 1.79–1.91 on Q2), consistent with the predecessor. (ii) The CONT
selection differences between arms are 0.000–0.010 in ratio. INDEPENDENT improves from
0.5222 at df 300 to 0.5143 at 600, while REAL is flat (0.5153/0.5153) and SUPPORT/PARENT
prefer 300 by ≤0.011. The CV-selected df therefore differs across arms for reasons at the
level of selection noise, and that difference alone moves D_check RMSE by up to 0.03. The
pre-registered fixed df = 600 coordinate is reported alongside throughout, and is the
primary coordinate for the OOF transfer analysis.

---

## 4. Phase F1 — global prediction (CONT, original logD)

D_check is the primary diagnostic; Valid is supportive. `FULL` = the model at its
CV-selected df; `df600` is the pre-registered fixed complexity.

| arm | df | D_fit RMSE | **D_check RMSE** | D_check MAE | D_check skill | Spearman | q50 AUC | same-Q4 dir | Valid RMSE | df600 D_check |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INDEPENDENT | 600 | 0.4964 | **0.8314** | 0.6253 | 0.5396 | 0.7399 | 0.8640 | 0.5830 | 0.8422 | 0.8314 |
| SUPPORT | 300 | 0.6594 | 0.8625 | 0.6757 | 0.5045 | 0.6951 | 0.8360 | 0.5784 | 0.8758 | 0.8347 |
| PARENT | 300 | 0.6562 | 0.8627 | 0.6765 | 0.5043 | 0.6926 | 0.8340 | 0.5782 | 0.8840 | 0.8423 |
| REAL | 300 | 0.6566 | 0.8627 | 0.6763 | 0.5043 | 0.6951 | 0.8356 | 0.5787 | 0.8778 | 0.8373 |
| RANDOM-0 | 600 | 0.4965 | 0.8348 | 0.6282 | 0.5358 | 0.7364 | 0.8613 | 0.5814 | 0.8433 | 0.8348 |
| RANDOM-1 | 600 | 0.4981 | 0.8314 | 0.6251 | 0.5396 | 0.7400 | 0.8633 | 0.5848 | 0.8488 | 0.8314 |
| RANDOM-2 | 600 | 0.4985 | 0.8345 | 0.6266 | 0.5362 | 0.7383 | 0.8621 | 0.5841 | 0.8430 | 0.8345 |
| historical ADD-4 | 600 | — | 0.8276 | 0.6331 | 0.5438 | 0.7377 | 0.8537 | 0.5928 | 0.8668 | — |
| frozen TDSS ADD | — | — | 0.8079 | 0.6238 | 0.5653 | 0.7509 | 0.8694 | 0.5911 | 0.8609 | — |

OOF RMSE over D_fit (fold-val, df = 600): INDEPENDENT 0.8646, SUPPORT 0.8743, PARENT 0.8731,
REAL 0.8652, RANDOM 0.8706/0.8700/0.8718. At df = 300: 0.8706, 0.8705, 0.8639, 0.8647,
0.8726, 0.8735, 0.8727. Q2 (all arms select df = 300): D_check 0.8285 (IND) / 0.8299 /
0.8340 / 0.8313 / 0.8275 / 0.8282 / 0.8306, Valid 0.7963 / 0.7981 / 0.8072 / 0.8003 /
0.7971 / 0.7984 / 0.7981, q50 AUC ≈ 0.80–0.81. Q2 shows the same pattern.

At fixed df = 600 the independent arm and RANDOM-1 are tied at 0.8314, i.e. exactly the
random-share control, and both are within 0.004 of the historical ADD-4 (CI [−0.0287,
+0.0315]). No sharing arm closes the gap to the frozen TDSS ADD, MLP or GINE; the distance
to MLP-CONT (0.7176) remains 0.12–0.15 RMSE.

## 5. Phase F2/F3 — required contrasts, paired scaffold bootstrap

Paired scaffold-cluster bootstrap, 1000 draws, seed 0, one shared draw for all arms.
Positive = the first arm is worse. CIs are evaluation-sample uncertainty (the folds share
training molecules), not training-replicate variance.

| contrast | selected df ΔRMSE [95 % CI] | df = 600 ΔRMSE [95 % CI] |
|---|---|---|
| SUPPORT − INDEPENDENT | +0.0311 [−0.0023, +0.0661] | +0.0033 [−0.0003, +0.0063] |
| PARENT − SUPPORT | +0.0002 [−0.0044, +0.0046] | +0.0077 [−0.0002, +0.0144] |
| REAL − SUPPORT | +0.0002 [−0.0028, +0.0034] | +0.0026 [−0.0014, +0.0062] |
| REAL − PARENT | −0.0000 [−0.0021, +0.0021] | −0.0051 [−0.0094, −0.0001] |
| REAL − mean(RANDOM) | +0.0291 [−0.0046, +0.0661] | +0.0037 [−0.0014, +0.0079] |
| REAL − RANDOM-0 | +0.0279 [−0.0058, +0.0644] | +0.0025 [−0.0032, +0.0069] |
| REAL − RANDOM-1 | +0.0313 [−0.0021, +0.0681] | +0.0059 [−0.0008, +0.0113] |
| REAL − RANDOM-2 | +0.0282 [−0.0072, +0.0666] | +0.0028 [−0.0019, +0.0067] |
| REAL − historical ADD-4 | +0.0351 [+0.0097, +0.0611] | +0.0097 [−0.0265, +0.0409] |
| REAL − frozen TDSS ADD | +0.0548 [+0.0288, +0.0831] | +0.0294 [−0.0195, +0.0694] |

Mean random RMSE (mean of the three arms' losses, never an ensemble of their predictions):
0.8336 at df 600 and 0.8640 at df 300. Skill differences mirror the RMSE ones (e.g.
REAL − mean(RANDOM) skill −0.0041 [−0.0083, +0.0017] at df 600). On Valid the ordering is
the same. The three random permutations are not a formal randomisation test.

**What these contrasts say.** (a) Support-aware shrinkage does not help; at df 600 it costs
0.0033 and at the selected df it coincides with the selection artefact. (b) Coarse-family
sharing alone is the worst global arm at df 600 (+0.0077 over SUPPORT, CI excludes 0
marginally). (c) The fine-grained real relation recovers 0.0051 of that damage at df 600
(REAL − PARENT CI excludes 0) but is still 0.0037 worse than random sharing and 0.0059
worse than the independent arm. (d) Every sharing arm is worse than the historical ADD-4,
and far from the frozen neural ADD.

## 6. Phase E — direct transfer validation

### E1 — exposure (frozen before any error was inspected)

| fold | COLD types in fold-val | molecules | RARE types | RARE molecules | SEEN types |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 241 | 432 | 834 |
| 1 | 1 (`n3e2`, parent 90, 42 seen / 19 strong donors) | 5 (4 scaffolds) | 240 | 438 | 835 |
| 2 | 2 (`n6e6`, parent 225, 5/4 donors; `n3e2`, parent 201, 7/3 donors) | 15 (6 scaffolds) | 267 | 445 | 829 |

The final D_fit model has min support 3, median 19; 147 RARE types (≤5) and 969 SEEN.
On D_check, 583 molecules have zero RARE NORM mass, 117 have (0, 0.25], 1 has (0.25, 0.5],
0 above 0.5; 111 molecules carry a RARE type with a real seen donor. **COLD exposure is
limited by construction** — this is reported as `COLD_TRANSFER_SUPPORT_LIMITED`, and no
split was altered to manufacture exposure.

### E2 — OOF error by frozen molecule group (CONT, df = 600)

| group | n | scaffolds | INDEPENDENT | SUPPORT | PARENT | REAL | mean RANDOM |
|---|---:|---:|---:|---:|---:|---:|---:|
| ALL | 2659 | 1262 | 0.8646 | 0.8743 | 0.8731 | 0.8652 | 0.8708 |
| COLD | 20 | 10 | 0.8114 | 0.7653 | 0.7584 | 0.7736 | 0.8189 |
| COLD with strong donor | 20 | 10 | 0.8114 | 0.7653 | 0.7584 | 0.7736 | 0.8189 |
| RARE, no COLD | 1295 | 675 | 0.8935 | 0.9073 | 0.9080 | 0.8965 | 0.9001 |
| NEITHER | 1344 | 665 | 0.8366 | 0.8429 | 0.8397 | 0.8353 | 0.8423 |

All 20 COLD molecules have a strong semantic donor (no "COLD without donor" group exists).
The COLD subset favours the shrinkage arms by 0.04–0.05 but is 20 molecules; the large RARE
subset favours INDEPENDENT. At df = 300 the group ordering is essentially flat.

### E3/E4 — is the low-support contribution actually used, and does it help?

Fixed feature ablation (`x_s = 0` for the selected FULL columns on the evaluation rows only;
no refit; coefficients, intercept, NORM denominator and centering statistics unchanged).
`Δ = ŷ_full − ŷ_masked`; `gain = (y−ŷ_masked)² − (y−ŷ_full)²`; positive gain = the
contribution helped.

**COLD (20 molecules, df = 600, CONT).**

| arm | mean \|Δ\| | mean gain | positive fraction | gain +mass | gain −mass |
|---|---:|---:|---:|---:|---:|
| INDEPENDENT | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 |
| SUPPORT | 0.0000 | 0.0000 | 0.000 | 0.000 | 0.000 |
| PARENT | 0.0389 | +0.0036 | 0.500 | +0.463 | −0.391 |
| REAL | 0.0188 | +0.0010 | 0.500 | +0.245 | −0.225 |
| RANDOM-0/1/2 | 0.0203 / 0.0126 / 0.0467 | −0.0062 / −0.0113 / −0.0331 | 0.40 / 0.50 / 0.30 | — | — |

INDEPENDENT and SUPPORT give exactly zero COLD contribution (verified numerically to 0.0),
as the prior requires; PARENT/REAL/RANDOM do produce non-zero contributions through their
shared rows, and the per-structure coefficients sum to the prediction difference to 1.9e-13.
`REAL − mean(RANDOM)` = **+0.0179 [0.0076, 0.0269]**, `REAL − PARENT` = −0.0026
[−0.0074, +0.0032]. But the direction is not fold-consistent: fold 1 (5 molecules) REAL
−0.0207 vs random mean −0.0198, fold 2 (15 molecules) REAL +0.0082 vs random mean −0.0159.
With 20 molecules in 10 scaffold clusters the interval is optimistic. **The COLD path is
active and can be positive, but it is not demonstrated.**

**RARE supplementary block (pre-declared in PROTOCOL §6; 1315 molecule-fold rows).**

| arm | mean \|Δ\| | mean gain | positive fraction | gain +mass | gain −mass |
|---|---:|---:|---:|---:|---:|
| INDEPENDENT | 0.0522 | +0.0150 | 0.568 | +55.3 | −35.6 |
| SUPPORT | 0.0272 | +0.0086 | 0.573 | +28.8 | −17.4 |
| PARENT | 0.0997 | +0.0390 | 0.574 | +122.4 | −71.1 |
| REAL | 0.0764 | +0.0279 | 0.559 | +89.7 | −53.0 |
| RANDOM mean | 0.0632 | +0.0131 | 0.533 | — | — |

`REAL − mean(RANDOM)` = +0.0148 [0.0047, 0.0256]; `REAL − SUPPORT` = +0.0193 [0.0075,
0.0325]; `REAL − INDEPENDENT` = +0.0129 [0.0024, 0.0241]; `REAL − PARENT` = −0.0111
[−0.0193, −0.0037]; `PARENT − mean(RANDOM)` = +0.0259 [0.0090, 0.0450]. Per fold, REAL is
+0.0082/+0.0205/+0.0544 and the random mean +0.0222/+0.0004/+0.0168, so REAL beats the
random mean in folds 1 and 2 but not fold 0. The gains are not normalised by contribution
amplitude; per unit of |Δ| the order is PARENT 0.39, REAL 0.37, SUPPORT 0.32,
INDEPENDENT 0.29, random 0.10–0.28, so the real semantic prior is better than random at
equal amplitude, but the coarse-parent prior is at least as good.

### E5 — full D_fit model on D_check by low-support exposure (CONT)

| RARE NORM-mass bin (D_check) | n | INDEPENDENT | SUPPORT | PARENT | REAL | mean RANDOM |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 583 | 0.8240 | 0.8582 | 0.8580 | 0.8585 | 0.8269 |
| (0, 0.25] | 117 | 0.8698 | 0.8869 | 0.8895 | 0.8867 | 0.8687 |
| (0.25, 0.5] | 1 | — | — | — | — | — (not interpretable) |
| has a real RARE donor | 111 | 0.8221 | 0.8459 | 0.8445 | 0.8436 | 0.8183 |
| no real RARE donor | 590 | 0.8332 | 0.8656 | 0.8661 | 0.8662 | 0.8364 |

REAL is not meaningfully better than SUPPORT, PARENT or mean RANDOM in any group (its
largest nominal lead is 0.0002 RMSE); even the donor-carrying group is 0.021 worse than
INDEPENDENT and 0.025 worse than random. The degradation of the sharing arms is uniform
across exposure groups, i.e. it comes from the global branch balance, not from a failed
low-support transfer. Q2 gives the same picture (e.g. donor group
REAL 0.8421 = INDEPENDENT 0.8421, random 0.841).

## 7. Phase G — three structural cases (model contributions, not causal effects)

Selection was deterministic and used structure/support only. Full tables are in
`analysis/structural_cases.md`.

1. **COLD recipient 764** (`n3e2`, parent 201, h = 0 in fold 2) with donor 981 (h = 21,
   S_REAL = 0.5, M = 0). The two graphs differ at two non-coarse positions (a carbon
   H count 2→1 and a nitrogen hybridization sp3→sp2), so no single-mask descriptor matches
   and the relation is coarse-parent only. INDEPENDENT/SUPPORT give exactly 0; PARENT gives
   +0.029 and REAL +0.014 on the 9 held-out molecules carrying it, RANDOM-0/1/2 give
   −0.020/−0.003/−0.037. RMSE on those molecules: PARENT 0.816, REAL 0.862, INDEPENDENT
   0.937 (9 molecules, 3 scaffolds).
2. **RARE recipient 162** (`n2e1`, parent 0, h = 4) with donor 875 (h = 635, S_REAL = 0.5,
   M = 0): again a coarse-parent-only relation — the recipient (`Csp2 deg3` –
   `Csp3 chi1 H1`) differs from the donor (`CRsp3H2 – CRsp3H2`) in more than one non-coarse
   position, so no masked descriptor matches. The recipient's own D_check value is
   0.20–0.25 while the donor's
   observed range reaches 1.70, so most of the donor function is prior-only for the
   recipient. PARENT scales the recipient curve to +0.08 at x = 0.20 and +0.56 at 1.70, REAL
   to +0.04 and +0.31, random to +0.004…+0.02. On the 5 held-out molecules carrying it
   (1 scaffold) the contribution helps: PARENT +0.108, REAL +0.049, RANDOM-0/1/2
   +0.018/+0.005/+0.023 gain per molecule.
3. **Fine-grained same-parent pair 168 ↔ 1033** (`n2e1`, parent 0, 69-member family, 57
   donors; S_REAL = 0.758, M = 0.516 vs P = 1): the matched masked position differs in six
   non-coarse fields (chirality 0→1, degree 3→4, H 0→1, hybridization sp2→sp3, in-ring
   0→1). PARENT gives +0.064 and REAL +0.030 at the recipient's observed value; the
   historical independent estimate is −0.008. On 11 held-out molecules (7 scaffolds)
   the PARENT contribution *hurts* (RMSE 0.747 with vs 0.726 without), REAL also hurts
   (0.756 vs 0.746), while random is neutral.

The cases show the mechanism clearly: the coarse-parent prior transfers a large,
family-uniform curve; the fine similarity halves it; random sharing injects arbitrary
curves; and the independent route can give the "wrong" sign for RARE structures. None of
this is a causal statement about the structures.

## 8. Labels, competing explanations and the route decision

**Labels.** `SEMANTIC_PRIOR_UNSUPPORTED` (the global claim: the fixed real semantic prior
was run correctly, the null breaks the relations, support is large for RARE, but REAL fails
to beat the independent arm and the random controls); `LOCAL_TRANSFER_WITHOUT_GLOBAL_GAIN`
(low-support contributions are useful, REAL > random by +0.015/molecule, but overall error
does not improve and is slightly worse); `COARSE_FAMILY_SHARING_ONLY` in the specific sense
that the coarse-parent part carries the entire local gain while the fine refinement
(fold-supportive in one contrast) dilutes it; `COLD_TRANSFER_SUPPORT_LIMITED` and, for that
same block, `TRANSFER_TEST_INCONCLUSIVE` (0/1/2 COLD types, 20 molecules, wide intervals,
inconsistent fold direction). No `SEMANTIC_NULL_WEAK`: 98 % of identities move and the real
nearest neighbour is retained only 6 % of the time, so the control does break the real
relations; the molecule-kernel change is moderate (0.18–0.24), which limits power and is
counted as a competing explanation, not as a failed null.

**Competing explanations that are not excluded.**
(i) The df-selection noise: the primary selected-df comparison is dominated by a tie-level
CV difference; at df 600 the real-vs-random difference is +0.0037 with a CI containing 0.
(ii) Kernel-level null strength: the shared part is ~40 % of the kernel trace and the
permuted kernel retains 96 % correlation, so a small true effect could be hidden.
(iii) The frozen prior is one particular construction: `S_REAL` is forced inside `P` by the
protocol's mask definition, so "fine-grained semantics" here means within-family
reweighting, not cross-family similarity. A different, non-mask-based semantic relation was
not tested and is not claimed to fail.
(iv) The function space is fixed (linear + 4 hinges, pooled knots): the local gain could be
larger in a different basis, but that is outside this round's pre-registration.

**Decision.** Stop developing sharing variants of frozen structural counts with independent
additive functions. The evidence does not support a semantic transfer benefit, the local
low-support gain is smaller than the practical 0.02–0.03 logD RMSE reference and is bought
with a global cost, the coarse-parent part is the only part with a consistent local signal,
and no arm reaches the historical additive model. `NEXT_DIRECTION.md` returns to the
long-term goal.

## 9. The nine required questions

**1. Does ordinary support-aware shrinkage improve generalisation of independent structural
functions?** *Observed:* no. `SUPPORT − INDEPENDENT` = +0.0033 [−0.0003, +0.0063] at
df 600 and +0.0311 [−0.0023, +0.0661] at the selected df; OOF 0.8743 vs 0.8646.
*Interpretation:* shrinking full-range structural contributions towards zero costs more
signal than it removes variance. *Competing:* at df 300 the sign reverses by −0.0013
(CI [−0.0026, 0.0000]), so the effect is small and complexity-dependent; the df choice is
entangled. *Decision:* do not use support shrinkage as a route.

**2. Does real coarse-family sharing add anything?** *Observed:* locally yes (the largest
RARE ablation gain, +0.0259 over random; the largest COLD contributions), globally no
(+0.0077 over SUPPORT at df 600, worst arm; no gain over SUPPORT at the selected df).
*Interpretation:* a family-uniform prior helps the structures that need support but
over-shares everywhere else. *Competing:* the local gain is not fold-consistent and the
global loss is small. *Decision:* no global value; the local effect is the only thing worth
remembering.

**3. Does the finer real attribute-graph semantics add value beyond the coarse parent?**
*Observed:* at df 600 REAL is 0.0051 better than PARENT (CI [−0.0094, −0.0001]) but on the
low-support ablation REAL is 0.0111 worse than PARENT (CI [−0.0193, −0.0037]); on
D_check it is not better than SUPPORT/RANDOM. *Interpretation:* the fine relation halves
the coarse prior and adds a small similarity-weighted component; it trades low-support
transfer for slightly better overall calibration. *Competing:* `M` is structurally confined
inside `P` (masked descriptors keep all coarse attributes), so this contrast is a
within-family weighting contrast, not evidence about attribute-graph similarity in general.
*Decision:* no incremental predictive value.

**4. Does real sharing beat support/topology-matched random sharing?** *Observed:* no at the
global level (+0.0037 [−0.0014, +0.0079] at df 600, +0.0291 [−0.0046, +0.0661] at the
selected df); locally on RARE, yes (+0.0148 [0.0047, 0.0256]). *Interpretation:* the real
relation is better than a random one where the shared coefficients are actually used
(low-support), but not enough to change overall prediction. *Competing:* the null is only
moderate at kernel level; and the local result is not fold-consistent. *Decision:* a local
transfer signal exists but is not practically useful.

**5. Do fold-training zero-support structures actually receive a non-zero contribution?**
*Observed:* yes for PARENT/REAL/RANDOM (|Δ| up to 0.12, mean 0.013–0.047), exactly zero for
INDEPENDENT/SUPPORT; the contribution closes with the prediction difference to 1.9e-13.
*Interpretation:* the shared prior does propagate to unseen structures as intended.
*Competing:* the magnitude is set by the donor curve, not identified by data. *Decision:*
the mechanism is real, the knowledge is not validated.

**6. Do those zero-support contributions improve held-out predictions?** *Observed:* on
20 COLD molecules, REAL +0.0010/molecule and PARENT +0.0036 vs random mean −0.0169; the
pooled REAL − random contrast is +0.0179 [0.0076, 0.0269] but the fold directions conflict
(fold 1 REAL −0.021, fold 2 REAL +0.008). *Interpretation:* at best a small positive effect
on a handful of molecules, at worst a random one. *Competing:* 20 molecules in 10 scaffold
clusters cannot resolve it; the interval is optimistic. *Decision:* not validated; label
`COLD_TRANSFER_SUPPORT_LIMITED`.

**7. Is the real-sharing advantage concentrated in low-support molecules?** *Observed:* the
only positive REAL − random contrast is the RARE-ablation gain (+0.0148), and the RARE
D_check subset shows no REAL advantage (0.8965 vs 0.9001 random on OOF; 0.8867 vs 0.8687 on
D_check at (0, 0.25]). *Interpretation:* the benefit exists in the *contribution* that the
model assigns to low-support structures, not in the *error* on low-support molecules — the
rest of the model absorbs or masks it. *Competing:* ablation gains are conditional on the
model and not normalised by error scale. *Decision:* a genuine but non-decisive local
effect.

**8. Does real sharing narrow the gap between the stronger ADD and MLP?** *Observed:* no.
REAL is 0.8627 (selected) / 0.8373 (df 600) on D_check; TDSS ADD 0.8079, MLP 0.7176,
GINE 0.6332. The REAL − MLP gap is 0.145 / 0.120 vs 0.114 for INDEPENDENT.
*Interpretation:* sharing does not change the additive/neural gap. *Competing:* none of the
additive arms in this round are stronger than the historical ADD-4. *Decision:* no.

**9. Is there enough evidence to continue the current count-based independent structural
knowledge route?** *Observed:* no sharing arm improves overall prediction; the best local
transfer effect is ~0.015 gain per affected molecule and is not fold-consistent; no arm
beats the 2023-era additive reference. *Interpretation:* the limitation is not the sharing
prior but the ability of graph-level supervision to identify per-structure functions — a
per-column function estimated from 3–20 scaffolds is not identifiable, and a semantic prior
only redistributes an unidentifiable quantity. *Competing:* a different (non-additive,
instance-level) use of the same structures was not tested here. *Decision:* pause the
current route; `NEXT_DIRECTION.md` proposes going back to the original goal (real structural
objects + instance organisation + identifiable reusable knowledge).

## 10. Reproduction, resources, deviations

`code/run_all.sh` reruns everything in ~9 min on 8 BLAS threads, CPU only:
phase0 (4 s), phaseA (6 s), phaseC (50 s), phaseD (14 s), cases (2 s), figures (5 s),
provenance + delivery gates (2 s). Peak dense objects: one 2659×2659 float64 kernel plus
its eigenvector matrix (~112 MB), one 3780×2659 cross kernel (~80 MB), group-by-group FULL
accumulation (largest topology group 459 types). No OOM, no swap event, 0 GPU-hours.

Deviations and disclosures: (1) the COLD analysis is supplemented by a pre-declared RARE
ablation because D_fit requires ≥3 scaffolds per type and COLD exposure is structurally
0/1/2 types (declared in PROTOCOL §6 before fits); (2) the semantic matrices are defined on
the whole frozen D_fit vocabulary — label-free structural transductive preprocessing;
(3) `S_REAL` is structurally confined inside `P` (a mask keeps all coarse attributes),
which limits what "fine-grained semantics" can mean here; (4) the CV-selected df is
unstable across arms and the fixed df = 600 sensitivity is reported alongside; (5) Case 2
required held-out presence and prioritised held-out coverage when choosing the recipient
(a label-free property of the case); (6) the three RANDOM permutations are a control family,
not a formal randomisation test; (7) D_check is a repeated-use diagnostic. No protocol
definition was changed after results were seen.

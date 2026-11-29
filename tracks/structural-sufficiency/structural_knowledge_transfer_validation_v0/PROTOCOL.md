# PROTOCOL — Structural Knowledge Transfer Validation v0

Round ID `structural-knowledge-transfer-validation-v0` · seed 0 · parent track
`structural-sufficiency` · direct predecessor `additive_structural_knowledge_capacity_audit_v0`
(commit `54714e9e`). This document is the pre-registered design; its machine-readable
mirror is `configs/frozen.json`, written before any new fit. Nothing below was changed
after results were seen; post-hoc material is labelled as such in `REPORT.md`.

## 0. Question and bounds

When the same structural object lacks training support in one fold, can knowledge from
other *real* related structures improve its prediction? This is the last targeted test of
the frozen structural-count representation with independent additive structural functions.
It is **not** a search for a new sharing module.

Hard bounds: ogbg-mollipo only; seed 0; CPU only; 0 A100·h; no neural network of any kind;
no new structural vocabulary; no new molecular descriptor; no new dataset (no HIV/ZINC);
no structural-instance relational module; no search over sharing weights, similarity
thresholds, support cut-offs or knots; Test labels are never loaded.

If time runs short, the stop order is (1) Q2 solutions, (2) extra case plots,
(3) the supplementary rare-ablation blocks.

## 1. Frozen assets

| asset | identity |
|---|---|
| CHECK NORM design | `understandable_structural_knowledge_v0/data/lipo_design_cf_fitvocab_v1.npz`, sha256 `93295bfe…12707`: 411 COARSE + 1116 FULL + 2 size = 1529 columns |
| internal split | `internal_splits.npz` sha256 `6cf3d0e8…0c6`; D_fit 2659 / D_check 701; 3 frozen scaffold folds 886/886/887 |
| D_fit support facts | every FULL type has ≥3 D_fit scaffolds by construction, so per-fold COLD exposure is structurally tiny |
| model family | independent additive ridge on the same frozen inputs, no interactions, no neural model |
| historical references | TDSS ADD-CONT 0.8079 / 0.8609, ASKC ADD-4 0.8276 / 0.8668, ADD-16 0.9298 / 0.9303, ADD+JOINT 0.8634, MLP-CONT 0.7176 / 0.7504, GINE-CONT 0.6332 / 0.6874 (D_check / Valid RMSE). Selection protocols differ across rounds and are disclosed, never mixed into this round's selection. |

Phase 0 gates (must pass before any dependent analysis): NORM design identity against the
SKR design actually used by the checkpoints; exact integer-count recovery; label/row-ID
alignment; actual FULL/COARSE canonical key content; per-FULL COARSE parent recovered by
re-canonicalising a parsed FULL key; actual atom/bond field meanings; frozen fold
identity and scaffold disjointness; reproduction of every quoted historical metric; the
ASKC ADD-4 basis restricted to the COARSE+size slice matches the direct construction.

## 2. Phase A — real structure-to-structure semantics

Only FULL structure functions are shared. COARSE and the two size columns remain the
independent ASKC ADD-4 branch, identical in every arm, so a sharing benefit cannot be
confused with a new coarse feature.

**A1.** Parse all 1116 FULL canonical keys into vertices, undirected true edges, the 9 atom
attribute fields, the 3 bond attribute fields, the coarse parent, and the
attribute-erased topology key. The key construction is the existing exact canonicalisation
(reused unchanged). Invariance of the canonical key under vertex renumbering is checked
on every structure.

**A2.** `P_st = 1[parent(s) == parent(t)]` — coarse family sharing (PSD, unit diagonal).

**A3.** Fine local attribute similarity. For each FULL type, keep the vertex set, edge set
and *all coarse attributes* unchanged, and replace the non-coarse attribute slots of
exactly one vertex (or exactly one edge) by a dedicated MASK value (99, a value that no
legal field can take), leaving every other attribute untouched. Canonicalise the masked
attributed graph. The structure-level descriptor vector `z_s` counts each masked
canonical graph; `u_s = z_s/‖z_s‖`; `M_st = u_s·u_t`. A structure with no legal masked
descriptor (no non-coarse field group) gets the singleton unit descriptor. Atom-mask and
bond-mask descriptors are kept in separate namespaces so they cannot collide.

**A4.** `S_REAL = 0.5 P + 0.5 M` (fixed, no weight search). Report: FULL types per coarse
family, number of non-zero off-diagonal M relations, the similarity distribution, the
fraction of isolated FULL types, the P/M redundancy, and the fraction of structures with
a real sharable neighbour. If M is nearly P or nearly the identity, that limitation of the
fine-grained prior is stated explicitly. The similarity definition is never changed after
seeing results.

## 3. Phase B — common structural function space

`ŷ(G) = b + Σ_s f_s(x_s(G))`; for FULL type `s` in attribute-erased topology group `g`,
`f_s(x) = Σ_k β_sk φ_gk(x)`. All FULL types of one topology group use exactly the same
basis (linear + 4 hinges), so coefficients are numerically comparable across structures.

Knots: 25/50/75/90 percentiles of the **pooled positive NORM values** of the group's FULL
types on the current fold-training rows. `φ_k(x) = ReLU(x−t_k) − ReLU(−t_k)`, so
`φ_k(0)=0`. Duplicate knots and basis vectors that are identically zero on all group
training values are dropped. Each surviving basis function gets one **pooled support-RMS**
scale per (topology group, basis function), not one per structure.

Consequently a fold-training zero-support structure keeps a valid group basis; a whole
topology group without fold-training support is marked `NOT_TRANSFERABLE` and contributes
nothing (no coefficient is estimated from evaluation molecules). All structure functions
are exactly 0 at x = 0.

The COARSE+size branch reuses the ASKC ADD-4 per-column knots and per-column support-RMS
construction and is byte-identical across arms; no arm-specific branch weight is applied.

**Support.** For each FULL type on the current fold-training rows: molecule support `m_s`
and distinct-scaffold support `h_s`. The shrinkage axis is `d_s = h_s/(h_s+5)` (fixed 5,
no search); `d_s = 0` iff `h_s = 0`. Molecule support is retained for description only.

## 4. Phase C — arm matrix

All arms share inputs, common basis, COARSE/size branch, solver, folds and df grid; only the
prior over FULL coefficient sharing changes. `A = diag(1/√(1+d_s))`, `D = diag(d_s)`.

| arm | R |
|---|---|
| INDEPENDENT | `I` |
| SUPPORT | `diag(d_s)` |
| PARENT | `A (D + P) A` |
| REAL | `A (D + S_REAL) A` |
| RANDOM-0/1/2 | `A (D + Π S_REAL Πᵀ) A` |

`R_PARENT`/`R_REAL`/`R_RANDOM` have unit diagonal, so the individual prior variance is
identical across them; a zero-support structure can only receive information through the
shared part. `R_SUPPORT` and `R_INDEPENDENT` give a zero-support structure a zero
coefficient, hence exactly zero contribution.

**Random control.** Π permutes FULL identities inside cells defined by (same
attribute-erased topology group) × (same fold-training scaffold-support bin), with bins
`0 / 1 / 2–5 / 6–20 / 21+`, three fixed seeds 0/1/2. Inputs, graph structure, support and
basis do not move; only the correspondence between structure identity and shared semantics
is permuted. `d_s` stays attached to the real structure. Singleton cells stay fixed and are
counted. The three permutations are one family of controls, not training-seed replicates;
all three are reported and the random loss is the arithmetic mean of the three losses (not
an ensemble).

**Null-strength verification.** Report moved FULL types and fraction, changed non-zero
off-diagonal relations, off-diagonal Frobenius difference, retention of real nearest
neighbours, donor-connection changes for COLD/low-support types, and the molecule-kernel
difference between REAL and each RANDOM. If the control cannot break the real relations,
the label `SEMANTIC_NULL_WEAK` is used and no semantic conclusion is drawn; the cells are
never relaxed afterwards.

## 5. Phase D — kernel, solver, complexity selection

`K_FULL = Σ_k B_k R B_kᵀ` (block-diagonal in topology group), `K_total = K_COARSE_SIZE +
K_FULL`. `R = L Lᵀ`; `K_FULL = Σ_k (B_k L)(B_k L)ᵀ`. The explicit and factorised
constructions are verified numerically on a fixed small subsample.

Solver: fit-only kernel centering, unpenalised intercept, whole centred kernel normalised
by its training trace (no arm-specific branch trace adjustment), symmetric
eigendecomposition, ridge in the eigenbasis, `df(λ) = Σ_i σ_i/(σ_i+λ)`. Report actual df,
numerical rank, spectrum, condition number, solve residual, PSD check and the relative
trace of the FULL vs COARSE+size branch. Predictions use
`b + K_cross_raw α / trace` (exact because α has zero mean).

3 frozen folds. Inside each fold: size scaler, common knots, pooled basis scales, support,
`d_s` and random support bins come from fold-training rows only; vocabulary and the
semantic matrices may be defined on all of D_fit (label-free structural transductive
preprocessing, disclosed). df grid `{100, 300, 600, 1000}` (df 1500 is not repeated because
it was unstable in the predecessor). df selection is
`argmin mean_fold(MSE_val / Var_target_fold_train)`; ties → smaller df; a df above the
numerical rank is infeasible. D_check/Valid never select df. The final D_fit model uses
the selected df.

Primary target CONT; auxiliary Q2 with fold-train thresholds/representatives inside CV and
the frozen TDSS Q2 for the final model. No fine-residual model.

## 6. Phase E — direct transfer validation

**E1 coverage.** Per fold: COLD (`h=0`), RARE (`1..5`), SEEN (`>5`) FULL types actually
present in fold-val; molecules/scaffolds affected; per-molecule low-support occurrence
mass; for COLD types the presence of seen and strongly-seen semantic donors. Insufficient
cold exposure is reported as `COLD_TRANSFER_SUPPORT_LIMITED`, without manufacturing
exposure.

**E2 OOF transfer performance.** Primary at the pre-fixed `df = 600` (the predecessor ADD-4
CONT complexity coordinate), sensitivity at `df = 300`. Frozen molecule groups: ALL,
COLD, COLD-with-strong-donor, RARE-no-COLD, NEITHER, and the four RARE-mass bins. Report
molecule/scaffold counts and group errors. CV-selected OOF is descriptive only, since the
same folds chose df.

**E3 is the COLD contribution actually used?** With already-trained fold models, set only
the COLD FULL columns to 0 on the evaluation rows (`x_cold = 0`); keep all seen FULL
counts, original COARSE counts, size terms, coefficients, intercept, NORM denominator and
centering statistics; no refit. `Δ_cold(G) = ŷ_full(G) − ŷ_masked(G)`. Verify
INDEPENDENT/SUPPORT give exactly 0, that the summed per-structure contributions close with
the prediction, and that other structures' contributions are unchanged. For zero-support
columns the coefficients are recovered as `β = R Bᵀ α`; the centred-kernel constant is
never attributed to COLD structures. Because COLD exposure is structurally tiny
(1–2 types per fold), the **same fixed ablation is declared in advance as a supplementary
analysis over all RARE (1 ≤ h ≤ 5) columns**, to obtain statistical power; it is reported
separately and labelled supplementary.

**E4 predictive value of the contribution.**
`Gain = (y−ŷ_masked)² − (y−ŷ_full)²` on molecules carrying COLD types (and, in the
supplementary block, RARE types). Main contrast `Gain_REAL − mean(Gain_RANDOM)`; report
the contribution amplitude, gain mean/quantiles/positive fraction, positive and negative
gain mass, with/without donor groups, and per-fold directions and support. This is a model
feature ablation, not a chemically valid counterfactual; the real COARSE columns are kept,
so the test is the value of transfer *beyond* existing coarse information.

**E5 full-D_fit low-support generalisation.** With D_fit support, compute per D_check/Valid
molecule: RARE type fraction, RARE NORM-mass fraction, median FULL support, RARE mass with a
real donor. Report overall error, error by the frozen RARE-mass bins, and REAL−SUPPORT,
REAL−PARENT, REAL−mean(RANDOM) in each bin. Structures outside the frozen FULL vocabulary
are not claimed as transferred.

## 7. Phase F — metrics, contrasts, uncertainty

CONT in original logD: D_fit/D_check/Valid RMSE, MAE, MSE skill, Spearman, q50 AUC,
same-Q4 direction accuracy. Q2 auxiliary: native RMSE, native skill, fixed-threshold q50
AUC. Required contrasts: `SUPPORT−INDEPENDENT`, `PARENT−SUPPORT`, `REAL−SUPPORT`,
`REAL−PARENT`, `REAL−mean(RANDOM)`, `REAL−each RANDOM`, `REAL−historical ADD-4`,
`REAL−frozen neural ADD`.

Paired scaffold-cluster bootstrap, 1000 draws, seed 0, one shared draw for all arms, 95%
percentile intervals for D_check RMSE differences, MSE-skill differences and COLD gains.
OOF bootstrap intervals describe evaluation-sample uncertainty only; the three folds share
training rows, so they are not independent training replications. The three random
permutations are not a formal randomisation test; "not significant" is never read as
equivalence. Practical reference magnitude 0.02–0.03 logD RMSE, not a significance
threshold.

## 8. Phase G — structural cases

At most three real families, chosen by structure and support **before** any new model error
is inspected: (1) strongly supported donor + COLD recipient, (2) strongly supported donor +
RARE recipient, (3) many donors but clear fine-grained attribute differences; preferably
different topology groups. Each case shows the real attributed graph, the shared COARSE
parent, the actual atom/bond attribute differences, the real semantic similarity, donor and
recipient support, the INDEPENDENT/SUPPORT/PARENT/REAL/RANDOM structure functions over
observed NORM ranges (distinguishing donor-observed, recipient-observed and prior-only
regions), and the recipient's held-out contribution with and without it.

## 9. Labels and decision

`SEMANTIC_KNOWLEDGE_TRANSFER` (REAL beats SUPPORT and RANDOM with practical held-out value,
supported by the low-support diagnostics) · `COARSE_FAMILY_SHARING_ONLY` (PARENT helps, REAL
does not add) · `GENERIC_REGULARISATION_BENEFIT` (SUPPORT/RANDOM help, REAL adds nothing) ·
`LOCAL_TRANSFER_WITHOUT_GLOBAL_GAIN` (low-support contribution helps locally but overall
error does not improve) · `SEMANTIC_PRIOR_UNSUPPORTED` (the real prior has no predictive
value) · `TRANSFER_TEST_INCONCLUSIVE` (weak cold exposure, weak null, inactive sharing
path, instability, wide intervals or conflicting ranges) · `COLD_TRANSFER_SUPPORT_LIMITED`
· `SEMANTIC_NULL_WEAK`. Multiple labels may hold.

## 10. Deliverables

`PROTOCOL.md`, `configs/frozen.json`, `REPORT.md`, `NEXT_DIRECTION.md`,
`analysis/{verification,semantic_graph_statistics,semantic_null_verification,
support_transfer_coverage,main_metrics,cold_transfer_metrics,rare_support_metrics,
paired_contrasts,structural_cases,provenance}.*`, `analysis/cv_curves.csv`,
frozen folds, canonical-key identity mapping, FULL semantic descriptors, the semantic
matrices (or their exact reconstruction), per-fold support, random permutations, common
basis and scales, actual λ/df, dual coefficients, OOF/full predictions, COLD/RARE masked
predictions, at most three figures, resource accounting, a reproducer entry point and a git
commit.

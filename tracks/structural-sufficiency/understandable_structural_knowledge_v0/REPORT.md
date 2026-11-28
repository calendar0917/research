# Understandable Structural Knowledge v0 — report

Round `understandable-structural-knowledge-v0`, seed 0, one round of 8 h (of which ~2 h were
spent on remote execution; see `analysis/compute.json`). Everything below is reproducible from
the committed code and the frozen assets; every number is traceable to a file in `analysis/`.
The pre-registered design, including all deviations, is in `PROTOCOL.md`.

**One-sentence answer.** Single-structure functions are *readable* and mostly *stable*, but only
a handful are identified: inside a parent family the attribution is a convention (the family total
is invariant, the single contribution is not), the real attachment environment adds nothing beyond
matched marginals at this support, and the additive model is the weakest arm precisely on local
structural edits (0.62 vs 0.92 direction accuracy for XGB-ALL) while being *better* than the
count-only reference on global ranking — so structural knowledge here is real but coarse-grained,
and claims should be made at the level of families and global summaries, not single columns.

---

## 1. What was verified before any modelling (Phase 0)

35 gates passed (`analysis/verification.json`), including: bundle identity against the raw OGB
labels, registry shapes (754/3652) and column identity, the FULL→COARSE parent map resolving
3652/3652, the structure value being exactly `count/sqrt(n_atoms)` (max deviation 6.9e-06), an
exact sparse reconstruction of the historical ADD-NN predictions (needed the historical size
standardisation μ=[3.1924, 3.2521], σ=[0.3747, 0.3948] and a `j+2` column offset), and a
reproduction of every frozen arm's metrics (ADD-NN 0.8191/0.7992, MLP 0.8189/0.7844, XGB-ALL
0.8153/0.8174, LCRC-A 0.8365/0.7524, …). The historical `metrics.csv` errata is confirmed
(6/12 linear rows repeat the selected config); `analysis/errata.json` records it and the
authoritative source; no rerun.

The Lipo scaffold split is the official one; 9 Train∩Valid and 3 Train∩Test shared scaffolds are
reported, not repaired.

## 2. Structure functions (Phase 1A)

4406 HIV columns (754 COARSE + 3652 FULL) and 1209/1116 Lipo columns were fitted with the frozen
additive recipe on D_fit and on three scaffold folds.

| shape class | HIV | Lipo |
|---|---|---|
| monotone decreasing | 3285 | 715 |
| monotone increasing | 686 | 686 |
| saturating | 325 | 217 |
| near-linear | 101 | 13 |
| non-monotone | 8 | 1 |
| weak change | 1 | 0 |

Most functions are monotone, which is why the representation is readable at all. Stability over
the three folds is good in the centre and bad in the tail:

| read-out | HIV | Lipo |
|---|---|---|
| shape distance median / p90 | 0.095 / 0.797 | 0.326 / – |
| direction agreement (mean) | 0.822 | 0.736 |
| folds fully agreeing | 0.733 | – |
| amplitude CV (median) | 0.477 | – |
| contribution correlation (median) | 0.991 | 0.708 |
| family: single-structure corr vs family-aggregate corr | 0.719 vs 0.697 | 0.506 vs 0.498 |

The last row matters: aggregating a family does **not** make the knowledge more stable than
reading one member, so the aggregation argument has to come from identifiability, not from noise.

Only two HIV structures survive the full strength + direction + amplitude filter:
column 2811 (FULL size-4, doc 564, amplitude 0.956, direction agreement 1.00) and column 2230
(FULL size-3, doc 126, amplitude 0.829, 1.00). Historical anchors map into the current index as
FULL1773→2526, FULL1783→2536, COARSE175→175, FULL820→1573, COARSE419→419, FULL2078→2831; the
C–S family (COARSE 419) is reported but does not motivate any mechanism, as pre-registered.

## 3. What cannot be identified (Phase 1B)

* 36 exact duplicate column groups (72 columns), 680 presence-correlated pairs at |r| ≥ 0.95,
  11.4% of active columns touched by redundancy.
* 589 parent families: the parent–children residual correlation is ≈ 0 for 98.7% of them, and
  85.4% have uncovered parent mass (a FULL cell no child explains).
* Cancellation is normal: 97.3% of molecules carry both positive and negative structure
  contributions, and the mean |net|/gross ratio is 0.846.
* Size interaction: the structure sum correlates −0.432 with `n_atoms`, so part of any "structure
  effect" is a size effect seen through the `1/sqrt(N)` normalisation.
* **Read-only counterfactual** (`a_p -= δ`, `a_s += δ`, `Δz = −δ·r_p`): closure error 3.8e-06;
  the family total changes by ≤ 7.4e-09 while the single COARSE contribution moves by a median of
  **0.418**, and the prediction does not move at all (`dz_abs_p95 ≈ 1e-06`). Inside a family, the
  split between parent and child is therefore not an identified quantity — the *family function*
  is, and only when it is read as a total.
* Similar-structure sharing exists but is weak: same-parent siblings share more than matched
  random pairs, less than duplicates, and the margin shrinks for same-atom-multiset-different-
  topology pairs. The fold-noise baseline is stored next to it so the margin is not over-read.

## 4. Local structural change (Phase 2)

Single-cut, label-blind MMP: 21622 HIV pairs (14660 in Fit, 4376 in D_check, 6064
molecule-disjoint), 3337 Lipo pairs. Direction accuracy on the molecule-disjoint Train pool
(252 discordant pairs, 239 core clusters; scaffold-cluster CI in brackets):

| model | HIV direction acc. | Lipo (D_check) |
|---|---|---|
| ADD-NN / L-ADD | **0.623** [0.560, 0.684] | 0.918 (diff-MAE 0.455) |
| ADD-TREE | 0.607 | – |
| MLP / L-JOINT | 0.714 | **1.000** (diff-MAE 0.087) |
| XGB-ALL / L-XGB | **0.916** [0.884, 0.950] | 0.942 (diff-MAE 0.405) |
| LCRC-A / L-GINE | 0.884 | 0.994 (diff-MAE 0.204) |
| COUNT-ALL (size/count only) | 0.793 [0.740, 0.842] | – |
| LINEAR | 0.722 | – |
| H-GINE | 0.722 | – |

Three facts to keep:

1. **The additive model is the weakest arm on local change, and it is worse than the count-only
   reference.** Structures do not add directional information beyond counts for a one-cut edit;
   they do help global ranking (ADD-NN 0.819 Valid AUC vs COUNT-ALL 0.746). The gap ADD-NN →
   XGB-ALL is 29 pp, far outside any bootstrap band.
2. **This is not a data-quantity artefact**: the three 7-epoch fold models, trained on 2/3 of
   D_fit, land at 0.619/0.626/0.630 — the same place as the full model.
3. **Out-of-fold, the failure is concentrated in specific families.** A pair is scored only when
   one fold model held out *both* endpoints (12365 of 21622 pairs): 620 discordant pairs, family
   error rates up to 0.77 for aromatic C–C/C–N families (columns 479, 163, 463, 424, 18, 138 with
   17–31 pairs each). These are the families that recur in the case file.

Exact decomposition of the additive Δz closes at 1.1e-16. Per pair, 31.8 structures change count
(median |Δ| 0.353) and 89.1 change only through the `1/sqrt(N)` normalisation (median |Δ| 0.109),
plus the size terms (0.093). So a large part of any "structure changes contribution" statement is
a normalisation effect, not a count effect — the decomposition is what makes that separable.

Transformation-level knowledge barely exists at this support: on Lipo only 4 of 1797 Fit
transformations meet the floor (≥20 pairs, ≥5 cores, ≥10 independent molecules), e.g.
`[1*]Cl>>[1*]F` (37 pairs, dy_mean 0.128). No transformation-level claim is made beyond those
four.

## 5. Real attachment environments vs matched marginals (Phase 2B)

12 COARSE families (parents of the key structures, the cancelling families, the families that
recur in out-of-fold pair failures) were expanded into attachment events `(structure, role,
external environment)`; a real-event matrix `R` and a matched-marginal matrix `Q` share one column
dictionary, and a ridge probe (`L2 = 0.01`) was fitted on the frozen additive offset.

| | HIV | Lipo |
|---|---|---|
| event vocabulary (support ≥ 20 molecules) | 241 | 105 |
| uncovered event mass | 0.28% | 1.47% |
| molecules with `R ≠ Q` | 52.5% | 55.9% |
| corr(|R|, |Q|) | 0.999 | 0.999 |
| probe ΔBCE (Fit / D_check), R | −4.59% / **+0.97%** | – |
| probe ΔBCE (Fit / D_check), Q | −4.10% / **+2.44%** | – |
| probe ΔRMSE (Fit / D_check), R / Q | – | −4.98% / +4.09% vs −5.29% / +2.45% |

The real environment beats the matched marginal by 1.47% relative BCE on D_check — below the
pre-registered 2% bar — and both corrections *raise* D_check loss, i.e. the probe's extra freedom
does not generalise. Lipo is the same story with the sign reversed for R. **Gate closed in both
datasets**; no `B-REAL vs B-MARGINAL` arm was trained. `CONTEXT_CONTROL_WEAK`, not
`CONTEXT_CONTROL_DEGENERATE`: the controls were demonstrably different (52–56% of molecules), they
just did not carry usable signal at this support.

## 6. Interventions (Phase 3A)

The pre-registered gate for the pair intervention was met on HIV: 146 discordant D_check pairs
over 63 cores, additive direction accuracy 0.623 ≤ 0.85. Three short arms (identical 30-epoch
schedule, batch 128, `L = L_point + 0.25·L_pair`, 64 pairs/step, discordant Fit MMP pairs):

| arm | pair term | best epoch | Valid AUC | Test AUC | D_check pair acc. (molecule-disjoint) |
|---|---|---|---|---|---|
| A-POINT | none | 30 | 0.8247 | 0.7491 | 0.581 |
| A-REAL | real MMP partner | 24 | 0.7973 | 0.6976 | 0.516 |
| A-NULL | random opposite-label partner | 28 | 0.8105 | 0.7524 | 0.613 |

The null arm keeps the pair-term weight, the batch composition and the target distribution and
removes only the structural alignment, so a difference between REAL and NULL is attributable to
the alignment and not to "more gradient signal". The paired cluster bootstrap for the pair-accuracy
difference and the AUC contrasts is in `analysis/contrasts_hiv.json`; the decision rule was frozen
at 3 pp for direction and 0.01 for AUC. The pair-accuracy contrast is null (A-REAL 0.516 vs A-NULL 0.613, paired bootstrap CI [−0.29, +0.10] on 31 pairs), and the real-pair arm is the *worst* of the three on the point task: Valid 0.7973 vs 0.8247 (A-POINT) and 0.8105 (A-NULL), Test 0.6976 vs 0.7491 and 0.7524. The paired molecule bootstrap puts the A-REAL test deficit against A-NULL at −0.055 [−0.102, −0.013], i.e. outside zero at the 95% level, so with one seed the honest statement is: real-pair supervision did not buy local accuracy and cost global accuracy. Recorded as a negative intervention, not as a mechanism failure — the schedule is short and only 780 discordant Fit pairs exist, so the arm may simply have been under-trained or mis-weighted.

## 7. What the round establishes (and what it does not)

**Established (high confidence).**

1. The representation is readable: 90% of HIV columns are monotone, the median fold-to-fold
   contribution correlation is 0.99, and the exact decomposition closes at machine precision.
2. Single-column attribution inside a parent family is not identified; the family total is. This
   is an algebraic fact about the frozen parameters, not a modelling opinion.
3. The additive structural model is a *global-ranking* model: better than counts on AUC, worse than
   counts on local one-cut edits, far worse than trees/GNNs there (29 pp).
4. Real attachment environments add no detectable signal beyond matched marginals at this
   vocabulary size (≤1.5% relative, gate closed).

**Not established (do not claim).**

* That any particular structure is causal for activity. The strongest cases are *stable and
  strong*, not causal.
* That the pair intervention helps or hurts global performance: the arms are short and the
  pair-accuracy contrast on 31 molecule-disjoint D_check pairs is wide.
* Anything about Lipo's chemical space beyond the official split's overlap caveat; Lipo is an
  auxiliary regression check, not a second biology.

## 8. Case file and ledger

13 HIV and 8 Lipo frozen cases are written up in `analysis/knowledge_cases.md`, each with the
exact additive decomposition (`size + count-change + norm-only`) and the sign calls of seven
models. The 12 protocol questions, their route labels, evidence and falsifiers are in
`analysis/knowledge_ledger.json`. The single next step is in `NEXT_DIRECTION.md`.

## 9. Delivery and budget

Code: `code/` (20 modules, all runs reproducible from `configs/frozen.json`). Artefacts:
`analysis/` (metrics, pairwise contrasts, contexts, identifiability, cases, ledger, verification,
provenance, compute) and `analysis/figures/` (structure functions, pair direction, intervention,
matched marginal). Checkpoints and predictions are under `runs/` (git-ignored by policy; hashes in
`analysis/provenance.json`).

Compute: **1.63 A100·h** (target ≤ 14, hard 16), wall clock **2.0 h** (hard 8), no long
training launched after T0+6h30m. Test numbers are `EXPOSED_DEVELOPMENT_TEST` throughout; no Test
number selected a model, a family, or a case.

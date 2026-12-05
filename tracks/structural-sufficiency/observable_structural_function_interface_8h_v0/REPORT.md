# REPORT — observable structural function interface

Round `observable_structural_function_interface_8h_v0`, base commit `658f2ad1`,
executed at commits `525dda99` (branch A re-run) and `2a636865`/`525dda99`
(oracle + analysis). One seed (0), no official Test access, no teacher, no SSL,
no hyper-parameter search.

Deliverable chain: **real structure → observable task function → learnable
function interface → reusable structural computation → predictive and
generalisation value.** Where the chain holds and where it breaks is below.

---

## Front page: the sixteen questions

### Group 1 — real structure vs statistics

**1. Does keeping the source-position binding improve prediction inside the same
structural object?** Yes, in both tested datasets, and by a large margin. With
identical cut representation, parameter shapes, initialisation, batch order and
optimiser, `CUT-DENSE-BIND` beats `CUT-DENSE-MEAN` by **0.2437 RMSE** on MolLipo
(0.7167 vs 0.9604) and **0.2236 MAE** on ZINC (0.2145 vs 0.4381). Thresholds were
0.020 and 0.003. The final and last20 directions agree. The MEAN control really
removed source binding: 78.6 % (MolLipo) / 85.5 % (ZINC) of directed edges had
their source state replaced by a shell mean after training, far above the 30 %
`WEAK_BINDING_INTERVENTION` floor, and the intervention is measured on the
trained model, not just assumed.

**2. Does the direction hold across MolLipo and ZINC?** Yes, both are strongly
positive with the same sign and roughly the same relative size
(gain / MEAN error = 0.254 and 0.510), on two different tasks, two different
property contracts (charges/H counts vs raw ZINC types), two dataset sizes and
two optimiser recipes. An independent first pass of the same ZINC recipe (the
dropout fix cannot affect ZINC, whose dropout is 0) gives a gain of 0.2216
rather than 0.2236, a 0.9 % run-to-run difference.

**3. Does CUT-DENSE keep complete-graph performance?** No. The single-cut carrier
is clearly worse than the whole-graph model: MolLipo 0.7167 vs FULL 0.5835
(1.228×) and ZINC 0.2145 vs FULL 0.1871 (1.146×). Both fail the frozen carrier
gate (≤0.600 / ≤0.090 and ≤1.12× FULL). The independent ZINC pass gives
1.191×, so the carrier verdict does not depend on the run.

**4. Is the shortfall lost input, insufficient computation, or unidentifiable?**
The evidence points to the **representation/function class, not lost
information**, but it does not fully separate the two. Information is not lost:
98.4 % of MolLipo and 83.5 % of ZINC molecules have a legal cut, all cuts pass an
independent `Assemble(C,S,attachment)` reassembly check, and the two fragments
carry the same real atoms, bonds and attributes as the whole graph. The gap
therefore lives in *how* the cut is computed on — one fixed cut instead of the
whole graph, two independent encodings and a concatenated readout, which is a
strictly smaller function class at the same width. The training gap points the
same way. DENSE-BIND's Fit loss is
0.2130 (scaled MSE, MolLipo) and 0.0286 (L1, ZINC) against FULL's 0.1514 and
0.0568: on MolLipo the cut arm is *less* well fitted and much worse evaluated, on
ZINC it is *better* fitted and still worse evaluated. Neither pattern is an
optimisation failure (in one case the cut arm has less Fit capacity, in the other
the extra Fit fit does not transfer), so the shortfall is in the two-fragment
readout's function class at a fixed cut, not in lost information. This round
cannot say whether a richer cut computation or several cuts would recover it.

### Group 2 — does the function exist

**5. Can real observable reference responses express another structure's
environmental role?** Weakly and not reliably. On Monitor the linear function
space beats the better direct conditional lookup (PAIR_Q) by only 2.54 %
relative / 0.0065 eV absolute — far below the frozen 10 % / 0.020 eV gate. It
does beat the NULL control (0.2503 vs 0.2916 macro, 0.1897 vs 0.2276
context-equal), so *some* real context correspondence exists, and its direction
accuracy is 0.807 vs 0.708 for PAIR_Q. It transfers as a small effect, not as a
usable functional description.

**6. Is the linear space enough? Is the specified second-order space valuable?**
Linear is the better of the two, but neither passes. Quadratic is clearly *worse*
(0.2914 macro vs 0.2503 linear, vs 0.2568 control); it does not help, and its
extra freedom costs more than it buys at this panel size (39 supported
structures, 462 Monitor cells). No third space was tried, as required.

**7. Does the oracle beat the direct conditional lookup?** By 2.54 % relative on
Monitor, not by the required 10 %. On the pre-registered Check evaluation the
sign even reverses (LINEAR 0.2599 vs PAIR_Q 0.2489 macro). Per structure, LINEAR
wins on 22/39 Monitor structures (and on 27/39 if the weaker PAIR control is
used) but only 15/39 Check structures; the median per-structure relative gain is
+2.1 % on Monitor and −2.0 % on Check while the *mean* per-structure relative
gain is −3.0 % / −8.6 %, i.e. the macro improvement comes from a majority of
structures that improve modestly against a minority that get much worse. That
dispersion, together with the Check sign reversal, makes this a "no better than
conditional lookup" result rather than an established functional law.

**8. How much structure and how many contexts does the regularity cover?** The
panel has 1,191 contexts (Fit 819 / Monitor 177 / Check 195) and 7,164 real
molecules over 61 non-reference structure types; 45 types have ≥20 Fit contexts
and the oracle fits 39 of them. Coverage is therefore reasonable in Fit, but the
supported-Structure Check subset has only 531 cells, and the *strict* natural
generalisation subset is empty (see §3.4): every non-reference S in Monitor/Check
is also present in Fit. So the answer "how far does it generalise" is: across
contexts, yes; across unseen structures, this panel cannot answer.

### Group 3 — can the function be learned

**9. Can the model predict reference responses from real graphs?** Not tested.
The oracle screen is the mandatory gate, and it did not pass; branch B3 (the
six-arm ANCHOR/FREE/DENSE/FULL neural interface) was therefore not executed, as
the protocol requires. No neural function-learning claim is made either way.

**10. What does ANCHOR gain or cost relative to FREE?** Untested for the same
reason. The mechanism (exact reference pinning `f(C,A0)=b(C)`,
`f(C,Aj)−f(C,A0)=q_j(C)`, identical parameter tensors) was implemented and
verified in FP64 to ≤1e-9 (including the quadratic high-order-zero condition and
gradient flow through both heads), and a full six-arm runner plus the synthetic
positive/negative response-matrix check exists. The round did not spend GPU time
on a branch that the frozen rule had already excluded.

**11. Is there a meaningful interaction between real binding and the function
constraint?** Untested; branch B3 not entered. What *was* measured in branch A is
that real binding carries most of the predictive structure of the cut carrier
(0.2437/0.2236 above the MEAN control), so a future round has a working binding
mechanism to combine with a function constraint.

**12. Can cross-context stable structural function commonality be identified?**
No. `analysis/functional_reuse.json` records `NOT_EXECUTED` with the reason: reuse
requires learned per-structure coefficients, and there are none. The structural
support a future round would need is recorded there (39 supported PCQM
non-reference types, 819 Fit / 195 Check contexts, 3,306 MolLipo and 9,190 ZINC
cut molecules, 20/10 common-context floors).

### Group 4 — predictive and generalisation value

**13. Is ordinary prediction competitive?** The FULL arms are competitive with
historical coordinates for this architecture family (MolLipo D0 Dev best RMSE
0.5835 vs the historical GINE D0 0.5266 and R2-SENTENCE 0.5506, so FULL is
slightly worse than those absolute coordinates but is reported as a *coordinate*,
not as a matched ablation). The single-cut carrier is not competitive
(0.7167 / 0.2145). No claim of state of the art.

**14. Any improvement on real structural replacement, new contexts, natural
unseen combinations?** Real MolLipo Dev–Dev replacements: total delta MAE 0.5436
(BIND) / 0.6515 (MEAN) / 0.4389 (FULL); component-equal delta MAE 0.5387 / 0.7202
/ 0.3939. BIND is better than MEAN on 37/60 edit components (paired component
difference +0.1815, CI [0.0865, 0.2864], CI excludes 0), and FULL is better still
(−0.1447 vs BIND, CI [−0.2194, −0.0669]). So yes: real binding improves the
prediction of real structural change, but the whole-graph model improves it more.
Direction accuracy 0.761 (BIND) / 0.708 (MEAN) / 0.831 (FULL); amplitude ratios
0.486 / 0.290 / 0.583 (all under-predict real change magnitude). The strict
"single frozen cut equals the catalogue cut" subset has only **4** pairs (of the
274 recovered Dev–Dev pairs, 2.1 %), far below the 30-pair bar in §13.5, so no
function-interface interpretation is drawn from it — only the descriptive number
is reported. Natural unseen `(S,q_id)` combinations have 134 cells / 78 contexts
in the panel but no model was trained on the interface, so they are not evaluated.

**15. Is the failure in predicting the function, composing it, or in the carrier?**
All the evidence points at **the observable response space / carrier**, in this
order:
* the carrier is measurably not competitive (1.15–1.23× FULL) — a *measurement
  vehicle* failure;
* on top of that the oracle, which is given the **true** reference responses,
  still cannot beat a two-label conditional lookup by more than 2.5 % — a
  *response-space* failure that is independent of any neural model;
* the CHECK screen reproduces this, and even reverses the sign, so it is not a
  Monitor fluctuation.
Function *composition* and function *learning* failures were never reached, so
they cannot be blamed.

**16. Does any evidence show explainability and generalisation coming from the
same mechanism?** No. The only mechanism that shows a real, cross-dataset,
single-seed signal is positional source binding, and it improves *prediction*,
not any functional explanation. The observable-function route shows a weak
directional signal (beats NULL, better direction accuracy) that does not
translate into the required predictive gain over conditional lookup. The two
results do not support the claim that readability and generalisation share one
mechanism.

---

## 1. Route labels (with the evidence chain)

| Label | Evidence |
|---|---|
`STRUCTURE_BINDING_SUPPORTED` | MolLipo +0.2437 RMSE, ZINC +0.2236 MAE for BIND over MEAN, identical representation/initialisation/recipe, consistent final+last20, 78.6 %/85.5 % non-trivial source mixing measured on the trained models, CI of the component-equal difference excludes 0 on real edits.
`CUT_CARRIER_NOT_COMPETITIVE` | 0.7167 vs FULL 0.5835 (1.228×) and 0.2145 vs FULL 0.1871 (1.146×); both carrier gates fail; train loss does not explain it.
`OBSERVABLE_RESPONSE_SPACE_UNSUPPORTED` | Oracle LINEAR +2.54 % relative / +0.0065 eV vs PAIR_Q on Monitor (gate 10 % / 0.020 eV); QUADRATIC worse than both; Check reverses (LINEAR 0.2599 vs PAIR_Q 0.2489). Beats NULL, so this is a *practical* not an *absolute* negative.
`DATA_SUPPORT_LIMITED` | K=3 panel gate failed (Fit 166 < 512), K=2 fallback used; the natural Fit-unseen structure subset is empty; strict unique-cut edit subset is 4 pairs.
`NOT_EXECUTED`: branch B3 six-arm interface, branch C on both datasets — skipped by the frozen promotion rule, not by budget.

Not claimed: `FUNCTION_INTERFACE_FEASIBLE`, `FUNCTIONAL_GENERALIZATION_SIGNAL`,
`FUNCTION_REUSE_EVIDENCE`, `COMPETITIVE_WITH_OBSERVABLE_INTERFACE`,
`OBSERVABLE_RESPONSE_SPACE_SUPPORTED`, `FUNCTION_LEARNING_BOTTLENECK`,
`FUNCTION_COMPOSITION_BOTTLENECK`, `FUNCTION_INTERFACE_WITHOUT_GENERALIZATION_GAIN`,
`STRUCTURE_BINDING_UNRESOLVED`, `RESOURCE_BLOCKED` (all gates passed).

## 2. Branch A: real structure preservation (Q1)

| Dataset | Arm | best eval | final | last20 | params | steps |
|---|---|---|---|---|---|---|
| MolLipo (Dev 504, RMSE) | FULL | **0.5835** | 0.5960 | 0.6001 | 226,657 | 10,800 |
| | CUT-DENSE-BIND | 0.7167 | 0.7508 | 0.7493 | 235,970 | 10,800 |
| | CUT-DENSE-MEAN | 0.9604 | 1.0401 | 1.0400 | 235,970 | 10,800 |
| ZINC (Valid 1k, MAE) | FULL | **0.1871** | 0.1957 | 0.1958 | 226,657 | 47,400 |
| | CUT-DENSE-BIND | 0.2145 | 0.2182 | 0.2182 | 235,970 | 47,400 |
| | CUT-DENSE-MEAN | 0.4381 | 0.5127 | 0.5127 | 235,970 | 47,400 |

Cut coverage 98.39 % MolLipo (3,306 / 3,360; 54 molecules use the shared
fallback) and 83.55 % ZINC (9,190 / 11,000). Every cut was verified to reassemble
into the original molecule; zero reassembly failures. Parameter difference FULL vs
CUT-DENSE is 226,657 vs 235,970 (+4.1 %): the concatenated readout is slightly
larger, so the BIND advantage is not a capacity artefact — the comparison that
matters (BIND vs MEAN) has *identical* tensors.

`analysis/main_metrics.csv` carries all numbers; `results/branchA/*/metrics.json`
carry curves, parameter layouts, mixing statistics and data-cache hashes;
`analysis/checkpoint_replay.json` reloads every best checkpoint and reproduces its
frozen predictions to ≤3.9e-6 (tolerance 1e-5); `analysis/checks.json` also
records that all six arms have matched Fit sample counts, epoch counts, steps per
epoch and total optimiser steps per dataset.

Run-to-run spread is reported in §5b: the two ZINC passes are not bitwise
identical and differ by 0.9 % on the binding gain and 1.3 %–5.4 % per arm.

## 3. Branch B: observable function (Q2, Q3)

### 3.1 Panel and support

`analysis/panel_freeze.json` and `data/panel_manifest.csv` were written before any
label read (manifest SHA-256 pinned inside the freeze file and re-verified at
attach time). K=3 failed the support gate and the single permitted fallback chose
three references (`*C`, `*CC`, `*C(C)C`) with the same structural rule; K was then
fixed at 2. 1,191 contexts / 7,164 molecules, identity-disjoint across all three
splits, every `row_id` inside the Train-1M allowlist, zero missing fragment keys,
zero non-finite labels. 39 non-reference structures have ≥20 Fit contexts and are
oracle-supported; 61 non-reference types appear in total.

### 3.2 Oracle screen (Fit fit → Monitor decision)

Macro delta MAE over the 39 supported structures, 462 Monitor cells:

| Arm | macro | 95 % CI | context-equal | corr | direction |
|---|---|---|---|---|---|
| ZERO | 0.3279 | [0.240, 0.441] | 0.2169 | — | — |
| PAIR | 0.2620 | [0.212, 0.315] | 0.1986 | 0.448 | 0.695 |
| PAIR_Q | 0.2568 | [0.208, 0.307] | 0.1960 | 0.447 | 0.708 |
| ORACLE_LINEAR | **0.2503** | [0.202, 0.303] | **0.1897** | 0.524 | 0.807 |
| ORACLE_QUAD | 0.2914 | [0.236, 0.349] | 0.2064 | 0.397 | 0.781 |
| ORACLE_NULL | 0.2916 | [0.242, 0.342] | 0.2276 | 0.283 | 0.648 |

The NULL control replaced 98.7 % of contexts (1,176 / 1,191; 91 within-group
cycles), so it is not a low-power control. The real reference responses are not
degenerate: q covariance eigenvalues 0.0458 / 0.0175 with standard deviations
0.173 / 0.183 eV.

LINEAR improves on PAIR_Q by 2.54 % relative and 0.0065 eV absolute with a
consistent context-equal direction and a clear margin over NULL — so the real
reference responses carry genuine, transferable environmental information — but
the effect is an order of magnitude below the frozen usability bar. QUADRATIC
degrades it.

### 3.3 Frozen Check evaluation

After all neural predictions were frozen (there were none) the Check split was
scored once: PAIR_Q 0.2489, PAIR 0.2546, LINEAR 0.2599, QUAD 0.2746, NULL 0.2986
macro on 531 cells. The SIGN of the LINEAR-vs-PAIR_Q comparison reverses with
respect to Monitor, which is itself the strongest single piece of evidence that
the 2.5 % Monitor edge is not a usable functional law.

### 3.4 What the panel cannot answer

No non-reference structure appears in Monitor/Check that is absent from Fit, so
the pre-registered "natural unseen S" subset has 0 cells. The natural unseen
`(S, q_id)` combination subset has 134 cells / 78 contexts — enough for a
descriptive note but not for a strict compositional-generalisation claim.

## 4. Error localisation and why B3/C were not run

`analysis/error_localization.json` records the oracle-only part of the four-way
diagnostic: because the oracle substitutes the *true* reference responses
(PAIR_Q → LINEAR is the only remaining step), the residual error is attributable
to structural-coefficient/function-space error, not to environment-response
prediction error. The frozen-model variants (normal prediction / true q / true b
and q / per-S oracle) require the six-arm interface and are recorded as
`NOT_EXECUTED` with that reason. If a future round is to re-open this line, the
needed lever is the response space and the carrier, not more seeds.

`analysis/functional_reuse.json`, `analysis/cases.json` and
`figures/figures.json` record the two missing figures (error localisation,
function-reuse cases) as `NOT_APPLICABLE` with reasons rather than fabricating
them.

## 5. Budget and resources

Six reported formal units, 1.2144 A100·h (soft budget 14, hard 16, single seed).
Including the invalidated first pass (which also produced the run-to-run spread)
the round used 2.44 A100·h in total — still far inside budget and still only six
formal units of the 16-unit maximum queue. `analysis/timing_preflight.json` holds the
two-epoch probes; `analysis/final_queue.json` the frozen six-unit plan and the
explicit skip list; `analysis/resource_ledger.json` the ledger. No unit was
started that could not finish, and no new training was started after the six
units completed.

## 5b. Run-to-run spread (single seed, and a measured second pass)

Two passes of the same six-arm queue exist. The MolLipo pass was invalidated by
the dropout bug. The ZINC pass is usable as a spread estimate because ZINC uses
dropout 0 and the fix cannot change its arithmetic:

| ZINC arm | pass 1 best MAE | pass 2 best MAE | rel. difference |
|---|---|---|---|
| FULL | 0.17699 | 0.18711 | 5.41 % |
| CUT-DENSE-BIND | 0.21083 | 0.21449 | 1.70 % |
| CUT-DENSE-MEAN | 0.43246 | 0.43807 | 1.28 % |

The traces agree to ~1e-8 for six epochs and diverge from ~epoch 7–10, i.e. this
is GPU/runtime non-determinism of the same recipe, not a code difference. The
BIND-minus-MEAN gain is 0.2216 vs 0.2236 (0.9 %) and the carrier ratio is 1.191×
vs 1.146×. Both passes support the same two branch-A verdicts, and both are far
from the frozen thresholds — but the 5.4 % spread on the FULL arm is larger than
the 1.12 tolerance of the carrier gate, so the "carrier not competitive" verdict
rests on a margin much bigger than the spread, not on a marginal comparison.
Recorded in `analysis/verdict.json` (`run_to_run_spread`) and
`analysis/deviations.json`.

## 6. What this round does not claim

Even the positive binding result only supports: in the tested tasks, splits and
single seed, positional source binding inside a fixed cut is a real predictive
mechanism. It is not chemical causality, not a unique decomposition, not a claim
that the chosen cut is the right data-driven partition, not resolution of
implicit propagation, and not state of the art. The negative function result
refutes only the *current* reference structures and the two specified function
spaces as a practical interface — not all structural function learning.

## 7. Files

```
PROTOCOL.md   design as executed
REPORT.md     this file
ERRATA.md     E1..E6 (dirty remote checkout, workstation caches, reasm_graph,
              K=2 fallback, cell multiplicity, dropout-at-eval fix + re-run)
configs/      frozen config (osfi.json)
code/         osfi_{common,cut,graph,data,panel,model,train,oracle,checks,analysis}.py
              run_prep, run_bootstrap, run_checks, run_oracle, run_arm,
              run_analysis, run_identity
tests/        11 CPU tests (bridges, canonical keys, invariance, MEAN, layouts,
              anchor algebra FP64, synthetic oracle, ridge)
analysis/     protocol_freeze, historical_nonduplication, data_identity,
              panel_freeze, support_audit, checks, timing_preflight, final_queue,
              oracle_metrics, main_metrics.csv, response_metrics,
              functional_reuse, error_localization, cases, resource_ledger,
              checkpoint_replay, deviations, verdict
figures/      fig1 branch A controls, fig2 oracle screen, fig3 MolLipo edits,
              fig4 ZINC support strata (+ figures.json listing the two figures
              that were not produced and why)
results/      branchA/{mollipo,zinc}/{FULL,CUT-DENSE-BIND,CUT-DENSE-MEAN}/ (best.pt,
              final.pt, metrics.json, predictions.npz, train.log) + the preserved
              first pass under branchA_pass1_dropout_bug/
```

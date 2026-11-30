# SPKF-Scout-v0 — LONG_RUN_HANDOFF

Round `structure_preserving_knowledge_factorisation_scout_v0` · base commit `a7afb45b`
· seed 0 · Lipo 3780 allowed rows · wall 24 min · GPU 0.025 h (cap 2 h).

---

## 1. Recommended long-run mainlines (max 2)

### Mainline 1 — Core-preserving structural incremental learning (performance route)

**Claim to test.** Adding a full-inventory structural residual basis *on top of* a strong,
fixed core predictor gives real out-of-sample gain, and the gain is not an artefact of
ensembling or of a mis-matched calibration.

**Evidence from this round (qualified, not confirmed).**
`CAL+TAIL` / `CAL+JOINT` beat `CAL+CORE` by +0.0160 / +0.0212 check RMSE for the fold-ensemble
base and +0.0248 / +0.0270–0.0284 for the full-model base; the 1,000-draw paired scaffold
bootstrap CI is above zero for the JOINT contrasts on both splits and both bases
(`analysis/paired_contrasts.json`). The CORE kernel actively hurts the full-model base
(0.6870 → 0.7112 check, 0.7218 → 0.7808 valid), so the TAIL block is doing something the CORE
block is not.

**The single most important unresolved problem.** The calibration and the corrector were fitted
on *single-fold-model* OOF residuals while the strongest base (`p_ensemble`) has visibly lower
variance, so `CAL` degrades the ensemble (0.6683 → 0.6803) and no corrected arm beats the plain
ensemble on Valid. Any follow-up must fix the base predictor's residual distribution (per-model
cross-fitting) and evaluate against the *uncalibrated* strongest base, not only against CAL+CORE.
Also required: a nested cross-fit so the residual model is never fitted and scored on the same
OOF residuals, and an explicit ordinary-ensemble control on the same features.

**Deliverable if it works.** A structural library that grows with the task while a frozen core
predictor keeps its performance. **Do not** interpret tail residual weights as chemical knowledge.

### Mainline 2 (secondary, tool status) — Parameterisation/training path that preserves a learned reader

**Claim to test.** A learned exact-count reader can be re-expressed at a fixed budget without
moving its *function*, and the post-hoc projection failure is a property of the projection, not of
the budget.

**Evidence from this round.** Per-order D_fit activation PCA at r = 32 leaves the Lipo task almost
untouched (+0.0114 check / +0.0086 valid RMSE, label sd 1.2165) but moves predictions by 0.0944
(A-INV-MEAN) / 0.1401 (A-INV-NORM); r = 8 breaks it (0.3532 / 0.3666). Data-weighted PCA beats
non-data-weighted weight SVD at the same rank. No single order dominates
(0.0122 / 0.0394 / 0.0500 / 0.0451 for orders 1–4). Only the atom block is rank-deficient
(effective rank 69 of 128); the motif blocks are full rank and lose 35–42 % of their spectral mass
at r = 32.

**Open question.** Whether a *training-aware* constrained reader (distillation into the factored
form, or projection-aware fine-tuning) can close the fidelity gap at the same parameter count —
and whether "fidelity" is even the right target given that the label error barely moves.

**Status.** This is a compression/parameterisation question. It must not be sold as a
structure-knowledge result.

### Explicitly stopped

* **Real-coarse-parent-family shared computation.** Real families are worse than all three
  matched random groupings on activation and prediction fidelity, and reliably worse on check
  label RMSE (REAL − random mean = −0.0509 [−0.0728, −0.0301]). Do not build a semantic-sharing
  network on coarse-parent families for Lipo.
* **More local composition / relation modules on Lipo** (unchanged from SUCB-v0).
* **Additive semantic kernels** (SKTV-v0 already showed no gain).

---

## 2. Reusable assets produced by this round (do not recompute)

All paths relative to `tracks/structural-sufficiency/structure_preserving_knowledge_factorisation_scout_v0/`.

| asset | path | sha256 (16) | what it is |
|---|---|---|---|
| verification | `analysis/verification.json` | `74964bd2378782a3` | every asset/split/replay check, incl. parameter names |
| A1 spectra | `analysis/a1_spectra_A-INV-MEAN.json`, `..._A-INV-NORM.json` | `13df66c25cabe06b`, `cc37e29336f6e8e7` | full 128-value singular spectrum + effective rank per order |
| A1 metrics | `analysis/factorisation_metrics.csv` | `3f992412cf5e5f05` | 10 arms × (activation / prediction-fidelity / label) metrics |
| A1 localisation | `analysis/a1_localisation_*.json` | `7d45ed8978e54f47`, `b1ffb8b61b828cd2` | single-order r=32 attribution |
| family inventory | `analysis/a2_family_inventory.json` | `49885b30268aeb59` | 223 real parents, sizes, support bins |
| random families | `analysis/a2_random_assignments.json` | `2f10912df0865765` | seeds 0/1/2, 93–94 % types moved |
| family arms + params | `runs/a2_family/A-INV-NORM.npz` | `4284d5a966ef3d8f` | per-arm `A`, intercept, family_of_type, exception_keys, per-type error, predictions |
| family metrics | `analysis/family_sharing_metrics.csv` | `6a5bbd311f93e448` | 8 arms × fidelity/label/df/cond/support-bin error |
| OOF checkpoints | `runs/OOF-NORM-fold{0,1,2}/best.pt` | `b5712eab969787b8`, `c616f62f1f387bb4`, `622d25da242978dd` | 3-fold core models, fold-local scaler + zeroing recorded in `report.json` |
| OOF predictions | `runs/OOF-NORM-fold{0,1,2}/predictions.npz` | `7fe80a0400bc7843`, `464d33d9fa8362c6`, `9fc01e38cf873888` | `pred`, `fold_train_rows`, `heldout_rows`, `support_mask` |
| tail correctors | `runs/tail_correction.npz` | `169122eb3cba3156` | `p_oof`, `p_ensemble`, `p_full`, a/b, all three corrections, every arm prediction |
| tail metrics | `analysis/tail_increment_metrics.csv` | `49931f4c8b28d898` | 10 (base × arm) rows incl. gross pos/neg gains |
| tail contrasts | `analysis/paired_contrasts.json` | `9b3e115818946591` | A2 + B bootstrap contrasts, one shared draw per split |
| HIV readiness | `analysis/hiv_readiness.json` | `4faee8a50a19fab7` | 7-question audit with asset paths and costs |
| branch decisions | `analysis/branch_decisions.json` | `3f954a1ffbacbc9d` | machine-readable gates/verdicts |

Everything is derived from committed read-only assets (SUCB checkpoints/predictions, LSCF
inventory, SPBA splits/labels, SKTV coarse definition). Nothing outside the 3780 allowed rows was
read.

---

## 3. Do not repeat

1. Re-deriving the FROZEN / ALL-SEEN inventories, the 3-fold split, or the label container — all
   hashed in `analysis/verification.json`.
2. Re-running the 3 OOF core models: the checkpoints are committed and the recipe/seed are frozen.
3. Any rank sweep beyond {128, 32, 8} and any per-order combination enumeration.
4. Any λ / df / exception-budget search for Route A2 or Route B (fixed a priori by protocol).
5. The real-vs-random family contrast as a *decision* experiment: it is answered (negative) for
   Lipo/this teacher. Only a **conditioning-matched** variant would add information.
6. Tail correction in its current form (OOF-fitted corrector applied to a differently distributed
   base) — it is already known to over-correct.

---

## 4. MolHIV readiness (`analysis/hiv_readiness.json`)

Ready:

* Splits: Train 32901 / Valid 4113 / Test 4113, official scaffold split.
* Frozen structure design: `data/design_CF.npz` (41127 × 4406 = 754 COARSE + 3652 FULL,
  count/√N, identical to the bundle's C/F blocks).
* Real instance cache: `data/phaseA_instances.npz` — 5,420,485 instances, **71,674 FULL types**
  with `full_keys` **and** `full_parent` (0 orphans) plus 13,915 `coarse_keys`. So keys, families
  and FROZEN↔seen alignment are all available without re-enumeration.
* FULL→COARSE mapping: `analysis/parent_child_map.csv`, `vocab.full_parent_in_vocab`,
  phaseA `full_to_coarse` (0 conflicts); same definition as this round (atom 0/3/7, bond 0).
* Reusable strong baselines: SGA `runs/phaseB/N-CF_best.pt` (count-structure MLP, 82 s, Valid
  ROC-AUC 0.8328 / Test 0.7785), `N0_best.pt`, `N-WL_best.pt`; MSDS liblinear arms; SGA XGB arms
  `X-C / X-F / X-CF / X-PRES` (Valid 0.8329–0.8445). MSDS GINE G-M / G-STRUCT-U: 342 s / 915 s,
  Valid AUC 0.8038 / 0.8142 — **checkpoints not retained**, only predictions.

Must be built before any long run:

* **A legal label view.** `structural_gain_attribution_v1/bundle/sav1_inputs.npz['y']` stores
  Train **and Valid and Test** labels. A Lipo-style masked container (Train ∪ Valid only) has to
  be built; using the bundle's `y` directly would violate `test_policy: terminal`.
* **A count matrix over all seen FULL types** (the frozen design is frequency-truncated at 3,652
  of 71,674 full types, doc-freq 5 / scaffold-freq 3 / max 1024 per family). Assembly is cheap
  (5.42 M nnz, sparse, < 4 GB RAM, ~1–2 min) because enumeration is already cached; **no GPU
  needed**.
* Decide explicitly whether Test *structures* may enter the design. The HIV assets include them
  (all 41127 rows); the Lipo rounds excluded them. Pick one convention and freeze it.

Unknown: GPU memory of the historical HIV runs is not recorded anywhere; measure it with a
1-epoch probe before sizing a long run.

---

## 5. Resource basis (measured, not estimated)

Execution regime: host `res`, A100-SXM4-40GB, driver 550.163.01, torch 2.5.1+cu124,
commit `72333433be75`, pools `res-gpu0 / res-gpu1`.

* This round: 3 × 240-epoch OOF runs on 1,773 training rows × 1,433 columns took
  **30.2 s / 27.4 s / 32.0 s** (0.0246 GPU-h total). Lipo CPU routes: A1 14–16 s, A2 12 s,
  tail corrector 73 s (dominated by the 3,780×9,545 TAIL kernel and three 2,659² eigensolves).
* Historical anchor on the same host: 240-epoch full-D_fit Lipo run = 156 s (SUCB-v0).
* HIV scale-up: cost ∝ rows × columns × epochs, so 32,901 rows × 4,408 columns over the same
  240 epochs is ≈ 38× the per-epoch work of the Lipo OOF run → **≈ 19 min per fold, ≈ 1.0 GPU-h
  for a 3-fold OOF with the same reader** (excluding data loading). One A100 therefore supports
  roughly 6–8 such arms inside a 7–8 h window with analysis time left over.
* Historical HIV anchors: count-MLP 50 epochs 82 s (SGA N-CF); GINE 30 epochs 342 s / 915 s
  (MSDS phaseE). A GINE-based long run is 10–30× more expensive per arm than a count reader.

---

## 6. Branches this round could not judge (budget, not evidence)

1. **Conditioning-matched family control** for Route A2 (real families are 3–6× more
   ill-conditioned than their matched randoms: 146,816 vs 24,245–56,533). Without it, the
   real-family deficit cannot be attributed to semantics rather than to the fixed λ.
2. **Nested cross-fit tail evaluation** with the base predictor's distribution matched to the
   corrector's fit distribution, plus an ordinary ensemble control.
3. **Multi-seed / multi-teacher** stability of every number here (single seed, single teacher per
   route).
4. **MolHIV execution** of either mainline — preparation only this round.
5. **Independent blind evaluation**: D_check and Official Valid are repeatedly used development
   sets; nothing here is confirmatory.

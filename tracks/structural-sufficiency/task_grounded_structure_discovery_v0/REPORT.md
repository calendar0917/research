# REPORT — task_grounded_structure_discovery_v0

Round: `tracks/structural-sufficiency/task_grounded_structure_discovery_v0/`
Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen before the first
formal OOF run.  Corrections/deviation: `ERRATA.md`.

Execution regime: `res` (hostname `a100-2`), 2 × NVIDIA A100-SXM4-40GB,
driver `550.163.01`, torch `2.5.1+cu124`, CUDA 12.4, Python 3.12.14, `rr`
process backend, pools `res-gpu0` / `res-gpu1`.  Discovery/validation revisions:
`af47aabc` (D0 OOF), `181abf80` (scaffold-aggregation repair),
`3fe8f80d` (D0 final discovery), `4c18ffd0` (D0 validation),
`f3c86f13` (D1 discovery/validation), `c3e88c5e` (Stage 2).  All formal models
are seed 0; no hyper-parameter or seed search.

Data: isolated MolLipo Train cache, sha256 `f737da46…dd38c4`; frozen D0
`60ac13c0…2559e` / D1 `c94e2d4b…b6bee` (2 856 Fit / 504 Dev).  Reused
CACHE-LEGACY assets: ALL words, LOG, GLOBAL-128, hidden 64, K = 4, original
LN/SiLU/dropout, SN-V reader and calibration.  **Official Test was never
constructed, read or evaluated.  Official Valid was not read.  The Teacher cache
was not read.**

Cost: 13 final training runs, 2 710 epochs, **0.1000 A100·h** (formal discovery
and Stage 2 = 0.0937; final fidelity check = 0.0064), well under the ≤ 0.3
target.  Including repeated fidelity/replay diagnostics, smoke jobs and the
failed first OOF attempt the total is still ≈ **0.13 A100·h** (hard cap 0.5).
Formal wall clock 13:27 → 14:05 local, **≈ 38 min**; the whole session including
diagnostics ran 13:16 → 14:18, **≈ 62 min** of the 90 min hard cap.  CPU
preflight/aggregation is seconds per split.

---

## 0. Front-page answers

**1. Can stable beneficial structural types be found from OOF real-task error?**
**Yes, within the pre-enumerated library.**  Of 2 793 D0 candidates, 1 127 pass
the frozen eligibility rule (positive trimmed scaffold-mean contribution and at
least two positive OOF folds); the top 32 have scores 0.033–0.630.  D1
independently has 1 234 eligible candidates and selects 32 with scores
0.039–0.329.  The two independently selected lists share **13/32 exact type
keys**, including the carboxyl type `4:16081044817:10584` (D0 rank 2, D1 rank 1)
and the saturated C–C–N type `3:28582538:37` (D0 rank 4, D1 rank 2).  This is
stronger than an arbitrary frequency list but is not a claim of unrestricted
automatic discovery; the candidate set, support floors and K were frozen.
This answer establishes **model sensitivity** and a reproducible selection rule;
it is not yet a claim of task predictive value.

**2. Are these structures clearly more important on Dev than support-matched
random structures?**
**Yes, by a large margin on both splits.**  On D0, removing the 32 discovered
types raises Dev RMSE from **0.5926** to **0.7342** (`harm_disc = 0.1417`), while
removing the three matched sets gives 0.5932 / 0.5936 / 0.5939
(`harm_match = 0.0010`); `discovery_gain = 0.1407` with scaffold-bootstrap 95 % CI
**[0.0703, 0.2261]**.  On D1 the same contrast is `harm_disc = 0.0538`
[0.0196, 0.0892], `harm_match = 0.0032`, `discovery_gain = 0.0506`
[0.0161, 0.0864].  All three matched directions are positive on both splits.  This is the **task predictive
value** result: the effect is on held-out Dev molecules, with the frozen model.
The matched sets have comparable total roles (100 vs 100/100/99 on D0; 88 vs
87/88/87 on D1), occurrence mass and root/molecule union coverage (all aggregate
relative differences ≤ 12.4 %).

**3. Does the D1 independent redo hold?**
**Yes at the pre-registered gate, with a smaller magnitude.**  D1 re-runs the
complete discovery inside D1 Fit (its own candidates, folds, three OOF models,
epoch 107, selection and matching; the D0 list is not transferred).  D1 passes
`harm_disc = 0.0538 ≥ 0.015` and `discovery_gain = 0.0506 ≥ 0.015` with 3/3
matched directions positive.  This is the **generalization/replication** result:
the rule, not the D0 list, transfers to D1; D0/D1 are reused development splits,
so it is not a blind confirmation.

**4. After retraining the same architecture, do these structures retain extra
predictive value?**
**No under the locked D0 Stage-2 gate.**  D0 `CORE = 0.6291`,
`CORE+DISC = 0.6361`, `CORE+MATCH = 0.6409`: the discovered set is 0.0070 worse
than CORE (not a gain), although it is 0.0048 better than the matched set.  The
gate required `CORE+DISC` to beat both CORE and CORE+MATCH by ≥ 0.015; it failed.
The separately launched D1 Stage-2 arms (see `ERRATA` §1.1: **out-of-protocol**,
because the D0 gate had not yet been read) give CORE 0.6362, CORE+DISC 0.6169,
CORE+MATCH 0.6390 (gains +0.0193 / +0.0221, CIs include zero).  They are
exploratory only and do not rescue the locked verdict.  The most defensible
reading is: the discovered types are **strongly used by the frozen task model**
and are **not exchangeable with support-matched controls**, but they do not
provide an **additive retraining gain** over CORE from the same ALL-LEGACY
initial state in D0.  This is the **retraining-gain** test, and it is negative.

**5. Which real structures deserve the next mechanism study?**
The recurring **carboxyl / carboxylic-acid family** around the `C(=O)O` core:
`4:16081376593:10584` (aliphatic carboxyl, D0 #1), `4:16081044817:10584`
(α-branched carboxyl, D0 #2 / D1 #1) and `4:16092656977:10584` (aromatic
carboxyl, D0 #3).  Individually they cost 0.037 / 0.039 / 0.044 D0 RMSE when
removed; together the top 3 cost **0.1129**, i.e. most of the 0.1417 full-set
harm.  The next question is not "add more carboxyl types" but **what shared
computation the model implements across these local contexts**.  The saturated
`3:28582538:37` (C–C–N) is a useful negative/weak control: it repeats in both
lists but has little or negative Dev effect.

![D0/D1 OOF score distributions](figures/fig1_oof_score_distribution.png)

![Dev removal arms](figures/fig2_dev_removal.png)

![Top-8 D0 structures](figures/fig3_structures_D0.png)

![Nested removal harm](figures/fig4_cumulative_harm.png)

---

## 1. What was run

| stage | split | models | epochs | result |
|---|---|---:|---:|---|
| candidate/fold preflight (label-free) | D0, D1 | – | – | 2 793 / 2 822 candidates; 3 scaffold folds each |
| OOF contribution discovery | D0 | 3 × CACHE-LEGACY | 3 × 174 | 1 127 eligible → 32 selected |
| OOF contribution discovery | D1 | 3 × CACHE-LEGACY | 3 × 107 | 1 234 eligible → 32 selected |
| Dev removal validation | D0, D1 | frozen full-Fit checkpoint | 0 | both PASS |
| Stage 2 | D0 | CORE / CORE+DISC / CORE+MATCH | 829 | **FAIL** |
| Stage 2 (out-of-protocol) | D1 | CORE / CORE+DISC / CORE+MATCH | 864 | exploratory PASS, CIs include 0 |
| recipe fidelity | D0 | one full-Fit retrain to 174 | 174 | epoch-1 loss exact; Dev +0.0027 |

The detailed candidate registry and support statistics are in
`analysis/candidates_{D0,D1}.json` (hashes in `analysis/preflight_*.json`).
The fixed folds are in `analysis/folds_{D0,D1}.json`.  The OOF contributions are
`analysis/contrib_{D0,D1}.npz` (not tracked; pulled separately), and the full
per-candidate summaries are `analysis/discovery_{D0,D1}.json`.

## 2. Frozen selection and matched controls

D0 selected types by `score = m/(m+10) × trimmed_scaffold_mean`; D1 repeats the
same rule on its own Fit.  The matched sets use only Fit support statistics,
fixed seeds 1703/1704/1705, exact size composition and a support-stratified
nearest-neighbour draw.  The maximum required relative differences are 8.1 / 7.5
/ 9.4 % on D0 and 11.4 / 12.4 / 11.2 % on D1 (limit 15 %).

D0 match quality:

| quantity | discovered | match 1 | match 2 | match 3 |
|---|---:|---:|---:|---:|
| total rooted roles | 100 | 100 | 100 | 99 |
| total occurrences | 2 398 | 2 244 | 2 242 | 2 249 |
| root-union coverage | 7.66 % | 7.73 % | 7.67 % | 7.78 % |
| molecule-union coverage | 43.0 % | 46.5 % | 46.3 % | 47.1 % |

D1:

| quantity | discovered | match 1 | match 2 | match 3 |
|---|---:|---:|---:|---:|
| total rooted roles | 88 | 87 | 88 | 87 |
| total occurrences | 1 973 | 1 953 | 1 941 | 1 951 |
| root-union coverage | 6.38 % | 6.80 % | 6.87 % | 6.83 % |
| molecule-union coverage | 41.4 % | 46.2 % | 46.6 % | 46.1 % |

## 3. Dev removal results

D0 (same frozen complete-Fit CACHE-LEGACY checkpoint, best epoch 174):

| arm | Dev RMSE | delta vs FULL | changed molecules | roles removed |
|---|---:|---:|---:|---:|
| FULL | **0.5926** | – | – | – |
| REMOVE-DISC | **0.7342** | **+0.1417** | 216 / 504 | 100 |
| REMOVE-MATCH-1 | 0.5932 | +0.0006 | 230 / 504 | 100 |
| REMOVE-MATCH-2 | 0.5936 | +0.0010 | 233 / 504 | 100 |
| REMOVE-MATCH-3 | 0.5939 | +0.0013 | 241 / 504 | 99 |

D1 (frozen D1 checkpoint, best epoch 107):

| arm | Dev RMSE | delta vs FULL | changed molecules | roles removed |
|---|---:|---:|---:|---:|
| FULL | **0.6295** | – | – | – |
| REMOVE-DISC | **0.6833** | **+0.0538** | 206 / 504 | 88 |
| REMOVE-MATCH-1 | 0.6329 | +0.0034 | 260 / 504 | 87 |
| REMOVE-MATCH-2 | 0.6328 | +0.0033 | 265 / 504 | 88 |
| REMOVE-MATCH-3 | 0.6324 | +0.0029 | 276 / 504 | 87 |

Paired scaffold bootstrap (2 000 resamples, seed 1703, 231 D0 / 231 D1 Dev
scaffolds):

| split | quantity | point | 95 % CI |
|---|---|---:|---|
| D0 | harm_disc | 0.1417 | [0.0732, 0.2264] |
| D0 | harm_match_mean | 0.0010 | [−0.0058, 0.0087] |
| D0 | discovery_gain | 0.1407 | [0.0703, 0.2261] |
| D1 | harm_disc | 0.0538 | [0.0196, 0.0892] |
| D1 | harm_match_mean | 0.0032 | [−0.0010, 0.0081] |
| D1 | discovery_gain | 0.0506 | [0.0161, 0.0864] |

Per-molecule MSE differences and the complete per-type tables are in
`analysis/validation_{split}.json`, `analysis/dev_predictions_{split}.npz`
(not tracked) and `analysis/per_type_{split}.json`.  The mean per-molecule MSE
change is 0.188 for DISC vs 0.0008–0.0015 for the matched arms, with a positive
fraction of 0.298 vs 0.244–0.258.

## 4. Which types drive the D0 signal

A post-hoc, no-training single-type diagnostic is in
`analysis/single_type_D0.json` (and D1):

| top-k by score | roles | D0 harm RMSE |
|---:|---:|---:|
| 1 | 4 | 0.0374 |
| 2 | 8 | 0.0738 |
| 4 | 15 | 0.1129 |
| 8 | 25 | 0.1146 |
| 16 | 48 | 0.1227 |
| 32 | 100 | 0.1417 |

The first three D0 types are the carboxyl family; the top-4 cumulative row is
0.1129 because the fourth type (449) has no Dev occurrence, so the top 3
non-zero Dev types contribute 0.1129 of the 0.1417.  Types 4–8 add little on Dev (some have no Dev occurrence).  The D0
selected list includes a few types whose Dev mean contribution is negative
(e.g. type 415, −0.251; type 1281, −0.106), and three types with zero Dev
coverage; this is selection noise at 32/2 793 and is why the aggregate, not any
single type, is the evidence.  The D0 list is not claimed to be an optimal or
exhaustive set.

The D1 cumulative curve is flatter (0.0100 at top-1, 0.0538 at top-32), and the
D1 top-16 union (0.0546) is marginally above top-32 (0.0538), another sign that
the large D0 harm is concentrated in a few strong types.

## 5. Stage 2 — same architecture, three role sets

All arms share the same ALL basis, 11 717 parameters, the same calibrated
ALL-LEGACY initial state (`init_state_sha256` identical within each split), the
same full Fit labels, batch order, seed and recipe.  Only the accessible role
set differs.

| split | arm | roles | best Dev RMSE | best epoch | gain vs CORE |
|---|---|---:|---:|---:|---:|
| D0 | CORE | 1 013 | **0.6291** | 275 | – |
| D0 | CORE+DISC | 1 113 | 0.6361 | 226 | −0.0070 |
| D0 | CORE+MATCH | 1 113 | 0.6409 | 178 | (DISC +0.0048 vs MATCH) |
| D1 (out-of-protocol) | CORE | 1 016 | 0.6362 | 287 | – |
| D1 (out-of-protocol) | CORE+DISC | 1 104 | 0.6169 | 300 | +0.0193 |
| D1 (out-of-protocol) | CORE+MATCH | 1 103 | 0.6390 | 127 | (DISC +0.0221 vs MATCH) |

Scaffold-bootstrap 95 % CIs (2 000 resamples, seed 1703): D0 `CORE+DISC − CORE`
**[−0.0347, 0.0212]**, `DISC − MATCH` **[−0.0230, 0.0355]**.  D1
`CORE+DISC − CORE` **[−0.0173, 0.0526]**, `DISC − MATCH` **[−0.0271, 0.0640]**.

D0 Stage-2 **FAIL**; the protocol stops there.  The D1 rows are the
concurrently launched arms described in `ERRATA` §1.1 and are not part of the
locked decision.  Their bootstrap CIs for both gains include zero.  The Stage-2
result separates *model sensitivity* from *retraining value*: the frozen model
is strongly sensitive to the discovered structures, but a model retrained from
the same initial state does not convert that sensitivity into an additive gain
over CORE.

## 6. Correctness checks

`analysis/checks_all_D0.json` and `checks_all_D1.json`: **9/9 PASS** on each
split.  Included:

* atom identity: all 90 514 Train atoms and 3 360 graphs match the isolated
  cache (0 mismatches); split identity hashes verified;
* dictionary / role identity: ALL 29 828 roles, CORE 1 013 roles, candidate
  type→all-rooted-role maps verified;
* q cache: `q = U D` max diff 0.0 on 2 000 sampled atoms;
* folds: partition Fit, scaffold-disjoint, sizes 949/965/942 (D0) and
  951/951/954 (D1);
* OOF label isolation: each fold's training rows exclude its held-out rows;
  every contribution comes from the model that did not train on that label;
* complete type removal: cache subtraction matches re-constructed sparse input
  to 9.5e-7; absent-type intervention changes the prediction by ≤ 2.4e-7;
* frozen model: state hash unchanged, FULL checkpoint replay max
  |Δ| = 1.34e-6 (Dev) / 1.49e-6 (Fit); recipe fidelity epoch-1 loss identical,
  retrained Dev 0.59486 vs 0.59258 (+0.00228);
* matching: all aggregate relative differences ≤ 12.4 %;
* Dev isolation: selection files have `dev_accessed: false`; contributions
  contain only Fit graph indices; Dev was not used in discovery;
* no Teacher, no Official Valid, no Test access.

`tests/test_tg_units.py`: **10 passed** locally.

## 7. Representative real structures

Full tables are in `analysis/structures_selected.md`; the top-8 graph figure is
above.  The three strongest D0 types are the carboxyl family:

| rank | type key | k | Fit DF / scaffolds / occurrences | structure | OOF trimmed | D0 Dev n / mean MSE Δ | D0 single-type RMSE harm |
|---:|---|---:|---|---|---:|---:|---:|
| 1 | `4:16081376593:10584` | 4 | 161 / 61 / 164 | C(H0)–C(H2), C=O, C–OH | 0.7328 | 24 / 0.959 | 0.0374 |
| 2 | `4:16081044817:10584` | 4 | 75 / 40 / 75 | C(H0)–C(H1), C=O, C–OH | 0.6792 | 10 / 2.383 | 0.0386 |
| 3 | `4:16092656977:10584` | 4 | 109 / 55 / 109 | C(H0)–C(aromatic), C=O, C–OH | 0.4671 | 15 / 1.803 | 0.0437 |
| 4 | `3:28582538:37` | 3 | 29 / 20 / 29 | C(H2)–C(H2)–N(H2) | 0.4565 | 0 / 0 | 0.0 |
| 5 | `5:9482940457608:334620` | 5 | 46 / 34 / 47 | 5-membered C4N ring | 0.2282 | 2 / 0.200 | 0.0007 |
| 8 | `3:88446396:8` | 3 | 32 / 27 / 66 | N–S(=O)–O | 0.1030 | 4 / 0.187 | 0.0013 |
| 9 | `4:16463438473:253` | 4 | 133 / 84 / 235 | C–C–N–C chain | 0.0780 | 35 / 0.020 | — |

Concrete success and failure molecules (SMILES, labels, original/masked
prediction, exact occurrence atom indices) are in
`analysis/structures_selected.md` for eight types.  Example for type 1020
(aliphatic carboxyl): row 1667 (`CC(=O)Nc1cccc2c1c(Oc3ccc(Cl)cc3)c(C)n2CC(=O)O`,
label −1.41) has `pred_full = 0.798`, `pred_masked = 1.882`, contribution
**+5.96** — removing the acid moves a lipophilic molecule strongly upward.  The
same type has failures on high-label acids (row 1984, label 3.70, contribution
−1.36), showing that the intervention effect is molecule- and context-dependent.
These are model interventions, not chemical causality.

## 8. What the answers mean (and do not mean)

* **Model sensitivity**: the frozen task model is highly sensitive to removing
  the discovered types, far beyond support-matched random types.  This is a
  property of the model's actual prediction computation.
* **Predictive value**: the discovered types are not exchangeable with
  support-matched real types on Dev; the task model has learned something
  specific about them.
* **Discovery generalization**: the rule reproduces on D1 and the carboxyl family
  recurs; 13/32 exact type keys overlap.  This is replication across reused
  development splits, not an independent blind test.
* **Retraining gain**: not established.  D0 Stage 2 does not show an additive
  benefit over CORE; D1's out-of-protocol arms are inconsistent and CI-wide.
  A likely explanation is that the discovered types are a **model-specific
  preference** of the old CACHE-LEGACY fit (the task model uses them strongly),
  not a set of structural units that a freshly retrained same-architecture model
  can exploit more efficiently.  The data do not distinguish "preference" from
  "hard-to-learn additive value"; that is the next controlled question.

## 9. Limitations

1. Single seed, 504-molecule Dev, reused D0/D1 development splits; no blind test.
2. The candidate library is frozen and finite (size 3–5, Fit DF ≥ 20, ≥ 10
   scaffolds); this is not unrestricted structure discovery.
3. OOF is label isolation, not complete structural-asset isolation (ALL
   dictionary/basis comes from the whole current Fit).
4. Structural interventions are model interventions, not chemical deletions;
   positive contribution does not imply chemical causality or a unique cause.
5. D0's 0.1417 harm is concentrated in three carboxyl types; the 32-type set
   includes zero-Dev-coverage and negative-Dev types.  The aggregate is the
   evidence, not every member.
6. Stage 2 D1 was launched before the D0 gate was read (`ERRATA` §1.1); it is
   exploratory and cannot change the locked FAIL.
7. The fidelity retrain is functionally but not bitwise reproducible; GPU
   reduction order differs.

## 10. Cost and artifacts

| family | runs | epochs | A100·h |
|---|---:|---:|---:|
| D0 OOF (3 folds) | 3 | 522 | 0.0150 |
| D1 OOF (3 folds) | 3 | 321 | 0.0096 |
| Stage 2 D0 (3 arms) | 3 | 829 | 0.0314 |
| Stage 2 D1 (out-of-protocol) | 3 | 864 | 0.0377 |
| recipe fidelity | 1 | 174 | 0.0064 |
| **total** | **13** | **2 710** | **0.1000** |

Tracked artifacts:

* `PROTOCOL.md`, `ERRATA.md`, `configs/experiment.yaml`;
* `code/` (`tg_common.py`, `tg_assets.py`, `tg_train.py`, `tg_discover.py`,
  `tg_match.py`, `tg_validate.py`, `tg_stage2.py`, `tg_checks.py`,
  `tg_single_type.py`, `tg_report_assets.py`, `tg_figures.py`);
* `tests/test_tg_units.py` (10 pass);
* `analysis/candidates_{D0,D1}.json`, `folds_*.json`, `preflight_*.json`,
  `discovery_*.json`, `selection_*.json`, `per_type_*.json`, `cases_*.json`,
  `validation_*.json`, `single_type_*.json`, `stage2_*.json`,
  `checks_all_*.json`, `structures_selected.md`;
* `figures/fig1`–`fig4`;
* `results/<run>/run.json` and `curve.csv` (git-ignored; pulled from `res`).

Reproduce (local CPU preflight; GPU via `rr` only):

```bash
uv run python code/tg_assets.py --split D0
uv run python code/tg_assets.py --split D1
uv run pytest -q tests/test_tg_units.py
# GPU, through rr, on res:
#   rr run res tgsd-d0-oof --pool res-gpu0 -- python code/tg_discover.py --split D0
#   rr run res tgsd-d1-oof --pool res-gpu1 -- python code/tg_assets.py --split D1 && python code/tg_discover.py --split D1
#   rr run res tgsd-d0-val --pool res-gpu0 -- python code/tg_validate.py --split D0
#   rr run res tgsd-d1-val --pool res-gpu1 -- python code/tg_validate.py --split D1
#   rr run res tgsd-s2-d0 --pool res-gpu0 -- python code/tg_stage2.py --split D0
# checks / post-hoc:
uv run python code/tg_checks.py --scope all --split D0
uv run python code/tg_single_type.py --split D0
uv run python code/tg_figures.py
```

**Stop.**  Stage 1 passed on D0/D1 and Stage 2 failed on D0.  No new encoder,
reader, basis, Teacher, R2 fusion, vocabulary, low-label or extra-seed experiment
was run.  The next round should study the common computation of the carboxyl
family, not add more types to the vocabulary.

# SDLG-v0 — Structural Distinction Learning Geometry

Round: `structural-distinction-learning-geometry-v0`
Base revision: clean ASKL-v0 HEAD `d5383b93`. Execution commits: `dbe0d278`,
`6c28a100` (code difference between them is only tracked assignment assets and
the remaining-GPU queue scripts). Full provenance: `run_manifest.json`.

All numbers below are independent single models. Official Test was never read,
predicted or evaluated. D_check selected checkpoints; Official Valid is reported
but was never used to choose a model or method. Both evaluation splits remain
heavily used development splits, not blind tests.

---

## 1. Phase R — was the historical RAW result implementation-confounded?

### 1.1 Execution audit (`analysis/raw_dispatch_audit.json`)

Checkpoint replay of all eight ASKL B-RAW/B-DETAIL seed0/1 runs under both
parameterisations against the saved chosen-epoch predictions:

| run | selected epoch | saved predictions evaluate in | committed training call |
|---|---:|---|---|
| HIV B-RAW s0 | 1 | RAW | `eff_weights(**kw)`, no `raw` flag (DETAIL) |
| HIV B-RAW s1 | 1 | RAW | same |
| Lipo B-RAW s0 | 26 | RAW | same |
| Lipo B-RAW s1 | 28 | RAW | same |
| HIV/Lipo B-DETAIL s0/s1 | 1 / 32 / 37 | DETAIL | DETAIL |

The two seed-1 checkpoints were written before commit `41d060bf` and store the
last epoch rather than the selected epoch; their *final-epoch* predictions also
replay exactly under RAW for B-RAW and DETAIL for B-DETAIL.

**Observation.** B-RAW trained with the DETAIL arithmetic and was evaluated,
selected and reported with the RAW arithmetic. The committed source at each
recorded SHA, the checkpoints and the saved predictions are mutually consistent.
**Limitation.** The runs recorded `git.dirty=true` (one is clean), so the exact
executed source cannot be reconstructed byte-for-byte:
`HISTORICAL_EXECUTION_NOT_FULLY_VERIFIABLE`. The evidence is commit- and
artefact-level, not a bitwise replay of the original process.

### 1.2 Corrected matched pair (CLOSED D_check selection)

| dataset | arm | sel. ep | check CLOSED | valid CLOSED | check OPEN | valid OPEN |
|---|---|---:|---:|---:|---:|---:|
| HIV | R-RAW | 1 | 0.7427 | 0.8206 | 0.7383 | 0.8202 |
| HIV | R-DETAIL | 2 | **0.7518** | **0.8413** | 0.7390 | 0.8394 |
| Lipo | R-RAW | 31 | **0.7070** | **0.8060** | 0.6797 | **0.7887** |
| Lipo | R-DETAIL | 32 | 0.7097 | 0.8253 | **0.6776** | 0.8110 |

HIV numbers are AUC; Lipo numbers are RMSE (lower is better). Paired
scaffold bootstrap (1000 draws), positive = DETAIL better:

| contrast | gain | 95% CI | p |
|---|---:|---|---:|
| HIV closed check | +0.0091 AUC | [−0.0198, +0.0351] | 0.73 |
| HIV closed valid | +0.0207 AUC | [−0.0068, +0.0497] | 0.93 |
| HIV open check | +0.0007 AUC | [−0.0260, +0.0285] | 0.53 |
| HIV open valid | +0.0192 AUC | [−0.0109, +0.0494] | 0.91 |
| Lipo open check | +0.0021 RMSE | [−0.0135, +0.0178] | 0.60 |
| Lipo open valid | −0.0223 RMSE | [−0.0405, −0.0035] | 0.013 |

Fixed-epoch behaviour: HIV DETAIL is better at every recorded fixed epoch on
CLOSED check (epochs 1, 2, 5, 10, 20, 50); the pair is best at epochs 1–2. Lipo DETAIL is worse
at every fixed epoch on Official Valid (ep30 0.8258 vs 0.8046, ep120 0.8159 vs
0.7934, ep240 0.8150 vs 0.7894).

**Interpretation.** The historical B-RAW numbers were not a clean RAW estimate.
After the fix, HIV retains a weak positive DETAIL direction (closed check
+0.009, closed valid +0.021) whose intervals cross zero; the OPEN check
difference essentially vanishes. Lipo's large historical DETAIL advantage does
not survive: the closed-check difference is −0.003 in favour of RAW and the
Official Valid difference is a clear loss for DETAIL.

**Competing explanation.** Early stopping: both HIV arms peak at epochs 1–2, so
the contrast is about early learning dynamics, not a converged solution. Lipo
DETAIL peaks at epoch 32 and then overfits faster than RAW, so its deficit may
reflect an interaction between the coordinate system and the fixed 240-epoch
budget rather than parameterisation per se.

**Limitation.** Only one seed for the corrected pair; GPU sparse/index-add
kernels are non-deterministic, so an exact ASKL trajectory cannot be reproduced
on a different run even with the same seed (initial epochs do match, later
epochs drift). CIs are scaffold-cluster intervals on a repeatedly used check
split.

**Decision.** `HISTORICAL_DETAIL_GAIN_IMPLEMENTATION_CONFOUNDED_LIPO`;
`DETAIL_PARAMETERISATION_RETAINS_WEAK_SIGNAL_HIV`. The old two-seed mechanism
claim for Lipo is withdrawn. The HIV direction is retained only as a weak,
non-confirmed signal about coordinate organisation / learning dynamics; no claim
of identifiable parameters or of real semantic sharing. No multi-resolution
scan was started.

---

## 2. Phase V — which single-model results are reliable?

### 2.1 Lipo inventory L2 across seeds

`V-CORE-L2` / `V-ALL-L2` are a fresh matched seed-1 pair (same initialisation
rule as ASKL, not silently zeroed added columns).

| arm | seed | check RMSE | valid RMSE |
|---|---:|---:|---:|
| A-CORE-L2 | 0 | 0.6959 | 0.7778 |
| A-ALL-L2 | 0 | 0.6575 | 0.7441 |
| V-CORE-L2 | 1 | 0.6940 | 0.7361 |
| V-ALL-L2 | 1 | 0.6526 | 0.7374 |

Paired gains (ALL − CORE, positive = ALL better):

| split | seed 0 | seed 1 |
|---|---:|---:|
| check | +0.0384 [−0.0019, +0.0843] | +0.0414 [+0.0086, +0.0754] |
| valid | +0.0337 [−0.0020, +0.0722] | −0.0013 [−0.0401, +0.0382] |

Initialisation audit (fresh seed 0 models): shared columns are bit-identical
(maxdiff 0.0); 9,545 added columns have mean initial row norm 0.0623 versus
0.1726 for shared columns; initial D_fit prediction maxdiff 0.00965. The
historical "added columns not all exactly zero" issue therefore remains part of
the actual recipe and is now explicitly recorded rather than silently changed.

**Observation.** The check advantage of the full inventory is large and
sign-consistent across seeds (+0.038, +0.041), and the seed-1 CI excludes zero.
The Official Valid advantage is not replicated (−0.001 in seed 1 vs +0.034 in
seed 0).
**Interpretation.** The full real-structure inventory (+ primitives) is a
reliable *check* performance asset for Lipo, and a plausible but seed-sensitive
valid asset. It is not a clean transfer result.
**Competing explanation.** D_check contains many scaffolds also seen in D_fit;
a larger inventory can fit those identities more closely. Official Valid has
different scaffold support, so the same capacity can help less.
**Limitation.** Two seeds; no new seed-0 rerun (historical checkpoint reused,
verified against its own saved predictions); all splits are development splits.
**Decision.** Keep the full Lipo inventory as an important Lipo performance
basis at development-check level, but treat the Official Valid gain as
exploratory. No further inventory expansion or regularisation scan.

### 2.2 HIV full-Train refit replay (no new training)

All metrics come from one saved epoch file per model; the refit artefacts were
replayed, not re-trained (`analysis/refit_replay.json`).

| model / epoch | valid AUC | valid AP |
|---|---:|---:|
| CORE, own internal epoch 2 | 0.8273 | 0.2962 |
| CORE-L2, own internal epoch 10 | 0.8354 | 0.2975 |
| CORE, shared epoch 10 | 0.8312 | 0.2259 |
| CORE-L2, shared epoch 2 | 0.8202 | 0.2729 |

**Observation.** At each model's own internally determined epoch, CORE-L2 is
+0.0082 AUC and +0.0013 AP above CORE. At the shared epoch 10 the AUC gap is
+0.0042 while the AP gap is +0.0716.
**Interpretation.** HIV L2 still carries a positive but modest performance
value; the AP advantage at fixed epoch is larger than the AUC advantage.
**Competing explanation.** The two models were selected at different epochs and
their fit/valid calibration differs; L2's main effect may be to slow
overfitting rather than to add predictive structure.
**Limitation.** The old shared `refit_{hiv,lipo}.json` files were overwritten by
later refits: each contains only the last champion although three refit run
directories exist. The earlier quoted 0.8057 / 0.8111 are not the same AUC and
do not match this replayed asset; the numbers above are the reproducible ones.
No paired CI was computed for the refit (different models on the same valid
rows); this is a reporting limitation, not a selection step.
**Decision.** Report L2 as a reliable small HIV AUC gain and a clearer AP gain
at fixed epoch. Do not describe CORE-L2 as a large improvement.

### 2.3 Refit artefacts

Per-run independent summaries were reconstructed under
`analysis/refit_summaries/`; every fit/valid number in a summary comes from the
same declared checkpoint. The old shared files are not used as evidence.

---

## 3. Phase G — real vs matched-random structural distinction prior

### 3.1 Families and intervention (`analysis/group_prior_audit.json`)

| dataset | input FULL | p eligible | g families | q | eligible fit mass | fit scaffolds | atom-attr Hamming |
|---|---:|---:|---:|---:|---:|---:|---:|
| HIV | 3,433 | 3,262 | 385 | 0.882 | 0.971 | 8,776 | 0.151 |
| Lipo | 10,340 | 9,960 | 639 | 0.936 | 0.992 | 1,266 | 0.191 |

Every eligible type's coarse parent was re-canonicalised from its real attributed
FULL key; zero mismatches. Family sizes range from 2 to 141 (HIV) and 2 to 571
(Lipo); the largest families dominate p. Support bins cover all four bins in Lipo
and three in HIV (no HIV type has only 1–2 fit scaffolds).

NULL intervention (seed-0 permutation inside size × attribute-erased topology ×
support-bin strata):

| dataset | types changed | same-family pairs | pairs broken | types retaining an original pair |
|---|---:|---:|---:|---:|
| HIV | 100% | 49,363 | 95.0% | 0% |
| Lipo | 100% | 748,059 | 96.1% | 0% |

Family-size multisets, per-stratum slot counts, eligible types, parameter counts,
trace and spectrum are matched; this is a strong, not a weak, null.

Data-level family structure (D_fit columns): real families have mean Jaccard
co-occurrence 0.021 (HIV) / 0.008 (Lipo) vs 0.006 / 0.002 for the null, and mean
feature correlation 0.020 / 0.009 vs 0.001 / 0.001. Support means are essentially
matched (188.7 vs 185.8 HIV; 10.22 vs 10.16 Lipo).

### 3.2 Engineering

`analysis/verification.json` passes every gate, all through the formal
`train_arm` entry: RAW/DETAIL training forward equals independent formulas,
gradients match independent references, dropout-off train/eval parity holds
before and after an optimizer update, checkpoint reload reproduces predictions,
`E_mean + E_detail = ||W_grouped||²` to 2.4e-7, scatter/gather equals the explicit
small-matrix quadratic and gradient, the eligible regulariser trace equals p and
its spectrum is exactly {1/(1+2q), 3/(1+2q)}, and the G-ISO penalty equals the
ASKL `0.0015·||W||²` to 1.8e-9.

The fresh G-ISO rerun reproduces the historical Lipo A-ALL-L2 numbers to ~1e-4
RMAE, but the HIV rerun diverges after epoch 2 (GPU non-determinism). G-ISO is
therefore used as the fresh, code-matched in-round control, not as an exact
replay of the historical HIV model.

### 3.3 Performance

| dataset | arm | sel. ep | check | valid | check AP | valid AP |
|---|---|---:|---:|---:|---:|---:|
| HIV | G-ISO | 21 | **0.7845** | **0.8228** | 0.221 | 0.219 |
| HIV | G-REAL | 36 | 0.7632 | 0.8127 | **0.254** | **0.229** |
| HIV | G-NULL | 21 | 0.7751 | 0.8205 | 0.224 | 0.203 |
| Lipo | G-ISO | 33 | 0.6576 | **0.7446** | – | – |
| Lipo | G-REAL | 31 | **0.6524** | 0.7518 | – | – |
| Lipo | G-NULL | 31 | 0.6597 | 0.7501 | – | – |

HIV is AUC (higher better), Lipo RMSE (lower better). Paired bootstrap
(positive = candidate better):

| contrast | check | valid |
|---|---:|---:|
| HIV REAL vs ISO | −0.0213 [−0.0677, +0.0188] | −0.0101 [−0.0447, +0.0281] |
| HIV REAL vs NULL | −0.0118 [−0.0452, +0.0201] | −0.0078 [−0.0466, +0.0331] |
| HIV NULL vs ISO | −0.0094 [−0.0280, +0.0094] | −0.0023 [−0.0189, +0.0155] |
| Lipo REAL vs ISO | +0.0052 [−0.0071, +0.0200] | −0.0072 [−0.0222, +0.0083] |
| Lipo REAL vs NULL | +0.0073 [+0.0008, +0.0138] | −0.0018 [−0.0098, +0.0062] |
| Lipo NULL vs ISO | −0.0021 [−0.0148, +0.0114] | −0.0055 [−0.0188, +0.0086] |

Mechanism statistics at the selected epoch: HIV REAL ends with E_mean 17.3 /
E_detail 35.1 vs NULL 24.8 / 31.6 (same trace); Lipo REAL 4.35 / 6.69 vs NULL
3.91 / 6.84. Penalty/task ≈ 0.46–0.47 (HIV) and 0.70 (Lipo); penalty gradient
norms 0.024 and 0.009. The prior does what it was designed to do directionally:
REAL allocates more energy to within-family contrasts and less to family means
than the null. First-layer check-contribution RMS by support bin is small and
nearly identical across arms (HIV 16+ bin 0.0012–0.0013; Lipo 16+ 0.0008–0.0009).

**Observation.** REAL is clearly worse than ISO on HIV (AUC −0.021/−0.010,
intervals crossing zero) and slightly better than ISO on the Lipo check
(+0.005, interval crossing zero) but worse on Lipo valid (−0.007). On Lipo check,
REAL beats the matched NULL by +0.0073 with a CI excluding zero; on HIV it is
worse than NULL. NULL never beats ISO beyond noise.
**Interpretation.** The pre-defined coarse-family sharing prior does not deliver
the required gain over plain isotropic L2 on either dataset. On Lipo, real
families carry a small amount of information relative to arbitrary families, but
not enough to beat L2; on HIV the real grouping is worse than both controls. The
HIV AP direction (REAL highest AP despite lower AUC) is a conflicting signal and
is not treated as evidence.
**Competing explanation.** Trace/spectrum matching does not equalise effective
regularisation under the data covariance: REAL puts more penalty on directions
that carry task signal. In addition, large coarse families contain chemically
different subtypes (atom-attribute Hamming 0.15–0.19), so forcing them toward a
shared mean may be an actively wrong prior. Both explanations predict REAL ≤ ISO
and are not separable here.
**Limitation.** One seed; development splits; a single frozen λ and ratio (not
scanned); the effect is concentrated in large, high-support families. An
interaction with early stopping (HIV selected at epochs 21–36) is possible.
**Decision.** `STRUCTURE_DISTINCTION_PRIOR_UNSUPPORTED` (case C). Support,
intervention strength and engineering all pass, so this is not `UNRESOLVED` and
not a weak-NULL result. Do not tune λ, ratio or the family definition to search
for a positive result.

---

## 4. Answers to the eight questions

### Q1. Was ASKL RAW affected by train/eval parameterisation mismatch?

**Observation.** Yes for every historical B-RAW run: training used the DETAIL
arithmetic, while evaluation, checkpoint selection and saved predictions used
RAW. **Interpretation.** The historical B-RAW arm measured a cross-parameterisation
model, not RAW. **Competing explanation.** A dirty worktree means the exact
executed source is not provable, but code, checkpoints and predictions agree.
**Limitation.** `HISTORICAL_EXECUTION_NOT_FULLY_VERIFIABLE` at bitwise level.
**Decision.** Retire historical B-RAW as a RAW baseline; use the corrected pair.

### Q2. Does DETAIL still have a cross-task advantage after the fix?

**Observation.** HIV: +0.009 CLOSED check, +0.021 CLOSED valid, CLOSED check CI
crosses zero; OPEN check +0.001. Lipo: closed check −0.003 (RAW better), open
check +0.002; Official Valid −0.022 (DETAIL worse, CI excludes zero).
**Interpretation.** No cross-task advantage. A weak HIV-specific early-learning
signal remains; Lipo's gain was implementation-confounded.
**Decision.** Withdraw the old Lipo mechanism claim; keep the HIV direction only
as a weak candidate for a future focused test.

### Q3. Does Lipo ALL-L2 beat CORE-L2 across seeds?

**Observation.** Check: +0.038 (s0), +0.041 (s1); seed-1 CI excludes zero.
Valid: +0.034 (s0), −0.001 (s1). **Interpretation.** The check advantage
replicates; the valid advantage does not. **Competing explanation.** Inventory
capacity fits check-supported identities; valid scaffold shift removes much of
the benefit. **Limitation.** Two seeds, development splits. **Decision.** Keep
the full inventory as a Lipo check-level performance base; do not claim a
replicated transfer gain.

### Q4. Does HIV L2 still have performance value at its own selection?

**Observation.** Own epochs: CORE-L2 0.8354 AUC / 0.2975 AP vs CORE 0.8273 /
0.2962. Shared epoch 10: +0.0042 AUC, +0.0716 AP. **Interpretation.** A modest
real value, concentrated in AP at fixed epoch. **Competing explanation.** The
gain may come from slower overfitting rather than extra structure.
**Limitation.** Different selected epochs, no paired CI for refit.
**Decision.** Treat CORE-L2 as the best supported HIV single model, with a small
effect size.

### Q5. Does the real-family distinction constraint beat plain L2?

**Observation.** No: HIV −0.021 check / −0.010 valid AUC; Lipo +0.005 check /
−0.007 valid RMSE, all intervals crossing zero. **Interpretation.** The prior is
not a useful replacement for plain L2. **Competing explanation.** Wrong
directions are over-penalised under the data covariance; real coarse families mix
distinct attribute subtypes. **Limitation.** One seed, one frozen strength.
**Decision.** `STRUCTURE_DISTINCTION_PRIOR_UNSUPPORTED`.

### Q6. With matched grouping and regularisation budget, is the real family better than random?

**Observation.** HIV: no (REAL −0.012 check / −0.008 valid AUC vs NULL). Lipo:
small check gain +0.0073 (CI excludes zero), valid −0.0018 (not significant).
**Interpretation.** Real coarse-family membership contains a little information
beyond arbitrary grouping on Lipo, but not enough to beat plain L2, and none on
HIV. **Decision.** Do not build a more complex structure-sharing network on this
family definition.

### Q7. What is the most reliable independent structural single model now?

HIV: A-CORE-L2 (frozen coarse + frozen FULL, explicit first-layer L2,
λ=0.003); Lipo: A-ALL-L2 (primitives + full fit-visible FULL inventory + coarse,
same L2). Both are single flat exact-count readers with no new mechanism. Their
advantage over the mechanistic alternatives is small and development-split-only.

### Q8. Next phase — continue structure-learning constraints or move to learnability/supervision?

Move to **learnability and supervision of structural distinctions**, not to more
coarse-family sharing. The current evidence is: (i) exact structural inventory
plus plain L2 is the strongest reliable base; (ii) a pre-specified sharing prior
along real coarse parents is not better than plain L2 or matched random grouping;
(iii) Lipo's apparent multi-resolution gain was an execution artefact. The open
question is whether within-family distinctions can be *learned* with the right
supervision, not whether they should be *smoothed* by an isotropic penalty.

---

## 5. Final verification and artefacts

- Execution gates: pass (`analysis/verification.json`).
- Every new checkpoint replayed against its saved chosen predictions, including
  CLOSED heads: worst max-abs difference 3.8e-6 (`final_verification.json`).
- All runs used the ASKL bundles, no refit bundle, no test rows; each summary's
  asset path and SHA are recorded in `run_manifest.json`.
- Fixed epoch and selected epoch predictions are stored separately; all refit
  metrics come from a single declared epoch (`analysis/refit_replay.json`).
- Budget: 0.422 GPU-hours summed over 12 runs; wall time 02:29–03:06 UTC for
  training plus analysis. Well inside the 2 GPU-hour cap.
- Required analysis files are present under `analysis/`; checkpoints, epoch
  curves and row predictions under `runs/` (not committed, reproducible from the
  recorded commands and commits).

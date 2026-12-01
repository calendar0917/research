# REPORT — Crossed Structural Supervision Transfer v0

Round: `crossed-structural-supervision-transfer-v0` · track `structural-sufficiency`
Repository `calendar0917/research` · seed 0 · host `res` (`a100-2`, 2 × A100-SXM4-40GB)
Official Test: **never read, predicted or evaluated**.

Source of every number below: `analysis/feasibility_attempts.json`,
`analysis/asset_verification.json`, `analysis/crossed_definitions.json`,
`analysis/support_audit.json`, `analysis/matching_audit.json`,
`analysis/preflight.json`, `analysis/predictions_freeze.json`,
`analysis/analysis.json`, `analysis/main_metrics.csv`,
`analysis/per_key_metrics.csv`, `analysis/checks.json`,
`analysis/run_manifest.json`, `runs/{A,B}_s0/train.json`.

---

## 0. Answers first

**1. Was a strong enough bidirectional structural-supervision intervention
built?** Yes — at the first pre-declared attempt (attempt 0), with no tuning
after seeing any number. 718 candidate radius-2 keys satisfy the structural
filters; 40 `(h_A,h_B)` pairs were formed over 26 root `k1` types with identical
root multisets. `Q_A` = 280 and `Q_B` = 278 molecules (ratio 1.007), all 40 keys
are evaluable in each group and cover **100 %** of the corresponding query
molecules. `F_A`/`F_B` are two 7,381-molecule sets sharing the same 6,930
`B0` rows and differing only in 451 matched donors; complete `H_union` support
is exactly 0 in both. The realised partial-support intervention is strong:
median `R_A = 1.612`, median `R_B = 1.496`, with 39/40 and 40/40 keys above 1.
Donor addition gives +1,583 (A) and +1,653 (B) new partial-environment support
over `B0`; 12/6 partials that had zero support in `B0` become supported, and
86/89 partials of each group gain support. The opposite donors still carry
1,049/1,018 units of the same partial support — the crossing is a real
reallocation, not a clean deletion.

**2. Were general structural coverage and molecule similarity matched?**
Yes, within the pre-declared limits. Donor SMD median |.| = 0.0489, max 0.2858
(gates 0.10/0.35); `F` sets 0.0030/0.0175. Distinct `k2` type counts differ by
0.54 % (`F`) and 1.61 % (`D`) (gates 3 %/15 %). For the query sets, the
absolute differences of the `F_A`/`F_B` group means are 4.2e-5 (support
proportion), 1.1e-4 (max Jaccard), 8.9e-4 (top-5 Jaccard) on `Q_A`, and
1.6e-4 / 7.6e-4 / 3.9e-4 on `Q_B` (gate 0.02). Per-molecule absolute-difference
medians are 0 for both Jaccard metrics and 2.5e-4 / 2.8e-4 for the support
metric; the 90th percentiles are shown in `matching_audit.json` and are all
below 0.014. Structural matching is therefore adequate at the level the design
can control — but it does **not** balance the donors' property labels (§5).

**3. Did the predictive advantage reverse with the target structure?** **No.**
At the best-M checkpoints, `d_A = -0.003723` (A better on `Q_A`) but
`d_B = +0.007954` (A is also better on `Q_B`; B has no advantage on its own
target group). `CROSS = +0.002115` with 95 % CI
`[-0.004436, +0.008838]`. The same model A is also better on
`Q_background` (`d_background = -0.006176`) and `M` (`-0.002382`). This is the
pre-declared `GENERIC_DONOR_ADVANTAGE` pattern, not a crossed reversal. The
generic advantage is itself modest: the A-side `Q_A` delta is below the
pre-declared 0.005 magnitude bar, and all three bootstrap intervals include
zero; the only effect above the 0.005 flag is the background difference.

**4. Does the result depend on checkpoint choice or a few molecules?**
Qualitatively no, quantitatively partly. The epoch-600 final checkpoint agrees:
`d_A = -0.003894`, `d_B = +0.006879`, `d_background = -0.006041`. Removing the
5 largest absolute paired differences makes `d_A` slightly more negative
(`-0.005260`) but shrinks `d_B` to `+0.002014`; `CROSS` moves from `+0.002115`
to `-0.001623` (final: `+0.001492` → `-0.002122`). Thus the A-side advantage on
`Q_A` is not outlier-driven, while the B-side disadvantage is. The overall
crossed contrast is statistically indistinguishable from zero in both
checkpoints, and the qualitative conclusion (no reversal) is stable.

**5. Do background and Official Valid support the result?** The background
goes in the same direction as the two query groups (A better, `-0.00618`), which
is exactly why `BACKGROUND_IMBALANCE` is flagged. Official Valid overall is
slightly **opposite** (`delta A−B = +0.001997`). The Valid `H_A`-only subgroup
(n=37) shows A better by `-0.009144`; the `H_B`-only subgroup has only n=24 and
a negligible B-side delta of `-0.000848`, so the mechanical bidirectional flag is
not substantive — `VALID_SUPPORT_INSUFFICIENT`. Official Valid does **not**
provide a meaningful confirmation of the crossed pattern.

**6. Remaining confounds.** The leading one is the realised **label**
distribution of the donors, which the structure-only matching did not and could
not balance: `D_A` mean y = −0.275 vs `D_B` mean y = +0.173 (difference −0.448;
medians 0.068 vs 0.600). `F_A`/`F_B` means are 0.042/0.069. A small generic
level/calibration advantage of arm A is therefore a plausible alternative to any
target-specific mechanism. In addition: the two donor sets still differ in
radius-2 type inventory (`D_A` 2,486 vs `D_B` 2,446 types; `F_A` 10,499 vs
`F_B` 10,442), the target objects are nested local signatures rather than
induced subgraphs, `Q_A`/`Q_B` are not blind (their molecules may have been used
in earlier rounds and their unlabelled graphs were seen by the frozen SSL
encoder), and the baseline difficulty of `Q_A` and `Q_B` differs
(MAE 0.1117 vs 0.1258 at best-M), so equal absolute deltas are not equal
relative effects.

---

## 1. Frozen design and feasibility outcome

All definitions, thresholds, seeds and decision rules are in `PROTOCOL.md`;
nothing was changed after execution began. The CPU search ran **one** attempt
(attempt 0), selected because it was the first to pass every gate — not because
of any predictive value. Search time 1.77 s, total build 5.8 s, well inside the
15-minute cap. `analysis/feasibility_attempts.json` records attempt 0 and all 13
gate groups; `analysis/asset_verification.json` records every asset identity
check; `analysis/preflight.json` records the 21 pre-training checks.

Key sizes:

| object | size |
|---|---:|
| candidate keys after filters | 718 |
| distinct root `k1` among candidates | 109 |
| selected `(h_A,h_B)` pairs / root types used | 40 / 26 |
| `Q_A` / `Q_B` / `Q_both` | 280 / 278 / 26 |
| `Q_background` | 500 |
| `U` (training candidate pool) | 7,832 |
| `B0` / `D_A` / `D_B` | 6,930 / 451 / 451 |
| `F_A` / `F_B` | 7,381 / 7,381 |
| evaluable keys A / B | 40 / 40 |
| partials in evaluable `P_h` A / B | 89 / 89 |

Intervention and matching summaries:

| quantity | A | B |
|---|---:|---:|
| median `R_h` | 1.612 | 1.496 |
| fraction `R_h > 1` | 0.975 | 1.000 |
| `R_h` p10 / max | 1.065 / 4.000 | 1.072 / 3.600 |
| new support over `B0` | +1,583 | +1,653 |
| partials gaining support (of 89) | 86 | 86 |
| zero-in-`B0` partials now supported | 12 | 6 |
| opposite-donor support | 1,049 | 1,018 |

`P_A_all ∩ P_B_all` contains 3 partial ids; those are removed from both groups'
`P_h`, as specified. The net support relative to `U` is negative for both groups
(A −1,049, B −1,018) because `F_j = U \ D_other`: the donors of the opposite arm
are removed. The meaningful intervention quantity is therefore the donor
addition over `B0`, reported above.

Matching: donor SMD median/max 0.0489/0.2858; `F` SMD median/max
0.0030/0.0175; `k2` type-count relative differences 0.54 % (`F`) and 1.61 %
(`D`); donor match distance mean/median/max 4.773/4.778/5.867 standardised
units. Query coverage is in §2 of the answers and in `matching_audit.json`.

---

## 2. Formal training

| arm | rows | steps/epoch | updates | wall | GPU-hours | best-M epoch | best M MAE | final M MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A (`F_A`) | 7,381 | 58 | 34,800 | 807.1 s | 0.2242 | 411 | 0.084355 | 0.085300 |
| B (`F_B`) | 7,381 | 58 | 34,800 | 794.9 s | 0.2208 | 437 | 0.086737 | 0.087550 |

Both arms started from the same frozen seed-0 state
`21963b4313…`, used the same `B0` rows and the same donor permutation in every
epoch (600 distinct permutations), and ran the exact historical Recipe B
(413,505 parameters, batch 128, raw-y L1, AdamW, warm-up 500, cosine 1e-3→1e-5,
clip 5). The first arm-B launch failed before any batch because the pool
`res-gpu1` exposes its GPU at ordinal 0 and the command passed `cuda:1`; it was
relaunched unchanged with `cuda:0` (deviation in §6). No checkpoint or training
record came from the failed launch.

---

## 3. Main query results (best-M; final in parentheses)

| group | n | MAE A | MAE B | delta A−B | expected-direction delta | 95 % paired bootstrap | improved fraction |
|---|---:|---:|---:|---:|---:|---|---:|
| `Q_A` | 280 | 0.111704 | 0.115427 | **−0.003723** | d_A = −0.003723 | [−0.013983, +0.006438] | A better 50.0 % |
| `Q_B` | 278 | 0.125819 | 0.133773 | −0.007954 | d_B = **+0.007954** | [−0.000748, +0.017054] | B better 47.5 % |
| `Q_background` | 500 | 0.079884 | 0.086060 | **−0.006176** | d_bg = −0.006176 | [−0.013393, +0.000176] | A better 54.8 % |
| `M` | 1,000 | 0.084355 | 0.086737 | −0.002382 | — | — | A better 52.9 % |
| Valid all | 1,000 | 0.109483 | 0.107486 | +0.001997 | — | — | A better 51.5 % |

`CROSS = (d_A + d_B)/2 = +0.002115`, 95 % CI
`[−0.004436, +0.008838]`. Final checkpoint: `d_A = −0.003894`,
`d_B = +0.006879`, `CROSS = +0.001492`, `d_bg = −0.006041`.

Top-5 removal (largest absolute paired differences per query group):

| checkpoint | d_A after | d_B after | CROSS after |
|---|---:|---:|---:|
| best-M | −0.005260 | +0.002014 | −0.001623 |
| final | −0.005454 | +0.001209 | −0.002122 |

The A-side query advantage survives (indeed grows); the B-side disadvantage is
mostly carried by five molecules; the crossed contrast remains near zero.

Bootstrap diagnostics: 76.3 % of `d_A` replicates negative (A better), 3.3 % of
`d_B` replicates negative (so 96.7 % say A better), and 97.1 % of background
replicates negative. All three intervals include zero. These are molecule-sampling
intervals, not training-randomness intervals.

### Official Valid subgroups (best-M)

| subgroup | n | MAE A | MAE B | delta | note |
|---|---:|---:|---:|---:|---|
| has `H_A`, not `H_B` | 37 | 0.122894 | 0.132038 | A−B = −0.009144 | A better |
| has `H_B`, not `H_A` | 24 | 0.105853 | 0.105005 | B−A = −0.000848 | B negligibly better |
| both | 4 | 0.512642 | 0.455462 | A−B = +0.057180 | 4 molecules only |
| neither | 935 | 0.107320 | 0.105090 | A−B = +0.002231 | B slightly better |

The mechanical `bidirectional_support` flag is true only because both target
subgroup deltas are negative; the B-side effect is 0.00085 on 24 molecules and
carries no substantive weight. `VALID_SUPPORT_INSUFFICIENT` is the honest
annotation. Official Valid overall does not reproduce an A advantage.

---

## 4. Per-key, dose-response and similarity diagnostics

With the ≥5-query-molecule filter (all keys are evaluable):

| group | keys | keys improved (best-M) | share | Spearman R_h vs improvement | final share |
|---|---:|---:|---:|---:|---:|
| `H_A` on `Q_A` | 36 | 20 | 0.556 | 0.093 | 0.583 |
| `H_B` on `Q_B` | 35 | 12 | 0.343 | −0.254 | 0.400 |

For `H_A`, the `R_h`–improvement relation is essentially flat; for `H_B` it is
negative (higher realised B-side donor support does not translate into more B
improvement). This is descriptive: keys share query molecules. The full 40+40
per-key table is `analysis/per_key_metrics.csv`.

Query-molecule general-`k2` similarity difference vs paired improvement
(best-M, Spearman): `Q_A` max-Jaccard 0.113, top-5 0.173; `Q_B` max-Jaccard
−0.009, top-5 0.015. The generic A advantage is therefore not explained by the
(very small) general k2 coverage differences.

Donor/training label distributions (post-hoc only; never used to re-select):

| set | n | mean | median | std |
|---|---:|---:|---:|---:|
| `D_A` | 451 | −0.275 | 0.068 | 1.894 |
| `D_B` | 451 | +0.173 | 0.600 | 1.799 |
| `B0` | 6,930 | 0.062 | 0.500 | 2.048 |
| `F_A` | 7,381 | 0.042 | 0.474 | 2.040 |
| `F_B` | 7,381 | 0.069 | 0.508 | 2.034 |

---

## 5. Decision

Pre-declared checks:

| check | result |
|---|---|
| best-M `d_A ≤ −0.005` | **fail** (−0.003723) |
| best-M `d_B ≤ −0.005` | **fail** (+0.007954) |
| best-M `CROSS ≤ −0.007` | **fail** (+0.002115) |
| CROSS 95 % CI excludes 0 | **fail** (includes 0) |
| both top-5-removed deltas negative | **fail** (`d_B` positive) |
| final `d_A` and `d_B` negative | **fail** (`d_B` positive) |
| intervention and execution checks pass | **pass** |

**Verdict: `GENERIC_DONOR_ADVANTAGE`.** One and the same model (A) is better on
both query groups and on the background; there is no reversal of the target
structure's predictive advantage. The effect is small in absolute terms
(`d_A = -0.0037`, `d_B = +0.0080`, both CIs include zero) and the background
difference is larger than either query difference, which is the signature of a
generic donor-set effect rather than a target-specific one. Annotations:
**`BACKGROUND_IMBALANCE`**
(`|d_bg| = 0.00618 > 0.005`) and **`VALID_SUPPORT_INSUFFICIENT`** (Valid
`H_B`-only subgroup n=24 <30). `VALID_GENERALIZATION_UNSUPPORTED` is not
mechanically triggered because the two Valid target-subgroup deltas are both
negative, but the B-side Valid effect is negligible and underpowered and is not
treated as support.

This verdict says only that, under this intervention, the realised donor swap
produced a generic advantage rather than a crossed, target-specific one. It does
not by itself establish that the structural correspondence is irrelevant: the
donors also differ in their realised property-label distribution and in their
radius-2 type inventory, and the intervention is one seed / one model.

Interpretation of the failure to cross: the A donors carry the `H_A` partial
support and the B donors carry the `H_B` support, but A is better even on `Q_B`
and on molecules containing no `H_union` key at all. That is incompatible with a
mechanism in which the benefit tracks the supervised partial environments. The
most parsimonious account is a generic training-set effect (label level /
composition) plus, possibly, the residual structural inventory difference. A
target-specific composition operator is not supported by these data.

Boundary: bootstrap intervals quantify molecule sampling, not training
randomness; one seed, one SSL encoder, one donor pairing. `Q_A`/`Q_B` are new
structural holdouts but not blind; their graphs and possibly their labels were
seen in earlier rounds. The frozen SSL encoder saw all unlabelled graphs. Per-key
results share molecules. Official Test was never read, predicted or evaluated.

---

## 6. Execution, resources and deviations

* Formal wall clock from the build launch (20:27:57) to the end of prediction
  freeze (20:52:56): **24 min 59 s**. Including analysis/report: under the
  45–60 min target.
* GPU: A 0.2242 + B 0.2208 + freeze 0.0012 = **0.4462 A100 GPU-hours**
  (37 % of the 1.2 budget). Two formal supervised runs only (one per GPU,
  parallel).
* CPU structural search: 1.77 s; total structural build 5.8 s; preflight 0.7 s.
* Deviations:
  1. the first B launch used `--device cuda:1` under pool `res-gpu1` and failed
     at `model.to(device)` before any batch (invalid device ordinal). It was
     relaunched as `cst-B2` with `cuda:0`. No checkpoint, batch or training
     record came from the failed launch;
  2. a log-line variable-shadowing bug in `cst_evaluate.analyze` was found in a
     pre-result dry run and fixed (commit `9f0dfccf`); no threshold, metric,
     decision rule or data set changed. Training ran at commit `64e1b11`;
     freeze/analysis at `9f0dfccf`;
  3. two remote deploys were blocked by untracked duplicates of already-committed
     artefacts; every duplicate was hash-compared with the committed local copy
     before removal;
  4. the first manifest aggregation mistakenly counted
     `labels_read_during_freeze=False` as a failed check; corrected without any
     change to the underlying checks.
* Anything that is a scientific deviation: **none**.

---

## 7. Artefacts

`tracks/structural-sufficiency/crossed_structural_supervision_transfer_v0/`

| artefact | content |
|---|---|
| `PROTOCOL.md` | frozen design, definitions, gates, training, statistics, decision rule |
| `configs/cst_v0.json` | machine-readable constants and thresholds |
| `analysis/asset_verification.json` | keys/support/v0-partial/labels/SSL identity checks |
| `analysis/feasibility_attempts.json`, `analysis/selected_gates.json` | every attempt and every §7 gate |
| `analysis/crossed_definitions.json`, `analysis/crossed_sets.npz` | `H_A`/`H_B`, `P_h`, `Q_A`/`Q_B`/`Q_background`, `U`, `B0`, donors, `F_A`/`F_B` |
| `analysis/donor_pairs.csv` | 451 donor pairs in matching order |
| `analysis/support_audit.json`, `analysis/matching_audit.json` | intervention, SMD, type inventories, query coverage, per-key support |
| `analysis/query_coverage.npz` | per-query-molecule coverage metrics |
| `analysis/preflight.json` | asset, initial-state and 600-epoch schedule checks |
| `analysis/predictions_freeze.json`, `analysis/predictions/*.npz` | frozen aligned predictions + checkpoint hashes |
| `analysis/analysis.json`, `analysis/main_metrics.csv`, `analysis/per_key_metrics.csv` | evaluation and statistics |
| `analysis/checks.json`, `analysis/run_manifest.json`, `analysis/rr_jobs.json` | execution checks, provenance, resource use |
| `analysis/deviations.json` | execution deviations |
| `runs/A_s0/*`, `runs/B_s0/*` | training records + best-M/final checkpoints |
| `code/cst_*.py`, `tests/test_cst.py` | reproducible implementation + 10 CPU tests |

Historical large caches are not re-committed; every reused asset is referenced
read-only by hash.

Execution: host `res` (`a100-2`), driver 550.163.01, torch 2.5.1+cu124.
Code/design commit: `efda09c6`. CPU-feasibility + preflight commit: `64e1b11`.
Analysis fix: `9f0dfccf`. Artifact commit (runs, predictions, analyses, checks,
manifest, this report): `e59227c0`. The final provenance commit adds
this note; see `git log` for its SHA.

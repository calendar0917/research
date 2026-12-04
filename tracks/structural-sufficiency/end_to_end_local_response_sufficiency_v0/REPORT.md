# REPORT — end_to_end_local_response_sufficiency_v0

- Round: `tracks/structural-sufficiency/end_to_end_local_response_sufficiency_v0/`
- Protocol: `PROTOCOL.md` (frozen in commit `2a64051a8f78ab1140537443cde632ac90463476`)
- Check/infrastructure fix commit: `6094f30f0b857e262ddc4db928ac9cbc6213b321`
- Formal training commit: **`693c16ab459477eac46974c75558bf9e7327c7cd`**
- Execution regime: `res` / `a100-2`, A100-SXM4-40GB ×2, driver 550.163.01,
  torch 2.5.1+cu124, process backend. Part A on `res-gpu0`, checks on
  `res-gpu1`; Part B on both GPUs (E128/E4-CLEAN/RAW128 on GPU0,
  E4/RAW4 on GPU1). GPU0 was shared throughout with unrelated external
  processes; this inflated wall-derived GPU hours (§7).
- Data: isolated MolLipo Train/Valid cache (sha256 `f737da46…`), Train 3360 /
  Valid 420, Train 90,514 / Valid 11,467 real root atoms. **Official Test was
  never constructed, read or evaluated.** Every record has
  `test_accessed=false`.
- Frozen encoder (Part A): GX-EGO2-s0 final checkpoint (sha256 `3d6a4d2b…`),
  eval, no gradient. Shared root-state cache used read-only.
- Seven new formal units: Part A `SN-V`, `SN-Q` (120 epochs, frozen
  representation); Part B `E128`, `E4`, `E4-CLEAN`, `RAW4`, `RAW128`
  (360 epochs, end-to-end GX-EGO2). Historical `SN`, `SN-D` and GX-EGO2 were
  replayed, never retrained.

**One-sentence conclusion.** In the frozen K=4 representation the D gain is
carried redundantly by the second moment V (+0.0321) and the learned pooling Q
(+0.0380), with no resolved V-vs-Q difference and strongly sub-additive joint
gain (interaction −0.0346); end to end, E128 does **not** recover the historical
GX-EGO2 strong coordinates (`STRONG_REFERENCE_NOT_RECOVERED`), the planned E4
(FULL reader) stays within 0.020 of E128 but is also weak in absolute terms,
deleting the reader's 42 Global descriptors at K=4/SN-D produces a large gain
(E4-CLEAN final 0.5657 / Last20 0.5640, better than the historical GX-EGO2),
and removing the inherited derived local descriptors costs +0.0761 Final /
+0.0757 Last20 under the same K=4/SN-D condition (RAW4 0.6418, RAW128 0.6346;
the K=128 difference is unresolved and both RAW arms are weak in absolute
terms).

---

## 1. Part A — frozen representation, K=4, V/Q decomposition

All four arms use the identical frozen GX-EGO2 root states, the previous
round's `MaskedCommonReader` (556 inputs, 124,161 parameters), the same
orthonormal projection `W ∈ R^{4×128}`, the same initial parameters
(`10b07f27…`), and the same 120-epoch batch order (`c7c3c973…`). Only the
pre-predictor block mask differs. Historical SN and SN-D were replayed from
their committed checkpoints: metrics match to 0, predictions to ≤ 3.2 × 10⁻⁶
raw, row ids identical (`analysis/part_a_reference.json`,
`analysis/part_a_post.json`).

| Arm | Enabled blocks | Train@final | Best Valid (epoch) | Final Valid | Last20 Valid | ΔFinal vs SN-D | GPU h |
|---|---|---:|---:|---:|---:|---:|---:|
| SN (historical) | S,M,size | 0.331278 | 0.667176 (61) | 0.669415 | 0.669207 | +0.035547 | 0.02102 |
| **SN-V (new)** | S,M,V,size | 0.295633 | 0.635540 (103) | 0.637332 | 0.637074 | +0.003463 | 0.02102 |
| **SN-Q (new)** | S,M,Q,size | 0.293417 | 0.622538 (48) | 0.631389 | 0.631151 | −0.002479 | 0.02161 |
| SN-D (historical) | S,M,V,Q,size | 0.283624 | 0.627292 (19) | 0.633868 | 0.633669 | 0 | 0.02102 |

Paired per-Valid-row bootstrap, 2000 resamples, seed 1703; Δ = R(first) −
R(second), positive = the second arm has lower Final RMSE:

| Comparison | Δ Final | 95% CI | P(Δ>0) | Reading |
|---|---:|---|---:|---|
| SN vs SN-V | +0.032083 | [+0.017258, +0.047333] | 1.000 | V gain clear |
| SN vs SN-Q | +0.038026 | [+0.020033, +0.055621] | 1.000 | Q gain clear |
| SN-V vs SN-D | +0.003463 | [−0.007966, +0.015640] | 0.716 | adding Q on top of V unresolved |
| SN-Q vs SN-D | −0.002479 | [−0.009173, +0.004589] | 0.236 | adding V on top of Q unresolved |
| SN-V vs SN-Q | +0.005943 | [−0.006264, +0.017715] | 0.826 | V vs Q unresolved |

Empirical gain accounting (Final / Last20, positive = lower RMSE than SN):
V alone **0.032083 / 0.032132**; Q alone **0.038026 / 0.038056**; joint D
**0.035547 / 0.035537**. The interaction is

`I = (R_SN-Q − R_SN-D) − (R_SN − R_SN-V) = −0.034563`, 95% CI
**[−0.050035, −0.019442]**, P(I>0)=0.0. This is a descriptive contrast of
empirical gains, not a causal interaction: V and Q largely overlap in what
they add, and neither dominates at the resolved level.

Flags against SN-D (Final and Last20 both within +0.020):
**SN-V `WITHIN_PRACTICAL_MARGIN`** (+0.003463 / +0.003405) and
**SN-Q `WITHIN_PRACTICAL_MARGIN`** (−0.002479 / −0.002519). This is a
point-estimate tolerance, not a statistical equivalence claim.

**Q1 answer.** Neither V nor Q alone is the unique carrier. Each individually
recovers almost all of D's gain (V 0.0321, Q 0.0380, D 0.0355), Q is no worse
than V at the point estimate, and the joint gain is strongly sub-additive
(interaction −0.0346, CI entirely negative). Adding V to Q or Q to V is not
resolved from zero.

## 2. Part B — end-to-end GX-EGO2, five units

All five arms use the original radius-2-ego GINE (340,485 encoder parameters),
the historical seed-0 untrained encoder (`c95e551d…`) and reader
(`2d15bc42…`), a trainable K×128 unbiased projection initialised from the
nested orthonormal matrix, K=4 zero-padded to 128, the same 556-input
CommonReader (123,649 parameters), and the Rf recipe (360 epochs, batch 128,
identical 360-epoch batch order `85582e73…`). Only input whitelist, K and
reader mask differ.

| Arm | Input | K | Reader | Train@final | Best Valid (epoch) | Final Valid | Last20 Valid | GPU h |
|---|---|---:|---|---:|---:|---:|---:|---:|
| E128 | INHERITED (60+13=73) | 128 | FULL | 0.112594 | 0.621958 (285) | 0.630520 | 0.629621 | 0.3957 |
| E4 | INHERITED (73) | 4 | FULL | 0.104264 | 0.614291 (93) | 0.646663 | 0.644222 | 0.2108 |
| E4-CLEAN | INHERITED (73) | 4 | SN-D | 0.114317 | 0.551457 (281) | 0.565739 | 0.564007 | 0.4046 |
| RAW4 | RAW (28+5=33) | 4 | SN-D | 0.131159 | 0.609289 (134) | 0.641820 | 0.639754 | 0.2067 |
| RAW128 | RAW (33) | 128 | SN-D | 0.147708 | 0.609238 (171) | 0.634578 | 0.632274 | 0.3960 |

Parameters: K=128 arms 480,518 (encoder 340,485 + reader 123,649 + W 16,384);
K=4 arms 464,646 (encoder + reader + W 512). All five share the same encoder
initial state, reader parameter initial state and nested projection rows
(`analysis/checks_pretrain.json`, check 5).

Fixed comparisons (paired per-row bootstrap, 2000, seed 1703). Δ is
**candidate − reference** for Final/Last20/Best (positive = candidate has
higher RMSE, i.e. a loss); the CI is the paired Final difference.

| Candidate vs reference | ΔFinal | ΔLast20 | ΔBest | Final 95% CI | Flag | CI excludes 0? | CI contains >0.020 loss? |
|---|---:|---:|---:|---|---|---|---|
| E4 vs E128 | +0.016143 | +0.014601 | −0.007667 | [−0.024348, +0.057169] | `WITHIN_PRACTICAL_MARGIN` | no | **yes** |
| E4-CLEAN vs E4 | **−0.080925** | **−0.080216** | −0.062835 | [−0.134179, −0.033564] | `WITHIN_PRACTICAL_MARGIN` | yes (negative) | no |
| RAW4 vs E4-CLEAN | **+0.076081** | **+0.075748** | +0.057832 | [+0.016131, +0.137424] | `OBSERVED_PERFORMANCE_LOSS` | yes (positive) | yes |
| RAW4 vs RAW128 | +0.007241 | +0.007480 | +0.000051 | [−0.039398, +0.053687] | `WITHIN_PRACTICAL_MARGIN` | no | **yes** |
| RAW4 vs E128 | +0.011300 | +0.010133 | −0.012670 | [−0.048118, +0.066253] | `WITHIN_PRACTICAL_MARGIN` | no | **yes** |
| RAW128 vs E128 | +0.004058 | +0.002653 | −0.012721 | [−0.028996, +0.035485] | `WITHIN_PRACTICAL_MARGIN` | no | **yes** |

Optional scaffold-cluster bootstrap: all 420 Valid molecules have distinct
Bemis–Murcko scaffolds (420 singleton clusters), so it reduces to the row
bootstrap; values are in `analysis/bootstrap_scaffold.json`. The primary CIs
above are the required per-row ones.

### 2.1 Strong-model reference

Historical GX-EGO2: Best 0.588001, Final 0.605781, Last20 0.603320. Practical
Final/Last20 coordinates: ≤ 0.625781 / ≤ 0.623320. Best-vs-0.600 is
descriptive only.

| Arm | Final | Last20 | Best | Final/Last20 at strong coordinates? | Best ≤0.600? | ΔBest vs GX | ΔFinal vs GX | ΔLast20 vs GX |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| E128 | 0.630520 | 0.629621 | 0.621958 | **no** | no | +0.033957 | +0.024739 | +0.026301 |
| E4 | 0.646663 | 0.644222 | 0.614291 | no | no | +0.026290 | +0.040882 | +0.040902 |
| E4-CLEAN | **0.565739** | **0.564007** | **0.551457** | **yes** | **yes** | −0.036544 | −0.040042 | −0.039314 |
| RAW4 | 0.641820 | 0.639754 | 0.609289 | no | no | +0.021287 | +0.036039 | +0.036434 |
| RAW128 | 0.634578 | 0.632274 | 0.609238 | no | no | +0.021236 | +0.028797 | +0.028954 |

**E128 flag: `STRONG_REFERENCE_NOT_RECOVERED`.** E128 misses the Final
coordinate by 0.004739 and the Last20 coordinate by 0.006301; its Best is
0.6220, not below 0.600. E4-CLEAN is an independent low-dimensional observation
at the historical strong coordinates despite E128 failing; it is not evidence
that E128 recovered.

### 2.2 Curves and optimisation

`analysis/training_curves.png` and
`analysis/training_curves_part_b_detail.png`; per-arm `results/<arm>/curve.csv`.
All arms overfit Train (0.10–0.15) relative to Valid (0.56–0.65). E128 improves
slowly and peaks at epoch 285; E4 peaks at 93 and then degrades; E4-CLEAN is
stable near 0.56 over its last 100 epochs; RAW4 peaks at 134 and degrades;
RAW128 peaks at 171. The E4/E128 Best values are better than their finals by
0.02–0.04, so Best and Final tell different stories; Final/Last20 are the
primary metrics.

## 3. RAW input whitelist and locality

Actual audited widths (from the checkpoint, not comments): `node_proj` =
128×60 (51 atom features + 9 scalars), `edge_proj` = 128×13. RAW keeps only:

| Field | Source | Actual dim | INHERITED | RAW | Reason |
|---|---|---:|---|---|---|
| atom_type | raw atom_class (element × aromatic) | 16 | ✓ | ✓ | whitelisted raw chemical label |
| formal_charge | raw atom_charge index | 6 | ✓ | ✓ | whitelisted raw chemical label |
| n_hydrogens | raw atom_h index | 6 | ✓ | ✓ | whitelisted raw chemical label |
| degree | physical-bond graph | 6 | ✓ | — | derived; exact zero |
| in_ring | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| min_ring_size | physical-bond graph | 7 | ✓ | — | derived; exact zero |
| ring_bond_count_over_4 | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| ring_bond_fraction | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| incident_bond_class_fraction | raw edge_class aggregation | 5 | ✓ | — | derived (incident class fractions); exact zero |
| is_terminal | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| is_fused_or_spiro | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| 9 atom scalars (`log1p_n_d2`, `log1p_n_paths2`, `closure_ratio`, `log1p_degree`, `in_ring`, `min_ring_size_over_8`, `ring_bond_count_over_4`, `is_terminal`, `is_fused_or_spiro`) | graph/path statistics | 9 | ✓ | — | standardised then exact zero |
| bond_class | raw edge_class | 5 | ✓ | ✓ | raw physical bond type |
| is_ring | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| exactly_one_endpoint_in_ring | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| both_endpoints_in_ring | physical-bond graph | 1 | ✓ | — | derived; exact zero |
| stereo | raw edge_stereo | 5 | ✓ | — | not in whitelist; exact zero |

RAW enabled node/edge columns: 28 / 5 (33 total). INHERITED: 60 / 13 (73).
The full machine-readable table is `analysis/raw_input_audit.{csv,json}`.

RAW checks, all PASS (`analysis/checks_pretrain.json`, `checks_post.json`,
`checks_post_global.json`):
- R1 actual `node_proj`/`edge_proj` input widths audited (60/13).
- R2 every non-whitelist column is exactly zero at the encoder input; enabled
  columns are nonzero.
- R3 randomising all deleted descriptors changes the RAW root state and
  prediction by exactly 0; E4-CLEAN changes (the test detects the difference).
- R4 adding an outside-ego bond and changing an outside-ego atom leaves the
  target root's eval state unchanged (0.0); changing an atom inside its ball
  moves it (0.1286). The target ego's node set and induced bonds were verified
  unchanged.
- R5 an exact root-preserving labelled isomorphism over the whitelist labels
  and topology (two different molecules) gives root states differing by 0.0;
  repeat noise 0.0.
- R6 NaN Global leaves both the encoder root states and RAW predictions
  unchanged; the reader Global block is exactly zero. After training, the same
  re-validation passes on both RAW checkpoints.
- E4-CLEAN at its trained checkpoint: Global block exactly zero; NaN/random
  Global changes predictions by 0.0; the encoder root state is unchanged.
  E4 (FULL) is sensitive to the same perturbation (NaN non-finite, random
  Δ=747), so the invariance test is discriminating.

Aromaticity and hydrogen count are explicit allowed raw labels; this round's
locality is relative to them, not a claim that they are derivable from an
unlabelled adjacency matrix.

## 4. Correctness checks

`analysis/checks_pretrain.json` (remote GPU, commit `6094f30f`, 2.4 s): **15/15
groups PASS**.

1. Data identity: isolated cache sha256 `f737da46…`, Train/Valid 3360/420,
   root atoms 90,514/11,467, exact split set `{train,valid}`, no Test-like key;
   360-epoch batch order `85582e73…` reproduced.
2. Encoder: 340,485 parameters; encoder state `c95e551d…` and reader state
   (without the protocol mask buffer) `2d15bc42…`, both equal to the historical
   seed-0 initial states; parameter shapes equal the GX checkpoint; radius-2
   balls and induced edge sets verified molecule by molecule.
3. Mapping: root rows are exactly one per real atom; physical-bond gather equals
   the explicit reference; every directed ego edge maps to a real physical bond
   with the correct endpoints.
4. K=4: `z` is (N,4), reader input leading 4 columns equal `W h`, the remaining
   124 are exact zero; a scale-10 null-space perturbation leaves z by ≤1e-5 and
   the prediction by ≤1e-4. K=128: z is (N,128), reader input is the projection,
   W orthonormal.
5. Nested initialisation: K=4 W equals rows `[:4]` of K=128 W and of the
   deterministic orthonormal matrix; all arms share encoder and reader
   parameter initial states; RAW4/RAW128 masks and initial states equal.
6. Global: exact-zero disabled block; SN-D arms invariant to NaN/random Global
   (0.0); FULL arms change. Q is enabled in SN-D, as specified.
7. Gradients: finite for encoder/W/reader in all five arms; encoder gradients
   nonzero and encoder/W/reader parameters update.
8. Root-only BN: batch statistics equal the root-row formula exactly; running
   mean update matches; the call path passes one unique root row per atom at
   all five layers.
9. Shared dropout: p=0.10, inverted scale 0.9, one mask per physical atom,
   identical rows for all ego copies of the same atom.
10. Eval independence: root-state difference 2.1e-7 between a 3-molecule and an
    8-molecule batch; the small prediction difference (4.9e-4) is float32
    readout summation reassociation, reported separately.
11. Historical GX-EGO2 replay: Final Valid 0.6057809892 vs 0.6057809881
    (Δ 1.13e-9); stored predictions max diff 7.9e-7; row ids identical.
12. Part A historical replay: SN/SN-D metrics exact; predictions ≤3.2e-6 raw;
    init parameter hash `10b07f27…`; 120-epoch batch order `c7c3c973…`.

`analysis/checks_post.json` (local CPU replay, 27.9 s): **2/2 PASS**. Every
Part B final checkpoint replays its stored Train/Valid predictions (max raw
difference ≤1.45e-6; RMSE difference ≤3.0e-8; row ids identical). RAW deleted-
descriptor invariance and NaN-Global invariance are 0.0 on both trained RAW
checkpoints. `checks_post_global.json` adds the trained E4-CLEAN/E4 Global
discrimination above.

## 5. Cost and run ledger

`analysis/runs.json`; `rr` run ids and commits are recorded there.

| Item | Recorded wall-derived A100·h |
|---|---:|
| Part A SN-V + SN-Q | 0.0426 |
| Part A timing precheck | 0.00039 |
| Part B timing precheck | 0.00096 |
| Part B E128 | 0.3957 |
| Part B E4 | 0.2108 |
| Part B E4-CLEAN | 0.4046 |
| Part B RAW4 | 0.2067 |
| Part B RAW128 | 0.3960 |
| Formal units total | **1.6564** |
| Two failed check/training starts (~19 s + 22 s) | ~0.0114 |
| **Recorded total** | **~1.669** |

Budget: target 1.25, hard 1.65 A100·h. **The recorded total is ~0.019 A100·h
above the hard cap.** GPU0 was shared with unrelated external processes for the
whole Part B window (nvidia-smi showed other allocations and 99% utilization);
GPU1 was effectively exclusive. No unit was shortened, no epoch reduced, no
data/width/seed changed, and no extra arm was run. If exclusive-GPU time is
approximated by the GPU1-like epoch rate, the five Part B units would be about
1.05 A100·h; the recorded wall-derived accounting is the conservative figure
reported above. Wall clock: Part A job 2.9 min; checks 0.5 min; B0 72.2 min
(E128 → E4-CLEAN → RAW128); B1 25.4 min (E4 → RAW4); post replay 0.6 min CPU.
The single-GPU wall hard limit (100 min) was respected; the two-GPU 60 min
target was missed (72 min) because of the external GPU0 contention.

Part A made one implementation failure (the fresh remote checkout lacked the
git-ignored historical `final_predictions.npz`; the read-only files were
restored from the pre-deploy backup). Part B checks made one implementation
failure (check models were on CPU while batches were on CUDA; models were moved
to the device). Both were fixed and rerun; no scientific definition changed.
The remote pre-deploy untracked directories were moved to
`/home/hxy/cy/remote_untracked_backup_els_v0_20261204T045101Z` and
`/home/hxy/cy/remote_untracked_backup_els_v0_partA_20261204T050209Z`; no tracked
historical file was modified.

## 6. Fixed interpretation

- E128 does not reach the historical strong Final/Last20 coordinates
  (`STRONG_REFERENCE_NOT_RECOVERED`); all Part B comparisons are within a
  protocol whose FULL-reader control is itself weaker than the historical
  GX-EGO2.
- E4 vs E128: Final +0.0161 / Last20 +0.0146, within the 0.020 point band, but
  the CI [−0.0243, +0.0572] is unresolved and includes losses above 0.020.
  E4 also has the better Best (0.6143 vs 0.6220). This is a relative
  low-dimensional signal, not a demonstration that K=4 maintains strong
  absolute performance under the FULL reader.
- E4-CLEAN vs E4: deleting the reader Global block is associated with a large
  **gain** (−0.0809 Final, −0.0802 Last20; CI entirely negative), not a cost.
  This is a K=4, inherited-input result. There is no E128-CLEAN arm, so the
  K×Global interaction is not separated and the E4-CLEAN vs E128 difference
  (E4-CLEAN is also much better) cannot be attributed to K or Global alone.
- E4-CLEAN reaches the strong coordinates independently (Final 0.5657, Last20
  0.5640, Best 0.5515, all better than historical GX). This is reported as an
  independent observation; it does not retroactively make E128 a recovered
  strong model.
- RAW4 vs E4-CLEAN: removing the inherited derived local descriptors at the
  same K=4 and reader costs +0.0761 Final / +0.0757 Last20
  (`OBSERVED_PERFORMANCE_LOSS`; CI [+0.0161, +0.1374], entirely positive).
- RAW4 vs RAW128: the K=4 vs K=128 difference under RAW is +0.0072 Final /
  +0.0075 Last20, within the 0.020 band and unresolved (CI [−0.0394, +0.0537]).
  Both RAW arms are weak in absolute terms (Final 0.6418 / 0.6346, Best
  0.6093 / 0.6092); neither reaches the strong coordinates. This is not
  evidence that raw attributes lack task information, and it does not reject
  all strictly local models. Because RAW128 is also weak, the round does not
  show that four dimensions are the hard constraint for a future
  explicit-structure method; it only shows that this RAW GNN configuration did
  not reach strong performance at either K.
- All 0.020 flags are exploratory point-estimate bands, not equivalence tests;
  the CIs are reported alongside and not superseded by the band.

## 7. Interpretation boundaries

- One training seed (0). No training-repeat stability; all CIs resample Valid
  rows only.
- Official Valid has been used across several diagnostic rounds; this is not an
  independent final generalisation confirmation.
- K=4 performance does not prove 4 is the minimal sufficient dimension, nor
  that the internal computation is simple; learned pooling can expand four
  responses into 128 nonlinear responses.
- V/Q results are not attention, group selection, or a causal decomposition.
- E4-CLEAN is still an inherited-input model: its local inputs include
  molecule-level derived descriptors (e.g. `log1p_n_d2`, `log1p_n_paths2`).
  Removing the reader Global block does not mean the local inputs are
  molecule-local.
- RAW keeps explicit aromaticity, formal charge and hydrogen labels; it is not
  a claim that these labels are derivable from an unlabelled adjacency matrix.
- A strong raw-input GNN would not imply that a message-passing-free
  explicit-structure method can match it; here neither RAW arm is strong, so no
  such inference is made in either direction.
- No cross-dataset universality and no unique chemical meaning of the four
  channels is claimed.
- The recorded GPU cost is wall-derived and includes external GPU0 contention;
  it is an upper bound on exclusive-compute time.

## 8. Direct answers

1. **V and Q gains.** V alone lowers Final RMSE by 0.0321 (CI [+0.0173,+0.0473])
   and Last20 by 0.0321; Q alone by 0.0380 ([+0.0200,+0.0556]) and 0.0381.
   Joint D gives 0.0355 / 0.0355. The empirical interaction is −0.0346
   ([−0.0500,−0.0194]), so the gains overlap strongly; no resolved V-vs-Q
   preference. Both carry most of D's gain; they are not additive.
2. **E128 strong recovery?** No. E128 Best 0.621958, Final 0.630520, Last20
   0.629621; it misses the historical Final coordinate by 0.004739 and the
   Last20 coordinate by 0.006301 and never reaches Best ≤0.600.
   `STRONG_REFERENCE_NOT_RECOVERED`.
3. **End-to-end K=4 performance and compression cost.** Under the FULL reader,
   E4 Final 0.646663 / Last20 0.644222 / Best 0.614291, i.e. +0.0161 Final and
   +0.0146 Last20 vs E128 (within the 0.020 point band; CI [−0.0243,+0.0572]
   unresolved and includes >0.020 losses). Both E4 and E128 are far weaker than
   historical GX-EGO2, so this is only a relative low-dimensional signal. Under
   SN-D, the K=4 arm (E4-CLEAN) is the strongest model of the round.
4. **Deleting reader Global.** At K=4/inherited input it lowers Final by
   0.080925 and Last20 by 0.080216 (CI [−0.1342,−0.0336], entirely negative).
   The cost is negative: a large gain. This is not separated from a possible
   K×Global interaction because no E128-CLEAN arm exists.
5. **What RAW keeps/removes.** Keeps atom type (element × aromatic, 16),
   formal charge (6), hydrogen count (6), and physical bond class
   (SINGLE/DOUBLE/TRIPLE/AROMATIC/UNK, 5); 33 enabled dimensions. Removes all
   degree/ring/terminal/fused/incident-bond statistics, all 9 atom scalars
   (`log1p_n_d2`, `log1p_n_paths2`, `closure_ratio`, …), stereo, all other
   non-whitelist bond columns, and the reader's 42 Global descriptors. It does
   not recompute derived statistics inside the truncated ego.
6. **RAW locality checks.** Passed before and after training: exact-zero
   non-whitelist columns; deleted-descriptor perturbation changes root state and
   prediction by 0.0; outside-ego feature+topology change leaves the target
   root state at 0.0 while an inside-ball change moves it; exact root-preserving
   whitelist isomorphism gives 0.0 difference; NaN Global is invariant and the
   Global block is exactly zero; checkpoint replay passes. Tolerances are
   documented in `checks_pretrain.json` / `checks_post.json`.
7. **RAW4/RAW128 performance.** RAW4 Best 0.609289, Final 0.641820, Last20
   0.639754. RAW128 Best 0.609238, Final 0.634578, Last20 0.632274. Neither
   reaches the strong Final/Last20 coordinates; both are weak in absolute terms.
8. **Cost of removing derived local input at K=4/SN-D.** RAW4 − E4-CLEAN:
   +0.076081 Final, +0.075748 Last20, +0.057832 Best; Final CI
   [+0.016131,+0.137424]. `OBSERVED_PERFORMANCE_LOSS`.
9. **Positive signals / unresolved.** Positive: V and Q each carry most of D's
   gain; K=4 with SN-D (E4-CLEAN) reaches the strong coordinates and deleting
   Global is a large gain; RAW locality is verified. Unresolved: V vs Q and the
   V+Q interaction; E4 vs E128 (point within band, CI includes >0.020 loss and
   zero); RAW4 vs RAW128 (within band, CI unresolved); K×Global interaction
   (no E128-CLEAN); absolute strong recovery of E128 (not recovered). The RAW
   configuration does not show strong performance at either K.
10. **Cost / unfinished / limits.** All seven formal units completed; no missing
    unit. Recorded wall-derived cost ~1.669 A100·h including prechecks and the
    two failed starts, ~0.019 above the 1.65 hard cap because GPU0 was shared
    with external processes; Part A 0.0426 A100·h, Part B formal 1.6138 A100·h.
    B0 wall 72.2 min, single-GPU hard limit respected, two-GPU 60 min target
    missed. Post replay ran locally on CPU. Limits: one seed; Valid reused;
    no E128-CLEAN; K=4 is not proven minimal; V/Q is not a causal mechanism;
    RAW retains allowed chemical labels; no explicit-structure method was
    tested; no cross-dataset claim.

## 9. Artifacts

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml / run_remote.sh
code/els_common.py    constants, masks, whitelist audit, identity/IO
     els_part_a.py    SN-V/SN-Q construction, 120-epoch loop, historical replay
     els_part_b.py    end-to-end GX-EGO2 + projection + masked reader, Rf loop
     els_checks.py    15 common/RAW pre-training groups + post replay
     els_run.py       parta / checks / train-b / post / analyze CLI
     els_analyze.py   main tables, paired bootstrap, interaction, flags, curves
tests/test_els_masks.py                         7 passed (data-free)
analysis/checks_pretrain.json, checks_summary_pretrain.json   15/15 PASS
analysis/checks_post.json, checks_post_global.json             post replay PASS
analysis/part_a_reference.json, part_a_post.json               historical/new replay
analysis/part_a_metrics.json / part_a_main_metrics.csv
analysis/part_b_metrics.json / part_b_main_metrics.csv
analysis/part_a_comparisons.csv, part_b_comparisons.csv
analysis/bootstrap.json, bootstrap_scaffold.json
analysis/decision.json, summary.json, runs.json
analysis/raw_input_audit.csv / .json
analysis/timing_part_a.json, timing_part_b.json
analysis/training_curves.png, training_curves_part_b_detail.png
results/<arm>/  run.json, trajectory.json, curve.csv,
                checkpoint_final.pt, checkpoint_best_val.pt,
                final_predictions.npz, best_predictions.npz (npz git-ignored)
```

Formal training commit: `693c16ab459477eac46974c75558bf9e7327c7cd`.

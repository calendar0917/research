# REPORT — low_dimensional_readout_decomposition_v0

- Round: `tracks/structural-sufficiency/low_dimensional_readout_decomposition_v0/`
- Protocol: `PROTOCOL.md` (frozen before the formal run; machine constants
  `configs/experiment.yaml`)
- Protocol commit: `49eac0704aa38f579179dfc98f90d783a948029b`
- Check-fix commits (implementation/tolerance only, no recipe change):
  `457af9ada380` (null-space basis to device), `2fc5fd90d53a` (checks 5/7
  tolerances anchored to the GPU repeat-call noise floor)
- Formal training commit: **`2fc5fd90d53a`** — rr run
  `ldr-v0-all-20261204-115648-4bc4469c` (successful, exit 0)
- Activation-analysis commit: **`db02d4c815c7`** — rr run
  `ldr-v0-activation-20261204-120800-632b22a3` (CPU, re-ran the descriptive A4
  analysis after adding the exact pairwise-distinctness check; no training)
- Execution regime: `res` / `a100-2`, A100-SXM4-40GB ×2
  (`CUDA_VISIBLE_DEVICES=0`), driver 550.163.01, torch 2.5.1+cu124, process
  backend (`analysis/runs.json`)
- Data: MolLipo Official Train 3360 / Valid 420, Train 90,514 / Valid 11,467
  real root atoms; only the inherited isolated cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46…`). **Official Test was never constructed, read or
  evaluated** (every record `test_accessed=false`).
- Frozen encoder: `structural_encoder_bottleneck_v0/results/GX_EGO2_s0/checkpoint_final.pt`
  (sha256 `3d6a4d2b…`, epoch 360), 464,134 parameters, eval mode, no gradient;
  encoder state sha256 `234c93b7…` and BN buffers `93602d7b…` unchanged before
  and after the run.
- Shared root-state cache: the previous round's cache, used read-only and not
  rebuilt; in the formal run the npz file sha256 `b2c44297…` matched its
  manifest byte-for-byte. The protocol's pre-run cache-identity note referred
  to a locally pulled copy from a different caching pass; identity of the
  cached states is established by re-encoding and by the two historical
  readout reproductions below.
- Actual GPU cost: five formal units **0.104918 A100·h**; successful round
  incl. checks/timing **0.107505 A100·h**; incl. two failed check iterations
  **0.122505 A100·h**; job wall clock **8.57 min** (target 0.15 h / 20 min,
  hard cap 0.25 h). Activation analysis: 25.1 s CPU.

**One-sentence conclusion.** In the same frozen representation and matched
556-input `CommonReader`, removing the second-moment/learned-pooling block
(D) costs **+0.0355** Final Valid RMSE when the 42 global descriptors are
absent and **+0.0232** when they are present (both CIs above 0), while removing
the globals costs **+0.0232** without D but only **+0.0109** with D: SN-D
(no globals) stays within the pre-set 0.020 exploratory margin of FULL and of
historical A4, and the global-free readout retains most of A4's performance,
whereas pure sum (S) and sum+mean+size (SN) do not; FULL reproduces A4 almost
bit-for-bit (Final Δ = 1.3 × 10⁻⁹).

---

## 1. Main table (five formal units, seed 0, 120 epochs, identical batch order)

| Arm | Enabled blocks | Train RMSE@final | Best Valid (epoch) | Final Valid | Last20 Valid | ΔFinal vs FULL | ΔLast20 vs FULL | Flag | GPU time |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| **FULL** | S,M,V,Q,G,size | 0.252820 | 0.617037 (19) | 0.623016 | 0.622350 | 0 | 0 | `WITHIN_PRACTICAL_MARGIN` | 1.24 min |
| **S** | S | 0.344750 | 0.679421 (84) | 0.681196 | 0.680929 | **+0.058180** | **+0.058578** | `OBSERVED_READOUT_LOSS` | 1.26 min |
| **SN** | S,M,size | 0.331278 | 0.667176 (61) | 0.669415 | 0.669207 | **+0.046398** | **+0.046856** | `OBSERVED_READOUT_LOSS` | 1.26 min |
| **SN-D** | S,M,V,Q,size | 0.283624 | 0.627292 (19) | 0.633868 | 0.633669 | **+0.010852** | **+0.011319** | `WITHIN_PRACTICAL_MARGIN` | 1.26 min |
| **SN-G** | S,M,G,size | 0.296655 | 0.643307 (61) | 0.646256 | 0.645933 | **+0.023240** | **+0.023582** | `OBSERVED_READOUT_LOSS` | 1.27 min |

All five arms: K=4, 124,161 parameters, 556-dimensional predictor input,
bit-identical projection and reader parameter initial states
(`10b07f27…`), same 120-epoch batch-order hash `c7c3c973…`. Only the block mask
differs. Machine-readable: `analysis/main_metrics.csv` / `.json`.

Gap to the original GX-EGO2 final 0.605781:

| Arm | Final − 0.605781 |
|---|---:|
| FULL | +0.017235 |
| S | +0.075415 |
| SN | +0.063634 |
| SN-D | +0.028087 |
| SN-G | +0.040475 |

FULL is *not* a recovered strong baseline: it remains **+0.0172** worse than
the original GX-EGO2 final, so all comparisons below are within this round's
matched, slightly weaker readout protocol.

## 2. The six required comparisons and the D×G interaction

Paired per-Valid-row bootstrap, 2000 resamples, seed 1703, metric = Final
raw-target RMSE difference. Positive = the second arm has lower RMSE (i.e. the
listed gain). `analysis/comparisons.csv` / `.json`, `analysis/bootstrap.*`.

| Comparison | Point Δ | 95% CI | P(Δ>0) | Reading |
|---|---:|---|---:|---|
| **S vs SN** (scale/size gain) | +0.011782 | [+0.001339, +0.022210] | 0.986 | small but consistently positive |
| **SN vs SN-D** (D gain, no Global) | +0.035547 | [+0.017348, +0.053270] | 1.000 | clear |
| **SN-G vs FULL** (D gain, with Global) | +0.023240 | [+0.003348, +0.043488] | 0.992 | positive |
| **SN vs SN-G** (Global gain, no D) | +0.023159 | [+0.008268, +0.038614] | 1.000 | positive |
| **SN-D vs FULL** (Global gain, with D) | +0.010852 | [−0.002012, +0.024303] | 0.943 | CI includes 0 |
| **S vs FULL** (total readout gain) | +0.058180 | [+0.031099, +0.084067] | 1.000 | clear |

Interaction
`I = (R_SN-G − R_FULL) − (R_SN − R_SN-D) = −0.012307`,
95% CI **[−0.024588, +0.000461]**, P(I>0)=0.0315.
The empirical D gain is therefore *not smaller* when Global is present; the
point estimate is slightly larger without Global, but the difference is not
resolved at 95% (the CI almost touches 0). This is a descriptive contrast of
empirical gains, not a causal interaction mechanism.

Descriptive accounting of the total S→FULL gap (not additive, not a variance
decomposition): SN recovers 20.3% of it, SN-G 60.1%, SN-D 81.3% at the point
estimate.

## 3. Fixed-rule flags and the FULL reference check

`WITHIN_PRACTICAL_MARGIN` requires Final **and** Last20 not worse than FULL by
more than 0.020 (exploratory point-estimate band, not an equivalence test):
**SN-D** qualifies; **S**, **SN** and **SN-G** do not (SN-G misses by 0.0032
Final / 0.0036 Last20, with a CI vs FULL that excludes 0). FULL is the
reference.

FULL vs historical A4: Final 0.6230164733 vs 0.6230164720 (Δ **1.3 × 10⁻⁹**),
Last20 0.6223504525 vs 0.6223504518 (Δ **7.0 × 10⁻¹⁰**), Best 0.6170365675 vs
0.6170365767. The full 120-epoch Valid curve differs by at most **2.9 × 10⁻⁸**
(`analysis/checks_post.json`). **No `REFERENCE_MISMATCH`.** FULL is the
previous round's A4 definition, initial state and training protocol reproduced
in this round's process/data regime.

## 4. Correctness checks (10/10 pretrain PASS, post PASS)

`analysis/checks_pretrain.json`, `checks_summary_pretrain.json`,
`checks_post.json`; 5.8 s on GPU.

| # | Check | Evidence |
|---|---|---|
| 1 | data / cache identity | isolated cache sha256 `f737da46…`, Train/Valid 3360/420, no Test keys; cache npz sha256 `b2c4429…` = manifest; re-encode with chunk 97: relative state diff **1.81e-7 / 1.59e-7**, pooled **6.8e-8 / 1.0e-7**. Cache + frozen encoder's original reader reproduces GX-EGO2 Final Valid **0.6057809929** vs 0.6057809881 (Δ **4.8e-9**); cached states + A4 checkpoint reproduce A4 Final **0.6230164782** vs 0.6230164720 (Δ **6.2e-9**, max pred diff 5.8e-7). |
| 2 | no Official Test | split set exactly `{train, valid}`; no Test-like key in the isolated cache; seed-0 batch order reproduces the inherited `c7c3c973…`; all records `test_accessed=false`. |
| 3 | encoder frozen | encoder state `234c93b7…`, BN buffers `93602d7b…` bit-identical to the checkpoint before and after; all parameters `requires_grad=False`, eval mode. |
| 4 | 4-dim local output, no 128 bypass | every arm's `z` is `(N, 4)`; reader input leading 4 columns = `W h` (diff 0.0), remaining 124 columns exactly zero; null-space perturbation (scale 10) changes `z` by **4.1e-6** and the prediction by ≤ **6.9e-7**. |
| 5 | disabled blocks exactly zero | for every arm the masked entries are exactly `0.0` before the predictor, the forward equals `predictor(masked z)`, and every disabled raw block is nonzero. Poisoning all disabled raw coordinates with finite values or NaN leaves the prediction within the measured repeat-call noise (≤ 3.3e-7; tolerance `max(1e-6, 10 ×` repeat noise `)` ≤ 2.4e-6). A +1 bias change of the learned-pooling layer changes its raw Q block but leaves G-free predictions unchanged (≤ 1.8e-7). |
| 6 | disabled-Global invariance | for S/SN/SN-D, replacing the raw 42 global descriptors with NaN, zeros or random values changes predictions by ≤ 2.7e-7 (finite); for SN-G/FULL the same random perturbation changes them by ~87 and NaN makes the output non-finite, so the test can detect the block. |
| 7 | S is sum-only | S's predictor input is nonzero only in `[0:128]`; the four other pooled blocks and the size block are exactly zero; prediction equals `predictor([S, 0…0])` exactly; the recomputed graph sum agrees with the reader's `s1` to 1.14e-5 (scale 67.1; tolerance 7.7e-5, fp reassociation). |
| 8 | matched heads and initial states | identical parameter names/shapes/count (124,161) and 556 input width in all five arms; identical init parameter hash `10b07f27…`; FULL's fresh parameters bit-identical to a freshly built previous-round A4. |
| 9 | finite gradients / enabled paths update | one real-batch backward: all finite; bottleneck grad norm FULL 1.136, S 0.753, SN 0.627, SN-D 1.117, SN-G 0.642; predictor grads nonzero; `q` grad is exactly 0 for S/SN/SN-G and nonzero for SN-D/FULL; a manual step changes all enabled tensors and leaves disabled `q` unchanged. |
| 10 | FULL == A4 | A4 checkpoint loaded into FULL (only the mask buffer missing); Valid Final 0.6230164749 (Δ 2.9e-9 vs history), max pred diff 5.8e-7; Train RMSE 0.2528202079; fresh init bit-identical. |
| post | checkpoint replay | each final checkpoint replayed: max |Δpred_raw| ≤ 1.01e-6, |ΔRMSE| ≤ 4.4e-9, row ids identical, mask hashes as expected; encoder hash unchanged; all curves finite; FULL vs A4 curve max diff 2.9e-8. |

The pretrain-check record was produced at commit `2fc5fd90d53a`, i.e. before
the activation module gained the exact-distinctness check (`db02d4c8`); that
change touches only the descriptive analysis, not training or checks.

GPU fp32/atomic summation order is not reproducible, so checks 4/5/7 use
repeat-call-noise-anchored or relative tolerances (documented in the check
records); the decisive identity evidence remains the GX-EGO2 (4.8e-9) and A4
(6.2e-9) historical readout reproductions.

## 5. Training curves

`analysis/training_curves.png` (solid Valid, dotted Train, plus A4 history) and
`analysis/readout_decomposition.png` (Final/Last20 with the FULL ±0.020 band);
per-arm `results/<arm>/curve.csv` holds all 120 epochs.

All arms overfit Train substantially (FULL Train 0.2528 vs Valid 0.6230; S
0.3447 vs 0.6812); Valid curves are essentially flat after epoch ~40. Best
Valid occurs at epoch 19 for FULL and SN-D, and at 61–84 for the weaker
readouts; Final and Last20 differ by < 0.004 everywhere. S finishes about
0.058 above FULL; the ordering FULL < SN-D < SN-G < SN < S is stable across
the last 20 epochs.

## 6. A4 four-dimensional response (descriptive, previous round's checkpoint)

Checkpoint: previous round A4 final (epoch 120), Train set (90,514 atoms).
`z = W_A4 h` in float64; the numpy projection matches the A4 bottleneck's own
output on a 6,847-atom batch to **5.2e-6** (`analysis/activation/`).

### 6.1 Channel statistics, rank and singular values

| Channel | mean | std | median | q01 | q05 | q95 | q99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | −0.0950 | 2.4190 | −0.5374 | −4.0905 | −2.8649 | 4.4981 | 8.0623 |
| 2 | 0.8485 | 2.6578 | 1.2256 | −7.6217 | −3.4580 | 4.9799 | 6.5900 |
| 3 | −0.5142 | 3.5155 | −0.7709 | −8.9782 | −6.1158 | 5.2395 | 9.9667 |
| 4 | −0.8243 | 2.3984 | −0.6194 | −8.4375 | −5.3773 | 2.8087 | 4.4720 |

Pearson correlation matrix:

```
        ch1     ch2     ch3     ch4
ch1   1.000  -0.450   0.485   0.369
ch2  -0.450   1.000  -0.806  -0.495
ch3   0.485  -0.806   1.000   0.661
ch4   0.369  -0.495   0.661   1.000
```

The four response channels are strongly correlated (|r| up to 0.81), so they
are not four orthogonal axes.

* Covariance eigenvalues: **22.283, 4.034, 3.223, 1.486** (fractions
  0.718, 0.130, 0.104, 0.048).
* Activation-matrix singular values: **1460.95, 610.71, 543.39, 396.36**;
  numerical rank **4** at every tested relative tolerance (0, 1e-8, 1e-6,
  1e-3, 1e-1), i.e. the data actually occupy the full four-dimensional
  projection space (no collapsed channel).
* W singular values: **1.0386, 1.0067, 0.9880, 0.9732** (condition number
  1.067); W is a near-isometric 4×128 projection, and its algebraic rank is 4
  by construction. The rank of W and the numerical rank of the activation
  matrix are reported separately; here both are 4.

### 6.2 Extreme root structures (4 channels × 10 high + 10 low = 80)

`analysis/activation/structure_extremes.{csv,json}` and eight figures
`channel_{1..4}_{high,low}.png`. Each panel shows the real induced radius-2
subgraph of the selected root atom (red ring = root), the real atom types,
bond types, ring-closure edges, and aromatic/charge/H annotations. The
selection uses a root-preserving WL candidate key so that 10 *different*
structures are taken per side; all 8 lists of 10 were verified pairwise
non-isomorphic by the repository's exact labelled `LGraph` isomorphism
(8 × 45 pairs, all distinct). 80 instances, 61 distinct molecules, 67 distinct
structural keys, ego size 4–10 atoms.

Observed composition of the extremes (descriptions of the selected instances,
not channel meanings):

* channel 1 high: aromatic C/N roots carrying N/O/P/B substituents
  (aminoheteroaromatic, carboxamide, phosphonate/boronate contexts);
  low: saturated aliphatic C environments (CH₃/CH₂/CH in alkyl chains).
* channel 2 high: seven aliphatic C roots with aromatic neighbours, two
  aromatic C roots and one Br root; low: S, aromatic N, B, one aromatic C and
  carbonyl C roots.
* channel 3 high: almost all carbonyl C roots (C doubly bonded to O in
  carboxyl/ester/amide contexts) plus one protonated N; low: aromatic ring
  carbons (fused and N-heteroaromatic).
* channel 4 high: C/N roots in N-containing aromatic/aliphatic contexts;
  low: aromatic C roots in N-heterocycles.

There is overlap between channels (e.g. a carbonyl carbon can be extreme in
channel 3; the same atom can be extreme in two channels), consistent with the
correlation matrix.

### 6.3 Explicit attribute associations (input attributes only)

`analysis/activation/attribute_association.{json,csv}`. η² is the between-group
variance fraction per channel; all n and per-category means/quantiles are in
the JSON. No new chemical rules or channel naming were used.

| Attribute (input) | η² ch1 | ch2 | ch3 | ch4 |
|---|---:|---:|---:|---:|
| atom_type (element × aromatic) | 0.122 | 0.272 | 0.350 | 0.216 |
| element | 0.075 | 0.235 | 0.279 | 0.167 |
| aromatic atom (yes/no) | 0.042 | 0.028 | 0.099 | 0.036 |
| degree | 0.067 | 0.028 | 0.021 | 0.009 |
| n_hydrogens | 0.066 | 0.025 | 0.047 | 0.056 |
| in_ring | 0.029 | 0.020 | 0.053 | 0.009 |
| min_ring_size | 0.041 | 0.028 | 0.061 | 0.010 |
| is_terminal | 0.004 | 0.024 | 0.019 | 0.001 |
| is_fused_or_spiro | 0.002 | 0.011 | 0.003 | 0.002 |
| formal_charge | 0.001 | 0.000 | 0.001 | 0.001 |
| ring_bond_fraction (Pearson r) | −0.223 | +0.137 | −0.225 | −0.067 |

Element/aromatic class is the strongest single readable attribute
(η² 0.17–0.35), but no single attribute explains a majority of any channel's
variance; formal charge is nearly uniform (only 157 non-zero-charge atoms) and
hybridization is not present in the frozen input spec. Example category means
(atom_type): aromatic C (−0.68, 1.56, −1.86, −1.29), aliphatic C (0.21, 0.88,
0.29, −0.21), O (0.23, −2.33, 3.55, 0.20), N (2.24, 0.63, 1.45, 0.53), Cl
(−2.37, 6.16, −9.00, −8.29). These are associations, not mechanisms.

### 6.4 Response consistency for identical structures

`analysis/activation/structure_consistency.json`. Among 90,514 Train atoms
there are 11,140 distinct rooted topology candidate classes. The five largest
(3,023 / 826 / 816 / 698 / 652 atoms) were analysed with the exact labelled
isomorphism, including all 60 node features (51 atom + 9 scalar) and 13 bond
features under a root-preserving map:

| Class atoms | Full-input groups | Largest group | Largest-group z std (4 ch) | Largest-group z range | Second group exactly non-equivalent? | Differing input fields |
|---:|---:|---:|---|---:|---|---|
| 3,023 | 17 | 952 | ≤ 5.4e-8 | ≤ 7.4e-7 | yes | `scalar_log1p_n_d2`, `scalar_log1p_n_paths2` |
| 826 | 82 | 138 | ≤ 1.8e-7 | ≤ 1.3e-6 | yes | same two scalars |
| 816 | **1** | 816 | ≤ 4.5e-8 | ≤ 5.8e-7 | — (single group) | — |
| 698 | 41 | 110 | ≤ 1.4e-7 | ≤ 9.2e-7 | yes | same two scalars |
| 652 | 31 | 106 | ≤ 1.6e-7 | ≤ 1.2e-6 | yes | same two scalars |

* For every class, 24 sampled members of the largest group were exactly
  root-preserving isomorphic to the representative **with all input features
  equal**, and their responses agree at the numerical-noise level
  (typical std ~10⁻⁷, worst range 1.3 × 10⁻⁶). The 816-atom class has a single
  full-input group: all 816 atoms have the same complete local input and the
  same four responses (std ≤ 4.5e-8).
* Structures that agree only on atom types, bond types and topology show
  response dispersion with std **0.14–0.67** per channel, i.e. **4–24%** of the
  global channel std; mean absolute differences between the two largest
  full-input groups are 0.01–1.1 depending on the class and channel.
* The differences are explained by input features that are *not* fixed by the
  rooted radius-2 ball: the cached per-atom scalars
  `log1p_n_d2` / `log1p_n_paths2` are whole-molecule statistics (a 2-hop path
  from a non-root ego atom can leave the root's radius-2 ball), and the
  ring-containing class additionally differs in
  `ring_bond_count_over_4`, `ring_bond_fraction`,
  `incident_bond_class_fraction`, `is_fused_or_spiro` (and their scalar
  duplicates).
* This is not a locality violation: the model is deterministic in its complete
  input, and the differing descriptors are inherited from the molecule. It is
  also why "Global-free" in the readout experiments does **not** mean the
  local inputs are free of molecule-level information.

## 7. Direct answers to the four questions

**Q1 — can simple scale normalisation and graph size recover most of the
gap?** No. S → SN gains only **0.0118** (CI [+0.0013, +0.0222], ~20% of the
total S→FULL gap), and SN remains **0.0464** above FULL. Note that Mean is
algebraically redundant given Sum and N, so this gain is plausibly a
parameterisation/optimisation effect rather than new information.

**Q2 — do the second moment and learned nonlinear pooling add predictive
value?** Yes in both Global conditions: SN → SN-D **+0.0355**
([+0.0173, +0.0533]) and SN-G → FULL **+0.0232** ([+0.0033, +0.0435]). The D
block bundles V (second moment) and Q (learned pooling); this round cannot
separate their contributions.

**Q3 — do the 42 global descriptors have conditional predictive value, and can
A4 performance be maintained without them?** Both global gains are positive:
without D, SN → SN-G **+0.0232** ([+0.0083, +0.0386]); with D, SN-D → FULL
**+0.0109** ([−0.0020, +0.0243]), unresolved at 95% but within the 0.020
practical band. Deleting the reader's extra 42 descriptors (SN-D) keeps Final
**0.633868** and Last20 **0.633669**, i.e. **+0.0109 / +0.0113** relative to
FULL and A4 — inside the pre-set margin, but not equal. The point estimates
therefore show global descriptors retaining conditional value, while the
global-free readout still maintains A4-level performance within the
exploratory tolerance.

**Q4 — distribution, rank and structural associations of the four-dimensional
response?** The response is genuinely four-dimensional (rank 4 at all
tolerances), strongly correlated across channels (|r| up to 0.81), with
channel std 2.4–3.5 and long negative/positive tails. The projection is
near-isometric (W singular values 0.97–1.04). Extreme instances fall on
recognisable structure families (carbonyl vs aromatic ring carbons, aliphatic
vs heteroatom/aromatic environments; §6.2) but no channel is named and no
single input attribute explains it (η² ≤ 0.35). Identical complete local
inputs give identical responses at numerical noise, while topology-only
identical structures differ by 4–24% of the global std because of
molecule-inherited descriptors.

## 8. Interpretation boundaries (required)

* With Sum and N known, Mean supplies no independent information; the S→SN
  gain may reflect an easier parameterisation.
* S differs from historical B4 in predictor architecture, so S vs B4 is not a
  valid estimate of a pooling-component gain.
* D combines the second moment and learned pooling; this round cannot
  separate them.
* "Global-free" only removes the reader's extra 42 descriptors; the local
  inputs still inherit molecule-level descriptors (§6.4).
* Equal total parameter count does not mean equal effective parameters.
* Single seed (0) plus validation-row bootstrap cannot establish cross-seed
  stability; the CIs concern Valid-row resampling only.
* Each arm learns its own W, so the results measure joint adaptation under
  readout constraints, not the direct mechanism effect of a fixed W.
* The 0.020 band is an exploratory practical tolerance, not a statistical
  equivalence test. FULL is not a recovered strong model: it is +0.0172 worse
  than the original GX-EGO2 final.
* The activation analysis is descriptive: channels are not named; extreme
  instances are not proof of faithful explanation; attribute associations are
  not the prediction mechanism; the low-dimensional response is not claimed to
  be reproducible by a simple structural dictionary.

## 9. Artifacts and cost

```
PROTOCOL.md / REPORT.md / configs/experiment.yaml / run_remote.sh
code/ldr_common.py    arms, blocks, masks, paths, hashing
     ldr_models.py    MaskedCommonReader (exact pre-predictor block zeros) + K=4 arm
     ldr_train.py     frozen 120-epoch loop, evaluation, checkpoints
     ldr_checks.py    ten required checks + post-training replay
     ldr_run.py       cache/checks/timing/train/post/analyze/activation/all CLI
     ldr_analyze.py   main table, six comparisons, interaction, bootstrap, flags
     ldr_activation.py A4 4-D statistics, extreme structures, attributes, consistency
tests/test_ldr_models.py                       10 passed (data-free)
analysis/cache_identity.json                   cache = manifest, not rebuilt
analysis/checks_pretrain.json, checks_summary_pretrain.json   10/10 PASS, 5.8 s
analysis/checks_post.json                      replay PASS
analysis/timing.json                           precheck 0.1003 A100-h / 6.0 min -> PASS
analysis/timing_FULL/, timing_S/               3-epoch precheck records
analysis/main_metrics.csv / .json              five-arm main table
analysis/comparisons.csv / .json               six contrasts + D×G interaction
analysis/bootstrap.csv / .json                 paired Final-Valid deltas
analysis/decision.json, summary.json           flags, reference check, totals
analysis/runs.json                             run ledger, regime, costs, failures
analysis/training_curves.png, readout_decomposition.png
analysis/activation/                           channel statistics, correlation, singular values,
                                               attribute association, 80-instance extreme table,
                                               8 real-subgraph figures, structure consistency
results/<arm>/                                 checkpoint_final.pt, checkpoint_best_val.pt,
                                               final/best_predictions.npz (git-ignored npz),
                                               curve.csv, trajectory.json, run.json
```

Cost: five formal units **0.104918 A100·h**; successful round incl. checks and
timing **0.107505 A100·h** in **7.17 min**; including the two failed check
iterations (27 s each) **0.122505 A100·h** and 8.57 min of job wall clock. The
timing precheck predicted 0.1003 A100·h / 6.0 min and passed. The activation
analysis took 25.1 s CPU (plus A4 projection verification). Official Test was
never accessed. No extra seed, dimension, dataset, hyper-parameter search or
end-to-end encoder training was performed; the only runs beyond the five
formal units are the failed check iterations and the descriptive activation
re-run, both recorded in `analysis/runs.json`.

## 10. Remote housekeeping note

`rr deploy` initially refused to check out the new commit because the previous
round's generated artefacts were untracked on the remote (which was still at
commit `70f00685`). The 66 untracked files were moved to
`/home/hxy/cy/research_untracked_backup_gord_v0_20261204T034824Z` on `res`
before deployment; 60 were byte-identical to the committed copies, 5 differed
only in regenerated figures/decision/summary metadata, and
`checks_pretrain_FAILED.json` existed only there. No tracked file was
modified, and this round's ignored cache/data/A4 inputs stayed in place. This
did not affect the experiment.

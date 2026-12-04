# PROTOCOL — low-dimensional-readout-decomposition-v0

Frozen before any formal training (same commit contains this file,
`configs/experiment.yaml`, the code and the pre-training check results). The
research question, the five training units, the masks, the training recipe, the
checks and the interpretation rules were all fixed by the research plan; this
round only implements, checks, runs and reports them.

## 0. Question

The previous round (`gx_ego2_output_rank_diagnostic_v0`, commit `40b03893`)
found a ≈0.070 Final-Valid gap between A4 (K=4 + the inherited `CommonReader`,
Final 0.623016) and B4 (K=4 + plain sum + MLP, Final 0.693484), but changed the
readout structure, the pooling, the extra graph descriptors and the prediction
head parameterisation at once, so the cause could not be attributed.

This round answers only:

* **Q1** — can simple scale normalisation and graph-size information recover
  most of the gap?
* **Q2** — do the second moment of the local response and the learned
  nonlinear pooling carry additional predictive value?
* **Q3** — do the 42 extra whole-graph descriptors have conditional predictive
  value, and can A4's performance be maintained after deleting them?
* **Q4** — what structure/response regularities does the A4 four-dimensional
  local response show on real attributed subgraphs? (descriptive only)

Q1–Q3 are controlled prediction diagnostics; Q4 is a descriptive observation,
not an interpretability validation.

## 1. Frozen encoder and shared cache

* Encoder: `tracks/structural-sufficiency/structural_encoder_bottleneck_v0/results/GX_EGO2_s0/checkpoint_final.pt`
  (final, not best), sha256 `3d6a4d2b…`; `eval()`,
  `requires_grad=False`, `torch.no_grad()`; never retrained, never modified.
* Data: the inherited physically isolated Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46…`); Official Train 3360 / Official Valid 420; Train 90,514
  real root atoms, Valid 11,467. **Official Test is never constructed, read or
  evaluated** (`SPLITS = ("train", "valid")`).
* Root states `h_v ∈ R^128`: the inherited shared cache of the previous round
  `gx_ego2_output_rank_diagnostic_v0/analysis/cache/gx_ego2_root_states_v1.npz`,
  used read-only, together with its atom→graph map, graph pointers, 42 global
  descriptors, graph sizes, labels and row ids. The cache is **not rebuilt**
  (it is usable); its content is re-verified against the frozen encoder and
  against two historical readouts (GX-EGO2 original reader and the A4 final
  checkpoint). No file of the previous round is modified.
* Identity note (recorded before training): the pulled local `.npz` file hash
  and cached root-state hashes differ from the remote `manifest.json` because
  the npz that was pulled was produced by a different caching pass (float32
  reassociation of the frozen forward); the decisive identity evidence is the
  historical-readout reproduction in check 1, not byte equality.

## 2. Fixed local state (all arms)

```
h_v = f_{GX-EGO2}(S_v) ∈ R^128          (frozen, eval, no grad)
z_v = W h_v,  W ∈ R^{4×128}, no bias     (trainable, orthogonal init, seed 20261202)
tilde z_v = [z_v, 0, ..., 0] ∈ R^128     (zero padding, exactly as A4)
```

W uses rows `[:4]` of the deterministic orthonormal 128×128 matrix (QR +
`diag(R) ≥ 0` sign fix, seed `20261202`) of the previous round, so FULL's W
initial state is bit-identical to A4's. No local MLP/activation/bypass.

## 3. Five matched readouts

All five arms hold **exactly one** `crc_models.CommonReader` (`q: 128→128`,
`predictor: 556→192→SiLU→Dropout(0.10)→1`, global standardisation buffers) and
therefore have the same parameter count (124,161) and the same 556-dimensional
predictor input. No arm shrinks or widens the MLP.

The reader's pooled vector is the inherited concatenation

```
z_reader = [ S | M | V | Q | G_std | N | log(1+N) ]   (128+128+128+128+42+2 = 556)
S = Σ_v tilde z_v,  M = S/N,  V = (1/N) Σ_v tilde z_v²,
Q = Σ_v SiLU(W_q tilde z_v + b_q),  G_std = (G-μ)/σ,  N = #atoms
```

For every arm a fixed boolean block mask is applied **after** the inherited
computation and **before** `reader.predictor`, using `torch.where(mask, value,
0)`. Disabled blocks are therefore exactly zero, no value (including
`0 * NaN`) leaks, the learned-pooling bias cannot produce output, and the
global block is masked **after** its inherited standardisation. No other path
(to the predictor or otherwise) uses a disabled block.

| Arm | S (sum) | M (mean) | Size (N, log1p N) | V (2nd moment) | Q (learned) | G (42 global) |
|---|---|---|---|---|---|---|
| **S** | ✓ | — | — | — | — | — |
| **SN** | ✓ | ✓ | ✓ | — | — | — |
| **SN-D** | ✓ | ✓ | ✓ | ✓ | ✓ | — |
| **SN-G** | ✓ | ✓ | ✓ | — | — | ✓ |
| **FULL** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

`D` = the distribution-related components (V + Q). `G` = the 42 extra
whole-graph descriptors. The size block belongs to `SN`. This gives the 2×2
D/G design (SN, SN-D, SN-G, FULL) plus the pure-sum control S.

Every arm is trained independently (its own W and reader parameters) from the
same initial parameters on the same frozen seed-0 stream; all arms start from
bit-identical W and reader parameter tensors (only the mask buffer differs).
FULL is the previous round's A4 model definition, initial state and training
protocol.

## 4. Training protocol (identical for all five units)

| item | value |
|---|---|
| seed | 0 (initialisation stream + batch order + dropout stream) |
| batch size | 128 (27 steps/epoch) |
| epochs | 120 (3240 steps) |
| optimizer | AdamW, betas (0.9, 0.999), eps 1e-8 |
| lr | 3e-4, per-step cosine to 1e-5, no warmup |
| weight decay | 1e-3 |
| gradient clipping | 5.0 |
| loss | MSE on the standardised target |
| target | inherited raw→standardised (mean/std from Train only) |
| evaluation | full Train/Valid every epoch, raw-target RMSE |
| trainable | W and the reader only |
| early stopping | none; no Valid-based recipe change |
| batch order | `numpy default_rng(0)`, reproduces the inherited 120-epoch stream `c7c3c973…` |

Primary metrics: **Final Valid RMSE** and **Last20 Valid RMSE**. Best Valid is
descriptive only. Only the failed-implementation fixes are allowed; the recipe
is not changed after seeing results.

## 5. Correctness checks (all must PASS before training)

`python code/ldr_run.py checks` → `analysis/checks_pretrain.json`.

1. **data/cache identity** — isolated cache sha256 `f737da46…`, 3360/420,
   row ids/labels/scaler/global descriptors; cached root states re-encoded with
   another chunking (97) agree to float32 reassociation (≤1e-5 relative);
   cached states + the frozen encoder's original reader reproduce the
   historical GX-EGO2 Final Valid RMSE 0.6057809881 (≤1e-6); cached states +
   the A4 final checkpoint reproduce A4's stored Valid predictions and Final
   RMSE 0.623016 (≤1e-4 raw predictions / ≤1e-5 RMSE). The pulled-file hash
   mismatch versus the remote manifest is recorded, not hidden.
2. **no Official Test** — no Test key, split set exactly `{train, valid}`,
   every record `test_accessed=false`.
3. **encoder frozen** — encoder parameters/buffers bit-identical to the
   checkpoint before and after the run; all `requires_grad=False`; eval mode.
4. **four-dimensional local output, no 128-dim bypass** — `z` is `(N, 4)`;
   the reader input's leading 4 columns equal `W h`, the remaining 124 columns
   are exactly zero; a null-space perturbation of `h` (scale 10) changes
   neither `z` nor the prediction.
5. **disabled blocks exactly zero** — for each arm, every masked block is
   exactly zero before the predictor, and the forward prediction equals
   `reader.predictor(masked z)` exactly. The raw block values are nonzero, so
   the mask is doing the work.
6. **disabled-global invariance** — for arms with G disabled, replacing the 42
   raw global descriptors with NaN or with random finite values leaves the
   prediction unchanged; for arms with G enabled the same perturbation changes
   it (the test can detect the difference).
7. **S depends on sum only** — S's masked vector is nonzero only in the first
   128 columns, its prediction equals `predictor([S, 0…0])` exactly, and it
   receives no explicit graph-size/log-size value (size block exactly zero).
8. **matched heads and initial states** — all five arms have the same
   parameter names/shapes/count (124,161), the same predictor input width 556,
   and bit-identical W and reader parameter initial states; FULL's initial
   parameters are bit-identical to a freshly built previous-round A4.
9. **finite gradients / enabled paths update** — one real-batch backward gives
   finite gradients; W and the active reader paths have nonzero gradients;
   one optimiser step changes the enabled parameters. For arms with Q
   disabled, `q` receives no gradient and `q.bias` cannot change the
   prediction (checked by a direct bias perturbation).
10. **FULL == A4** — loading the A4 final checkpoint into FULL reproduces A4's
    stored Train/Valid predictions (≤1e-4 raw / ≤1e-5 RMSE) and its Final
    Valid RMSE 0.623016; FULL's fresh initial parameters equal a freshly built
    A4's bit-for-bit.

After training: replay every final checkpoint, compare with the saved
`final_predictions.npz`, re-hash the encoder, and compare FULL's trajectory
against A4's (reported; a >0.020 difference triggers `REFERENCE_MISMATCH`).
Implementation errors are fixed and re-checked; the scientific protocol is
never relaxed to pass a check.

## 6. Budget, order and stop

* Target 0.15 A100·h; hard cap 0.25 A100·h including pre-checks, checks and
  failed re-runs. Target wall clock ≤20 min.
* Pre-run timing: 3 truncated epochs of FULL and S, extrapolated over 5×120.
  If the projection exceeds the hard cap → `COMPUTE_BLOCKED`, no shortened
  horizon.
* Order: **FULL → S, SN → SN-D, SN-G**. Every completed arm is written
  immediately; if the cap would be exceeded the remaining units are not run
  and are reported as not completed.
* No extra seed, no extra dimension, no extra dataset, no Official Test, no
  hyper-parameter search, no end-to-end encoder training.

## 7. Analysis

* Main table: Arm / Train RMSE@final / Best Valid / Final Valid / Last20 /
  ΔFinal vs FULL / GPU time.
* All five training curves. Paired per-Valid-row bootstrap (2000 resamples,
  seed 1703, Final raw-target RMSE difference) for the six required
  comparisons:
  S−SN, SN−SN-D, SN-G−FULL, SN−SN-G, SN-D−FULL, S−FULL (positive = the
  second arm has lower RMSE).
* Interaction `I = (R_SN-G − R_FULL) − (R_SN − R_SN-D)` with point estimate and
  paired bootstrap CI (empirical, not a causal interaction).
* Fixed interpretation rule: an arm whose Final **and** Last20 are both not
  worse than FULL by more than 0.020 is `WITHIN_PRACTICAL_MARGIN`, otherwise
  `OBSERVED_READOUT_LOSS`. 0.020 is an exploratory practical tolerance, not a
  statistical equivalence test.
* Full-reference check: if FULL's Final or Last20 differs from historical A4
  (0.623016 / 0.622350) by more than 0.020 → `REFERENCE_MISMATCH`; reported as
  is, without re-tuning.
* Report each arm's gap to the original GX-EGO2 final 0.605781.

## 8. A4 four-dimensional activation analysis (descriptive, no training)

Uses the previous round's A4 final checkpoint, not any checkpoint of this
round. `z_v = W_A4 h_v` on the shared cached states, Train as the main set,
with molecule/atom/root-subgraph identity preserved.

* Channel statistics (mean, std, median, 1/5/95/99% quantiles), channel
  Pearson correlation, covariance eigenvalues, activation singular values and
  numerical rank, and W's four singular values. No PCA/rotation/new
  decomposition.
* For each channel, the 10 highest and 10 lowest **distinct** root structures
  (4×20 = 80 instances), drawn as real induced radius-2 subgraphs with the root
  atom marked, real atom/bond types, ring-closure edges, aromaticity/charge
  labels and the four activations; molecule id, atom id and a reproducible
  structural key are recorded. No invented subgraphs.
* Attribute association using only attributes directly readable from the
  existing input (element, degree, aromaticity, formal charge, ring features,
  hydrogens, terminal/fused flags): sample counts, per-channel mean/std/
  quantiles and simple association statistics. No new chemical rules, no
  label-driven channel naming.
* Response consistency for identical structures, reusing the repository's
  exact labelled-graph isomorphism code (`LGraph`, WL candidate + exhaustive
  isomorphism): (a) root structures with equivalent **complete** local input
  (root-preserving isomorphism including all 51+4 node features and 13 bond
  features) must have the same response; (b) root structures that agree only
  on atom types, bond types and topology may differ, and the differing input
  descriptors are reported. Such differences are not interpreted as a
  locality violation.
* Hard limits: the analysis is exploratory; no channel gets a physical/
  semantic name; extreme instances are not proof of faithful explanation;
  attribute associations are not the model's prediction mechanism.

## 9. Deliverables

`PROTOCOL.md`, `REPORT.md`, `configs/experiment.yaml`, `code/`, `tests/`,
`analysis/` (checks, cache identity, timing, main table, bootstrap, decision,
curves, activation statistics, extreme-structure table/figures, attribute
association, consistency), `results/<arm>/` (checkpoint, predictions, curves,
trajectories, run record), plus the run ledger and resource consumption. No
historical experiment is modified.

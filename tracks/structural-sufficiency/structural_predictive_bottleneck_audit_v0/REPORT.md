# SPBA-v0 — Structural Predictive Bottleneck Audit — Report

Round: `structural-predictive-bottleneck-audit-v0`
Track: `structural-sufficiency`
Dataset: `ogbg-mollipo`, frozen official scaffold split
Protocol: `PROTOCOL.md` (frozen before the first formal training run)
Reference commit at round start: `371988fc`
Provenance: `analysis/provenance.json`, `run_manifest.json`

**This round is an audit.** No new encoder, feature, dictionary or chemistry
coupling was introduced. Every formal arm is an existing frozen implementation,
driven by one shared recipe, so that the four historical families are finally on
one coordinate system.

---

## 0. Contract actually enforced

| item | value |
|---|---|
| fitting set | `D_fit` = 2659 rows, nothing else ever enters a loss or a target scaler |
| checkpoint selection | `Official Valid` = 420 rows, min RMSE, earliest epoch on ties |
| primary research evaluation | `D_check` = 701 rows (not a blind test, never used for fitting or selection) |
| monitoring | `Official Train` = 3360 rows (evaluated every epoch, never fitted) |
| `Official Test` | 420 rows — **never read, no metric exists**; the label container written at start-up holds train ∪ valid only (3780 rows) and asserts zero test rows |
| vocabulary | frozen USK-v0 CHECK: 411 COARSE + 1116 FULL + 2 size = 1529 columns, NORM scaling `n_s/√N_G`, no re-discovery, no selection on `D_check`/Valid |
| recipe | AdamW 3e-4 → 1e-5 cosine, wd 1e-4, batch 64 molecules, 5-epoch warmup, exactly 240 epochs, clip 5.0, shared batch order `default_rng(seed+101)`, seed 0 |
| statistics | 1000-draw paired scaffold-cluster bootstrap on `D_check` and `Official Valid` separately |

Total GPU time for the whole round: **2.82 GPU-hours** (soft cap 10, hard cap 12).

---

## 1. Main result table

Best checkpoint by `Official Valid` RMSE. `gap` = `D_check` − `D_fit` RMSE.

| arm | params | ep | D_fit | **D_check** | Off. Train | Valid | ρ | q50 AUC | Q4 dir | skill | gap | s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| P-COUNT | 212,481 | 41 | 0.2144 | **0.7232** | 0.3814 | 0.7541 | .810 | .905 | .639 | .652 | .509 | 40 |
| P-GINE0 | 46,593 | 170 | 0.9292 | 1.0288 | 0.9508 | 1.0397 | .516 | .736 | .573 | .295 | .100 | 102 |
| P-GINE2 | 164,865 | 135 | 0.3038 | 0.6423 | 0.3989 | 0.6928 | .851 | .918 | .661 | .725 | .339 | 267 |
| P-GINE5 | 315,009 | 216 | 0.2034 | **0.6344** | 0.3416 | 0.6890 | .853 | .921 | .664 | .732 | .431 | 361 |
| P-R2 | 416,177 | 57 | 0.3551 | 0.6992 | 0.4492 | **0.6695** | .835 | .913 | .641 | .674 | .344 | 757 |
| P-RICE-RAW | 129,198 | 180 | 0.3772 | 0.7753 | 0.4878 | 0.8108 | .768 | .883 | .618 | .600 | .398 | 1830 |
| P-RICE-CUM | 129,198 | 81 | 0.5070 | 0.7379 | 0.5630 | 0.7508 | .797 | .887 | .638 | .637 | .231 | 1773 |
| R2-EARLY | 416,177 | 90 | 0.3876 | 0.8050 | 0.5041 | 0.7793 | .752 | .873 | .603 | .568 | .417 | 780 |
| R2-UNBIND | 416,177 | 48 | 0.3894 | **0.6713** | 0.4626 | 0.6699 | .844 | .920 | .650 | .700 | .282 | 787 |
| RICE-CUM-LOW | 129,198 | 189 | 0.4123 | 0.7847 | 0.5129 | 0.8055 | .764 | .873 | .623 | .590 | .372 | 1683 |
| COUNT-NORM-LEGACY | 212,481 | 25 | 0.2337 | 0.7383 | 0.3962 | 0.7548 | .802 | .906 | .629 | .637 | .505 | 18 |
| COUNT-Z-LEGACY | 212,481 | 234 | 0.1076 | 0.7441 | 0.3531 | 0.8008 | .789 | .899 | .629 | .631 | .637 | 21 |

Everything above is machine-readable in `analysis/main_metrics.csv`; curves, per-epoch
gradient norms and the full prediction vectors are in `runs/<arm>/`.

### Paired scaffold-cluster bootstrap (`D_check`, gain = RMSE_base − RMSE_candidate)

| contrast | Δ RMSE | 95% CI | P(gain > 0) | Valid Δ |
|---|---:|---|---:|---:|
| COUNT → GINE2 | **+0.0809** | [+0.050, +0.118] | 1.000 | +0.061 |
| COUNT → GINE5 | **+0.0888** | [+0.060, +0.123] | 1.000 | +0.065 |
| GINE2 → GINE5 | +0.0079 | [−0.017, +0.029] | .759 | +0.004 |
| COUNT → R2 | +0.0240 | [−0.014, +0.070] | .901 | +0.085 |
| R2 → GINE5 | **+0.0648** | [+0.028, +0.097] | 1.000 | −0.020 |
| GINE0 → COUNT | **+0.3056** | [+0.249, +0.356] | 1.000 | +0.286 |
| EARLY → bound R2 | **+0.1059** | [+0.070, +0.137] | 1.000 | +0.110 |
| UNBIND → bound R2 | **−0.0278** | [−0.051, −0.002] | .018 | +0.000 |
| RAW → CUM | +0.0374 | [−0.002, +0.069] | .968 | +0.060 |
| CUM-LOW → CUM | **+0.0468** | [+0.019, +0.076] | — | +0.055 |
| z-score → raw NORM | +0.0058 | [−0.019, +0.037] | .680 | +0.046 |

---

## 2. The twelve questions

### Q1. Where did the ~0.03 cross-implementation COUNT gap come from?

**Observation.** Three controlled steps, all on the identical 1529-column NORM design and
the legacy reader recipe (`analysis/count_scaling_audit.json`,
`analysis/batch_order_control.json`):

| step | D_fit | **D_check** | Valid | best ep |
|---|---:|---:|---:|---:|
| (1) raw NORM, shared order `rng(111)` | 0.2337 | 0.7383 | 0.7548 | 25 |
| (2) per-column z-score, shared order | 0.1076 | 0.7441 | 0.8008 | 234 |
| (3) raw NORM, historical order `rng(0)` | 0.1266 | 0.7427 | 0.7490 | 107 |
| (4) z-score, historical order | 0.1123 | **0.7485** | 0.7871 | 125 |

Step (4) reproduces the historical SCGL COUNT-MLP seed-0 `D_check` RMSE **exactly**
(0.7485 vs 0.7485) while step (3) sits 0.0251 *above* the historical TDSS MLP-CONT 0.7176.
The z-score contrast is +0.0058 under *both* batch orders — it is order-invariant. Batch
order alone moves the level by +0.0044 (raw) / +0.0044 (z) on `D_check`, but by −0.107 on
`D_fit` and by +82 epochs in the selected checkpoint. The z-scored arm keeps fitting
`D_fit` (0.108 vs 0.234) and is still "improving" at epoch 234 while `D_check` is flat.

At a *matched* epoch the two designs are much closer than the headline numbers suggest:
at epoch 19 my raw-NORM arm is at 0.7227 / 0.7262 against TDSS's 0.7176. And inside each
run, `D_check` at the Valid-selected epoch (0.7383 / 0.7427) is far above the best epoch
available (0.7087 / 0.7098) — the Valid curve picks a checkpoint ~0.03 worse on `D_check`
than the oracle would.

Mechanically, the z-score multiplies the median structural column by 33x and the rarest
columns (molecule support ≤ 5, n = 30) by 115x; the input L2 norm rises from 6.0 to 38.2
and the initial gradient norm from 0.41 to 1.61. That is why it changes `D_fit` so much
and `D_check` so little.

**Interpretation.** The historical 0.0309 gap decomposes into ≈0.006 standardisation
(order-invariant, the only *design* difference), ≈0.005 implementation/device at matched
epoch, and ≈0.02 checkpoint-position luck on a noisy Valid curve. It is a **methodological
artefact, not a representational difference**: the two historical readers differ in whether
they z-score, and their reported numbers mostly differ in *when* they stopped.

**Competing explanation.** The epoch-19 agreement could be coincidence: both runs are
noisy and TDSS reported only one seed. Also `D_fit` RMSE at the two batch orders differs
by 0.107 (0.234 vs 0.127) at the *same* recipe, i.e. the legacy recipe is unstable in its
optimisation trajectory — so any single-run comparison near 0.03 is inside that instability.

**Limitation.** Device and torch build still differ from TDSS's CPU run and cannot be
reproduced here; the "≈0.005 at matched epoch" is therefore an upper bound on the
implementation difference, not a measurement of it. Steps (3)–(4) were run *after* the
main sweep, as an explanatory diagnostic (`phase0c_batch_order.py`); they are not part of
the frozen arm set and nothing downstream depends on them.

**Decision.** Do not treat historical cross-implementation gaps below ~0.03 as signal. The
round uses the raw NORM design with no per-column z-score, and the historical 0.03 is
recorded as *methodological* in `analysis/count_scaling_audit.json`.

### Q2. Is COUNT's weakness a capacity limit?

**Observation.** COUNT has 212,481 parameters and a `D_fit` RMSE of 0.214 against a
`D_check` RMSE of 0.723 — a gap of 0.51, the largest of any arm. More capacity does
not help it: the 416k-parameter R2 arm reaches 0.699 only, and the 315k-parameter
GINE5 reaches 0.634 through *structure*, not size. The z-scored COUNT arm (same
parameter count, larger effective input scale) fits `D_fit` twice as well (0.108) and
generalises slightly worse.

**Interpretation.** COUNT is **not** capacity-limited in the parameter-count sense. It
is limited by the fact that a global bag-of-substructure vector has to represent a
molecule through *additive, position-free* evidence; extra fitting capacity is spent
on memorising which rare substructure co-occurred with which label.

**Competing explanation.** The COUNT arm uses only 40 s of training; maybe it is
under-optimised. Against that: it selects its best Valid epoch at 41 and its
`D_fit` loss keeps falling afterwards while Valid does not improve, i.e. it converged
early and then overfit. GINE5 needed 216 epochs and 9× the wall-clock to beat it.

**Limitation.** A capacity sweep (width/depth of the COUNT MLP) was deliberately not
run — that would be a new experiment outside the frozen protocol.

**Decision.** "Give COUNT more parameters" is not a promising direction; the gap is
representational, and it closes only when the model is allowed to compute *locally*.

### Q3. Does message passing add real value, and at what depth?

**Observation.** COUNT 0.7232 → GINE2 0.6423 (gain 0.0809, CI excludes 0) → GINE5
0.6344. GINE2 vs GINE5 is **+0.0079, CI [−0.017, +0.029]** — indistinguishable.
GINE0 (per-atom MLP + mean pool, no neighbour aggregation) is dramatically *worse*
than COUNT: 1.0288 vs 0.7232 (gain 0.3056 for COUNT).

**Interpretation.** Local aggregation is the single largest effect found in this
round: it is worth ~0.08 RMSE, more than any other mechanism tested. But **all of it
is captured by two rounds of message passing**; layers 3–5 add a statistically
indistinguishable 0.008. The negative control (GINE0) is important: it is not
"GINE is better because it is a GNN" — without aggregation, local atom embeddings are
far weaker than a global substructure bag.

**Competing explanation.** 240 epochs may under-train the 5-layer arm; its curve was
still creeping down at the end. But the *frozen* layer audit (Q4) independently says
that the molecule-specific content of layers 4–5 is ~0, so the saturation is not an
optimisation artefact.

**Limitation.** One seed; the CI on GINE2 vs GINE5 spans zero, so this is "no
detectable difference", not "provable equivalence".

**Decision.** Depth is not the bottleneck. Any next round should fix depth ≤ 3.

### Q4. Are the deep layers doing higher-order structural work?

**Observation.** On the frozen P-GINE5 best checkpoint, all five gates pass
(`g5 = g0 + Σ Δg_l` recomposes to 2e-6; atom permutation and batch composition leave
the graph state bit-identical). Frozen pooled-increment interceptions on `D_check`:

| substitution | Δ `D_check` RMSE |
|---|---:|
| drop Δg₁ / Δg₂ / Δg₃ / Δg₄ / Δg₅ | +0.074 / +0.101 / +0.093 / +0.061 / **+0.020** |
| replace Δg_l by its `D_fit` mean, l = 1…5 | +0.023 / +0.019 / +0.041 / **−0.008** / **−0.013** |
| drop layers 1–2 / 3–5 / 4–5 | +0.228 / +0.447 / +0.221 |

And frozen prefix readers on `g_l` (128→64→1, 120 epochs, Valid-selected):

| l | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| MLP `D_check` | 1.012 | 0.735 | 0.674 | 0.629 | 0.610 | **0.608** |
| ridge `D_check` | 1.061 | 0.826 | 0.765 | 0.695 | 0.667 | 0.684 |

**Interpretation.** Removing a layer's pooled increment costs a lot, but replacing
that increment's *variation across molecules* with a constant costs essentially
nothing at l = 4, 5 and only 0.02–0.04 at l = 1–3. In other words the deep layers
supply a **shared offset**, not molecule-specific higher-order evidence; the
molecule-discriminating content is essentially complete by layer 3. The prefix reader
confirms it: g₃ already reads at 0.629, and g₅ improves it by 0.021.

**Competing explanation.** Pooled-state substitution is not a true layer deletion —
later layers already consumed earlier states, so "drop Δg₅" is a distributional
perturbation, not an ablation. This is stated in the protocol and repeated in the
artifact; the *ordering* (l5 ≪ l2) is robust to that caveat because it is measured
on the same readout with the same kind of perturbation.

**Limitation.** Only the trained-`D_fit` head is used for these interventions; a
head retrained after each substitution would give different absolute numbers.

**Decision.** "More depth" and "higher-order deep interactions" are ruled out as the
next lever. Depth 2–3 is the whole story.

### Q5. Do recursive structural identities carry reusable information?

**Observation.** Exact recursive keys
`c_v^l = (c_v^{l−1}, sorted multiset of (bond attributes, c_u^{l−1}))` were built with
collision-free interning. Key counts: 76 → 2,631 → 15,361 → 32,565 → 45,355 → 54,606
distinct keys, of which 71 / 2,137 / 11,714 / 23,869 / 32,618 / **38,913** occur in `D_fit`.
Within-key node-state RMSE ≤ 1.4e-7 at every layer (sufficiency holds exactly) and
`g_l` is reconstructed from key means with relative L2 error 1.1e-7.

| l | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| D_fit node coverage (node-weighted) | .9999 | .9938 | .9545 | .8932 | .8456 | .8123 |
| **D_check unseen node mass** | .000 | .021 | .155 | .373 | .550 | **.677** |
| Valid unseen node mass | .000 | .026 | .190 | .427 | .592 | **.701** |
| Off. Train unseen node mass | .000 | .004 | .032 | .078 | .115 | .141 |
| keys with ≤ 5 `D_fit` scaffolds | 11 | 1,519 | 10,500 | 22,889 | 31,971 | **38,490** |
| rare node mass | .001 | .054 | .306 | .564 | .672 | **.713** |

Frozen key-table substitution on the trained P-GINE5 head:

| substitution | Δ `D_check` RMSE |
|---|---:|
| l2 unseen nodes → key mean / parent-key mean | +0.188 / **+0.004** |
| l5 unseen nodes → key mean / parent-key mean | +0.647 / **+0.028** |

Recursive-key count readers (trace-scaled sparse ridge, dof grid 100/300/600/1000,
scaffold-fold CV, equal-weight layer kernels):

| bag | l0 | l1 | l2 | l3 | l4 | l5 | l0–2 | l0–5 | FULL+COARSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `D_check` | 0.970 | 0.725 | 0.884 | 1.031 | 1.103 | 1.139 | **0.676** | 0.795 | 0.768 |

**Interpretation.** The recursion is a *faithful* description of the computation — but
it is not a reusable identity. Two independent facts say so: the identity space
fragments faster than support (39k keys at l5, of which 38.5k appear on ≤ 5
scaffolds), and on the held-out splits **68% of atoms have a never-seen l5 key**.
Replacing unseen l5 states by a one-level-coarser (parent) summary costs only +0.028,
i.e. the fine-grained identity is not needed; replacing them by a global mean costs
+0.647, i.e. *some* local summary is essential. The shallow bag l0–2 (0.676) is the
best key-based reader and beats the frozen COUNT design (0.768).

**Competing explanation.** The reader is a linear/kernel model on counts; a neural
reader over keys might do better. Against that: the *substitution* experiment used
the model's own trained head, not a reader, and still shows the same picture.

**Limitation.** `D_fit`-only dictionaries shared across splits make this a
label-free transductive-vocabulary result, not an external-generalisation result.

**Decision.** "Build a bigger exact structural dictionary" is ruled out. If key
structure is used at all, it must be *coarsened* (parent-level) — and that is already
what the model effectively does.

### Q6. Does the model depend on local root binding?

**Observation.** In R2's pre-backbone input the S2 block `[path_sum, content_sum]` is
root-bound: row *v* holds the paths/gates *starting at v*. A deterministic cyclic
shift inside groups of roots with identical 9-column atom attributes preserves the
multiset of every block and the graph mean, and changes 70.6% of root rows / 100% of
molecules → gate `ROOT_BINDING_STRONG`, so the intervention is admissible.

| | Δ `D_check` RMSE | Δ Valid |
|---|---:|---:|
| frozen EARLY (no retraining) | **+1.1739** | +1.1357 |
| frozen UNBIND (no retraining) | **+0.0303** | +0.0407 |
| retrained UNBIND vs bound R2 | **−0.0278** [−0.051, −0.002] | +0.0004 |
| whole `x_v` row permutation (negative control) | 0.0000 | 0.0000 |

**Interpretation.** The bound model *does* use the binding — scrambling it costs 0.03
without retraining. But when the model is allowed to retrain on the unbound input it
is **slightly better** on `D_check` and identical on Valid. So root binding is a
*learned convenience*, not a load-bearing computation: the same information is
recoverable from the permutation-invariant multiset.

**Competing explanation.** The retrained-UNBIND advantage (0.028) is small and could
be seed noise; its CI just excludes 0. The honest statement is "no evidence that
binding helps; weak evidence that it slightly hurts".

**Limitation.** The permutation is only within identical-attribute root groups, so
molecules whose roots are all distinguishable are untouched. One seed.

**Decision.** "Root-aligned local binding" is **not** the missing mechanism. Any next
round must not spend on root-wise alignment schemes.

### Q7. Is R2's local computation the productive part?

**Observation.** R2-EARLY replaces each molecule's per-root input by the per-molecule
mean of `x_v` (same backbone, same readout, same budget): `D_check` 0.8050 vs 0.6992
for bound R2, i.e. **+0.106 [+0.070, +0.137]**, and Valid +0.110. Frozen readout
substitutions on bound R2: replace the whole h-block readout by its `D_fit` mean
+0.477; the atom/bond summaries by their mean +0.001; the global scalar `g` by its
mean −0.012.

**Interpretation.** R2's gain is entirely in its *late, per-root* computation: destroy
the per-root variation (EARLY) and the model loses more than R2 ever gained over
COUNT. The readout's dependence is concentrated in the h-block; the atom/bond
summaries are redundant, and the global scalar `g` is not used at all.

**Competing explanation.** EARLY also changes the input *scale* (a mean over roots
shrinks variance), so part of the +0.106 could be a scale artefact rather than
information loss. The frozen readout substitutions are scale-free and agree.

**Limitation.** EARLY was not combined with a re-tuned learning rate; a lower lr might
recover some of the loss. The 0.106 gap is large enough that this is unlikely to
change the ranking.

**Decision.** Late local computation is the productive locus of the R2 family — and
it is *not* the root grouping (Q6) nor the global scalars (Q7 readout), so the next
question is what the readout should do with the pooled per-root state.

### Q8. Does RICE's cumulant factorisation actually work?

**Observation.** The Φ/κ identity `Φ(S,v) = Σ_{T⊆S, v∈T} κ(T,v)` was verified by
brute force over every subset of the radius-2 atom set (up to 42 subsets per root,
12 molecules): **max absolute error 0.0**, and every κ on a disconnected support is
≤ 1.1e-15. RAW and CUMULANT share 129,198 parameters, supports and the Φ computation;
they differ only in which object is aggregated. Same protocol: RAW 0.7753, CUM 0.7379
on `D_check` (+0.0374, CI [−0.002, +0.069]; Valid +0.060, CI excludes 0).

Magnitudes (pre-LayerNorm, `D_fit`): order-1 rms 0.073, order-2 0.053, order-3 0.0041,
order-4 4.7e-5; block variance 6.3e-3 / 1.6e-4 / 4.5e-8. The LayerNorm rescales them
to 0.999 / 0.729 / 0.015.

| frozen substitution on CUM | Δ `D_check` |
|---|---:|
| zero order-3/4 **response** channels (`cum_low_frozen`) | **+0.468** |
| zero order-2/3/4 response channels | +0.625 |
| replace the whole order-3/4 block (count **and** response) by its `D_fit` mean | +0.770 |
| replace the whole order-4 block by its `D_fit` mean | +0.083 |
| retrained with order-3/4 response channels removed (`CUM-LOW`) | **+0.0468** [+0.019, +0.076] |

**Interpretation.** The factorisation is mathematically exact and gives a real, if
modest, gain over the raw aggregate — but RICE remains the weakest family (0.738 vs
0.634), so factorising the interactions is **not** what limits this line of work. The
high-order cumulants are numerically negligible before normalisation yet
functionally load-bearing: zeroing them destroys the frozen model (+0.47) and
removing them from training costs +0.047. The LayerNorm turns a 1e-4-scale block into
a unit-scale feature the network relies on.

**Competing explanation.** The +0.468 frozen change is partly a distribution shift in
the LayerNorm input, not a clean ablation — which is why the retrained CUM-LOW arm is
the decisive one, and it agrees in direction (+0.047).

**Limitation.** The CUM vs RAW comparison is borderline on `D_check` (CI includes 0)
and significant on Valid; one seed.

**Decision.** Interaction factorisation is a real but *second-order* mechanism. Do not
make it the next round's central object; do not read the tiny pre-LN magnitudes as
"the high-order terms are noise".

### Q9. Where does the predictive gap actually come from?

**Observation.** Paired squared-error decomposition `gain = 2·e_B·d_T − d_T²` (identity
verified to 1.8e-15). For COUNT→GINE5 the net `D_check` MSE gain is +0.121, built from
gross positive and gross negative mass of comparable size; only **55%** of molecules
improve and the correction–error correlation is 0.44. Gap closure relative to the
COUNT→GINE5 span: **GINE2 91%**, R2 27%, GINE0 −344%, RICE-CUM −42%. Share of gross
positive mass owned by the top-5 scaffolds: 34%.

Gap closure relative to the COUNT→GINE5 span, all arms:

| arm | gap closure (`D_check` RMSE) |
|---|---:|
| P-GINE2 | **+91%** |
| P-GINE5 | +100% (definition) |
| R2-UNBIND | +58% |
| P-R2 | +27% |
| COUNT-NORM-LEGACY | −17% |
| P-RICE-CUM | −17% |
| COUNT-Z-LEGACY | −24% |
| P-RICE-RAW | −59% |
| R2-EARLY | −92% |
| P-GINE0 | −344% |

**Interpretation.** The gap is not a uniform shift: it is a redistribution of error
across molecules, roughly half of which get worse. GINE2 recovers essentially the
whole COUNT→GINE5 gap, confirming that the "gap" is a shallow-local-computation
effect. No family is uniformly better everywhere.

**Competing explanation.** Bootstrap CIs on RMSE gains are wide because both the
positive and negative mass are large; a different seed could reorder R2 and RICE.

**Limitation.** The decomposition is on best-checkpoint predictions only; it does not
decompose bias/variance or per-substructure contributions.

**Decision.** Report gains as redistributions, and prefer combination (Q11) over
"pick the winner".

### Q10. Does the advantage concentrate on rare/unsupported substructures?

**Observation.** On `D_check` + Valid (1121 rows), stratified by `D_fit`-frozen
statistics:

| stratum | n | COUNT | GINE5 | R2 |
|---|---:|---:|---:|---:|
| size low / mid / high | 526 / 345 / 250 | .748 .744 .693 | .677 .629 .646 | .726 .607 .710 |
| nearest-molecule Tanimoto low / mid / high | 728 / 299 / 94 | .825 .553 .449 | .729 .507 .437 | .762 .520 .541 |
| rare-structure mass zero / mid / high | 908 / 104 / 109 | .728 .639 .863 | .654 .582 .729 | .671 .787 .726 |
| l5 unseen mass zero / > 0 | 6 / 1115 | .448 .736 | .402 .657 | .509 .689 |

Scaffold support cannot stratify at all: **1120 of 1121** evaluation molecules fall in
the lowest `D_fit` scaffold-support tertile, nearly all with support 0. Marginal
correlations of |error| with l5 unseen mass: COUNT 0.263, GINE5 0.237, R2 0.211,
RICE-CUM 0.167.

**Interpretation.** Error tracks *molecular novelty*, not rare substructure mass: the
Tanimoto gradient is steep and monotone for every family (0.83 → 0.45 for COUNT), while
the rare-mass gradient is non-monotone and small. The GINE advantage is roughly
constant in absolute terms across all strata — i.e. it is not "more structural
knowledge on rare structures", it is a better local estimator everywhere.

**Competing explanation.** All these strata are confounded with each other, with
molecular size and with target scale (descriptive-only rule applied; small groups
flagged). The Tanimoto gradient could reflect target-scale differences across
chemistry rather than a structural-support effect.

**Limitation.** No support contrast exists in this split at all, so "supported vs
unsupported" is not testable here — the whole evaluation set is scaffold-disjoint.

**Decision.** Do not build a "rare substructure" special case. The measurable axis is
novelty of the whole molecule.

### Q11. Do the families carry complementary information? (cross-fitting)

**Observation.** 3 `D_fit` scaffold folds; two folds fit, the held-out fold never
touches the loss, target scaler, category support, normalisers or checkpoint
selection; 160-epoch frozen budget; readers fit on `D_fit` out-of-fold predictions
only. OOF `D_fit` RMSE: COUNT 0.765, R2 0.681, GINE5 0.715.

`D_check`, split A (average of the three fold models):

| pair | base | calibrate | **blend** | complement |
|---|---:|---:|---:|---:|
| COUNT + R2 | .7043 | .7069 | **.6370** | .6370 |
| COUNT + GINE5 | .7043 | .7069 | **.6160** | .6166 |
| R2 + GINE5 | .6699 | .6669 | **.6046** | .6037 |

Split B (OOF-learned coefficients applied to the full-`D_fit` models):

| pair | base | calibrate | **blend** | complement |
|---|---:|---:|---:|---:|
| COUNT + R2 | .7232 | .7201 | **.6447** | .6449 |
| COUNT + GINE5 | .7232 | .7201 | **.6187** | .6180 |
| R2 + GINE5 | .6992 | .6905 | **.6078** | .6077 |

Valid, split A: 0.6524 / 0.6840 / 0.6443. The complementarity coefficient on the
difference `(p_cand − p_base)` is 0.43–0.72 standardised units with the same sign for
all three pairs.

**Interpretation.** The families are **strongly complementary**: a 3-parameter
combination of COUNT and GINE5 (0.616) beats the best single arm under the same
protocol (GINE5 0.634), and R2+GINE5 reaches 0.605. Crucially the gain is not
calibration — a monotone rescaling of the same model changes nothing (±0.004) —
it comes from the *difference* signal, which carries independent information.

**Competing explanation.** The blend weights are fit on 2659 OOF rows and evaluated on
701 rows; with 3 parameters overfitting is negligible, but the fold models are 2/3-size
models, so split A is a slightly pessimistic estimate of the full model's ceiling.
Split B applies OOF coefficients to full-size models and lands in the same place.

**Limitation.** The vocabulary is built from all `D_fit` structures (label-free
transductive), so this is *not* external generalisation; Official Valid selection was
used per fold; one seed.

**Decision.** Combination is the one mechanism in this round with a large, honest,
out-of-sample effect. It is the recommended next object of study.

### Q12. Which route should the next round take?

See §3.

---

## 3. Cross-cutting conclusion and route choice

Five routes were on the table: (a) local computation, (b) shared/global computation,
(c) structural-interaction factorisation, (d) deep computation, (e) data/supervision
priority.

Evidence, in order of effect size on `D_check`:

1. **local aggregation**: COUNT 0.723 → GINE2 0.642 (**+0.081**, CI excludes 0);
2. **complementarity of families**: best pair blend 0.605 vs best single 0.634 (**−0.030**
   on identical folds);
3. **late per-root computation inside R2**: EARLY +0.106 (the mechanism, not the gain);
4. **interaction factorisation**: +0.037 (borderline on `D_check`, clear on Valid);
5. **depth beyond 2**: +0.008, indistinguishable from zero;
6. **root binding**: −0.028, i.e. no benefit;
7. **input standardisation**: +0.006, no benefit.

**Chosen route: (a) local computation — re-specified as *how the pooled local state is
read out and combined*, not as a deeper or higher-order encoder.** Global/substructure
computation (b) is retained as a *complementary channel*, not as a competing route,
because the blend gain proves the two carry different information. Routes (c) and (d)
are explicitly closed for the next round: factorisation gains are second-order and
depth is saturated. Route (e) is not actionable without new data, and the support audit
shows the ceiling is molecular novelty, which more of the same data would not fix.

The concrete, falsifiable next step follows from Q6+Q7+Q11: the value of the R2 family
is *late per-root local computation with an order-invariant readout*, and the value of
the complementarity result is that a global count channel adds independent signal to
it. A next round should therefore test **readout/combination** mechanisms on the
existing frozen structures, with the depth fixed at ≤3 and no new chemistry.

---

## 4. Negative results and what they do *not* mean

| result | correct reading | forbidden over-reading |
|---|---|---|
| GINE2 ≈ GINE5 (+0.008, CI spans 0) | no detectable depth benefit at 240 epochs, one seed | "depth is provably useless" |
| UNBIND retrained ≤ bound R2 | no evidence that root binding helps | "root alignment is worthless in general" |
| recursive keys fragment (68% unseen at l5) | exact deep identities do not transfer across scaffolds in this dataset | "structural identity is a bad idea everywhere" |
| CUM-LOW worse than CUM (+0.047) | the high-order response channels are load-bearing under this readout | "cumulants are the right representation" |
| COUNT z-score ≈ raw (+0.006) | standardisation explains ≤ 19% of the historical gap | "implementation details don't matter" |
| support stratification impossible (1120/1121 at support 0) | this split offers no supported-vs-unsupported contrast | "support doesn't matter for molecular property prediction" |

No new network was designed in response to any of these.

---

## 5. Verification actually performed

| check | result |
|---|---|
| Official Test labels read | never; the allowed label container holds 3780 rows and asserts 0 test rows (`analysis/verification.json`) |
| Official Test metric anywhere | none; `check_no_test` guards every row batch and every metric call |
| post-hoc artifact leak check (after pulling every artifact) | 23/23 prediction bundles contain exactly allowed rows, 0 test rows; label asset 3780 rows with 0 test overlap; allowed ∩ test = 0 |
| label health | 3780 finite labels, 0 missing, 0 test |
| frozen design reproduction | max abs diff 3.8e-7 vs the historical SCGL `count_design`; 1529 columns identical |
| frozen checkpoint replay | TDSS M-CONT 2.3e-7, TDSS G-CONT 0.0, SCGL COUNT-MLP seed0 4.0e-5 (after target de-standardisation) |
| GINE initialisation sharing | GINE0/2/5 atom/bond/head tensors bit-identical under the name-mapping hash |
| R2 variant equals frozen forward | max abs diff 0.0 on 64 molecules; whole-row permutation is an exact negative control (0.0000) |
| UNBIND validity | block multisets and graph mean preserved; 70.6% of roots, 100% of molecules changed |
| GINE layer gates G1–G5 | all pass (recomposition 2e-6, permutation 0.0, batch 3.6e-7) |
| recursive-key sufficiency | within-key RMSE ≤ 1.4e-7; `g_l` reconstruction rel-L2 1.1e-7 |
| Φ/κ identity | max abs error 0.0; disconnected κ ≤ 1.1e-15 |
| gain identity | max abs error 1.8e-15 |
| OOF per-row exclusion | every `D_fit` row predicted exactly once, by a model whose fit set excludes it (asserted in code) |
| scaler / category support scope | all target scalers, atom/bond category support and graph normalisers fitted on the fold's training rows only |
| budget | 2.82 GPU-hours, 14 formal arms + 9 fold arms, hard cap 12 |

Known coverage gaps, stated rather than hidden:

1. **One seed per arm.** The round instruction allowed a seed-1 only for a matched group
   whose outcome could change the route. No contrast met that bar; the protocol table's
   own eligible contrast (R2-LATE vs R2-EARLY, Δ = 0.106) is a mechanism check, and the
   local-computation route does not depend on its exact value.
2. **RICE-CUM was not cross-fitted.** It beat RAW by +0.0374, so the frozen rule allowed
   it into the OOF set; it was dropped for budget (≈1 extra GPU-hour at RICE speed).
   None of the complementarity conclusions involve it, but the pair
   `R2 + RICE-CUM` is untested out-of-sample.
3. **R2-GLOBAL-ONLY was not started**, correctly: its gate required a weak h-block
   dependence, and the h-block carries +0.477 RMSE.
4. Pooled-increment and block substitutions are distributional perturbations on frozen
   models, not causal ablations; the retrained arms are the causal evidence and they do
   not always agree with the frozen ones (UNBIND: +0.030 frozen, −0.028 retrained).

Artifacts: `analysis/*.json`, `analysis/*.csv`, `analysis/figures/fig1..fig6.png`,
`analysis/structural_cases.md`.

## 6. Reproduction

```bash
bash code/run_all.sh phase0     # labels, assets, historical replay
python code/phase0c_batch_order.py   # batch-order / early-stopping control (needs ORDER0-*)
bash code/run_all.sh shard-a    # COUNT-NORM/Z legacy, P-COUNT, P-GINE0/2/5, P-R2   (GPU)
bash code/run_all.sh shard-b    # P-RICE-RAW/CUM, R2-EARLY, R2-UNBIND              (GPU)
bash code/run_all.sh phase2     # GINE layer audit
bash code/run_all.sh phase3     # recursive computation identity audit
bash code/run_all.sh phase4     # R2 binding audit
bash code/run_all.sh phase5     # RICE factorisation audit
bash code/run_all.sh phase6     # predictive-gap decomposition
bash code/run_all.sh phase7     # support stratification
bash code/run_all.sh phase8     # cross-fitting (fold arms on GPU)
python code/make_tables.py && python code/make_figures.py && python code/phase9_cases.py
python code/verify_report.py        # every number above vs its artifact
```

Every number in this report is emitted by one of those commands; nothing is typed by
hand. `run_manifest.json` carries the sha256 of each artifact and each run directory.

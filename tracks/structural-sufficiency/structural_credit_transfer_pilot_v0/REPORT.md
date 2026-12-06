# REPORT — Structural Credit Transfer Pilot v0

Round: `tracks/structural-sufficiency/structural_credit_transfer_pilot_v0/`
Track: `structural-sufficiency` · Repository `calendar0917/research`
Carrier: `LCRC-A` (237,519 parameters, unmodified) · Seed 0 · Host `res` (2 × A100-SXM4-40GB)
Protocol and every pre-registered number: [`PROTOCOL.md`](PROTOCOL.md) · Deviations: [`ERRATA.md`](ERRATA.md)
Official **Test never constructed or read**; Official **Valid not used**; all evaluation on
held-out rows of Official Train.

**Verdict: `NO_SELECTIVE_TRANSFER_EVIDENCE`.**

Every number below is reproducible from the committed code and the frozen artefacts listed in
`analysis/provenance.json`.

---

## 0. Answer in one paragraph

Ten full-donor SGD steps on the frozen `LCRC-A` carrier move the target query group:
the ordinary full-backward arm (`FULL`) improves `Q_target` by **+0.00402** raw-y MAE
(0.11902 → 0.11500) while costing **−0.00247** on `Q_background`. Restricting credit to the
target-structure root occurrences (`TARGET`) does **not** concentrate that gain: it yields
**+0.00146** on `Q_target`, *less* than both equal-cardinality non-target controls
(`NULL0` +0.00242, `NULL1` +0.00257), and it is the arm with the **largest background damage**
(−0.00545). The registered target-path advantage is therefore **negative**
(`A_target = −0.00103`, 95 % CI `[−0.0040, +0.0022]`; same sign against each NULL separately),
`FULL` is better than `TARGET` on the target group (`B_target = −0.00257`, CI upper bound
`−0.00003`), and the same-η control agrees (`RAW_TARGET − RAW_FULL = −0.00132`). The selectivity
statistic `S = +0.00388` crosses the 0.003 bar only because `TARGET` damages the *background*,
not because it helps the target — its CI `[−0.0031, +0.0151]` contains zero. In this carrier,
at this scale, **the full backward pass shows no exploitable interference of the hypothesised
kind**: the complement gradient is not a nuisance for the target environments, and the target
keys do not define a privileged credit unit. Two qualifiers are part of the result rather than
footnotes: `FULL`'s advantage is an accumulated-distance effect (over steps 1–5 the two arms are
indistinguishable, and the registered trajectory-stability check fails on a sign flip between
steps 5 and 10), and `FULL`'s own target gain is not separable from zero (CI `[−0.0007, +0.0104]`)
while its background loss is.

---

## 1. What was run

| item | value |
|---|---|
| assets | `zinc_composition_transfer_v1` support sets + rooted keys, LCRC `lc_train.pt`, seed-0 train-only masked-SSL encoders — all pinned by **array/state content** (PROTOCOL §3, ERRATA E1) |
| identity audit | `analysis/support_audit.json` — 8/8 checks pass, 231,664 atoms compared against the frozen P3 object cache with 0 mismatches |
| routing support | `D` = **451/451** donors, **487** target root occurrences, **90/90** target keys supervised in `D`, **350/350** `Q_target` molecules covered → `SUFFICIENT_ROUTING_SUPPORT` |
| base model | `LCRC-A` from the frozen SSL init, `B`-only training, 600 epochs × 56 steps = 33,600 updates, selection on `M` only: **M MAE 0.080518 @ epoch 498** → `BASE_READY` |
| engineering gates | G1–G10 all pass (`analysis/engineering_gates.json`); G11 re-derived from the arm records in `analysis/supplementary.json → G11_derivation` (all eight arms moved the parameters, all steps finite, encoder changed/frozen exactly as designed); G12 evidenced by `analysis/{gates,intervention,eval}_label_access.jsonl` |
| calibration | donor-only, encoder space: `δ = 0.008` (displacement 0.01284, donor MAE −0.00255), `η = 0.019938`; `HEAD_ONLY`/`JOINT` spaces: `δ = 0.0005` (displacement 0.01214 / 0.01215) |
| arms | 8 × 10 plain-SGD donor steps from the same base state; predictions/checkpoints at steps 0/1/5/10 frozen and hashed **before** any query label was read |
| cost | **0.261 A100·h GPU-attached** (base 0.250 + gates/calibration/arms 0.011), 0.274 h of reserved wall time, ≈38 min wall clock, budget 0.7 soft / 1.0 hard |

Base risks: `D` 0.158699, `M` 0.080518, `Q_target` 0.119025, `Q_background` 0.092220,
`Q_all` 0.101602.

## 2. Main table (raw-y MAE, step 10 = the pre-registered endpoint)

| arm | routing / update | D | M | Q_target | Q_background | Q_all |
|---|---|---|---|---|---|---|
| *base (step 0)* | — | 0.15870 | 0.08052 | 0.11902 | 0.09222 | 0.10160 |
| `FULL` | all roots, norm-matched | **0.14034** | 0.08288 | **0.11500** | 0.09469 | 0.10180 |
| `TARGET` | `k2 ∈ H` roots, norm-matched | 0.14940 | 0.08293 | 0.11757 | 0.09767 | 0.10463 |
| `NULL0` | matched non-target roots, norm-matched | 0.15246 | 0.08263 | 0.11661 | 0.09285 | 0.10117 |
| `NULL1` | matched non-target roots, norm-matched | 0.15187 | 0.08264 | 0.11645 | **0.09265** | **0.10098** |
| `RAW_FULL` | all roots, same η | 0.14606 | 0.08302 | 0.11673 | 0.09447 | 0.10226 |
| `RAW_TARGET` | `k2 ∈ H` roots, same η | 0.15568 | **0.08076** | 0.11806 | 0.09328 | 0.10195 |
| `HEAD_ONLY` | reader only | 0.15648 | 0.08473 | 0.12003 | 0.09513 | 0.10385 |
| `JOINT` | encoder + reader | 0.15627 | 0.08466 | 0.11997 | 0.09509 | 0.10380 |

Improvement vs base (`T = R_base − R_arm`, positive = better):

| arm | Q_target | Q_background | Q_all | M |
|---|---|---|---|---|
| `FULL` | **+0.00402** `[−0.00074, +0.01044]` | −0.00247 `[−0.00559, −0.00014]` | −0.00020 | −0.00236 |
| `TARGET` | +0.00146 `[−0.00296, +0.00783]` | −0.00545 | −0.00303 | −0.00241 |
| `NULL0` | +0.00242 | −0.00063 | +0.00044 | −0.00211 |
| `NULL1` | +0.00257 | −0.00043 | +0.00063 | −0.00212 |
| `RAW_FULL` | +0.00229 | −0.00225 | −0.00066 | −0.00250 |
| `RAW_TARGET` | +0.00097 | −0.00106 | −0.00035 | −0.00024 |

Registered contrasts (step 10; bootstrap 2,000 paired molecule resamples, seed 20261208):

| contrast | value | 95 % CI | bar |
|---|---|---|---|
| `A_target = R_NULLmean(Q_t) − R_TARGET(Q_t)` | **−0.00103** | `[−0.00401, +0.00219]` | ≥ +0.003 |
| `A_background` | −0.00492 | `[−0.01473, +0.00118]` | — |
| `S = A_target − A_background` | +0.00388 | `[−0.00312, +0.01508]` (cluster `[−0.00303, +0.01570]`) | ≥ +0.003 |
| `B_target = R_FULL − R_TARGET` | **−0.00257** | `[−0.00538, −0.00003]` | ≥ +0.003 |
| `B_all` | −0.00283 | — | — |
| `RAW_TARGET − RAW_FULL` (Q_target) | −0.00132 | `[−0.00407, +0.00129]` | — |
| `FULL − NULL_mean` (Q_target) | +0.00153 | `[−0.00185, +0.00533]` | not registered |
| `FULL − NULL_mean` (D) | +0.01182 | `[+0.00737, +0.01696]` | not registered |

## 3. The intervention behaved exactly as specified

* Forward identity (G3): BASE vs `FULL`/`TARGET`/`NULL0`/`NULL1` forward difference
  **≤ 4.8e-7** on 8 donors, against a 1e-6 tolerance. The identity is exact in the algebra
  (`h − h.detach() ≡ 0`, so `m = 1` returns `h` and any `m` returns the same numbers); the
  residual is CUDA `index_add` accumulation order between two separate forward calls, not the
  mask. Reproducing the *same* forward twice shows the same order of noise.
* Backward selectivity (G4, G5): mask = all ones reproduces the plain encoder gradient to
  **1.6e-8 absolute / 2.3e-7 relative** on a gradient norm of 0.858; mask = all zeros gives an
  **exactly zero** encoder task gradient (`0.0`), with the reader gradient unchanged to 4.8e-7
  (float32 noise) and the reader parameters bitwise untouched.
* Partition (G6): `g_FULL = g_TARGET + g_COMPLEMENT` to **4.1e-8 absolute / 3.3e-7 relative** on
  the FP32 training path (norms 0.866 / 0.264 / 0.815 on the 6-donor gate batch), and to
  **9.7e-17 absolute / 7.8e-16 relative** with the FP64 model reference. The calibration stage
  also printed a difference of `0.0`, but that number is tautological there — it defined
  `COMPLEMENT := FULL − TARGET` itself; the meaningful check is G6, which builds the three masks
  independently.
* Accumulation (G7): 5 microbatches of 97 donors reproduce the full-batch gradient to 1.2e-6
  relative.
* Every norm-matched arm's ten update norms equal `δ = 0.008` to ≤ 7.3e-8 relative (G9/G11).
* Reader bitwise frozen in all encoder-only arms; encoder bitwise frozen in `HEAD_ONLY`.
* Renumbering invariance (G10): a random atom permutation with the mask renumbered leaves the
  predictions within 4.8e-7 and the encoder gradients within 6.1e-7 relative, i.e. float32
  accumulation noise.

Directional structure at the base state (mechanism diagnostics — **not** evidence):

| quantity | value |
|---|---|
| `‖g_FULL‖ / ‖g_TARGET‖ / ‖g_NULL0‖ / ‖g_NULL1‖` | 0.4012 / 0.0970 / 0.0521 / 0.0509 (ratio 1 : 0.24 : 0.13 : 0.13) |
| `cos(g_FULL, g_TARGET)` | 0.4408 |
| `cos(g_TARGET, g_NULL0/NULL1)` | 0.2587 / 0.2361 |
| `‖g_COMPLEMENT‖`, `cos(g_TARGET, g_COMPLEMENT)` | 0.3689, 0.2164 |
| first-step finite difference vs analytic derivative | rel. error 9.1e-4 (`RAW_FULL`), 1.9e-4 (`RAW_TARGET`) |
| cumulative parameter path (10 steps) | 0.080 (`FULL`/`TARGET`/`NULL`s), 0.0514 (`RAW_FULL`), 0.0200 (`RAW_TARGET`), 0.005 (`HEAD_ONLY`/`JOINT`) |

Two facts from that table drive the whole reading. (i) Unlike at random initialisation
(`cos ≈ 0.95`), a trained carrier has a **genuinely different** target-path direction
(`cos = 0.44`) — so the mask does select a direction, it simply does not select a better one.
(ii) The target-path gradient is **4× smaller** in norm than the full gradient, so norm-matching
amplifies it 4×, and that amplification, not the direction, is what produces the background
damage (see `RAW_TARGET`: same direction, 20× smaller step, almost no background cost).

---

## 4. The ten questions

### Q1. Can ordinary full local gradients deliver effective donor transfer in a short update?

**Observation.** Yes, in a weak and quantified sense. `FULL` lowers `D` MAE 0.15870 → 0.14034
and `Q_target` 0.11902 → 0.11500 (**+0.00402**, −3.4 % relative; CI `[−0.00074, +0.01044]`,
i.e. not separable from zero) while `Q_background` degrades by **−0.00247** (CI
`[−0.00559, −0.00014]`, i.e. *that* one is separable from zero). The target gain is not there
from the first step: at step 1 `FULL` is 0.119151, i.e. 0.000126 *worse* than base, and the gain
builds monotonically to step 5 (+0.00134) and step 10 (+0.00402).
`FULL` is also the best arm on the donor set, `+0.01182` over the NULL pair
(CI `[+0.00737, +0.01696]`), so the update is not merely noise on the molecules it uses.

**Interpretation.** The full donor gradient carries information that reaches the target
environments, at a scale (~4e-3) an order of magnitude below the historical supervision-support
effect (~4e-2, `zinc_composition_transfer_v1` §7), which changed *where labels exist* rather than
*which paths receive credit*. The transfer is real enough for the probe to be informative and
too small to be called a gain: it comes bundled with a background cost of similar size, so on
`Q_all` the arm is flat (−0.00020).

**Limitation.** Ten steps, one seed, encoder-only, one label ordering; the CI covers query-sample
uncertainty at a single model state, not training variance.

**Decision.** The probe scale is adequate (`T_FULL = 0.00402 > 0.0005` floor), so H1/H2 can be
judged — this round is *not* `NO_TRANSFER_AT_PROBE_SCALE`.

### Q2. Does learning only through the target-structure root occurrences help the corresponding query graphs more?

**Observation.** No. `TARGET` improves `Q_target` by only **+0.00146**, i.e. *less* than `FULL`
(+0.00402), *less* than `NULL0` (+0.00242) and *less* than `NULL1` (+0.00257), and it is the
worst arm on `Q_background` (−0.00545) and on `Q_all` (−0.00303). Its donor fit is worse than
`FULL`'s as well (0.14940 vs 0.14034).

**Interpretation.** Concentrating credit on the rare environments present in the donor does not
concentrate learning on the query molecules that carry the same environments. Once amplified to
a common update norm, the target-only direction is a *worse* direction for everything: the
donor's label is explained by the same shared parameters either way, and forcing the fit through
1–2 root occurrences per donor (out of ~24) leaves the rest of each donor's graph unconstrained.

**Limitation.** The mask acts on `h` occurrence paths only; parameters remain shared, so
"target-only credit" never means "target-only parameters" (PROTOCOL §7).

**Decision.** H1 check 1 (`T_TARGET(Q_target) > 0`) is met only marginally (+0.0015) and check 2
(`A_target ≥ 0.003`) fails outright — H1 is not supported.

### Q3. Do real target paths carry extra predictive value over equal-cardinality matched non-target paths in the same molecule?

**Observation.** No. `A_target = −0.00103` (CI `[−0.00401, +0.00219]`), negative against each
NULL separately (`A_vs_NULL0 = −0.00096`, `A_vs_NULL1 = −0.00111`), 49.1 % of the 350 molecules
are better under `TARGET`, median paired error change −0.00048, trimmed-5 value −0.00229 (the
negative is *broader*, not tail-driven). Per key: 41/90 keys favour `TARGET`, median −0.00152,
sign test p = 0.46. On the donors themselves `TARGET` is in fact *better* than both controls
(0.14940 vs 0.15187/0.15246, i.e. +0.0025), so the target path is a *donor-fitting* advantage
that simply does not travel to the query molecules carrying the same keys.

**Interpretation.** At this granularity the target keys are **exchangeable** with matched
non-target keys as credit units. Whatever the full gradient does for `Q_target`, it does not do
it by preferentially updating along the target structures.

**Limitation.** The NULL controls match on `k1` parent (22 %), atom type (87–88 %) and degree
(82 %), and only within a rarity band (median key support 18–19 vs 12 for `TARGET`). So the
control is "a comparably rare, comparably local non-target path", not an exact structural twin
(ERRATA E3). This matters for a *positive* claim; it cannot manufacture the negative one —
and the rarity relation is absent anyway (Spearman ρ = 0.08, p = 0.45 between key donor support
and per-key `A_key`).

**Decision.** No extra predictive value of the real target path is detectable; H1 check 4 passes
sign-wise only in the wrong direction, checks 1–2 fail.

### Q4. Is any of this value target-structure selective rather than a generic update effect?

**Observation.** `S = A_target − A_background = +0.00388`, numerically above the 0.003 bar, but
its CI `[−0.00312, +0.01508]` (cluster view `[−0.00303, +0.01570]`) contains zero, and its sign
comes entirely from `TARGET` **damaging the background** (`A_background = −0.00492`) while
`A_target` is negative. The two non-target control arms improve `Q_target` by +0.0024/+0.0026
*without* any background cost.

**Interpretation.** This is the one place where the pre-registered bookkeeping could have been
misread as a win: `S ≥ 0.003`. It is not selectivity of a *gain*; it is selectivity of *damage*.
Reporting it as structural selectivity would have been an artefact of the contrast's arithmetic.

**Limitation.** `S` is a difference of two group means with independent resampling; the
registered H1 requires all six checks, so the label does not hinge on `S` alone.

**Decision.** H1 fails (checks 1, 2, 5, 6 fail). No structural selectivity in the intended sense.

### Q5. Is `TARGET` actually better than ordinary `FULL`?

**Observation.** No. `B_target = −0.00257` (CI `[−0.00538, −0.00003]`) — `FULL` is better on the
target group with a CI that just excludes zero. `B_all = −0.00283`. `FULL` is better than `TARGET` on
`D` (0.14034 vs 0.14940), on `Q_target` (0.11500 vs 0.11757) and on `Q_background`
(0.09469 vs 0.09767) **at the registered endpoint**. The trajectory matters and is reported as
such: at step 1 `TARGET` is marginally better (0.118622 vs 0.119151, i.e. −0.00053 for `FULL`) and
at step 5 still marginally better (0.117328 vs 0.117689, −0.00036); `FULL` only overtakes at
step 10 (−0.00257). The registered stability check therefore **fails** — the sign of
`R_FULL − R_TARGET` flips between steps 5 and 10. Both arms stay finite and no blow-up occurs;
what the flip shows is that `FULL`'s advantage is an *accumulated-distance* effect (dose), not a
first-step directional one.

**Interpretation.** Keeping the complement gradient is not a nuisance for the target group — it
is the part that makes the update *work*. Removing it degrades both the donor fit and every
query group.

**Limitation.** Ten steps is short and the advantage is endpoint-dependent: over steps 1–5 the
two arms are indistinguishable (≤ 5e-4, slightly favouring `TARGET`). What is separable at
step 10 is the ordering on `Q_target` and the sign of `B_target`. A shorter probe would have
reported "no difference", which is why the step-1/5 values are shown rather than summarised.

**Decision.** H2 fails at its first requirement.

### Q6. Does the same-gradient-coefficient control exclude a mere amplification of target gradients?

**Observation.** The control was run and it excludes amplification as an *explanation of a gain*,
because there is no gain to explain. `RAW_TARGET` (same `η`, encoder only) improves `Q_target` by
+0.00097 versus `RAW_FULL`'s +0.00229, i.e. `Δ = −0.00132` (CI `[−0.00407, +0.00129]`, 51.7 % of
molecules favour `RAW_TARGET`). Note also that `RAW_FULL`'s first step **is** the `FULL`
direction at the same step size (identical donor MAE to 5e-9), so the `FULL` vs `RAW_FULL`
difference is purely the step-size schedule: cumulative path 0.080 vs 0.0514 buys
+0.0017 on `Q_target`. Symmetrically, `TARGET` and `RAW_TARGET` share a direction and differ only
in distance (0.080 vs 0.0200), and the short one is the *least* damaging arm of all
(`Q_background` −0.00106, `M` −0.00024).

**Interpretation.** Norm-matching multiplies the target gradient by 4× (`δ/‖g‖` = 0.0825 vs
`FULL`'s 0.0199); that amplification is what turns a nearly inert direction into a
background-damaging one (`RAW_TARGET` leaves `M` at 0.08076, `TARGET` pushes it to 0.08293).
So the honest mechanism statement is: *the target-only direction is (a) not better and (b) only
harmful once amplified*. Neither supports the interference hypothesis.

**Limitation.** `η` is calibrated once at the base state, so the two RAW arms travel different
distances; that is the point of the control, not a defect, but it means "same coefficient" is
not "same effect".

**Decision.** No amplification artefact inflates a positive result; the H2 requirement
(`RAW_TARGET` better than `RAW_FULL`) is not met.

### Q7. Do the results support an exploitable learning interference in ordinary backpropagation?

**Observation.** No. The registered interference contrast is negative on the target group and the
arms with the *most* of the complement gradient (`FULL`, `RAW_FULL`) are the best on `Q_target`.
The instability that does exist runs the other way: the arm that removes 76 % of the gradient
norm and then re-amplifies it to the same step size (`TARGET`) is the only arm with severe
background damage.

**Interpretation.** "Interference" here would require the complement to pull the update away from
what the target environments need. The measured geometry says the opposite: `cos(g_TARGET,
g_COMPLEMENT) = 0.216`, so the complement is nearly orthogonal to the target direction — it adds
information rather than opposing it. What the target-only gradient *lacks* is the 0.37-norm
component that makes the donor update generalise.

**Limitation.** This is a statement about one carrier, one donor set, ten steps, and the four-way
mask family used here. A different mask (e.g. per-environment clustering) could behave
differently; nothing here bounds that.

**Decision.** H2 is not supported; no exploitable interference was found in the place the
hypothesis put it.

### Q8. What competing explanations survive (reader, common structure, shared parameters, overlapping local environments)?

1. **Reader.** Ruled out as an explanation of the `FULL` gain but not as a limitation:
   `HEAD_ONLY` (reader updated, encoder frozen, calibrated to the same initial displacement
   0.01214) gives **no** `Q_target` gain (−0.00101) and damages the background (−0.00291);
   `JOINT` is identical (−0.00094 / −0.00287). So (a) donor supervision routed through the reader
   alone does not transfer, and (b) the encoder-only arms are not handicapped by the frozen
   reader. This is the §10.3 check: the null is *not* a reader artefact.
2. **Shared parameters and overlap.** Every arm changes the same 222,797 encoder parameters, so
   all structures' representations move after any update — verified (encoder hashes change and
   every group's predictions move). The mask selects *credit*, not *capacity*. Any claim that
   `TARGET` "only affects target structures" would be false.
3. **Common non-target structure.** ~23 of each donor's ~24 root occurrences are ordinary
   environments; the `NULL` arms show those paths carry as much transferable information for
   `Q_target` as the rare target paths. The target keys are therefore not a special credit unit
   at this granularity.
4. **Key rarity.** Not a confound in the measured data (no relation between key support and
   per-key `A_key`), but it is the most plausible residual difference between `TARGET` and the
   `NULL`s.
5. **Scale, not direction.** The clearest surviving explanation of everything above: at
   `δ = 0.008` (≈5 % of the base `Q_target` error) a *small* gradient direction has to be
   amplified 4–20× to be compared at equal step size, and amplification is what produces damage.
   Equal-norm comparison is a strong design for direction, and a poor one for "what would happen
   in a real optimiser".

### Q9. What did this round change in our judgement?

* **Positive, usable:** a donor-only update on this carrier *does* reach the target environments
  at the 4e-3 level within ten steps and it does so through the encoder, not the reader. The
  probe is therefore viable for future structural-credit questions (before this round that was
  not established for `LCRC-A`).
* **Negative, and the main result:** the hypothesised interference is not there. Restricting
  credit to the target structure paths is worse for the target group, worse for the donor fit,
  and worse for everything else once norm-matched.
* **Negative, and the sharper point:** the target keys are exchangeable with matched non-target
  keys as credit units (`A_target ≈ 0`, per-key 41/90). "Which structure a gradient path belongs
  to" is not, in this carrier, the variable that controls cross-graph transfer.
* **Descriptive warning:** a positive `S` (0.00388 ≥ 0.003) coexists with a negative `A_target`.
  Selectivity-of-damage must never be read as selectivity-of-gain.
* The earlier `zinc_composition_transfer_v1` §7 result (label *support placement* halves rare-
  environment error) is untouched by this round and is not contradicted by it: that experiment
  changed *supervision*, this one changed *credit*.

### Q10. Is there enough basis for a next round?

**No — not for a credit-routing mechanism.** Both pre-registered hypotheses fail, with CIs that
exclude the required directions at the registered bars, and the failing arm is dominated by both
the full arm and the controls. The correct close-out is to record the negative and stop; the
round does not authorise a follow-up, and no automatic credit-routing mechanism was implemented.

The only follow-up that this round would *motivate* — not authorise — is a cheap reproducibility
check of the single positive (does `FULL`'s +0.0040 `Q_target` gain with a −0.0025 background
cost survive a different donor subset / step count / seed), because that trade-off is generic
(not structural) and would be a statement about donor supervision, not about credit assignment.

---

## 5. Decision, mechanically

`analysis/decision.json`:

| check | result |
|---|---|
| `H1_target_beats_base` (T_TARGET > 0) | **pass** (+0.00146) |
| `H1_A_target_ge_bar` (≥ 0.003) | **fail** (−0.00103) |
| `H1_S_ge_bar` (≥ 0.003) | pass (+0.00388) |
| `H1_same_sign_both_nulls` | **fail** (both negative) |
| `H1_A_ci_low_gt_0` | **fail** (−0.00401) |
| `H1_S_ci_low_gt_0` | **fail** (−0.00312) |
| `H1_not_tail_driven` (trim5 > 0, ≥50 % molecules) | **fail** (−0.00229, 49.1 %) |
| `H2_B_target_ge_bar` | **fail** (−0.00257) |
| `H2_B_target_ci_low_gt_0` | **fail** |
| `H2_target_does_not_hurt_background` | **fail** (−0.00545 < −0.001) |
| `H2_target_does_not_hurt_all` | **fail** (−0.00303) |
| `H2_raw_direction_consistent` | **fail** (−0.00132) |
| `H2_trajectory_stable` | **fail** (sign of `R_FULL − R_TARGET` flips between steps 5 and 10) |
| probe adequate (`T_FULL > 0.0005`) | pass (0.00402) |
| gates / base / routing support / calibration | all pass |

→ **`NO_SELECTIVE_TRANSFER_EVIDENCE`**: with `FULL` having a real, non-trivial effect, and with
gates, calibration and controls intact, no structure-selective evidence was obtained. This
negates the hypothesis **for this carrier, these keys, these donors and this 10-update probe**;
it does not negate structural learning transfer in general.

## 6. Costs, provenance, reproduction

| item | value |
|---|---|
| GPU | **0.261 A100·h** attached (base 0.250, gates+calibration+arms 0.011); 0.274 h reserved wall time incl. CPU-only scoring; soft 0.7 / hard 1.0 |
| wall clock | ≈38 min from deploy to the last GPU job (hard cap 90 min) |
| host / regime | `res`, `a100-2`, driver 550.163.01, torch 2.5.1+cu124, python 3.12.14 (recorded per run) |
| commits | protocol+code freeze `74fdeb36`, content pinning `54fe196a`, base+provenance `1d116350`, lock `5733e355`, report `HEAD` |
| base checkpoint | `runs/base_LCRCA_s0/best_M.pt` sha256 `bc2ea660…e9570bc` (git-ignored, hash recorded) |
| prediction archive | `predictions/all_arms_predictions.npz` sha256 `c3c153c1…5f1430`, sealed in `analysis/prediction_lock.json` |
| reproduction | `code/sct_assets.py --stage all` → `sct_gates.py` → `sct_intervene.py --stage all` → `sct_eval.py` → `sct_figure.py`, all through `rr` |

Artefacts: `analysis/{provenance,support_audit,mask_audit_plan,engineering_gates,step_calibration,
intervention_stats,prediction_lock,transfer_contrasts,supplementary,decision,compute_ledger,label_access_eval}.json`,
`analysis/{main_table,per_molecule,per_key}.csv`, `analysis/main_table.md`,
`figures/fig{1,2,3}_*.png`, `configs/frozen.json`, `tests/test_sct_core.py` (11 CPU tests).

## 7. Limitations (all pre-registered, all still binding)

1. Rooted `k2` keys are rooted radius-2 **content signatures**, not exact labelled-subgraph
   identities; "the same key" is weaker than "the same local graph".
2. The split is inherited → development evidence, not a blind test.
3. The SSL encoder saw all 10,000 official-train **structures** (donors and queries) without
   labels; this is zero direct property supervision of the target environments, not unseen graphs.
4. The `NULL` controls are matched, not identical (k1 22 %, type 87–88 %, degree 82 %, rarity
   band only) — sufficient to reject a positive claim, insufficient to claim exact exchangeability.
5. Equal update norm ≠ equal prediction change; the norm-matched design compares directions at a
   cost, and the cost (amplification) is itself part of the observed effect.
6. One seed, one carrier, ten steps, 451 donors: a null here bounds *this* probe only.
7. `HEAD_ONLY`/`JOINT` are localisation controls, not a fair performance comparison.
8. Single-seed bootstrap CIs describe query-sample uncertainty at one fixed model state, not
   training variance; all point estimates are first-seed numbers.

## 8. 中文小结

* **结论：`NO_SELECTIVE_TRANSFER_EVIDENCE`。** 在这个 carrier、这套 rooted key、这批供体和 10 步
  更新范围内，没有获得结构选择性证据。
* 完整反向（`FULL`）确实把供体信息搬到了目标查询组：`Q_target` 提升 **+0.00402**，同时
  `Q_background` 变差 **−0.00247**。
* 只保留目标结构路径（`TARGET`）**没有**集中收益：`Q_target` 只有 +0.00146，低于两个同分母的
  非目标对照（+0.00242 / +0.00257），并且是全部臂里对背景伤害最大的（−0.00545）。
* 预注册的核心量 `A_target = −0.00103`（CI 含 0 且下界为负），`FULL − TARGET` 为正
  （`B_target = −0.00257`），同梯度系数对照方向一致（`RAW_TARGET − RAW_FULL = −0.00132`）。
* `S = +0.00388` 只是"选择性伤害"的算术结果，不是"选择性收益"；用它宣称机制成立会是误读。
* `FULL` 的优势属于"累计距离"效应：第 1、5 步两臂几乎无差（甚至 TARGET 略好），第 10 步才反超；
  预注册的轨迹稳定性检查因此失败（第 5→10 步符号翻转）。
* 所有工程门（G1–G12）、校准、等范数、前向恒等、梯度分区（FP32 与 FP64）都通过；
  `HEAD_ONLY`/`JOINT` 表明收益不来自 reader，冻结 reader 也没有阻断迁移。
* 成本 **0.261 A100·h**，38 分钟；本轮不授权下一轮，也不实现任何自动信用路由。

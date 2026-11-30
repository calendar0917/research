# Next direction after SPBA-v0

Written after the audit, from `analysis/` artifacts only. This file states one route,
the evidence that selects it, and the concrete round that would test it. It does not
design a new encoder.

---

## 1. The decision

**Route: local computation — read out and combined, not made deeper or higher-order.**

Explicitly closed for the next round:

| route | closed because |
|---|---|
| (c) structural-interaction factorisation | RICE-CUM is mathematically correct and beats RAW by 0.037, yet is still the weakest family (0.738 vs GINE5 0.634); removing its high-order channels costs +0.047, so the mechanism is real but second-order |
| (d) deep computation | GINE2 vs GINE5 = +0.008, CI [−0.017, +0.029]; frozen layers 4–5 contribute a *constant* offset (mean-substitution cost ≤ 0), and 68% of `D_check` atoms have an unseen level-5 recursive key |
| (b) shared/global computation *as a competing route* | COUNT alone is 0.723; but it is not closed as a *channel* — see below |
| (e) data/supervision priority | the ceiling is molecular novelty (1120 of 1121 evaluation molecules have scaffold support 0 in `D_fit`), which more of the same data does not fix |

Retained and promoted:

- the **late per-root local computation** of the R2 family is where the mechanism lives
  (EARLY costs +0.106), but its value is *not* root binding (UNBIND −0.028) and *not*
  the global scalars (readout `g`-mean −0.012, atom/bond means +0.001);
- the **global structure-count channel is complementary** to local computation:
  a 3-parameter blend of COUNT and GINE5 reaches 0.616 on `D_check` against 0.634 for
  the best single arm under identical folds, and R2+GINE5 reaches 0.605; a monotone
  recalibration of a single model changes nothing (±0.004).

The combination result is the only finding in this round with a large, out-of-sample,
non-calibration effect. It says the two families fail on *different molecules*
(top-20%-hardest Jaccard 0.28–0.33), not that one is uniformly better.

---

## 2. The next round: `local-readout-combination-v0`

One question, one gate, one deliverable:

> **Can a readout that consumes both a per-root local state (≤ 3 hops) and a global
> structure-count channel, and that is invariant to root ordering, beat the best single
> family by more than the blending gain, without extra depth?**

Why this is not "a new architecture": every ingredient already exists and is frozen in
this repository — the GINE backbone, the R2 per-root input blocks, the COUNT design, and
the OOF readers. The round changes only how existing states are *read out and combined*.

### Arms (all on the SPBA unified recipe: 240 epochs, seed 0, Valid-selected)

| id | readout | what it isolates |
|---|---|---|
| `L1-PERROOT-MEAN` | mean over roots of a per-root MLP | baseline; equals today's R2 readout class |
| `L2-PERROOT-ATTN` | permutation-invariant attention pooling over roots (no root ids) | does *weighting* roots beat averaging? |
| `L3-PERROOT-SET` | DeepSets-style sum/mean/max + variance, no attention | is the gain from weighting or just from higher moments? |
| `L4-PERROOT-SET+COUNT` | `L3` concatenated with the frozen 1527-column NORM design (linear branch) | the complementarity hypothesis, end-to-end |
| `L5-BLEND-ORACLE` | today's OOF 3-parameter blend, refit inside each fold | reference: what combination already achieves |
| `L6-DEPTH-CONTROL` | `L3` with 2 vs 3 message-passing layers | confirms depth saturation inside the new readout |

### Pre-declared gates

- **G-combination.** `L4` must beat `max(L3, COUNT)` by ≥ 0.02 `D_check` RMSE with a
  paired scaffold-cluster bootstrap CI excluding 0, *and* not reverse on Official Valid.
  If `L5` already matches `L4`, the conclusion is "combination is a readout problem, not
  a joint-encoder problem" and the honest next step is to productionise the blend, not to
  train a joint model.
- **G-readout.** `L2`/`L3` must beat `L1` by ≥ 0.02, otherwise the per-root readout is
  saturated at "mean" and the round ends with a negative on pooling as well.
- **G-depth.** `L6` with 3 layers must not beat 2 layers by ≥ 0.02; if it does, the SPBA
  depth result was an under-training artefact and must be retracted.

Any of these failing is a *result*, not a reason to redesign.

### What would falsify the SPBA conclusion

1. A 3-layer arm gaining ≥ 0.02 over 2 layers inside a new readout → the depth
   saturation was about the *encoder head*, not the computation.
2. `L4` ≈ `L3` while the post-hoc blend still wins → the complementarity is not
   representable by concatenating the frozen count design (e.g. it needs the *residual*
   signal), which would redirect the round to residual/blend mechanics.
3. Recursive-key readers at l0–2 (0.676) beating every new readout → the count-like
   channel is the real carrier, and the next step is a coarsened key design, not pooling.

### Budget and discipline

- 6 arms × 240 epochs on one A100 ≈ 3 GPU-hours at SPBA rates; cap 6 GPU-hours.
- seed 1 only for contrasts with |Δ `D_check`| ≥ 0.02 that would change the route.
- same hard contract: `D_fit` fit-only, Official Valid selection, `D_check` research
  evaluation, Official Test never read, frozen vocabulary, no re-discovery.
- cross-fitting with 3 `D_fit` scaffold folds is the default reporting mode, because
  in-sample-vs-OOF discrepancies were material in SPBA (e.g. R2 OOF 0.681 vs split-A
  fold-mean 0.670 on `D_check`).

---

## 3. Two concrete follow-ups that are *not* routes

1. **Publication-grade negative report on deep structural identity.** The fragmentation
   table (39k keys, 38.5k with ≤ 5 scaffolds, 68% unseen node mass on `D_check`) plus the
   parent-key substitution (+0.028 vs +0.647 for a global mean) is a self-contained,
   quantified statement about why exact structural dictionaries cannot transfer on
   mol/lipo. It needs no new training.
2. **A cheap robustness check of the 19%-explained COUNT gap.** Re-run
   `COUNT-NORM-LEGACY` / `COUNT-Z-LEGACY` with the historical `default_rng(0)` batch
   order and on CPU: if the gap grows to ~0.03 the historical discrepancy is batch-order
   + device, and the standardisation story is dead. Cost ≈ 5 minutes.

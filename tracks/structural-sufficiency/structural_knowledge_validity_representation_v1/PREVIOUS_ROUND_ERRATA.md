# Previous-round errata — USK-v0 (frozen `e0e993e6`)

These corrections define what the previous round did and did not establish. They are
applied in the current round; no frozen USK-v0 artifact is modified.

## E1 — Local prediction comparisons were in-sample

The headline pair comparison (ADD-NN 0.623, XGB-ALL 0.917, COUNT-ALL 0.794, LCRC-A 0.884)
was computed mainly on the official **Train** pool, with a molecule-disjoint subset that is
still label-seen (both endpoints were used to fit every frozen Train model). It measures
fit/prediction consistency on seen molecules, not unseen-molecule generalisation. The
D_check numbers are also not independent for the full-Train models: D_check ⊂ Train. The
sentence "the additive model is the weakest arm on local change" therefore conflated two
claims: *it fails on seen edits* (supported) and *it extrapolates worse to unseen
molecules* (needs a genuinely held-out pool and a D_fit-only model). Current round: every
pair row carries an explicit identity (`IN_SAMPLE_FIT`, `INTERNAL_CHECK`, `VALID_SELECTED`,
`EXPOSED_DEVELOPMENT_TEST`, `HELD_OUT_MOLECULE`), and D_fit-only models supply the
held-out-molecule comparison.

## E2 — COUNT-ALL is not a size-only baseline

USK-v0's `COUNT-ALL` consumes the full structure vocabulary plus size/count terms, not just
molecular size. Its local-pair direction advantage over ADD-NN cannot be read as "simple
size is better than explicit structure". Current round trains a true `SIZE-ONLY` arm on the
two size terms alone and reports it separately from COUNT-ALL.

## E3 — Intervention A used GINE, not the specified ADD-NN

The REALPAIR/NULLPAIR intervention was executed on a GINE backbone; the pair-loss weight,
NULL pairing, batch RNG, dropout and BatchNorm execution also deviated from the intended
additive-model test. The original proposition — real molecular-pair supervision on the
ADD-NN readout — is `NOT_TESTED`. This round does **not** rerun that intervention.

## E4 — Normalised-value changes were mixed with real count changes

`phase2_analysis.py` tested family change with the normalised inputs `count/sqrt(N)`
directly. A structure whose integer count is unchanged can therefore appear "changed"
when the molecule size changes. Every changed-structure and family statement in the
current round is computed from integer counts; normalized-only changes are reported as a
separate quantity. The previous family-failure ordering is remade once from true counts.

## E5 — MMP endpoint attributes could be misaligned

`phase1_mmp.py::build_pairs` sorted `frag_a/frag_b` lexicographically but carried
`frag_heavy_a/frag_heavy_b` (and the cut identities) from the unswapped enumeration order.
Downstream orientation flipped graph IDs, fragment strings and heavy counts by one rule
without a single endpoint record, so fragment key, heavy count, attachment atom and cut
bond were not guaranteed to describe the same endpoint. The current round stores and
swaps a complete endpoint record `(graph_id, fragment_key, fragment_heavy, core_key,
attachment_atom, cut_bond)`, reconstructs each endpoint molecule from core+fragment, and
reports excluded pairs. Unordered endpoint labels and predictions are re-derived from the
corrected records. `NOT` assuming the historical transformation keys had correct labels.

## E6 — Family parameter transfer is not full family identification

USK-v0's counterfactual showed that selected parent/child parameter shifts leave the
*family total* and the prediction unchanged. That is a partial algebraic invariance for
the tested families, not uniqueness of every family's total contribution and not
identification of the individual member functions. Current round reports family-level
quantities as such and does not promote them to causal or uniquely identified single
structures.

## E7 — Internal diagnostics used D_check for selection and mixed Train/Fit statistics

`H-DIAG-MLP` and `L-DIAG-JOINT` selected checkpoints on D_check. Some HIV diagnostic
inputs standardised size terms on official Train while the model was fitted on D_fit. The
internal `test` field sometimes denoted D_check rather than official Test. The current
round derives every result's evidence identity from the actual stored row IDs and the
actual selection set, never from a filename, and all CHECK/fold preprocessing uses the
actual fitting rows only.

## Consequences for the previous report

The previous report's Sections 2–4 remain usable for *what the frozen Train models do on
seen data* and for the algebraic identifiability results. Its **cross-model local
generalisation ranking is not established**; its **size-only interpretation of COUNT-ALL**
is wrong; its **intervention conclusion applies to GINE, not ADD-NN**; its **family change
attribution is contaminated by normalisation**; and its **MMP transformation keys need the
corrected endpoint table** before reuse. The current report replaces those specific claims
and marks anything it cannot re-test as `NOT_TESTED` or `UNRESOLVED`.

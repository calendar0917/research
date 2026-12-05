# PROTOCOL — observable structure, observable function interface

Round: `observable_structural_function_interface_8h_v0`
Base commit: `658f2ad1` (repository `calendar0917/research`).

This file records the design **as executed**. The problem statement, model
form, controls, thresholds and stop rules were fully specified by the designer
(`/home/calendar/Downloads/temp.md`); the executor implements, freezes, runs and
reports. No model, hypothesis or hyper-parameter was added.

## 1. Question split

| ID | Question | Branch |
|---|---|---|
| Q1 | Does keeping the real structural organisation (source-position binding) have predictive value over mixing source states inside the same structural objects? | A |
| Q2 | Can structural function be described by observable reference-structure responses? | B2 (oracle) |
| Q3 | Can a graph model recover those function coordinates without reading query labels? | B3 (not executed, see §7) |
| Q4 | Does this computation keep competitive prediction and improve generalisation? | C (not executed, see §7) |

## 2. Shared real structure object

* Cuts are enumerated on the real attributed graph (`osfi_cut.find_bridges`),
  inherit the frozen SFEC rule (`configs/sfec_v0.json` of
  `structural_functional_equivalence_v0`): smaller side is `S`, `1 ≤ |S| ≤ 8`,
  `|C| ≥ 6`, `|C| ≥ 2|S|`, single bonds only.
* Each side keeps its real port atom plus an explicit attachment dummy that
  carries the original cut bond type (SFEC `_fragment_mol` semantics; the code
  is copied verbatim into `osfi_cut.fragment_mol`).
* `G = Assemble(C, S, attachment)` is verified for every cut: real atoms appear
  exactly once, every real edge appears exactly once with its bond attribute,
  both dummy bonds carry the cut bond type, and all node attributes match.
* One cut per molecule: the smallest
  `SHA256("osfi-v0/cut|" + C_key + "|" + S_key + "|" + bond_type)`.
  `C_key`/`S_key` are canonical isomeric SMILES (MolLipo, PCQM) or the exact
  canonical adjacency code (typed ZINC). Selection is therefore independent of
  node numbering, and the encoder is permutation invariant (gate 11/12).
* Molecules without an eligible cut go through the shared fallback: the whole
  graph through the same `ENC` and one shared scalar `Linear(96, 1)` readout.
  Cut coverage is reported; fallback is never used for a molecule that has a cut.

## 3. Fixed measurement carrier

`ENC`: width 96, `Linear(in,96)→SiLU→Linear(96,96)` for nodes, the same for
edges, three independent blocks
`m_i = Σ_{j→i} SiLU(h_j + e_ji)/√max(1,deg_i)`,
`h_i' = LayerNorm(h_i + FFN_l([h_i, m_i]))`, `FFN_l: 192→192→96`,
pooling `[h_root, mean(h_real), Σh_real/√max(1,n_real)] → 288 → 96 → SiLU`.

Node input: one-hot raw discrete attributes (atomic number / ZINC atom type,
formal charge, H count), dummy flag, attachment-root flag, root-distance bucket
`0,1,2,3,4+,ROOTLESS`. Edge input: one-hot raw bond type. No structure-type
embedding, no molecule id, no functional-group label, no LCRC statistics, no
global descriptor, no precomputed prediction.

`BIND` uses the true `h_j`; `MEAN` replaces it by the mean state of the source's
group `(dummy flag, root-distance bucket)` inside the same fragment, keeping
target identity, in-degree, edge attributes and all node features. Parameter
names, shapes, initialisation, batch order and optimiser recipe are identical
between BIND and MEAN.

## 4. Branch A (executed)

MolLipo (`Fit` 2856 / `Dev` 504 from the frozen D0 split, Official Valid never
touched) and PyG ZINC (official Train 10k / Valid 1k), arms
`FULL`, `CUT-DENSE-BIND`, `CUT-DENSE-MEAN`, trained with the frozen recipes
(`configs/osfi.json`). MolLipo: 240 epochs, batch 64, AdamW 3e-4→1e-5,
wd 1e-4, 5-epoch warmup + cosine, MSE on Fit-standardised targets, dropout 0.10,
per-epoch full Dev, strict best Dev RMSE. ZINC: 600 epochs, batch 128,
AdamW 1e-3→1e-5, wd 1e-5, 500-step warmup + cosine, raw-y L1, dropout 0,
strict best Valid MAE. seed 0, FP32, no AMP, clip 5, no early stopping;
best/final/last20 are all reported.

## 5. Branch B1/B2 (executed)

Panel source: SFEC `cells_pcqm_train_1m` (+ `universe`, `C`/`S` tables),
single-bond cells, exact unique `(C,S)` cells with exactly one distinct
full-molecule identity, Train-1M allowlist enforced on `row_id`.

Context split `SHA256("osfi-v0/context-split|"+C_key)%100`: `<70` Fit,
`[70,85)` Monitor, `≥85` Check, computed before any label read. Reference
structures are selected greedily by structural coverage of Fit contexts (ties:
Fit molecule document frequency, then canonical key). Contexts keep all
references plus at most four non-reference cells chosen by fixed hash; they are
accepted in fixed hash order and rejected on any full-molecule identity
overlap, with the full rejection log frozen in `analysis/panel_freeze.json`.
`data/panel_manifest.csv` is written before the first label read.

Oracle (Fit only, no deployment claim): for every non-reference `S` with
sufficient Fit support, `d(C,S) = a(S) + w(S)^T ψ(q*(C))` fitted by
intercept-unpenalised ridge (`λ=0.01` on standardised q, target scaled by the
Fit label SD), with `ψ` = identity (LINEAR) or `ψ(q)=concat(q, q_i q_j, i≤j)`
(QUADRATIC). Controls: `ZERO`, `PAIR`, `PAIR_Q` (SFEC `q_id` conditional median,
shrunk by `n/(n+10)`), `ORACLE_NULL` (within-split, within-`q_id` cyclic
permutation of the real q vectors, refit). Promotion is decided on Monitor only.

## 6. Decision rules

* Branch A `BINDING_PREDICTIVE_SIGNAL` requires the frozen improvements
  (MolLipo ≥0.020 RMSE, ZINC ≥0.003 MAE), a consistent final/last20 direction
  and normal training/intervention diagnostics. Carrier eligibility requires
  `best ≤0.600` (MolLipo) / `≤0.090` (ZINC) and `≤1.12×` the FULL arm.
* Branch B promotes only if the oracle beats the better direct control by ≥10%
  relative **and** ≥0.020 eV absolute with a consistent context-equal direction,
  a positive margin over NULL (or an unusable NULL), and non-degenerate q.
* Branch C requires branch B feasibility **and** the branch A carrier gate
  **and** the small-dataset reference-support gate.

## 7. Executed queue (frozen before results)

| Unit | Status |
|---|---|
| MolLipo FULL / CUT-DENSE-BIND / CUT-DENSE-MEAN | executed |
| ZINC FULL / CUT-DENSE-BIND / CUT-DENSE-MEAN | executed |
| PCQM B1 panel freeze + support audit | executed |
| PCQM B2 oracle (Monitor decision, then one frozen Check evaluation) | executed |
| PCQM B3 six-arm neural interface | `NOT_EXECUTED` — oracle screen did not promote |
| MolLipo / ZINC branch C | `NOT_EXECUTED` — branch B not feasible |

## 8. What this round cannot claim

Even with positive results it only supports: the specified reference structures
and observable response space have worth-further-study evidence on the tested
tasks, split and single seed. It cannot claim chemical causality, uniqueness of
the function coefficients, optimality of the reference decomposition, resolution
of implicit propagation, generally stronger generalisation for non-statistical
models, a cross-task structural function dictionary, or state of the art.

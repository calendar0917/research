# PROTOCOL — 双位置真实结构组合与预测缺口审计

Round: `task_grounded_structural_coupling_audit_v0`
Status: **frozen before the first label read**. `analysis/rectangle_manifest.csv`
(4,933 PCQM Train + 333 PCQM Valid + 140 MolLipo rectangles) was written from
structure and molecule identity only; `analysis/rectangle_labeled.csv` was
created afterwards. The file timestamps and the separate code paths record this
order.

## 0. Fixed inputs (read-only)

| item | choice |
|---|---|
| base commit | `27d14c36` (= `origin/main` at start) |
| MolLipo | isolated Official Train 3,360 from `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, SHA-256 `f737da46…38c4`; D0 Fit2856/Dev504 identity from `acra_relation_generalization_pilot_v1/data/split_train_sub_dev.json` |
| ZINC | isolated Official Train10000 raw type codes; **not decoded** |
| PCQM cuts | frozen SFEC v0 `cells_pcqm_{train_1m,valid}.*` |
| PCQM labels | `structural_functional_equivalence_followup_v1/data/pcqm_labels.npy`, read through mol→row_id allowlists only |
| primary64 | frozen SFEC v0 `universe.npz::primary`; never re-selected by label |
| W3 | `lcrc_pcqm4mv2_efficiency_width_v1/runs/PCQM_W3_1M/checkpoint_best_valid.pt` |
| state replay | `structural_state_action_v0/code/ssa_{data,state,records}.py` (imported, not rewritten) |
| Test | never indexed, never read |

## 1. Two-site object

`G = Assemble(C, S, T)` with an ordered port 1 (from the SFEC one-cut context)
and an ordered port 2 (a second real single bridge inside `C`).
`G00/G10/G01/G11` are the four real molecules, `I = y11 − y10 − y01 + y00`.

Frozen structural limits: `1 ≤ |S|,|T| ≤ 8`, `|C| ≥ 4`, two distinct core
attachment nodes, single-bond bridges only, no overlapping edit regions.
`T` must be one of the frozen primary64 S types (its rooted fragment key is
already in the vocabulary).

## 2. Ports and canonical identity

* core key = canonical isomeric SMILES of `C0` with the two port dummies carrying
  RDKit atom-map numbers 1 and 2 (node renumbering invariant; swapping the ports
  gives a different key);
* `core_group_key = min(key, port_swapped_key)` groups cores independently of
  port numbering, so both layouts land in the same Fit/Check group;
* edit direction: `E1 = min(S0,S1) → max(S0,S1)` by canonical fragment key
  lexicographic order, likewise `E2` for `T`; flipping one axis flips the sign
  of `I`, exchanging both axes leaves `I` unchanged;
* `edit_pair` = unordered `{E1, E2}` with the actual port assignment kept in the
  manifest.

## 3. Selection and de-duplication (label-blind)

1. one `(C,S)` cell must map to exactly one real molecule, else the cell is dropped;
2. four endpoint molecules must be pairwise distinct;
3. fixed hash order, at most 16 rectangles per core group;
4. cores visited in fixed hash order; a molecule already used by an earlier core
   cannot enter a later core group (global molecule-disjoint greedy);
5. every accepted rectangle is independently reassembled from `C0 + S + T` and
   must equal the stored canonical isomeric SMILES of all four molecules.

PCQM caps: 100,000 Train contexts and 30,000 Valid contexts in `hash64` order.

## 4. Split

`hash(core_group_key) % 100 < 75 → Fit`, else Check. Frozen before labels.
No complete molecule crosses roles (clashes are moved to Check; observed 0).

## 5. Qualifying gate (preregistered)

Fit ≥100 rect / ≥30 cores; Check ≥50 rect / ≥20 cores; ≥10 edit-pair types with
≥3 Fit cores and ≥2 Check cores; ≥50 Check rectangles in those types; zero
molecule cross-role; ≥2 distance bins with ≥10 cores each.
Bins: `1-2`, `3-4`, `5-6`, `7+`.

Failure ⇒ `INSUFFICIENT_TWO_SITE_SUPPORT`; no confirmatory claim from B/C.

## 6. Probes (scientific instruments, not an architecture)

B0 `I_hat = 0`; B1 `n/(n+5) × median_Fit(I | pair)`, unseen → 0;
LOCAL and REL as specified in the task §8.3/§8.4; REL-NULL permutes only the
relation block inside `(edit_pair, core-size bin)` strata, independently per role.

Fixed recipe: target `I_true / scale_I` with `scale_I = max(mean_Fit|I|, 1e-8)`;
numeric features standardised with Fit statistics; categorical vocabulary from
Fit only; unseen Check categories all-zero; unpenalised intercept;
`weighted_mean((I_hat−I)^2) + 0.01‖w‖²`; every core carries equal total weight;
λ never searched.

Metrics: MAE, RMSE, core-equal MAE, edit-pair-type macro MAE, Pearson, Spearman,
direction accuracy on `|I_true| ≥ 0.05·scale_I`, skill vs B0; main evaluation on
the repeated-pair Check subset, falling back to all Check when that subset is
smaller than 50 rectangles / 20 cores (declared here, not after seeing results).
2000 paired core bootstrap; same Check rows for every method.

## 7. Model audit

Frozen W3 on Official Valid two-site rectangles; exclude molecules shared with
the Train1M prefix (none found); report endpoint errors, `I_model`, `r_model`,
and the same-method comparison. Official Valid was used in historical development
and is **not** a blind test.

`d_rel = I_REL − I_LOCAL` and the `I_model + d_rel` diagnostic are executed only
if the REL relation signal passes §9. Otherwise `NOT_APPLICABLE_NO_RELATION_SIGNAL`.

## 8. State mechanism

`U(G)=Σ_v φ(h_v)`, `g(G)`, frozen `H`; `H(U,g) == f(G)` within `1e-5 eV`.
Local record double difference is an integer multiset subtraction of canonical
root-record digests. Classes: R0 (records and g additive), R1 (records additive,
g not), R2 (records not additive). Budget ≤2,000 rectangles / 8,000 molecules by
fixed hash; no extra attribution algorithm.

# REPORT — structure_role_response_v0

- Round: `tracks/structural-sufficiency/structure_role_response_v0/`
- Protocol: `PROTOCOL.md` + `configs/experiment.yaml`, frozen in commit
  `857bf527836b876c63c12420ad945c2abd8e922e`.
- Stage 0 / checks revision: `857bf527`; rr run
  `srr-prep-20261204-184635-7667ba7f` (exit 0, 2026-12-04 18:59:09).
- Formal training revision: `e12b2449d63dda81b8334500348db5e97634b5e0`
  (only an inherited-import-path fix; no scientific definition changed).
- Post-check / analysis revision: `eee8b508554f` plus the closing report
  commit. Formal training units all ran on `e12b2449`; no code changed during
  any unit.
- Execution regime: `res` / `a100-2`, 2 × A100-SXM4-40GB, driver
  `550.163.01`, torch `2.5.1+cu124`, process backend. GPU0 was occupied by an
  unrelated external process; every timing/training/post unit ran sequentially
  on GPU1 (`CUDA_VISIBLE_DEVICES=1`).
- Data: isolated MolLipo Train/Valid cache
  `common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`, sha256
  `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`;
  Train 3,360 molecules / 90,514 atoms, Valid 420 / 11,467.
  **Official Test was never constructed, read or evaluated**
  (`test_accessed=false` in every artifact).
- Formal units: 15/15 (5 arms × 3 seeds); NULL gate passed, so no arm was
  skipped. Tests: 9 passed.

**One-sentence conclusion.** The real-data dictionary and codec work: 3,780/3,780
RAW attributed graphs decode exactly and predictions are reproducible from the
decoded structures, but the fixed linear four-dimensional role-response model
is not competitive (mean Final gap to the fair RAW-GNN +0.2128), and neither
the second moment nor real cross-role co-occurrence gives a repeatable gain;
the overall frozen rule gives **Case E**.

---

## 1. Discovered structures and effective roles

Stage 0 enumerated all connected induced subgraphs of size 1–5 in Train and
selected by document frequency only (singletons all kept; non-single min
document frequency 10; max 128 per size; max 512 non-single; ties by canonical
key). The frozen dictionary contains:

| size k | types | automorphism orbits | radius-2 eligible roles |
|---:|---:|---:|---:|
| 1 | 28 | 28 | 28 |
| 2 | 89 | 168 | 168 |
| 3 | 128 | 364 | 364 |
| 4 | 128 | 479 | 286 |
| 5 | 128 | 612 | 172 |
| **total** | **501** | **1,651** | **1,018** |

So 501 real attributed structure types were discovered; 1,651 exact
automorphism orbits exist, of which **1,018 are effective response roles** under
the strict rule `max distance from the role root inside the dictionary type <= 2`.
All singleton, 2-node and 3-node orbits are eligible; only 59.7% of 4-node
orbits and 28.1% of 5-node orbits are eligible. This is the main structural
coverage limitation of v0: the dictionary does **not** express the full RAW-GNN
radius-2 input.

Dictionary identity and support:

- content sha256 `82fc1fa74ace99ff8dd9f48e7fa7c21eef7350e60734849a715366c2c4f3976a`
- role-registry sha256 `e75ea37a461af28dcebe75550d029a8aaa90ac569ad441be3739dda199790e32`
- final `data/dictionary_v1.npz` sha256
  `0eebb62d43562d7609fdf74bbb1ef323121416e0f2ef61c867dc57b1e561b375`
  (16,697 B)
- full entries/support/source JSON:
  `data/dictionary_entries_v1.json`, 279,640 content bytes, text sha256
  `adc80e3f92a3091ba6477b2a3111cd5440899f5e69dbda0708c1c94ee2668005`;
  file sha256 `d0d0c43dcdcbfb687f9db8722f2baf85343ff8b558bd2a916fbaeea9c01b783d`.
- Support values and one real Train source instance per type are in the npz and
  in `analysis/dictionary_examples.json`; the top-5-per-size visualisation is
  `figures/dictionary_examples.png` (20 rows, sha256
  `8d63561381e4f011bfe375f13ec4ce6282cf055c99a01c3abf811febb8651d73`).

The selected types are dominated by frequent C–C/C–O/H-containing fragments
because selection used document frequency, not labels or task relevance. The
report does not assign chemical or task semantics to them.

**Metadata correction (no content change).** `srr_prepare` saved the dictionary
once before matching and again after filling `role_occ_freq`. The first save
hash was `47f16997…`; the final content/role hashes are unchanged and the final
file is `0eebb62d…`. Stage-0/coverage/manifest hash fields were updated to the
final save and `analysis/provenance.json` records the correction. The cache
manifest's earlier `null_gate_pending=true` was also written before the gate;
it is now updated from `analysis/null_gate.json`. All checks and every formal
unit loaded the final npz verified by the cache manifest.

---

## 2. Train / Valid coverage

All 3,780 graphs were matched against the frozen dictionary; counts below are
from `analysis/coverage.json`.

| quantity | Train | Valid |
|---|---:|---:|
| graphs | 3,360 | 420 |
| real atoms | 90,514 | 11,467 |
| physical bonds | 98,561 | 12,585 |
| all matched instances | 526,663 | 65,589 |
| non-single matched instances | 436,149 | 54,126 |
| atom coverage, any instance | 90,514 / 100.000% | 11,463 / 99.965% |
| atom coverage, non-single instances | 99.874% | 99.808% |
| bond coverage, any instance | 98,375 / 98,561 = 99.811% | 12,556 / 12,585 = 99.770% |
| bond coverage, non-single instances | 99.811% | 99.770% |
| selected sparse-cover instances | 31,675 | 4,019 |
| residual uncovered atoms | 18 (0.0199%) | 5 (0.0436%) |
| residual uncovered bonds | 12,962 (13.15%) | 1,798 (14.29%) |
| fallback unseen-label atoms | 0 | 4 (0.0349%) |
| fallback unseen-label molecules | 0 | 2 (0.476%) |
| mean matched instances / graph | 156.74 | 156.16 |

The exact bond-coverage rows are `98,375` covered of `98,561` physical bonds
for Train (`99.811%`) and `12,556` of `12,585` for Valid (`99.770%`). The Valid
unseen labels are the singleton categories
`338` and `552`; four atoms in two molecules receive exact zero response. No
new Valid role or fallback parameter was learned.

The sparse cover keeps only 31,675 / 526,663 (6.0%) Train and 4,019 / 65,589
(6.1%) Valid matched instances, while every prediction uses **all** matches.

---

## 3. Exact reconstruction and actual encoding cost

The codec is a CODE-COVER-style greedy cover using actual serialized-byte gain,
accepts only strictly positive net gain, and was decoded by an independent
decoder that reads only the frozen dictionary and the code.

**3,780 / 3,780 graphs reconstruct exactly**: all real nodes, node whitelist
attributes, all physical bonds, and bond attributes. `decoder_rematch_mismatches
= 0` for both splits; `analysis/checks_pretrain.json` group `codes_exact` is
true. The decoder was also re-run on 80 graphs and the decoded graphs were
re-enumerated; `compute`, `decoder_rematch`, `induction_real`,
`induction_synthetic`, `renumbering` and `instance_maps` all pass.

Actual serialized costs (raw atom+bond baseline vs structural code):

| split | baseline bytes | code bytes | fraction | mean code B/graph |
|---|---:|---:|---:|---:|
| Train | 517,534 | 228,902 | 44.23% | 68.13 |
| Valid | 65,772 | 29,409 | 44.71% | 70.02 |
| total | 583,306 | 258,311 | 44.28% | — |

The npz archive of codes is 166,138 B. The frozen dictionary npz is 16,697 B;
its full entries JSON is 279,640 B. If the dictionary npz is charged once on
top of the codes, the 3,780-graph total is 275,008 B = 47.15% of the raw
baseline; if the full JSON is charged, it is 535,619 B = 91.83%, i.e. not a
compression win at this corpus size. The JSON amortised over 3,360 Train
molecules is 83.23 B/molecule (npz: 4.97 B/molecule). Compression bytes are
**not** a compute-speedup claim.

---

## 4. Can decoded structures independently reproduce instances and prediction input?

Yes. The decoder never reads the original graph. From the decoded graph the
pipeline re-enumerates all matched instances, rebuilds the role-incidence matrix
`X`, recomputes `Z = X A`, and compares to the cache built from the original
graph. `analysis/checks_pretrain.json` reports:

- `codes_exact`: 3,780 graphs, 0 bad;
- `decoder_rematch`: 80 graphs, 0 bad;
- `compute`: 60 graphs, 0 bad;
- `instance_maps`: 30 graphs / 2,878 instances, 0 bad;
- `renumbering`: 50 graphs × 3 random atom renumberings, 0 bad;
- `induction_real` / `induction_synthetic`: all pass.

The prediction cache is therefore not allowed to read structure that the code
did not retain; the decoder-rematch and X/Z identity checks enforce this.

---

## 5. RAW-GNN-V: fair reference, three seeds

RAW-GNN-V is the untouched fair GX-EGO2 GINE reference: 28 node + 5 edge
whitelist, induced radius-2 ego, 5 layers, width 128, original root-only BN and
physical-atom dropout, 128→4 projection, SN-V readout, no Global and no Q.
It has 464,646 parameters (340,485 encoder, 512 response, 123,649 predictor).

| seed | Train@final | Best Valid (epoch) | Final Valid | Last20 Valid | A100 h |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.129035 | 0.603747 (181) | 0.629515 | 0.626065 | 0.2047 |
| 1 | 0.130797 | 0.602067 (153) | 0.632957 | 0.630430 | 0.2057 |
| 2 | 0.129066 | 0.585579 (116) | 0.607457 | 0.605299 | 0.1954 |
| **mean ± std** | 0.129632 ± 0.001009 | 0.597131 ± 0.010040 | **0.623310 ± 0.013836** | **0.620598 ± 0.013428** | 0.6058 |

Only seed 2 individually reaches both historical strong coordinates
(Final ≤ 0.625781 and Last20 ≤ 0.623320); seeds 0 and 1 are slightly above.
The three-seed means are below both coordinates, but this is not a claim that
every seed reaches the historical strong model.

---

## 6. All dictionary arms: complete actual performance

Common architecture: `Z = X A`, `A ∈ R^{P×4}` (P = 1,018), SN-V readout
`[S,M,V,T]` width 14, predictor `14→192→SiLU→Dropout(0.10)→1`. DICT-S,
DICT-V and DICT-V-NULL each have 7,145 parameters (A 4,072 + predictor
3,073); DICT-COUNT has 196,225 parameters because its input is `P+2` and is
not parameter-matched.

| arm | seed | Train@final | Best Valid (epoch) | Final Valid | Last20 Valid | A100 h |
|---|---:|---:|---:|---:|---:|---:|
| DICT-S | 0 | 0.495858 | 0.769113 (124) | 0.780066 | 0.780306 | 0.0139 |
| DICT-S | 1 | 0.492172 | 0.833575 (199) | 0.841979 | 0.841909 | 0.0156 |
| DICT-S | 2 | 0.470065 | 0.809015 (69) | 0.862682 | 0.862601 | 0.0147 |
| **DICT-S mean** | | 0.486032 | 0.803901 | **0.828242** | **0.828272** | 0.0443 |
| DICT-V | 0 | 0.475088 | 0.760587 (124) | 0.787536 | 0.787570 | 0.0385 |
| DICT-V | 1 | 0.479341 | 0.865161 (233) | 0.874416 | 0.874695 | 0.0380 |
| DICT-V | 2 | 0.457046 | 0.800800 (98) | 0.846352 | 0.846003 | 0.0363 |
| **DICT-V mean** | | 0.470492 | 0.808849 | **0.836101** | **0.836089** | 0.1128 |
| DICT-V-NULL | 0 | 0.485243 | 0.763122 (124) | 0.774756 | 0.774874 | 0.0337 |
| DICT-V-NULL | 1 | 0.485119 | 0.854372 (199) | 0.859984 | 0.860126 | 0.0354 |
| DICT-V-NULL | 2 | 0.462565 | 0.794186 (94) | 0.832957 | 0.832508 | 0.0330 |
| **DICT-V-NULL mean** | | 0.477642 | 0.803893 | **0.822566** | **0.822503** | 0.1022 |
| DICT-COUNT | 0 | 0.057430 | 0.771956 (159) | 0.782769 | 0.782229 | 0.0130 |
| DICT-COUNT | 1 | 0.057568 | 0.779696 (220) | 0.788423 | 0.788312 | 0.0145 |
| DICT-COUNT | 2 | 0.056695 | 0.779848 (184) | 0.788948 | 0.789130 | 0.0107 |
| **DICT-COUNT mean** | | 0.057231 | 0.777167 | **0.786713** | **0.786557** | 0.0382 |

The enormous train/validation gap — DICT-V train 0.4705 vs Valid 0.8361,
DICT-COUNT train 0.0572 vs Valid 0.7867 — is a central descriptive result:
the fixed high-dimensional role-count representation fits Train very well and
does not transfer. No early stopping was used, per protocol.

---

## 7. DICT-V vs fair RAW-GNN-V

Sign convention: `delta = R_DICT-V - R_RAW-GNN-V`; positive means DICT-V is
worse. `last20` and `best` are point differences; the bootstrap below is for
Final, using 2,000 paired resamples over aligned Valid row ids with seed 1703.

| seed | Δ Final | Δ Last20 | Δ Best | Final bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 0 | +0.158020 | +0.161505 | +0.156840 | [+0.096844, +0.221153] |
| 1 | +0.241459 | +0.244265 | +0.263094 | [+0.139711, +0.369615] |
| 2 | +0.238895 | +0.240704 | +0.215221 | [+0.168991, +0.308564] |
| **mean** | **+0.212792** | **+0.215492** | **+0.211718** | — |

All three seeds are worse by a large margin, and every Final CI is strictly
above zero. `EXPLICIT_RESPONSE_COMPETITIVE_SIGNAL` is **false** (the fixed
criterion required both mean gaps ≤ +0.020).

---

## 8. Is the second moment repeatedly valuable?

Pre-registered gain: `Δ_V = R_DICT-S - R_DICT-V`; positive means adding the
real second moment helps.

| seed | Δ_V Final | Δ_V Last20 | Δ_V Best | Final bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 0 | −0.007470 | −0.007264 | +0.008526 | [−0.025577, +0.011169] |
| 1 | −0.032437 | −0.032786 | −0.031586 | [−0.098785, +0.011591] |
| 2 | +0.016330 | +0.016598 | +0.008215 | [−0.008586, +0.042887] |
| **mean** | **−0.007859** | **−0.007817** | **−0.004948** | — |

Only seed 2 has a positive Final gain; the mean is negative. The fixed
criterion (all three positive, mean Final ≥ +0.010, mean Last20 positive) is
not met. `MOMENT_COMPUTATION_REPEATED_SIGNAL` is **false**. Under this fixed
configuration the real second moment gave a slight observed loss, not a
repeated benefit.

---

## 9. Real role co-occurrence vs the analytic de-organised control

The NULL gate ran before formal training: 8 probes, seed 1703, floor 0.001.
The fraction of Train graphs with at least one probe satisfying `r ≥ 0.001` was
`0.999702` (median relative change 0.1646; 1% 0.0431, 90% 0.2766), so the gate
passed and DICT-V-NULL was trained. The test was numerically sensitive, not
near-identity.

Pre-registered gain: `Δ_org = R_DICT-V-NULL - R_DICT-V`; positive means real
cross-role organisation helps relative to the analytic within-atom-category
permutation second moment.

| seed | Δ_org Final | Δ_org Last20 | Δ_org Best | Final bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 0 | −0.012780 | −0.012696 | +0.002535 | [−0.029777, +0.002301] |
| 1 | −0.014432 | −0.014569 | −0.010789 | [−0.058621, +0.018155] |
| 2 | −0.013395 | −0.013495 | −0.006614 | [−0.032032, +0.004293] |
| **mean** | **−0.013536** | **−0.013587** | **−0.004956** | — |

All three Final directions are negative: the analytic de-organised V was
slightly **better** than the real V. `TRUE_ROLE_COOCURRENCE_REPEATED_SIGNAL` is
**false**. This does not prove that real structural organisation is generally
useless; it says that in this fixed dictionary/linear-response/predictor
configuration, preserving real cross-role alignment did not add predictive
value and was slightly harmful.

Fixed-weight intervention (not a retrained NULL): keep A and predictor fixed,
replace real V by V_null on Valid.

| seed | RMSE real | RMSE null | ΔRMSE (null − real) | raw prediction RMS change | second-moment RMS real → null |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.787536 | 0.785676 | −0.001860 | 0.115739 | 1.0579 → 1.0040 |
| 1 | 0.874416 | 0.876908 | +0.002492 | 0.150582 | 0.9889 → 1.0009 |
| 2 | 0.846352 | 0.850149 | +0.003797 | 0.148782 | 0.8949 → 0.9516 |

The intervention changes predictions substantially but changes RMSE only by
about ±0.002–0.004, with mixed sign. It therefore shows dependence on V but not
a consistent benefit from real V. This descriptive intervention does not
replace the retrained NULL comparison.

---

## 10. DICT-V vs the complete role-count bag

Sign convention: `delta = R_DICT-V - R_DICT-COUNT`; positive means the
low-dimensional model is worse. DICT-COUNT is the full `(P+2)→192→…` role-count
MLP with Train-fitted column standardisation.

| seed | Δ Final | Δ Last20 | Δ Best | Final bootstrap 95% CI |
|---:|---:|---:|---:|---:|
| 0 | +0.004767 | +0.005341 | −0.011369 | [−0.079243, +0.078023] |
| 1 | +0.085993 | +0.086383 | +0.085464 | [−0.030385, +0.221376] |
| 2 | +0.057404 | +0.056873 | +0.020952 | [−0.030019, +0.136801] |
| **mean** | **+0.049388** | **+0.049532** | **+0.031682** | — |

DICT-COUNT is better on Final in all three seeds (the seed-0 gap is small,
0.0048); the mean gap is +0.0494. The low-dimensional model is **not** better
than the full count bag under this protocol. `DICT-S` vs `DICT-COUNT` has mean
Final +0.041529 (S worse), with seed 0 slightly favouring S (−0.002703) and
seeds 1–2 favouring COUNT, so the four-dimensional count bottleneck does not
show a repeatable advantage either.

This comparison does not imply that DICT-COUNT beats all possible count
methods, nor that DICT-V would beat a differently regularised count model.

---

## 11. Response traceability, response statistics, and intervention

Yes, the four-dimensional response is exactly traceable to real structures.
`analysis/trace.json` (DICT-V seed 0) contains five Train molecules. For every
selected atom, each entry reports the dictionary type, role/orbit, occurrence
count, per-role response `a_p`, contribution `X[v,p] a_p`, the local radius-2
RAW subgraph, and the final `z_v`. Verification in the analysis:

- for all five atoms, `sum_p contribution_p == z_v` exactly (max abs diff 0);
- for every entry, `contribution == count × role_response` exactly;
- `recompute_passes = true` for all five.

| graph | atom | category | entries | local r2 nodes / bonds | z (4 channels) |
|---:|---:|---|---:|---:|---|
| 0 | 7 | c07/q2/h0 | 15 | 8 / 7 | [−2.2142, 1.6975, −1.0485, −5.6080] |
| 1 | 6 | c02/q2/h3 | 3 | 3 / 2 | [0.3738, −0.5898, −0.8010, −0.6501] |
| 2 | 7 | c02/q2/h2 | 6 | 6 / 5 | [0.0457, −1.8250, 0.8423, −0.5684] |
| 3 | 6 | c02/q2/h0 | 10 | 8 / 7 | [−0.3684, 0.3917, 0.2960, −0.3092] |
| 4 | 5 | c03/q2/h0 | 14 | 8 / 6 | [−0.6001, 0.7494, 0.0816, 2.1721] |

DICT-V seed-0 response statistics (all three seeds in
`analysis/response_analysis.json`):

- A range: [−1.6057, 1.8169], mean |A| 0.2361; singular values
  11.6155, 8.9582, 8.8754, 8.8220; numerical rank 4.
- z channel std: 0.9242, 1.0881, 0.8744, 1.0523; activation covariance
  eigenvalues 0.6841, 0.8124, 1.0722, 1.3417; numerical rank 4.
- Channel correlations are small: |r| ≤ 0.150 in seed 0 (largest 0.1495);
  seeds 1 and 2 are similarly small (|r| ≤ 0.169). Full rank and small
  correlations do **not** prove that all four channels are task-essential.
- Seeds 1 and 2: A ranges [−1.3967, 1.4596] and [−1.7357, 1.5239]; singular
  values around 11.6/9.5/9.0/8.6 and 11.6/9.2/8.8/8.4; z ranks 4.
- The ten largest seed-0 response norms are dominated by rare single-node or
  small types (e.g. role 0, k=1, doc_freq 4, norm 2.7458; role 17, k=1,
  doc_freq 10, norm 2.5837; role 14, k=1, doc_freq 49, norm 2.3880). This is a
  descriptive observation, not a chemical interpretation and not evidence of
  importance.

The fixed-weight intervention is summarized in §9. It changes predictions but
does not improve RMSE consistently; the retrained NULL is slightly better on
average. No causal claim is made from either.

---

## 12. Hypotheses and frozen overall case

- **H1 (exact reconstruction) — positive.** 3,780/3,780 RAW attributed graphs
  decode exactly; decoded structures reproduce instances and prediction input;
  the independent decoder and renumbering checks pass.
- **H2 (competitive non-GNN prediction) — not established.** Mean Final gap
  +0.212792 and Last20 gap +0.215492 vs the fair RAW-GNN; every seed is far
  outside the +0.020 margin.
- **H3 (real role co-occurrence adds value) — not established.** The second
  moment gives mean Final −0.007859 (S − V), and real co-occurrence gives mean
  Final −0.013536 (NULL − V); neither is repeatedly positive. The full count
  bag is also better than DICT-V on all three seeds (mean +0.049388).
- **Infrastructure/measurement — positive.** The frozen dictionary, exact
  codec, role registry, instance cache, NULL gate, five-arm trainer, checkpoint
  replay, and prediction reproducibility all work as specified.

Frozen overall rule: **Case E — all dictionary models are weak** relative to
the fair GNN reference and the full count baseline. This is a failure of the
fixed dictionary + linear four-channel response configuration, not a
disproof of all explicit structure methods. The positive H1 result is about
representation/reconstruction, not predictive competitiveness.

---

## 13. Actual costs, unfinished work, and interpretation limits

### Costs

- CPU Stage 0 (remote, 16 CPUs): **746.24 s = 12.44 min**, within the 60-min
  target and 120-min hard cap. Breakdown: data load 0.83 s, dictionary
  discovery 29.58 s, Train match+codec 87.95 s, Valid match+codec 10.96 s,
  null gate 7.18 s, correctness checks 603.03 s, cache write 3.01 s.
- GPU formal training: **0.903214 A100·h** for 15 units; timing prechecks
  **0.001572 A100·h**; total **0.904786 A100·h**, within the 1.40 target and
  2.00 hard cap. Per arm: RAW 0.6058, DICT-S 0.0443, DICT-V 0.1128,
  DICT-V-NULL 0.1022, DICT-COUNT 0.0382.
- Post-check replay on 15 units: 41 s wall on one A100 (not included in the
  training ledger).
- Artifact sizes: cache 8,559,902 B; instances 1,584,289 B; codes 166,138 B;
  dictionary npz 16,697 B; full entries JSON 279,640 B; results 21 MB
  (checkpoints + aligned predictions).
- All 15 formal units completed; no unit was stopped, skipped, shortened, or
  rerun for performance. One timing launch failed before any epoch on a CLI
  import path; it did no GPU training work and was fixed in `e12b2449` before
  the successful timing run.

### Unfinished

No formal unit is unfinished and the NULL arm was not skipped. Official Test
was never touched. No next-round model was designed or run.

### Limits

1. **The dictionary is not a full RAW radius-2 input.** Only 1,018 of 1,651
   automorphism orbits satisfy the strict internal-radius-2 role rule; for
   k=5 only 172/612 (28.1%). Instances whose root is farther than 2 from some
   dictionary node cannot contribute. The result must not be read as “explicit
   computation over the full RAW radius-2 neighborhood failed.”
2. **Unseen Valid labels.** Singleton categories 338/552 are absent from Train;
   four Valid atoms in two molecules get exact zero response. No Valid-learned
   fallback exists.
3. **DICT-COUNT is not parameter-matched** (196,225 vs 7,145). Its advantage
   cannot be attributed solely to removing the four-dimensional bottleneck.
4. **Compression is storage-only.** The 44% code-byte figure is not a compute
   speedup; X construction, matching and dictionary discovery are reported
   separately. The dictionary JSON charged once makes the 3,780-graph total
   91.8% of baseline, not a net win at this corpus size.
5. **Bootstrap scope.** The paired bootstrap is for Final RMSE only; Last20 and
   Best are point differences. Per-epoch last-20 predictions were not retained,
   so a Last20 row bootstrap cannot be reconstructed. The bootstrap is over
   Valid rows, not training seeds.
6. **Stage-0 metadata correction.** The first dictionary save hash and the
   final save hash differ only because `role_occ_freq` was filled after
   matching; content/role hashes are unchanged. The correction is recorded in
   `analysis/provenance.json`; Stage-0 checks were run at `857bf527`, formal
   training at `e12b2449`, and the training recipe never changed. The
   `checks_pretrain.json` `git.dirty=true` flag is artifact-only: the remote run
   directory contained untracked Stage-0 outputs; tracked code was at
   `857bf527`.
7. **Peak GPU memory was not instrumented.** All arms fit on one A100-40GB
   with batch 128; no memory claim is made.
8. **Historical strong coordinates.** Only RAW seed 2 individually reaches both
   coordinates; the three-seed RAW means do, but seeds 0/1 do not. No claim is
   made that the fair reference itself is a historical strong model on every
   seed.
9. **No task-relevance in dictionary selection.** Selection used document
   frequency only; the frequent generic fragments may be poorly aligned with
   lipophilicity. This is a fixed-protocol limitation, not a new design
   choice.

### Reproduction

Local analysis (after pulling artifacts):

```bash
cd tracks/structural-sufficiency/structure_role_response_v0
uv run python code/srr_run.py analyze
uv run pytest -q tests
```

Remote Stage 0 and units were launched with `rr`; the authoritative run ids are
`srr-prep-20261204-184635-7667ba7f`, `srr-timing2-20261204-190952-98157ccd`,
`srr-train-s0-20261204-191130-eddd878c`,
`srr-train-s1-20261204-193333-4e61a5ff`,
`srr-train-s2-20261204-195641-2bcff916`, and
`srr-post-20261204-201815-6e447043`.

### Artifact index

`data/`: dictionary npz/summary/full entries, instance cache + manifest, codes,
cache. `analysis/`: checks, coverage, stage0, null gate, resource ledger,
main table, seed summary, comparisons + bootstrap, flags, response analysis,
trace, intervention, efficiency, provenance, curves. `results/`: 15 units with
`run.json`, `trajectory.json`, `curve.csv`, best/final checkpoints, aligned
best/final predictions. `figures/`: dictionary examples.

**Final commit SHA:** the closing commit of this round (reported in the final
answer; the report is added in that commit).

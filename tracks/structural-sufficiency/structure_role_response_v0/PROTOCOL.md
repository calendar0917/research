# PROTOCOL — Structure-Role Response v0 (SRR-v0)

- Round: `tracks/structural-sufficiency/structure_role_response_v0/`
- Protocol id: `srr-v0`
- Status: frozen before any formal training unit. Any deviation is recorded in
  `REPORT.md`; the definitions below are not edited after training starts.
- Dataset: MolLipo (ogbg-mollipo). Official Train 3360 / Official Valid 420.
  90,514 Train root atoms / 11,467 Valid root atoms.
- Official Test is never constructed, read or evaluated (`test_accessed=false`
  in every record).
- Only read-only input: the physically isolated Train/Valid cache
  `tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz`
  (sha256 `f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4`).
  The training/preparation process reads no other data file.

## 1. Research question

Three pre-registered hypotheses are tested; nothing else is claimed.

- **H1** A real, attributed, data-discovered structural dictionary, via exact
  instance maps plus residual records, can exactly reconstruct the RAW graph.
- **H2** Low-dimensional responses of real structural roles and their explicit
  composition can reach competitive non-GNN predictive performance.
- **H3** Keeping the real co-occurrence of different structural roles on real
  atoms carries predictive value beyond counts and de-organised statistics.

No new model, no literature search, no hyper-parameter search, no GNN mechanism
ablation. The RAW GNN is a fair reference only.

## 2. RAW attribute whitelist

Nodes (28 categorical dimensions; only the category identity is used by the
dictionary):

- `atom_type`: 16-way joint element+aromaticity label (raw `atom_class` 0..15).
- `formal_charge`: 6-way bucket (raw `atom_charge` 0..5).
- `n_hydrogens`: 6-way bucket (raw `atom_h` 0..5).

Edges (5 categorical dimensions; the raw `edge_class` 0..4 is the exact
category identity): one undirected attributed physical bond per real bond.

Forbidden: degree, ring size/membership, neighbourhood size, path counts,
closure ratio, stereo, the 42 global descriptors, molecule id / atom index as a
learning feature, labels as structural discovery input.

The reconstruction target is exactly this RAW whitelist graph: all real atoms,
all physical bonds, the three node labels and the bond class. Other inherited
fields are not part of this reconstruction claim.

## 3. Stage 0 — data-driven dictionary

### 3.1 Enumeration

For every Train molecule enumerate all connected induced subgraphs with
k = 1, 2, 3, 4, 5 nodes. The induced subgraph keeps every real internal bond
and its category. No topology template is used (chains, rings, stars etc. are
not predefined). Each distinct node set is one instance (ESU enumeration with
dedup by node set). Connected 5-node subsets are enumerated exhaustively, not a
restricted family.

### 3.2 Exact attributed identity

Two candidates have the same type iff there is a bijection of nodes that
preserves the three node category labels and every internal bond with its
category. WL refinement is used only to restrict the permutation candidates;
the final key is the exact lexicographic minimum over the admissible
permutations:

```
key = min over label-sorting permutations of
      (node labels in order, internal bond labels in lexicographic pair order)
```

The brute-force reference for correctness enumerates all k! permutations and
is compared on synthetic and real small graphs. WL equality alone is never
treated as identity. Type keys contain no molecule id, atom index, label,
response or non-whitelisted attribute.

### 3.3 Frozen dictionary rule

- Document frequency: number of distinct Train molecules containing the type.
- Occurrence frequency: total number of real instances.
- Keep every single-node attributed type seen in Train.
- For k = 2,3,4,5: keep candidates with document frequency >= 10, sorted by
  document frequency descending and then by the stable canonical key ascending,
  at most 128 per size; at most 512 non-single entries in total.
- If fewer than 128 candidates pass the support floor, keep all that pass; the
  floor is never lowered.
- The dictionary is frozen after this step; Valid only matches it.
- Save dictionary content, document/occurrence frequencies, first real Train
  source instance and sha256.

### 3.4 Dictionary visualisation

For each non-single size, the top 5 by document frequency (at most 20) are
drawn/listed with node labels, real physical bonds, bond classes, document and
occurrence frequencies, and node-role memberships. No chemical/task semantics
are assigned.

## 4. Instances and roles

### 4.1 Instance map

Every match is `o = (j, pi_o)`, where `j` is the frozen dictionary type and
`pi_o` maps canonical structure slots to real graph atoms. The canonical map is
the deterministic lexicographic-minimum labeling (first permutation index on
ties). At least one real Train source instance is stored per type; a full
instance-mapping cache and manifest are saved for every Train/Valid graph.

### 4.2 Structural role

For each dictionary type compute the exact automorphism group (all node
permutations preserving all node and bond categories) and its node orbits. A
role is `p = (j, r)` with `r` an orbit of type `j`. Roles are never merged
across dictionary types. The partition is verified by exhaustive permutations
for k <= 5.

### 4.3 Strict radius-2 response constraint

Only roles whose every node has graph distance <= 2 from the role root inside
the dictionary structure participate in prediction:

```
max_{u in V(P_j)} d_{P_j}(r, u) <= 2
```

The condition is orbit-invariant. This is more conservative than "the instance
is inside the root's original radius-2 ball"; it may omit structures whose
response would use a shortcut outside the instance. The dictionary is not
claimed to express the full RAW-GNN radius-2 input.

### 4.4 Unseen types / fallback

All single-node types seen in Train are in the dictionary. Valid atoms with an
unseen label or without a matched eligible role receive exact zero local
response. No Valid-fitted fallback parameters. Report unseen types and affected
atom/molecule fractions.

## 5. Exact reconstruction and structure code

### 5.1 Code object

`C_G = (N, O_cover, R_V, R_E)`: N real atoms, selected dictionary instances
with their real node maps, residual node labels, residual physical bonds with
categories. Overlapping instances must agree on every shared atom/bond. No
hidden copy of the original graph is allowed; residual records are explicit.

### 5.2 Frozen sparse cover

Inherit the CODE-COVER idea: start from the full atom/bond records, repeatedly
select the legal dictionary instance with the largest actual byte reduction
(serialized dictionary id + node map + residual record savings), accept only
strictly positive net byte gain, ties by canonical key then stable instance
order, stop when no positive gain exists. Prediction labels never influence the
cover. If no instance compresses, the full residual representation is used and
reported as "no structural compression", never as dictionary compression.

### 5.3 Independent decoder

`G_hat = Decode(D, C_G)` reads only the frozen dictionary and `C_G`. For all
3780 Train/Valid graphs check exact node labels, all physical bonds, bond
categories and attribute equality at the original addresses, plus an
attributed-isomorphism cross-check. Target: 3780/3780.

### 5.4 Unified prediction input

Prediction uses **all** frozen-dictionary matches, not only the cover. For every
Train/Valid graph the decoder output is re-enumerated independently and its
instance set, role-occurrence matrix and predictive inputs must equal those of
the original graph. The prediction caches are built from decoder output (or
verified identical); no prediction reads structure that the code did not keep.

### 5.5 Reports

Exact reconstruction rate; atom/bond/instance coverage for all matches and for
non-single matches; number of cover instances; residual atom/bond fractions;
atom fallback fraction; mean instances per graph; RAW serialized bytes, code
bytes, frozen dictionary bytes and dictionary bytes amortised over 3360 Train
molecules (reported separately). Token/byte reductions are not described as
compute speedups.

## 6. Structure-Role Response

### 6.1 Occurrence matrix

For graph G, sparse integer `X_G in N^{N x P}`, P = number of radius-2-eligible
dictionary roles:

```
X_G[v,p] = #{ o : atom v takes role p in real instance o }
```

Counts are not binarised. Every non-zero is traceable to an instance. No manual
degree/ring/path columns.

### 6.2 Learnable response

`A in R^{P x 4}` is the only local trainable parameter matrix.

```
Z_G = X_G A,   z_v = sum_p X_G[v,p] a_p
```

K = 4 fixed. No local bias, MLP, activation, LayerNorm, node-ID embedding,
recursive message passing, learned dictionary or GNN teacher.

### 6.3 Fixed initialisation

All `DICT-S`, `DICT-V`, `DICT-V-NULL` share the same A for a given seed:

```
q = (1/N_train) sum_G sum_v ||X_G[v,:]||_2^2
std = 1 / sqrt(max(1, q))
A[p,k] ~ Normal(0, std^2)
```

with an independent deterministic stream (`numpy.random.default_rng([seed, 17])`).
Zero init and sparsity/orthogonality constraints are not used. Report the
actual initial response scale and gradients.

## 7. Explicit moment readout (SN-V)

```
S_G = sum_v z_v
M_G = S_G / N
V_G = (1/N) sum_v z_v^2      (per-channel square, second origin moment)
T_G = [N, log(1+N)]
y_hat = phi([S_G, M_G, V_G, T_G])
```

Input width 4+4+4+2 = 14. `V` is not the variance. Mean is mathematically
redundant given sum and N, kept for protocol continuity.

### 7.1 Predictor

The original CommonReader head `14 -> 192 -> SiLU -> Dropout(0.10) -> 1`.
Initial weights and bias are the activation columns of the original
556-dimensional CommonReader (S columns 0:4, M 128:132, V 256:260, size
544:546), so the compact predictor is numerically equivalent to the original
masked reader on the same inputs. The four low-dimensional arms share the same
implementation and the same seed-specific initial predictor. `DICT-S` uses the
same interface with the V input columns exactly zero. Forbidden: learned
pooling Q, Global, max/min, attention, extra hidden layers, separate structural
heads.

## 8. Formal arms (five)

1. `RAW-GNN-V`: previous RAW GNN reference. RAW 28 node + 5 edge whitelist,
   full radius-2 induced ego, original 5-layer GX-EGO2 GINE, width 128,
   root-only BatchNorm, physical-atom-shared dropout, unbiased 128->4
   projection, SN-V, no Global, no Q. Fresh seed-specific untrained
   initialisation; no historical supervised weights. No GNN ablation.
2. `DICT-S`: `Z=XA`, readout `[S,M,T]` with V input zero. Depends only on graph
   level role counts and size.
3. `DICT-V`: same `Z`, readout `[S,M,V,T]`. Main SRR-v0 candidate.
4. `DICT-V-NULL`: same X, A, S, M, T; V replaced by the analytic de-organised
   second moment of section 9. Same dictionary, roles, parameter count,
   predictor, initialisation and training protocol as DICT-V.
5. `DICT-COUNT`: `b_G = X_G^T 1 in N^P`; input
   `[b_G/sqrt(N), N, log(1+N)]`, Train-fitted per-column mean/std (scale 1 for
   zero-variance columns), head `(P+2) -> 192 -> SiLU -> Dropout(0.10) -> 1`,
   PyTorch default Linear init with a fixed seed. No response bottleneck and no
   co-occurrence. Not strictly parameter-matched; report actual counts.

## 9. DICT-V-NULL definition

### 9.1 Real co-occurrence

`B_G = X_G^T X_G`, `V_G = (1/N) diag(A^T B_G A)`, numerically checked against
the direct second moment of `Z`.

### 9.2 Per atom category c (full RAW node label triple)

`n_c = |{v in c}|`, `b_c = sum_{v in c} X_G[v,:]`,
`d_c = sum_{v in c} X_G[v,:]^2`.

### 9.3 Analytic de-organised co-occurrence

Independent uniform random permutation of each role column of X within each
atom category; expectation of the permuted co-occurrence:

```
sum_c [ b_c b_c^T / n_c + Diag(d_c - b_c^2 / n_c) ]      (empty categories skipped)
```

It preserves atom counts and category distribution, all graph-level role
counts, within-category role counts, and the marginal first/diagonal second
statistics, and removes only the real cross-role alignment. This is not a
counterfactual legal molecule, not a causal chemical intervention, and does not
preserve every atom-level instance load. It is a fixed comparison for the
empirical predictive value of real co-occurrence.

### 9.4 Efficient computation

```
V_null = (1/N) sum_c [ (b_c^T A)^2 / n_c + (d_c - b_c^2/n_c)^T (A^2) ]
```

No dense P x P matrix is stored. The exact explicit matrix may be built on
small samples for verification only.

### 9.5 Organisation-contrast gate

Before label training: 8 fixed probe A matrices (`seed=1703`, section 6.3
scale) on all Train graphs. For each graph/probe

```
r = ||V - V_null||_2 / max(||V||_2, ||V_null||_2, 1e-8)
```

Report quantiles and the fraction of graphs with `r >= 0.001` for at least one
probe. Pass if >= 10% of Train graphs. Otherwise record
`ORGANISATION_CONTRAST_TOO_WEAK` and skip the formal DICT-V-NULL training; the
other four arms still run. The null definition is never changed from Valid or
prediction outcomes.

## 10. Required correctness checks (before formal training)

Data identity and isolation; dictionary only from Train and every entry from a
real Train instance; connectivity/induction of every enumerated instance;
no node-set duplicates; exact keys invariant under renumbering and equal to the
k! brute-force reference; exact automorphism/role orbits; instance maps agree
with real labels/bonds; 3780/3780 exact decoding with an independent decoder;
decoded re-enumeration equals the original instance/role inputs; 50 Train x 3
random renumberings preserve structure/roles/predictions; X equals direct
per-instance accumulation; `Z=XA` equals per-instance response summation;
sparse/dense agreement; all and only radius-2 roles have A rows and all
responses are 4-D; no high-dimensional bypass; `V = diag(A^T B A)`; V_null
efficient formula equals the explicit matrix formula and independent column
permutations on small graphs; DICT-S depends only on b_G and size; all enabled
gradients finite; A and predictor update; synthetic co-occurrence control
(`X1=[[1,1],[0,0]]`, `X2=[[1,0],[0,1]]`: same S/M, different real V, same
V_null, row permutation invariance); locality check on >=20 real roots (fix the
radius-2 ball, change outside, X row and z_v unchanged; positive control inside
the ball changes them); GNN fairness check (RAW non-whitelist columns exactly
zero, no Global, no Q, radius 2, K=4, original trunk/BN/dropout, eval root state
independent of batch composition, compact predictor equals the original masked
reader).

If the structure object or reconstruction fails: `STRUCTURE_OBJECT_BLOCKED`.
If the null gate fails only NULL is skipped.

## 11. Training protocol (frozen)

Seeds 0, 1, 2; 15 formal units (5 arms x 3 seeds; at most 12 if NULL is gated
off). Seed blocks are completed in order 0, 1, 2. All arms use the inherited Rf
recipe:

- 360 epochs, batch 128, eval batch 256, full Train/Valid evaluation per epoch.
- AdamW, peak LR 1e-3, min LR 1e-5, weight decay 1e-5, betas (0.9, 0.999),
  eps 1e-8; 5-epoch linear warmup (0.1 -> 1.0) then per-step cosine.
- gradient clipping 5.0; Train-only standardised-target MSE; predictor dropout
  0.10; no early stopping, no recipe search.
- Per seed the same batch-order stream (`default_rng(seed)` permutation of the
  Train rows) is used by all arms.
- The three low-dimensional DICT arms share A and predictor init for a seed.
- Save best and final checkpoints, full curves and aligned per-graph Valid
  predictions for every unit.

Budget: CPU structure preparation target 60 min, hard cap 120 min; GPU target
1.40 A100 h, hard cap 2.00 A100 h. Hard stop rules are in the round brief.

## 12. Metrics and fixed interpretation

Main metric: Final and Last20 Valid raw RMSE; Best Valid RMSE descriptive.
Report all seeds, means/std/min/max, train/validation gaps, parameter counts,
A100 hours. Paired per-Valid-row bootstrap (2000 resamples, seed 1703, aligned
official row ids, raw-target RMSE, no cross-molecule mixing) is reported for
each requested comparison at each seed; seed uncertainty is the spread of the
three point estimates, never the bootstrap.

Fixed decision scales (not significance tests):

- `EXPLICIT_RESPONSE_COMPETITIVE_SIGNAL` iff the mean over the three seeds of
  both `Final(DICT-V)-Final(RAW-GNN-V)` and
  `Last20(DICT-V)-Last20(RAW-GNN-V)` is <= +0.020. Report every seed gap.
  Historical strong coordinates: Final <= 0.625781, Last20 <= 0.623320.
- `MOMENT_COMPUTATION_REPEATED_SIGNAL` iff all three Final gains
  `R_DICT-S - R_DICT-V` are positive, mean Final gain >= 0.010 and mean Last20
  gain positive.
- `TRUE_ROLE_COOCURRENCE_REPEATED_SIGNAL` iff NULL ran and all three Final
  gains `R_DICT-V-NULL - R_DICT-V` are positive, mean Final gain >= 0.010 and
  mean Last20 gain positive.
- DICT-V vs DICT-COUNT: report mean gap and per-seed direction; only claim a
  positive result if DICT-V is better under this fixed protocol. No claim of
  beating all count methods.
- Overall cases A–E exactly as in the round brief; no next-round design.

## 13. Deliverables

`PROTOCOL.md`, frozen config, code, tests, frozen dictionary + support counts +
sources + hash, role registry, instance cache + manifest, structure codes,
coverage/reconstruction report, dictionary visualisation, correctness checks,
NULL gate, training runs, main table, seed summary, paired bootstrap, curves,
best/final checkpoints, aligned predictions, response trace, fixed-weight
intervention, resource ledger, `REPORT.md`, final commit SHA. Historical
experiments are never modified.

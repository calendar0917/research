# DESIGN — Structural Operator Assembly Network v0 (SOAN v0)

Status: frozen before formal training. Experiment directory:
`tracks/structural-sufficiency/structural_operator_assembly_network_v0/`.

This is a new independent architecture exploration on the full official PyG
ZINC subset (10,000 train / 1,000 valid). It is not an improvement of a stored
model and not a mechanism diagnosis. Only the two models specified below are
implemented:

* **SOAN** — real radius-2 rooted induced structures → local ordered-pair
  operators → assembly at true graph positions → full-graph relation algebra →
  property prediction.
* **FLAT** — the same parameters and full-graph relation algebra, with all four
  blocks applied directly to the full-graph ordered-pair tensor. It is a
  PPGN-style direct reference, not a reproduction of a published PPGN++ model.

Official Test is never read, predicted or scored.

---

## 1. Real structure library

For every molecule `G` and every atom `v` (all roots, no filter/sampling):

```
V(S_v) = { u | shortest_distance_G(u, v) <= 2 }
```

`S_v` is the induced subgraph on `V(S_v)`. It keeps:

* the original atom category of every node;
* every induced physical bond and its bond category;
* the root identity (`v` is local index 0);
* the original-graph distance shell `0/1/2` of every node.

The local ordered-pair distance used inside `S_v` is the shortest path **inside
the induced local subgraph** (bucketed `0..8`, `>=9`, unreachable). The shell is
the original-graph distance to the root. Both are isomorphism invariants of the
rooted local object.

### 1.1 Exact identity

Structural type identity is **rooted attributed induced-graph isomorphism**:

* node attributes: atom category, shell, root flag;
* edge attributes: bond category;
* a deterministic rooted 1-WL colour key is used only to form candidate buckets;
* every candidate match is confirmed with exact VF2 (`networkx.GraphMatcher`
  with node/edge match); hash equality is never accepted as identity.

The Train-only catalogue is built first; Valid is matched against it and may add
new Valid-only types. A type id is used only for structural identity and
within-batch computation reuse. It is never an embedding input. Valid-only
types enter the same shared content encoder; there is no OOV embedding.

For every instance the cache stores the original molecule row, root id, exact
type id and the real mapping from the type's representative local node order to
the original global node ids. The representative structure's local content is
stored once per type.

### 1.2 Reuse

Within a batch, all instances of the same exact type share one local-operator
computation. The operator is recomputed from current weights every optimizer
step; no learned state is cached across steps. Assembly still counts every real
instance once and every local ordered pair once.

---

## 2. Unified pair state and relation block

Fixed hyperparameters: pair width `d=96`, contraction rank `r=48`, FFN hidden
width `192`, four relation blocks, no weight tying.

For a computation object with `m` nodes, `X` is an ordered-pair tensor
`[m, m, 96]`. The shared `PairEncoder` input is

```
atom1 (32) || atom2 (32) || bond (8) || distance bucket (16) ||
diagonal flag (1) || shell1 (8) || shell2 (8)   -> 105
Linear(105,192) -> SiLU -> Linear(192,96)
```

Embedding tables: atom `21 x 32`, bond `4 x 8` (0 = no edge, 1..3 = physical),
distance `11 x 16` (`0..8`, `>=9`, unreachable), shell `4 x 8` (`0,1,2`,
`3 = no-root`). Full-graph direct pairs use shell index 3.

Each relation block:

```
Z  = LayerNorm(X)                       # channel axis only
L  = SiLU(Linear_L(Z))                  # 96 -> 48
R  = SiLU(Linear_R(Z))                  # 96 -> 48
U[i,j,c] = sum_k L[i,k,c] R[k,j,c] / sqrt(m_real)
D  = Linear_2(SiLU(Linear_1(concat(Z,U))))   # 144 -> 192 -> 96
X_next = X + 0.5 * D
```

The contraction is a batched `bmm` over channels; no `m x m x m x r` tensor is
materialised. Invalid intermediate `k` is masked to zero in `L` and `R`, padded
pair outputs are zeroed, and the denominator uses each graph's true `m`
(`n_atoms`), never the padded batch size. Ordered endpoint roles are kept by
using separate `L` and `R`.

No attention, softmax, message passing, atom/bond backbone, extra composer or
second prediction head is used.

---

## 3. SOAN

For each unique exact local type `S` in a batch:

```
X_S^0 = PairEncoder(raw_structure_S)
K_S   = Block2(Block1(X_S^0))          # [|S|, |S|, 96]
```

There is no root pooling and no compression to a scalar.

For a molecule `G`, let `P_s` be the selection matrix of real instance `s`.
Conceptually:

```
A = sum_s P_s^T K_{S_s} P_s
C[i,j] = number of rooted instances containing both i and j
A_mean[i,j] = A[i,j] / max(1, C[i,j])
B[i,j] = PairEncoder(full-graph direct pair i,j)
X0[i,j] = A_mean[i,j] if C[i,j] > 0 else B[i,j]
X0 = X0 + Linear(concat(distance_embedding, log1p(C)))      # [17 -> 96]
X_final = Block4(Block3(X0))
```

Production assembly uses index scatter/index_add, never dense `P_s`. Every real
diagonal and every physical bond has `C >= 1` (each atom's own rooted structure
contains it; both endpoints of each bond occur together in both endpoint balls).
Covered pairs use the assembled state, not an additive residual on top of `B`.

---

## 4. FLAT

Same raw graph, same `PairEncoder`, same global distance and `C` information,
same four blocks, same initial state, same reader:

```
X0_flat = B + Linear(concat(distance_embedding, log1p(C)))
X_final = Block4(Block3(Block2(Block1(X0_flat))))
```

No local structure computation or assembly. It is the direct full-graph
relation reference, not an official published model.

Both arms use one model class and one complete state dict. FLAT's full-graph
encoder uses only shell index 3, so shell rows 0..2 (24 parameters) are present
but ineffective; SOAN uses all four rows. Actual totals are reported, and the
24-parameter effective difference is not disguised as capacity.

---

## 5. Unified readout

Full-graph ordered pairs are partitioned by true original-graph shortest path:

1. diagonal; 2. distance 1; 3. distance 2; 4. distance 3–4;
5. distance >=5 reachable; 6. unreachable.

For each group `r`:

```
S_r = sum_{(i,j) in r} X_final[i,j] / a_r
M_r = sum_{(i,j) in r} X_final[i,j]^2 / a_r
N_r = log1p(number of valid pairs in r)
```

`a_r` is the mean true pair count per molecule over the **full Official Train**,
minimum 1, computed from structure only and frozen before training. Empty groups
give exactly zero `S/M/N`. The reader input is

```
concat(S_1..S_6, M_1..M_6, N_1..N_6, log1p(n_atoms), log1p(n_bonds))   # 1160
Linear(1160,192) -> SiLU -> Linear(192,128) -> SiLU -> Linear(128,1)
```

No per-graph global normalisation removes whole-graph count information.

---

## 6. Parameters

Total parameters: **512,753** (both arms). Parts:

| part | parameters |
|---|---:|
| PairEncoder (4 embeddings + 105→192→96 MLP) | 39,792 |
| positional `Linear(17,96)` | 1,728 |
| 4 relation blocks | 223,488 |
| reader (1160→192→128→1) | 247,745 |
| **total** | **512,753** |

FLAT effective total: 512,729 (24 shell-row parameters unused). SOAN effective
total: 512,753. This is below the 800k deployment cap and in the 500k range.

---

## 7. What is deliberately absent

* Official Test access.
* Historical DCC-L/LCRC/P3/GINE weights or predictions.
* SSL pretraining, ensembles, stacking, soup, EMA, distillation, residual
  correction.
* RDKit properties or ZINC label formulas/composition terms.
* GINE/GCN/MPNN body, attention/softmax/message passing, additional composers.
* Hyperparameter search, additional seeds, additional radii/layers, PCBA, or a
  follow-up experiment design.

The only engineering latitude used is graph-size bucketing and exact-size local
type grouping, both identical for the two arms and neither changing sample count
or supervision weight.

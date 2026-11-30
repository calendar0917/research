# SUCB-v0 — Structural Unit and Content Bottleneck (protocol, pre-registered)

Round `structural_unit_content_bottleneck_v0`, track `structural-sufficiency`,
`ogbg-mollipo`, seed 0, reference revision `bb181ab6`. One seed. No architecture
or hyper-parameter search. Official Test labels/structure are NOT read, predicted
or scored. Every metric path rejects a Test row.

Question: is the basic structure inventory discovered so far unsuitable for the
learning task, or is its value weakened by the current processing path?

Core hypotheses: H1 shared content encoding bottleneck (primary), H2 frozen
size-3/4 vocabulary truncation (primary), H3 the truncation-free vocabulary is
still weaker than the shallow recursive environment representation (primary),
H4 real local composition adds value beyond independent counts (conditional).

## Data / assets (read-only)

* splits/labels/scaffolds/folds: SPBA-v0 (`labels_allowed.npz`, 3780 allowed rows;
  D_fit 2659, D_check 701, Official Train 3360, Official Valid 420).
* LSCF-v0 `data/inventory.npz` (frozen FULL size-3/4 vocabulary, 795 types;
  636 primitive types; 1431 columns total).
* SRSR-v0 `data/instances_v1.npz` (label-free real induced-subgraph instances with
  exact FULL canonical keys) — used only to build integer counts.
* SPBA `data/recursive_keys.npz` (L0–L2 recursive keys).
* Historical results reused, not retrained: P-COUNT, MOTIF-EARLY, PRIMITIVE-LOCAL,
  P-GINE2/P-R2 checkpoints, FULL+COARSE / recursive L0–L2 ridge numbers.

## Phase A — exact counts on the same inventory (GPU)

FROZEN-INV = `lscf_structure.counts_matrix(inventory)` (size-1 atoms, size-2
physical bonds, 795 frozen FULL size-3/4 types; no COARSE, no size-5/6).
Integer counts only. Evaluation-only primitive types (absent from D_fit) are
zeroed so no untrained column can act; their evaluation mass is recorded.

* A-INV-MEAN: `n_s/N_G`, reader `Linear(d,128)-ReLU-Dropout(.1)-
  Linear(128,128)-ReLU-Dropout(.1)-Linear(128,1)`, no size features, no z-score.
* A-INV-NORM: `[size(2) | n_s/sqrt(N_G)]`, same two D_fit-standardised size
  features as P-COUNT, reader as above (P-COUNT width/depth and unified recipe;
  the historical P-COUNT MLP used SiLU/no dropout, recorded as a difference).

Unified recipe (SPBA/LSCF): AdamW 3e-4 -> 1e-5 cosine, 5 warmup epochs, wd 1e-4,
batch 64, 240 epochs, clip 5, dropout 0.1, seed 0, shared molecule order,
D_fit target scaler, Official-Valid checkpoint, D_check primary.

Decision: A-INV-MEAN clearly better than MOTIF-EARLY (check gain >= 0.05 and fit
improvement) => shared-content/reader/optimisation path is a competitive
bottleneck. A-INV-NORM within 0.03 of P-COUNT on check and not clearly reversed
on Valid => the inventory is not obviously missing predictive information.
If both exact readers remain clearly weak, prioritise inventory/truncation and do
not train new local-composition models.

## Phase B — vocabulary truncation (CPU)

ALL-SEEN-INV: identical size-1/2 primitives and identical FULL size-3/4
connected induced subgraph definition (9 atom columns, 3 bond columns, exact
unrooted canonical identity); the only change is keeping every size-3/4 type
that actually occurs in D_fit (no frequency/scaffold/label filter).

Coverage, per split: FROZEN / SEEN-BUT-EXCLUDED / TRULY-UNSEEN occurrence mass,
unique types, molecule and scaffold support.

Ridge representations, all `n_s/sqrt(N_G)`, no extra size features in the main
comparison, D_fit-only centring, linear kernel, trace normalisation, fixed
3-fold scaffold CV, df grid {100,300,600,1000}, lowest CV RMSE, ties -> lower df:
B-FROZEN, B-ALL, B-ORIGINAL (FULL+COARSE), B-RECURSIVE (L0–L2 columns
concatenated). Equal-layer L0–L2 and equal-block kernels are sensitivity
coordinates only. CV centring is fold-train-only (both kernel sides), fold-train
target mean, correcting the historical global-centring CV; key controls are
recomputed under this implementation.

Decisions: gain_truncation = RMSE_FROZEN − RMSE_ALL >= 0.03 with CV/Valid
support => truncation signal. gain_recursive = RMSE_ALL − RMSE_RECURSIVE >= 0.04
and not explained by kernel weighting => structural-unit limitation. Better
D_fit fit without CV/check/valid gain => over-fine identity, no vocabulary growth.

A-ALL-NORM is trained only if the ALL ridge clearly improves on FROZEN and it
would change the route choice, using the A-INV-NORM reader/recipe/normalisation.

## Phase C — free type table (conditional on A-INV-MEAN - MOTIF-EARLY >= 0.05)

C-FREE-TABLE: same inventory, same n/N, same 32-dims/order + mass channels (132),
same ScalarResponse head, but e_s is replaced by an independently learnable
32-dim per-type vector. Initialised from the original shared encoder (C2
initialisation), zero for types unsupported in D_fit. Initialisation replay
error vs C2 is recorded. 240 epochs, same recipe. No embedding-width scan.

## Phase D — local composition (conditional)

Only if the exact inventory is reasonably predictive (A-INV-NORM within ~0.03 of
P-COUNT or other clear same-inventory positive result).

D.1 (cheap): exact root-signature count bag ridge (`n_signature/sqrt(N)`), and
D-JOINT = 0.5 FROZEN kernel + 0.5 SIGNATURE kernel (both trace-normalised),
same CV/protocol.
D.2 (only with a positive composition signal, >=20 min left, matched pair):
EARLY-VECTOR `rho(F(mean_v z_v))` vs LOCAL-VECTOR `rho(mean_v F(z_v))` with
shared LSCF ContentEncoder, same F (132->64->32), same rho (32->64->Dropout(.1)->1),
same parameters/init/recipe/inventory. No graph bypass, no dynamic temporaries.

## Statistics and route labels

Primary comparisons: D_fit/D_check/Official Valid RMSE, ridge CV RMSE, paired
scaffold-cluster bootstrap (1000 draws), gain = baseline − candidate. Single
seed; CIs are evaluation-sample uncertainty only. 0.03/0.04/0.05 are exploratory
route thresholds, not significance tests. Route labels I–VI from the task may
co-occur; unresolved explanations are reported as unresolved. Exact-count
performance is not interpreted as a theoretical information lower bound.

## Execution envelope

GPU 0/1 on `res`, GPU-hour cap 3, formal seed 0, no new GINE/R2/attention,
no test access, no hyper-parameter search. Hard stop T0+90 min; no new long
training after T0+75 min. Expected cost: two dense MLPs (<0.1 GPU-h), optional
table/vector arms. CPU ridge and coverage run locally in parallel.

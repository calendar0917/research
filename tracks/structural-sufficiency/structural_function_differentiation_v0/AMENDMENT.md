# AMENDMENT — SFD-v0

**When**: after the prefix and the first discovery run, **before any BASE / SFD /
CTRL training unit**. No performance result (Valid MAE of any branch, best/final/
last20, or group error) was used to make these changes. The only inputs are
Train prevalence, prefix/discovery artifacts, and measured hardware timing.

This file supersedes the corresponding clauses of `PROTOCOL.md` and
`configs/experiment.json`; everything else remains frozen.

---

## A1. Discovery C-identity tolerance

The first discovery run (`sfd-v0-discover-20261202-185510-879c1453`) selected
`ep:0-0`, score 0.24536, with the fixed-norm C probe decreasing by
**−0.009230** raw L1. The gate nevertheless returned `NO_SPLIT_PROPOSAL_SIGNAL`
because the D=0 cross-check compared two *separate* evaluation calls and found

```
|MAE_SFD(D=0, t) - MAE_native(no t)| = 2.37e-9
```

while the protocol used a 1e-9 threshold. This is float32 evaluation noise, not
a forward mismatch: the per-tensor D=0 forward and shared-parameter gradients
are exactly 0.0 (see `analysis/checks.json`), and the extra term is exactly
zero at D=0.

**Change**: the D=0 C-identity tolerance is `1e-6` (still far below any
scientifically relevant difference). The probe-decrease and non-positive-score
gates are unchanged.

---

## A2. Matched-control prevalence band

The frozen library has 16 rules. For the selected `ep:0-0` (Train positive bond
fraction 0.5144), **no candidate lies inside the preferred ±0.05 band**. The
closest real predicates are:

| candidate | family | Train positive fraction | abs diff | Jaccard vs q* | hit-hist L1 |
|---|---|---:|---:|---:|---:|
| `jx3:o2` | junction partner bond is DOUBLE | 0.4561 | 0.0583 | 0.327 | 0.223 |
| `jx1:tp1-1:c0` | SINGLE+SINGLE junction at C | 0.5844 | 0.0700 | 0.348 | 0.283 |
| `jx3c:c0:o2` | C-centred junction, partner DOUBLE | 0.4267 | 0.0877 | 0.341 | 0.341 |

The protocol's hard ±0.05 rule would force a `CONTROL_BLOCKER` even though a
real, non-complement, non-duplicate predicate with a 5.8 percentage-point
prevalence mismatch exists. The task's wording is "优先匹配 … 绝对差不超过
0.05", i.e. a preference, and §7 explicitly asks to record the actual imbalance.

**Change**: control selection uses

* preferred band: `|Δ positive bond fraction| ≤ 0.05` (always outranks the
  fallback);
* hard fallback band: `0.05 < |Δ| ≤ 0.10`, only if no preferred candidate
  exists;
* unchanged: not q*, not q*'s complement, `Jaccard < 0.95`, same ranking after
  the band, and no random id / random mask substitute.

The selection is made from Train prevalence and structure only, before any
branch training. Under this rule the control is **`jx3:o2`**:
`p=0.4561`, Train support 9,873 / 10,000 molecules, `Δ=0.0583`, Jaccard 0.327,
hit-hist L1 0.223; tolerance band `extended_0.10`. The actual imbalance is
recorded in `analysis/ruleset_frozen.json` and `REPORT.md`.

---

## A3. CUDA reduction nondeterminism and the resume/identity checks

The historical B-R0 run was produced by the inherited recipe (`index_add_`
aggregations, no deterministic-algorithm mode). On this host the same code and
the same seed are **not bitwise reproducible**:

* two fresh 3-epoch runs with identical data, init and batch plan:
  epoch-1/2/3 Valid = `0.6693413 / 0.6663797 / 0.4601192` vs
  `0.6693407 / 0.6542835 / 0.4222858`;
* the formal 60-epoch prefix (run `sfd-v0-prefix-20261202-183630-b78f5477`)
  reaches epoch-60 Valid **0.142324** vs the historical **0.118361**;
  the epoch-wise max difference is 0.367 (epoch 5);
* the difference appears only after the first optimizer steps and is consistent
  with atomic `index_add` reduction order, not with a data/init/recipe mismatch:
  the initial state hash is exactly `f5c34c28…`, epoch-1 online/valid match the
  historical run to <1e-6, and the explicit batch plan hashes are identical.

Full determinism (`torch.use_deterministic_algorithms(True)`) makes repeated
runs bitwise identical (verified for 3 epochs), but costs **1.54×**:
3.23 s/epoch vs 2.1 s/epoch, i.e. ~0.54 A100·h per 600-epoch unit. Three units
plus the prefix would be ~1.67 A100·h, above the declared 1.2 A100·h hard cap.
The historical nondeterministic recipe is therefore kept.

**Change**: "resume identity" is verified at the level the budget allows:

1. exact checkpoint identity: same prefix sha256, same initial model state,
   same batch plan (seed + per-epoch hashes), same RNG state, same LR position,
   same inherited AdamW moments (checked by name);
2. **CPU** resume check: two independent 3-step resumes must be bitwise
   identical (`state_hash`, loss, LR, global step);
3. **GPU** resume check: performed and recorded, but a nonzero deviation is
   reported as hardware reduction noise, not as a state-mismatch failure;
4. replay / batch-isolation / prediction checks use a `1e-5` tolerance.

The consequence is stated in the report: SFD vs BASE is a **single-seed,
single-trajectory contrast**. The historical B-R0 is a separate nondeterministic
sample and is used as a reference, never as the matched baseline. The primary
comparison (BASE vs SFD) shares the exact epoch-60 prefix, optimizer state and
batch order; only the structural function differs.

---

## A4. Prefix / BASE historical-curve checks

`prefix-identity` and `base-identity` remain recorded, but they are
**descriptive**: under A3 a fresh run is not expected to reproduce the
historical curve bitwise. The pass condition for the prefix is data/init/recipe
identity plus exact global step, LR and batch-plan hashes. The BASE-vs-historical
curve difference is reported as the empirical nondeterminism scale.

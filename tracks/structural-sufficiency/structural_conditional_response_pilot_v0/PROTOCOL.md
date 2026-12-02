# SCRP v0 — Structural Conditional Response (single low-cost screen)

- Round: `tracks/structural-sufficiency/structural_conditional_response_pilot_v0/`
- Protocol id: `scrp-v0`
- Status: **frozen before any training** (this file is committed before the GPU job starts)
- Baseline: `direct_structural_computation_recurrence_v0` FIXED1 seed 0, **never retrained**; its 12-epoch prefix is read from `results/runs/FIXED1_seed0/{train_curve.csv,per_task_ap.csv,run.json}`.
- Official Test: **never accessed**. Only the full official Train and Valid splits are used.

---

## 1. Question

In a fixed-source direct structural computation, can a nonlinear **conditional response** between the real source structure and the receiver structure improve full MolPCBA prediction before aggregation?

This is a one-shot, low-cost screen. No new architecture, control arm, seed, or mechanism study is added in this round.

## 2. Arm and exact arithmetic

Reuse FIXED1 read-only. Keep the W2 main body, S1/S2 local structural encoding, input features, both FIXED1 blocks, LayerNorm, `bond_proj`, FFN, residual and readout unchanged.

For block \(l \in \{1,2\}\), with \(z_{source} = LN_l(h_0)\), real directed bond \(j \to i\), and \(e_{ji} = edge\_msg\):

```
s      = z_source[src] + edge_msg
p      = SiLU(s)                                  # original FIXED1
```

is replaced by the conditional response

```
t      = 0.5 * z_source[dst]                      # receiver state, from fixed h0
p      = SiLU(s + t) - SiLU(t)
```

The aggregation and update are unchanged:

```
m[i]   = scatter_sum(p, dst)
h_next = h_current + FFN_l(z_target, m)
z_target = LN_l(h_current)                        # block 1: h0; block 2: h1
```

Consequences that are part of the design, not extra mechanisms:

* both blocks use the fixed `h0` for source **and** conditional state; neither block reads `h1[src]`;
* the centre's own update path is exactly FIXED1;
* `t = 0` reproduces FIXED1 exactly; `s = 0` gives a zero conditional response;
* no new parameter, no extra prediction branch, no new structural feature, no attention, no auxiliary loss;
* `0.5` is fixed for this round and is not searched.

## 3. Data and training

- Dataset/split: `ogbg-molpcba` official scaffold split, full Train (350,343) and full Valid (43,793); 128 tasks; masked BCE; official OGB macro AP.
- Official Test is not constructed, scored, or indexed.
- Seed 0; exactly one candidate training run; 12 epochs, full data, no subsampling.
- Initialisation: the historical FIXED1 seed-0 initial state, bit for bit (verified by SHA256), built from scratch. No supervised weights are loaded.
- Optimizer/dropout/data order: inherited unchanged from FIXED1 seed 0; AdamW, one LR group, batch 128, 2,738 updates/epoch, dropout 0.10, clip 5, fp32.
- The 12 epochs are the **verbatim prefix** of the historical 40-epoch per-step cosine schedule (warmup `3e-5 -> 3e-4`); the cosine is never recompressed.
- Batch order is the frozen seed-0 40-epoch plan (`global_plan_sha256 = 06f437…b6f6`); the 12-epoch prefix is not regenerated or reshuffled.
- Every epoch: full official Train AP/BCE and full official Valid AP/BCE/per-task AP in eval mode.
- Checkpoint selection: highest full official Valid macro AP within epochs 1–12; ties go to the earlier epoch.

## 4. Frozen historical FIXED1 seed-0 12-epoch reference

Read from the historical artefacts and verified before this protocol was frozen:

| quantity | value |
|---|---:|
| best Valid AP in epochs 1–12 | `0.2699915873887504` (epoch 12) |
| epoch-12 Valid AP | `0.2699915873887504` |
| last-3-epoch mean Valid AP | `0.26325568958752027` |
| epoch-12 Train AP | `0.4479189031400282` |
| epoch-12 Train BCE | `0.029789790741576318` |
| high-support tasks (Valid pos ≥20 and neg ≥20) | 107 |
| high-support mean AP at epoch 12 | `0.28359683730399793` |

The transcribed values `0.269992 / 0.269992 / 0.263256` in the task description agree with the artefacts to their printed precision.

## 5. Primary readout and promotion gates

Primary metrics:

1. best Valid AP in epochs 1–12;
2. epoch-12 Valid AP;
3. last-3-epoch mean Valid AP;
4. difference from the historical FIXED1 same-horizon values;
5. high-support task AP (107 tasks; at the common epoch 12 and, secondarily, at each arm's best epoch);
6. Train fitting metrics (AP/BCE) and GPU cost.

Promotion to "worth confirming" requires **all** of:

- best Valid AP ≥ `0.278`;
- epoch-12 Valid AP − historical epoch-12 Valid AP ≥ `+0.005`;
- last-3-epoch mean − historical last-3 mean ≥ `+0.005`;
- high-support mean AP at epoch 12 > historical (strictly positive gain);
- every correctness/training check passes and the 12 epochs complete with finite values.

Otherwise the verdict is `NO_MATERIAL_ADVANCE` and this specific response-function route stops.

These are single-seed architecture-screen criteria, not scientific confirmation. Even a pass would only report a signal worth confirming; no extra seed, control arm or mechanism experiment is run in this round.

## 6. Minimum correctness checks (must all pass)

1. Forcing `t = 0` makes the forward pass equal to original FIXED1 (bitwise on CPU, measured tolerance on GPU).
2. `s = 0` gives a zero conditional response.
3. Atom renumbering, edge order and batch isolation are correct on a real batch.
4. Block 2 does not read `h1[src]` for its message; its target path still uses `h1`.
5. Parameter count, initial state and historical training plan agree (1,128,468 parameters; initial SHA256; frozen plan SHA256; LR prefix).
6. A real batch forward/backward is finite.

Checks are run once on CPU before training (model-only and data-backed) and the real-batch finite forward/backward is repeated on the GPU device immediately before the first optimizer step. Results go to `analysis/checks_model.json`, `analysis/checks_data.json` and `analysis/checks.json`.

## 7. Budget and stop rule

- GPU stage target: **0.7 A100·h**; hard cap: **0.9 A100·h**, measured as wall time of the job on the A100 host.
- Execution regime: `res` / `a100-2`, driver 550.163.01, torch 2.5.1+cu124 (same regime as the historical FIXED1 run).
- If the full 12 epochs cannot complete within the hard cap, report `COMPUTE_BLOCKED`; data volume is never reduced.
- No early stopping based on accuracy. The run is evaluated at every epoch and stopped only by the wall clock.

## 8. Read-only reuse

- FIXED1 implementation and training recipe: `direct_structural_computation_recurrence_v0/code/{ds_model,ds_train,ds_common}.py`.
- Historical FIXED1 seed-0 artefacts: `direct_structural_computation_recurrence_v0/results/runs/FIXED1_seed0/`.
- W2 trunk/readout, data loader, evaluator and frozen order plan: inherited through the same read-only modules.
- The historical checkpoint is not loaded into the candidate; only its constant Train-only normaliser buffers were extracted to `configs/pcba_norm_buffers.json` so CPU checks do not need the 2.2 GB cache.

## 9. Deliverables

`PROTOCOL.md`, `configs/`, `code/`, `analysis/{checks,checks_model,checks_data,curves,per_task_comparison,summary}.json|csv`, `results/runs/COND_seed0/` (curve, per-task, run record; checkpoint and aligned Valid predictions kept locally with SHA256 in the manifest), `REPORT.md` with the verdict, cost and commit SHA.

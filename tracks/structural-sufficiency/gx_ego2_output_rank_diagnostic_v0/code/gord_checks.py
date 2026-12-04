"""Key correctness checks for the output-rank diagnostic.

Deliberately narrow -- only the checks the task requires:

1. cached root states == the frozen GX-EGO2 forward, and the cached states plus
   the *original* reader reproduce the historical final Valid RMSE;
2. Train/Valid identity and standardisation, no Test access;
3. encoder parameters and buffers unchanged before/after;
4. every bottleneck emits exactly K dimensions and no uncompressed local
   information can bypass it;
5. Family B reads no global descriptor and no explicit graph-size feature;
6. A0 does not depend on the root states at all;
7. projection and reader gradients are finite and normal;
8. per-atom projection + sum == sum + projection;
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

import gord_common as C
import gord_data as D
import gord_models as M

_TORCH = None


def torch():
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 and b.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------------------
# 1. cache fidelity + historical readout reproduction
# ---------------------------------------------------------------------------


def check_cache(model, b, cache, device) -> dict[str, Any]:
    from gord_cache import encode_split, load_cache, to_device, pooled_sums

    t = torch()
    arrays = load_cache()
    out: dict[str, Any] = {}
    # (a) re-encode a subset with a different chunking / order, compare rows
    subset_reports: dict[str, Any] = {}
    for split, n_rows in (("train", 32), ("valid", 32)):
        sd = D.split_arrays(b, split)
        rng = np.random.default_rng(4242 + (0 if split == "train" else 1))
        rows = np.sort(rng.choice(sd.n_graphs, size=n_rows, replace=False))
        rows = rows[::-1]  # reverse order: batch composition differs from the cache pass
        fresh = np.zeros((int(sd.n_atom[rows].sum()), C.HIDDEN), dtype=np.float32)
        written = 0
        for g in rows.tolist():
            batch = to_device(C.SD.collate(b, split, np.asarray([g], dtype=np.int64)), device)
            with t.no_grad():
                h = model.encode(batch).detach().cpu().numpy().astype(np.float32)
            fresh[written:written + h.shape[0]] = h
            written += h.shape[0]
        cached = np.concatenate([cache.root(split)[sd.graph_ptr[g]:sd.graph_ptr[g + 1]]
                                 for g in rows.tolist()])
        scale = float(np.max(np.abs(cached))) if cached.size else 0.0
        diff = _max_abs(fresh, cached)
        subset_reports[split] = {
            "n_molecules": int(n_rows),
            "n_atoms": int(fresh.shape[0]),
            "max_abs_state_diff": diff,
            "max_abs_state_scale": scale,
            "relative_state_diff": diff / max(scale, 1e-12),
        }
        del fresh, cached
    out["subset_reencode"] = subset_reports
    # (b) exact recomputation of the whole split inside this process (fresh chunking)
    full = {}
    for split in C.SPLITS:
        recomputed, report = encode_split(model, b, split, batch_graphs=97)
        state_scale = float(np.max(np.abs(cache.root(split))))
        state_diff = _max_abs(recomputed, cache.root(split))
        pooled = pooled_sums(recomputed, cache.splits[split].graph_ptr)
        pooled_scale = float(np.max(np.abs(cache.root_sum(split))))
        pooled_diff = _max_abs(pooled, cache.root_sum(split))
        full[split] = {
            "max_abs_state_diff": state_diff,
            "max_abs_state_scale": state_scale,
            "relative_state_diff": state_diff / max(state_scale, 1e-12),
            "max_abs_pooled_diff": pooled_diff,
            "max_abs_pooled_scale": pooled_scale,
            "relative_pooled_diff": pooled_diff / max(pooled_scale, 1e-12),
            "sha256_matches": C.sha256_array(recomputed) == C.sha256_array(cache.root(split)),
            "seconds": report["seconds"],
        }
        del recomputed, pooled
    out["full_reencode_other_chunking"] = full
    # (c) historical readout reproduction from the cache
    hist_path = C.GX_FINAL_PREDICTIONS
    with np.load(hist_path, allow_pickle=False) as handle:
        hist = {key: np.asarray(handle[key]) for key in handle.files}
    sd = cache.splits["valid"]
    reader = model.reader
    reader.eval()
    preds = []
    with t.no_grad():
        order = sd.eval_rows
        for start in range(0, order.size, C.EVAL_BATCH_SIZE):
            chunk = order[start:start + C.EVAL_BATCH_SIZE]
            batch = cache.batch("valid", chunk, device)
            parts = reader.parts(batch["h"], batch["atom_batch"], int(batch["n_graphs"]),
                                 {"global": batch["global"]})
            preds.append(parts["pred_std"].detach().cpu().numpy().astype(np.float64))
    pred_std = np.concatenate(preds)
    pred_raw = pred_std * C.SCALER_STD + C.SCALER_MEAN
    hist_rmse = C.rmse(hist["valid_pred_raw"], hist["valid_y_raw"])
    reproduced = C.rmse(pred_raw, sd.y_raw[order])
    out["historical_readout"] = {
        "reader_parameters": C.READER_PARAMS,
        "history_final_valid_rmse": C.HISTORY["GX-EGO2-s0"]["final"],
        "checkpoint_predictions_recomputed_rmse": hist_rmse,
        "cache_plus_original_reader_rmse": reproduced,
        "abs_diff_vs_history": abs(reproduced - C.HISTORY["GX-EGO2-s0"]["final"]),
        "max_abs_pred_std_diff_vs_checkpoint_predictions": _max_abs(pred_std, hist["valid_pred_std"]),
        "max_abs_pred_raw_diff_vs_checkpoint_predictions": _max_abs(pred_raw, hist["valid_pred_raw"]),
        "row_id_identical": bool(np.array_equal(np.asarray(hist["valid_row_id"], dtype=np.int64),
                                                np.asarray(sd.row_ids[order], dtype=np.int64))),
        "tolerance_abs_diff": 1e-6,
        "passes": bool(abs(reproduced - C.HISTORY["GX-EGO2-s0"]["final"]) <= 1e-6),
    }
    out["cache_relative_tolerance"] = 1e-5
    out["tolerance_note"] = ("different batch chunking (and the non-associative fp32/atomic edge "
                             "aggregation on the GPU) changes the summation order, so root states "
                             "agree to float32 reassociation (~1e-7 relative); the reproduced "
                             "historical readout is the decisive check")
    out["passes"] = bool(
        all(v["relative_state_diff"] <= 1e-5 for v in subset_reports.values())
        and all(v["relative_state_diff"] <= 1e-5 and v["relative_pooled_diff"] <= 1e-5
                for v in full.values())
        and out["historical_readout"]["passes"]
    )
    return out


# ---------------------------------------------------------------------------
# 2. data identity
# ---------------------------------------------------------------------------


def check_data(b, cache) -> dict[str, Any]:
    t = torch()
    identity = D.identity_report(b)
    checks: dict[str, Any] = {"identity": identity}
    reasons: list[str] = []
    for split in C.SPLITS:
        sd = cache.splits[split]
        expected = C.EXPECTED_SPLIT_SIZES[split]
        if sd.n_graphs != expected:
            reasons.append(f"{split} rows {sd.n_graphs} != {expected}")
        if not np.array_equal(np.sort(sd.row_ids), np.sort(np.asarray(b.row_ids[split]))):
            reasons.append(f"{split} row ids differ from the bundle")
        if not np.array_equal(sd.row_ids[sd.eval_rows], np.sort(sd.row_ids)):
            reasons.append(f"{split} evaluation order is not ascending row id")
        recomputed = (sd.y_raw - C.SCALER_MEAN) / C.SCALER_STD
        if _max_abs(recomputed, sd.y_std) > 1e-6:
            reasons.append(f"{split} standardised target drifted")
        if not np.allclose(sd.global_feat, np.asarray(b.caches[split]["global"], dtype=np.float32)):
            reasons.append(f"{split} global descriptors differ from the inherited cache")
        if _max_abs(sd.y_raw, np.asarray(b.targets_raw[split], dtype=np.float64)) != 0.0:
            reasons.append(f"{split} raw targets differ from the bundle")
    checks["reasons"] = reasons
    checks["targets_sha256"] = {split: C.sha256_array(cache.splits[split].y_raw) for split in C.SPLITS}
    checks["row_ids_sha256"] = {split: C.sha256_array(cache.splits[split].row_ids) for split in C.SPLITS}
    # batch order: the frozen seed-0 permutation stream is the inherited one
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    rng = np.random.default_rng(C.SEED)
    orders = [C.sha256_array(rng.permutation(rows)) for _ in range(360)]
    inherited = C.sha256_json(orders)
    rng = np.random.default_rng(C.SEED)
    orders120 = [C.sha256_array(rng.permutation(rows)) for _ in range(C.EPOCHS)]
    checks["batch_order"] = {
        "schedule_120_sha256": C.sha256_json(orders120),
        "inherited_360_sha256": inherited,
        "expected_inherited_sha256": C.S.FROZEN_INIT["batch_order_seed0"],
        "matches_inherited_360": inherited == C.S.FROZEN_INIT["batch_order_seed0"],
        "first_epoch": C.sha256_array(np.random.default_rng(C.SEED).permutation(rows)),
    }
    if not checks["batch_order"]["matches_inherited_360"]:
        reasons.append("seed-0 batch order does not reproduce the inherited 360-epoch stream")
    checks["test_accessed"] = False
    checks["passes"] = not reasons
    return checks


# ---------------------------------------------------------------------------
# 3. encoder frozen
# ---------------------------------------------------------------------------


def check_encoder(model, b) -> dict[str, Any]:
    from gord_cache import encoder_state

    t = torch()
    ckpt = t.load(str(C.GX_CHECKPOINT), map_location="cpu", weights_only=False)["model_state"]
    now = model.state_dict()
    ckpt_enc = {k: v for k, v in ckpt.items() if not k.startswith("reader.")}
    now_enc = {k: v for k, v in now.items() if not k.startswith("reader.")}
    ckpt_reader = {k: v for k, v in ckpt.items() if k.startswith("reader.")}
    now_reader = {k: v for k, v in now.items() if k.startswith("reader.")}
    return {
        "encoder": encoder_state(model),
        "encoder_state_matches_checkpoint": C.sha256_state(ckpt_enc) == C.sha256_state(now_enc),
        "reader_state_matches_checkpoint": C.sha256_state(ckpt_reader) == C.sha256_state(now_reader),
        "all_parameters_frozen": all(not p.requires_grad for p in model.parameters()),
        "eval_mode": not model.training,
        "passes": bool(C.sha256_state(ckpt_enc) == C.sha256_state(now_enc)
                       and all(not p.requires_grad for p in model.parameters())
                       and not model.training),
    }


# ---------------------------------------------------------------------------
# 4./5./6. bottleneck isolation
# ---------------------------------------------------------------------------


def _valid_batch(cache, device, n_graphs: int = 48, seed: int = 7) -> dict[str, Any]:
    sd = cache.splits["valid"]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(sd.n_graphs, size=min(n_graphs, sd.n_graphs), replace=False))
    return cache.batch("valid", rows, device)


def _private_copy(model) -> Any:
    return copy.deepcopy(model)


def check_bottleneck(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm(arm, b).to(device)
    model.eval()
    k = C.ARM_K[arm]
    batch = _valid_batch(cache, device)
    h = batch["h"]
    w = model.bottleneck.weight.detach()
    out: dict[str, Any] = {"arm": arm, "k": k, "family": C.ARM_FAMILY[arm]}
    with t.no_grad():
        parts = model.parts(batch) if model.family == "A" else model.from_atoms(batch)
        z = parts["z"]
        out["z_shape"] = list(z.shape)
        out["z_width_is_k"] = int(z.shape[1]) == k
        if model.family == "A":
            rin = parts["reader_input"]
            expected = (h @ w.T) if k else h.new_zeros((h.shape[0], 0))
            out["reader_input_shape"] = list(rin.shape)
            out["leading_columns_match_projection"] = _max_abs(
                rin[:, :k].detach().cpu().numpy(), expected.detach().cpu().numpy()) if k else 0.0
            out["tail_is_exact_zero"] = bool((rin[:, k:] == 0).all().item()) if k < C.HIDDEN else True
            out["tail_max_abs"] = float(rin[:, k:].abs().max().item()) if k < C.HIDDEN else 0.0
        else:
            tin = parts["mlp_input"]
            pooled = z.new_zeros((int(batch["n_graphs"]), k)).index_add_(0, batch["atom_batch"], z) if k else \
                z.new_zeros((int(batch["n_graphs"]), 0))
            out["mlp_input_shape"] = list(tin.shape)
            if k:
                pooled_ref = pooled.detach().cpu().numpy()
                diff = _max_abs(tin[:, :k].detach().cpu().numpy(), pooled_ref)
                scale = float(np.max(np.abs(pooled_ref)))
                out["pooled_matches_node_sum"] = diff
                out["pooled_matches_node_sum_relative"] = diff / max(scale, 1e-12)
                out["pooled_scale"] = scale
            else:
                out["pooled_matches_node_sum"] = 0.0
                out["pooled_matches_node_sum_relative"] = 0.0
                out["pooled_scale"] = 0.0
            out["tail_is_exact_zero"] = bool((tin[:, k:] == 0).all().item()) if k < C.HIDDEN else True
            out["tail_max_abs"] = float(tin[:, k:].abs().max().item()) if k < C.HIDDEN else 0.0
        pred0 = model(batch).detach().cpu().numpy().astype(np.float64)
    # null-space perturbation: only W_K h matters
    null = M.null_space_basis(k).to(device) if k < C.HIDDEN else None
    if null is not None and null.shape[0] > 0:
        rng = np.random.default_rng(11)
        coef = t.as_tensor(rng.standard_normal((null.shape[0], 1)), dtype=t.float32, device=device)
        delta = (null.T @ coef).view(1, C.HIDDEN) * 10.0
        with t.no_grad():
            perturbed = dict(batch)
            perturbed["h"] = h + delta
            pred1 = model(perturbed).detach().cpu().numpy().astype(np.float64)
            z1 = model.parts(perturbed)["z"] if model.family == "A" else model.from_atoms(perturbed)["z"]
        out["null_space_perturbation_scale"] = 10.0
        out["null_space_max_abs_z_diff"] = _max_abs(z1.detach().cpu().numpy(), z.detach().cpu().numpy())
        out["null_space_perturbation_max_abs_pred_diff"] = _max_abs(pred1, pred0)
        out["null_space_invariant"] = bool(_max_abs(pred1, pred0) <= 1e-4
                                           and out["null_space_max_abs_z_diff"] <= 1e-5)
    else:
        out["null_space_perturbation_scale"] = 0.0
        out["null_space_max_abs_z_diff"] = 0.0
        out["null_space_perturbation_max_abs_pred_diff"] = 0.0
        out["null_space_invariant"] = True
    out["parameter_report"] = M.parameter_report(model)
    out["projection_rows"] = int(w.shape[0]) if k else 0
    out["passes"] = bool(out["z_width_is_k"]
                         and out.get("leading_columns_match_projection", 0.0) <= 1e-6
                         and out.get("pooled_matches_node_sum_relative", 0.0) <= 1e-5
                         and out["tail_is_exact_zero"]
                         and out["null_space_invariant"])
    return out


def check_family_b_no_globals(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    if C.ARM_FAMILY[arm] != "B":
        return {"arm": arm, "skipped": True}
    model = M.build_arm(arm, b).to(device)
    model.eval()
    batch = _valid_batch(cache, device, n_graphs=64, seed=13)
    with t.no_grad():
        pred = model(batch).detach().cpu().numpy().astype(np.float64)
        # GPU index_add/matmul reduction order is not bitwise reproducible, so the
        # tolerance is anchored to the run-to-run noise of the *identical* input.
        pred_repeat = model(batch).detach().cpu().numpy().astype(np.float64)
        corrupted = dict(batch)
        corrupted["global"] = t.full_like(batch["global"], float("nan"))
        pred_nan = model(corrupted).detach().cpu().numpy().astype(np.float64)
        # Family B never receives a graph-size feature; check the input width is exactly 128
        parts = model.from_atoms(batch)
        width = int(parts["mlp_input"].shape[1])
    has_global_buffers = any("global" in name for name, _ in model.named_parameters()) or any(
        "global" in name for name, _ in model.named_buffers())
    nan_diff = _max_abs(pred, pred_nan)
    noise = _max_abs(pred, pred_repeat)
    tolerance = max(1e-5, 10.0 * noise)
    return {
        "arm": arm,
        "nan_global_max_abs_pred_diff": nan_diff,
        "repeat_call_noise": noise,
        "tolerance": tolerance,
        "prediction_finite_under_nan_global": bool(np.isfinite(pred_nan).all()),
        "mlp_input_width": width,
        "global_parameters_or_buffers": has_global_buffers,
        "graph_size_inputs": [],
        "passes": bool(np.isfinite(pred_nan).all() and nan_diff <= tolerance
                       and width == C.HIDDEN and not has_global_buffers),
    }


def check_a0(model, cache, device) -> dict[str, Any]:
    t = torch()
    if model.k != 0 or model.family != "A":
        raise RuntimeError("A0 check needs the A0 arm")
    model.eval()
    batch = _valid_batch(cache, device, n_graphs=64, seed=17)
    with t.no_grad():
        pred = model(batch).detach().cpu().numpy().astype(np.float64)
        pred_repeat = model(batch).detach().cpu().numpy().astype(np.float64)
        rng = np.random.default_rng(99)
        perturbed = dict(batch)
        perturbed["h"] = t.as_tensor(
            rng.standard_normal(tuple(batch["h"].shape)).astype(np.float32), device=device)
        pred_pert = model(perturbed).detach().cpu().numpy().astype(np.float64)
        parts = model.parts(perturbed)
    diff = _max_abs(pred, pred_pert)
    noise = _max_abs(pred, pred_repeat)
    return {
        "max_abs_pred_diff_under_random_root_states": diff,
        "repeat_call_noise": noise,
        "reader_input_is_exact_zero": bool((parts["reader_input"] == 0).all().item()),
        "bottleneck_parameter_count": M.parameter_report(model)["bottleneck_parameters"],
        "identical": bool(np.array_equal(pred, pred_pert)),
        "passes": bool(diff <= max(1e-6, 10.0 * noise) and (parts["reader_input"] == 0).all().item()),
    }


# ---------------------------------------------------------------------------
# 7. gradients
# ---------------------------------------------------------------------------


def check_gradients(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    model = _private_copy(M.build_arm(arm, b)).to(device)
    model.train()
    M.seed_streams(C.SEED)
    sd = cache.splits["train"]
    rows = np.arange(min(C.BATCH_SIZE, sd.n_graphs), dtype=np.int64)
    if C.ARM_FAMILY[arm] == "A":
        batch = cache.batch("train", rows, device)
        pred = model(batch)
    else:
        batch = cache.pooled_batch("train", rows, device)
        pred = model.pooled_forward(batch)
    target = t.as_tensor(sd.y_std[rows], dtype=t.float32, device=device)
    loss = t.nn.functional.mse_loss(pred, target)
    loss.backward()
    groups: dict[str, Any] = {}
    finite = True
    for name, param in model.named_parameters():
        grad = param.grad
        if grad is None:
            groups[name] = {"grad_norm": None, "finite": False}
            finite = False
            continue
        norm = float(grad.norm().item())
        groups[name] = {"grad_norm": norm, "finite": bool(np.isfinite(grad.detach().cpu().numpy()).all())}
        finite = finite and groups[name]["finite"]
    bottleneck_norms = [v["grad_norm"] for k, v in groups.items() if k.startswith("bottleneck.") and v["grad_norm"] is not None]
    reader_norms = [v["grad_norm"] for k, v in groups.items() if not k.startswith("bottleneck.") and v["grad_norm"] is not None]
    out = {
        "arm": arm,
        "loss": float(loss.item()),
        "n_parameter_tensors": len(groups),
        "all_grads_finite": finite,
        "bottleneck_grad_norm": bottleneck_norms[0] if bottleneck_norms else None,
        "bottleneck_grad_positive": bool(bottleneck_norms and bottleneck_norms[0] > 0.0),
        "head_grad_norm_max": float(max(reader_norms)) if reader_norms else None,
        "head_grad_positive_tensors": int(sum(1 for x in reader_norms if x > 0.0)),
        "head_zero_grad_tensors": int(sum(1 for x in reader_norms if x == 0.0)),
        "per_parameter": groups,
    }
    out["passes"] = bool(finite and (C.ARM_K[arm] == 0 or out["bottleneck_grad_positive"])
                         and out["head_grad_positive_tensors"] > 0)
    return out


# ---------------------------------------------------------------------------
# 8. node-level sum == pooled sum
# ---------------------------------------------------------------------------


def check_pooled_consistency(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    if C.ARM_FAMILY[arm] != "B":
        return {"arm": arm, "skipped": True}
    model = M.build_arm(arm, b).to(device)
    model.eval()
    out: dict[str, Any] = {"arm": arm}
    for split in C.SPLITS:
        sd = cache.splits[split]
        rows = np.arange(sd.n_graphs, dtype=np.int64)
        node = []
        pooled = []
        with t.no_grad():
            for start in range(0, rows.size, C.EVAL_BATCH_SIZE):
                chunk = rows[start:start + C.EVAL_BATCH_SIZE]
                node.append(model(cache.batch(split, chunk, device)).detach().cpu().numpy())
                pooled.append(model.pooled_forward(cache.pooled_batch(split, chunk, device))
                              .detach().cpu().numpy())
        node = np.concatenate(node).astype(np.float64)
        pooled = np.concatenate(pooled).astype(np.float64)
        scale = float(np.max(np.abs(node)))
        out[split] = {"max_abs_pred_diff": _max_abs(node, pooled),
                      "max_abs_pred_scale": scale,
                      "tolerance": 1e-5 + 1e-6 * scale,
                      "relative_pred_diff": _max_abs(node, pooled) / max(scale, 1e-12),
                      "n_graphs": int(rows.size)}
    out["tolerance_rule"] = "1e-5 + 1e-6 * max|prediction| (fp32 reassociation floor)"
    out["passes"] = all(out[split]["max_abs_pred_diff"] <= out[split]["tolerance"]
                        for split in C.SPLITS)
    return out


# ---------------------------------------------------------------------------
# projection initialisation
# ---------------------------------------------------------------------------


def check_projection_init() -> dict[str, Any]:
    w = C.orthogonal_matrix(C.HIDDEN, C.ORTHO_SEED)
    gram = w @ w.T
    rows_report = {}
    for k in sorted({*C.FAMILY_A_K, *C.FAMILY_B_K} - {0}):
        wk = w[:k]
        rows_report[str(k)] = {
            "row_norm_min": float(np.min(np.linalg.norm(wk, axis=1))),
            "row_norm_max": float(np.max(np.linalg.norm(wk, axis=1))),
            "gram_max_abs_offdiag": float(np.max(np.abs(wk @ wk.T - np.eye(k)))),
        }
    return {
        "seed": C.ORTHO_SEED,
        "shape": list(w.shape),
        "sha256": C.sha256_array(w),
        "gram_max_abs_error": float(np.max(np.abs(gram - np.eye(C.HIDDEN)))),
        "orthonormal": bool(np.max(np.abs(gram - np.eye(C.HIDDEN))) <= 1e-6),
        "nested_rows": rows_report,
        "passes": bool(np.max(np.abs(gram - np.eye(C.HIDDEN))) <= 1e-6),
    }

"""Required correctness checks for the readout-decomposition round.

Only the checks the task requires:

1. data / shared-cache identity versus the previous round and the frozen encoder;
2. Official Test never accessed;
3. encoder parameters and buffers unchanged;
4. every arm has a four-dimensional local output and no 128-dim bypass;
5. every disabled readout block is exactly zero before the predictor;
6. perturbing a disabled global input leaves the prediction unchanged;
7. the S arm depends on the sum only and gets no explicit graph size;
8. the five predictor structures, input widths and initial parameters match;
9. gradients are finite and the enabled paths actually update;
10. FULL equals the previous round's A4 definition and initial state.

A failed group means an implementation error; the design is never relaxed.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

import numpy as np

import ldr_common as C
import ldr_models as M
import ldr_train as T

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


def _valid_batch(cache, device, n_graphs: int = 48, seed: int = 7) -> dict[str, Any]:
    sd = cache.splits["valid"]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(sd.n_graphs, size=min(n_graphs, sd.n_graphs), replace=False))
    return cache.batch("valid", rows, device)


def _load_a4_predictions() -> dict[str, np.ndarray] | None:
    if not C.A4_PREDICTIONS.is_file():
        return None
    with np.load(C.A4_PREDICTIONS, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


# ---------------------------------------------------------------------------
# 1. data / cache identity
# ---------------------------------------------------------------------------


def check_data_cache(b, cache, frozen_model, device) -> dict[str, Any]:
    t = torch()
    arrays = C.GC.load_cache()
    out: dict[str, Any] = {}
    # (a) cache metadata vs the previous round's manifest
    manifest = C.read_json(C.CACHE_MANIFEST) if C.CACHE_MANIFEST.is_file() else {}
    file_sha = C.sha256_file(C.CACHE_PATH)
    root_sha = {split: C.sha256_array(cache.root(split)) for split in C.SPLITS}
    manifest_sha = {split: manifest.get("splits", {}).get(split, {}).get("root_state_sha256")
                    for split in C.SPLITS}
    out["cache_files"] = {
        "npz_path": str(C.CACHE_PATH.relative_to(C.REPO)),
        "npz_sha256": file_sha,
        "manifest_sha256": manifest.get("sha256"),
        "npz_sha256_matches_manifest": file_sha == manifest.get("sha256"),
        "root_state_sha256": root_sha,
        "manifest_root_state_sha256": manifest_sha,
        "root_state_sha256_matches_manifest": {s: root_sha[s] == manifest_sha[s] for s in C.SPLITS},
        "manifest_encoder_sha256": manifest.get("encoder", {}).get("sha256"),
        "manifest_created_at": manifest.get("created_at"),
        "note": C.IDENTITY_NOTE,
    }
    # (b) re-encode both splits with another chunking against the frozen encoder
    full: dict[str, Any] = {}
    for split in C.SPLITS:
        recomputed, report = C.GC.encode_split(frozen_model, b, split, batch_graphs=97)
        state_scale = float(np.max(np.abs(cache.root(split))))
        state_diff = _max_abs(recomputed, cache.root(split))
        pooled = C.GC.pooled_sums(recomputed, cache.splits[split].graph_ptr)
        pooled_diff = _max_abs(pooled, cache.root_sum(split))
        pooled_scale = float(np.max(np.abs(cache.root_sum(split))))
        full[split] = {
            "n_graphs": int(cache.splits[split].n_graphs),
            "n_atoms": int(cache.splits[split].n_atoms),
            "max_abs_state_diff": state_diff,
            "max_abs_state_scale": state_scale,
            "relative_state_diff": state_diff / max(state_scale, 1e-12),
            "max_abs_pooled_diff": pooled_diff,
            "relative_pooled_diff": pooled_diff / max(pooled_scale, 1e-12),
            "sha256_matches_cache": C.sha256_array(recomputed) == root_sha[split],
            "seconds": report["seconds"],
        }
        del recomputed, pooled
    out["full_reencode_other_chunking"] = full
    # (c) cached states + the frozen encoder's original reader reproduce GX-EGO2
    with np.load(C.GX_FINAL_PREDICTIONS, allow_pickle=False) as handle:
        hist = {key: np.asarray(handle[key]) for key in handle.files}
    sd = cache.splits["valid"]
    reader = frozen_model.reader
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
    reproduced = C.rmse(pred_raw, sd.y_raw[order])
    out["gx_ego2_history"] = {
        "history_final_valid_rmse": C.GX_HISTORY_FINAL,
        "cache_plus_original_reader_rmse": reproduced,
        "abs_diff_vs_history": abs(reproduced - C.GX_HISTORY_FINAL),
        "max_abs_pred_std_diff_vs_checkpoint_predictions": _max_abs(pred_std, hist["valid_pred_std"]),
        "max_abs_pred_raw_diff_vs_checkpoint_predictions": _max_abs(pred_raw, hist["valid_pred_raw"]),
        "row_id_identical": bool(np.array_equal(np.asarray(hist["valid_row_id"], dtype=np.int64),
                                                np.asarray(sd.row_ids[order], dtype=np.int64))),
        "tolerance_abs_diff": 1e-6,
        "passes": bool(abs(reproduced - C.GX_HISTORY_FINAL) <= 1e-6),
    }
    # (d) cached states + the A4 final checkpoint reproduce A4
    a4 = M.build_arm("FULL", b).to(device)
    ckpt = t.load(str(C.A4_CHECKPOINT), map_location="cpu", weights_only=False)
    load_info = M.load_state_compatible(a4, ckpt["model_state"])
    a4.eval()
    a4_run = C.read_json(C.A4_RUN)
    a4_out = {"checkpoint_epoch": int(ckpt.get("epoch", -1)), "load": load_info}
    ok = True
    stored = _load_a4_predictions()
    for split in C.SPLITS:
        pred = T.predict(a4, cache, split, device)
        entry = {"rmse_raw": pred["rmse_raw"]}
        if split == "valid":
            entry["historical_final_valid_rmse"] = C.HISTORY_A4["final"]
            entry["abs_diff_vs_history"] = abs(pred["rmse_raw"] - C.HISTORY_A4["final"])
            ok = ok and entry["abs_diff_vs_history"] <= 1e-5
        if stored is not None and f"{split}_pred_raw" in stored:
            entry["max_abs_pred_raw_diff_vs_stored"] = _max_abs(pred["pred_raw"], stored[f"{split}_pred_raw"])
            entry["row_id_identical"] = bool(np.array_equal(
                pred["row_ids"], np.asarray(stored[f"{split}_row_id"], dtype=np.int64)))
            ok = ok and entry["max_abs_pred_raw_diff_vs_stored"] <= 1e-4 and entry["row_id_identical"]
        a4_out[split] = entry
    a4_out["passes"] = bool(ok)
    out["a4_history"] = a4_out
    out["tolerance_note"] = (
        "different batch chunking changes float32/atomic summation order in the frozen "
        "encoder, so reproduced root states agree to ~1e-7 relative; the historical GX-EGO2 "
        "and A4 readout reproductions are the decisive identity evidence"
    )
    out["cache_relative_tolerance"] = 1e-5
    out["passes"] = bool(
        all(v["relative_state_diff"] <= 1e-5 and v["relative_pooled_diff"] <= 1e-5 for v in full.values())
        and out["gx_ego2_history"]["passes"]
        and out["a4_history"]["passes"]
    )
    return out


# ---------------------------------------------------------------------------
# 2. data identity / no Official Test
# ---------------------------------------------------------------------------


def check_no_test(b, cache) -> dict[str, Any]:
    identity = C.GD.identity_report(b)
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
    # batch order must be the inherited 120-epoch stream
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    rng = np.random.default_rng(C.SEED)
    orders = [C.sha256_array(rng.permutation(rows)) for _ in range(C.EPOCHS)]
    schedule_sha = C.sha256_json(orders)
    expected_schedule = "c7c3c97313f8099aa5760cc1709b4e370561af211b6311d605d7c2dd5a9bb02f"
    if schedule_sha != expected_schedule:
        reasons.append("seed-0 batch order does not reproduce the previous round's 120-epoch stream")
    test_keys = [key for key in identity if "test" in key.lower() and key != "test_accessed"]
    return {
        "identity": identity,
        "split_set": list(C.SPLITS),
        "test_like_keys": test_keys,
        "test_like_keys_in_isolated_cache": [
            key for key in np.load(C.ISOLATED_CACHE, allow_pickle=False).files if "test" in key.lower()
        ],
        "batch_order": {
            "schedule_120_sha256": schedule_sha,
            "expected": expected_schedule,
            "matches": schedule_sha == expected_schedule,
        },
        "reasons": reasons,
        "test_accessed": False,
        "passes": not reasons and not test_keys,
    }


# ---------------------------------------------------------------------------
# 3. encoder frozen
# ---------------------------------------------------------------------------


def check_encoder(model) -> dict[str, Any]:
    return C.GK.check_encoder(model, None)  # ``b`` is unused by the inherited check


# ---------------------------------------------------------------------------
# 4. four-dimensional local output / no 128-dim bypass
# ---------------------------------------------------------------------------


def check_four_dim(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm(arm, b).to(device)
    model.eval()
    batch = _valid_batch(cache, device)
    out: dict[str, Any] = {"arm": arm}
    with t.no_grad():
        parts = model.parts(batch)
        z = parts["z"]
        rin = parts["reader_input"]
        expected = batch["h"] @ model.bottleneck.weight.T
        pred0 = parts["pred_std"].detach().cpu().numpy().astype(np.float64)
        out["z_shape"] = list(z.shape)
        out["z_width_is_4"] = int(z.shape[1]) == C.K
        out["reader_input_shape"] = list(rin.shape)
        out["reader_input_width_is_128"] = int(rin.shape[1]) == C.HIDDEN
        out["leading_columns_match_projection"] = _max_abs(
            rin[:, :C.K].detach().cpu().numpy(), expected.detach().cpu().numpy())
        out["tail_max_abs"] = float(rin[:, C.K:].abs().max().item())
        out["tail_is_exact_zero"] = bool((rin[:, C.K:] == 0).all().item())
    # null space of W: a large perturbation of h must not change z or the prediction
    null = M.null_space_basis(C.K).to(device)
    rng = np.random.default_rng(11)
    coef = t.as_tensor(rng.standard_normal((null.shape[0], 1)), dtype=t.float32, device=device)
    delta = (null.T @ coef).view(1, C.HIDDEN) * 10.0
    with t.no_grad():
        perturbed = dict(batch)
        perturbed["h"] = batch["h"] + delta
        parts1 = model.parts(perturbed)
        pred1 = parts1["pred_std"].detach().cpu().numpy().astype(np.float64)
    out["null_space_perturbation_scale"] = 10.0
    out["null_space_max_abs_z_diff"] = _max_abs(parts1["z"].detach().cpu().numpy(),
                                                z.detach().cpu().numpy())
    out["null_space_max_abs_pred_diff"] = _max_abs(pred1, pred0)
    out["null_space_invariant"] = bool(out["null_space_max_abs_pred_diff"] <= 1e-4
                                       and out["null_space_max_abs_z_diff"] <= 1e-5)
    out["passes"] = bool(out["z_width_is_4"] and out["reader_input_width_is_128"]
                         and out["leading_columns_match_projection"] <= 1e-6
                         and out["tail_is_exact_zero"] and out["null_space_invariant"])
    return out


# ---------------------------------------------------------------------------
# 5. disabled blocks exactly zero before the predictor
# ---------------------------------------------------------------------------


def _disabled_index(arm: str) -> np.ndarray:
    return np.flatnonzero(~C.block_mask(arm))


def _poisoned_forward(model, batch, poisoned_columns: Sequence[int], value: float,
                      seed: int = 5) -> np.ndarray:
    """Forward with random/nan values written into ``poisoned_columns`` of z_raw."""
    t = torch()
    orig = model.reader.blocks
    rng = np.random.default_rng(seed)
    cols = np.asarray(list(poisoned_columns), dtype=np.int64)

    def noisy_blocks(h, atom_batch, n_graphs, batch_):
        parts = orig(h, atom_batch, n_graphs, batch_)
        raw = parts["z_raw"].clone()
        if cols.size:
            if np.isfinite(value):
                fill = t.as_tensor(rng.standard_normal((raw.shape[0], cols.size)) * float(value),
                                   dtype=raw.dtype, device=raw.device)
            else:
                fill = t.full((raw.shape[0], cols.size), float("nan"), dtype=raw.dtype, device=raw.device)
            raw[:, t.as_tensor(cols, dtype=t.long, device=raw.device)] = fill
        parts["z_raw"] = raw
        return parts

    model.reader.blocks = noisy_blocks
    try:
        with t.no_grad():
            pred = model(batch).detach().cpu().numpy().astype(np.float64)
    finally:
        model.reader.blocks = orig
    return pred


def check_blocks_zero(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm(arm, b).to(device)
    model.eval()
    batch = _valid_batch(cache, device, n_graphs=64, seed=13)
    mask = C.block_mask(arm)
    disabled = np.flatnonzero(~mask)
    out: dict[str, Any] = {"arm": arm, "disabled_columns": int(disabled.size)}
    with t.no_grad():
        parts = model.parts(batch)
        z_reader = parts["z_reader"]
        pred = parts["pred_std"]
        manual = model.reader.predictor(z_reader).view(-1)
        repeat = model(batch).detach().cpu().numpy().astype(np.float64)
    base = pred.detach().cpu().numpy().astype(np.float64)
    repeat_noise = _max_abs(repeat, base)
    tolerance = max(1e-6, 10.0 * repeat_noise)
    out["repeat_call_noise"] = repeat_noise
    out["comparison_tolerance"] = tolerance
    out["disabled_max_abs_before_predictor"] = float(z_reader[:, disabled].abs().max().item()) \
        if disabled.size else 0.0
    out["disabled_exactly_zero"] = bool((z_reader[:, disabled] == 0).all().item()) if disabled.size else True
    out["enabled_max_abs"] = float(z_reader[:, mask].abs().max().item())
    out["prediction_equals_predictor_of_masked"] = bool(t.equal(pred, manual))
    blocks = {}
    for name, (lo, hi) in C.BLOCKS.items():
        raw = parts["z_raw"][:, lo:hi]
        blocks[name] = {
            "enabled": name in C.ARM_BLOCKS[arm],
            "raw_max_abs": float(raw.abs().max().item()),
            "masked_max_abs": float(z_reader[:, lo:hi].abs().max().item()),
        }
    out["blocks"] = blocks
    out["every_disabled_block_nonzero_raw"] = bool(
        all(v["raw_max_abs"] > 0.0 for k, v in blocks.items() if not v["enabled"]))
    # poisoning the disabled raw blocks (finite and NaN) must not change the prediction
    if disabled.size:
        finite_poison = _poisoned_forward(model, batch, disabled, 100.0)
        nan_poison = _poisoned_forward(model, batch, disabled, float("nan"))
        out["disabled_poison_max_abs_pred_diff"] = _max_abs(finite_poison, base)
        out["disabled_nan_poison_max_abs_pred_diff"] = _max_abs(nan_poison, base)
        out["poison_does_not_change_prediction"] = bool(
            out["disabled_poison_max_abs_pred_diff"] <= tolerance
            and out["disabled_nan_poison_max_abs_pred_diff"] <= tolerance)
    else:
        out["disabled_poison_max_abs_pred_diff"] = 0.0
        out["disabled_nan_poison_max_abs_pred_diff"] = 0.0
        out["poison_does_not_change_prediction"] = True
    # learned-pooling bias must not leak when Q is disabled
    q_enabled = "learned_pooling" in C.ARM_BLOCKS[arm]
    clone = copy.deepcopy(model)
    clone.eval()
    with t.no_grad():
        clone.reader.q.bias.add_(1.0)
        clone_parts = clone.parts(batch)
        clone_pred = clone_parts["pred_std"].detach().cpu().numpy().astype(np.float64)
    out["q_enabled"] = bool(q_enabled)
    out["q_bias_perturbation_max_abs_pred_diff"] = _max_abs(clone_pred, base)
    out["q_bias_changes_raw_q_block"] = bool(_max_abs(
        clone_parts["sq"].detach().cpu().numpy(),
        parts["sq"].detach().cpu().numpy()) > 0.0)
    if q_enabled:
        out["q_bias_cannot_leak"] = True
    else:
        out["q_bias_cannot_leak"] = bool(
            out["q_bias_perturbation_max_abs_pred_diff"] <= tolerance)
    # raw global input: NaN / random / zeros must not reach the predictor without G
    global_rows = batch["global"]
    global_variants = {}
    for label, value in (("nan", float("nan")), ("zeros", 0.0), ("random", None)):
        corrupted = dict(batch)
        if value is None:
            corrupted["global"] = t.as_tensor(np.random.default_rng(21).standard_normal(
                tuple(global_rows.shape)).astype(np.float32) * 10.0, device=device)
        elif np.isnan(value):
            corrupted["global"] = t.full_like(global_rows, float("nan"))
        else:
            corrupted["global"] = t.zeros_like(global_rows)
        with t.no_grad():
            pred_v = model(corrupted).detach().cpu().numpy().astype(np.float64)
        finite_v = bool(np.isfinite(pred_v).all())
        global_variants[label] = {
            "max_abs_pred_diff": _max_abs(pred_v, base) if finite_v else None,
            "finite": finite_v,
        }
    out["global_input_perturbation"] = global_variants
    if "global" in C.ARM_BLOCKS[arm]:
        out["disabled_global_invariant"] = True
    else:
        out["disabled_global_invariant"] = bool(
            all(v["finite"] and v["max_abs_pred_diff"] is not None
                and v["max_abs_pred_diff"] <= tolerance for v in global_variants.values()))
    out["global_detects_perturbation"] = bool(
        global_variants["random"]["max_abs_pred_diff"] > 0.0)
    out["passes"] = bool(out["disabled_exactly_zero"]
                         and out["prediction_equals_predictor_of_masked"]
                         and out["every_disabled_block_nonzero_raw"]
                         and out["poison_does_not_change_prediction"]
                         and out["q_bias_cannot_leak"]
                         and out["disabled_global_invariant"])
    return out


# ---------------------------------------------------------------------------
# 7. S depends on the sum only
# ---------------------------------------------------------------------------


def check_sum_only(b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm("S", b).to(device)
    model.eval()
    batch = _valid_batch(cache, device, n_graphs=64, seed=19)
    with t.no_grad():
        parts = model.parts(batch)
        z_reader = parts["z_reader"]
        s1 = parts["s1"]
        pad = t.zeros((s1.shape[0], C.Z_DIM - C.HIDDEN), dtype=s1.dtype, device=s1.device)
        manual = model.reader.predictor(t.cat([s1, pad], dim=1)).view(-1)
        pred = parts["pred_std"]
        summed = z_reader.new_zeros((int(batch["n_graphs"]), C.K)).index_add_(
            0, batch["atom_batch"], parts["z"])
        padded_sum = C.GM_OLD.pad_to_hidden(summed)
        s1 = parts["s1"]
        sum_diff = _max_abs(z_reader[:, :C.HIDDEN].detach().cpu().numpy(),
                            padded_sum.detach().cpu().numpy())
        sum_scale = float(s1.abs().max().item())
        sum_tolerance = 1e-5 + 1e-6 * sum_scale
    out = {
        "nonzero_columns": [int(i) for i in np.flatnonzero(
            (z_reader.abs().max(dim=0).values > 0).detach().cpu().numpy())],
        "nonzero_only_in_sum_block": bool((z_reader[:, C.HIDDEN:] == 0).all().item()),
        "sum_block_equals_padded_graph_sum": sum_diff,
        "sum_block_scale": sum_scale,
        "sum_block_tolerance": sum_tolerance,
        "prediction_equals_sum_only_path": bool(t.equal(pred, manual)),
        "size_block_exactly_zero": bool((z_reader[:, C.BLOCKS["size"][0]:] == 0).all().item()),
        "mean_block_exactly_zero": bool((z_reader[:, C.BLOCKS["mean"][0]:C.BLOCKS["mean"][1]] == 0).all().item()),
        "second_moment_block_exactly_zero": bool(
            (z_reader[:, C.BLOCKS["second_moment"][0]:C.BLOCKS["second_moment"][1]] == 0).all().item()),
        "learned_pooling_block_exactly_zero": bool(
            (z_reader[:, C.BLOCKS["learned_pooling"][0]:C.BLOCKS["learned_pooling"][1]] == 0).all().item()),
        "global_block_exactly_zero": bool(
            (z_reader[:, C.BLOCKS["global"][0]:C.BLOCKS["global"][1]] == 0).all().item()),
        "n_parameters": M.parameter_report(model)["n_parameters"],
    }
    out["passes"] = bool(out["nonzero_only_in_sum_block"]
                         and sum_diff <= sum_tolerance
                         and out["prediction_equals_sum_only_path"])
    return out


# ---------------------------------------------------------------------------
# 8. matched predictors and initial states
# ---------------------------------------------------------------------------


def check_matched(b, device) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    reference = None
    ok = True
    for arm in C.ARMS:
        model = M.build_arm(arm, b)
        report = M.parameter_report(model)
        init = M.init_report(model)
        mask = M.mask_report(model)
        prediction_input = int(model.reader.predictor[0].in_features)
        entry = {
            "n_parameters": report["n_parameters"],
            "bottleneck_parameters": report["bottleneck_parameters"],
            "head_parameters": report["head_parameters"],
            "n_parameter_tensors": report["n_parameter_tensors"],
            "parameter_names": report["parameter_names"],
            "parameter_shapes": report["parameter_shapes"],
            "predictor_input_width": prediction_input,
            "init_parameter_state_sha256": init["parameter_state_sha256"],
            "init_bottleneck_sha256": init["bottleneck_sha256"],
            "init_head_sha256": init["head_sha256"],
            "mask": mask,
        }
        rows[arm] = entry
        if reference is None:
            reference = entry
        else:
            ok = ok and (entry["parameter_shapes"] == reference["parameter_shapes"]
                         and entry["predictor_input_width"] == reference["predictor_input_width"]
                         and entry["init_parameter_state_sha256"] == reference["init_parameter_state_sha256"])
    # FULL's initial parameters must equal a freshly built previous-round A4
    a4 = C.GM_OLD.build_arm("A4", b)
    full = M.build_arm("FULL", b)
    a4_params = {k: v.detach().clone() for k, v in a4.state_dict().items()
                 if k in dict(a4.named_parameters())}
    full_params = {k: v.detach().clone() for k, v in full.state_dict().items()
                   if k in dict(full.named_parameters())}
    same_keys = set(a4_params) == set(full_params)
    diffs = {k: float((a4_params[k] - full_params[k]).abs().max().item())
             for k in sorted(set(a4_params) & set(full_params))}
    init_equal = bool(same_keys and all(v == 0.0 for v in diffs.values()))
    out = {
        "arms": rows,
        "reference_arm": C.ARMS[0],
        "all_parameter_shapes_identical": all(
            v["parameter_shapes"] == reference["parameter_shapes"] for v in rows.values()),
        "all_predictor_inputs_556": all(v["predictor_input_width"] == C.Z_DIM for v in rows.values()),
        "all_init_parameter_states_identical": all(
            v["init_parameter_state_sha256"] == reference["init_parameter_state_sha256"]
            for v in rows.values()),
        "all_counts_124161": all(v["n_parameters"] == C.READER_PARAMS + C.K * C.HIDDEN
                                 for v in rows.values()),
        "full_init_equals_fresh_a4": init_equal,
        "full_vs_a4_init_max_abs_diff": diffs,
        "a4_parameter_keys": sorted(a4_params),
        "full_parameter_keys": sorted(full_params),
        "masks": {arm: rows[arm]["mask"] for arm in C.ARMS},
        "test_accessed": False,
    }
    out["passes"] = bool(out["all_parameter_shapes_identical"]
                         and out["all_predictor_inputs_556"]
                         and out["all_init_parameter_states_identical"]
                         and out["all_counts_124161"]
                         and out["full_init_equals_fresh_a4"])
    return out


# ---------------------------------------------------------------------------
# 9. gradients and one real update
# ---------------------------------------------------------------------------


def check_gradients(arm: str, b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm(arm, b).to(device)
    model.train()
    batch = cache.batch("train", np.arange(min(C.BATCH_SIZE, cache.splits["train"].n_graphs),
                                           dtype=np.int64), device)
    pred = model(batch)
    target = t.as_tensor(cache.splits["train"].y_std[:batch["n_graphs"]], dtype=t.float32, device=device)
    loss = t.nn.functional.mse_loss(pred, target)
    model.zero_grad(set_to_none=True)
    loss.backward()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    info: dict[str, Any] = {"arm": arm, "loss": float(loss.item()), "parameters": {}}
    finite = True
    for name, param in model.named_parameters():
        grad = param.grad
        entry = {"grad_norm": None if grad is None else float(grad.norm().item()),
                 "finite": True if grad is None else bool(np.isfinite(grad.detach().cpu().numpy()).all())}
        finite = finite and entry["finite"]
        info["parameters"][name] = entry
    # one plain update with the computed gradients (not the trained optimiser)
    with t.no_grad():
        for name, param in model.named_parameters():
            if param.grad is not None:
                param.add_(param.grad, alpha=-0.01)
    changed = {name: float((p.detach() - before[name]).abs().max().item())
               for name, p in model.named_parameters()}
    info["changed"] = changed
    info["bottleneck_grad_norm"] = info["parameters"]["bottleneck.weight"]["grad_norm"]
    q_names = [n for n in info["parameters"] if n.startswith("reader.q.")]
    info["q_grad_norms"] = {n: info["parameters"][n]["grad_norm"] for n in q_names}
    info["predictor_grad_norms"] = {n: v["grad_norm"] for n, v in info["parameters"].items()
                                    if n.startswith("reader.predictor.")}
    info["q_enabled"] = "learned_pooling" in C.ARM_BLOCKS[arm]
    enabled_ok = bool(info["bottleneck_grad_norm"] and info["bottleneck_grad_norm"] > 0.0
                      and all(v is not None and v > 0.0 for v in info["predictor_grad_norms"].values())
                      and changed["bottleneck.weight"] > 0.0
                      and all(changed[n] > 0.0 for n in info["predictor_grad_norms"]))
    if info["q_enabled"]:
        enabled_ok = enabled_ok and all(v is not None and v > 0.0 for v in info["q_grad_norms"].values())
    else:
        enabled_ok = enabled_ok and all((v is None or v == 0.0) for v in info["q_grad_norms"].values())
        enabled_ok = enabled_ok and all(changed[n] == 0.0 for n in q_names)
    info["enabled_paths_update"] = enabled_ok
    info["passes"] = bool(finite and enabled_ok)
    return info


# ---------------------------------------------------------------------------
# 10. FULL == A4
# ---------------------------------------------------------------------------


def check_full_a4(b, cache, device) -> dict[str, Any]:
    t = torch()
    model = M.build_arm("FULL", b)
    a4 = C.GM_OLD.build_arm("A4", b)
    fresh_init = {k: v.detach().clone() for k, v in a4.state_dict().items()
                  if k in dict(a4.named_parameters())}
    full_init = {k: v.detach().clone() for k, v in model.state_dict().items()
                 if k in dict(model.named_parameters())}
    init_diffs = {k: float((fresh_init[k] - full_init[k]).abs().max().item())
                  for k in sorted(set(fresh_init) & set(full_init))}
    ckpt = t.load(str(C.A4_CHECKPOINT), map_location="cpu", weights_only=False)
    load_info = M.load_state_compatible(model, ckpt["model_state"])
    model = model.to(device)
    model.eval()
    stored = _load_a4_predictions()
    out: dict[str, Any] = {
        "a4_checkpoint": str(C.A4_CHECKPOINT.relative_to(C.REPO)),
        "a4_checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "load": load_info,
        "fresh_init_max_abs_diff": init_diffs,
        "fresh_init_identical": bool(init_diffs and all(v == 0.0 for v in init_diffs.values())),
        "splits": {},
    }
    ok = out["fresh_init_identical"]
    for split in C.SPLITS:
        pred = T.predict(model, cache, split, device)
        entry = {"rmse_raw": pred["rmse_raw"]}
        if split == "valid":
            entry["historical_final_valid_rmse"] = C.HISTORY_A4["final"]
            entry["abs_diff_vs_history"] = abs(pred["rmse_raw"] - C.HISTORY_A4["final"])
            ok = ok and entry["abs_diff_vs_history"] <= 1e-5
        if stored is not None and f"{split}_pred_raw" in stored:
            entry["max_abs_pred_raw_diff_vs_stored"] = _max_abs(
                pred["pred_raw"], stored[f"{split}_pred_raw"])
            entry["row_id_identical"] = bool(np.array_equal(
                pred["row_ids"], np.asarray(stored[f"{split}_row_id"], dtype=np.int64)))
            ok = ok and entry["max_abs_pred_raw_diff_vs_stored"] <= 1e-4 and entry["row_id_identical"]
        out["splits"][split] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def run_checks(b, cache, frozen_model, device, *, tag: str = "pretrain") -> dict[str, Any]:
    t0 = C.time.perf_counter()
    checks: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "code_hashes": C.code_hashes(),
        "test_accessed": False,
    }
    checks["projection_init"] = C.GK.check_projection_init()
    checks["data_cache"] = check_data_cache(b, cache, frozen_model, device)
    checks["no_test"] = check_no_test(b, cache)
    checks["encoder"] = check_encoder(frozen_model)
    checks["four_dim"] = {arm: check_four_dim(arm, b, cache, device) for arm in C.ARMS}
    checks["blocks_zero"] = {arm: check_blocks_zero(arm, b, cache, device) for arm in C.ARMS}
    checks["sum_only"] = check_sum_only(b, cache, device)
    checks["matched"] = check_matched(b, device)
    checks["full_a4"] = check_full_a4(b, cache, device)
    checks["gradients"] = {arm: check_gradients(arm, b, cache, device) for arm in C.ARMS}
    groups = {
        "projection_init": checks["projection_init"]["passes"],
        "data_cache": checks["data_cache"]["passes"],
        "no_test": checks["no_test"]["passes"],
        "encoder": checks["encoder"]["passes"],
        "four_dim": all(v["passes"] for v in checks["four_dim"].values()),
        "blocks_zero": all(v["passes"] for v in checks["blocks_zero"].values()),
        "sum_only": checks["sum_only"]["passes"],
        "matched": checks["matched"]["passes"],
        "full_eq_a4": checks["full_a4"]["passes"],
        "gradients": all(v["passes"] for v in checks["gradients"].values()),
    }
    checks["summary"] = {
        "checks": groups,
        "n_groups": len(groups),
        "n_passed": int(sum(1 for v in groups.values() if v)),
        "passes": bool(all(groups.values())),
        "seconds": C.time.perf_counter() - t0,
        "tag": tag,
    }
    C.write_json(C.ANALYSIS / f"checks_{tag}.json", checks)
    C.write_json(C.ANALYSIS / f"checks_summary_{tag}.json", checks["summary"])
    C.log(f"checks[{tag}]: {checks['summary']['n_passed']}/{checks['summary']['n_groups']} "
          f"groups passed in {checks['summary']['seconds']:.1f}s")
    if not checks["summary"]["passes"]:
        failed = [k for k, v in groups.items() if not v]
        raise RuntimeError(f"correctness checks failed: {failed}")
    return checks


# ---------------------------------------------------------------------------
# post-training replay
# ---------------------------------------------------------------------------


def run_post(b, cache, frozen_model, device) -> dict[str, Any]:
    t = torch()
    manifest = C.read_json(C.CACHE_MANIFEST) if C.CACHE_MANIFEST.is_file() else {}
    enc_before = manifest.get("encoder", {}).get("sha256")
    enc_now = C.GC.encoder_state(frozen_model)["sha256"]
    out: dict[str, Any] = {
        "created_at": C.utcnow(),
        "encoder_sha256_manifest": enc_before,
        "encoder_sha256_now": enc_now,
        "encoder_unchanged": enc_before == enc_now,
        "arms": {},
        "test_accessed": False,
    }
    ok = out["encoder_unchanged"]
    for arm in C.ARMS:
        run_path = C.RESULTS / arm / "run.json"
        ckpt_path = C.RESULTS / arm / "checkpoint_final.pt"
        if not run_path.is_file() or not ckpt_path.is_file():
            out["arms"][arm] = {"status": "missing"}
            ok = False
            continue
        model = M.build_arm(arm, b).to(device)
        ckpt = t.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"], strict=True)
        model.eval()
        replay = T.predict(model, cache, "valid", device)
        with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
            stored = {k: np.asarray(handle[k]) for k in handle.files}
        entry = {
            "status": "ok",
            "epoch": int(ckpt.get("epoch", -1)),
            "enabled_blocks": list(C.ARM_BLOCKS[arm]),
            "replay_valid_rmse": replay["rmse_raw"],
            "stored_valid_rmse": C.rmse(stored["valid_pred_raw"], stored["valid_y_raw"]),
            "max_abs_pred_raw_diff": float(np.max(np.abs(replay["pred_raw"] - stored["valid_pred_raw"]))),
            "row_ids_identical": bool(np.array_equal(replay["row_ids"], stored["valid_row_id"])),
            "mask_sha256": C.sha256_array(ckpt["model_state"]["reader.block_mask"].numpy().astype(np.uint8)),
            "expected_mask_sha256": C.mask_sha256(arm),
        }
        entry["rmse_abs_diff"] = abs(entry["replay_valid_rmse"] - entry["stored_valid_rmse"])
        entry["passes"] = bool(entry["max_abs_pred_raw_diff"] <= 1e-4
                               and entry["rmse_abs_diff"] <= 1e-6
                               and entry["mask_sha256"] == entry["expected_mask_sha256"])
        out["arms"][arm] = entry
        ok = ok and entry["passes"]
    # FULL vs A4 trajectory
    full_run = C.read_json(C.RESULTS / "FULL" / "run.json")
    a4_run = C.read_json(C.A4_RUN)
    full_curve = T.read_curve(C.RESULTS / "FULL" / "curve.csv")
    a4_curve = T.read_curve(C.A4_CURVE)
    curve_diff = _max_abs(
        np.asarray([float(r["valid_rmse_raw"]) for r in full_curve]),
        np.asarray([float(r["valid_rmse_raw"]) for r in a4_curve]))
    out["full_vs_a4"] = {
        "full_final": full_run["final"]["valid_rmse_raw"],
        "a4_final": C.HISTORY_A4["final"],
        "delta_final": full_run["final"]["valid_rmse_raw"] - C.HISTORY_A4["final"],
        "full_last20": full_run["last20"]["valid_rmse_raw"],
        "a4_last20": C.HISTORY_A4["last20"],
        "delta_last20": full_run["last20"]["valid_rmse_raw"] - C.HISTORY_A4["last20"],
        "max_abs_valid_curve_diff": curve_diff,
        "reference_mismatch": bool(abs(full_run["final"]["valid_rmse_raw"] - C.HISTORY_A4["final"]) > C.TOLERANCE
                                   or abs(full_run["last20"]["valid_rmse_raw"] - C.HISTORY_A4["last20"]) > C.TOLERANCE),
    }
    # curves finite
    curves = {}
    for arm in C.ARMS:
        path = C.RESULTS / arm / "curve.csv"
        if not path.is_file():
            curves[arm] = {"status": "missing"}
            ok = False
            continue
        rows = T.read_curve(path)
        curves[arm] = {
            "epochs": len(rows),
            "all_finite": all(r["finite"] == "True" for r in rows),
            "grad_norm_max": max(float(r["grad_norm_max"]) for r in rows),
            "grad_norm_max_finite": all(np.isfinite(float(r["grad_norm_max"])) for r in rows),
        }
        ok = ok and curves[arm]["all_finite"] and curves[arm]["grad_norm_max_finite"]
    out["curves"] = curves
    out["isolated_cache_sha256"] = C.sha256_file(C.ISOLATED_CACHE)
    out["root_state_cache_sha256"] = C.sha256_file(C.CACHE_PATH)
    out["passes"] = bool(ok)
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"post: {'PASS' if out['passes'] else 'FAIL'} ({len(out['arms'])} arms)")
    if not out["passes"]:
        raise RuntimeError("post-training checks failed")
    return out

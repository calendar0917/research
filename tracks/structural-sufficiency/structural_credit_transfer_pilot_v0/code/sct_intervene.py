"""Formal intervention: donor-only step calibration, then the frozen arms.

Every arm starts from the *same* base checkpoint (``best_M.pt``), sees the same
donors in the same order, uses the same raw-y L1 over the whole ``D``, and is
updated with a plain SGD step (no momentum, no weight decay, no adaptation):

    norm-matched  (FULL / TARGET / NULL0 / NULL1):  theta <- theta - delta * g/||g||
    same-eta      (RAW_FULL / RAW_TARGET):          theta <- theta - eta * g
    localisation  (HEAD_ONLY / JOINT):              own delta, own parameter space

``delta`` is calibrated once, donor-only, on the FULL encoder direction
(PROTOCOL §8.1) and then locked; ``eta = delta / ||g_FULL(theta_base)||``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import sct_common as S
import sct_engine as E
import sct_model as SM
from sct_labels import LabelGate

# ---- frozen before the first formal run (PROTOCOL §8.1) --------------------
DELTA_GRID = [0.00025, 0.0005, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032, 0.064]
DELTA_GRID_REFINE = [0.00035355339059327373, 0.0007071067811865476,
                     0.001414213562373095, 0.0028284271247461903,
                     0.005656854249492381, 0.011313708498984761,
                     0.022627416997969522, 0.045254833995939045]
DISPLACEMENT_WINDOW = (0.005, 0.020)
DISPLACEMENT_TARGET = 0.010
N_UPDATES = 10
RECORD_STEPS = (0, 1, 5, 10)
GROUPS = {
    "D": "d_plus", "M": "monitor", "Q_target": "q_target", "Q_background": "q_background",
}
NEAR_ZERO_GRAD = 1e-8          # below this a norm-matched step is refused, not amplified
MAIN_ARMS = ("FULL", "TARGET", "NULL0", "NULL1")
RAW_ARMS = ("RAW_FULL", "RAW_TARGET")
LOCALISATION_ARMS = ("HEAD_ONLY", "JOINT")
ARM_MASK = {"FULL": "FULL", "TARGET": "TARGET", "NULL0": "NULL0", "NULL1": "NULL1",
            "RAW_FULL": "FULL", "RAW_TARGET": "TARGET", "HEAD_ONLY": "FULL", "JOINT": "FULL"}
UPDATED = {"FULL": "encoder", "TARGET": "encoder", "NULL0": "encoder", "NULL1": "encoder",
           "RAW_FULL": "encoder", "RAW_TARGET": "encoder",
           "HEAD_ONLY": "reader", "JOINT": "all"}


def _state_hash_cpu(model) -> str:
    return S.sha256_array(np.concatenate([p.detach().cpu().numpy().ravel() for p in model.parameters()]))


def _group_hash(model, names) -> str:
    return S.sha256_array(np.concatenate([model.get_parameter(n).detach().cpu().numpy().ravel()
                                          for n in names]))


def _names_for(model, space: str) -> list[str]:
    part = SM.param_partition(model)
    if space == "encoder":
        return part["encoder"]
    if space == "reader":
        return part["reader"]
    if space == "all":
        return part["encoder"] + part["reader"]
    raise ValueError(space)


def load_base(device: str, run_dir: str | None = None):
    out = S.RUNS / (run_dir or "base_LCRCA_s0")
    ck = torch.load(out / "best_M.pt", map_location="cpu", weights_only=False)
    model, _info = SM.build_carrier(int(ck["seed"]), S.load_norm(), device)
    model.load_state_dict({k: v.to(device) for k, v in ck["state_dict"].items()})
    model.train()
    return model, ck, out


def _predict_groups(model, cache, maskbook, support, space_arm, device) -> dict:
    out = {}
    for gname, key in GROUPS.items():
        rows = np.sort(np.asarray(support[key], dtype=np.int64))
        out[gname] = E.predict_rows(model, cache, rows, maskbook=None, arm=None, device=device)
    return out


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------

def calibrate(*, device: str = "cuda:0", run_dir: str | None = None) -> dict:
    ctx = _load_context(device, run_dir)
    model, cache, maskbook, y_D, rows_D, support = (ctx["model"], ctx["cache"], ctx["maskbook"],
                                                    ctx["y_D"], ctx["rows_D"], ctx["support"])
    parts = SM.param_partition(model)
    enc = parts["encoder"]
    rd = parts["reader"]

    base_pred_D = E.predict_rows(model, cache, rows_D, maskbook=None, arm=None, device=device)
    base_mae_D = E.mae(base_pred_D, y_D)

    out: dict = {
        "grid": DELTA_GRID, "grid_refine": DELTA_GRID_REFINE,
        "displacement_window": list(DISPLACEMENT_WINDOW),
        "displacement_target": DISPLACEMENT_TARGET,
        "n_updates": N_UPDATES, "record_steps": list(RECORD_STEPS),
        "donor_base_mae": float(base_mae_D),
        "n_donors": int(len(rows_D)),
        "spaces": {},
        "git_commit": S.git_commit(),
        "base_best_M_sha256": S.sha256_file(ctx["base_dir"] / "best_M.pt"),
        "started": S.now(),
    }

    # gradient norms at the base state, every mask
    grads = {}
    for arm in ("FULL", "TARGET", "NULL0", "NULL1"):
        g = E.donor_grad(model, cache, maskbook, rows_D, y_D, arm, names=enc, device=device)
        grads[arm] = g
        model.zero_grad(set_to_none=True)
    out["encoder_grad_norms"] = {a: float(v.norm()) for a, v in grads.items()}
    out["encoder_grad_cosines"] = {
        f"{a}_vs_{b}": E.cosine(grads[a], grads[b]) for a in MAIN_ARMS for b in MAIN_ARMS
    }
    g_comp = grads["FULL"] - grads["TARGET"]
    out["complement_gradient"] = {
        "norm_full_minus_target": float(g_comp.norm()),
        "check_FULL_equals_TARGET_plus_COMPLEMENT": float((grads["FULL"] - (grads["TARGET"] + g_comp)).abs().max()),
        "cos_target_complement": E.cosine(grads["TARGET"], g_comp),
        "norm_ratio_target_over_full": float(grads["TARGET"].norm() / max(grads["FULL"].norm(), 1e-30)),
    }

    # finite-difference response of the two RAW directions at the common state.
    # The *true* directional derivative of the donor loss along u_arm is
    # -<g_full, u_arm>; -||g_arm|| is only what the masked gradient would imply
    # if the mask saw the whole function.  Both are recorded.
    fd = {}
    for raw, mask_arm in (("RAW_FULL", "FULL"), ("RAW_TARGET", "TARGET")):
        g = grads[mask_arm]
        n = float(g.norm())
        u = g / n
        u_ref = SM.snapshot(model, enc)
        h = 1e-5
        f0 = E.loss_only(model, cache, maskbook, rows_D, y_D, mask_arm, device=device)
        with torch.no_grad():
            SM.apply_unit_update(model, enc, u, delta=float(h))
        f1 = E.loss_only(model, cache, maskbook, rows_D, y_D, mask_arm, device=device)
        SM.set_from(model, enc, u_ref)
        true_deriv = -float(torch.dot(grads["FULL"], u))
        fd[raw] = {
            "loss_at_base": float(f0), "loss_after_h": float(f1),
            "finite_difference_slope": float((f1 - f0) / h),
            "true_directional_derivative": true_deriv,
            "masked_gradient_implied_derivative": float(-n),
            "relative_error_vs_true": float(abs((f1 - f0) / h - true_deriv) / max(abs(true_deriv), 1e-30)),
            "cos_full_vs_masked_gradient": float(torch.dot(grads["FULL"], g) / max(n * float(grads["FULL"].norm()), 1e-30)),
        }
    out["first_step_finite_difference"] = fd

    # delta selection per parameter space
    for space in ("encoder", "reader", "all"):
        names = _names_for(model, space)
        g_space = E.donor_grad(model, cache, maskbook, rows_D, y_D, "FULL", names=names, device=device)
        model.zero_grad(set_to_none=True)
        out["spaces"][space] = _scan_delta(model, cache, maskbook, rows_D, y_D, base_pred_D, base_mae_D,
                                           names, g_space, device=device,
                                           label=f"FULL gradient in {space} space")
    enc_ok = out["spaces"]["encoder"]["status"] == "ok"
    out["eta_same_gradient_coefficient"] = (
        float(out["spaces"]["encoder"]["delta"] / max(float(grads["FULL"].norm()), 1e-30))
        if enc_ok else None)
    out["finished"] = S.now()
    out["verdict"] = "CALIBRATED" if enc_ok else "STEP_CALIBRATION_FAILED"
    S.write_json(S.ANALYSIS / "step_calibration.json", out)
    return out


def _scan_delta(model, cache, maskbook, rows_D, y_D, base_pred, base_mae, names, g, *, device, label,
                grid=None):
    n = float(g.norm())
    ref = {k: v.clone() for k, v in SM.snapshot(model, names).items()}
    if n < NEAR_ZERO_GRAD:
        return {"status": "near_zero_gradient", "grad_norm": n, "label": label}
    u = (g / n).detach()
    trials = []

    def _try(delta):
        SM.set_from(model, names, ref)
        with torch.no_grad():
            SM.apply_unit_update(model, names, u, delta=float(delta))
        pred = E.predict_rows(model, cache, rows_D, maskbook=None, arm=None, device=device)
        m = E.mae(pred, y_D)
        disp = float(np.mean(np.abs(pred - base_pred)))
        SM.set_from(model, names, ref)
        return {"delta": float(delta), "donor_mae": float(m), "mae_change": float(m - base_mae),
                "displacement": disp,
                "ok": bool(m <= base_mae + 1e-9 and
                           DISPLACEMENT_WINDOW[0] <= disp <= DISPLACEMENT_WINDOW[1])}

    for d in (grid or DELTA_GRID):
        trials.append(_try(d))
    chosen = _pick(trials)
    used_refine = False
    if chosen is None:
        refine = DELTA_GRID_REFINE if grid is None else _midpoints(grid)
        trials.extend([_try(d) for d in refine])
        chosen = _pick(trials)
        used_refine = chosen is not None
    model.zero_grad(set_to_none=True)
    if chosen is None:
        return {"status": "failed", "grad_norm": n, "trials": trials, "label": label,
                "used_refinement": used_refine}
    return {"status": "ok", "delta": float(chosen["delta"]), "grad_norm": n, "trials": trials,
            "label": label, "used_refinement": used_refine,
            "chosen_mae_change": chosen["mae_change"], "chosen_displacement": chosen["displacement"]}


def _pick(trials):
    ok = [t for t in trials if t["ok"]]
    if not ok:
        return None
    return min(ok, key=lambda t: (abs(t["delta"] - DISPLACEMENT_TARGET), t["delta"]))


def _midpoints(grid):
    return [float(np.sqrt(a * b)) for a, b in zip(grid[:-1], grid[1:])]


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------

def run_arms(*, device: str = "cuda:0", run_dir: str | None = None, arms=None) -> dict:
    ctx = _load_context(device, run_dir)
    model, cache, maskbook, y_D, rows_D, support = (ctx["model"], ctx["cache"], ctx["maskbook"],
                                                    ctx["y_D"], ctx["rows_D"], ctx["support"])
    cal = S.read_json(S.ANALYSIS / "step_calibration.json")
    if cal.get("verdict") != "CALIBRATED":
        raise RuntimeError("calibration is not CALIBRATED; refusing to run the arms")
    delta = {
        "encoder": float(cal["spaces"]["encoder"]["delta"]),
        "reader": float(cal["spaces"]["reader"]["delta"]) if cal["spaces"]["reader"]["status"] == "ok" else None,
        "all": float(cal["spaces"]["all"]["delta"]) if cal["spaces"]["all"]["status"] == "ok" else None,
    }
    eta = float(cal["eta_same_gradient_coefficient"])
    arms = list(arms or (MAIN_ARMS + RAW_ARMS + LOCALISATION_ARMS))
    parts = SM.param_partition(model)
    base_state = SM.snapshot(model)
    base_hash = _state_hash_cpu(model)
    reader_hash0 = _group_hash(model, parts["reader"])
    enc_hash0 = _group_hash(model, parts["encoder"])
    g_full_base_enc = E.donor_grad(model, cache, maskbook, rows_D, y_D, "FULL", names=parts["encoder"],
                                   device=device).detach().clone()
    model.zero_grad(set_to_none=True)
    base_pred = E.predict_rows(model, cache, rows_D, maskbook=None, arm=None, device=device)
    base_mae_D = E.mae(base_pred, y_D)
    rows_by_group = {g: np.sort(np.asarray(support[k], dtype=np.int64)) for g, k in GROUPS.items()}
    store = S.ensure_dir(S.RUNS / "intervention")
    pred_archive: dict[str, np.ndarray] = {}
    stats: dict = {"arms": {}, "calibration": {"delta": delta, "eta": eta},
                   "base_state_sha256": base_hash, "reader_state_sha256": reader_hash0,
                   "encoder_state_sha256": enc_hash0,
                   "base_donor_mae": float(base_mae_D), "n_donors": int(len(rows_D)),
                   "n_updates": N_UPDATES, "record_steps": list(RECORD_STEPS),
                   "equal_norm_does_not_mean_equal_prediction_change": True,
                   "git_commit": S.git_commit(), "started": S.now()}

    # the exact row sets behind every recorded group (frozen with the archive)
    for g, rows in rows_by_group.items():
        pred_archive[f"rows|{g}"] = rows.astype(np.int64)
    # step-0 predictions per arm (identical by G3, stored per arm for the record)
    for g, rows in rows_by_group.items():
        p = E.predict_rows(model, cache, rows, maskbook=None, arm=None, device=device)
        for arm in arms:
            pred_archive[f"{arm}|0|{g}"] = p.astype(np.float32)

    for arm in arms:
        space = UPDATED[arm]
        names = _names_for(model, space)
        mask_arm = ARM_MASK[arm]
        SM.set_from(model, list(base_state), base_state)
        model.zero_grad(set_to_none=True)
        if space == "encoder":
            d_use, mode = delta["encoder"], ("norm" if arm in MAIN_ARMS else "eta")
        else:
            d_use = delta[space]
            if d_use is None:
                stats["arms"][arm] = {"status": "skipped_no_delta"}
                continue
            mode = "norm"
        prev_pred_D = E.predict_rows(model, cache, rows_D, maskbook=None, arm=None, device=device)
        prev_mae = E.mae(prev_pred_D, y_D)
        step_log = []
        path_len = 0.0
        t0 = time.perf_counter()
        for step in range(1, N_UPDATES + 1):
            g = E.donor_grad(model, cache, maskbook, rows_D, y_D, mask_arm, names=names, device=device)
            model.zero_grad(set_to_none=True)
            gn = float(g.norm())
            cos_full = (float(np.clip(E.cosine(g, g_full_base_enc), -1.0, 1.0))
                        if (step == 1 and space == "encoder") else None)
            if not np.isfinite(gn):
                raise RuntimeError(f"{arm}: non-finite gradient at step {step}")
            if mode == "norm":
                if gn < NEAR_ZERO_GRAD:
                    step_log.append({"step": step, "status": "near_zero_gradient", "grad_norm": gn})
                    stats["arms"][arm] = {"status": "near_zero_gradient", "steps": step_log}
                    break
                direction = (g / gn).detach()
                scale = float(d_use / gn)
                with torch.no_grad():
                    moved = SM.apply_unit_update(model, names, direction, delta=float(d_use))
            else:
                with torch.no_grad():
                    moved = SM.apply_unit_update(model, names, g.detach(), delta=float(eta))
                scale = float(eta)
            path_len += moved
            pred_D = E.predict_rows(model, cache, rows_D, maskbook=None, arm=None, device=device)
            mae_D = E.mae(pred_D, y_D)
            disp = float(np.mean(np.abs(pred_D - prev_pred_D)))
            rec = {
                "step": step, "raw_grad_norm": gn, "scale_factor": scale,
                "update_norm": float(moved), "donor_mae": float(mae_D),
                "donor_mae_change": float(mae_D - prev_mae),
                "donor_displacement": disp,
                "cumulative_path_length": float(path_len),
                "grad_cosine_with_FULL_at_base": cos_full,
                "finite": bool(np.isfinite(mae_D) and np.isfinite(gn)),
            }
            step_log.append(rec)
            prev_pred_D, prev_mae = pred_D, mae_D
            if step in RECORD_STEPS:
                torch.save({"state_dict": SM.full_state(model), "arm": arm, "step": step,
                            "updated_space": space, "mask": mask_arm},
                           store / f"{arm}_step{step}.pt")
                for gname, rows in rows_by_group.items():
                    pred_archive[f"{arm}|{step}|{gname}"] = E.predict_rows(
                        model, cache, rows, maskbook=None, arm=None, device=device).astype(np.float32)
        wall = time.perf_counter() - t0
        reader_hash_end = _group_hash(model, parts["reader"])
        enc_hash_end = _group_hash(model, parts["encoder"])
        moved_total = float(np.sqrt(sum(float((SM.snapshot(model, [n])[n] - base_state[n]).pow(2).sum())
                                        for n in names)))
        stats["arms"][arm] = {
            "status": "ok", "mode": mode, "mask": mask_arm, "updated_space": space,
            "delta_or_eta": (float(d_use) if mode == "norm" else float(eta)),
            "n_parameter_tensors": len(names), "n_parameters": int(sum(model.get_parameter(n).numel() for n in names)),
            "steps": step_log,
            "reader_hash_start": reader_hash0, "reader_hash_end": reader_hash_end,
            "reader_frozen": bool(reader_hash_end == reader_hash0),
            "encoder_hash_start": enc_hash0, "encoder_hash_end": enc_hash_end,
            "encoder_changed": bool(enc_hash_end != enc_hash0),
            "total_parameter_move": moved_total,
            "cumulative_path_length": float(path_len),
            "wall_seconds": float(wall),
            "max_relative_update_norm_error": float(max(
                [abs(s["update_norm"] - float(d_use)) / max(float(d_use), 1e-12)
                 for s in step_log if s.get("update_norm") is not None] or [float("nan")])),
            "all_update_norms_equal_delta": bool(mode == "norm" and all(
                abs(s["update_norm"] - float(d_use)) <= 1e-4 * max(float(d_use), 1e-12)
                for s in step_log if s.get("update_norm") is not None)),
            "encoder_frozen_by_design": bool(space == "reader"),
            "encoder_is_bitwise_unchanged": bool(enc_hash_end == enc_hash0),
            "final_donor_mae": float(prev_mae),
            "donor_mae_change_total": float(prev_mae - base_mae_D),
        }
    SM.set_from(model, list(base_state), base_state)

    # ---- freeze the prediction archive -----------------------------------
    S.ensure_dir(S.PREDICTIONS)
    arch_path = S.PREDICTIONS / "all_arms_predictions.npz"
    np.savez_compressed(arch_path, **pred_archive)
    arch_sha = S.sha256_file(arch_path)
    ck_hashes = {}
    for arm in arms:
        for step in RECORD_STEPS:
            p = store / f"{arm}_step{step}.pt"
            if p.exists():
                ck_hashes[f"{arm}|{step}"] = S.sha256_file(p)
    lock = {
        "lock_complete": True,
        "prediction_archive": S.track_rel(arch_path),
        "prediction_archive_sha256": arch_sha,
        "checkpoint_sha256": ck_hashes,
        "groups": {g: {"n": int(len(r)), "rows_sha256": S.sha256_array(r)} for g, r in rows_by_group.items()},
        "arms": list(arms),
        "steps": list(RECORD_STEPS),
        "query_labels_read_before_lock": False,
        "base_state_sha256": base_hash,
        "git_commit": S.git_commit(),
        "environment": S.environment(),
        "locked_at": S.now(),
        "note": ("all arm predictions and checkpoints are written and hashed here; "
                 "query labels are read only by sct_eval.py after this file exists"),
    }
    S.write_json(S.ANALYSIS / "prediction_lock.json", lock)
    stats["prediction_lock"] = {"archive_sha256": arch_sha, "n_checkpoints": len(ck_hashes)}
    stats["finished"] = S.now()
    stats["verdict"] = "ARMS_COMPLETE"
    S.write_json(S.ANALYSIS / "intervention_stats.json", stats)
    return stats


def _load_context(device: str, run_dir: str | None):
    cache = S.load_lcrc_train()
    support = S.load_support()
    plan = dict(np.load(S.CACHE / "plan.npz"))
    maskbook = SM.MaskBook(plan, np.asarray(cache["atom_ptr"], dtype=np.int64))
    gate = LabelGate(cache, support, log_path=S.ANALYSIS / "intervention_label_access.jsonl")
    rows_D = maskbook.D
    y_D = gate.get("D", rows_D, "donor_intervention")
    model, ck, base_dir = load_base(device, run_dir)
    return {"model": model, "cache": cache, "maskbook": maskbook, "y_D": y_D, "rows_D": rows_D,
            "support": support, "ck": ck, "base_dir": base_dir}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["calibrate", "run", "all"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--run-dir", default=None)
    a = ap.parse_args()
    S.ensure_dir(S.ANALYSIS)
    if a.stage in ("calibrate", "all"):
        cal = calibrate(device=a.device, run_dir=a.run_dir)
        S.log(f"[cal] {cal['verdict']} delta_enc={cal['spaces']['encoder'].get('delta')} "
              f"eta={cal['eta_same_gradient_coefficient']:.4g}")
        if cal["verdict"] != "CALIBRATED":
            return 6
    if a.stage in ("run", "all"):
        st = run_arms(device=a.device, run_dir=a.run_dir)
        S.log(f"[arms] {[k for k in st['arms']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

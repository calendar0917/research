"""Phase 0b — COUNT input-standardisation isolation audit.

Compares the two legacy-recipe arms that differ only in the extra full-column
z-score applied on top of the identical frozen NORM design, and records the
input-scale diagnostics that explain (or fail to explain) the historical gap.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C
import spba_train as T


def column_scale_audit() -> dict[str, Any]:
    X, meta = C.count_design_norm()
    fit = C.rows()["fit"]
    Xf = X[fit]
    sd = Xf.std(axis=0)
    nz = np.asarray((Xf > 0).sum(axis=0)).ravel()
    size = X[:, :2]
    struct = X[:, 2:]
    sds = sd[2:]                      # structure columns only
    present = sds > 1e-8
    amplitude = np.where(present, 1.0 / np.maximum(sds, 1e-12), np.inf)
    return {
        "n_columns": int(X.shape[1]),
        "n_structure_columns": int(struct.shape[1]),
        "structure_std_quantiles": {q: float(np.quantile(sds[present], float(q)))
                                    for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)},
        "n_constant_on_fit": int((~present).sum()),
        "n_columns_with_molecule_support_le_5": int((nz[2:] <= 5).sum()),
        "amplification_factor_median": float(np.median(amplitude[present])),
        "amplification_factor_q90": float(np.quantile(amplitude[present], 0.9)),
        "amplification_factor_max": float(amplitude[present].max()),
        "amplification_for_support_le_5": float(np.median(
            amplitude[present & (nz[2:] <= 5)])) if (present & (nz[2:] <= 5)).any() else None,
        "pre_zscore_input_l2_norm_mean": float(np.linalg.norm(struct, axis=1).mean()),
        "pre_zscore_input_l2_norm_max": float(np.linalg.norm(struct, axis=1).max()),
        "size_term_std": sd[:2].tolist(),
        "structure_share_of_input_energy": float(
            np.sum(struct ** 2) / np.sum(X ** 2)),
    }


def arm_probe(zscore: bool) -> dict[str, Any]:
    """Input/output norms and the gradient norm at initialisation."""
    import torch
    import torch.nn.functional as Fn

    X, _ = C.count_design_norm()
    a = T.DenseArm(X, zscore=zscore)
    fit = C.rows()["fit"]
    mu, sd = C.target_scaler()
    y = C.labels()
    yz = (y - mu) / sd
    rng = np.random.default_rng(C.SEED + 101)
    order = rng.permutation(fit.size)[:128]
    rows = fit[order]
    out = {
        "zscore": bool(zscore),
        "input_norm_mean": float(np.linalg.norm(a.X, axis=1).mean()),
        "input_norm_max": float(np.linalg.norm(a.X, axis=1).max()),
        "input_abs_mean": float(np.abs(a.X).mean()),
        "input_abs_p99": float(np.quantile(np.abs(a.X), 0.99)),
        "n_constant_columns": int(a.meta.get("n_constant_columns", 0)),
    }
    a.to("cpu")
    a.opt = torch.optim.AdamW(a.model.parameters(), lr=1e-3, weight_decay=1e-4)
    a.model.train()
    opt = a.opt
    opt.zero_grad(set_to_none=True)
    idx = torch.from_numpy(rows)
    pred = a.model(a.Xt[idx])
    loss = Fn.mse_loss(pred, torch.from_numpy(yz[rows].astype(np.float32)))
    loss.backward()
    tot = 0.0
    per_layer = {}
    for name, p in a.model.named_parameters():
        if p.grad is not None:
            gn = float(p.grad.norm())
            per_layer[name] = gn
            tot += gn ** 2
    out["initial_grad_norm_total"] = float(np.sqrt(tot))
    out["initial_grad_norm_per_layer"] = per_layer
    out["initial_loss"] = float(loss.detach())
    return out


def curve_summary(arm: str) -> dict[str, Any]:
    p = C.RUNS / arm / "curve.csv"
    if not p.is_file():
        return {}
    import csv

    with p.open() as fh:
        rows = list(csv.DictReader(fh))
    gn = [float(r["grad_norm_mean"]) for r in rows]
    ep = [int(r["epoch"]) for r in rows]
    out = {
        "epochs_run": len(rows),
        "grad_norm_epoch1": gn[0],
        "grad_norm_median": float(np.median(gn)),
        "grad_norm_max": float(np.max(gn)),
        "grad_norm_last": gn[-1],
        "curve": [{k: r[k] for k in ("epoch", "fit_rmse", "check_rmse", "train_rmse",
                                     "valid_rmse", "grad_norm_mean", "lr")} for r in rows],
    }
    return out


def main() -> None:
    out: dict[str, Any] = {"column_scale": column_scale_audit()}
    for arm, z in (("COUNT-NORM-LEGACY", False), ("COUNT-Z-LEGACY", True)):
        rep = C.report_json(arm)
        rec = {"probe": arm_probe(z), "curve": curve_summary(arm)}
        if rep:
            rec["metrics_best"] = rep["metrics_best"]
            rec["metrics_final"] = rep["metrics_final"]
            rec["best_epoch"] = rep["best_epoch"]
            rec["seconds"] = rep["seconds"]
            rec["design_sha256"] = rep["info"].get("design_sha256")
        out[arm] = rec
    if C.report_json("COUNT-NORM-LEGACY") and C.report_json("COUNT-Z-LEGACY"):
        a = C.report_json("COUNT-NORM-LEGACY")["metrics_best"]
        b = C.report_json("COUNT-Z-LEGACY")["metrics_best"]
        out["contrast"] = {
            "check_rmse_norm": a["check"]["rmse"], "check_rmse_z": b["check"]["rmse"],
            "check_delta_z_minus_norm": b["check"]["rmse"] - a["check"]["rmse"],
            "valid_rmse_norm": a["valid"]["rmse"], "valid_rmse_z": b["valid"]["rmse"],
            "valid_delta_z_minus_norm": b["valid"]["rmse"] - a["valid"]["rmse"],
            "fit_rmse_norm": a["fit"]["rmse"], "fit_rmse_z": b["fit"]["rmse"],
        }
    hist = C.read_json(C.ANALYSIS / "historical_comparability.json")["table"]
    out["historical_references"] = {
        "TDSS MLP-CONT": {"check": hist["TDSS M-CONT"]["d_check_rmse"],
                          "valid": hist["TDSS M-CONT"]["valid_rmse"],
                          "fit_scope": "D_fit", "batch_order": "default_rng(0)",
                          "device": "cpu"},
        "SCGL COUNT-MLP seed0": {"check": hist["SCGL COUNT-MLP seed0"]["d_check_rmse"],
                                 "valid": hist["SCGL COUNT-MLP seed0"]["valid_rmse"],
                                 "fit_scope": "D_fit", "batch_order": "default_rng(0)",
                                 "device": "gpu"},
    }
    out["explained_share"] = None
    if "contrast" in out and C.report_json("SCGL COUNT-MLP seed0") is not None:
        gap_hist = (hist["SCGL COUNT-MLP seed0"]["d_check_rmse"]
                    - hist["TDSS M-CONT"]["d_check_rmse"])
        gap_new = out["contrast"]["check_delta_z_minus_norm"]
        out["explained_share"] = {
            "historical_gap_check": gap_hist,
            "reproduced_gap_check": gap_new,
            "fraction_of_historical_gap_reproduced": gap_new / gap_hist if gap_hist else None,
            "note": ("the two new arms control initialisation and batch order; any residual "
                     "difference to the historical pair is an uncontrolled implementation/"
                     "device/batch-order difference and is reported as such"),
        }
    out["remaining_uncontrolled"] = [
        "historical batch order (default_rng(0) vs the shared rng(seed+101) order here)",
        "historical device (TDSS on CPU-8-thread, SCGL on GPU)",
        "historical torch version / nondeterministic kernel selection",
        "no early stopping in either arm",
    ]
    C.write_json(C.ANALYSIS / "count_scaling_audit.json", out)
    print(json.dumps({k: out[k] for k in ("contrast", "explained_share") if k in out},
                     indent=1))


if __name__ == "__main__":
    main()

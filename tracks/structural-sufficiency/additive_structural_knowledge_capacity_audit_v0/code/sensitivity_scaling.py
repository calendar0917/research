"""Sensitivity — the two pre-existing SKC-v0 RMS readings of the same basis.

SKC-v0 documents ``support_rms`` (RMS over the non-zero training entries, the primary
reading used everywhere in this round) and ``column_rms`` (RMS over all training rows),
the latter being kept there only as a sensitivity because it under-penalises rare
structures.  This script evaluates ADD-4 CONT under both readings at the same effective
df, with no selection of any kind, to document why the support reading is the protocol.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402


def fit_report(X: np.ndarray, fit: np.ndarray, y: np.ndarray, qs, rms_mode: str,
               df_grid=(300, 600, 1000)) -> dict:
    R = A.rows()
    spec = A.make_basis(X[fit], qs, f"ADD-4/{rms_mode}", rms_mode=rms_mode)
    B = spec.build(X, chunk=200)
    K = A.center_kernel(B[fit] @ B[fit].T)
    tr = float(np.trace(K))
    w, V = A.eig_desc(K / tr)
    out = {"width": int(spec.width()), "rms_mode": rms_mode, "grid": {}}
    for df in df_grid:
        lam = A.lambda_for_df(w, df)
        if lam is None:
            out["grid"][str(df)] = {"feasible": False}
            continue
        sol = A.solve_alpha(K / tr, y[fit], lam, eig=(w, V))
        pred = sol["intercept"] + (B - B[fit].mean(0)) @ (B[fit].T @ sol["alpha"]) / tr
        rec = {"feasible": True, "lambda": float(lam), "df_actual": A.df_of(w, lam)}
        for split in ("fit", "check", "valid"):
            rr = R[split]
            e = pred[rr] - y[rr]
            rec[split] = {"mse": float(np.mean(e ** 2)), "rmse": float(np.sqrt(np.mean(e ** 2))),
                          "pred_std": float(np.std(pred[rr]))}
        out["grid"][str(df)] = rec
    return out


def main() -> None:
    t0 = time.perf_counter()
    fit = A.rows()["fit"]
    X = A.X_norm()
    y = A.target("CONT")
    qs = [0.25, 0.5, 0.75, 0.90]
    out = {
        "design": "ADD-4 (input-quantile knots), CONT target, D_fit fit, no selection",
        "note": ("support = RMS over non-zero training entries (protocol, SKC-v0 primary); "
                 "all = RMS over all training rows (SKC-v0 sensitivity). Same knots, same "
                 "df grid, only the per-basis scaling changes."),
        "support": fit_report(X, fit, y, qs, "support"),
        "all": fit_report(X, fit, y, qs, "all"),
        "wall_clock_seconds": time.perf_counter() - t0,
    }
    A.write_json(A.ANALYSIS / "scaling_sensitivity.json", out)
    for mode in ("support", "all"):
        print(mode, {k: (round(v.get("check", {}).get("rmse", float("nan")), 3)
                         if v.get("feasible") else None) for k, v in out[mode]["grid"].items()})


if __name__ == "__main__":
    main()

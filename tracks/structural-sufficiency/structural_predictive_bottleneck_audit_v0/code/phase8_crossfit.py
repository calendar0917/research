"""Phase 8 — cross-fitting: do different computations carry complementary signal?

Contract (frozen before any fold is launched)
---------------------------------------------
* 3 fixed D_fit scaffold folds; 2 folds fit, the held-out fold is never in the loss.
* The held-out fold is not used for the target scaler, category support, graph/atom
  normalisers or checkpoint selection.
* Checkpoint selection uses Official Valid; D_check is never used for fitting or
  selection.
* The frozen structural vocabulary is built from all D_fit structures, so the OOF is
  ``label-free-transductive-vocabulary`` and is NOT called full external generalisation.
* 160-epoch budget schedule, frozen for every fold and every arm before launch, and
  reported separately from the 240-epoch main table.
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

FOLD_EPOCHS = 160
ARMS = ["P-COUNT", "P-R2", "P-GINE5"]
CONDITIONAL_ARM = "P-RICE-CUM"
MANIFEST = C.ANALYSIS / "oof_manifests.json"


def oof_recipe() -> dict[str, Any]:
    rc = dict(C.RECIPE)
    rc["epochs"] = FOLD_EPOCHS
    return rc


def train_folds(arms: list[str], device: str = "cuda") -> dict[str, Any]:
    fold = C.fit_folds()
    fit_all = C.rows()["fit"]
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {"folds": {}, "recipe_epochs": FOLD_EPOCHS}
        for k in range(3):
            tag = f"OOF-{arm}-fold{k}"
            rows_k = fit_all[fold != k]
            rep = T.train(arm, device=device, recipe=oof_recipe(), tag=tag,
                          save=True, fit_override=rows_k)
            z = C.load_predictions(tag)
            out[arm]["folds"][str(k)] = {
                "tag": tag, "n_fit_rows": int(rows_k.size),
                "fit_rows_sha256": C.array_sha256(rows_k),
                "heldout_rows_sha256": C.array_sha256(fit_all[fold == k]),
                "best_epoch": int(z["best_epoch"]),
                "metrics_best": rep["metrics_best"],
                "target_scaler": {"mean": float(np.mean(C.labels()[rows_k])),
                                  "std": float(np.std(C.labels()[rows_k]))},
            }
            print(f"[phase8] {arm} fold{k} best_epoch={int(z['best_epoch'])} "
                  f"valid={rep['metrics_best']['valid']['rmse']:.4f}", flush=True)
    return out


def build_oof(arms: list[str]) -> dict[str, Any]:
    fold = C.fit_folds()
    fit_all = C.rows()["fit"]
    out: dict[str, Any] = {"arms": {},
                           "contract": {"epochs": FOLD_EPOCHS,
                                        "reads_dcheck_for_fit_or_selection": False,
                                        "vocabulary": "label-free transductive (all D_fit)",
                                        "n_folds": 3}}
    for arm in arms:
        pred = np.full(C.lipo().n, np.nan)
        seen_count = np.zeros(C.lipo().n, np.int32)
        dcheck = []
        valid = []
        fold_of_row = np.full(C.lipo().n, -1, np.int8)
        for k in range(3):
            z = C.load_predictions(f"OOF-{arm}-fold{k}")
            # positional maps inside the saved arrays
            rows_saved = np.asarray(z["row_id"], np.int64)
            pos = {int(r): i for i, r in enumerate(rows_saved.tolist())}
            held = fit_all[fold == k]
            for r in held.tolist():
                pred[int(r)] = float(z["pred_best"][pos[int(r)]])
                fold_of_row[int(r)] = k
                seen_count[int(r)] += 1
            dcheck.append(np.array([z["pred_best"][pos[int(r)]]
                                    for r in C.rows()["check"].tolist()]))
            valid.append(np.array([z["pred_best"][pos[int(r)]]
                                   for r in C.rows()["valid"].tolist()]))
        if not np.all(seen_count[fit_all] == 1):
            raise AssertionError(f"{arm}: every D_fit row must get exactly one OOF prediction")
        # a fold model must never have been fitted on the row it predicts
        for k in range(3):
            held = set(fit_all[fold == k].tolist())
            tr = set(fit_all[fold != k].tolist())
            if held & tr:
                raise AssertionError("fold leakage")
            if not held <= set(fit_all.tolist()):
                raise AssertionError("held-out rows outside D_fit")
        out["arms"][arm] = {
            "oof": pred, "dcheck_fold_mean": np.mean(dcheck, axis=0),
            "valid_fold_mean": np.mean(valid, axis=0),
            "check_fold_predictions": np.stack(dcheck, axis=0),
            "valid_fold_predictions": np.stack(valid, axis=0),
            "fold_of_row": fold_of_row,
            "oof_rmse": C.rmse(C.labels()[fit_all], pred[fit_all]),
        }
    return out


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------


def fit_readers(pb: np.ndarray, pt: np.ndarray, y: np.ndarray
                ) -> dict[str, Any]:
    """Very low-dimensional diagnostic readers on standardised predictions."""
    mu_b, sd_b = float(np.mean(pb)), float(np.std(pb))
    mu_t, sd_t = float(np.mean(pt)), float(np.std(pt))
    zb = (pb - mu_b) / max(sd_b, 1e-12)
    zt = (pt - mu_t) / max(sd_t, 1e-12)
    X1 = np.column_stack([np.ones(pb.size), zb])
    coef_b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    X2 = np.column_stack([np.ones(pb.size), zb, zt - zb])
    coef_c, *_ = np.linalg.lstsq(X2, y, rcond=None)
    # convex blend weight on the raw predictions
    grid = np.linspace(0.0, 1.0, 101)
    mse = [np.mean(((1 - w) * pb + w * pt - y) ** 2) for w in grid]
    w = float(grid[int(np.argmin(mse))])
    return {
        "calibrate_coef": coef_b.tolist(),
        "complement_coef": coef_c.tolist(),
        "blend_w": w,
        "blend_mse": float(np.min(mse)),
        "pred_scaler": {"base_mean": mu_b, "base_std": sd_b,
                        "cand_mean": mu_t, "cand_std": sd_t},
        "oof_in_sample": {
            "calibrate_rmse": C.rmse(y, coef_b[0] + coef_b[1] * zb),
            "complement_rmse": C.rmse(y, coef_c[0] + coef_c[1] * zb + coef_c[2] * (zt - zb)),
            "blend_rmse": C.rmse(y, (1 - w) * pb + w * pt),
            "base_rmse": C.rmse(y, pb), "cand_rmse": C.rmse(y, pt),
        },
    }


def evaluate_pair(name: str, oof: dict[str, Any], base: str, cand: str,
                  y: np.ndarray, r: dict[str, Any]) -> dict[str, Any]:
    fit = C.rows()["fit"]
    pb_oof = oof["arms"][base]["oof"][fit]
    pt_oof = oof["arms"][cand]["oof"][fit]
    readers = fit_readers(pb_oof, pt_oof, y[fit])
    out = {"pair": f"{base}+{cand}", "readers": readers, "splits": {}}
    for split in ("check", "valid"):
        rows = C.rows()[split]
        key = "dcheck_fold_mean" if split == "check" else "valid_fold_mean"
        # A. average of the same fold models
        pb_a = oof["arms"][base][key]
        pt_a = oof["arms"][cand][key]
        # B. full-D_fit main models with the OOF-learned coefficients
        pb_b = C.predict_full(base)[rows]
        pt_b = C.predict_full(cand)[rows]
        for tag, pbb, ptt in (("A_fold_mean", pb_a, pt_a), ("B_main_model", pb_b, pt_b)):
            s = readers["pred_scaler"]
            zb = (pbb - s["base_mean"]) / s["base_std"]
            zt = (ptt - s["cand_mean"]) / s["cand_std"]
            cb, cc = np.asarray(readers["calibrate_coef"]), np.asarray(
                readers["complement_coef"])
            w = readers["blend_w"]
            yy = y[rows]
            out["splits"].setdefault(split, {})[tag] = {
                "base_rmse": C.rmse(yy, pbb),
                "cand_rmse": C.rmse(yy, ptt),
                "calibrate_rmse": C.rmse(yy, cb[0] + cb[1] * zb),
                "complement_rmse": C.rmse(yy, cc[0] + cc[1] * zb + cc[2] * (zt - zb)),
                "blend_rmse": C.rmse(yy, (1 - w) * pbb + w * ptt),
                "complement_minus_calibrate_rmse": (C.rmse(yy, cc[0] + cc[1] * zb
                                                           + cc[2] * (zt - zb))
                                                    - C.rmse(yy, cb[0] + cb[1] * zb)),
                "note": ("B applies OOF coefficients to full-D_fit models; the predictor "
                         "distribution and fit size differ, so it is reported separately"
                         if tag.startswith("B") else
                         "A evaluates the same fold models that produced the OOF"),
            }
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--arms", default="", help="comma list overriding the frozen arm set")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x] if a.arms else list(ARMS)
    if not a.arms and C.predictions_path("P-RICE-CUM").is_file():
        rep = C.report_json("P-RICE-CUM")
        raw = C.report_json("P-RICE-RAW")
        delta = (raw["metrics_best"]["check"]["rmse"]
                 - rep["metrics_best"]["check"]["rmse"]) if rep and raw else 0.0
        if delta >= 0.02:
            arms.append(CONDITIONAL_ARM)
    print("[phase8] arms:", arms)
    manifest: dict[str, Any] = {"arms": arms, "fold_epochs": FOLD_EPOCHS,
                                "conditional_arm_included": CONDITIONAL_ARM in arms,
                                "decision_rule": "include RICE-CUM OOF only if it beats "
                                                 "RAW by >= 0.02 D_check RMSE"}
    if not a.skip_train:
        manifest["training"] = train_folds(arms, device=a.device)
    else:
        manifest["training"] = {"status": "reused existing fold runs"}
    C.write_json(MANIFEST, manifest)

    oof = build_oof(arms)
    y = C.labels()
    out: dict[str, Any] = {"contract": oof["contract"], "arms": {}, "pairs": {}}
    for arm in arms:
        rec = {k: v for k, v in oof["arms"][arm].items()
               if k not in ("oof", "dcheck_fold_predictions", "valid_fold_predictions",
                            "fold_of_row")}
        rec["fold_rmses"] = [
            float(C.rmse(y[C.rows()["fit"][C.fit_folds() == k]],
                         oof["arms"][arm]["oof"][C.rows()["fit"][C.fit_folds() == k]]))
            for k in range(3)]
        out["arms"][arm] = rec
    pairs = [("P-COUNT", "P-R2"), ("P-COUNT", "P-GINE5"), ("P-R2", "P-GINE5")]
    if CONDITIONAL_ARM in arms:
        pairs.append(("P-R2", CONDITIONAL_ARM))
    for base, cand in pairs:
        out["pairs"][f"{base}+{cand}"] = evaluate_pair(
            f"{base}+{cand}", oof, base, cand, y,
            fit_readers(oof["arms"][base]["oof"][C.rows()["fit"]],
                        oof["arms"][cand]["oof"][C.rows()["fit"]],
                        y[C.rows()["fit"]]))
        d = out["pairs"][f"{base}+{cand}"]["splits"]["check"]["A_fold_mean"]
        print(f"[phase8] {base}+{cand} check A: base={d['base_rmse']:.4f} "
              f"cand={d['cand_rmse']:.4f} calib={d['calibrate_rmse']:.4f} "
              f"compl={d['complement_rmse']:.4f}", flush=True)
    C.write_json(C.ANALYSIS / "oof_complementarity.json", out)
    np.savez_compressed(C.DATA / "oof_predictions.npz",
                        **{f"{arm}_oof": oof["arms"][arm]["oof"] for arm in arms},
                        **{f"{arm}_dcheck": oof["arms"][arm]["dcheck_fold_mean"]
                           for arm in arms},
                        fit_rows=C.rows()["fit"], fold=C.fit_folds())
    print("[phase8] done")


if __name__ == "__main__":
    main()

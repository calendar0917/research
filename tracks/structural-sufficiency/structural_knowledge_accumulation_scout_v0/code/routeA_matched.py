"""Route A — distribution-matched per-model Lipo correction (CPU).

For each fold i, the base model f_i was trained on the other two folds.  The
corrector for f_i is therefore fitted on fold i only, so the residual
distribution it sees is exactly the one it is applied to (no pooled OOF mixing,
no ensemble/corrector mismatch).

Arms (per fold model i, then equal-weight mean over the three):
  A-BASE   f_i
  A-BIAS   f_i + mu_i,          mu_i = mean_{fold i}(y - f_i)
  A-CAL    a_i + b_i f_i        (plain affine calibration)
  A-CORE   f_i + mu_i + s*g_i^CORE   (centred residual, CORE kernel)
  A-TAIL   f_i + mu_i + s*g_i^TAIL   (centred residual, TAIL kernel)
  A-JOINT  f_i + mu_i + s*g_i^JOINT  (0.5 K_CORE + 0.5 K_TAIL)

s = 0.5 is the pre-declared main intensity, s = 1.0 a pre-declared sensitivity.
Every kernel is centred and trace-normalised on the correction fold only; the
size scaler is refitted on the correction fold only; df = 100 is fixed.
Fold i is used to fit the corrector for f_i, so corrected fold-i errors are not
out-of-sample; only D_check / Official Valid are treated as external.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import skascout_common as K

P = K.P


def evaluate(pred, y, split_idx) -> dict:
    out = {}
    for s in ("check", "valid"):
        idx = split_idx[s]
        e = pred[idx] - y[idx]
        out[f"rmse_{s}"] = float(np.sqrt(np.mean(e ** 2)))
        out[f"mae_{s}"] = float(np.mean(np.abs(e)))
        out[f"bias_{s}"] = float(np.mean(e))
    return out


def main() -> None:
    t0 = time.perf_counter()
    A = K.lipo_assets()
    idx, rows, y, preds, fold = A["idx"], A["rows"], A["y"], A["preds"], A["fold"]
    fit = idx["fit"]
    sl = K.lipo_size_log()
    assert sl.shape[0] == rows.size

    # global base of the previous round, and previous pooled correction arms
    zprev = np.load(K.SPKF / "runs" / "tail_correction.npz")
    pooled = {k.split("::", 2)[-1]: np.asarray(zprev[k], np.float64)
              for k in zprev.files if k.startswith("arm::ensemble::")}
    assert np.allclose(preds.mean(axis=0), np.asarray(zprev["p_ensemble"]),
                       atol=1e-8), "A-BASE must reproduce the SPKF ensemble"

    per_fold = []
    corrections = {}
    for k in (0, 1, 2):
        crows = fit[fold == k]
        f_k = preds[k]
        r_k = y - f_k
        mu_k = float(r_k[crows].mean())
        a_k, b_k = np.linalg.lstsq(
            np.column_stack([np.ones(crows.size), f_k[crows]]), y[crows], rcond=None)[0]
        rc = r_k - mu_k

        size_k = K.size_block(sl, crows)
        F_core = np.hstack([size_k, A["core_design"][:, 2:]])
        K_core = K.kernel(F_core, crows)
        K_tail = K.kernel(A["tail"], crows)
        K_joint = 0.5 * K_core + 0.5 * K_tail
        g = {}
        for name, Kmat in (("CORE", K_core), ("TAIL", K_tail), ("JOINT", K_joint)):
            g[name], dof = K.ridge_fit(Kmat, rc, crows, K.CORR_DF)
            assert abs(dof - K.CORR_DF) < 1e-3, (name, dof)
        del K_core, K_tail, K_joint

        arms_k = {"BASE": f_k, "BIAS": f_k + mu_k, "CAL": a_k + b_k * f_k}
        for s_int in (K.CORR_INTENSITY_MAIN, K.CORR_INTENSITY_SENS):
            tag = "s05" if s_int == 0.5 else "s10"
            for name in ("CORE", "TAIL", "JOINT"):
                arms_k[f"{name}@{tag}"] = f_k + mu_k + s_int * g[name]
        corrections[str(k)] = {name: v for name, v in g.items()}
        corrections[f"meta_{k}"] = np.asarray([mu_k, a_k, b_k])
        rec = {"fold": k, "n_fit": int(crows.size), "mu": mu_k, "cal_a": float(a_k),
               "cal_b": float(b_k), "corr_df": K.CORR_DF}
        rec.update(evaluate(f_k, y, idx))
        rec["corr_rms_fit"] = float(np.sqrt(np.mean(rc[crows] ** 2)))
        for arm, p in arms_k.items():
            if arm in ("BASE", "BIAS", "CAL"):
                continue
            rec[f"rmse_check_{arm}"] = float(np.sqrt(np.mean(
                (p[idx["check"]] - y[idx["check"]]) ** 2)))
            rec[f"rmse_valid_{arm}"] = float(np.sqrt(np.mean(
                (p[idx["valid"]] - y[idx["valid"]]) ** 2)))
        per_fold.append(rec)
        print(f"[A] fold {k} n={crows.size} base check={rec['rmse_check']:.4f} "
              f"valid={rec['rmse_valid']:.4f} mu={mu_k:+.4f} "
              f"tail05 check={rec['rmse_check_TAIL@s05']:.4f} "
              f"valid={rec['rmse_valid_TAIL@s05']:.4f}", flush=True)

    # ---------------- ensemble over the three matched models --------------
    def ens(arm):
        return np.mean([preds[k] for k in (0, 1, 2)], axis=0) if arm == "BASE" else None

    base = preds.mean(axis=0)
    ensembles = {"BASE": base}
    mus = np.asarray([corrections[f"meta_{k}"][0] for k in (0, 1, 2)])
    cal = np.asarray([[corrections[f"meta_{k}"][1], corrections[f"meta_{k}"][2]]
                      for k in (0, 1, 2)])
    ensembles["BIAS"] = np.mean([preds[k] + mus[k] for k in (0, 1, 2)], axis=0)
    ensembles["CAL"] = np.mean([cal[k, 0] + cal[k, 1] * preds[k] for k in (0, 1, 2)], axis=0)
    for s_int, tag in ((K.CORR_INTENSITY_MAIN, "s05"), (K.CORR_INTENSITY_SENS, "s10")):
        for name in ("CORE", "TAIL", "JOINT"):
            ensembles[f"{name}@{tag}"] = np.mean(
                [preds[k] + mus[k] + s_int * corrections[str(k)][name] for k in (0, 1, 2)],
                axis=0)

    # ---------------- metrics table --------------------------------------
    table_rows = []
    for arm, p in ensembles.items():
        rec = {"base": "per-model-matched", "arm": arm}
        rec.update(evaluate(p, y, idx))
        b_err = base - y
        rec["mse_gain_vs_BASE_check"] = float(np.mean(b_err[idx["check"]] ** 2) -
                                              np.mean((p[idx["check"]] - y[idx["check"]]) ** 2))
        rec["mse_gain_vs_BASE_valid"] = float(np.mean(b_err[idx["valid"]] ** 2) -
                                              np.mean((p[idx["valid"]] - y[idx["valid"]]) ** 2))
        rec["mse_gain_vs_BIAS_check"] = float(np.mean((ensembles["BIAS"][idx["check"]] - y[idx["check"]]) ** 2) -
                                              np.mean((p[idx["check"]] - y[idx["check"]]) ** 2))
        rec["mse_gain_vs_BIAS_valid"] = float(np.mean((ensembles["BIAS"][idx["valid"]] - y[idx["valid"]]) ** 2) -
                                              np.mean((p[idx["valid"]] - y[idx["valid"]]) ** 2))
        corr = p - base
        for s in ("check", "valid"):
            j = idx[s]
            rec[f"correction_rms_{s}"] = float(np.sqrt(np.mean(corr[j] ** 2)))
            rec[f"corr_correction_abserr_{s}"] = float(np.corrcoef(
                corr[j], np.abs(base[j] - y[j]))[0, 1]) if np.std(corr[j]) > 0 else ""
            g = (base[j] - y[j]) ** 2 - (p[j] - y[j]) ** 2
            rec[f"gross_pos_gain_{s}"] = float(g[g > 0].sum())
            rec[f"gross_neg_gain_{s}"] = float(g[g < 0].sum())
            rec[f"net_sse_gain_{s}"] = float(g.sum())
        table_rows.append(rec)

    # previous pooled arms as reference rows
    for arm in ("BASE", "CAL", "CAL+CORE", "CAL+TAIL", "CAL+JOINT"):
        p = pooled[arm]
        rec = {"base": "spkf-pooled-reference", "arm": arm}
        rec.update(evaluate(p, y, idx))
        rec["mse_gain_vs_BASE_check"] = float(np.mean((pooled["BASE"][idx["check"]] - y[idx["check"]]) ** 2) -
                                              np.mean((p[idx["check"]] - y[idx["check"]]) ** 2))
        rec["mse_gain_vs_BASE_valid"] = float(np.mean((pooled["BASE"][idx["valid"]] - y[idx["valid"]]) ** 2) -
                                              np.mean((p[idx["valid"]] - y[idx["valid"]]) ** 2))
        table_rows.append(rec)

    # per-fold rows (descriptive; fold i is in-sample for its own corrector)
    for rec in per_fold:
        row = {"base": "per-model-fold", "arm": "BASE", "fold": rec["fold"],
               "rmse_check": rec["rmse_check"], "mae_check": rec["mae_check"],
               "rmse_valid": rec["rmse_valid"], "mae_valid": rec["mae_valid"]}
        table_rows.append(row)
        for arm in ("TAIL@s05", "JOINT@s05", "CORE@s05"):
            table_rows.append({"base": "per-model-fold", "arm": arm, "fold": rec["fold"],
                               "rmse_check": rec[f"rmse_check_{arm}"],
                               "rmse_valid": rec[f"rmse_valid_{arm}"]})
    K.write_csv(K.ANALYSIS / "lipo_matched_correction.csv", table_rows)

    # ---------------- paired scaffold bootstrap --------------------------
    contrasts = []
    pairs = [("TAIL@s05", "BASE"), ("TAIL@s05", "BIAS"), ("TAIL@s05", "CORE@s05"),
             ("JOINT@s05", "BASE"), ("JOINT@s05", "CORE@s05"), ("JOINT@s05", "BIAS"),
             ("BIAS", "BASE"), ("CAL", "BASE"), ("CORE@s05", "BIAS"),
             ("TAIL@s10", "BASE"), ("TAIL@s10", "BIAS"), ("TAIL@s10", "CORE@s10"),
             ("JOINT@s10", "BASE"), ("JOINT@s10", "CORE@s10")]
    for cand, basearm in pairs:
        for s in ("check", "valid"):
            c = P.paired(ensembles[basearm], ensembles[cand], s)
            contrasts.append({"family": "lipo-matched", "candidate": cand,
                              "baseline": basearm,
                              **{k2: v for k2, v in c.items() if k2 != "sign_convention"}})
    # new per-model correction vs previous pooled correction
    for cand, basearm in (("TAIL@s05", "CAL+TAIL"), ("JOINT@s05", "CAL+JOINT"),
                          ("BASE", "BASE")):
        for s in ("check", "valid"):
            basep = pooled[basearm]
            candp = ensembles[cand] if cand != "BASE" else base
            c = P.paired(basep, candp, s)
            contrasts.append({"family": "lipo-per-model-vs-pooled",
                              "candidate": f"matched-{cand}",
                              "baseline": f"pooled-{basearm}",
                              **{k2: v for k2, v in c.items() if k2 != "sign_convention"}})

    # per-fold direction consistency (descriptive)
    direction = []
    for k, rec in enumerate(per_fold):
        for cand in ("TAIL@s05", "JOINT@s05"):
            direction.append({
                "fold": k, "candidate": cand,
                "delta_rmse_check": rec[f"rmse_check_{cand}"] - rec["rmse_check"],
                "delta_rmse_valid": rec[f"rmse_valid_{cand}"] - rec["rmse_valid"],
                "improves_check": bool(rec[f"rmse_check_{cand}"] < rec["rmse_check"]),
                "improves_valid": bool(rec[f"rmse_valid_{cand}"] < rec["rmse_valid"]),
            })

    np.savez_compressed(
        K.RUNS / "lipo_matched_correction.npz", rows=rows, fold=fold, y=y,
        **{f"pred_fold{k}": preds[k] for k in (0, 1, 2)},
        **{f"arm::{arm}": p for arm, p in ensembles.items()},
        **{f"corr_fold{k}::{name}": corrections[str(k)][name]
           for k in (0, 1, 2) for name in ("CORE", "TAIL", "JOINT")},
        mus=mus, cal_params=cal)

    K.write_json(K.ANALYSIS / "paired_contrasts.json",
                 {"lipo_matched": contrasts, "direction_consistency": direction,
                  "n_boot": K.N_BOOT, "seed": K.SEED})

    # ---------------- branch decision -----------------------------------
    def g(arm, split):
        return next(r for r in table_rows
                    if r["base"] == "per-model-matched" and r["arm"] == arm)[f"rmse_{split}"]

    base_c, base_v = g("BASE", "check"), g("BASE", "valid")
    tail_c, tail_v = g("TAIL@s05", "check"), g("TAIL@s05", "valid")
    joint_c, joint_v = g("JOINT@s05", "check"), g("JOINT@s05", "valid")
    bias_c, bias_v = g("BIAS", "check"), g("BIAS", "valid")
    core_c, core_v = g("CORE@s05", "check"), g("CORE@s05", "valid")
    directions = [d for d in direction if d["candidate"] == "TAIL@s05"]
    dec = {
        "route": "A",
        "base_check": base_c, "base_valid": base_v,
        "tail_check": tail_c, "tail_valid": tail_v,
        "joint_check": joint_c, "joint_valid": joint_v,
        "bias_check": bias_c, "bias_valid": bias_v,
        "core_check": core_c, "core_valid": core_v,
        "delta_tail_vs_base_check": tail_c - base_c,
        "delta_tail_vs_base_valid": tail_v - base_v,
        "delta_joint_vs_base_check": joint_c - base_c,
        "delta_joint_vs_base_valid": joint_v - base_v,
        "folds_improved_check": int(sum(d["improves_check"] for d in directions)),
        "folds_improved_valid": int(sum(d["improves_valid"] for d in directions)),
        "threshold_check_gain": 0.015,
        "note": ("thresholds are exploration gates, not confirmatory statistics; "
                 "single seed; fold i is in-sample for its own corrector"),
        "seconds": float(time.perf_counter() - t0),
    }
    tail_gain_c = base_c - tail_c
    joint_gain_c = base_c - joint_c
    best_struct_gain_c = max(tail_gain_c, joint_gain_c)
    best_struct_gain_v = max(base_v - tail_v, base_v - joint_v)
    beats_core = min(tail_c - core_c, joint_c - core_c)
    dec.update({"tail_gain_vs_base_check": tail_gain_c,
                "joint_gain_vs_base_check": joint_gain_c,
                "best_struct_gain_vs_base_valid": best_struct_gain_v,
                "best_struct_minus_core_check": beats_core})
    if (best_struct_gain_c >= 0.015 and best_struct_gain_v >= -0.005
            and beats_core <= -0.002
            and tail_c < bias_c and tail_c < next(
                r["rmse_check"] for r in table_rows
                if r["base"] == "per-model-matched" and r["arm"] == "CAL")
            and sum(d["improves_check"] for d in directions) >= 2):
        dec["label"] = "MATCHED_TAIL_GAIN"
    elif beats_core <= -0.002 and best_struct_gain_c < 0.015:
        dec["label"] = "TAIL_RELATIVE_ONLY"
    else:
        dec["label"] = "DISTRIBUTION_MISMATCH_NOT_SUFFICIENT"
    K.write_json(K.ANALYSIS / "routeA_decision.json", dec)
    print(f"[A] {dec['label']} base={base_c:.4f}/{base_v:.4f} "
          f"tail={tail_c:.4f}/{tail_v:.4f} joint={joint_c:.4f}/{joint_v:.4f} "
          f"{time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

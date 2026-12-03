"""SPDL-v0 Phase A analysis: continuous-property metrics, threshold metrics,
decision geometry (is the gain a ranking change?), support strata, bootstraps.

Every number here is recomputed from the frozen prediction arrays; nothing is refitted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

import spdl_common as C

ARMS = ("R", "F", "V", "M")


def _clip(pred: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip(pred, lo, hi)


def clip_lower_bound(y: np.ndarray, lo: float, hi: float) -> float:
    """Irreducible clipped-RMSE floor from labels outside the training range."""
    d = np.maximum(0.0, np.maximum(lo - y, y - hi))
    return float(np.sqrt(np.mean(d ** 2)))


def main_metrics(preds: dict, y: dict, meta: dict, arms=ARMS) -> pd.DataFrame:
    rows = []
    lo, hi = meta["L"], meta["U"]
    for arm in arms:
        variants = ["mean"] + (["root"] if arm in ("F", "V") else [])
        for split in ("train", "valid"):
            yt = np.asarray(y[split], dtype=np.float64)
            for variant in variants:
                p = np.asarray(preds[(arm, split, variant)], dtype=np.float64)
                ok = np.isfinite(p)
                m = C.reg_metrics(yt[ok], p[ok])
                pc = _clip(p, lo, hi)
                mc = C.reg_metrics(yt[ok], pc[ok])
                rows.append({
                    "arm": arm, "split": split, "variant": variant, "n": m["n"],
                    "rmse": m["rmse"], "mae": m["mae"], "bias": m["bias"],
                    "spearman": m["spearman"],
                    "rmse_clipped": mc["rmse"], "mae_clipped": mc["mae"],
                    "train_range_L": lo, "train_range_U": hi,
                    "valid_out_of_range_frac": float(np.mean((yt < lo) | (yt > hi))),
                    "pred_out_of_range_frac": float(np.mean((p < lo) | (p > hi))),
                    "clipped_error_lower_bound_rmse": clip_lower_bound(yt, lo, hi),
                })
    return pd.DataFrame(rows)


def threshold_metrics(preds: dict, y: dict, meta: dict, arms=ARMS) -> pd.DataFrame:
    rows = []
    t = np.asarray(meta["t"], dtype=np.float64)
    for arm in arms:
        for split in ("train", "valid"):
            yt = np.asarray(y[split], dtype=np.float64)
            z = (yt - meta["mu"]) / meta["sigma"]
            B = (z[:, None] > t[None, :]).astype(np.float64)
            H = preds[(arm, split, "H")] if arm in ("F", "V") else None
            if H is None:
                # direct arms: their continuous prediction implies the threshold score
                H = ((np.asarray(preds[(arm, split, "mean")], dtype=np.float64)[:, None]
                      - (meta["mu"] + meta["sigma"] * t)[None, :]) / meta["sigma"])
            for k in range(t.size):
                bk = B[:, k]
                hk = H[:, k]
                n_pos = int(bk.sum())
                n_neg = int(bk.size - n_pos)
                rows.append({
                    "arm": arm, "split": split, "k": k,
                    "t_std": float(t[k]), "t_raw": float(meta["mu"] + meta["sigma"] * t[k]),
                    "n_pos": n_pos, "n_neg": n_neg,
                    "pos_frac": float(n_pos / bk.size),
                    "single_class": bool(n_pos == 0 or n_neg == 0),
                    "auc": C.roc_auc(bk, hk),
                    "bce": C.bce_logits(hk, bk),
                    "brier": C.brier(hk, bk),
                    "mean_score": float(hk.mean()),
                    "mean_score_positive": float(hk[bk > 0.5].mean()) if n_pos else float("nan"),
                    "mean_score_negative": float(hk[bk < 0.5].mean()) if n_neg else float("nan"),
                })
    return pd.DataFrame(rows)


def macro_auc_by_arm(thr: pd.DataFrame, split: str, arm: str) -> dict[str, Any]:
    sub = thr[(thr.arm == arm) & (thr.split == split)]
    ok = sub[~sub.single_class]
    return {"macro_auc": float(ok.auc.mean()) if len(ok) else float("nan"),
            "n_thresholds_used": int(len(ok)),
            "n_thresholds_single_class": int(sub.single_class.sum()),
            "min_auc": float(ok.auc.min()) if len(ok) else float("nan"),
            "max_auc": float(ok.auc.max()) if len(ok) else float("nan")}


def common_shift_deviation(H: np.ndarray) -> float:
    d = H - H[:, [0]]
    return float(np.max(np.abs(d - d.mean(axis=0, keepdims=True))))


def decision_geometry(preds: dict, y: dict, meta: dict, scaffolds: dict) -> dict[str, Any]:
    """Is the V/F difference a genuine change of the implied molecule ordering?"""
    out: dict[str, Any] = {}
    t = np.asarray(meta["t"], dtype=np.float64)
    for split in ("train", "valid"):
        yt = np.asarray(y[split], dtype=np.float64)
        z = (yt - meta["mu"]) / meta["sigma"]
        B = (z[:, None] > t[None, :]).astype(np.float64)
        block: dict[str, Any] = {}
        for arm in ("F", "V", "R", "M"):
            H = np.asarray(preds[(arm, split, "H")], dtype=np.float64)
            if H.size == 0:
                H = ((np.asarray(preds[(arm, split, "mean")], dtype=np.float64)[:, None]
                      - (meta["mu"] + meta["sigma"] * t)[None, :]) / meta["sigma"])
            Z = H - H.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(Z, compute_uv=False)
            energy = sv ** 2
            total = float(energy.sum())
            r = int(np.sum(energy > 1e-20 * max(total, 1e-300)))
            res1 = float(1.0 - energy[0] / total) if total > 0 else float("nan")
            # pairwise Spearman between threshold columns (ordering agreement)
            n_thr = t.size
            step = 8
            agree = [C.spearman(H[:, k], H[:, k + step]) for k in range(0, n_thr - step, step)]
            block[arm] = {
                "centered_rank": r,
                "sv_energy_share_top1": float(energy[0] / total) if total > 0 else float("nan"),
                "rank1_residual_energy_frac": res1,
                "common_shift_max_abs_dev": common_shift_deviation(H),
                "ordering_agreement_spearman_lag8_mean": float(np.nanmean(agree)),
                "ordering_agreement_spearman_lag8_min": float(np.nanmin(agree)),
                "max_abs_H": float(np.max(np.abs(H))),
            }
            block[arm]["per_threshold_auc"] = [C.roc_auc(B[:, k], H[:, k]) for k in range(n_thr)]
        # V vs F: per-threshold ordering changes on the same rows
        HF = np.asarray(preds[("F", split, "H")], dtype=np.float64)
        HV = np.asarray(preds[("V", split, "H")], dtype=np.float64)
        n = HF.shape[0]
        iu, ju = np.triu_indices(n, k=1)
        diffs = []
        for k in range(t.size):
            sF = np.sign(HF[iu, k] - HF[ju, k])
            sV = np.sign(HV[iu, k] - HV[ju, k])
            diffs.append(float(np.mean(sF != sV)))
        gain = np.asarray(block["V"]["per_threshold_auc"]) - np.asarray(block["F"]["per_threshold_auc"])
        both = ~(np.isnan(block["V"]["per_threshold_auc"]) | np.isnan(block["F"]["per_threshold_auc"]))
        block["V_vs_F"] = {
            "n_pairs": int(iu.size),
            "frac_pairs_order_changed_per_threshold": diffs,
            "mean_frac_pairs_order_changed": float(np.mean(diffs)),
            "per_threshold_auc_gain": gain.tolist(),
            "mean_auc_gain": float(np.nanmean(gain[both])),
            "n_thresholds_auc_gain_positive": int(np.sum(both & (gain > 0))),
            "n_thresholds_compared": int(both.sum()),
        }
        block["V_vs_F_ordering_correlation"] = C.spearman(
            np.asarray(block["V"]["per_threshold_auc"]), np.asarray(block["F"]["per_threshold_auc"]))
        out[split] = block
    return out


def support_strata(support: dict[str, Any], y: dict, preds: dict, meta: dict) -> pd.DataFrame:
    """Protocol partition (high / low / unseen) plus the declared supplementary split."""
    yv = np.asarray(y["valid"], dtype=np.float64)
    n = yv.size
    n_oov = np.asarray(support["n_oov_full_valid"], dtype=np.int64)
    min_sup = np.asarray(support["min_full_support_valid"], dtype=np.float64)
    has_low = min_sup < 10.0
    rows = []

    def add(partition: str, group: str, mask: np.ndarray, note: str = "") -> None:
        mask = np.asarray(mask, dtype=bool)
        rec = {"partition": partition, "group": group, "n": int(mask.sum()),
               "note": note}
        if mask.sum() == 0:
            rec["flag"] = "EMPTY"
            rows.append(rec)
            return
        for arm in ARMS:
            p = np.asarray(preds[(arm, "valid", "mean")], dtype=np.float64)[mask]
            rec[f"rmse_{arm}"] = float(np.sqrt(np.mean((p - yv[mask]) ** 2)))
            rec[f"mae_{arm}"] = float(np.mean(np.abs(p - yv[mask])))
        for arm in ("F", "V"):
            p = np.asarray(preds[(arm, "valid", "root")], dtype=np.float64)[mask]
            rec[f"root_rmse_{arm}"] = float(np.sqrt(np.mean((p - yv[mask]) ** 2)))
            rec[f"root_mae_{arm}"] = float(np.mean(np.abs(p - yv[mask])))
        rec["V_minus_F_rmse"] = rec["rmse_V"] - rec["rmse_F"]
        rec["V_minus_R_rmse"] = rec["rmse_V"] - rec["rmse_R"]
        rec["V_minus_M_rmse"] = rec["rmse_V"] - rec["rmse_M"]
        rec["V_minus_F_root_mae"] = rec["root_mae_V"] - rec["root_mae_F"]
        rec["oov_full_mean"] = float(n_oov[mask].mean())
        rec["min_full_support_median"] = float(np.median(min_sup[mask]))
        rec["flag"] = "INSUFFICIENT_SUPPORT" if mask.sum() < 30 else "OK"
        rows.append(rec)

    # protocol partition (literal)
    add("protocol", "unseen", n_oov > 0,
        "at least one real FULL type outside the frozen Train vocabulary")
    add("protocol", "low", (n_oov == 0) & has_low,
        "no OOV but some in-vocabulary FULL type has Train support 5-9")
    add("protocol", "high", (n_oov == 0) & ~has_low,
        "every appearing FULL type has >=10 Train molecules of support")
    # declared supplementary partition (the literal partition is degenerate on MolLipo)
    add("supplementary_in_vocab_support", "min_support_ge_10", ~has_low,
        "all appearing in-vocabulary FULL types have >=10 Train molecules")
    add("supplementary_in_vocab_support", "min_support_lt_10", has_low,
        "at least one appearing in-vocabulary FULL type has Train support 5-9")
    q1, q2 = np.quantile(n_oov, [1 / 3, 2 / 3])
    add("supplementary_oov_count", "oov_low", n_oov <= q1, f"<= {q1:.0f} OOV FULL types")
    add("supplementary_oov_count", "oov_mid", (n_oov > q1) & (n_oov <= q2),
        f"{q1:.0f} < OOV <= {q2:.0f}")
    add("supplementary_oov_count", "oov_high", n_oov > q2, f"> {q2:.0f} OOV FULL types")
    return pd.DataFrame(rows)


def bootstraps(preds: dict, y: dict, meta: dict, mol_ids: np.ndarray,
               scaffolds: np.ndarray, n_boot: int = 2000) -> dict[str, Any]:
    yv = np.asarray(y["valid"], dtype=np.float64)
    p = {arm: np.asarray(preds[(arm, "valid", "mean")], dtype=np.float64) for arm in ARMS}
    pr = {arm: np.asarray(preds[(arm, "valid", "root")], dtype=np.float64)
          for arm in ("F", "V")}
    out: dict[str, Any] = {"n_boot": n_boot, "seed": C.SEED,
                           "note": "paired resampling of the 420 valid rows; NOT seed stability"}
    for cluster_name, clusters in (("molecule", np.arange(yv.size)),
                                   ("scaffold", np.asarray(scaffolds))):
        rec = {"n_clusters": int(np.unique(clusters).size)}
        for a, b in (("V", "F"), ("V", "R"), ("V", "M")):
            rec[f"rmse_{a}_minus_{b}"] = C.bootstrap_rmse(yv, p[a], p[b], clusters, n_boot=n_boot)
        rec["root_mae_V_minus_F"] = C.paired_bootstrap(
            np.abs(pr["V"] - yv) - np.abs(pr["F"] - yv), clusters, n_boot=n_boot)
        out[cluster_name] = rec
    out["macro_auc_V_minus_F"] = _bootstrap_macro_auc(preds, yv, meta, n_boot=n_boot)
    return out


def _bootstrap_macro_auc(preds: dict, yv: np.ndarray, meta: dict,
                         n_boot: int = 1000) -> dict[str, Any]:
    from scipy.stats import rankdata

    t = np.asarray(meta["t"], dtype=np.float64)
    z = (yv - meta["mu"]) / meta["sigma"]
    B = (z[:, None] > t[None, :])
    HF = np.asarray(preds[("F", "valid", "H")], dtype=np.float64)
    HV = np.asarray(preds[("V", "valid", "H")], dtype=np.float64)

    def macro_auc(scores: np.ndarray, mask: np.ndarray) -> float:
        aucs = []
        for k in range(t.size):
            b = B[mask, k]
            s = scores[mask, k]
            npos = int(b.sum())
            nneg = int(b.size - npos)
            if npos == 0 or nneg == 0:
                continue
            r = rankdata(s)
            aucs.append((r[b].sum() - npos * (npos + 1) / 2) / (npos * nneg))
        return float(np.mean(aucs)) if aucs else float("nan")

    rng = np.random.default_rng(C.SEED)
    n = yv.size
    stats = np.empty(n_boot, dtype=np.float64)
    full = np.ones(n, dtype=bool)
    point = macro_auc(HV, full) - macro_auc(HF, full)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        mask = np.zeros(n, dtype=bool)
        mask[idx] = True
        stats[b] = macro_auc(HV, mask) - macro_auc(HF, mask)
    lo, hi = np.quantile(stats, [0.025, 0.975])
    return {"point": float(point), "lo": float(lo), "hi": float(hi), "n_boot": n_boot,
            "resampling": "molecule-level", "seed": C.SEED}


def ranking_vs_calibration(thr: pd.DataFrame, preds: dict, y: dict, meta: dict) -> dict[str, Any]:
    """Distinguish 'probability modelling only' from a real ordering change."""
    out: dict[str, Any] = {}
    for split in ("train", "valid"):
        rec = {}
        for arm in ("F", "V"):
            sub = thr[(thr.arm == arm) & (thr.split == split)]
            rec[arm] = {"mean_bce": float(sub.bce.mean()), "mean_brier": float(sub.brier.mean()),
                        "macro_auc": macro_auc_by_arm(thr, split, arm)["macro_auc"]}
        for arm in ("R", "M"):
            sub = thr[(thr.arm == arm) & (thr.split == split)]
            rec[arm] = {"mean_bce": float(sub.bce.mean()), "mean_brier": float(sub.brier.mean()),
                        "macro_auc": macro_auc_by_arm(thr, split, arm)["macro_auc"]}
        yt = np.asarray(y[split], dtype=np.float64)
        rmse = {a: float(np.sqrt(np.mean((np.asarray(preds[(a, split, "mean")]) - yt) ** 2)))
                for a in ARMS}
        root_mae = {a: float(np.mean(np.abs(np.asarray(preds[(a, split, "root")]) - yt)))
                    for a in ("F", "V")}
        rec["delta"] = {
            "bce_V_minus_F": rec["V"]["mean_bce"] - rec["F"]["mean_bce"],
            "brier_V_minus_F": rec["V"]["mean_brier"] - rec["F"]["mean_brier"],
            "macro_auc_V_minus_F": rec["V"]["macro_auc"] - rec["F"]["macro_auc"],
            "rmse_V_minus_F": rmse["V"] - rmse["F"],
            "root_mae_V_minus_F": root_mae["V"] - root_mae["F"],
        }
        rec["rmse"] = rmse
        rec["root_mae"] = root_mae
        out[split] = rec
    d = out["valid"]["delta"]
    out["interpretation"] = (
        "probability/calibration gain only" if d["bce_V_minus_F"] < 0
        and d["macro_auc_V_minus_F"] <= 0 and d["root_mae_V_minus_F"] >= 0 else
        "ordering or continuous-recovery change present")
    return out

"""Phase 6 — out-of-sample predictive-gap decomposition.

No new model is trained.  For a base model B and a candidate T:

    e_B = y - p_B,  d_T = p_T - p_B
    gain = 2 e_B d_T - d_T^2 = (y - p_B)^2 - (y - p_T)^2

Gross positive mass and net gain are reported separately.  Oracle per-molecule
selection is reported only as an explicitly unattainable upper bound.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

CONTRASTS = [
    ("COUNT", "P-COUNT", "P-GINE2"),
    ("COUNT", "P-COUNT", "P-GINE5"),
    ("COUNT", "P-COUNT", "P-R2"),
    ("COUNT", "P-COUNT", "P-RICE-CUM"),
    ("R2-GINE5", "P-R2", "P-GINE5"),
    ("RICE-RAW-CUM", "P-RICE-RAW", "P-RICE-CUM"),
    ("R2-EARLY-REAL", "R2-EARLY", "P-R2"),
    ("R2-UNBIND-REAL", "R2-UNBIND", "P-R2"),
    ("COUNT-NORM-Z", "COUNT-Z-LEGACY", "COUNT-NORM-LEGACY"),
    ("GINE2-GINE5", "P-GINE2", "P-GINE5"),
    ("COUNT-EARLY", "P-COUNT", "R2-EARLY"),
    ("COUNT-UNBIND", "P-COUNT", "R2-UNBIND"),
]


def available() -> list[str]:
    return C.available_arms()


def decompose(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray) -> dict[str, Any]:
    e_b = y - p_base
    d = p_cand - p_base
    gain = 2.0 * e_b * d - d ** 2
    sq_b = e_b ** 2
    sq_t = (y - p_cand) ** 2
    identity = float(np.abs(gain - (sq_b - sq_t)).max())
    net = float(np.sum(sq_b) - np.sum(sq_t))
    pos = float(np.sum(gain[gain > 0]))
    neg = float(np.sum(gain[gain < 0]))
    q = np.quantile(gain, [0.05, 0.25, 0.5, 0.75, 0.95])
    corr = float(np.corrcoef(d, e_b)[0, 1]) if np.std(d) > 0 and np.std(e_b) > 0 else float("nan")
    sign_agree = float(np.mean(np.sign(d) == -np.sign(e_b))) if np.std(d) > 0 else float("nan")
    out = {
        "n": int(y.size),
        "net_gain_sse": net,
        "gross_positive_sse": pos,
        "gross_negative_sse": neg,
        "net_gain_equals_pos_plus_neg": bool(abs(net - (pos + neg)) < 1e-6 * max(1.0, abs(net))),
        "net_gain_mse": net / y.size,
        "improve_fraction": float(np.mean(gain > 0)),
        "worsen_fraction": float(np.mean(gain < 0)),
        "tie_fraction": float(np.mean(gain == 0)),
        "gain_quantiles": {"q05": float(q[0]), "q25": float(q[1]), "q50": float(q[2]),
                           "q75": float(q[3]), "q95": float(q[4])},
        "identity_max_abs_err": identity,
        "corr_correction_with_base_error": corr,
        "correction_sign_agreement": sign_agree,
        "correction_rms": float(np.sqrt(np.mean(d ** 2))),
        "correction_mean": float(np.mean(d)),
        "base_rmse": C.rmse(y, p_base), "cand_rmse": C.rmse(y, p_cand),
        "rmse_gain": C.rmse(y, p_base) - C.rmse(y, p_cand),
        "mse_gain": float(np.mean(sq_b) - np.mean(sq_t)),
    }
    return out


def concentration(y: np.ndarray, p_base: np.ndarray, p_cand: np.ndarray,
                  rows: np.ndarray, top: int = 8) -> dict[str, Any]:
    e_b = y - p_base
    d = p_cand - p_base
    gain = 2.0 * e_b * d - d ** 2
    scaf = C.scaffolds()[rows]
    pos = gain > 0
    total_pos = float(gain[pos].sum())
    order = np.argsort(-gain)
    mols = []
    for k in order[:top]:
        mols.append({"row": int(rows[k]), "scaffold": str(scaf[k]),
                     "y": float(y[k]), "base": float(p_base[k]),
                     "cand": float(p_cand[k]), "gain": float(gain[k]),
                     "sq_error_base": float(e_b[k] ** 2)})
    # scaffold-level gross positive concentration
    upos: dict[str, float] = {}
    for s, g in zip(scaf[pos].tolist(), gain[pos].tolist()):
        upos[s] = upos.get(s, 0.0) + float(g)
    tot = sum(upos.values())
    ranked = sorted(upos.items(), key=lambda kv: -kv[1])
    top_scaf = [(s, v) for s, v in ranked[:5]]
    return {
        "top_positive_molecules": mols,
        "gross_positive_mass": total_pos,
        "top5_scaffold_share_of_gross_positive": (sum(v for _, v in top_scaf) / tot
                                                  if tot > 0 else None),
        "top_scaffolds": [{"scaffold": s, "gross_positive": v} for s, v in top_scaf],
    }


def complementarity(preds: dict[str, np.ndarray], y: np.ndarray) -> dict[str, Any]:
    names = list(preds)
    n = len(names)
    P = np.stack([preds[k] for k in names])
    R = P - y[None, :]
    out: dict[str, Any] = {"models": names,
                           "prediction_correlation": np.corrcoef(P).tolist(),
                           "residual_correlation": np.corrcoef(R).tolist(),
                           "squared_error_correlation": np.corrcoef(R ** 2).tolist()}
    rmse = {k: C.rmse(y, preds[k]) for k in names}
    out["rmse"] = rmse
    # hardest 20% overlap
    k20 = max(1, int(round(0.2 * y.size)))
    hard = {k: set(np.argsort(-(R[i] ** 2))[:k20].tolist()) for i, k in enumerate(names)}
    jac = {}
    inter = {}
    for i in range(n):
        for j in range(i + 1, n):
            a, b = names[i], names[j]
            s = hard[a] & hard[b]
            inter[f"{a}|{b}"] = len(s)
            jac[f"{a}|{b}"] = len(s) / len(hard[a] | hard[b])
    out["hardest20_overlap_count"] = inter
    out["hardest20_jaccard"] = jac
    # oracle upper bound (explicitly unattainable)
    best = np.min(np.abs(R), axis=0)
    out["oracle_best_per_molecule_rmse"] = float(np.sqrt(np.mean(best ** 2)))
    out["oracle_flag"] = "UNATTAINABLE_UPPER_BOUND_NOT_A_MODEL"
    # simple average ensemble, reported as a reference but not a new model
    out["unweighted_mean_ensemble_rmse"] = C.rmse(y, P.mean(axis=0))
    return out


def gap_closure(rmse_count: float, rmse_gine5: float,
                values: dict[str, float]) -> dict[str, Any]:
    out = {}
    denom = rmse_count - rmse_gine5
    for k, v in values.items():
        out[k] = {"rmse": v, "absolute_gap_to_count": rmse_count - v,
                  "gap_closure": ((rmse_count - v) / denom
                                  if denom > 1e-6 else None)}
    out["_denominator_rmse"] = denom
    out["_note"] = ("GapClosure is a distance-in-performance-space ratio, not a share of "
                    "information sources. Reported only where the denominator is positive "
                    "and not near zero. MSE version reported separately.")
    return out


def main() -> None:
    r = C.rows()
    y = C.labels()
    arms = available()
    print("[phase6] arms:", arms)
    out: dict[str, Any] = {"available_arms": arms, "contrasts": {}}
    preds = {a: C.predict_full(a) for a in arms}
    for tag, base, cand in CONTRASTS:
        if base not in preds or cand not in preds:
            out["contrasts"][tag] = {"status": "not_executed", "base": base,
                                     "candidate": cand,
                                     "reason": "arm prediction unavailable"}
            continue
        rec = {"base": base, "candidate": cand, "splits": {}}
        for s in ("check", "valid", "train", "fit"):
            idx = r[s]
            rec["splits"][s] = decompose(y[idx], preds[base][idx], preds[cand][idx])
            if s == "check":
                rec["splits"][s].update(concentration(y[idx], preds[base][idx],
                                                      preds[cand][idx], idx))
        out["contrasts"][tag] = rec
        d = rec["splits"]["check"]
        print(f"[phase6] {tag:20s} check rmse_gain={d['rmse_gain']:+.4f} "
              f"net_mse={d['net_gain_mse']:+.4f} improve={d['improve_fraction']:.2f}",
              flush=True)

    core = [a for a in ("P-COUNT", "P-R2", "P-RICE-CUM", "P-GINE5") if a in preds]
    if len(core) >= 2:
        sub = {a: preds[a][r["check"]] for a in core}
        out["complementarity_check"] = complementarity(sub, y[r["check"]])
        subv = {a: preds[a][r["valid"]] for a in core}
        out["complementarity_valid"] = complementarity(subv, y[r["valid"]])

    if "P-COUNT" in preds and "P-GINE5" in preds:
        rm = {a: C.rmse(y[r["check"]], preds[a][r["check"]])
              for a in arms if a in preds}
        out["gap_closure_rmse"] = gap_closure(rm["P-COUNT"], rm["P-GINE5"], rm)
        ms = {a: C.mse(y[r["check"]], preds[a][r["check"]])
              for a in arms if a in preds}
        out["gap_closure_mse"] = gap_closure(ms["P-COUNT"], ms["P-GINE5"], ms)
        out["gap_closure_mse"]["_note"] = (
            "MSE-gap closure. Never mix this ratio with the RMSE ratio above.")
    C.write_json(C.ANALYSIS / "predictive_gain_decomposition.json", out)
    print("[phase6] done")


if __name__ == "__main__":
    main()

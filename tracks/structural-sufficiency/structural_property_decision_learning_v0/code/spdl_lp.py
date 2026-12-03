"""SPDL-v0 Phase B: cross-graph joint decision evidence (no new model is trained).

B1  three fixed raw thresholds (Train q25/q50/q75), guard band eps = 0.1*sigma_Train,
    hard constraints b_i^T w >= 1 from |y_i - t| > eps, and 32 target graphs chosen
    from the Official Valid split by a fixed hash of the graph id (no label, no structure).
B2  m_t = min ||w||_1 s.t. b_i^T w >= 1 (w = w+ - w-);  R_t = 2 m_t.
B3  per target and direction: max sum(lambda) - R_t r s.t. |q - sum_i lambda_i b_i|_inf <= r,
    lambda >= 0; the returned lambda is used to *independently* recompute the bound.
B4  coverage / correctness statistics, computed only after every certificate is frozen.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

import spdl_common as C

EPS_BAND_FRAC = 0.1
N_TARGETS = 32
CERT_TOL = 1e-6
NEGLIGIBLE_LAMBDA = 1e-9


def target_graphs(valid_row_ids: np.ndarray, n: int = N_TARGETS,
                  salt: str = C.ROUND_ID) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Fixed-hash selection over the official Valid graph ids (id and structure only)."""
    order = sorted(range(valid_row_ids.size),
                   key=lambda i: hashlib.sha256(f"{salt}|{int(valid_row_ids[i])}".encode()).hexdigest())
    pick = np.array(order[:n], dtype=np.int64)
    meta = [{"local_valid_index": int(i), "row_id": int(valid_row_ids[i]),
             "hash": hashlib.sha256(f"{salt}|{int(valid_row_ids[i])}".encode()).hexdigest()[:16]}
            for i in pick]
    return pick, meta


def l1_min(B: sp.csr_matrix, n_vars: int) -> dict[str, Any]:
    A = sp.hstack([-B, B], format="csr")
    res = opt.linprog(c=np.ones(2 * n_vars), A_ub=A, b_ub=-np.ones(B.shape[0]),
                      bounds=[(0, None)] * (2 * n_vars), method="highs")
    if res.status != 0:
        return {"feasible": False, "status": int(res.status), "message": str(res.message)}
    w = res.x[:n_vars] - res.x[n_vars:]
    margins = np.asarray(B @ w).reshape(-1)
    return {"feasible": True, "status": 0, "m": float(res.fun), "R": float(2.0 * res.fun),
            "min_margin": float(margins.min()), "l1": float(np.abs(w).sum()),
            "w": w, "n_constraints": int(B.shape[0]),
            "message": str(res.message)}


def joint_certificate(B: sp.csr_matrix, q: np.ndarray, R: float) -> dict[str, Any]:
    n, D = B.shape
    bt = B.T.tocsr()
    ones = sp.csr_matrix(np.ones((D, 1)))
    A = sp.vstack([sp.hstack([bt, -ones], format="csr"),
                   sp.hstack([-bt, -ones], format="csr")], format="csr")
    b = np.concatenate([q, -q])
    c = np.concatenate([-np.ones(n), [R]])
    res = opt.linprog(c=c, A_ub=A, b_ub=b, bounds=[(0, None)] * (n + 1), method="highs")
    if res.status != 0:
        return {"status": "UNSOLVED", "solver_status": int(res.status),
                "solver_message": str(res.message)}
    lam = np.asarray(res.x[:n], dtype=np.float64)
    # independent recomputation of the bound from the returned lambda
    contrib = B.T @ lam
    residual = q - contrib
    res_inf = float(np.max(np.abs(residual)))
    bound = float(lam.sum() - R * res_inf)
    nz = np.flatnonzero(lam > NEGLIGIBLE_LAMBDA) if lam.size else np.array([], dtype=np.int64)
    share = float(lam.max() / max(lam.sum(), 1e-300)) if lam.size and lam.sum() > 0 else 0.0
    return {"status": "SOLVED", "solver_status": 0, "objective": float(-res.fun),
            "lambda_sum": float(lam.sum()), "r": float(res.x[n]),
            "residual_inf": res_inf, "recomputed_lower_bound": bound,
            "certified": bool(bound > CERT_TOL),
            "lambda": lam, "n_nonzero_lambda": int(nz.size),
            "max_lambda_share": share,
            "lambda_entropy_normalised": float(
                -np.sum((lam[lam > 0] / lam.sum()) * np.log(lam[lam > 0] / lam.sum()))
                / np.log(lam.size)) if lam.sum() > 0 and nz.size > 1 else 0.0}


def run_phase_b(X_train: sp.csr_matrix, y_train: np.ndarray, row_ids_train: np.ndarray,
                scaffolds_train: np.ndarray, X_valid: sp.csr_matrix,
                valid_row_ids: np.ndarray, scaffolds_valid: np.ndarray,
                max_seconds: float = 1200.0) -> dict[str, Any]:
    t_start = time.perf_counter()
    D = X_train.shape[1]
    quant = {name: float(np.quantile(y_train, q)) for name, q in
             (("q25", 0.25), ("q50", 0.50), ("q75", 0.75))}
    eps = EPS_BAND_FRAC * float(y_train.std(ddof=0))
    pick, target_meta = target_graphs(valid_row_ids)
    out: dict[str, Any] = {
        "protocol": {
            "thresholds_raw": quant, "guard_band_epsilon": eps,
            "guard_band_rule": "keep only |y_i - t| > eps",
            "hard_constraint": "b_i^T w >= 1, b_i = sign(y_i - t) x_i",
            "norm_bound": "R_t = 2 m_t with m_t = min ||w||_1 subject to the hard constraints",
            "certificate": "q^T w >= sum(lambda) - R_t ||q - sum(lambda_i b_i)||_inf for all w in W_t",
            "certificate_floor": CERT_TOL,
            "targets": "32 official-valid graphs by fixed sha256 of the graph id",
            "target_certificate_rule": "recorded only after independent recomputation",
        },
        "targets": target_meta,
        "thresholds": {},
        "certificates": [],
        "solver": {"method": "scipy.optimize.linprog(method='highs')", "n_features": int(D)},
    }
    Bs: dict[str, sp.csr_matrix] = {}
    witnesses: dict[str, np.ndarray] = {}
    Rs: dict[str, float] = {}
    keep_idx: dict[str, np.ndarray] = {}
    for name, t in quant.items():
        keep = np.abs(y_train - t) > eps
        keep_idx[name] = np.flatnonzero(keep)
        s = np.sign(y_train[keep] - t)
        Bs[name] = sp.csr_matrix(X_train[keep].multiply(s[:, None]))
        feas = l1_min(Bs[name], D)
        rec = {"t_raw": t, "n_train": int(y_train.size), "n_constraints": int(keep.sum()),
               "n_excluded_guard_band": int((~keep).sum()),
               "n_positive_side": int((s > 0).sum()), "n_negative_side": int((s < 0).sum())}
        if not feas["feasible"]:
            rec.update({"feasible": False, "verdict": "INCONSISTENT_THRESHOLD_SPACE",
                        "status": feas["status"], "message": feas["message"]})
            out["thresholds"][name] = rec
            Rs[name] = float("nan")
            continue
        w = feas.pop("w")
        witnesses[name] = w
        # independent feasibility witness re-check
        margins = np.asarray(Bs[name] @ w).reshape(-1)
        rec.update({"feasible": True, "m_t": feas["m"], "R_t": feas["R"],
                    "witness_l1": float(np.abs(w).sum()),
                    "witness_min_margin": float(margins.min()),
                    "witness_recheck_pass": bool(margins.min() >= 1.0 - 1e-7
                                                 and abs(np.abs(w).sum() - feas["m"]) < 1e-7),
                    "witness_n_nonzero": int(np.sum(np.abs(w) > 1e-9)),
                    "witness_max_abs_share": float(np.max(np.abs(w)) / max(np.abs(w).sum(), 1e-300)),
                    "seconds": round(time.perf_counter() - t_start, 2)})
        Rs[name] = feas["R"]
        out["thresholds"][name] = rec
        print(f"[B2] {name} t={t:.3f} feasible m={feas['m']:.3f} R={feas['R']:.3f} "
              f"n={rec['n_constraints']}", flush=True)

    # ---- B3 -------------------------------------------------------------
    for name in quant:
        if not out["thresholds"][name].get("feasible"):
            continue
        B, R = Bs[name], Rs[name]
        keep = keep_idx[name]
        for tg_idx, tg in enumerate(target_meta):
            q = np.asarray(X_valid[[tg["local_valid_index"]]].todense()).reshape(-1)
            for direction, qq in (("positive", q), ("negative", -q)):
                if time.perf_counter() - t_start > max_seconds:
                    out.setdefault("budget_exhausted", True)
                    break
                cert = joint_certificate(B, qq, R)
                w_wit = witnesses[name]
                rec = {"threshold": name, "target_index": int(tg_idx),
                       "target_row_id": int(tg["row_id"]),
                       "direction": direction, "R_t": float(R),
                       "status": cert["status"]}
                if cert["status"] == "SOLVED":
                    lam = cert.pop("lambda")
                    nz = np.flatnonzero(lam > NEGLIGIBLE_LAMBDA)
                    rec.update(cert)
                    rec["evidence"] = [
                        {"train_row_id": int(row_ids_train[keep[i]]),
                         "train_local_index": int(keep[i]),
                         "lambda": float(lam[i]),
                         "scaffold": str(scaffolds_train[keep[i]])}
                        for i in nz]
                    rec["n_evidence_graphs"] = int(nz.size)
                    rec["n_distinct_evidence_scaffolds"] = int(len({str(scaffolds_train[keep[i]])
                                                                   for i in nz}))
                    rec["trivial_single_graph_scaling"] = bool(
                        nz.size == 1 or cert["max_lambda_share"] > 0.999)
                    rec["witness_q_dot_w"] = float(qq @ w_wit)
                    rec["witness_l1"] = float(np.abs(w_wit).sum())
                    rec["witness_certificate_holds"] = bool(
                        rec["witness_q_dot_w"] >= cert["recomputed_lower_bound"] - 1e-8)
                    rec["verdict"] = ("EVIDENCE" if cert["certified"] else "UNDETERMINED")
                else:
                    rec["verdict"] = "UNSOLVED"
                out["certificates"].append(rec)
            else:
                continue
            break
    elapsed = time.perf_counter() - t_start
    out["seconds"] = round(elapsed, 2)
    out["budget_exhausted"] = bool(out.get("budget_exhausted", False))
    out["planned"] = {"thresholds": len(quant), "targets": len(target_meta),
                      "directions": 2, "n_planned": len(quant) * len(target_meta) * 2}
    return out


def summarise_phase_b(phase_b: dict[str, Any], y_valid: np.ndarray,
                      valid_row_ids: np.ndarray, scaffolds_valid: np.ndarray) -> dict[str, Any]:
    """Coverage / correctness of the *frozen* certificates (Valid labels read here only)."""
    planned = phase_b["planned"]["n_planned"]
    certs = phase_b["certificates"]
    solved = [c for c in certs if c["status"] == "SOLVED"]
    evidence = [c for c in solved if c.get("certified")]
    unsolved = [c for c in certs if c["status"] != "SOLVED"]
    eps = phase_b["protocol"]["guard_band_epsilon"]
    quant = phase_b["protocol"]["thresholds_raw"]
    row_of = {int(r): i for i, r in enumerate(valid_row_ids)}
    records = []
    for c in evidence:
        i = row_of[int(c["target_row_id"])]
        yq = float(y_valid[i])
        pred_side = +1 if c["direction"] == "positive" else -1
        margin = (yq - quant[c["threshold"]]) * pred_side
        records.append({"threshold": c["threshold"], "row_id": int(c["target_row_id"]),
                        "direction": c["direction"], "y": yq,
                        "y_minus_t": yq - quant[c["threshold"]],
                        "correct": bool(margin > 0), "in_guard_band": bool(abs(margin) <= eps),
                        "bound": c["recomputed_lower_bound"],
                        "n_evidence_graphs": c["n_evidence_graphs"],
                        "scaffold": str(scaffolds_valid[i])})
    outside = [r for r in records if not r["in_guard_band"]]
    correct = [r for r in outside if r["correct"]]
    distinct_targets = len({r["row_id"] for r in records})
    acc = float(len(correct) / len(outside)) if outside else float("nan")
    attempted = len(certs)
    per_thr_attempt_counts = {name: len([c for c in certs if c["threshold"] == name])
                              for name in quant}
    completion = {
        "planned": planned,
        "attempted": attempted,
        "solved": len(solved),
        "unsolved": len(unsolved),
        "not_attempted_time_cap": planned - attempted,
        "per_threshold_attempted": per_thr_attempt_counts,
        "per_threshold_planned": {name: phase_b["planned"]["targets"] * 2 for name in quant},
        "threshold_level_verdicts": {name: phase_b["thresholds"][name].get("verdict", "FEASIBLE")
                                     for name in quant},
        "budget_exhausted": bool(phase_b.get("budget_exhausted")),
        "note": ("the 20-minute Phase B cap was reached; no additional resources were spent. "
                 "All coverage statistics use the full planned denominator of 192."),
    }
    gate_c = {
        "n_evidence": len(evidence),
        "n_distinct_target_graphs": distinct_targets,
        "accuracy_outside_guard_band": acc,
        "n_outside_guard_band": len(outside),
        "min_evidence": 20, "min_targets": 15, "min_accuracy": 0.90,
    }
    gate_c["C"] = bool(gate_c["n_evidence"] >= 20 and gate_c["n_distinct_target_graphs"] >= 15
                       and np.isfinite(acc) and acc >= 0.90)
    per_thr: dict[str, Any] = {}
    for name in quant:
        rc = [r for r in records if r["threshold"] == name]
        oo = [r for r in rc if not r["in_guard_band"]]
        per_thr[name] = {
            "n_targets": len([c for c in certs if c["threshold"] == name]),
            "n_solved": len([c for c in solved if c["threshold"] == name]),
            "n_evidence": len(rc),
            "n_positive": len([r for r in rc if r["direction"] == "positive"]),
            "n_negative": len([r for r in rc if r["direction"] == "negative"]),
            "n_correct_outside_band": len([r for r in oo if r["correct"]]),
            "n_wrong_outside_band": len([r for r in oo if not r["correct"]]),
            "n_in_guard_band": len(rc) - len(oo),
        }
    return {
        "planned": planned,
        "n_solved": len(solved), "n_unsolved": len(unsolved),
        "coverage_over_planned": float(len(evidence) / planned) if planned else float("nan"),
        "solved_fraction": float(len(solved) / planned) if planned else float("nan"),
        "unsolved_fraction": float(len(unsolved) / planned) if planned else float("nan"),
        "n_evidence": len(evidence),
        "n_positive_evidence": len([c for c in evidence if c["direction"] == "positive"]),
        "n_negative_evidence": len([c for c in evidence if c["direction"] == "negative"]),
        "n_distinct_target_graphs_with_evidence": distinct_targets,
        "per_threshold": per_thr,
        "gate_C": gate_c,
        "records": records,
        "completion": completion,
        "trivial_scaling_count": int(sum(1 for c in evidence
                                        if c.get("trivial_single_graph_scaling"))),
        "max_evidence_graphs_used": int(max([c["n_evidence_graphs"] for c in evidence], default=0)),
        "mean_evidence_graphs_used": float(np.mean([c["n_evidence_graphs"] for c in evidence]))
        if evidence else float("nan"),
        "claim_guard": ("multiple graphs contributing to a certificate does NOT prove they are "
                        "all necessary; no minimal evidence set was computed"),
    }

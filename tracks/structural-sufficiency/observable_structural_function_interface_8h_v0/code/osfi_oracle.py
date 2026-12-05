"""Branch B2: the real observable-function oracle screen (no deployment claim).

All quantities are computed from observed complete molecules only.  Nothing here
creates a label for an unobserved (C,S) combination and no frozen model is used
as a label source.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Sequence

import numpy as np

import osfi_common as C

MIN_FIT_CELLS = 20        # "support sufficient" non-reference structure type
MIN_CHECK_CELLS = 1
RIDGE_LAMBDA = 0.01
Q_STD_FLOOR = 0.05


def psi_np(q: np.ndarray, space: str) -> np.ndarray:
    if space == "linear":
        return q
    k = q.shape[1]
    cols = [q]
    for i in range(k):
        for j in range(i, k):
            cols.append((q[:, i] * q[:, j])[:, None])
    return np.concatenate(cols, axis=1)


def ridge_fit(z: np.ndarray, t: np.ndarray, lam: float = RIDGE_LAMBDA) -> dict[str, Any]:
    """Intercept-unpenalised ridge on ``MSE + lam*||w||^2`` (protocol 9.1).

    The objective is the mean squared error plus ``lam * ||w||^2`` over the
    standardised features only, so the normal equations carry ``n * lam``.
    """
    n, p = z.shape
    zbar = z.mean(0)
    tbar = float(t.mean())
    Zc = z - zbar
    tc = t - tbar
    A = Zc.T @ Zc + np.eye(p) * (lam * n)
    w = np.linalg.solve(A + 1e-12 * np.eye(p), Zc.T @ tc)
    intercept = tbar - float(zbar @ w)
    coef = np.concatenate([[intercept], w])
    return {"coef": coef, "n": int(n), "rank": int(np.linalg.matrix_rank(A))}


def ridge_predict(model: dict[str, Any], z: np.ndarray) -> np.ndarray:
    X = np.concatenate([np.ones((len(z), 1)), z], axis=1)
    return X @ model["coef"]


def panel_arrays(panel: dict[str, Any]) -> dict[str, Any]:
    samples = panel["samples"]
    ctx = np.asarray([s["context"] for s in samples], dtype=np.int64)
    sid = np.asarray([s["S_id"] for s in samples], dtype=np.int64)
    y = np.asarray([s["label"] for s in samples], dtype=np.float64)
    split = np.asarray([s["split"] for s in samples])
    is_ref = np.asarray([bool(s["is_reference"]) for s in samples])
    ridx = np.asarray([int(s["reference_index"]) for s in samples], dtype=np.int64)
    qid = np.asarray([int(s["q_id"]) for s in samples], dtype=np.int64)
    return {"ctx": ctx, "sid": sid, "y": y, "split": split, "is_ref": is_ref,
            "ref_index": ridx, "qid": qid, "ref_ids": [int(x) for x in panel["reference_S_ids"]]}


def build_q(arr: dict[str, Any], refs: Sequence[int], permute: np.ndarray | None = None) -> dict[str, Any]:
    """Per-context ``b*`` and ``q*`` from real reference-structure labels."""
    ctx = arr["ctx"]
    uniq_ctx = np.unique(ctx)
    pos = {int(c): i for i, c in enumerate(uniq_ctx.tolist())}
    ctx_index = np.asarray([pos[int(c)] for c in ctx.tolist()], dtype=np.int64)
    k = len(refs) - 1
    b = np.full(len(uniq_ctx), np.nan)
    q = np.full((len(uniq_ctx), k), np.nan)
    for j, sid in enumerate(refs):
        sel = arr["is_ref"] & (arr["sid"] == int(sid))
        if j == 0:
            b[ctx_index[sel]] = arr["y"][sel]
        else:
            q[ctx_index[sel], j - 1] = arr["y"][sel]
    q = q - b[:, None]
    ok = np.isfinite(b) & np.all(np.isfinite(q), axis=1)
    if permute is not None:
        q = q[permute]
    return {"ctx": uniq_ctx, "ctx_index": ctx_index, "b": b, "q": q, "ok": ok}


def group_permutation(ctx_ids: np.ndarray, qid: np.ndarray, split: np.ndarray,
                      ok: np.ndarray, salt: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Cyclic within-(split, q_id) permutation of the real q vectors."""
    perm = np.arange(len(ctx_ids))
    changed = np.zeros(len(ctx_ids), dtype=bool)
    groups: dict[tuple[str, int], list[int]] = {}
    for i, c in enumerate(ctx_ids.tolist()):
        if not ok[i]:
            continue
        groups.setdefault((str(split[i]), int(qid[i])), []).append(i)
    for (sp, qq), members in groups.items():
        if len(members) < 2:
            continue
        h = int(hashlib.sha256(f"{salt}|{sp}|{qq}".encode()).hexdigest()[:8], 16)
        shift = 1 + h % (len(members) - 1)
        order = sorted(members, key=lambda i: hashlib.sha256(
            f"{salt}|{int(ctx_ids[i])}".encode()).hexdigest())
        rolled = order[shift:] + order[:shift]
        for src, dst in zip(rolled, order):
            perm[dst] = src
            changed[dst] = True
    return perm, {"fraction_changed": float(changed[ok].mean()) if ok.any() else 0.0,
                  "n_changed": int(changed.sum()), "n_groups": len(groups)}


def _cell_masks(arr: dict[str, Any], qref: dict[str, Any], split: str) -> dict[str, np.ndarray]:
    cell_ok = qref["ok"][qref["ctx_index"]]
    return {"split": arr["split"] == split, "nonref": ~arr["is_ref"], "cell_ok": cell_ok}


def evaluate_oracle(arr: dict[str, Any], qref: dict[str, Any], qmodel: dict[str, Any],
                    split: str, supported: set[int], std_fit: float) -> dict[str, Any]:
    m = _cell_masks(arr, qref, split)
    base = m["split"] & m["nonref"] & m["cell_ok"]
    rows = {"ZERO": None}
    y = arr["y"]
    ctx_index = qref["ctx_index"]
    b = qref["b"]
    q = qref["q"]
    d_true = y - b[ctx_index]
    z_ctx = (q - qmodel["q_mean"]) / qmodel["q_std"]
    z = z_ctx[ctx_index]
    z_null = None
    if qmodel.get("q_null") is not None:
        z_null = ((qmodel["q_null"] - qmodel["q_mean"]) / qmodel["q_std"])[ctx_index]
    preds: dict[str, np.ndarray] = {name: np.zeros(len(y)) for name in
                                    ("ZERO", "PAIR", "PAIR_Q", "ORACLE_LINEAR", "ORACLE_QUAD", "ORACLE_NULL")}
    for sid, entry in qmodel["per_S"].items():
        sel = arr["sid"] == int(sid)
        if entry["control"]["pair_median"] is not None:
            preds["PAIR"][sel] = entry["control"]["pair_median"]
        for space in ("linear", "quadratic"):
            sub = entry.get(space)
            if sub is not None:
                zz = psi_np(z[sel], space)
                preds["ORACLE_QUAD" if space == "quadratic" else "ORACLE_LINEAR"][sel] = ridge_predict(sub["model"], zz)
            if sub is not None and sub.get("null") is not None and z_null is not None:
                zzn = psi_np(z_null[sel], space)
                preds["ORACLE_NULL"][sel] = ridge_predict(sub["null"]["model"], zzn)
    # PAIR_Q is a per-(S,q_id) shrunk median
    for sid, table in qmodel["pair_q"].items():
        sel = arr["sid"] == int(sid)
        idx = np.searchsorted(table["q_id"], arr["qid"][sel])
        idx = np.clip(idx, 0, max(0, len(table["values"]) - 1))
        vals = table["values"][idx]
        match = table["q_id"][idx] == arr["qid"][sel] if len(table["values"]) else np.zeros(sel.sum(), bool)
        preds["PAIR_Q"][sel] = np.where(match, vals, preds["PAIR"][sel])

    out: dict[str, Any] = {"split": split, "n_cells": int(base.sum())}
    keep = base & np.isin(arr["sid"], np.asarray(sorted(supported)))
    out["n_supported_cells"] = int(keep.sum())
    for name, p in preds.items():
        err = np.abs(d_true - p)
        sub = keep
        if sub.sum() == 0:
            out[name] = {"mae": float("nan"), "n": 0}
            continue
        macro = C.boot_ci_groups(err[sub], arr["sid"][sub])
        ctxm = C.boot_ci_groups(err[sub], ctx_index[sub])
        out[name] = {
            "mae": C.mae(d_true[sub], p[sub]),
            "rmse": C.rmse(d_true[sub], p[sub]),
            "macro_over_S": macro,
            "context_equal": ctxm,
            "n": int(sub.sum()),
            "corr": C.pearson(d_true[sub], p[sub]),
            "direction": C.direction_accuracy(d_true[sub], p[sub], floor=0.10),
            "amplitude_ratio": C.amplitude_ratio(d_true[sub], p[sub]),
        }
    # per-S table
    per_s = []
    for sid in sorted(supported):
        sel = keep & (arr["sid"] == sid)
        if sel.sum() == 0:
            continue
        rec = {"S_id": int(sid), "n": int(sel.sum())}
        for name, p in preds.items():
            rec[f"mae_{name}"] = C.mae(d_true[sel], p[sel])
        per_s.append(rec)
    out["per_S"] = per_s
    out["preds"] = {k: v[keep] for k, v in preds.items()}
    out["truth"] = d_true[keep]
    out["sid_keep"] = arr["sid"][keep]
    return out


def fit_oracle(panel: dict[str, Any], use_check: bool = False) -> dict[str, Any]:
    """Fit all oracle variants on Fit; evaluate on Monitor (and Check if asked)."""
    arr = panel_arrays(panel)
    refs = arr["ref_ids"]
    k = len(refs) - 1
    qref = build_q(arr, refs)
    fit = arr["split"] == "fit"
    std_fit = float(arr["y"][fit].std())
    if not np.isfinite(std_fit) or std_fit <= 0:
        raise RuntimeError("degenerate Fit label scale")

    # real q statistics on Fit (numerical standardisation only)
    ctx_split = np.full(len(qref["ctx"]), "", dtype=object)
    ctx_split[qref["ctx_index"]] = arr["split"]
    fit_ctx = (ctx_split == "fit") & qref["ok"]
    q_mean = qref["q"][fit_ctx].mean(0)
    q_std = np.maximum(qref["q"][fit_ctx].std(0), Q_STD_FLOOR)
    qmodel = {"q_mean": q_mean, "q_std": q_std}

    # per-S fit support from Fit cells
    nonref_ids = sorted({int(s) for s in arr["sid"][~arr["is_ref"]].tolist()})
    cell_ok = qref["ok"][qref["ctx_index"]]
    per_S: dict[int, Any] = {}
    pair_q_tables: dict[int, Any] = {}
    for sid in nonref_ids:
        sel = fit & (arr["sid"] == sid) & (~arr["is_ref"]) & cell_ok
        d = arr["y"][sel] - qref["b"][qref["ctx_index"][sel]]
        rec: dict[str, Any] = {
            "n_fit": int(sel.sum()),
            "control": {"pair_median": float(np.median(d)) if sel.sum() else None},
        }
        # PAIR_Q per (S, q_id) median with n/(n+10) shrinkage
        if sel.sum():
            qq = arr["qid"][sel]
            uniq_q = np.unique(qq)
            vals = []
            for q_ in uniq_q.tolist():
                sub = d[qq == q_]
                n = len(sub)
                if n:
                    vals.append((1 - n / (n + 10.0)) * rec["control"]["pair_median"] + (n / (n + 10.0)) * float(np.median(sub)))
                else:
                    vals.append(rec["control"]["pair_median"])
            pair_q_tables[int(sid)] = {"q_id": uniq_q, "values": np.asarray(vals, dtype=np.float64)}
        # supported only if there is enough Fit support
        if sel.sum() >= MIN_FIT_CELLS and len(np.unique(d)) > 1:
            z = (qref["q"][qref["ctx_index"][sel]] - q_mean) / q_std
            for space in ("linear", "quadratic"):
                zz = psi_np(z, space)
                model = ridge_fit(zz, d / std_fit)
                rec[space] = {"model": model, "dim": int(zz.shape[1]),
                              "fit_cells": int(sel.sum())}
        per_S[int(sid)] = rec
    qmodel["per_S"] = per_S
    qmodel["pair_q"] = pair_q_tables

    supported = {sid for sid, r in per_S.items() if r["n_fit"] >= MIN_FIT_CELLS}

    # NULL control: permuted q, refit on Fit, same S support
    perm, perm_stats = group_permutation(qref["ctx"], arr["qid"], np.asarray(ctx_split), qref["ok"],
                                         "osfi-v0/null")
    q_null = qref["q"][perm]
    qmodel["q_null"] = q_null
    qmodel["null_ok"] = qref["ok"][perm]
    for sid, rec in per_S.items():
        sel = fit & (arr["sid"] == sid) & (~arr["is_ref"]) & qmodel["null_ok"][qref["ctx_index"]]
        if sel.sum() < MIN_FIT_CELLS:
            continue
        d = arr["y"][sel] - qref["b"][qref["ctx_index"][sel]]
        z = (q_null[qref["ctx_index"][sel]] - q_mean) / q_std
        for space in ("linear", "quadratic"):
            if rec.get(space) is None:
                continue
            zz = psi_np(z, space)
            rec[space]["null"] = {"model": ridge_fit(zz, d / std_fit), "dim": int(zz.shape[1])}

    monitor = evaluate_oracle(arr, qref, qmodel, "monitor", supported, std_fit)
    result = {
        "k_ref": int(k), "n_references": len(refs), "reference_S_ids": refs,
        "label_std_fit": std_fit, "q_mean": q_mean.tolist(), "q_std": q_std.tolist(),
        "q_covariance_eigenvalues": np.linalg.eigvalsh(np.cov(qref["q"][fit_ctx].T)).tolist(),
        "q_support": {"fit_contexts": int(fit_ctx.sum())},
        "null": perm_stats,
        "supported_S": sorted(int(s) for s in supported),
        "n_supported_S": int(len(supported)),
        "n_nonref_S": int(len(nonref_ids)),
        "per_S_support": {str(k_): {"n_fit": v["n_fit"], "supported": bool(v["n_fit"] >= MIN_FIT_CELLS)}
                          for k_, v in sorted(per_S.items())},
        "monitor": monitor,
        "per_S_fit": {str(k_): {"n_fit": v["n_fit"], "coef_linear": None if v.get("linear") is None else
                                v["linear"]["model"]["coef"].tolist(),
                                "coef_quad": None if v.get("quadratic") is None else
                                v["quadratic"]["model"]["coef"].tolist()}
                      for k_, v in sorted(per_S.items())},
    }
    if use_check:
        result["check"] = evaluate_oracle(arr, qref, qmodel, "check", supported, std_fit)
    result["decision"] = decide_monitor(result)
    return result


def decide_monitor(res: dict[str, Any]) -> dict[str, Any]:
    mon = res["monitor"]
    pair = mon["PAIR"]["macro_over_S"]["macro"]
    pair_q = mon["PAIR_Q"]["macro_over_S"]["macro"]
    control_name = "PAIR" if pair <= pair_q else "PAIR_Q"
    out: dict[str, Any] = {"selected_direct_control": control_name,
                           "control_macro": float(min(pair, pair_q))}
    control = mon[control_name]["macro_over_S"]["macro"]
    ctl_ctx = mon[control_name]["context_equal"]["macro"]
    chosen = None
    for space in ("linear", "quadratic"):
        key = "ORACLE_QUAD" if space == "quadratic" else "ORACLE_LINEAR"
        if key not in mon:
            continue
        mac = mon[key]["macro_over_S"]["macro"]
        rel = (control - mac) / control if control > 0 else float("nan")
        absg = control - mac
        ctxg = mon[key]["context_equal"]["macro"]
        null = mon.get("ORACLE_NULL", {}).get("macro_over_S", {}).get("macro", float("nan"))
        null_ok = (not np.isfinite(null)) or bool(res["null"]["fraction_changed"] < 0.30) or bool(mac < null)
        eig = np.asarray(res["q_covariance_eigenvalues"], dtype=np.float64)
        nondeg = bool(eig.size > 0 and np.all(eig > 1e-6))
        rec = {"space": space, "macro": float(mac), "relative_gain": float(rel),
               "absolute_gain": float(absg),
               "context_equal": float(ctxg), "control_context_equal": float(ctl_ctx),
               "null_macro": float(null) if np.isfinite(null) else None,
               "null_low_coverage": bool(res["null"]["fraction_changed"] < 0.30),
               "null_ok": bool(null_ok), "q_nondegenerate": nondeg,
               "pass": bool(rel >= 0.10 and absg >= 0.020 and ctxg < ctl_ctx and null_ok and nondeg)}
        out[space] = rec
        if chosen is None and rec["pass"]:
            chosen = space
    out["selected_space"] = chosen
    out["verdict"] = (f"OBSERVABLE_RESPONSE_SPACE_SUPPORTED:{chosen}" if chosen
                      else "NO_SUPPORTED_OBSERVABLE_FUNCTION_SPACE")
    return out

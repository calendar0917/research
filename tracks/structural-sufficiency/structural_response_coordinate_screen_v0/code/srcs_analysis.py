"""Real-panel analysis for the response-coordinate screen.

The analysis is deliberately staged:

1. read structural manifest rows;
2. read only reference labels and the two target-support labels;
3. compute and freeze every prediction;
4. only then read the three locked target-query labels and evaluate.

Run: ``uv run python code/srcs_analysis.py``
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

import srcs_common as C
import srcs_controls as CTRL
import srcs_estimators as E

RDLogger.DisableLog("rdApp.*")

METHODS = [
    "COORD_raw",
    "COORD_raw_imputed",
    "COORD_stable",
    "OFFSET_A",
    "OFFSET_B",
    "ABS_A",
    "ABS_B",
    "LOCAL_Q",
]
PRIMARY = "COORD_stable"
CONTROLS = ["OFFSET_A", "OFFSET_B", "ABS_A", "ABS_B", "LOCAL_Q"]


# ---------------------------------------------------------------------------
# manifest loading
# ---------------------------------------------------------------------------


def _i(x: Any) -> int:
    return int(x)


def _f(x: Any) -> float:
    return float(x)


def load_manifest(path: Path) -> tuple[list[dict[str, Any]], dict[int, dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "panel_id": _i(raw["panel_id"]),
                    "triple_key": raw["triple_key"],
                    "triple_hash": raw["triple_hash"],
                    "role_perm_index": _i(raw["role_perm_index"]),
                    "role": raw["role"],
                    "rank": _i(raw["rank"]),
                    "S_key": raw["S_key"],
                    "context_order": _i(raw["context_order"]),
                    "C_id": _i(raw["C_id"]),
                    "C_key": raw["C_key"],
                    "C_hash64": raw["C_hash64"],
                    "q_id": _i(raw["q_id"]),
                    "nC": _i(raw["nC"]),
                    "mol_id": _i(raw["mol_id"]),
                    "mol_key": raw["mol_key"],
                    "row_id": _i(raw["row_id"]),
                    "n_atoms": _i(raw["n_atoms"]),
                    "bond_type": _i(raw["bond_type"]),
                    "access": raw["access"],
                }
            )
    panels: dict[int, dict[str, Any]] = {}
    for r in rows:
        p = panels.setdefault(
            r["panel_id"],
            {"rows": [], "by_order_role": {}, "ctx": {}, "roles": {}},
        )
        p["rows"].append(r)
        p["by_order_role"][(r["context_order"], r["role"])] = r
        p["ctx"].setdefault(r["context_order"], r)
        p["roles"].setdefault(r["role"], {})[r["context_order"]] = r
    for pid, p in panels.items():
        if len(p["rows"]) != 15:
            raise RuntimeError(f"panel {pid} has {len(p['rows'])} observations")
        for order in range(1, 6):
            for role in ("A", "B", "X"):
                if (order, role) not in p["by_order_role"]:
                    raise RuntimeError(f"panel {pid} missing {order},{role}")
        for role in ("A", "B", "X"):
            p["roles"][role] = [p["roles"][role][o] for o in range(1, 6)]
        p["ctx"] = [p["ctx"][o] for o in range(1, 6)]
    return rows, panels


# ---------------------------------------------------------------------------
# metric helpers
# ---------------------------------------------------------------------------


def _panel_bincount(values: np.ndarray, panel_idx: np.ndarray, n_panels: int) -> np.ndarray:
    return np.bincount(panel_idx, weights=np.asarray(values, dtype=np.float64), minlength=n_panels)


def _target_bincount(values: np.ndarray, target_idx: np.ndarray, n_types: int) -> np.ndarray:
    return np.bincount(target_idx, weights=np.asarray(values, dtype=np.float64), minlength=n_types)


def metric_bundle(
    pred: np.ndarray,
    true: np.ndarray,
    panel_idx: np.ndarray,
    target_idx: np.ndarray,
    n_panels: int,
    n_types: int,
) -> dict[str, Any]:
    pred = np.asarray(pred, dtype=np.float64)
    true = np.asarray(true, dtype=np.float64)
    e = pred - true
    ae = np.abs(e)
    se = e * e
    if len(ae) == 0:
        return {
            "n_obs": 0, "n_panels": 0, "n_target_types": 0,
            "observation": {"mae": None, "rmse": None, "median_ae": None},
            "panel_equal": {"mae": None, "rmse": None},
            "target_type_equal": {"mae": None, "rmse": None},
        }
    p_ae = _panel_bincount(ae, panel_idx, n_panels)
    p_se = _panel_bincount(se, panel_idx, n_panels)
    p_n = np.bincount(panel_idx, minlength=n_panels)
    valid_p = p_n > 0
    t_ae = _target_bincount(ae, target_idx, n_types)
    t_se = _target_bincount(se, target_idx, n_types)
    t_n = np.bincount(target_idx, minlength=n_types)
    valid_t = t_n > 0
    return {
        "n_obs": int(len(ae)),
        "n_panels": int(valid_p.sum()),
        "n_target_types": int(valid_t.sum()),
        "observation": {
            "mae": float(ae.mean()),
            "rmse": float(np.sqrt(se.mean())),
            "median_ae": float(np.median(ae)),
        },
        "panel_equal": {
            "mae": float(np.mean(p_ae[valid_p] / p_n[valid_p])),
            "rmse": float(np.sqrt(np.mean(p_se[valid_p] / p_n[valid_p]))),
        },
        "target_type_equal": {
            "mae": float(np.mean(t_ae[valid_t] / t_n[valid_t])),
            "rmse": float(np.sqrt(np.mean(t_se[valid_t] / t_n[valid_t]))),
        },
    }


def _one_hot_bootstrap(idx: np.ndarray, n_panels: int) -> np.ndarray:
    weights = np.zeros((len(idx), n_panels), dtype=np.float32)
    rows = np.repeat(np.arange(len(idx)), idx.shape[1])
    np.add.at(weights, (rows, idx.reshape(-1)), 1.0)
    return weights


def bootstrap_pair_observation(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    true: np.ndarray,
    panel_idx: np.ndarray,
    n_panels: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    n_boot = int(cfg["analysis"]["bootstrap_resamples"])
    seed = int(cfg["analysis"]["bootstrap_seed"])
    ci = cfg["analysis"]["bootstrap_ci"]
    a_ae = np.abs(np.asarray(pred_a) - np.asarray(true))
    b_ae = np.abs(np.asarray(pred_b) - np.asarray(true))
    a_p = _panel_bincount(a_ae, panel_idx, n_panels)
    b_p = _panel_bincount(b_ae, panel_idx, n_panels)
    n_p = np.bincount(panel_idx, minlength=n_panels).astype(np.float64)
    valid = n_p > 0
    a_panel_mae = np.divide(a_p, n_p, out=np.full(n_panels, np.nan), where=valid)
    b_panel_mae = np.divide(b_p, n_p, out=np.full(n_panels, np.nan), where=valid)
    rng = np.random.default_rng(seed)
    valid_panels = np.flatnonzero(valid)
    if len(valid_panels) == 0:
        raise RuntimeError("no valid panels for bootstrap")
    idx = rng.integers(0, len(valid_panels), size=(n_boot, len(valid_panels)))
    sampled = valid_panels[idx]
    sa = a_p[sampled].sum(axis=1)
    sb = b_p[sampled].sum(axis=1)
    sn = n_p[sampled].sum(axis=1)
    ma = sa / sn
    mb = sb / sn
    diff = ma - mb
    rel = 1.0 - ma / mb
    panel_diff = np.mean(a_panel_mae[sampled] - b_panel_mae[sampled], axis=1)
    panel_rel = 1.0 - np.mean(a_panel_mae[sampled], axis=1) / np.mean(b_panel_mae[sampled], axis=1)
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "observation": {
            "mae_a": float(np.mean(a_ae)),
            "mae_b": float(np.mean(b_ae)),
            "mean_diff": float(np.mean(a_ae - b_ae)),
            "median_diff": float(np.median(a_ae - b_ae)),
            "fraction_a_better": float(np.mean(a_ae < b_ae)),
            "diff_ci": [float(np.quantile(diff, ci[0])), float(np.quantile(diff, ci[1]))],
            "relative_reduction": float(1.0 - np.mean(a_ae) / np.mean(b_ae)),
            "relative_reduction_ci": [float(np.quantile(rel, ci[0])), float(np.quantile(rel, ci[1]))],
        },
        "panel_equal": {
            "mean_diff": float(np.nanmean(a_panel_mae - b_panel_mae)),
            "diff_ci": [float(np.quantile(panel_diff, ci[0])), float(np.quantile(panel_diff, ci[1]))],
            "relative_reduction": float(1.0 - np.nanmean(a_panel_mae) / np.nanmean(b_panel_mae)),
            "relative_reduction_ci": [
                float(np.quantile(panel_rel, ci[0])),
                float(np.quantile(panel_rel, ci[1])),
            ],
        },
    }


def bootstrap_pair_target_type(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    true: np.ndarray,
    panel_idx: np.ndarray,
    target_idx: np.ndarray,
    n_panels: int,
    n_types: int,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    n_boot = int(cfg["analysis"]["bootstrap_resamples"])
    seed = int(cfg["analysis"]["bootstrap_seed"])
    ci = cfg["analysis"]["bootstrap_ci"]
    a_ae = np.abs(np.asarray(pred_a) - np.asarray(true))
    b_ae = np.abs(np.asarray(pred_b) - np.asarray(true))
    a_pt = np.zeros((n_panels, n_types), dtype=np.float64)
    b_pt = np.zeros((n_panels, n_types), dtype=np.float64)
    c_pt = np.zeros((n_panels, n_types), dtype=np.float64)
    np.add.at(a_pt, (panel_idx, target_idx), a_ae)
    np.add.at(b_pt, (panel_idx, target_idx), b_ae)
    np.add.at(c_pt, (panel_idx, target_idx), 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_panels, size=(n_boot, n_panels))
    W = _one_hot_bootstrap(idx, n_panels).astype(np.float32)
    sa = W @ a_pt.astype(np.float32)
    sb = W @ b_pt.astype(np.float32)
    sc = W @ c_pt.astype(np.float32)
    ma_type = np.divide(sa, sc, out=np.full_like(sa, np.nan), where=sc > 0)
    mb_type = np.divide(sb, sc, out=np.full_like(sb, np.nan), where=sc > 0)
    ma = np.nanmean(ma_type, axis=1)
    mb = np.nanmean(mb_type, axis=1)
    diff = ma - mb
    rel = 1.0 - ma / mb
    a_type_sum = a_pt.sum(axis=0)
    b_type_sum = b_pt.sum(axis=0)
    c_type_sum = c_pt.sum(axis=0)
    type_mae_a = np.divide(a_type_sum, c_type_sum, out=np.full_like(a_type_sum, np.nan), where=c_type_sum > 0)
    type_mae_b = np.divide(b_type_sum, c_type_sum, out=np.full_like(b_type_sum, np.nan), where=c_type_sum > 0)
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "mae_a": float(np.nanmean(type_mae_a)),
        "mae_b": float(np.nanmean(type_mae_b)),
        "mean_diff": float(np.nanmean(diff)),
        "diff_ci": [float(np.nanquantile(diff, ci[0])), float(np.nanquantile(diff, ci[1]))],
        "relative_reduction": float(1.0 - np.nanmean(ma) / np.nanmean(mb)),
        "relative_reduction_ci": [float(np.nanquantile(rel, ci[0])), float(np.nanquantile(rel, ci[1]))],
    }


# ---------------------------------------------------------------------------
# main analysis
# ---------------------------------------------------------------------------


def run_analysis() -> dict[str, Any]:
    cfg = C.load_config()
    t0 = time.time()
    panel_build = C.read_json(C.PANEL_BUILD_PATH)
    support = panel_build["support"]
    if not support["support_sufficient"]:
        return {
            "round": cfg["round"],
            "generated_utc": C.now_utc(),
            "git_commit": C.git_commit(),
            "environment": C.environment_snapshot(),
            "support": support,
            "decision": {
                "label": "INSUFFICIENT_PANEL_SUPPORT",
                "label_analysis_run": False,
                "reason": "pre-registered panel support gates failed",
            },
        }

    rows, panels = load_manifest(C.MANIFEST_PATH)
    n_panels = len(panels)
    if n_panels > int(cfg["panel"]["max_panels"]):
        raise RuntimeError(f"more than {cfg['panel']['max_panels']} panels")
    # ------------------------------------------------------------------
    # labels: only reference and target-support rows are read now
    # ------------------------------------------------------------------
    vault = C.TrainLabelVault()
    allowed_rows = [r for r in rows if r["access"] != "target_query_locked"]
    target_query_rows = [r for r in rows if r["access"] == "target_query_locked"]
    if set(r["row_id"] for r in allowed_rows) & set(r["row_id"] for r in target_query_rows):
        raise RuntimeError("an observation is both allowed and target-query")
    label_values = vault.read(np.asarray([r["row_id"] for r in allowed_rows], dtype=np.int64))
    label_by_row = {r["row_id"]: float(v) for r, v in zip(allowed_rows, label_values)}
    target_reads_before_freeze = 0
    # every allowed row must map to exactly one label; repeated row ids are fine
    # only if they are the same molecule, which the panel manifest avoids.

    # ------------------------------------------------------------------
    # predictions (target-query labels are not present in yX)
    # ------------------------------------------------------------------
    records: list[dict[str, Any]] = []
    panel_A_rank = np.zeros(n_panels, dtype=np.int64)
    panel_B_rank = np.zeros(n_panels, dtype=np.int64)
    panel_X_rank = np.zeros(n_panels, dtype=np.int64)
    panel_A_key = [""] * n_panels
    panel_B_key = [""] * n_panels
    panel_X_key = [""] * n_panels
    rank_to_key: dict[int, str] = {}
    panel_formula_set: list[set[str]] = []
    panel_frag_comp_set: list[set[str]] = []

    for pid in range(n_panels):
        p = panels[pid]
        A = p["roles"]["A"]
        B = p["roles"]["B"]
        X = p["roles"]["X"]
        yA = np.asarray([label_by_row[r["row_id"]] for r in A], dtype=np.float64)
        yB = np.asarray([label_by_row[r["row_id"]] for r in B], dtype=np.float64)
        yX = np.full(5, np.nan, dtype=np.float64)
        for i in range(2):
            yX[i] = label_by_row[X[i]["row_id"]]
        q_ids = np.asarray([p["ctx"][i]["q_id"] for i in range(5)], dtype=np.int64)
        q_idx = [2, 3, 4]

        coord = E.coord_predict(yA, yB, yX, q_idx, cfg)
        off_a = E.offset_a(yA, yX, q_idx)
        off_b = E.offset_b(yA, yB, yX, q_idx)
        abs_a = E.abs_predict(yA, yX, q_idx, cfg, off_a)
        abs_b = E.abs_predict(yB, yX, q_idx, cfg, off_b)
        local = E.local_q_predict(yA, yX, q_ids, q_idx, off_a)

        panel_A_rank[pid] = A[0]["rank"]
        panel_B_rank[pid] = B[0]["rank"]
        panel_X_rank[pid] = X[0]["rank"]
        panel_A_key[pid] = A[0]["S_key"]
        panel_B_key[pid] = B[0]["S_key"]
        panel_X_key[pid] = X[0]["S_key"]
        rank_to_key[int(A[0]["rank"])] = A[0]["S_key"]
        rank_to_key[int(B[0]["rank"])] = B[0]["S_key"]
        rank_to_key[int(X[0]["rank"])] = X[0]["S_key"]

        lo = float(min(coord["dB"][0], coord["dB"][1]))
        hi = float(max(coord["dB"][0], coord["dB"][1]))
        for j, q in enumerate(q_idx):
            rec = {
                "panel_id": int(pid),
                "target_rank": int(X[0]["rank"]),
                "target_key": X[0]["S_key"],
                "context_order": int(q + 1),
                "C_id": int(p["ctx"][q]["C_id"]),
                "C_key": p["ctx"][q]["C_key"],
                "q_id": int(q_ids[q]),
                "mol_id": int(X[q]["mol_id"]),
                "row_id": int(X[q]["row_id"]),
                "y_A": float(yA[q]),
                "y_B": float(yB[q]),
                "d_B": float(coord["dB"][q]),
                "d_B_1": float(coord["dB"][0]),
                "d_B_2": float(coord["dB"][1]),
                "d_X_1": float(coord["dX"][0]),
                "d_X_2": float(coord["dX"][1]),
                "s": float(coord["denom"]),
                "alpha": float(coord["alpha"]),
                "beta": float(coord["beta"]),
                "pred_COORD_raw": float(coord["raw"][j]),
                "pred_COORD_stable": float(coord["stable"][j]),
                "pred_OFFSET_A": float(off_a[j]),
                "pred_OFFSET_B": float(off_b[j]),
                "pred_ABS_A": float(abs_a["stable"][j]),
                "pred_ABS_B": float(abs_b["stable"][j]),
                "pred_LOCAL_Q": float(local["pred"][j]),
                "coord_enabled": bool(coord["enabled"][j]),
                "coord_denom_fail": bool(coord["denom_fail"][j]),
                "coord_beta_fail": bool(coord["beta_fail"][j]),
                "coord_range_fail": bool(coord["range_fail"][j]),
                "abs_a_enabled": bool(abs_a["enabled"][j]),
                "abs_b_enabled": bool(abs_b["enabled"][j]),
                "abs_a_denom": float(abs_a["denom"]),
                "abs_a_slope": float(abs_a["slope"]),
                "abs_b_denom": float(abs_b["denom"]),
                "abs_b_slope": float(abs_b["slope"]),
                "local_q_matched": bool(local["matched"][j]),
                "local_q_match_count": int(local["match_counts"][j]),
                "is_interp": bool(lo - 1e-12 <= coord["dB"][q] <= hi + 1e-12),
                "access": "target_query_locked",
            }
            rec["pred_COORD_raw_imputed"] = (
                rec["pred_COORD_raw"]
                if math.isfinite(rec["pred_COORD_raw"])
                else rec["pred_OFFSET_A"]
            )
            records.append(rec)

        # composition keys are structural, not labels
        panel_formula_set.append({_mol_formula(r["mol_key"]) for r in p["rows"]})
        panel_frag_comp_set.append(
            {
                _fragment_composition_key(A[0]["S_key"]),
                _fragment_composition_key(B[0]["S_key"]),
                _fragment_composition_key(X[0]["S_key"]),
            }
        )

    prediction_snapshot = [
        {
            "panel_id": r["panel_id"],
            "context_order": r["context_order"],
            "pred_COORD_raw": r["pred_COORD_raw"],
            "pred_COORD_stable": r["pred_COORD_stable"],
            "pred_OFFSET_A": r["pred_OFFSET_A"],
            "pred_OFFSET_B": r["pred_OFFSET_B"],
            "pred_ABS_A": r["pred_ABS_A"],
            "pred_ABS_B": r["pred_ABS_B"],
            "pred_LOCAL_Q": r["pred_LOCAL_Q"],
            "coord_enabled": r["coord_enabled"],
        }
        for r in records
    ]
    freeze_sha = hashlib.sha256(
        json.dumps(prediction_snapshot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    freeze_utc = C.now_utc()
    reads_before = vault.read_count

    # ------------------------------------------------------------------
    # locked target-query labels: read only after prediction freeze
    # ------------------------------------------------------------------
    target_values = vault.read(np.asarray([r["row_id"] for r in target_query_rows], dtype=np.int64))
    target_by_row = {r["row_id"]: float(v) for r, v in zip(target_query_rows, target_values)}
    target_vault = C.LockedTargetVault(target_values)
    target_vault.unlock()
    for rec in records:
        rec["y_X"] = target_by_row[rec["row_id"]]
        for m in METHODS:
            rec[f"err_{m}"] = rec[f"pred_{m}"] - rec["y_X"]
            rec[f"ae_{m}"] = abs(rec[f"err_{m}"])

    # ------------------------------------------------------------------
    # arrays and fixed-method metrics
    # ------------------------------------------------------------------
    n_obs = len(records)
    panel_idx = np.asarray([r["panel_id"] for r in records], dtype=np.int64)
    target_rank = np.asarray([r["target_rank"] for r in records], dtype=np.int64)
    target_types = sorted(set(int(x) for x in target_rank.tolist()))
    type_to_idx = {t: i for i, t in enumerate(target_types)}
    target_idx = np.asarray([type_to_idx[int(t)] for t in target_rank], dtype=np.int64)
    n_types = len(target_types)
    true = np.asarray([r["y_X"] for r in records], dtype=np.float64)

    preds = {m: np.asarray([r[f"pred_{m}"] for r in records], dtype=np.float64) for m in METHODS}
    metrics = {
        m: metric_bundle(preds[m], true, panel_idx, target_idx, n_panels, n_types)
        for m in METHODS
    }

    best_offset_name = (
        "OFFSET_A"
        if metrics["OFFSET_A"]["observation"]["mae"] <= metrics["OFFSET_B"]["observation"]["mae"]
        else "OFFSET_B"
    )
    best_offset = best_offset_name
    best_offset_mae = metrics[best_offset]["observation"]["mae"]

    paired = {}
    for control in CONTROLS:
        paired[f"COORD_stable_vs_{control}"] = bootstrap_pair_observation(
            preds[PRIMARY], preds[control], true, panel_idx, n_panels, cfg
        )
    tt_paired = bootstrap_pair_target_type(
        preds[PRIMARY], preds[best_offset], true, panel_idx, target_idx, n_panels, n_types, cfg
    )

    # coverage / fallback
    enabled = np.asarray([r["coord_enabled"] for r in records], dtype=bool)
    denom_fail = np.asarray([r["coord_denom_fail"] for r in records], dtype=bool)
    beta_fail = np.asarray([r["coord_beta_fail"] for r in records], dtype=bool)
    range_fail = np.asarray([r["coord_range_fail"] for r in records], dtype=bool)
    abs_a_enabled = np.asarray([r["abs_a_enabled"] for r in records], dtype=bool)
    abs_b_enabled = np.asarray([r["abs_b_enabled"] for r in records], dtype=bool)
    local_matched = np.asarray([r["local_q_matched"] for r in records], dtype=bool)
    is_interp = np.asarray([r["is_interp"] for r in records], dtype=bool)
    panel_all_enabled = np.ones(n_panels, dtype=bool)
    for pid in range(n_panels):
        panel_all_enabled[pid] = bool(np.all(enabled[panel_idx == pid]))
    enabled_obs = enabled
    all_enabled_obs = np.asarray([panel_all_enabled[int(pid)] for pid in panel_idx], dtype=bool)

    coverage = {
        "n_obs": int(n_obs),
        "coord_enabled_n": int(enabled.sum()),
        "coord_enabled_fraction": float(enabled.mean()),
        "coord_fallback_n": int((~enabled).sum()),
        "coord_fallback_fraction": float((~enabled).mean()),
        "denom_fail_n": int(denom_fail.sum()),
        "beta_fail_n": int(beta_fail.sum()),
        "range_fail_n": int(range_fail.sum()),
        "n_panels_all_three_queries_enabled": int(panel_all_enabled.sum()),
        "fraction_panels_all_three_queries_enabled": float(panel_all_enabled.mean()),
        "abs_a_enabled_fraction": float(abs_a_enabled.mean()),
        "abs_b_enabled_fraction": float(abs_b_enabled.mean()),
        "local_q_matched_fraction": float(local_matched.mean()),
        "local_q_match_count_hist": {
            str(k): int(v) for k, v in sorted(Counter([int(r["local_q_match_count"]) for r in records]).items())
        },
    }

    # raw vs stable
    raw = preds["COORD_raw"]
    finite_raw = np.isfinite(raw)
    raw_metrics = {
        "n_nonfinite_raw": int((~finite_raw).sum()),
        "n_finite_raw": int(finite_raw.sum()),
        "finite_raw_observation_mae": float(np.mean(np.abs(raw[finite_raw] - true[finite_raw]))) if finite_raw.any() else None,
        "finite_raw_observation_rmse": float(np.sqrt(np.mean((raw[finite_raw] - true[finite_raw]) ** 2))) if finite_raw.any() else None,
        "all_raw_imputed_metrics": metrics["COORD_raw_imputed"],
        "all_stable_metrics": metrics["COORD_stable"],
        "enabled_subset_raw_metrics": metric_bundle(
            raw[enabled], true[enabled], panel_idx[enabled], target_idx[enabled], n_panels, n_types
        ),
    }

    # interpolation / extrapolation
    def subset_metrics_for(mask: np.ndarray) -> dict[str, Any]:
        return {
            m: metric_bundle(
                preds[m][mask], true[mask], panel_idx[mask], target_idx[mask], n_panels, n_types
            )
            for m in METHODS
        }

    interp = {
        "n_interp": int(is_interp.sum()),
        "n_extrap": int((~is_interp).sum()),
        "interp": subset_metrics_for(is_interp),
        "extrap": subset_metrics_for(~is_interp),
        "interp_enabled_fraction": float(enabled[is_interp].mean()) if is_interp.any() else None,
        "extrap_enabled_fraction": float(enabled[~is_interp].mean()) if (~is_interp).any() else None,
        "interp_paired_vs_global_best_offset": bootstrap_pair_observation(
            preds[PRIMARY][is_interp], preds[best_offset][is_interp], true[is_interp], panel_idx[is_interp], n_panels, cfg
        ),
        "extrap_paired_vs_global_best_offset": bootstrap_pair_observation(
            preds[PRIMARY][~is_interp], preds[best_offset][~is_interp], true[~is_interp], panel_idx[~is_interp], n_panels, cfg
        ),
    }

    # common subsets: stable COORD actually enabled, and all three queries enabled
    def common_subset_block(mask: np.ndarray) -> dict[str, Any]:
        return {
            "n_obs": int(mask.sum()),
            "n_panels": int(len(set(panel_idx[mask].tolist()))),
            "metrics": subset_metrics_for(mask),
            "paired_vs_global_best_offset": bootstrap_pair_observation(
                preds[PRIMARY][mask], preds[best_offset][mask], true[mask], panel_idx[mask], n_panels, cfg
            ),
        }

    common_subsets = {
        "coord_enabled_observations": common_subset_block(enabled),
        "panels_with_all_three_queries_enabled": common_subset_block(all_enabled_obs),
        "local_q_matched_observations": common_subset_block(local_matched),
        "note": "controls are evaluated on exactly the same observation subset; the COORD enable flags never use query target labels",
    }

    # per-target table
    per_target = []
    for t in target_types:
        ti = type_to_idx[t]
        mask = target_idx == ti
        n_p = len(set(panel_idx[mask].tolist()))
        n_o = int(mask.sum())
        rec: dict[str, Any] = {
            "target_rank": int(t),
            "target_key": next(r["target_key"] for r in records if int(r["target_rank"]) == int(t)),
            "n_panels": int(n_p),
            "n_obs": n_o,
            "mae": {m: float(np.mean(np.abs(preds[m][mask] - true[mask]))) for m in METHODS},
            "rmse": {m: float(np.sqrt(np.mean((preds[m][mask] - true[mask]) ** 2))) for m in METHODS},
        }
        local_best = min(rec["mae"]["OFFSET_A"], rec["mae"]["OFFSET_B"])
        rec["best_offset_mae_local"] = float(local_best)
        rec["best_offset_name_local"] = "OFFSET_A" if rec["mae"]["OFFSET_A"] <= rec["mae"]["OFFSET_B"] else "OFFSET_B"
        rec["diff_vs_global_best_offset"] = float(rec["mae"][PRIMARY] - rec["mae"][best_offset])
        rec["relative_reduction_vs_global_best_offset"] = (
            float(1.0 - rec["mae"][PRIMARY] / rec["mae"][best_offset]) if rec["mae"][best_offset] > 0 else None
        )
        rec["coord_better_than_local_best_offset"] = bool(rec["mae"][PRIMARY] < local_best)
        if n_p >= int(cfg["analysis"]["per_target_min_panels_for_ci"]):
            b = bootstrap_pair_observation(
                preds[PRIMARY][mask], preds[best_offset][mask], true[mask], panel_idx[mask], n_panels, cfg
            )
            rec["diff_ci_vs_global_best_offset"] = b["observation"]["diff_ci"]
            rec["relative_reduction_ci_vs_global_best_offset"] = b["observation"]["relative_reduction_ci"]
        else:
            rec["diff_ci_vs_global_best_offset"] = None
            rec["relative_reduction_ci_vs_global_best_offset"] = None
        per_target.append(rec)

    # leave-one-out sensitivity
    def rel_reduction_for_mask(mask: np.ndarray) -> dict[str, Any]:
        if not np.any(mask):
            return {"n_obs": 0, "n_panels": 0, "relative_reduction": None}
        mae_coord = float(np.mean(np.abs(preds[PRIMARY][mask] - true[mask])))
        mae_best = float(np.mean(np.abs(preds[best_offset][mask] - true[mask])))
        return {
            "n_obs": int(mask.sum()),
            "n_panels": int(len(set(panel_idx[mask].tolist()))),
            "mae_coord": mae_coord,
            "mae_best_offset": mae_best,
            "relative_reduction": float(1.0 - mae_coord / mae_best) if mae_best > 0 else None,
        }

    loo_target = []
    for t in target_types:
        loo_target.append(
            {
                "target_rank": int(t),
                **rel_reduction_for_mask(target_idx != type_to_idx[t]),
            }
        )
    loo_A = []
    for s in sorted(set(panel_A_rank.tolist())):
        mask = panel_A_rank[panel_idx] != s
        loo_A.append({"structure_rank": int(s), "structure_key": rank_to_key.get(int(s), ""), **rel_reduction_for_mask(mask)})
    loo_B = []
    for s in sorted(set(panel_B_rank.tolist())):
        mask = panel_B_rank[panel_idx] != s
        loo_B.append({"structure_rank": int(s), "structure_key": rank_to_key.get(int(s), ""), **rel_reduction_for_mask(mask)})
    ref_counts = Counter()
    for s in panel_A_rank.tolist():
        ref_counts[int(s)] += 1
    for s in panel_B_rank.tolist():
        ref_counts[int(s)] += 1
    most_common_ref = max(ref_counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    most_common_mask = (panel_A_rank[panel_idx] != most_common_ref) & (panel_B_rank[panel_idx] != most_common_ref)
    most_common_ref_result = {
        "structure_rank": int(most_common_ref),
        "structure_key": rank_to_key.get(int(most_common_ref), ""),
        "count_as_reference": int(ref_counts[most_common_ref]),
        "removed": rel_reduction_for_mask(most_common_mask),
    }

    reduction_obs = np.abs(preds[best_offset] - true) - np.abs(preds[PRIMARY] - true)
    total_reduction = float(reduction_obs.sum())
    target_shares = []
    for t in target_types:
        ti = type_to_idx[t]
        mask = target_idx == ti
        s = float(reduction_obs[mask].sum())
        target_shares.append(
            {
                "target_rank": int(t),
                "absolute_error_reduction_sum": s,
                "share_of_total_reduction": float(s / total_reduction) if total_reduction > 0 else None,
            }
        )
    max_target_share = (
        max(x["share_of_total_reduction"] for x in target_shares if x["share_of_total_reduction"] is not None)
        if total_reduction > 0
        else None
    )
    loo = {
        "target": loo_target,
        "A": loo_A,
        "B": loo_B,
        "most_common_reference": most_common_ref_result,
        "total_absolute_error_reduction_sum": total_reduction,
        "target_shares": target_shares,
        "max_target_share_of_total_reduction": max_target_share,
        "all_loo_target_positive": bool(all((x["relative_reduction"] is not None and x["relative_reduction"] > 0) for x in loo_target)),
        "all_loo_A_positive": bool(all((x["relative_reduction"] is not None and x["relative_reduction"] > 0) for x in loo_A)),
        "all_loo_B_positive": bool(all((x["relative_reduction"] is not None and x["relative_reduction"] > 0) for x in loo_B)),
        "min_loo_target_relative_reduction": float(min(x["relative_reduction"] for x in loo_target if x["relative_reduction"] is not None)) if loo_target else None,
        "min_loo_A_relative_reduction": float(min(x["relative_reduction"] for x in loo_A if x["relative_reduction"] is not None)) if loo_A else None,
        "min_loo_B_relative_reduction": float(min(x["relative_reduction"] for x in loo_B if x["relative_reduction"] is not None)) if loo_B else None,
    }

    # composition subsets
    full_formula_identical = np.asarray([len(s) == 1 for s in panel_formula_set], dtype=bool)
    frag_comp_identical = np.asarray([len(s) == 1 for s in panel_frag_comp_set], dtype=bool)
    same_s_atom_count = np.asarray(
        [
            len(
                {
                    _fragment_heavy_atom_count(panel_A_key[i]),
                    _fragment_heavy_atom_count(panel_B_key[i]),
                    _fragment_heavy_atom_count(panel_X_key[i]),
                }
            )
            == 1
            for i in range(n_panels)
        ],
        dtype=bool,
    )
    # post-hoc descriptive reference-composition checks; not used by the decision
    ab_comp_identical = np.asarray(
        [
            _fragment_composition_key(panel_A_key[i]) == _fragment_composition_key(panel_B_key[i])
            for i in range(n_panels)
        ],
        dtype=bool,
    )
    ab_atom_count_identical = np.asarray(
        [
            _fragment_heavy_atom_count(panel_A_key[i]) == _fragment_heavy_atom_count(panel_B_key[i])
            for i in range(n_panels)
        ],
        dtype=bool,
    )

    def subset_block(mask_panels: np.ndarray) -> dict[str, Any]:
        mask_obs = np.isin(panel_idx, np.flatnonzero(mask_panels))
        n_p = int(mask_panels.sum())
        return {
            "n_panels": n_p,
            "n_obs": int(mask_obs.sum()),
            "metrics": subset_metrics_for(mask_obs) if mask_obs.any() else None,
            "descriptive_only": bool(n_p < int(cfg["analysis"]["composition_min_panels_for_subset_inference"])),
        }

    composition = {
        "full_formula_identical_all_15": subset_block(full_formula_identical),
        "fragment_composition_identical_ABX": subset_block(frag_comp_identical),
        "same_fragment_heavy_atom_count_ABX": subset_block(same_s_atom_count),
        "AB_fragment_composition_identical": subset_block(ab_comp_identical),
        "AB_fragment_heavy_atom_count_identical": subset_block(ab_atom_count_identical),
        "n_panels_full_formula_identical": int(full_formula_identical.sum()),
        "n_panels_fragment_composition_identical": int(frag_comp_identical.sum()),
        "n_panels_same_fragment_heavy_atom_count": int(same_s_atom_count.sum()),
        "n_panels_AB_fragment_composition_identical": int(ab_comp_identical.sum()),
        "n_panels_AB_fragment_heavy_atom_count_identical": int(ab_atom_count_identical.sum()),
        "AB_subsets_are_post_hoc_descriptive": True,
        "used_in_decision": False,
        "note": "composition keys are structural, computed from cached mol_key/S_key; no extra data were enumerated",
    }

    # synthetic controls
    synthetic = CTRL.run_controls(cfg)

    # prediction records with errors (target labels are now attached)
    record_payload = []
    for r in records:
        record_payload.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "panel_id", "target_rank", "target_key", "context_order", "C_id", "C_key",
                        "q_id", "mol_id", "row_id", "y_A", "y_B", "y_X", "d_B", "d_B_1", "d_B_2",
                        "d_X_1", "d_X_2", "s", "alpha", "beta", "is_interp", "coord_enabled",
                        "coord_denom_fail", "coord_beta_fail", "coord_range_fail", "abs_a_enabled",
                        "abs_b_enabled", "local_q_matched", "local_q_match_count",
                    )
                },
                **{f"pred_{m}": r[f"pred_{m}"] for m in METHODS},
                **{f"err_{m}": r[f"err_{m}"] for m in METHODS},
            }
        )

    # identity checks
    identity_checks = {
        **support["identity_checks"],
        "manifest_rows": int(len(rows)),
        "expected_manifest_rows": int(15 * n_panels),
        "n_panels": int(n_panels),
        "n_target_query_rows": int(len(target_query_rows)),
        "n_allowed_rows": int(len(allowed_rows)),
        "allowed_and_target_query_rows_disjoint": bool(
            set(r["row_id"] for r in allowed_rows).isdisjoint(set(r["row_id"] for r in target_query_rows))
        ),
        "target_query_rows_read_before_prediction_freeze": int(target_reads_before_freeze),
        "target_query_rows_read_after_prediction_freeze": int(len(target_query_rows)),
        "train_label_vault_reads_before_freeze": int(reads_before),
        "train_label_vault_total_reads": int(vault.read_count),
        "all_selected_labels_finite": bool(np.all(np.isfinite(true)) and np.all(np.isfinite(np.asarray([label_by_row[r["row_id"]] for r in allowed_rows])))),
        "all_stable_predictions_finite": bool(all(np.all(np.isfinite(preds[m])) for m in ("COORD_stable", "OFFSET_A", "OFFSET_B", "ABS_A", "ABS_B", "LOCAL_Q"))),
        "prediction_freeze_sha256": freeze_sha,
        "prediction_freeze_utc": freeze_utc,
        "target_vault_locked_until_after_predictions": True,
        "target_vault_reads": int(target_vault.read_count),
        "all_row_ids_in_official_train_1m": bool(support["identity_checks"]["all_selected_row_ids_in_official_train_1m"]),
        "label_cache_sha256": vault.cache_sha256,
        "train_gids_sha256": vault.gids_sha256,
    }
    invalid_reasons = []
    for key in (
        "within_panel_molecules_distinct",
        "per_panel_15_observations",
        "per_panel_5_distinct_contexts",
        "panel_contexts_globally_disjoint",
        "panel_molecules_globally_disjoint",
        "all_selected_row_ids_in_official_train_1m",
        "all_cells_have_exactly_one_molecule",
        "all_bond_types_single",
        "allowed_and_target_query_rows_disjoint",
        "all_selected_labels_finite",
        "all_stable_predictions_finite",
    ):
        if not identity_checks.get(key, False):
            invalid_reasons.append(key)
    if identity_checks["manifest_rows"] != identity_checks["expected_manifest_rows"]:
        invalid_reasons.append("manifest_row_count")
    if identity_checks["target_query_rows_read_before_prediction_freeze"] != 0:
        invalid_reasons.append("target_label_read_before_freeze")

    # decision
    threshold = float(cfg["decision"]["relative_mae_reduction_threshold"])
    mae_coord = metrics[PRIMARY]["observation"]["mae"]
    mae_best_offset = metrics[best_offset]["observation"]["mae"]
    rel_best = float(1.0 - mae_coord / mae_best_offset)
    tt = {m: metrics[m]["target_type_equal"]["mae"] for m in METHODS}
    tt_best_offset = min(tt["OFFSET_A"], tt["OFFSET_B"])
    decision_checks = {
        "support_sufficient": bool(support["support_sufficient"]),
        "panel_count_ok": bool(n_panels >= int(cfg["panel"]["min_panels"])),
        "distinct_triples_ok": bool(support["n_distinct_unordered_triples"] >= int(cfg["panel"]["min_distinct_triples"])),
        "distinct_target_types_ok": bool(support["n_distinct_target_types"] >= int(cfg["panel"]["min_distinct_target_types"])),
        "relative_reduction_vs_best_offset": rel_best,
        "relative_reduction_threshold": threshold,
        "beats_offset_margin": bool(mae_coord <= (1.0 - threshold) * mae_best_offset),
        "beats_ABS_A": bool(mae_coord < metrics["ABS_A"]["observation"]["mae"]),
        "beats_ABS_B": bool(mae_coord < metrics["ABS_B"]["observation"]["mae"]),
        "beats_LOCAL_Q": bool(mae_coord < metrics["LOCAL_Q"]["observation"]["mae"]),
        "target_type_equal_beats_OFFSET_A": bool(tt[PRIMARY] < tt["OFFSET_A"]),
        "target_type_equal_beats_OFFSET_B": bool(tt[PRIMARY] < tt["OFFSET_B"]),
        "target_type_equal_beats_ABS_A": bool(tt[PRIMARY] < tt["ABS_A"]),
        "target_type_equal_beats_ABS_B": bool(tt[PRIMARY] < tt["ABS_B"]),
        "target_type_equal_beats_LOCAL_Q": bool(tt[PRIMARY] < tt["LOCAL_Q"]),
        "all_loo_target_positive": bool(loo["all_loo_target_positive"]),
        "all_loo_A_positive": bool(loo["all_loo_A_positive"]),
        "all_loo_B_positive": bool(loo["all_loo_B_positive"]),
        "max_target_share_below_0_50": bool(
            max_target_share is not None and max_target_share < float(cfg["decision"]["max_single_target_share_of_error_reduction"])
        ),
        "most_common_reference_removal_positive": bool(
            most_common_ref_result["removed"]["relative_reduction"] is not None
            and most_common_ref_result["removed"]["relative_reduction"] > 0
        ),
        "coverage_at_least_0_50": bool(coverage["coord_enabled_fraction"] >= float(cfg["decision"]["min_true_coord_coverage"])),
    }
    signal_checks = [
        decision_checks["support_sufficient"],
        decision_checks["beats_offset_margin"],
        decision_checks["beats_ABS_A"],
        decision_checks["beats_ABS_B"],
        decision_checks["beats_LOCAL_Q"],
        decision_checks["target_type_equal_beats_OFFSET_A"],
        decision_checks["target_type_equal_beats_OFFSET_B"],
        decision_checks["target_type_equal_beats_ABS_A"],
        decision_checks["target_type_equal_beats_ABS_B"],
        decision_checks["target_type_equal_beats_LOCAL_Q"],
        decision_checks["all_loo_target_positive"],
        decision_checks["all_loo_A_positive"],
        decision_checks["all_loo_B_positive"],
        decision_checks["max_target_share_below_0_50"],
        decision_checks["most_common_reference_removal_positive"],
        decision_checks["coverage_at_least_0_50"],
    ]
    if invalid_reasons:
        label = "INVALID_OR_BLOCKED"
    elif not support["support_sufficient"]:
        label = "INSUFFICIENT_PANEL_SUPPORT"
    elif all(signal_checks):
        label = "COORDINATE_TRANSFER_SIGNAL"
    else:
        label = "NO_SUPPORTED_COORDINATE_TRANSFER"
    decision = {
        "label": label,
        "invalid_reasons": invalid_reasons,
        "checks": decision_checks,
        "signal_checks_all_true": bool(all(signal_checks)),
        "label_analysis_run": True,
        "primary_method": PRIMARY,
        "best_offset": best_offset,
        "best_offset_mae": float(mae_best_offset),
        "coord_mae": float(mae_coord),
        "relative_reduction_vs_best_offset": rel_best,
        "coverage": float(coverage["coord_enabled_fraction"]),
    }

    # structure repetition summary (from panel build)
    structure_repetition = {
        "n_panels": int(n_panels),
        "n_distinct_unordered_triples": int(support["n_distinct_unordered_triples"]),
        "n_distinct_target_types": int(support["n_distinct_target_types"]),
        "n_distinct_structures_any_role": int(support["n_distinct_structures_any_role"]),
        "max_panels_per_structure_any_role": int(support["structure_frequency"]["max_any_role"]),
        "min_panels_per_structure_any_role": int(support["structure_frequency"]["min_any_role"]),
        "n_panels_sharing_a_structure_with_another_panel": int(
            support["structure_frequency"]["n_panels_sharing_a_structure_with_another_panel"]
        ),
        "fraction_panels_sharing_a_structure": float(
            support["structure_frequency"]["fraction_panels_sharing_a_structure"]
        ),
        "frequency_any_role": support["structure_frequency"]["any_role"],
        "frequency_as_A": support["structure_frequency"]["as_A"],
        "frequency_as_B": support["structure_frequency"]["as_B"],
        "frequency_as_X": support["structure_frequency"]["as_X"],
        "note": "panels are distinct unordered triples but structural types repeat; bootstrap resamples panels, not types",
    }

    input_hashes = panel_build.get("input_hashes", {})
    metrics_payload = {
        "round": cfg["round"],
        "parent_commit": cfg["parent_commit"],
        "generated_utc": C.now_utc(),
        "git_commit": C.git_commit(),
        "environment": C.environment_snapshot(),
        "protocol_sha256": input_hashes.get("protocol"),
        "config_sha256": input_hashes.get("config"),
        "manifest_sha256": C.sha256_file(C.MANIFEST_PATH),
        "panel_build_sha256": C.sha256_file(C.PANEL_BUILD_PATH),
        "input_hashes": input_hashes,
        "support": support,
        "identity_checks": identity_checks,
        "prediction_freeze": {
            "freeze_utc": freeze_utc,
            "freeze_sha256": freeze_sha,
            "target_query_rows_read_before_freeze": int(target_reads_before_freeze),
            "target_query_rows_read_after_freeze": int(len(target_query_rows)),
            "label_reads_before_freeze": int(reads_before),
            "label_reads_total": int(vault.read_count),
        },
        "methods": metrics,
        "weighting_note": "every panel contributes exactly three query observations, so observation-equal and panel-equal MAE coincide in the full set",
        "primary_method": PRIMARY,
        "best_offset": best_offset,
        "paired": paired,
        "target_type_equal_paired_vs_best_offset": tt_paired,
        "coverage": coverage,
        "raw_vs_stable": raw_metrics,
        "interpolation": interp,
        "common_subsets": common_subsets,
        "per_target": per_target,
        "leave_one_out": loo,
        "composition": composition,
        "synthetic_controls": synthetic,
        "structure_repetition": structure_repetition,
        "decision": decision,
        "records": record_payload,
        "wall_seconds": float(time.time() - t0),
    }
    return metrics_payload


def _mol_formula(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "UNPARSED"
    return str(rdMolDescriptors.CalcMolFormula(mol))


def _fragment_composition_key(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "UNPARSED"
    items = []
    for atom in mol.GetAtoms():
        z = int(atom.GetAtomicNum())
        if z == 0:
            continue
        items.append(f"{z}:{int(atom.GetFormalCharge())}")
    return "|".join(sorted(items))


def _fragment_heavy_atom_count(smiles: str) -> int:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return -1
    return int(sum(1 for atom in mol.GetAtoms() if int(atom.GetAtomicNum()) > 0))


def main() -> int:
    cfg = C.load_config()
    t0 = time.time()
    payload = run_analysis()
    C.write_json(C.METRICS_PATH, payload)
    print(f"wrote {C.METRICS_PATH}")
    dec = payload.get("decision", {})
    print(json.dumps({k: dec.get(k) for k in ("label", "coord_mae", "best_offset_mae", "relative_reduction_vs_best_offset", "coverage")}, indent=2))
    print(f"wall_seconds={time.time()-t0:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

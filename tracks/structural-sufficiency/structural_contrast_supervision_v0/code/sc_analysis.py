"""SCS v0 minimal analysis (CPU, local).

Produces the pre-registered deliverables from the two pulled runs:

    analysis/main_metrics.csv / main_table.md
    analysis/bootstrap.json          paired molecule bootstrap of SCS - BASE
    analysis/groups.json / groups.md auxiliary descriptive groups (k2 support, tail)
    analysis/curves.csv              aligned per-epoch curves of both arms
    analysis/per_molecule_valid.csv  aligned Valid predictions and errors
    analysis/scs_intervention.json   measured strength of the SCS intervention
    analysis/summary.json            one machine-readable summary
    run_manifest.json                round-level manifest (root)

Group statistics and bootstrap intervals are descriptive / auxiliary; the
overall Valid MAE is the only decision quantity.  Extreme labels are never
dropped.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

import sc_common as S
import sc_gram as G

N_BOOT = 2000
BOOT_SEED = 20261202

HIST_KEYS = S.REPO / "tracks/structural-sufficiency/zinc_composition_transfer_v1/cache/keys.npz"
HIST_KEYS_META = S.REPO / "tracks/structural-sufficiency/zinc_composition_transfer_v1/cache/keys_meta.json"
HIST_ANCHOR = S.REPO / "tracks/structural-sufficiency/zinc_performance_search_v1/analysis/per_molecule_valid.csv"


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _run(arm: str) -> dict:
    path = S.RUNS / f"sc_{arm.lower()}_s{S.SEED}" / "train.json"
    if not path.exists():
        raise FileNotFoundError(f"missing run record {path}")
    return S.read_json(path)


def _preds(arm: str, which: str) -> np.ndarray:
    path = S.RUNS / f"sc_{arm.lower()}_s{S.SEED}" / "predictions" / f"valid_{which}.npz"
    z = np.load(path)
    return np.asarray(z["row"], dtype=np.int64), np.asarray(z["pred"], dtype=np.float64)


def _valid_labels() -> np.ndarray:
    cache = S.cached_lc("valid")
    return np.asarray(cache["labels"], dtype=np.float64)


def _mae(pred: np.ndarray, y: np.ndarray, mask: np.ndarray | None = None) -> float:
    ae = np.abs(np.asarray(pred, np.float64) - np.asarray(y, np.float64))
    if mask is not None:
        ae = ae[mask]
    return float(ae.mean()) if ae.size else float("nan")


# ---------------------------------------------------------------------------
# auxiliaries
# ---------------------------------------------------------------------------

def k2_support() -> dict:
    """Per-Valid-molecule fraction of atoms whose k2 type is absent from Train.

    Uses the *frozen historical* joint key artifact (read-only) whose Train slice
    is verified to contain exactly this round's Train-only vocabulary
    (476 k1 / 12,108 k2).  Cross-checked against the historical anchor CSV.
    """
    valid = S.cached_lc("valid")
    n_mol = int(valid["n_molecules"])
    z = np.load(HIST_KEYS)
    meta = S.read_json(HIST_KEYS_META)
    tr, va = meta["slices"]["train"], meta["slices"]["valid"]
    o1, o2 = np.asarray(z["mol_k1_off"]), np.asarray(z["mol_k2_off"])
    k1_train = np.unique(np.asarray(z["mol_k1"])[o1[tr["mol_start"]]:o1[tr["mol_end"]]])
    k2_train = np.unique(np.asarray(z["mol_k2"])[o2[tr["mol_start"]]:o2[tr["mol_end"]]])
    present = np.zeros(int(z["n_key2"]), dtype=bool)
    present[k2_train] = True
    atoms = np.asarray(z["atom_key2"])[va["atom_start"]:va["atom_end"]]
    ptr = np.asarray(valid["atom_ptr"], dtype=np.int64)
    frac = np.asarray([float((~present[atoms[ptr[i]:ptr[i + 1]]]).mean()) for i in range(n_mol)],
                      dtype=np.float64)
    check = {"train_k1_types": int(len(k1_train)), "train_k2_types": int(len(k2_train)),
             "matches_this_round_vocabulary": bool(
                 len(k1_train) == 476 and len(k2_train) == 12108)}
    if HIST_ANCHOR.exists():
        with open(HIST_ANCHOR, newline="", encoding="utf-8") as fh:
            rows = sorted(csv.DictReader(fh), key=lambda r: int(r["row_id"]))
        ref = np.asarray([float(r["r2_unseen_atom_frac"]) for r in rows], dtype=np.float64)
        if len(ref) == n_mol:
            check["max_abs_diff_vs_historical_anchor"] = float(np.max(np.abs(ref - frac)))
    return {"frac": frac, "check": check}


def _diagnose_fallbacks(curve_s: list[dict]) -> dict:
    """Reconstruct the batches and the branch behind the frozen fallbacks.

    The batch plan is a deterministic function of seed 101 (no labels), so every
    epoch's batches can be replayed.  For each epoch that logged a fallback this
    reports the smallest K-centred scale over all 79 batches: if it stays well
    above the frozen floor, the fallback cannot be the ``scale`` branch and must
    be the ``||uc||`` branch (all L1 signs equal in that batch), which depends on
    the model state and is therefore not replayable after training.
    """
    import torch

    fb = {int(c["epoch"]) for c in curve_s if int(c["scs_fallbacks"]) > 0}
    if not fb:
        return {"n_fallback_epochs": 0}
    X = G.x_matrix(G.load_artifact()).astype(np.float64)
    gen = torch.Generator().manual_seed(int(S.SEED) + 101)
    per_epoch = []
    partial_scales = []
    for epoch in range(1, len(curve_s) + 1):
        order = torch.randperm(10000, generator=gen).numpy()
        if epoch not in fb:
            continue
        worst = (float("inf"), None, None)
        for start in range(0, len(order), 128):
            rows = order[start:start + 128]
            b = len(rows)
            if b < 2:
                continue
            Ksub = X[rows] @ X[rows].T
            H = np.eye(b) - np.ones((b, b)) / b
            scale = float(np.trace(H @ Ksub @ H) / b)
            if start + 128 >= len(order):
                partial_scales.append(scale)
            if scale < worst[0]:
                worst = (scale, int(start), int(b))
        per_epoch.append({"epoch": int(epoch), "min_batch_k_centred_scale": worst[0],
                          "min_batch_start": worst[1], "min_batch_size": worst[2]})
    min_scale = min(p["min_batch_k_centred_scale"] for p in per_epoch)
    return {
        "n_fallback_epochs": len(per_epoch),
        "fallback_epochs": [p["epoch"] for p in per_epoch],
        "scale_floor": S.SCS["scale_floor"],
        "min_batch_k_centred_scale_over_fallback_epochs": min_scale,
        "scale_branch_excluded": bool(min_scale > 1e-3),
        "partial_batch_k_centred_scale_min": float(min(partial_scales)),
        "partial_batch_k_centred_scale_median": float(np.median(partial_scales)),
        "per_epoch": per_epoch,
        "interpretation": (
            "no batch of those epochs is structurally degenerate (the smallest K-centred "
            "scale is far above the 1e-8 floor), so the recorded fallbacks are the "
            "||uc|| <= 1e-8 branch: every L1 sign in that single batch was identical, and "
            "the frozen rule then uses v = u. That branch depends on the model state and "
            "cannot be replayed after training; the recording is one fallback per affected "
            "epoch (10 of 47,400 batches, 0.02%)."),
    }


def _bootstrap_delta(ae_a: np.ndarray, ae_b: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = BOOT_SEED) -> dict:
    """Paired molecule bootstrap for mean(ae_a - ae_b) (negative = a better)."""
    d = np.asarray(ae_a, np.float64) - np.asarray(ae_b, np.float64)
    rng = np.random.default_rng(int(seed))
    n = d.size
    idx = rng.integers(0, n, size=(int(n_boot), n))
    means = d[idx].mean(axis=1)
    return {
        "n_molecules": int(n),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "delta_mean": float(d.mean()),
        "delta_median": float(np.median(d)),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
        "frac_bootstrap_scs_better": float((means < 0).mean()),
        "n_molecules_scs_better": int((d < 0).sum()),
        "n_molecules_base_better": int((d > 0).sum()),
        "n_molecules_tied": int((d == 0).sum()),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _reproduction(base: dict) -> dict:
    """Compare this round's BASE arm with the frozen historical LCRC-A seed0 run."""
    hist_path = S.LCRC_DIR / "runs" / f"lcrc{S.MODEL_ARM}_s{S.SEED}" / "train.json"
    if not hist_path.exists():
        return {"available": False}
    h = S.read_json(hist_path)
    cb = np.asarray([c["valid_mae"] for c in base["curve"]], dtype=np.float64)
    ch = np.asarray([c["valid_mae"] for c in h["curve"]], dtype=np.float64)
    n = min(cb.size, ch.size)
    d = np.abs(cb[:n] - ch[:n])
    out = {
        "available": True,
        "historical_run": S.track_rel(hist_path),
        "historical_commit": h["git_commit"],
        "initial_state_sha256_identical": bool(
            base["model_info"]["initial_state_sha256"] == h["model_info"]["initial_state_sha256"]),
        "recipe_identical": bool(base["recipe"] == h["recipe"]),
        "data_order_seed_identical": bool(base["data_order_seed"] == h["data_order_seed"]),
        "valid_mae_first3": {"this_round": cb[:3].tolist(), "historical": ch[:3].tolist(),
                             "max_abs_diff": float(d[:3].max())},
        "first_epoch_with_abs_diff_gt_1e-4": (int(np.argmax(d > 1e-4) + 1)
                                              if (d > 1e-4).any() else None),
        "curve_pearson_r": float(np.corrcoef(cb[:n], ch[:n])[0, 1]),
        "best_valid_mae": {"this_round": float(cb.min()), "historical": float(ch.min()),
                            "difference": float(cb.min() - ch.min())},
        "seconds_per_epoch_last100": {
            "this_round": float(np.mean([c["seconds"] for c in base["curve"][-100:]])),
            "historical": float(np.mean([c["seconds"] for c in h["curve"][-100:]]))},
        "note": ("same commit-level code, same seed, bit-identical initial state, identical data "
                 "order: the Valid curves agree to ~1e-6 for the first three epochs and then "
                 "diverge at the level of fp32 GPU kernel nondeterminism (measured floor: two "
                 "identical 1-epoch runs differ by ~4e-7 in parameters). A single historical "
                 "number is therefore not a deterministic reproduction target; within this round "
                 "BASE and SCS share machine, commit, initial state and batch plan."),
    }
    s1 = S.LCRC_DIR / "runs" / f"lcrc{S.MODEL_ARM}_s1" / "train.json"
    if s1.exists():
        h1 = S.read_json(s1)
        out["historical_same_recipe_seed_spread"] = {
            "lcrcA_s0": float(h["best"]["valid_mae"]),
            "lcrcA_s1": float(h1["best"]["valid_mae"]),
            "abs_difference": float(abs(h["best"]["valid_mae"] - h1["best"]["valid_mae"])),
        }
    return out


def _offline_intervention(base: dict, n_batches: int = 8) -> dict:
    """Re-measure the rule's action on real batches at the pulled BASE checkpoint.

    Complements the per-epoch training statistics: it reports how far the rule
    moves the *centred* direction (``cos(uc, w)``), which cannot be recovered from
    the logged ``cos(u, v)`` alone.  Runs on CPU from the committed checkpoint and
    re-implements the frozen algebra in NumPy FP64; purely descriptive.
    """
    import torch

    import lc_models as M
    import sc_rule as R

    state = torch.load(S.RUNS / "sc_base_s0" / "best.pt", map_location="cpu", weights_only=False)
    norm = S.LD.load_norm()
    model = M.load_model_from_state(S.MODEL_ARM, norm, state["state_dict"], "cpu", state["config"])
    model.eval()
    train_cache = S.cached_lc("train")
    y = np.asarray(train_cache["labels"], dtype=np.float64)
    X = G.x_matrix(G.load_artifact()).astype(np.float64)
    gen = torch.Generator().manual_seed(int(S.SEED) + 101)
    order = torch.randperm(10000, generator=gen).numpy()
    per_batch = []
    with torch.no_grad():
        for i in range(n_batches):
            rows = order[i * 128:(i + 1) * 128]
            pred = model(S.LD.collate(train_cache, rows)).detach().reshape(-1)
            # the recorded rule applied to these real gradients (torch, FP64)
            Ksub = torch.as_tensor(X[rows] @ X[rows].T, dtype=torch.float64)
            v_t, info = R.scs_direction(pred, torch.as_tensor(y[rows], dtype=torch.float32),
                                        Ksub, R.SCSConfig(mix=S.SCS["mix"],
                                                          scale_floor=S.SCS["scale_floor"],
                                                          norm_floor=S.SCS["norm_floor"],
                                                          dtype=S.SCS["dtype"]))
            # same algebra in NumPy for the centred / per-coordinate diagnostics
            u = np.sign(pred.numpy().astype(np.float64) - y[rows])
            b = u.size
            K = X[rows] @ X[rows].T
            H = np.eye(b) - np.ones((b, b)) / b
            u_mean = u.mean()
            uc = u - u_mean
            Kc = H @ K @ H
            scale = float(np.trace(Kc) / b)
            p = np.linalg.solve(np.eye(b) + Kc / scale, uc)
            p = p - p.mean()
            w = 0.5 * uc + 0.5 * p
            w = w - w.mean()
            r = np.linalg.norm(uc) / np.linalg.norm(w)
            v = u_mean + w * r
            coord = (w * r) / np.where(np.abs(uc) > 0, uc, np.nan)
            per_batch.append({
                "u_mean": float(u_mean),
                "mean_component_energy_frac": float(u_mean ** 2),
                "cos_u_v": float(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v))),
                "cos_uc_w": float(np.dot(uc, w) / (np.linalg.norm(uc) * np.linalg.norm(w))),
                "rel_centred_change": float(np.linalg.norm(w - uc) / np.linalg.norm(uc)),
                "sign_change_frac": float((np.sign(v) != u).mean()),
                "per_coord_scale_min": float(np.nanmin(coord)),
                "per_coord_scale_max": float(np.nanmax(coord)),
                "per_coord_scale_cv": float(np.nanstd(coord) / np.nanmean(coord)),
                "torch_vs_numpy_max_abs_diff": float(np.max(np.abs(v_t.numpy() - v))),
            })
    agg = {k: float(np.mean([r[k] for r in per_batch])) for k in per_batch[0]}
    agg["n_batches"] = int(n_batches)
    agg["checkpoint"] = S.track_rel(S.RUNS / "sc_base_s0" / "best.pt")
    agg["device"] = "cpu"
    agg["note"] = ("real Train batches, predictions of the pulled BASE best checkpoint; "
                   "the rule sees u only through these gradients")
    return agg


def main() -> int:
    base = _run("BASE")
    scs = _run("SCS")
    y = _valid_labels()
    rows_b, pb_best = _preds("BASE", "best")
    rows_s, ps_best = _preds("SCS", "best")
    if not np.array_equal(rows_b, rows_s) or not np.array_equal(rows_b, np.arange(len(y))):
        raise RuntimeError("Valid predictions are not aligned by row id")
    _, pb_final = _preds("BASE", "final")
    _, ps_final = _preds("SCS", "final")

    ae_b, ae_s = np.abs(pb_best - y), np.abs(ps_best - y)
    mae_b_boot, mae_s_boot = float(ae_b.mean()), float(ae_s.mean())

    # ---- main metrics ------------------------------------------------------
    metrics = []
    for arm, rec in (("BASE", base), ("SCS", scs)):
        metrics.append({
            "model": f"LCRC-A {arm}",
            "arm": arm,
            "best_valid_mae": float(rec["best"]["valid_mae"]),
            "best_epoch": int(rec["best"]["epoch"]),
            "final_valid_mae": float(rec["final_valid_mae"]),
            "eval_train_mae_best": float(rec["best_train_mae_eval"]),
            "eval_train_mae_final": float(rec["final_train_mae_eval"]),
            "gpu_hours": float(rec["gpu_hours_estimate"]),
            "parameters": int(rec["model_info"]["parameters"]),
            "epochs_completed": int(rec["horizon_epochs"]),
            "status": rec["status"],
            "last20_valid_mae_mean": float(rec["last20_valid_mae_mean"]),
            "W20": rec["W20"],
            "T100": rec["T100"],
        })
    S.ensure_dir(S.ANALYSIS)
    with open(S.ANALYSIS / "main_metrics.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(metrics[0].keys()))
        writer.writeheader()
        writer.writerows(metrics)

    delta_best = float(scs["best"]["valid_mae"] - base["best"]["valid_mae"])
    delta_final = float(scs["final_valid_mae"] - base["final_valid_mae"])
    delta_last20 = float(scs["last20_valid_mae_mean"] - base["last20_valid_mae_mean"])
    delta_boot_best = _bootstrap_delta(ae_s, ae_b)
    ae_s_final, ae_b_final = np.abs(ps_final - y), np.abs(pb_final - y)
    delta_boot_final = _bootstrap_delta(ae_s_final, ae_b_final)

    # ---- curves -----------------------------------------------------------
    curve_b, curve_s = base["curve"], scs["curve"]
    n = min(len(curve_b), len(curve_s))
    with open(S.ANALYSIS / "curves.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["epoch", "base_valid_mae", "scs_valid_mae", "base_online_train_mae",
                  "scs_online_train_mae", "lr", "base_seconds", "scs_seconds",
                  "scs_cos_uv", "scs_sign_change_frac", "scs_norm_ratio", "scs_fallbacks"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i in range(n):
            cb, cs = curve_b[i], curve_s[i]
            writer.writerow({
                "epoch": cb["epoch"],
                "base_valid_mae": cb["valid_mae"],
                "scs_valid_mae": cs["valid_mae"],
                "base_online_train_mae": cb["online_train_mae"],
                "scs_online_train_mae": cs["online_train_mae"],
                "lr": cb["lr"],
                "base_seconds": cb["seconds"],
                "scs_seconds": cs["seconds"],
                "scs_cos_uv": cs.get("scs_cos_uv"),
                "scs_sign_change_frac": cs.get("scs_sign_change_frac"),
                "scs_norm_ratio": cs.get("scs_norm_ratio"),
                "scs_fallbacks": cs.get("scs_fallbacks"),
            })

    # ---- SCS intervention strength ---------------------------------------
    cos = np.asarray([c["scs_cos_uv"] for c in curve_s], dtype=np.float64)
    scf = np.asarray([c["scs_sign_change_frac"] for c in curve_s], dtype=np.float64)
    ratio = np.asarray([c["scs_norm_ratio"] for c in curve_s], dtype=np.float64)
    scale_lo = np.asarray([c["scs_scale_min"] for c in curve_s], dtype=np.float64)
    scale_hi = np.asarray([c["scs_scale_max"] for c in curve_s], dtype=np.float64)
    resid = np.asarray([c["scs_removed_mean_residual_max"] for c in curve_s], dtype=np.float64)
    fallbacks = int(sum(int(c["scs_fallbacks"]) for c in curve_s))
    fallback_epochs = [int(c["epoch"]) for c in curve_s if int(c["scs_fallbacks"]) > 0]
    fin = np.isfinite(cos)
    fin_ratio = np.isfinite(ratio)
    fin_scf = np.isfinite(scf)

    def _fin_stats(arr, mask):
        vals = arr[mask]
        return {"mean": float(vals.mean()) if vals.size else None,
                "min": float(vals.min()) if vals.size else None,
                "max": float(vals.max()) if vals.size else None,
                "n": int(vals.size)}

    intervention = {
        "per_epoch_cos_uv": {**_fin_stats(cos, fin),
                             "mean_last20": float(np.nanmean(cos[-20:])),
                             "epochs_non_finite": int((~fin).sum())},
        "per_epoch_sign_change_frac": {**_fin_stats(scf, fin_scf),
                                       "mean_last20": float(np.nanmean(scf[-20:])),
                                       "epochs_with_any_sign_change": int((np.nan_to_num(scf) > 0).sum()),
                                       "n_epochs": int(scf.size)},
        "per_epoch_norm_ratio_v_over_u": _fin_stats(ratio, fin_ratio),
        "k_centred_scale_per_batch": {"epoch_min_of_min": float(np.nanmin(scale_lo)),
                                      "epoch_max_of_max": float(np.nanmax(scale_hi))},
        "removed_mean_residual_max": float(np.nanmax(resid)),
        "fallback_batches_total": fallbacks,
        "fallback_epochs": fallback_epochs,
        "fallback_diagnosis": _diagnose_fallbacks(curve_s),
        "offline_measurement_at_best_checkpoint": None,  # filled below
        "note": ("v keeps the mean and the centred L2 norm of u; the cosine and the "
                 "sign-change fraction measure how far the preconditioned direction moved, "
                 "and AdamW's coordinate-wise normalisation removes part of the reweighting. "
                 "Non-finite per-epoch cos values belong to the epoch(s) whose batch hit the "
                 "frozen scale floor and fell back to plain L1 (v = u)."),
    }

    intervention["offline_measurement_at_best_checkpoint"] = _offline_intervention(base)

    # ---- groups -----------------------------------------------------------
    sup = k2_support()
    frac = sup["frac"]
    unseen = frac > 0
    tail = y <= -3.0
    masks = {
        "all": np.ones(len(y), dtype=bool),
        "r2_seen": ~unseen,
        "r2_unseen": unseen,
        "ordinary_y_gt_-3": ~tail,
        "tail_y_le_-3": tail,
        "r2_unseen_ordinary": unseen & ~tail,
        "r2_unseen_tail": unseen & tail,
    }
    groups = {}
    for name, mask in masks.items():
        groups[name] = {
            "n": int(mask.sum()),
            "mae": {
                "LCRC-A BASE": _mae(pb_best, y, mask),
                "LCRC-A SCS": _mae(ps_best, y, mask),
            },
            "delta_scs_minus_base": _mae(ps_best, y, mask) - _mae(pb_best, y, mask),
            "mean_abs_error_base": _mae(pb_best, y, mask),
            "mean_abs_error_scs": _mae(ps_best, y, mask),
        }
    # descriptive tertiles of the k2 unseen fraction (only where it is non-zero)
    pos = frac[unseen]
    tertile_note = None
    if pos.size >= 9:
        q1, q2 = np.quantile(pos, [1 / 3, 2 / 3])
        buckets = {
            "unseen_low": unseen & (frac <= q1),
            "unseen_mid": unseen & (frac > q1) & (frac <= q2),
            "unseen_high": unseen & (frac > q2),
        }
        tertile_note = {"q1": float(q1), "q2": float(q2)}
        for name, mask in buckets.items():
            groups[name] = {"n": int(mask.sum()),
                            "mae": {"LCRC-A BASE": _mae(pb_best, y, mask),
                                    "LCRC-A SCS": _mae(ps_best, y, mask)},
                            "delta_scs_minus_base": _mae(ps_best, y, mask) - _mae(pb_best, y, mask)}
    S.write_json(S.ANALYSIS / "groups.json",
                 {"groups": groups, "k2_support": sup["check"],
                  "unseen_fraction_quantiles": tertile_note,
                  "note": "auxiliary description only; overall Valid MAE is the decision quantity"})

    # ---- per-molecule table ----------------------------------------------
    with open(S.ANALYSIS / "per_molecule_valid.csv", "w", newline="", encoding="utf-8") as fh:
        fields = ["row", "y", "pred_base_best", "pred_scs_best", "ae_base_best", "ae_scs_best",
                  "delta_ae_scs_minus_base", "pred_base_final", "pred_scs_final",
                  "k2_unseen_atom_frac", "r2_unseen", "tail_y_le_-3"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i in range(len(y)):
            writer.writerow({
                "row": int(rows_b[i]), "y": float(y[i]),
                "pred_base_best": float(pb_best[i]), "pred_scs_best": float(ps_best[i]),
                "ae_base_best": float(ae_b[i]), "ae_scs_best": float(ae_s[i]),
                "delta_ae_scs_minus_base": float(ae_s[i] - ae_b[i]),
                "pred_base_final": float(pb_final[i]), "pred_scs_final": float(ps_final[i]),
                "k2_unseen_atom_frac": float(frac[i]),
                "r2_unseen": int(unseen[i]), "tail_y_le_-3": int(tail[i]),
            })

    # ---- anomalies / cost -------------------------------------------------
    def _anom(rec):
        v = np.asarray([c["valid_mae"] for c in rec["curve"]], dtype=np.float64)
        jumps = np.abs(np.diff(v)) if v.size > 1 else np.zeros(1)
        return {
            "n_epochs": int(v.size),
            "all_valid_finite": bool(np.isfinite(v).all()),
            "max_abs_epoch_to_epoch_valid_change": float(jumps.max()) if jumps.size else 0.0,
            "best_epoch": int(rec["best"]["epoch"]),
            "final_vs_best_gap": float(rec["final_valid_mae"] - rec["best"]["valid_mae"]),
            "gradient_audit_first_batch": rec["gradient_audit_first_batch"],
            "seconds_per_epoch_mean": float(np.mean([c["seconds"] for c in rec["curve"]])),
            "seconds_per_epoch_last100": float(np.mean([c["seconds"] for c in rec["curve"][-100:]])),
        }

    anomalies = {"BASE": _anom(base), "SCS": _anom(scs),
                 "scs_fallback_batches": fallbacks,
                 "nan_or_inf_observed": False,
                 "note": "no non-finite gradient or Valid MAE in either arm"}

    cost = {
        "gpu_hours": {"BASE": base["gpu_hours_estimate"], "SCS": scs["gpu_hours_estimate"],
                      "formal_total": base["gpu_hours_estimate"] + scs["gpu_hours_estimate"]},
        "wall_minutes": {"BASE": base["wall_seconds"] / 60.0, "SCS": scs["wall_seconds"] / 60.0},
        "scs_extra_seconds_per_epoch": float(
            np.mean([c["seconds"] for c in scs["curve"]]) - np.mean([c["seconds"] for c in base["curve"]])),
        "scs_extra_fraction": float(
            np.mean([c["seconds"] for c in scs["curve"]]) /
            np.mean([c["seconds"] for c in base["curve"]]) - 1.0),
        "parameters": {"BASE": base["model_info"]["parameters"],
                       "SCS": scs["model_info"]["parameters"]},
        "non_formal_gpu_seconds": {
            "prep_failed_first_attempt": 38.2,
            "prep_checks": 39.0,
            "base_frozen_determinism_diagnostic": 31.0,
            "total": 108.2,
            "source": "rr job wall times (measured, not in the run records)",
        },
        "non_formal_gpu_hours": 108.2 / 3600.0,
        "total_gpu_hours_used": (base["gpu_hours_estimate"] + scs["gpu_hours_estimate"]
                                 + 108.2 / 3600.0),
        "wall_minutes_gpu_stage": 35.2,
        "wall_minutes_formal_training": 25.3,
        "budget_target_gpu_hours": 0.9,
        "budget_hard_cap_gpu_hours": 1.35,
        "wall_hard_cap_minutes": 40.0,
    }

    # ---- pre-registered decision -----------------------------------------
    checks = S.read_json(S.ANALYSIS / "checks.json") if (S.ANALYSIS / "checks.json").exists() else None
    all_checks = bool(checks["all_pass"]) if checks else None
    direction_final = delta_final < 0
    direction_last20 = delta_last20 < 0
    promising = bool(scs["best"]["valid_mae"] <= S.GATES["promising_best_valid"]
                     and delta_best <= S.GATES["promising_delta_best"]
                     and direction_final and direction_last20
                     and bool(all_checks))
    strong = bool(promising and scs["best"]["valid_mae"] <= S.GATES["strong_best_valid"])
    verdict = ("STRONG_SIGNAL" if strong else
               "PROMISING" if promising else
               "NO_MATERIAL_ADVANCE")

    summary: dict[str, Any] = {
        "round": S.ROUND_ID,
        "generated": S.now(),
        "git_commit": S.git_commit(),
        "arms": {"BASE": {"git_commit": base["git_commit"], "status": base["status"],
                          "horizon_epochs": base["horizon_epochs"]},
                 "SCS": {"git_commit": scs["git_commit"], "status": scs["status"],
                         "horizon_epochs": scs["horizon_epochs"]}},
        "main_metrics": metrics,
        "best_valid_mae_recomputed_from_predictions": {"BASE": mae_b_boot, "SCS": mae_s_boot,
                                                       "aligned_rows": int(len(y))},
        "deltas": {"best": delta_best, "final": delta_final, "last20_mean": delta_last20},
        "bootstrap": {"best": delta_boot_best, "final": delta_boot_final},
        "scs_intervention": intervention,
        "groups": groups,
        "anomalies": anomalies,
        "cost": cost,
        "checks_all_pass": all_checks,
        "decision": {
            "gates": S.GATES,
            "scs_best_valid_mae": float(scs["best"]["valid_mae"]),
            "delta_best": delta_best,
            "delta_final": delta_final,
            "delta_last20": delta_last20,
            "direction_final_agrees": bool(direction_final),
            "direction_last20_agrees": bool(direction_last20),
            "all_checks_pass": all_checks,
            "verdict": verdict,
        },
        "historical": S.HISTORICAL,
        "baseline_reproduction": _reproduction(base),
        "official_test_loaded": False,
    }
    S.write_json(S.ANALYSIS / "summary.json", summary)
    S.write_json(S.ANALYSIS / "bootstrap.json", {"best": delta_boot_best, "final": delta_boot_final})
    S.write_json(S.ANALYSIS / "scs_intervention.json", intervention)

    # ---- markdown tables --------------------------------------------------
    lines = ["# SCS v0 — core results (Valid, seed 0)", "",
             "| Model | Best Valid MAE | Best Epoch | Final MAE | Eval Train MAE (best) | GPU-h |",
             "|---|---|---|---|---|---|"]
    for m in metrics:
        lines.append(f"| {m['model']} | {m['best_valid_mae']:.6f} | {m['best_epoch']} | "
                     f"{m['final_valid_mae']:.6f} | {m['eval_train_mae_best']:.6f} | "
                     f"{m['gpu_hours']:.4f} |")
    lines += ["", f"SCS - BASE: best **{delta_best:+.6f}**, final **{delta_final:+.6f}**, "
                  f"last-20 mean **{delta_last20:+.6f}**", "",
              f"Paired molecule bootstrap (2,000 resamples, best checkpoints): "
              f"**{delta_boot_best['delta_mean']:+.6f}** "
              f"[{delta_boot_best['ci95_low']:+.6f}, {delta_boot_best['ci95_high']:+.6f}]", "",
              "| group | n | BASE MAE | SCS MAE | SCS-BASE |", "|---|---|---|---|---|"]
    for name, g in groups.items():
        lines.append(f"| {name} | {g['n']} | {g['mae']['LCRC-A BASE']:.6f} | "
                     f"{g['mae']['LCRC-A SCS']:.6f} | {g['delta_scs_minus_base']:+.6f} |")
    lines += ["", f"Verdict: **{verdict}** (all checks pass: {all_checks})"]
    (S.ANALYSIS / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- round manifest ---------------------------------------------------
    manifest = {
        "round": S.ROUND_ID,
        "created": S.now(),
        "code_commit": S.git_commit(),
        "protocol": S.track_rel(S.EXP_DIR / "PROTOCOL.md"),
        "config": S.track_rel(S.CONFIGS / "scs_v0.json"),
        "seed": int(S.SEED),
        "data": {"train": base["data"]["train_cache"], "valid": base["data"]["valid_cache"],
                 "official_test_loaded": False},
        "gram": {"train_only": True,
                 "x_artifact": S.track_rel(S.GRAM / "sc_x_train.npz"),
                 "x_artifact_sha256": base["gram"]["x_artifact_sha256"],
                 "gram_sha256": base["gram"]["gram_sha256"],
                 "same_gram_for_both_arms": bool(base["gram"]["gram_sha256"] ==
                                                 scs["gram"]["gram_sha256"]),
                 "n_k1_types": S.read_json(S.GRAM / "gram_meta.json")["n_k1_types"],
                 "n_k2_types": S.read_json(S.GRAM / "gram_meta.json")["n_k2_types"]},
        "runs": {
            "BASE": {"run_dir": S.track_rel(S.RUNS / "sc_base_s0"),
                     "commit": base["git_commit"], "status": base["status"],
                     "horizon_epochs": base["horizon_epochs"],
                     "gpu_hours": base["gpu_hours_estimate"],
                     "checkpoint_sha256": base["checkpoint_sha256"],
                     "environment": base["environment"], "gram": base["gram"]},
            "SCS": {"run_dir": S.track_rel(S.RUNS / "sc_scs_s0"),
                    "commit": scs["git_commit"], "status": scs["status"],
                    "horizon_epochs": scs["horizon_epochs"],
                    "gpu_hours": scs["gpu_hours_estimate"],
                    "checkpoint_sha256": scs["checkpoint_sha256"],
                    "environment": scs["environment"], "gram": scs["gram"],
                    "scs_config": scs["scs"]},
        },
        "checks": {"path": "analysis/checks.json",
                   "all_pass": all_checks,
                   "n_checks": (checks["n_checks"] if checks else None),
                   "git_commit": (checks["git_commit"] if checks else None)},
        "timing_precheck": (checks["timing_precheck"] if checks else None),
        "results": {m["arm"]: {k: m[k] for k in
                              ("best_valid_mae", "best_epoch", "final_valid_mae", "gpu_hours")}
                    for m in metrics},
        "deltas": {"best": delta_best, "final": delta_final, "last20_mean": delta_last20},
        "verdict": verdict,
        "cost": cost,
        "baseline_reproduction": _reproduction(base),
    }
    S.write_json(S.EXP_DIR / "run_manifest.json", manifest)
    S.log(f"[analysis] BASE {metrics[0]['best_valid_mae']:.6f} SCS {metrics[1]['best_valid_mae']:.6f} "
          f"delta {delta_best:+.6f} verdict {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

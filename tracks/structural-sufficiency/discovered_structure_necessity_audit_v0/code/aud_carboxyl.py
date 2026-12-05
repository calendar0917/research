"""B2/B3: computational response of the fixed carboxyl family.

Reuses the frozen full-ALL checkpoint (Dev) and the three fixed OOF checkpoints
(Fit).  No training, no model selection, no new intervention beyond the frozen
four (FULL / REMOVE-CORE / REMOVE-EXT / REMOVE-BOTH) plus the already frozen
per-type removals.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import scipy.sparse as sp
import torch

import aud_common as A
import tg_common as TGC
import tg_train as TGT


COND_NAMES = ("FULL", "T1", "T2", "T3", "CORE", "EXT", "BOTH")
_RAW_X: dict[str, Any] = {}


def _raw_counts(split: str):
    if split not in _RAW_X:
        x = TGC.load_x(split)
        _RAW_X[split] = sp.csr_matrix(
            (np.asarray(x["x_val"], np.float32),
             np.asarray(x["x_idx"], np.int64),
             np.asarray(x["x_ptr"], np.int64)),
            shape=(int(np.asarray(x["x_ptr"]).size - 1), int(TGC.role_type(split).size)))
    return _RAW_X[split]


def _eligible_slots(split: str, t: int) -> int:
    d = TGC.load_dict(split)
    k = int(d["k"][t])
    slots = np.asarray(d["slot_role"][t][:k], np.int64)
    return int(np.sum(slots >= 0))


def _occ_counts(split: str, t: int, graphs: np.ndarray) -> np.ndarray:
    """Exact occurrence count per graph from role entries / eligible slots."""
    d = TGC.load_dict(split)
    slots = _eligible_slots(split, t)
    roles = np.asarray(TGC.type_roles(split)[t], np.int64)
    raw = _raw_counts(split)
    ptr = TGC.graph_atom_ptr(split)
    out = np.zeros(graphs.size, np.int64)
    for i, g in enumerate(np.asarray(graphs, np.int64).tolist()):
        a0, a1 = int(ptr[g]), int(ptr[g + 1])
        val = float(raw[a0:a1][:, roles].sum())
        out[i] = int(round(val / slots))
    return out


def _graph_hit(split: str, roles: np.ndarray) -> np.ndarray:
    _, changed = A.q_delta(split, roles)
    return A.changed_graphs(split, changed)


def _predict_q(model, q_masked: np.ndarray, split: str, graphs: np.ndarray,
               mean: float, std: float, device) -> np.ndarray:
    data = TGT.QData(split, q_masked)
    data.label_mean = float(mean)
    data.label_std = float(std)
    q_tensor = torch.as_tensor(data.q, device=device)
    out = TGT.predict_q(model, data, np.asarray(graphs, np.int64), device, q_tensor)
    return np.asarray(out["pred_raw"], np.float64)


def _load_models(split: str, device):
    full_path = A.STRUCT / "structure_preserving_shared_computation_v0" / "results" / f"p0_{split}_CACHE-LEGACY" / "checkpoint_best.pt"
    full, ckpt, _ = TGT.load_model_from_checkpoint(full_path)
    full = full.to(device).eval()
    folds = TGC.folds(split)["fold_rows"]
    oof = []
    for j in range(3):
        path = A.PREV / "results" / f"oof_{split}_fold{j}" / "checkpoint_final.pt"
        model, ck, _ = TGT.load_model_from_checkpoint(path)
        oof.append((model.to(device).eval(), ck))
    return full, ckpt, oof, [np.asarray(v, np.int64) for v in folds]


def _predict_all_conditions(split: str, q_by_cond: Mapping[str, np.ndarray],
                            device) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    full, ckpt, oof, folds = _load_models(split, device)
    x = TGC.load_x(split)
    row_id = np.asarray(x["row_id"], np.int64)
    fit = TGC.fit_index(split)
    dev = TGC.dev_index(split)
    n_graphs = int(TGC.n_atoms(split).size)
    pred_fit = {k: np.full(n_graphs, np.nan, np.float64) for k in COND_NAMES}
    pred_dev = {k: np.full(n_graphs, np.nan, np.float64) for k in COND_NAMES}
    for cond in COND_NAMES:
        q = q_by_cond[cond]
        # OOF: each fold model predicts only its held-out rows
        for j, (model, ck) in enumerate(oof):
            held = fit[np.isin(row_id[fit], folds[j])]
            pred_fit[cond][held] = _predict_q(
                model, q, split, held, float(ck["label_mean"]), float(ck["label_std"]), device)
        pred_dev[cond][dev] = _predict_q(
            full, q, split, dev, float(ckpt["label_mean"]), float(ckpt["label_std"]), device)
    meta = {
        "full_checkpoint": ckpt.get("epoch"), "full_init": ckpt.get("init_state_sha256"),
        "oof_epochs": [int(ck["epoch"]) for _, ck in oof],
        "oof_init": [ck.get("init_state_sha256") for _, ck in oof],
    }
    return {"fit": pred_fit, "dev": pred_dev}, meta


def _stats(delta: np.ndarray, contrib: np.ndarray, y: np.ndarray,
           pred_full: np.ndarray, pred_masked: np.ndarray,
           scaffold: np.ndarray, occ: np.ndarray) -> dict[str, Any]:
    delta = np.asarray(delta, np.float64)
    contrib = np.asarray(contrib, np.float64)
    y = np.asarray(y, np.float64)
    pf = np.asarray(pred_full, np.float64)
    pm = np.asarray(pred_masked, np.float64)
    n = int(delta.size)
    if n == 0:
        return {"n": 0}
    scaf = np.asarray(scaffold, dtype=str)
    uniq = np.unique(scaf)
    means = np.asarray([delta[scaf == s].mean() for s in uniq], np.float64)
    within = np.concatenate([delta[scaf == s] - delta[scaf == s].mean() for s in uniq])
    calc = 2.0 * (y - pf) * delta + delta ** 2
    out = {
        "n": n,
        "delta_mean": float(delta.mean()),
        "delta_median": float(np.median(delta)),
        "delta_iqr": [float(np.quantile(delta, 0.25)), float(np.quantile(delta, 0.75))],
        "delta_sign_positive_fraction": float(np.mean(delta > 0)),
        "delta_std": float(np.std(delta, ddof=1)) if n > 1 else 0.0,
        "delta_sign_negative_fraction": float(np.mean(delta < 0)),
        "delta_zero_fraction": float(np.mean(delta == 0)),
        "scaffold": {
            "n_scaffolds": int(uniq.size),
            "between_mean_sd": float(np.std(means, ddof=1)) if means.size > 1 else 0.0,
            "between_median_iqr": [float(np.quantile(means, 0.25)),
                                   float(np.quantile(means, 0.75))] if means.size else [0.0, 0.0],
            "within_sd": float(np.sqrt(np.mean(within ** 2))) if within.size else 0.0,
            "scaffold_mean_min": float(means.min()), "scaffold_mean_max": float(means.max()),
        },
        "contrib_mean": float(contrib.mean()),
        "contrib_median": float(np.median(contrib)),
        "contrib_sum": float(contrib.sum()),
        "rmse_full": float(np.sqrt(np.mean((pf - y) ** 2))),
        "rmse_masked": float(np.sqrt(np.mean((pm - y) ** 2))),
        "delta_rmse": float(np.sqrt(np.mean((pm - y) ** 2)) - np.sqrt(np.mean((pf - y) ** 2))),
        "decomposition_max_abs": float(np.max(np.abs(calc - contrib))),
        "occ": {"single": int(np.sum(occ == 1)), "multi": int(np.sum(occ > 1)),
                "max": int(occ.max()) if occ.size else 0},
    }
    for label, mask in (("single", occ == 1), ("multi", occ > 1)):
        if mask.any():
            out[label] = {
                "n": int(mask.sum()),
                "delta_mean": float(delta[mask].mean()),
                "delta_median": float(np.median(delta[mask])),
                "delta_iqr": [float(np.quantile(delta[mask], 0.25)),
                              float(np.quantile(delta[mask], 0.75))],
                "sign_positive_fraction": float(np.mean(delta[mask] > 0)),
                "contrib_mean": float(contrib[mask].mean()),
            }
    return out


def _family_compare(type_stats: Mapping[str, Any], family: Mapping[str, Any]) -> dict[str, Any]:
    meds = {k: float(v["delta_median"]) for k, v in type_stats.items() if v.get("n", 0)}
    if not meds:
        return {"available": False}
    rng = max(meds.values()) - min(meds.values())
    iqr = float(family["delta_iqr"][1] - family["delta_iqr"][0])
    sd = float(family.get("delta_std", 0.0))
    return {"type_medians": meds, "range_type_medians": float(rng),
            "family_median": float(family["delta_median"]),
            "family_iqr_width": iqr, "range_over_iqr": float(rng / iqr) if iqr > 0 else None,
            "range_over_sd": float(rng / sd) if sd > 0 else None,
            "common_amplitude_descriptor": bool(iqr > 0 and rng < 0.5 * iqr)}


def run(split: str, device=None) -> dict[str, Any]:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ids = A.frozen_type_ids(split)
    name_by_key = {key: f"T{i+1}" for i, key in enumerate(A.TYPE_KEYS)}
    type_ids = {name_by_key[k]: int(v) for k, v in ids.items()}
    key_by_name = {name_by_key[k]: k for k in ids}
    core_id = A.core_type_id(split)
    rr = TGC.type_roles(split)
    roles = {name: np.asarray(rr[t], np.int64) for name, t in type_ids.items()}
    core_roles = np.asarray(rr[core_id], np.int64)
    ext_roles = np.sort(np.unique(np.concatenate([roles[n] for n in type_ids])))
    both_roles = np.sort(np.unique(np.concatenate([core_roles, ext_roles])))
    q_full = TGC.q_all(split)
    q_by_cond = {"FULL": q_full}
    for name in type_ids:
        q_by_cond[name], _ = A.q_delta(split, roles[name], q_full)
    q_by_cond["CORE"], _ = A.q_delta(split, core_roles, q_full)
    q_by_cond["EXT"], _ = A.q_delta(split, ext_roles, q_full)
    q_by_cond["BOTH"], _ = A.q_delta(split, both_roles, q_full)
    pred, meta = _predict_all_conditions(split, q_by_cond, device)
    x = TGC.load_x(split)
    y_all = np.asarray(x["y_raw"], np.float64)
    row_id = np.asarray(x["row_id"], np.int64)
    fit = TGC.fit_index(split)
    dev = TGC.dev_index(split)
    # graph supports and exact occurrence counts
    fit_graphs = {name: np.asarray(TGC.type_graphs(split, t), np.int64)
                  for name, t in type_ids.items()}
    fit_core = np.asarray(TGC.type_graphs(split, core_id), np.int64)
    dev_graphs = {name: np.intersect1d(_graph_hit(split, roles[name]), dev)
                  for name in type_ids}
    dev_core = np.intersect1d(_graph_hit(split, core_roles), dev)
    # scope checks: all target occurrences have a core
    fit_common = np.intersect1d(np.unique(np.concatenate(list(fit_graphs.values()))), fit_core)
    dev_common = np.intersect1d(np.unique(np.concatenate(list(dev_graphs.values()))), dev_core)
    if fit_common.size != np.unique(np.concatenate(list(fit_graphs.values()))).size:
        raise RuntimeError("Fit extension molecule without core")
    if dev_common.size != np.unique(np.concatenate(list(dev_graphs.values()))).size:
        raise RuntimeError("Dev extension molecule without core")
    # occurrence counts (all graphs; restrict to scope)
    fit_occ = {name: _occ_counts(split, t, fit_graphs[name]) for name, t in type_ids.items()}
    dev_occ = {name: _occ_counts(split, t, dev_graphs[name]) for name, t in type_ids.items()}
    fit_core_occ = _occ_counts(split, core_id, fit_common)
    dev_core_occ = _occ_counts(split, core_id, dev_common)
    # verify Fit total occurrences against the dictionary
    for name, t in type_ids.items():
        got = int(sum(_occ_counts(split, t, fit_graphs[name])))
        if got != int(TGC.load_dict(split)["occ_freq"][t]):
            raise RuntimeError(f"{split}/{name}: occurrence count mismatch")
    # Replay checks
    full_dir = A.STRUCT / "structure_preserving_shared_computation_v0" / "results" / f"p0_{split}_CACHE-LEGACY"
    ref = np.load(full_dir / "best_predictions.npz")
    replay_dev = float(np.max(np.abs(pred["dev"]["FULL"][dev] - np.asarray(ref["dev_pred_raw"], np.float64))))
    contrib = np.load(A.PREV / "analysis" / f"contrib_{split}.npz")
    replay_oof = 0.0
    for name, t in type_ids.items():
        m = np.asarray(contrib["type_id"]) == int(t)
        g = np.asarray(contrib["graph"], np.int64)[m]
        po = np.asarray(contrib["pred_orig"], np.float64)[m]
        replay_oof = max(replay_oof, float(np.max(np.abs(pred["fit"]["FULL"][g] - po))))
    if replay_dev > 1e-5 or replay_oof > 1e-5:
        raise RuntimeError(f"{split}: checkpoint replay mismatch {replay_dev}/{replay_oof}")

    # direct construction with maps
    def make_records(graphs: np.ndarray, graph_lists: Mapping[str, np.ndarray],
                     occ_lists: Mapping[str, np.ndarray], core_counts: np.ndarray,
                     preds: Mapping[str, np.ndarray], y: np.ndarray,
                     scaffold: np.ndarray) -> list[dict[str, Any]]:
        maps = {name: {int(g): int(c) for g, c in zip(graph_lists[name].tolist(), occ_lists[name].tolist())}
                for name in type_ids}
        rows = []
        for i, g in enumerate(graphs.tolist()):
            rec = {"graph": int(g), "row_id": int(row_id[g]), "scaffold": str(scaffold[i]),
                   "y": float(y[g]), "pred_full": float(preds["FULL"][g]),
                   "occ_core": int(core_counts[i])}
            for name in type_ids:
                rec[f"occ_{name}"] = int(maps[name].get(int(g), 0))
            rows.append(rec)
        return rows

    fit_scaf = A.scaffold_for_graphs(split, fit_common)
    dev_scaf = A.scaffold_for_graphs(split, dev_common)
    fit_rec = make_records(fit_common, fit_graphs, fit_occ, fit_core_occ, pred["fit"], y_all, fit_scaf)
    dev_rec = make_records(dev_common, dev_graphs, dev_occ, dev_core_occ, pred["dev"], y_all, dev_scaf)

    def add_conditions(rec: dict[str, Any], i: int, preds: Mapping[str, np.ndarray],
                       graphs: np.ndarray, y: np.ndarray) -> None:
        g = int(graphs[i])
        pf = float(preds["FULL"][g])
        rec["pred_full"] = pf
        for cond in ("T1", "T2", "T3", "CORE", "EXT", "BOTH"):
            pm = float(preds[cond][g])
            d = pf - pm
            c = (y[g] - pm) ** 2 - (y[g] - pf) ** 2
            rec[f"pred_{cond}"] = pm
            rec[f"delta_{cond}"] = d
            rec[f"C_{cond}"] = c

    for i, r in enumerate(fit_rec):
        add_conditions(r, i, pred["fit"], fit_common, y_all)
    for i, r in enumerate(dev_rec):
        add_conditions(r, i, pred["dev"], dev_common, y_all)

    def summarize(recs: list[dict[str, Any]], cond: str, mask: np.ndarray,
                  split_name: str) -> dict[str, Any]:
        sub = [r for r, keep in zip(recs, mask.tolist()) if keep]
        if not sub:
            return {"n": 0}
        d = np.asarray([r[f"delta_{cond}"] for r in sub], np.float64)
        c = np.asarray([r[f"C_{cond}"] for r in sub], np.float64)
        y = np.asarray([r["y"] for r in sub], np.float64)
        pf = np.asarray([r["pred_full"] for r in sub], np.float64)
        pm = np.asarray([r[f"pred_{cond}"] for r in sub], np.float64)
        scaf = np.asarray([r["scaffold"] for r in sub], dtype=str)
        occ_key = {"T1": "occ_T1", "T2": "occ_T2", "T3": "occ_T3",
                   "CORE": "occ_core", "EXT": "occ_ext", "BOTH": "occ_ext"}[cond]
        if occ_key == "occ_ext":
            occ = np.asarray([sum(r[f"occ_{n}"] for n in type_ids) for r in sub], np.int64)
        else:
            occ = np.asarray([r[occ_key] for r in sub], np.int64)
        out = _stats(d, c, y, pf, pm, scaf, occ)
        out["condition"] = cond
        out["data"] = split_name
        return out

    fit_mask_all = {name: np.asarray([r[f"occ_{name}"] > 0 for r in fit_rec]) for name in type_ids}
    dev_mask_all = {name: np.asarray([r[f"occ_{name}"] > 0 for r in dev_rec]) for name in type_ids}
    fit_occ_ext = np.asarray([sum(r[f"occ_{n}"] for n in type_ids) for r in fit_rec], np.int64)
    dev_occ_ext = np.asarray([sum(r[f"occ_{n}"] for n in type_ids) for r in dev_rec], np.int64)
    body: dict[str, Any] = {
        "schema": "dsna-carboxyl-response-v1", "round": A.ROUND_ID, "split": split,
        "config_sha256": A.CONFIG_SHA256, "replay": {"dev_max_abs": replay_dev,
                                                      "oof_max_abs": replay_oof},
        "checkpoint_meta": meta,
        "types": {name: {"type_id": int(t), "type_key": key_by_name[name]}
                  for name, t in type_ids.items()},
        "scope": {"fit": int(fit_common.size), "dev": int(dev_common.size),
                  "fit_all_extension_molecules": int(len(set(np.concatenate(list(fit_graphs.values()))))),
                  "dev_all_extension_molecules": int(len(set(np.concatenate(list(dev_graphs.values())))))},
        "fit": {"per_type": {name: summarize(fit_rec, name, fit_mask_all[name], "FitOOF")
                             for name in type_ids},
                "core": summarize(fit_rec, "CORE", np.ones(len(fit_rec), bool), "FitOOF"),
                "ext": summarize(fit_rec, "EXT", np.ones(len(fit_rec), bool), "FitOOF"),
                "both": summarize(fit_rec, "BOTH", np.ones(len(fit_rec), bool), "FitOOF")},
        "dev": {"per_type": {name: summarize(dev_rec, name, dev_mask_all[name], "Dev")
                             for name in type_ids},
                "core": summarize(dev_rec, "CORE", np.ones(len(dev_rec), bool), "Dev"),
                "ext": summarize(dev_rec, "EXT", np.ones(len(dev_rec), bool), "Dev"),
                "both": summarize(dev_rec, "BOTH", np.ones(len(dev_rec), bool), "Dev")},
    }
    # interaction on common set
    for label, recs in (("fit", fit_rec), ("dev", dev_rec)):
        d = np.asarray([r["delta_BOTH"] - r["delta_CORE"] - r["delta_EXT"] for r in recs], np.float64)
        c = np.asarray([r["C_BOTH"] - r["C_CORE"] - r["C_EXT"] for r in recs], np.float64)
        scaf = np.asarray([r["scaffold"] for r in recs], dtype=str)
        uniq = np.unique(scaf)
        means = np.asarray([d[scaf == s].mean() for s in uniq])
        dc = np.asarray([r["delta_CORE"] for r in recs], np.float64)
        de = np.asarray([r["delta_EXT"] for r in recs], np.float64)
        body[label]["interaction"] = {
            "n": int(d.size), "mean": float(d.mean()), "median": float(np.median(d)),
            "iqr": [float(np.quantile(d, 0.25)), float(np.quantile(d, 0.75))],
            "sign_positive_fraction": float(np.mean(d > 0)),
            "scaffold_between_sd": float(np.std(means, ddof=1)) if means.size > 1 else 0.0,
            "contrib_mean": float(c.mean()),
            "core_ext_delta_correlation": float(np.corrcoef(dc, de)[0, 1]),
            "core_ext_same_sign_fraction": float(np.mean(np.sign(dc) == np.sign(de))),
            "core_ext_median_increment": float(np.median(de - dc)),
        }
        # patterns and sign agreement
        pats = {}
        for r in recs:
            key = "+".join(n for n in type_ids if r[f"occ_{n}"] > 0)
            pats.setdefault(key, []).append(r)
        body[label]["patterns"] = {
            key: {"n": len(v),
                  "delta_ext_mean": float(np.mean([x["delta_EXT"] for x in v])),
                  "delta_core_mean": float(np.mean([x["delta_CORE"] for x in v])),
                  "delta_both_mean": float(np.mean([x["delta_BOTH"] for x in v]))}
            for key, v in sorted(pats.items())}
        # cross-type sign agreement on molecules with pairs
        agree = {}
        for a in type_ids:
            for b in type_ids:
                if a >= b:
                    continue
                both = [r for r in recs if r[f"occ_{a}"] > 0 and r[f"occ_{b}"] > 0]
                if both:
                    da = np.asarray([r[f"delta_{a}"] for r in both])
                    db = np.asarray([r[f"delta_{b}"] for r in both])
                    agree[f"{a}+{b}"] = {
                        "n": len(both),
                        "same_sign_fraction": float(np.mean(np.sign(da) == np.sign(db))),
                        "median_delta_a": float(np.median(da)),
                        "median_delta_b": float(np.median(db)),
                    }
        body[label]["pair_sign_agreement"] = agree
        # family comparison
        fam = body[label]["ext"]
        body[label]["family"] = _family_compare(body[label]["per_type"], fam)

    # CSV per-molecule records
    cols = ["graph", "row_id", "scaffold", "y", "pred_full", "occ_core"] + \
           [f"occ_{n}" for n in type_ids] + \
           [f"pred_{c}" for c in ("T1", "T2", "T3", "CORE", "EXT", "BOTH")] + \
           [f"delta_{c}" for c in ("T1", "T2", "T3", "CORE", "EXT", "BOTH")] + \
           [f"C_{c}" for c in ("T1", "T2", "T3", "CORE", "EXT", "BOTH")]
    csv_path = A.ANALYSIS / f"carboxyl_molecules_{split}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in fit_rec:
            w.writerow({k: r.get(k, "") for k in cols})
        for r in dev_rec:
            rr = dict(r)
            rr["scaffold"] = "DEV:" + str(rr["scaffold"])
            w.writerow({k: rr.get(k, "") for k in cols})
    body["csv"] = str(csv_path.relative_to(A.ROUND))
    A.write_json(A.ANALYSIS / f"carboxyl_response_{split}.json", body)
    A.log(f"carboxyl {split}: fit n={fit_common.size} dev n={dev_common.size} "
          f"replay={replay_dev:.1e}/{replay_oof:.1e}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=list(A.SPLITS))
    args = parser.parse_args()
    run(args.split)


if __name__ == "__main__":
    main()

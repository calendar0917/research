"""Analysis: main table, paired bootstraps, support stratification, figures."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import rs_common as C

BOOT = C.BOOTSTRAP_RESAMPLES
SEED = C.BOOTSTRAP_SEED


def _load_runs() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(C.RESULTS.glob("*/*/*/run.json")):
        r = C.read_json(path)
        frac = float(r.get("data", {}).get("fit_fraction", 1.0))
        rows.append({
            "split": r["split"], "mode": r["mode"], "arm": r["arm"],
            "seed": int(r["seed"]), "fit_fraction": frac,
            "dir": str(path.parent.relative_to(C.ROUND)),
            "params": int(r["parameters"]["n_parameters"]),
            "best_epoch": int(r["best"]["epoch"]),
            "best_dev": float(r["best"]["dev_rmse_raw"]),
            "best_train": float(r["best"]["train_rmse_raw"]),
            "final_dev": float(r["final"]["dev_rmse_raw"]),
            "final_train": float(r["final"]["train_rmse_raw"]),
            "final_dev_mae": float(r["final"]["dev_mae_raw"]),
            "final_train_mae": float(r["final"]["train_mae_raw"]),
            "last20_dev": float(r["last20"]["dev_rmse_raw"]),
            "epochs": int(r["epochs_run"]),
            "stopped_early": bool(r["stopped_early"]),
            "gpu_hours": float(r["gpu_hours"]),
            "fit_graphs": int(r["data"]["fit_graphs"]),
            "dev_graphs": int(r["data"]["dev_graphs"]),
            "p_roles": int(r["data"]["p_roles"]),
            "transform": r["data"]["transform"],
            "calibration": r.get("calibration", {}),
            "init_act": r.get("initial_activation_norms"),
        })
    return rows


def table() -> dict[str, Any]:
    rows = _load_runs()
    C.write_json(C.ANALYSIS / "main_table.json", rows)
    keys = ["split", "mode", "arm", "fit_fraction", "params", "best_epoch",
            "best_dev", "best_train", "final_dev", "final_train", "last20_dev",
            "epochs", "p_roles", "gpu_hours"]
    with (C.ANALYSIS / "main_table.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in keys})
    lines = ["| split | mode | arm | frac | params | best ep | best Dev | best Fit | final Dev | final Fit | last20 Dev | epochs | A100·h |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['split']} | {r['mode']} | {r['arm']} | {r['fit_fraction']:.2f} | "
            f"{r['params']} | {r['best_epoch']} | {r['best_dev']:.4f} | "
            f"{r['best_train']:.4f} | {r['final_dev']:.4f} | {r['final_train']:.4f} | "
            f"{r['last20_dev']:.4f} | {r['epochs']} | {r['gpu_hours']:.4f} |")
    (C.ANALYSIS / "main_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # research route evidence matrix
    route = {}
    for r in rows:
        key = f"{r['split']}/{r['mode']}/{r['arm']}"
        route[key] = {"best_dev": r["best_dev"], "final_dev": r["final_dev"],
                      "best_fit": r["best_train"], "params": r["params"],
                      "epochs": r["epochs"], "fit_fraction": r["fit_fraction"]}
    C.write_json(C.ANALYSIS / "route_matrix.json", route)
    total = float(np.sum([r["gpu_hours"] for r in rows]))
    C.write_json(C.ANALYSIS / "budget.json", {
        "runs": len(rows), "gpu_hours_total": total,
        "a100_hours_by_split": {
            s: float(np.sum([r["gpu_hours"] for r in rows if r["split"] == s]))
            for s in sorted({r["split"] for r in rows})},
        "a100_hours_by_mode": {
            m: float(np.sum([r["gpu_hours"] for r in rows if r["mode"] == m]))
            for m in sorted({r["mode"] for r in rows})},
        "target": 12.0, "hard_cap": 14.0,
    })
    C.log(f"main table: {len(rows)} runs, {total:.3f} A100·h")
    return {"rows": rows, "total_a100_hours": total}


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------


def _pred(run_dir: Path) -> dict[str, np.ndarray]:
    with np.load(run_dir / "best_predictions.npz", allow_pickle=False) as handle:
        return {k: np.asarray(handle[k]) for k in handle.files}


def _clusters_for(split: str) -> dict[int, str]:
    info = C.load_split(split)
    return info["scaffold_by_row"]


def _run_dir(split: str, mode: str, arm: str, frac: float) -> Path:
    suffix = "" if frac >= 1.0 else f"_frac{int(round(frac * 100))}"
    return C.RESULTS / split / mode / f"{arm}_s0{suffix}"


def _bootstrap_pair(split: str, pa: dict, pb: dict) -> dict[str, Any]:
    ra = np.asarray(pa["dev_row_id"])
    rb = np.asarray(pb["dev_row_id"])
    if not np.array_equal(ra, rb):
        order_a = np.argsort(ra)
        order_b = np.argsort(rb)
        pa = {k: np.asarray(v)[order_a] for k, v in pa.items()}
        pb = {k: np.asarray(v)[order_b] for k, v in pb.items()}
        ra = np.asarray(pa["dev_row_id"])
        rb = np.asarray(pb["dev_row_id"])
        if not np.array_equal(ra, rb):
            raise RuntimeError("dev rows do not align")
    y = np.asarray(pa["dev_y_raw"], np.float64)
    ea = np.asarray(pa["dev_pred_raw"], np.float64) - y
    eb = np.asarray(pb["dev_pred_raw"], np.float64) - y
    rng = np.random.default_rng(SEED)
    n = y.size
    deltas = np.zeros(BOOT)
    for b in range(BOOT):
        s = rng.integers(0, n, n)
        deltas[b] = (np.sqrt(np.mean(ea[s] ** 2)) - np.sqrt(np.mean(eb[s] ** 2)))
    rmse_a = float(np.sqrt(np.mean(ea ** 2)))
    rmse_b = float(np.sqrt(np.mean(eb ** 2)))
    clusters = _clusters_for(split)
    cl = np.asarray([clusters[int(r)] for r in ra.tolist()], dtype=object)
    uniq = np.asarray(sorted(set(cl.tolist())), dtype=object)
    members = {c: np.flatnonzero(cl == c) for c in uniq.tolist()}
    rng2 = np.random.default_rng(SEED)
    cdelta = np.zeros(BOOT)
    for b in range(BOOT):
        pick = rng2.integers(0, uniq.size, uniq.size)
        rows = np.concatenate([members[uniq[i]] for i in pick.tolist()])
        cdelta[b] = (np.sqrt(np.mean(ea[rows] ** 2))
                     - np.sqrt(np.mean(eb[rows] ** 2)))
    return {
        "rmse_a": rmse_a, "rmse_b": rmse_b, "gain": rmse_a - rmse_b,
        "molecule_bootstrap": {
            "gain_mean": float(deltas.mean()),
            "ci_low": float(np.quantile(deltas, 0.025)),
            "ci_high": float(np.quantile(deltas, 0.975)),
            "fraction_positive": float(np.mean(deltas > 0)),
            "resamples": BOOT, "seed": SEED,
        },
        "scaffold_cluster_bootstrap": {
            "gain_mean": float(cdelta.mean()),
            "ci_low": float(np.quantile(cdelta, 0.025)),
            "ci_high": float(np.quantile(cdelta, 0.975)),
            "fraction_positive": float(np.mean(cdelta > 0)),
            "n_clusters": int(uniq.size), "resamples": BOOT, "seed": SEED,
        },
        "n_dev": int(n),
    }


def compare_mode(split: str, mode_a: str, arm_a: str, mode_b: str, arm_b: str,
                 frac_a: float = 1.0, frac_b: float = 1.0) -> dict[str, Any]:
    """gain = RMSE(a control) - RMSE(b candidate); positive = b better."""
    da = _run_dir(split, mode_a, arm_a, frac_a)
    db = _run_dir(split, mode_b, arm_b, frac_b)
    for d in (da, db):
        if not (d / "best_predictions.npz").is_file():
            return {"comparison": f"{arm_b}[{mode_b}] - {arm_a}[{mode_a}]",
                    "status": "missing", "missing": str(d)}
    out = {"split": split, "mode_a": mode_a, "mode_b": mode_b,
           "arm_a_control": arm_a, "arm_b_candidate": arm_b,
           "fit_fraction_a": frac_a, "fit_fraction_b": frac_b,
           "status": "ok"}
    out.update(_bootstrap_pair(split, _pred(da), _pred(db)))
    return out


def compare(split: str, mode: str, arm_a: str, arm_b: str,
            frac: float = 1.0) -> dict[str, Any]:
    return compare_mode(split, mode, arm_a, mode, arm_b, frac, frac)


def standard_comparisons(splits: Sequence[str]) -> list[dict[str, Any]]:
    """Pre-registered contrasts that exist in the table."""
    runs = {(r["split"], r["mode"], r["arm"], r["fit_fraction"]) for r in _load_runs()}
    plan = [
        ("CORE", "FREE-LOG", "LINEAR"), ("CORE", "FREE-LOG", "COUNT"),
        ("CORE", "FREE-LOG", "FREE-RMS128"),
        ("CORE", "FREE-LOG", "FREE-LOG-RIDGE0.01"),
        ("CORE", "FREE-LOG", "FREE-LOG-RIDGE0.1"),
        ("CORE", "FREE-LOG", "SHARE-LIN-REAL"),
        ("CORE", "SHARE-LIN-NULL", "SHARE-LIN-REAL"),
        ("CORE", "SHARE-LIN-XPCA", "SHARE-LIN-REAL"),
        ("CORE", "FREE-LOG", "SLOT-REAL"),
        ("CORE", "SLOT-NULL", "SLOT-REAL"),
        ("CORE", "FREE-LOG", "HYBRID-REAL"),
        ("CORE", "HYBRID-NULL", "HYBRID-REAL"),
        ("CORE", "SHARE-LIN-REAL", "SHARE-LIN-REAL-K32"),
        ("CORE", "FREE-LOG", "LOCAL-S"),
        ("CORE", "LOCAL-S", "LOCAL-V"),
        ("CORE", "EARLY-S", "LOCAL-S"),
        ("CORE", "EARLY-S", "LOCAL-V"),
        ("ALL", "FREE-LOG", "SHARE-LIN-REAL"),
        ("ALL", "SHARE-LIN-NULL", "SHARE-LIN-REAL"),
        ("ALL", "SHARE-LIN-REAL", "FREE-LOG"),
    ]
    out = []
    for split in splits:
        for mode, a, b in plan:
            if (split, mode, a, 1.0) in runs and (split, mode, b, 1.0) in runs:
                res = compare(split, mode, a, b)
                res["comparison"] = f"{b} vs {a} [{mode}]"
                out.append(res)
        # coverage contrast CORE -> ALL (same arm)
        for arm in ("SHARE-LIN-REAL", "FREE-LOG", "SHARE-LIN-NULL", "SLOT-REAL"):
            if (split, "CORE", arm, 1.0) in runs and (split, "ALL", arm, 1.0) in runs:
                res = compare_mode(split, "CORE", arm, "ALL", arm)
                res["comparison"] = f"{arm}: ALL vs CORE"
                out.append(res)
        if (split, "ALL", "SHARE-LIN-REAL", 1.0) in runs and (split, "CORE", "FREE-LOG", 1.0) in runs:
            res = compare_mode(split, "CORE", "FREE-LOG", "ALL", "SHARE-LIN-REAL")
            res["comparison"] = "SHARE-LIN-REAL[ALL] vs FREE-LOG[CORE]"
            out.append(res)
        if (split, "ALL", "HYBRID-REAL", 1.0) in runs:
            res = compare_mode(split, "ALL", "SHARE-LIN-REAL", "ALL", "HYBRID-REAL")
            res["comparison"] = "HYBRID-REAL vs SHARE-LIN-REAL [ALL]"
            out.append(res)
            res = compare_mode(split, "ALL", "HYBRID-NULL", "ALL", "HYBRID-REAL")
            res["comparison"] = "HYBRID-REAL vs HYBRID-NULL [ALL]"
            out.append(res)
        # label efficiency
        for frac in (0.25, 0.5):
            for arm in ("SHARE-LIN-REAL", "SHARE-LIN-NULL"):
                if (split, "CORE", arm, frac) in runs:
                    res = compare(split, "CORE", "FREE-LOG", arm, frac=frac)
                    res["comparison"] = f"{arm} vs FREE-LOG at {frac:.0%} labels"
                    out.append(res)
    for r in out:
        if r.get("status") == "ok":
            r["label"] = r["comparison"]
    return out


# ---------------------------------------------------------------------------
# support stratification
# ---------------------------------------------------------------------------


def stratify(splits: Sequence[str]) -> dict[str, Any]:
    rows = _load_runs()
    out: dict[str, Any] = {}
    for split in splits:
        p0_path = C.ANALYSIS / f"p0_support_{split}.json"
        if not p0_path.is_file():
            continue
        p0 = C.read_json(p0_path)
        pg = p0["per_graph"]
        row_ids = np.asarray(pg["row_ids"], np.int64)
        is_fit = np.asarray(pg["is_fit"], bool)
        trunc = np.asarray(pg["truncated_mass"], float)
        never = np.asarray(pg["never_mass"], float)
        df = np.asarray(pg["mean_role_df"], float)
        keep = np.flatnonzero(~is_fit)
        dev_ids = row_ids[keep]
        q_trunc = np.quantile(trunc[keep], [0.5, 0.8])
        q_df = np.quantile(df[keep], [0.2, 0.5])
        bins = {
            "truncated_mass_low": trunc[keep] <= q_trunc[0],
            "truncated_mass_high": trunc[keep] > q_trunc[0],
            "unseen_mass_gt0": never[keep] > 0,
            "low_support_df_bottom20": df[keep] <= q_df[0],
            "high_support_df_top50": df[keep] > q_df[1],
        }
        out[split] = {"thresholds": {"truncated_median": float(q_trunc[0]),
                                     "df_q20": float(q_df[0]), "df_median": float(q_df[1])},
                      "models": {}}
        for r in rows:
            if r["split"] != split or r["fit_fraction"] < 1.0:
                continue
            suffix = ""
            p = C.ROUND / r["dir"] / "best_predictions.npz"
            if not p.is_file():
                continue
            with np.load(p, allow_pickle=False) as handle:
                pred = {k: np.asarray(handle[k]) for k in handle.files}
            pr_id = pred["dev_row_id"]
            order = np.argsort(pr_id)
            pred = {k: v[order] for k, v in pred.items()}
            if not np.array_equal(pred["dev_row_id"], dev_ids):
                continue
            resid = pred["dev_pred_raw"] - pred["dev_y_raw"]
            key = f"{r['mode']}/{r['arm']}"
            out[split]["models"][key] = {
                name: {
                    "n": int(mask.sum()),
                    "rmse": float(np.sqrt(np.mean(resid[mask] ** 2))),
                }
                for name, mask in bins.items()
            }
            out[split]["models"][key]["all"] = {
                "n": int(resid.size), "rmse": float(np.sqrt(np.mean(resid ** 2)))}
    C.write_json(C.ANALYSIS / "support_stratification.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="all")
    parser.add_argument("--splits", default="D0")
    args = parser.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    if args.task in ("table", "all"):
        table()
    if args.task in ("compare", "all"):
        comps = standard_comparisons(splits)
        C.write_json(C.ANALYSIS / f"comparisons_{'_'.join(splits)}.json", comps)
        for c in comps:
            if c.get("status") == "ok":
                C.log(f"{c['comparison']}: {c['rmse_a']:.4f} -> {c['rmse_b']:.4f} "
                      f"gain {c['gain']:+.4f} "
                      f"[{c['molecule_bootstrap']['ci_low']:+.4f},"
                      f"{c['molecule_bootstrap']['ci_high']:+.4f}]")
    if args.task in ("stratify", "all"):
        stratify(splits)


if __name__ == "__main__":
    main()

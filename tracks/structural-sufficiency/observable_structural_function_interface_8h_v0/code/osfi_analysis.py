"""Analysis for branch A and the frozen oracle screen; figures and verdict.

Only frozen artifacts are read: the arm metrics/predictions written by the formal
runs, the frozen panel manifest, the frozen oracle metrics and the radius-2
support table.  Nothing here retrains or re-selects anything.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import osfi_common as C
import osfi_cut as K

ARMS_A = ["FULL", "CUT-DENSE-BIND", "CUT-DENSE-MEAN"]
DATASETS = ["mollipo", "zinc"]


# ------------------------------------------------------------------- catalogue
def _union_find(nodes: Sequence[int], edges: Sequence[tuple[int, int]]) -> dict[int, int]:
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for n in nodes:
        find(int(n))
    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return {n: find(n) for n in list(parent)}


def catalogue_edits(lipo: dict[str, Any]) -> dict[str, Any]:
    """Recompute the frozen real-edit catalogue identity and direction.

    For every catalogue row the two molecules are re-cut from their own SMILES and
    the stored ``(c_key, s_key, cut_bond_type)`` must be recoverable on both
    ends; the stored canonical direction must equal ``s_key_a > s_key_b``.
    """
    C.verify_sha(C.CATALOGUE, "catalogue_pairs")
    raw = C.read_csv_rows(C.CATALOGUE)
    pos_of = {int(r): i for i, r in enumerate(lipo["row_ids"].tolist())}
    fit_set = set(int(v) for v in lipo["fit_rows"].tolist())
    dev_set = set(int(v) for v in lipo["dev_rows"].tolist())
    cache: dict[int, list[dict[str, Any]]] = {}

    def cuts_for(pos: int) -> list[dict[str, Any]]:
        if pos not in cache:
            cache[pos] = K.rdkit_cuts(lipo["mols"][pos],
                                      max_s=C.CUT["max_small_side_atoms"],
                                      min_c=C.CUT["min_context_atoms"],
                                      ratio=C.CUT["min_context_to_small_ratio"])
        return cache[pos]

    rows: list[dict[str, Any]] = []
    excluded_not_train = 0
    identity_fail = 0
    direction_fail = 0
    for r in raw:
        a_raw, b_raw = int(r["row_a"]), int(r["row_b"])
        if a_raw not in pos_of or b_raw not in pos_of:
            excluded_not_train += 1
            continue
        pa, pb = pos_of[a_raw], pos_of[b_raw]
        c_key, saa, sbb = r["c_key"], r["s_key_a"], r["s_key_b"]
        bt = int(r["cut_bond_type"])
        hit_a = [c for c in cuts_for(pa) if c["C_key"] == c_key and c["S_key"] == saa
                 and int(c["bond_code"]) == bt]
        hit_b = [c for c in cuts_for(pb) if c["C_key"] == c_key and c["S_key"] == sbb
                 and int(c["bond_code"]) == bt]
        head = r["transform_id"].split("|")[0].split(">")
        ok_dir = len(head) == 2 and head[0] == saa and head[1] == sbb and saa != sbb
        if not hit_a or not hit_b:
            identity_fail += 1
            continue
        if not ok_dir:
            direction_fail += 1
        cell = ("FF" if (pa in fit_set and pb in fit_set)
                else "DD" if (pa in dev_set and pb in dev_set) else "DF")
        rows.append({"pair_id": r["pair_id"], "a": pa, "b": pb, "a_raw": a_raw, "b_raw": b_raw,
                     "c_key": c_key, "s_key_a": saa, "s_key_b": sbb, "bond_code": bt,
                     "transform_id": r["transform_id"], "cell": cell,
                     "n_candidates_a": len(hit_a), "n_candidates_b": len(hit_b),
                     "unique_cut_context_strict": bool(
                         len(hit_a) == 1 and len(hit_b) == 1
                         and hit_a[0]["cut_sha256"] == hit_a[0]["cut_sha256"])})

    mol_edges = [(r["a"], r["b"]) for r in rows]
    comp = _union_find([], mol_edges)
    comp_key = [comp[r["a"]] for r in rows]
    uniq = {k: i for i, k in enumerate(sorted(set(comp_key)))}
    for r, k in zip(rows, comp_key):
        r["component"] = uniq[k]
    # exact-transform support in Fit-Fit pairs inside another component
    support: dict[str, set[int]] = {}
    for r in rows:
        if r["cell"] == "FF":
            support.setdefault(r["transform_id"], set()).add(r["component"])
    for r in rows:
        r["support_other_component"] = bool(
            support.get(r["transform_id"], set()) - {r["component"]})
    return {
        "rows": rows,
        "n_catalogue": int(len(raw)),
        "n_excluded_not_official_train": int(excluded_not_train),
        "n_identity_failures": int(identity_fail),
        "n_direction_failures": int(direction_fail),
        "n_pairs": int(len(rows)),
        "n_components": int(len(uniq)),
        "n_dd_pairs": int(sum(1 for r in rows if r["cell"] == "DD")),
        "n_dd_components": int(len({r["component"] for r in rows if r["cell"] == "DD"})),
        "n_dd_supported_other_component": int(sum(1 for r in rows if r["cell"] == "DD"
                                                  and r["support_other_component"])),
        "cut_cache_molecules": int(len(cache)),
        "sha256": C.EXPECTED_SHA["catalogue_pairs"],
    }


# --------------------------------------------------------------- arm summaries
def load_arm(dataset: str, arm: str) -> dict[str, Any]:
    path = C.RESULTS / "branchA" / dataset / arm / "metrics.json"
    if not path.exists():
        return {"status": "MISSING", "path": str(path)}
    return C.read_json(path)


def load_predictions(dataset: str, arm: str) -> dict[str, Any]:
    path = C.RESULTS / "branchA" / dataset / arm / "predictions.npz"
    z = np.load(path)
    return {k: z[k] for k in z.files}


def paired_gain(a: np.ndarray, b: np.ndarray, groups: np.ndarray, seed: int = C.BOOT_SEED) -> dict[str, Any]:
    """Component-equal difference of two absolute-error vectors with a CI."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) == 0:
        return {"macro": float("nan"), "ci": [float("nan")] * 2, "n_groups": 0}
    per = np.asarray([a[groups == g].mean() - b[groups == g].mean() for g in uniq])
    rng = np.random.default_rng(seed)
    draws = per[rng.integers(0, len(per), size=(C.N_BOOT, len(per)))].mean(1)
    return {"macro": float(per.mean()),
            "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
            "n_groups": int(len(per)),
            "positive_groups": int((per > 0).sum())}


def branch_a_summary(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"datasets": {}}
    for ds in DATASETS:
        sel = {arm: metrics.get(f"{ds}:{arm}", {}) for arm in ARMS_A}
        if any(v.get("status") == "MISSING" for v in sel.values()):
            out["datasets"][ds] = {"status": "MISSING_ARMS",
                                   "present": [a for a, v in sel.items() if v.get("status") != "MISSING"]}
            continue
        ram = "rmse" if ds == "mollipo" else "mae"
        best = {a: sel[a]["best"][ram] for a in ARMS_A}
        final = {a: sel[a]["final"][ram] for a in ARMS_A}
        last20 = {a: sel[a]["last20"][ram] for a in ARMS_A}
        threshold = 0.020 if ds == "mollipo" else 0.003
        gain = best["CUT-DENSE-MEAN"] - best["CUT-DENSE-BIND"]
        consistent = ((final["CUT-DENSE-MEAN"] - final["CUT-DENSE-BIND"]) > 0
                      or (last20["CUT-DENSE-MEAN"] - last20["CUT-DENSE-BIND"]) > 0)
        carrier_limit = 0.600 if ds == "mollipo" else 0.090
        carrier = (best["CUT-DENSE-BIND"] <= carrier_limit
                   and best["CUT-DENSE-BIND"] <= 1.12 * best["FULL"])
        rec = {
            "best": best, "final": final, "last20": last20,
            "metric": ram,
            "binding_gain_mean_minus_bind": float(gain),
            "binding_threshold": float(threshold),
            "binding_signal": bool(gain >= threshold and consistent),
            "binding_direction_consistent": bool(consistent),
            "carrier_limit": float(carrier_limit),
            "carrier_ratio_vs_full": float(best["CUT-DENSE-BIND"] / best["FULL"]),
            "carrier_eligible": bool(carrier),
            "n_parameters": {a: sel[a]["n_parameters"] for a in ARMS_A},
            "train_eval_gap": {a: {"best_train_loss": sel[a]["best"]["train_loss"],
                                   "final_train_loss": sel[a]["final"]["train_loss"],
                                   "best": sel[a]["best"][ram],
                                   "final": sel[a]["final"][ram]} for a in ARMS_A},
            "mixing_after_training": {a: sel[a].get("mixing_after_training", {})
                                      for a in ARMS_A},
            "epochs": {a: sel[a]["epochs"] for a in ARMS_A},
            "seconds": {a: sel[a]["seconds"] for a in ARMS_A},
            "optimizer_steps": {a: sel[a]["optimizer_steps"] for a in ARMS_A},
        }
        frac = []
        for arm in ARMS_A:
            mix = sel[arm].get("mixing_after_training") or {}
            if mix:
                frac.append(float(np.mean([v["nontrivial_fraction"] for v in mix.values()])))
        rec["mean_nontrivial_fraction_after"] = float(np.mean(frac)) if frac else None
        rec["weak_binding_intervention"] = bool(frac and np.mean(frac) < 0.30)
        out["datasets"][ds] = rec
    return out


# ------------------------------------------------------------ MolLipo edit test
def lipo_edit_metrics(lipo: dict[str, Any], edits: dict[str, Any],
                      metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    y = np.asarray(lipo["labels"], dtype=np.float64)
    dd = [r for r in edits["rows"] if r["cell"] == "DD"]
    out: dict[str, Any] = {
        "n_dev_dev_pairs": len(dd),
        "n_dev_dev_components": int(len({r["component"] for r in dd})),
        "n_supported_other_component": int(sum(1 for r in dd if r["support_other_component"])),
        "n_strict_unique_cut_context": int(sum(1 for r in dd if r["unique_cut_context_strict"])),
        "arms": {},
    }
    for arm in ARMS_A:
        m = metrics.get(f"mollipo:{arm}", {})
        if m.get("status") == "MISSING":
            continue
        preds = load_predictions("mollipo", arm)
        pred_of = {int(p): float(v) for p, v in zip(preds["eval_index"], preds["best"])}
        recs = []
        for r in dd:
            if r["a"] not in pred_of or r["b"] not in pred_of:
                continue
            recs.append({
                "component": r["component"],
                "err": abs((pred_of[r["b"]] - pred_of[r["a"]]) - (y[r["b"]] - y[r["a"]])),
                "true": y[r["b"]] - y[r["a"]],
                "pred": pred_of[r["b"]] - pred_of[r["a"]],
                "support_other": r["support_other_component"],
                "strict": r["unique_cut_context_strict"],
            })
        if not recs:
            out["arms"][arm] = {"status": "NO_PREDICTIONS"}
            continue

        def summarise(subset):
            if not subset:
                return {"n": 0}
            err = np.asarray([x["err"] for x in subset])
            true = np.asarray([x["true"] for x in subset])
            pred = np.asarray([x["pred"] for x in subset])
            comp = np.asarray([x["component"] for x in subset])
            return {
                "n": int(len(subset)),
                "n_components": int(len(np.unique(comp))),
                "delta_mae": float(err.mean()),
                "component_equal_delta_mae": C.boot_ci_groups(err, comp),
                "delta_rmse": float(np.sqrt((err ** 2).mean())),
                "direction": C.direction_accuracy(true, pred, floor=0.10),
                "amplitude_ratio": C.amplitude_ratio(true, pred),
                "corr": C.pearson(true, pred),
            }

        out["arms"][arm] = {
            "all": summarise(recs),
            "supported_other_component": summarise([x for x in recs if x["support_other"]]),
            "strict_unique_cut_context": summarise([x for x in recs if x["strict"]]),
            "per_pair": {"component": [x["component"] for x in recs],
                         "err": [x["err"] for x in recs]},
        }
    # paired component-equal comparisons
    pairs = {}
    if all(f"mollipo:{a}" in metrics and metrics[f"mollipo:{a}"].get("status") != "MISSING"
           for a in ("CUT-DENSE-BIND", "CUT-DENSE-MEAN", "FULL")):
        per: dict[str, np.ndarray] = {}
        for arm in ARMS_A:
            per_arm = out["arms"][arm]["all"]
            preds = load_predictions("mollipo", arm)
            pred_of = {int(p): float(v) for p, v in zip(preds["eval_index"], preds["best"])}
            rows = []
            for r in dd:
                if r["a"] in pred_of and r["b"] in pred_of:
                    rows.append((r["component"],
                                 abs((pred_of[r["b"]] - pred_of[r["a"]]) - (y[r["b"]] - y[r["a"]]))))
            comp = np.asarray([x[0] for x in rows])
            per[arm] = np.asarray([x[1] for x in rows])
        if len(comp):
            pairs["mean_minus_bind"] = paired_gain(per["CUT-DENSE-MEAN"], per["CUT-DENSE-BIND"], comp)
            pairs["full_minus_bind"] = paired_gain(per["FULL"], per["CUT-DENSE-BIND"], comp)
            out["component_order"] = comp.tolist()
    out["paired_component_differences"] = pairs
    return out


# ------------------------------------------------------------------- ZINC strata
def zinc_strata(metrics: dict[str, dict[str, Any]]) -> dict[str, Any]:
    path = C.CACHE / "zinc_radius2.npz"
    if not path.exists():
        return {"status": "MISSING_SUPPORT_TABLE"}
    z = np.load(path)
    supported = z["all_supported"]
    unseen = z["unseen_fraction"]
    out: dict[str, Any] = {"n_valid": int(len(supported)),
                           "n_all_seen": int(supported.sum()),
                           "n_any_unseen": int((~supported).sum()),
                           "mean_unseen_atom_fraction": float(unseen.mean()),
                           "arms": {}}
    for arm in ARMS_A:
        m = metrics.get(f"zinc:{arm}", {})
        if m.get("status") == "MISSING":
            continue
        preds = load_predictions("zinc", arm)
        y = preds["y"]
        p = preds["best"]
        err = np.abs(y - p)
        if len(err) != len(supported):
            out["arms"][arm] = {"status": "PREDICTION_LENGTH_MISMATCH",
                                "n": int(len(err)), "expected": int(len(supported))}
            continue
        out["arms"][arm] = {
            "all": {"mae": C.mae(y, p), "rmse": C.rmse(y, p), "n": int(len(y))},
            "all_seen": {"mae": C.mae(y[supported], p[supported]),
                         "rmse": C.rmse(y[supported], p[supported]),
                         "n": int(supported.sum())},
            "any_unseen": {"mae": C.mae(y[~supported], p[~supported]),
                           "rmse": C.rmse(y[~supported], p[~supported]),
                           "n": int((~supported).sum())},
            "unseen_fraction_corr": C.pearson(unseen, err),
        }
    return out


# ---------------------------------------------------------------------- figures
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def figure_branch_a(summary: dict[str, Any]) -> list[str]:
    plt = _plt()
    made = []
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, ds, metric in ((axes[0], "mollipo", "rmse"), (axes[1], "zinc", "mae")):
        rec = summary["datasets"].get(ds, {})
        if rec.get("status") == "MISSING_ARMS" or not rec:
            ax.set_title(f"{ds}: not executed")
            ax.axis("off")
            continue
        vals = [rec["best"][a] for a in ARMS_A]
        xs = np.arange(len(ARMS_A))
        ax.bar(xs, vals, color=["#888888", "#2b6cb0", "#c05621"])
        ax.set_xticks(xs)
        ax.set_xticklabels(["FULL", "DENSE-BIND", "DENSE-MEAN"], fontsize=8)
        ax.set_ylabel(f"best eval {metric.upper()}")
        ax.set_title(f"{ds}: carrier + binding control")
        for x, v in zip(xs, vals):
            ax.text(x, v, f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    path = C.FIGURES / "fig1_branch_a_controls.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    made.append(str(path.relative_to(C.TASK)))
    return made


def figure_oracle() -> list[str]:
    path = C.ANALYSIS / "oracle_metrics.json"
    if not path.exists():
        return []
    oracle = C.read_json(path)
    mon = oracle.get("monitor", {})
    keys = ["ZERO", "PAIR", "PAIR_Q", "ORACLE_LINEAR", "ORACLE_QUAD", "ORACLE_NULL"]
    vals = [mon.get(k, {}).get("macro_over_S", {}).get("macro", float("nan")) for k in keys]
    cis = [mon.get(k, {}).get("macro_over_S", {}).get("ci", [float("nan")] * 2) for k in keys]
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    axes[0].bar(np.arange(len(keys)), vals, yerr=[[v - c[0] for v, c in zip(vals, cis)],
                                                 [c[1] - v for v, c in zip(vals, cis)]],
                color="#2b6cb0", capsize=3)
    axes[0].set_xticks(np.arange(len(keys)))
    axes[0].set_xticklabels(["ZERO", "PAIR", "PAIR_Q", "LIN", "QUAD", "NULL"], fontsize=8)
    axes[0].set_ylabel("macro delta MAE (eV)")
    axes[0].set_title("oracle screen (Monitor, non-reference)")
    eig = np.asarray(oracle.get("q_covariance_eigenvalues", []), dtype=np.float64)
    axes[1].bar(np.arange(len(eig)), np.sort(eig)[::-1], color="#805ad5")
    axes[1].set_xlabel("q covariance eigenvalue index")
    axes[1].set_ylabel("eigenvalue")
    axes[1].set_title("real reference-response spectrum")
    fig.tight_layout()
    out = C.FIGURES / "fig2_oracle_screen.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return [str(out.relative_to(C.TASK))]


def figure_response(lipo_edit: dict[str, Any], zinc: dict[str, Any]) -> list[str]:
    plt = _plt()
    made = []
    arms = [a for a in ARMS_A if a in lipo_edit.get("arms", {})]
    if arms:
        vals = [lipo_edit["arms"][a]["all"]["component_equal_delta_mae"]["macro"] for a in arms]
        cis = [lipo_edit["arms"][a]["all"]["component_equal_delta_mae"]["ci"] for a in arms]
        fig, ax = plt.subplots(figsize=(4.8, 3.2))
        ax.bar(np.arange(len(arms)), vals,
               yerr=[[v - c[0] for v, c in zip(vals, cis)], [c[1] - v for v, c in zip(vals, cis)]],
               color="#2b6cb0", capsize=3)
        ax.set_xticks(np.arange(len(arms)))
        ax.set_xticklabels([a.replace("CUT-DENSE-", "") for a in arms], fontsize=8)
        ax.set_ylabel("component-equal delta MAE")
        ax.set_title("MolLipo real Dev-Dev edits")
        fig.tight_layout()
        out = C.FIGURES / "fig3_mollipo_edit_response.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        made.append(str(out.relative_to(C.TASK)))
    if zinc.get("arms"):
        arms_z = [a for a in ARMS_A if a in zinc["arms"] and "any_unseen" in zinc["arms"][a]]
        if arms_z:
            fig, ax = plt.subplots(figsize=(5.2, 3.2))
            xs = np.arange(len(arms_z))
            seen = [zinc["arms"][a]["all_seen"]["mae"] for a in arms_z]
            unseen = [zinc["arms"][a]["any_unseen"]["mae"] for a in arms_z]
            ax.bar(xs - 0.2, seen, width=0.4, label="all radius-2 seen", color="#2b6cb0")
            ax.bar(xs + 0.2, unseen, width=0.4, label=">=1 unseen", color="#c05621")
            ax.set_xticks(xs)
            ax.set_xticklabels([a.replace("CUT-DENSE-", "") for a in arms_z], fontsize=8)
            ax.set_ylabel("Valid MAE")
            ax.legend(fontsize=7)
            ax.set_title("ZINC local-structure strata")
            fig.tight_layout()
            out = C.FIGURES / "fig4_zinc_support_strata.png"
            fig.savefig(out, dpi=150)
            plt.close(fig)
            made.append(str(out.relative_to(C.TASK)))
    return made

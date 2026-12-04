"""Tables, paired bootstrap, fixed interpretation flags and curves.

Part A: SN / SN-V / SN-Q / SN-D on the frozen representation.
Part B: E128 / E4 / E4-CLEAN / RAW4 / RAW128 end-to-end.

All bootstrap resamples are paired over aligned Valid rows (2000 resamples,
seed 1703) and concern Valid-row resampling only, never training-seed
stability.  The 0.020 band is an exploratory practical tolerance, not a
statistical equivalence test.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import els_common as C

BOOT_N = C.BOOTSTRAP["n_resamples"]
BOOT_SEED = C.BOOTSTRAP["seed"]


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------


def _load_predictions(path: Path, split: str = "valid") -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        keys = handle.files
        return {key: np.asarray(handle[key]) for key in keys
                if key.startswith(split + "_")}


def _aligned_errors(pred_path: Path, split: str = "valid") -> dict[str, np.ndarray]:
    data = _load_predictions(pred_path, split)
    row_id = data[f"{split}_row_id"].astype(np.int64)
    order = np.argsort(row_id, kind="stable")
    y = data[f"{split}_y_raw"][order].astype(np.float64)
    pred = data[f"{split}_pred_raw"][order].astype(np.float64)
    return {"row_id": row_id[order], "squared_error": (pred - y) ** 2,
            "abs_error": np.abs(pred - y)}


def _pair_errors(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> None:
    if not np.array_equal(a["row_id"], b["row_id"]):
        raise RuntimeError("Valid rows are not aligned")


def _rmse(se: np.ndarray, rows: np.ndarray) -> float:
    return float(np.sqrt(np.mean(se[rows])))


def paired_bootstrap(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                     n_resamples: int = BOOT_N, seed: int = BOOT_SEED) -> dict[str, Any]:
    """Paired row bootstrap of ``RMSE(a) - RMSE(b)`` (positive: b is better)."""
    _pair_errors(a, b)
    n = int(a["squared_error"].size)
    rng = np.random.default_rng(int(seed))
    diffs = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        rows = rng.integers(0, n, size=n)
        diffs[i] = _rmse(a["squared_error"], rows) - _rmse(b["squared_error"], rows)
    point = _rmse(a["squared_error"], np.arange(n)) - _rmse(b["squared_error"], np.arange(n))
    return {
        "point": point,
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
        "p_delta_gt_0": float(np.mean(diffs > 0)),
        "n_resamples": int(n_resamples),
        "n_rows": n,
        "seed": int(seed),
    }


def paired_bootstrap_interaction(a, b, c, d, n_resamples: int = BOOT_N,
                                 seed: int = BOOT_SEED) -> dict[str, Any]:
    """Bootstrap ``I = (R_c - R_d) - (R_a - R_b)`` on paired rows."""
    for x in (b, c, d):
        _pair_errors(a, x)
    n = int(a["squared_error"].size)
    rng = np.random.default_rng(int(seed))
    stats = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        rows = rng.integers(0, n, size=n)
        stats[i] = ((_rmse(c["squared_error"], rows) - _rmse(d["squared_error"], rows))
                    - (_rmse(a["squared_error"], rows) - _rmse(b["squared_error"], rows)))
    rows_all = np.arange(n)
    point = ((_rmse(c["squared_error"], rows_all) - _rmse(d["squared_error"], rows_all))
             - (_rmse(a["squared_error"], rows_all) - _rmse(b["squared_error"], rows_all)))
    return {
        "point": float(point),
        "ci_low": float(np.percentile(stats, 2.5)),
        "ci_high": float(np.percentile(stats, 97.5)),
        "p_interaction_gt_0": float(np.mean(stats > 0)),
        "n_resamples": int(n_resamples), "n_rows": n, "seed": int(seed),
    }


def scaffold_labels(b) -> np.ndarray:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    smiles = b.caches["valid"]["smiles"]
    ids = np.asarray(b.row_ids["valid"], dtype=np.int64)
    order = np.argsort(ids, kind="stable")
    labels = []
    for smi in np.asarray(smiles, dtype=object)[order]:
        mol = Chem.MolFromSmiles(str(smi))
        if mol is None:
            raise ValueError(f"unparsable Valid SMILES {smi!r}")
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        labels.append(scaffold if scaffold else "ACYCLIC")
    return np.asarray(labels, dtype=object)


def paired_cluster_bootstrap(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                             clusters: np.ndarray, n_resamples: int = BOOT_N,
                             seed: int = BOOT_SEED) -> dict[str, Any]:
    _pair_errors(a, b)
    unique = np.unique(clusters)
    index = {c: np.flatnonzero(clusters == c) for c in unique}
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        picked = rng.choice(unique, size=unique.size, replace=True)
        rows = np.concatenate([index[c] for c in picked])
        deltas[i] = _rmse(a["squared_error"], rows) - _rmse(b["squared_error"], rows)
    all_rows = np.arange(a["squared_error"].size)
    return {
        "point": _rmse(a["squared_error"], all_rows) - _rmse(b["squared_error"], all_rows),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "n_resamples": int(n_resamples), "seed": int(seed),
        "n_clusters": int(unique.size),
        "cluster_sizes": {"max": int(max(len(v) for v in index.values())),
                          "mean": float(np.mean([len(v) for v in index.values()])),
                          "singletons": int(sum(1 for v in index.values() if len(v) == 1))},
    }


# ---------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------


def _curve(path: Path) -> list[dict[str, float]]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append({k: (float(v) if v not in ("", "True", "False") else
                             (v == "True" if v in ("True", "False") else None))
                         for k, v in row.items()})
    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0])
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(str(row.get(k, "")) for k in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def _part_a_dir(arm: str) -> Path:
    if arm in C.PART_A_HISTORICAL_ARMS:
        return C.LDR_RESULTS / arm
    return C.RESULTS / arm


def part_a_table() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs = {}
    for arm in C.PART_A_ALL_ARMS:
        runs[arm] = C.read_json(_part_a_dir(arm) / "run.json")
    ref = runs["SN-D"]
    rows = []
    for arm in C.PART_A_ALL_ARMS:
        run = runs[arm]
        final = float(run["final"]["valid_rmse_raw"])
        last20 = float(run["last20"]["valid_rmse_raw"])
        rows.append({
            "arm": arm,
            "enabled_blocks": "+".join(C.PART_A_BLOCKS[arm]),
            "train_at_final": float(run["final"]["train_rmse_raw"]),
            "best_valid": float(run["best"]["valid_rmse_raw"]),
            "best_epoch": int(run["best"]["epoch"]),
            "final_valid": final,
            "last20_valid": last20,
            "delta_final_vs_sn_d": final - float(ref["final"]["valid_rmse_raw"]),
            "gpu_hours": float(run.get("gpu_hours", float("nan"))),
            "epochs_run": int(run["epochs_run"]),
            "batch_order_sha256": run.get("batch_order_sha256"),
            "init_parameter_sha256": run.get("init", {}).get("parameter_state_sha256"),
            "mask_sha256": run.get("mask", {}).get("mask_sha256"),
        })
    return rows, runs


def part_b_table() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    runs = {}
    for arm in C.PART_B_ARMS:
        runs[arm] = C.read_json(C.RESULTS / arm / "run.json")
    rows = []
    for arm in C.PART_B_ARMS:
        run = runs[arm]
        spec = C.PART_B_SPEC[arm]
        rows.append({
            "arm": arm,
            "input": spec["input"],
            "k": int(spec["k"]),
            "reader": spec["reader"],
            "train_at_final": float(run["final"]["train_rmse_raw"]),
            "best_valid": float(run["best"]["valid_rmse_raw"]),
            "best_epoch": int(run["best"]["epoch"]),
            "final_valid": float(run["final"]["valid_rmse_raw"]),
            "last20_valid": float(run["last20"]["valid_rmse_raw"]),
            "gpu_hours": float(run.get("gpu_hours", float("nan"))),
            "seconds_total": float(run.get("seconds_total", float("nan"))),
            "n_parameters": int(run["parameters"]["n_parameters"]),
            "enabled_input_dims": int(run["inputs"]["enabled_input_dims_total"]),
            "node_enabled_columns": int(run["inputs"]["node_enabled_columns"]),
            "edge_enabled_columns": int(run["inputs"]["edge_enabled_columns"]),
            "epochs_run": int(run["epochs_run"]),
            "batch_order_sha256": run.get("batch_order_sha256"),
            "init_parameter_sha256": run.get("init", {}).get("parameter_state_sha256"),
            "encoder_init_sha256": run.get("init", {}).get("encoder_state_tensors_sha256"),
            "reader_init_sha256": run.get("init", {}).get("reader_state_without_mask_sha256"),
        })
    return rows, runs


# ---------------------------------------------------------------------------
# fixed comparisons
# ---------------------------------------------------------------------------


PART_A_COMPARISONS = (
    ("SN", "SN-V", "SN vs SN-V: second moment V"),
    ("SN", "SN-Q", "SN vs SN-Q: learned pooling Q"),
    ("SN-V", "SN-D", "SN-V vs SN-D: adding Q to V"),
    ("SN-Q", "SN-D", "SN-Q vs SN-D: adding V to Q"),
    ("SN-V", "SN-Q", "SN-V vs SN-Q: V against Q"),
)

PART_B_COMPARISONS = (
    ("E4", "E128", "E4 vs E128: K=4 cost under full inherited input"),
    ("E4-CLEAN", "E4", "E4-CLEAN vs E4: deleting reader Global"),
    ("RAW4", "E4-CLEAN", "RAW4 vs E4-CLEAN: deleting inherited derived local input"),
    ("RAW4", "RAW128", "RAW4 vs RAW128: K=4 cost under raw whitelist input"),
    ("RAW4", "E128", "RAW4 vs E128: absolute contrast"),
    ("RAW128", "E128", "RAW128 vs E128: raw input absolute contrast"),
)


def part_a_analysis() -> dict[str, Any]:
    rows, runs = part_a_table()
    errs = {arm: _aligned_errors(_part_a_dir(arm) / "final_predictions.npz")
            for arm in C.PART_A_ALL_ARMS}
    comparisons = {}
    for first, second, label in PART_A_COMPARISONS:
        out = paired_bootstrap(errs[first], errs[second])
        out.update({"first": first, "second": second, "label": label,
                    "direction": "positive = the second arm has lower Final Valid RMSE"})
        comparisons[f"{first} vs {second}"] = out
    interaction = paired_bootstrap_interaction(errs["SN"], errs["SN-V"], errs["SN-Q"], errs["SN-D"])
    interaction.update({
        "definition": "(R_SN-Q - R_SN-D) - (R_SN - R_SN-V)",
        "note": "empirical gain contrast; not a causal interaction mechanism",
    })
    ref = runs["SN-D"]
    flags = {}
    for arm in ("SN-V", "SN-Q"):
        run = runs[arm]
        df = float(run["final"]["valid_rmse_raw"]) - float(ref["final"]["valid_rmse_raw"])
        dl = float(run["last20"]["valid_rmse_raw"]) - float(ref["last20"]["valid_rmse_raw"])
        within = bool(df <= C.TOLERANCE and dl <= C.TOLERANCE)
        flags[arm] = {
            "reference": "SN-D",
            "delta_final_vs_reference": df,
            "delta_last20_vs_reference": dl,
            "final_within": bool(df <= C.TOLERANCE),
            "last20_within": bool(dl <= C.TOLERANCE),
            "flag": "WITHIN_PRACTICAL_MARGIN" if within else "OBSERVED_READOUT_LOSS",
        }
    direct = {arm: {"final": float(runs[arm]["final"]["valid_rmse_raw"]),
                    "last20": float(runs[arm]["last20"]["valid_rmse_raw"]),
                    "best": float(runs[arm]["best"]["valid_rmse_raw"])}
              for arm in C.PART_A_ALL_ARMS}
    gains = {
        "V_gain_final": direct["SN"]["final"] - direct["SN-V"]["final"],
        "Q_gain_final": direct["SN"]["final"] - direct["SN-Q"]["final"],
        "D_joint_gain_final": direct["SN"]["final"] - direct["SN-D"]["final"],
        "V_gain_last20": direct["SN"]["last20"] - direct["SN-V"]["last20"],
        "Q_gain_last20": direct["SN"]["last20"] - direct["SN-Q"]["last20"],
        "D_joint_gain_last20": direct["SN"]["last20"] - direct["SN-D"]["last20"],
        "definition": "positive = the listed arm(s) lower Final/Last20 Valid RMSE vs SN",
    }
    summary = {
        "main_table": rows,
        "comparisons": comparisons,
        "interaction": interaction,
        "flags": flags,
        "direct_metrics": direct,
        "gains": gains,
        "reference": "SN-D",
        "tolerance": C.TOLERANCE,
        "tolerance_note": ("exploratory practical point-estimate band; not a statistical "
                           "equivalence test and not a training-seed stability claim"),
        "test_accessed": False,
    }
    return summary


def part_b_analysis(b=None) -> dict[str, Any]:
    rows, runs = part_b_table()
    errs = {arm: _aligned_errors(C.RESULTS / arm / "final_predictions.npz")
            for arm in C.PART_B_ARMS}
    comparisons = {}
    for cand, ref, label in PART_B_COMPARISONS:
        out = paired_bootstrap(errs[cand], errs[ref])
        cand_run = runs[cand]
        ref_run = runs[ref]
        d_final = float(cand_run["final"]["valid_rmse_raw"]) - float(ref_run["final"]["valid_rmse_raw"])
        d_last20 = float(cand_run["last20"]["valid_rmse_raw"]) - float(ref_run["last20"]["valid_rmse_raw"])
        d_best = float(cand_run["best"]["valid_rmse_raw"]) - float(ref_run["best"]["valid_rmse_raw"])
        within = bool(d_final <= C.TOLERANCE and d_last20 <= C.TOLERANCE)
        comparisons[f"{cand} vs {ref}"] = {
            **out,
            "candidate": cand, "reference": ref, "label": label,
            "delta_final_candidate_minus_reference": d_final,
            "delta_last20_candidate_minus_reference": d_last20,
            "delta_best_candidate_minus_reference": d_best,
            "direction": "positive = the candidate arm has HIGHER Final Valid RMSE (a cost)",
            "flag": "WITHIN_PRACTICAL_MARGIN" if within else "OBSERVED_PERFORMANCE_LOSS",
            "final_within": bool(d_final <= C.TOLERANCE),
            "last20_within": bool(d_last20 <= C.TOLERANCE),
            "ci_excludes_zero_loss": bool(out["ci_low"] > 0.0),
            "ci_contains_loss_above_margin": bool(out["ci_high"] > C.TOLERANCE),
        }
    gx = C.GX_HISTORY
    strong = {}
    for arm in C.PART_B_ARMS:
        run = runs[arm]
        final = float(run["final"]["valid_rmse_raw"])
        last20 = float(run["last20"]["valid_rmse_raw"])
        best = float(run["best"]["valid_rmse_raw"])
        strong[arm] = {
            "final": final, "last20": last20, "best": best,
            "final_within_strong_coordinate": bool(final <= C.GX_STRONG_FINAL_MAX),
            "last20_within_strong_coordinate": bool(last20 <= C.GX_STRONG_LAST20_MAX),
            "reaches_strong_coordinates": bool(final <= C.GX_STRONG_FINAL_MAX
                                               and last20 <= C.GX_STRONG_LAST20_MAX),
            "best_at_most_0_600": bool(best <= C.GX_BEST_COORDINATE),
            "gap_best_vs_history": best - gx["best"],
            "gap_final_vs_history": final - gx["final"],
            "gap_last20_vs_history": last20 - gx["last20"],
        }
    e128 = strong["E128"]
    if not e128["reaches_strong_coordinates"]:
        strong_flag = "STRONG_REFERENCE_NOT_RECOVERED"
    else:
        strong_flag = "STRONG_REFERENCE_RECOVERED"
    low_dim_strong = [arm for arm in C.PART_B_ARMS
                      if arm != "E128" and strong[arm]["reaches_strong_coordinates"]]
    summary = {
        "main_table": rows,
        "comparisons": comparisons,
        "strong_reference": {
            "historical_gx_ego2": gx,
            "practical_coordinates": {
                "final_max": C.GX_STRONG_FINAL_MAX,
                "last20_max": C.GX_STRONG_LAST20_MAX,
                "best_descriptive": C.GX_BEST_COORDINATE,
            },
            "per_arm": strong,
            "e128_flag": strong_flag,
            "low_dim_arms_at_strong_coordinates": low_dim_strong,
            "note": "Best is descriptive; only Final/Last20 decide the strong coordinate flag",
        },
        "flags": {name: v["flag"] for name, v in comparisons.items()},
        "tolerance": C.TOLERANCE,
        "tolerance_note": ("exploratory practical point-estimate band; not a statistical "
                           "equivalence test and not a training-seed stability claim"),
        "test_accessed": False,
    }
    return summary


# ---------------------------------------------------------------------------
# curves
# ---------------------------------------------------------------------------


def _plot_curves() -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        C.log(f"curves: matplotlib unavailable: {exc}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, arms, title in (
        (axes[0], C.PART_A_ALL_ARMS, "Part A: frozen representation, K=4"),
        (axes[1], C.PART_B_ARMS, "Part B: end-to-end GX-EGO2"),
    ):
        for arm in arms:
            base = _part_a_dir(arm) if arms is C.PART_A_ALL_ARMS else C.RESULTS / arm
            curve = _curve(base / "curve.csv")
            if not curve:
                continue
            epochs = [r["epoch"] for r in curve]
            ax.plot(epochs, [r["valid_rmse_raw"] for r in curve], label=arm, linewidth=1.4)
        ax.set_xlabel("epoch")
        ax.set_ylabel("Valid RMSE (raw target)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.ANALYSIS / "training_curves.png", dpi=150)
    plt.close(fig)
    # Part B detail with Train curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for arm in C.PART_B_ARMS:
        curve = _curve(C.RESULTS / arm / "curve.csv")
        if not curve:
            continue
        axes[0].plot([r["epoch"] for r in curve], [r["valid_rmse_raw"] for r in curve],
                     label=arm, linewidth=1.3)
        axes[1].plot([r["epoch"] for r in curve], [r["train_rmse_raw"] for r in curve],
                     label=arm, linewidth=1.3)
    axes[0].set_title("Part B Valid RMSE")
    axes[1].set_title("Part B Train RMSE")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.set_ylabel("RMSE (raw target)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(C.ANALYSIS / "training_curves_part_b_detail.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# top-level analysis
# ---------------------------------------------------------------------------


def analyze(b=None) -> dict[str, Any]:
    C.ANALYSIS.mkdir(parents=True, exist_ok=True)
    part_a = part_a_analysis()
    part_b = part_b_analysis(b)
    C.write_json(C.ANALYSIS / "part_a_metrics.json", part_a)
    _write_csv(C.ANALYSIS / "part_a_main_metrics.csv", part_a["main_table"])
    _write_csv(C.ANALYSIS / "part_b_main_metrics.csv", part_b["main_table"])
    _write_csv(C.ANALYSIS / "part_a_comparisons.csv",
               [{"comparison": k, **{kk: vv for kk, vv in v.items()
                                     if not isinstance(vv, (dict, list))}}
                for k, v in part_a["comparisons"].items()])
    _write_csv(C.ANALYSIS / "part_b_comparisons.csv",
               [{"comparison": k, **{kk: vv for kk, vv in v.items()
                                     if not isinstance(vv, (dict, list))}}
                for k, v in part_b["comparisons"].items()])
    # input audit table
    if (C.ANALYSIS / "checks_pretrain.json").is_file():
        checks = C.read_json(C.ANALYSIS / "checks_pretrain.json")
        audit = checks.get("raw", {}).get("R1_R2_inputs", {}).get("audit", {})
        if audit.get("rows"):
            _write_csv(C.ANALYSIS / "raw_input_audit.csv", audit["rows"])
            C.write_json(C.ANALYSIS / "raw_input_audit.json", audit)
    # scaffold-cluster bootstrap (optional, reuses the inherited routine)
    cluster_path = C.ANALYSIS / "bootstrap_scaffold.json"
    try:
        if b is None:
            b = C.SD.load_bundle(verify=True)
        clusters = scaffold_labels(b)
        cluster_boot = {}
        for cand, ref, _ in PART_B_COMPARISONS:
            cluster_boot[f"{cand} vs {ref}"] = paired_cluster_bootstrap(
                _aligned_errors(C.RESULTS / cand / "final_predictions.npz"),
                _aligned_errors(C.RESULTS / ref / "final_predictions.npz"), clusters)
        C.write_json(cluster_path, cluster_boot)
        part_b["scaffold_cluster_bootstrap"] = str(cluster_path.relative_to(C.ROUND))
    except Exception as exc:  # pragma: no cover
        C.log(f"scaffold bootstrap skipped: {exc}")
        part_b["scaffold_cluster_bootstrap"] = f"skipped: {exc}"
    C.write_json(C.ANALYSIS / "part_b_metrics.json", part_b)
    # curves
    _plot_curves()
    decision = {
        "part_a": {
            "gains": part_a["gains"],
            "interaction": part_a["interaction"],
            "flags": part_a["flags"],
        },
        "part_b": {
            "flags": part_b["flags"],
            "strong_reference_flag": part_b["strong_reference"]["e128_flag"],
            "low_dim_arms_at_strong_coordinates":
                part_b["strong_reference"]["low_dim_arms_at_strong_coordinates"],
        },
        "tolerance": C.TOLERANCE,
        "tolerance_note": ("exploratory practical point-estimate band, not a statistical "
                           "equivalence test; CIs are reported alongside and are not "
                           "superseded by the band"),
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "decision.json", decision)
    summary = {
        "round_id": C.ROUND_ID,
        "part_a": part_a,
        "part_b": part_b,
        "decision": decision,
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    C.log("analysis: wrote part A/B tables, comparisons, flags, decision and curves")
    return summary

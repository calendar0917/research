"""Tables, paired bootstraps, gate evaluation and figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import scg_common as C

N_BOOT = C.BOOTSTRAP_RESAMPLES


# ---------------------------------------------------------------------------
# run loading
# ---------------------------------------------------------------------------


def run_dir(name: str) -> Path:
    return C.RESULTS / name


def load_pred(name: str) -> dict[str, Any]:
    d = run_dir(name)
    run = C.read_json(d / "run.json")
    with np.load(d / "best_predictions.npz", allow_pickle=False) as handle:
        pred = {k: np.asarray(handle[k]) for k in handle.files}
    return {"run": run, "pred": pred, "name": name}


def main_table(names: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        if not (run_dir(name) / "run.json").is_file():
            continue
        r = C.read_json(run_dir(name) / "run.json")
        rows.append({
            "name": name, "split": r["split"], "transform": r["transform"],
            "variant": r["variant"], "local": r["local"],
            "local_dropout": r["local_dropout"], "use_v": r.get("use_v", True),
            "seed": r["seed"],
            "params": r["parameters"]["n_parameters"],
            "best_epoch": r["best"]["epoch"],
            "fit_rmse_at_best": r["best"]["train_rmse_raw"],
            "dev_rmse_best": r["best"]["dev_rmse_raw"],
            "dev_rmse_final": r["final"]["dev_rmse_raw"],
            "dev_mae_best": None, "epochs_run": r["epochs_run"],
            "gpu_hours": r["gpu_hours"],
            "q_rms": r["q"]["q_rms"],
            "calibration_factor": r["calibration"]["calibration_factor"],
            "pre_rms_after": r["calibration"]["pre_rms_after"],
            "z_rms_initial": (r.get("initial_activation_norms") or {}).get("z_rms"),
            "fit_graphs": r["data"]["fit_graphs"],
            "dev_graphs": r["data"]["dev_graphs"],
        })
        if "dev_mae_raw" in r.get("final", {}):
            rows[-1]["dev_mae_best"] = None
    return rows


# ---------------------------------------------------------------------------
# paired bootstraps (molecule and scaffold-cluster)
# ---------------------------------------------------------------------------


def _scaffold_groups(split: str, row_ids: np.ndarray) -> np.ndarray:
    info = C.load_split(split)
    scaffold = info["scaffold_by_row"]
    names = sorted({str(scaffold[int(r)]) for r in row_ids.tolist()})
    index = {s: i for i, s in enumerate(names)}
    return np.asarray([index[str(scaffold[int(r)])] for r in row_ids.tolist()], np.int64)


def _resample_molecules(rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.integers(0, n, size=n)


def _resample_clusters(rng: np.random.Generator, groups: np.ndarray) -> np.ndarray:
    members = [np.flatnonzero(groups == g) for g in range(int(groups.max()) + 1)]
    pick = rng.integers(0, len(members), size=len(members))
    return np.concatenate([members[i] for i in pick])


def bootstrap_pair(control: Mapping[str, Any], candidate: Mapping[str, Any],
                   *, n_boot: int = N_BOOT, seed: int = C.BOOTSTRAP_SEED) -> dict[str, Any]:
    """gain = RMSE(control) - RMSE(candidate); positive => candidate better."""
    assert control["run"]["split"] == candidate["run"]["split"]
    rc = control["pred"]
    rd = candidate["pred"]
    if not np.array_equal(rc["dev_row_id"], rd["dev_row_id"]):
        raise RuntimeError("paired rows differ")
    y = rc["dev_y_raw"].astype(np.float64)
    ec = (rc["dev_pred_raw"].astype(np.float64) - y) ** 2
    ed = (rd["dev_pred_raw"].astype(np.float64) - y) ** 2
    n = y.size
    point = float(np.sqrt(ec.mean()) - np.sqrt(ed.mean()))
    split = control["run"]["split"]
    groups = _scaffold_groups(split, rc["dev_row_id"])
    out = {"control": control["name"], "candidate": candidate["name"],
           "split": split, "n_molecules": int(n), "gain": point}
    for scheme in ("molecule", "scaffold"):
        rng = np.random.default_rng(int(seed))
        gains = np.empty(n_boot)
        for b in range(n_boot):
            idx = (_resample_molecules(rng, n) if scheme == "molecule"
                   else _resample_clusters(rng, groups))
            gains[b] = np.sqrt(ec[idx].mean()) - np.sqrt(ed[idx].mean())
        out[scheme] = {"ci_low": float(np.percentile(gains, 2.5)),
                       "ci_high": float(np.percentile(gains, 97.5)),
                       "mean": float(gains.mean()),
                       "positive_fraction": float(np.mean(gains > 0))}
    return out


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------


def _mean(xs: Sequence[float]) -> float:
    return float(np.mean(xs)) if xs else float("nan")


def stage_b_gates(comparisons: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for scale, suffix in (("LOG", ""), ("SCALED-LOG", "-SL")):
        cov, sem, allnull = [], [], []
        for split in ("D0", "D1"):
            cov.append(comparisons.get(f"{split}|CORE-REAL{suffix}|ALL-REAL{suffix}", {}).get("gain"))
            sem.append(comparisons.get(f"{split}|TAIL-NULL{suffix}|ALL-REAL{suffix}", {}).get("gain"))
            allnull.append(comparisons.get(f"{split}|ALL-NULL{suffix}|ALL-REAL{suffix}", {}).get("gain"))
        cov = [x for x in cov if x is not None]
        sem = [x for x in sem if x is not None]
        allnull = [x for x in allnull if x is not None]
        out[scale] = {
            "coverage_gain_D0_D1": cov, "coverage_gain_mean": _mean(cov),
            "semantic_gain_D0_D1": sem, "semantic_gain_mean": _mean(sem),
            "vs_all_null_D0_D1": allnull, "vs_all_null_mean": _mean(allnull),
            "coverage_both_positive": bool(cov and all(x > 0 for x in cov)),
            "semantic_both_positive": bool(sem and all(x > 0 for x in sem)),
        }
    log = out["LOG"]
    sl = out["SCALED-LOG"]
    out["REAL_TAIL_INCREMENT_SIGNAL"] = bool(
        log["coverage_both_positive"] and log["coverage_gain_mean"] >= 0.015
        and log["semantic_both_positive"] and log["semantic_gain_mean"] >= 0.02)
    out["REAL_TAIL_INCREMENT_SIGNAL_SCALED"] = bool(
        sl["coverage_both_positive"] and sl["coverage_gain_mean"] >= 0.015
        and sl["semantic_both_positive"] and sl["semantic_gain_mean"] >= 0.02)
    if log["semantic_both_positive"] and not log["coverage_both_positive"]:
        out["TAIL_SEMANTICS_WITHOUT_ABSOLUTE_GAIN"] = True
    if log["coverage_both_positive"] and log["semantic_both_positive"]:
        out["ADDITIONAL_FEATURES_OR_REGULARIZATION"] = False
    out["weak_null"] = bool(log["semantic_gain_mean"] < 0.005)
    return out


def stage_c_gates(comparisons: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"per_split": {}}
    for split in ("D0", "D1"):
        nl_core = comparisons.get(f"{split}|CORE-LIN|CORE-NL", {}).get("gain")
        nl_all = comparisons.get(f"{split}|ALL-LIN|ALL-NL", {}).get("gain")
        all_lin_vs_core_lin = comparisons.get(f"{split}|CORE-LIN|ALL-LIN", {}).get("gain")
        all_lin_vs_all_nl = comparisons.get(f"{split}|ALL-LIN|ALL-NL", {}).get("gain")
        out["per_split"][split] = {
            "nl_gain_core": nl_core, "nl_gain_all": nl_all,
            "substitution_gain": (None if None in (nl_core, nl_all)
                                  else float(nl_core - nl_all)),
            "all_lin_minus_all_nl_gap": (None if all_lin_vs_all_nl is None
                                         else float(-all_lin_vs_all_nl)),
            "all_lin_vs_core_lin_gain": all_lin_vs_core_lin,
        }
    per = out["per_split"]
    vals = [per[s] for s in ("D0", "D1")]
    out["HIGH_ORDER_STRUCTURE_SUBSTITUTES_LOCAL_NONLINEARITY"] = bool(
        all(v["all_lin_vs_core_lin_gain"] is not None and v["all_lin_vs_core_lin_gain"] > 0.015
            and v["substitution_gain"] is not None and v["substitution_gain"] > 0.01
            and v["all_lin_minus_all_nl_gap"] is not None
            and v["all_lin_minus_all_nl_gap"] <= 0.02
            for v in vals))
    out["substitution_both_splits_positive"] = bool(all(
        (per[s]["substitution_gain"] or 0) > 0 for s in ("D0", "D1")))
    return out


def stage_a_gates() -> dict[str, Any]:
    pathA = {s: C.read_json(C.ANALYSIS / f"stageA_{s}.json") for s in ("D0", "D1")}
    out: dict[str, Any] = {"per_split": {}}
    deltas = []
    for split in ("D0", "D1"):
        a = pathA[split]
        core_r = a["CORE"]["ridge"]["dev_r2_mean"]
        all_r = a["ALL"]["ridge"]["dev_r2_mean"]
        shared_l = a["ALL"]["shared_linear"]["dev_r2_mean"]
        shared_m = a["ALL"]["shared_mlp"]["dev_r2_mean"]
        core_m = a["CORE"]["mlp"]["dev_r2_mean"]
        delta = all_r - core_r
        deltas.append(delta)
        out["per_split"][split] = {
            "core_ridge_dev_r2": core_r, "all_ridge_dev_r2": all_r,
            "all_minus_core": delta,
            "all_linear_raw_fit_r2": a["ALL"]["linear_raw"]["fit_r2_mean"],
            "all_linear_raw_dev_r2": a["ALL"]["linear_raw"]["dev_r2_mean"],
            "all_shared_linear_dev_r2": shared_l,
            "all_shared_mlp_dev_r2": shared_m,
            "core_mlp_dev_r2": core_m,
            "all_ridge_fit_r2": a["ALL"]["ridge"]["fit_r2_mean"],
            "all_ridge_converged": a["ALL"]["ridge"]["all_converged"],
        }
    out["HELDOUT_LINEAR_RESPONSE_SIGNAL"] = bool(
        all(d >= 0.05 for d in deltas))
    best_shared = min(out["per_split"][s]["all_shared_linear_dev_r2"] for s in ("D0", "D1"))
    out["HIGH_ORDER_LINEAR_SUBSTITUTION_SIGNAL"] = bool(
        all(out["per_split"][s]["all_ridge_dev_r2"] >= 0.90 or
            out["per_split"][s]["all_shared_linear_dev_r2"] >= 0.90 for s in ("D0", "D1"))
        and all(abs(out["per_split"][s]["all_shared_linear_dev_r2"]
                    - out["per_split"][s]["all_shared_mlp_dev_r2"]) <= 0.03
                for s in ("D0", "D1")))
    out["INTERPOLATION_DOMINATED"] = bool(all(
        out["per_split"][s]["all_ridge_fit_r2"] >= 0.99
        and (out["per_split"][s]["all_ridge_dev_r2"]
             < out["per_split"][s]["core_ridge_dev_r2"] - 0.02) for s in ("D0", "D1")))
    out["SHARING_RESPONSE_LIMITED"] = bool(all(
        out["per_split"][s]["all_ridge_dev_r2"] >= 0.90
        and out["per_split"][s]["all_shared_linear_dev_r2"]
        < out["per_split"][s]["all_ridge_dev_r2"] - 0.05 for s in ("D0", "D1")))
    return out


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------


def _fig(path: Path) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    return plt, path


def figure_teacher_ladder(stageA: Mapping[str, Any]) -> None:
    plt, path = _fig(C.FIGURES / "fig1_teacher_ladder.png")
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    colors = {"D0": "#1f77b4", "D1": "#d62728"}
    for split in ("D0", "D1"):
        lad = stageA[split]["ladder"]
        ks = [r["k"] for r in lad]
        ax.plot(ks, [r["dev_r2_mean"] for r in lad], "-o", color=colors[split],
                label=f"{split} ALL-RIDGE Dev R²")
        ax.plot(ks, [r["shared_linear_dev_r2_mean"] for r in lad], "--s",
                color=colors[split], alpha=0.65,
                label=f"{split} ALL-SHARED-LINEAR Dev R²")
    ax.set_xlabel("structure size k (roles with size <= k)")
    ax.set_ylabel("held-out Dev response R²")
    ax.set_xticks(list(C.DICT_SIZES))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right")
    ax.set_title("Teacher held-out response vs structure order")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_fit_dev_gap(stageA: Mapping[str, Any]) -> None:
    plt, path = _fig(C.FIGURES / "fig2_fit_dev_gap.png")
    arms = ["CORE_LINEAR", "CORE_RIDGE", "ALL_LINEAR", "ALL_RIDGE", "ALL_SHARED_LINEAR"]
    labels = ["CORE-\nLINEAR", "CORE-\nRIDGE", "ALL-\nLINEAR", "ALL-\nRIDGE",
              "ALL-SHARED-\nLINEAR"]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4), sharey=True)
    for ax, split in zip(axes, ("D0", "D1")):
        a = stageA[split]
        fit = [a["CORE"]["linear_raw"]["fit_r2_mean"], a["CORE"]["ridge"]["fit_r2_mean"],
               a["ALL"]["linear_raw"]["fit_r2_mean"], a["ALL"]["ridge"]["fit_r2_mean"],
               a["ALL"]["shared_linear"]["fit_r2_mean"]]
        dev = [a["CORE"]["linear_raw"]["dev_r2_mean"], a["CORE"]["ridge"]["dev_r2_mean"],
               a["ALL"]["linear_raw"]["dev_r2_mean"], a["ALL"]["ridge"]["dev_r2_mean"],
               a["ALL"]["shared_linear"]["dev_r2_mean"]]
        x = np.arange(len(arms))
        ax.bar(x - 0.2, fit, 0.4, label="Fit", color="#9ecae1")
        ax.bar(x + 0.2, dev, 0.4, label="Dev", color="#08519c")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=6.5)
        ax.set_title(split)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("standardised response R²")
    axes[0].legend(fontsize=8)
    fig.suptitle("Fit–Dev response gap (frozen Teacher, held-out molecules)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_core_tail(comparisons: Mapping[str, Any], names: Sequence[str]) -> None:
    plt, path = _fig(C.FIGURES / "fig3_core_tail_null.png")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    panel = [("b_{s}_CORE-REAL", "CORE-REAL"), ("b_{s}_ALL-REAL", "ALL-REAL"),
             ("b_{s}_TAIL-NULL", "TAIL-NULL"), ("b_{s}_ALL-NULL", "ALL-NULL")]
    for ax, split in zip(axes, ("D0", "D1")):
        vals, cis, labs = [], [], []
        for template, label in panel:
            run = template.format(s=split)
            if not (run_dir(run) / "run.json").is_file():
                continue
            p = load_pred(run)
            vals.append(p["run"]["best"]["dev_rmse_raw"])
            cis.append((p["run"]["final"]["dev_rmse_raw"],))
            labs.append(label)
        x = np.arange(len(vals))
        ax.bar(x, vals, color="#4292c6")
        for xi, v in zip(x, vals):
            ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labs, fontsize=7)
        ax.set_title(split)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Dev RMSE (raw target), lower is better")
    fig.suptitle("Strict CORE / real-TAIL / TAIL-NULL / ALL-NULL (LOG)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_linear_nl(comparisons: Mapping[str, Any]) -> None:
    plt, path = _fig(C.FIGURES / "fig4_linear_nl_interaction.png")
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.4))
    for ax, split in zip(axes, ("D0", "D1")):
        groups = [("CORE", f"c_{split}_CORE-LIN", f"c_{split}_CORE-NL"),
                  ("ALL", f"c_{split}_ALL-LIN", f"c_{split}_ALL-NL")]
        lin, nl, labs = [], [], []
        for label, lin_run, nl_run in groups:
            if (run_dir(lin_run) / "run.json").is_file():
                lin.append(C.read_json(run_dir(lin_run) / "run.json")["best"]["dev_rmse_raw"])
                nl.append(C.read_json(run_dir(nl_run) / "run.json")["best"]["dev_rmse_raw"])
                labs.append(label)
        x = np.arange(len(labs))
        ax.bar(x - 0.2, lin, 0.4, label="LINEAR local", color="#fdae6b")
        ax.bar(x + 0.2, nl, 0.4, label="LN+SiLU local", color="#6baed6")
        for xi, (a, b) in enumerate(zip(lin, nl)):
            ax.text(xi - 0.2, a + 0.004, f"{a:.3f}", ha="center", fontsize=7)
            ax.text(xi + 0.2, b + 0.004, f"{b:.3f}", ha="center", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(labs)
        ax.set_title(split)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Dev RMSE (raw), lower is better")
    axes[0].legend(fontsize=8)
    fig.suptitle("CORE/ALL x LINEAR/NL interaction (RAW-SCALED)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_task_discovery(names: Sequence[str], gate: Mapping[str, Any]) -> None:
    plt, path = _fig(C.FIGURES / "fig5_task_discovery.png")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    arms = [("CORE", "d_D0_CORE"), ("+TASK", "d_D0_CORE+TASK"),
            ("+FREQ", "d_D0_CORE+FREQ"), ("+RANDOM", "d_D0_CORE+RANDOM"),
            ("+TASK-NULL", "d_D0_CORE+TASK-NULL"), ("ALL", "b_D0_ALL-REAL")]
    vals, labs = [], []
    for label, run in arms:
        if (run_dir(run) / "run.json").is_file():
            vals.append(C.read_json(run_dir(run) / "run.json")["best"]["dev_rmse_raw"])
            labs.append(label)
    if not vals:
        ax.text(0.5, 0.5, "Stage D not executed:\n" + str(gate.get("reason", "")),
                ha="center", va="center", fontsize=9)
        ax.axis("off")
    else:
        ax.bar(np.arange(len(vals)), vals, color="#74c476")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.004, f"{v:.3f}", ha="center", fontsize=7)
        ax.set_xticks(np.arange(len(vals)))
        ax.set_xticklabels(labs, fontsize=8)
        ax.set_ylabel("Dev RMSE (raw)")
        ax.grid(axis="y", alpha=0.25)
    ax.set_title("Contribution-driven structures vs matched controls (D0)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def figure_contribution_case(trace: Mapping[str, Any]) -> None:
    plt, path = _fig(C.FIGURES / "fig6_contribution_case.png")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4))
    ax = axes[0]
    cases = trace.get("cases", [])[:8]
    if cases:
        mass = [c["occurrence_mass"] for c in cases]
        delta = [c["prediction_delta"] for c in cases]
        ax.scatter(mass, delta, c="#2171b5")
        for c in cases[:3]:
            ax.annotate(c.get("structure_key_short", ""), (c["occurrence_mass"],
                                                           c["prediction_delta"]),
                        fontsize=5)
    ax.set_xlabel("occurrence mass (Fit count)")
    ax.set_ylabel("|prediction change| after masking one occurrence")
    ax.grid(alpha=0.25)
    ax.set_title("Traceable real occurrences")
    ax = axes[1]
    layers = trace.get("layer_totals", {})
    if layers:
        keys = list(layers)
        ax.bar(np.arange(len(keys)), [layers[k] for k in keys], color="#9e9ac8")
        ax.set_xticks(np.arange(len(keys)))
        ax.set_xticklabels(keys, fontsize=7, rotation=20)
    ax.set_ylabel("total |contribution| share")
    ax.set_title("Contribution by structure size")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def collect_names() -> list[str]:
    """Dev-comparable runs only: OOF helpers and full-Train finals are excluded."""
    return sorted(p.name for p in C.RESULTS.iterdir()
                  if (p / "run.json").is_file()
                  and not p.name.startswith("_") and not p.name.startswith("f_TR_"))


def compare_pairs(names: Sequence[str],
                  pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    out = {}
    for control, candidate in pairs:
        if not ((run_dir(control) / "run.json").is_file()
                and (run_dir(candidate) / "run.json").is_file()):
            continue
        split = C.read_json(run_dir(control) / "run.json")["split"]
        res = bootstrap_pair(load_pred(control), load_pred(candidate))
        label = f"{split}|{control.replace('b_' + split + '_', '').replace('c_' + split + '_', '')}" \
                f"|{candidate.replace('b_' + split + '_', '').replace('c_' + split + '_', '')}"
        out[label] = res
    return out


def expected_pairs() -> list[tuple[str, str]]:
    pairs = []
    for s in ("D0", "D1"):
        pairs += [
            (f"b_{s}_CORE-REAL", f"b_{s}_ALL-REAL"),
            (f"b_{s}_TAIL-NULL", f"b_{s}_ALL-REAL"),
            (f"b_{s}_ALL-NULL", f"b_{s}_ALL-REAL"),
            (f"b_{s}_CORE-REAL", f"b_{s}_TAIL-NULL"),
            (f"b_{s}_CORE-REAL-SL", f"b_{s}_ALL-REAL-SL"),
            (f"b_{s}_TAIL-NULL-SL", f"b_{s}_ALL-REAL-SL"),
            (f"b_{s}_CORE-REAL-SL", f"b_{s}_CORE-REAL"),
            (f"b_{s}_ALL-REAL-SL", f"b_{s}_ALL-REAL"),
            (f"c_{s}_CORE-LIN", f"c_{s}_CORE-NL"),
            (f"c_{s}_ALL-LIN", f"c_{s}_ALL-NL"),
            (f"c_{s}_CORE-LIN", f"c_{s}_ALL-LIN"),
            (f"c_{s}_CORE-NL", f"c_{s}_ALL-NL"),
            (f"c_{s}_CORE-NL", f"c_{s}_ALL-LIN"),
        ]
    pairs += [("c3_D0_LOCAL-S", "c3_D0_EARLY-S")]
    pairs += [("d_D0_CORE", "d_D0_CORE+TASK"), ("d_D0_CORE+FREQ", "d_D0_CORE+TASK"),
              ("d_D0_CORE+RANDOM", "d_D0_CORE+TASK"),
              ("d_D0_CORE+TASK-NULL", "d_D0_CORE+TASK"),
              ("d_D0_CORE+TASK", "b_D0_ALL-REAL")]
    for s in ("D0", "D1"):
        pairs += [(f"b_{s}_CORE-REAL", f"e_{s}_R2-BASE"),
                  (f"e_{s}_R2-BASE", f"e_{s}_R2+CORE"),
                  (f"e_{s}_R2+CORE", f"e_{s}_R2+CORE+TAIL"),
                  (f"e_{s}_R2+CORE+TAIL-NULL", f"e_{s}_R2+CORE+TAIL")]
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    names = collect_names()
    rows = main_table(names)
    C.write_csv(C.ANALYSIS / "main_table.csv", rows)
    C.write_json(C.ANALYSIS / "main_table.json", rows)
    comparisons = compare_pairs(names, expected_pairs())
    C.write_json(C.ANALYSIS / "comparisons.json", comparisons)
    stageA_gates_out = stage_a_gates()
    C.write_json(C.ANALYSIS / "stageA_gates.json", stageA_gates_out)
    b_gates = stage_b_gates(comparisons)
    C.write_json(C.ANALYSIS / "gates_B.json", b_gates)
    c_gates = stage_c_gates(comparisons)
    C.write_json(C.ANALYSIS / "gates_C.json", c_gates)
    stageA = {s: C.read_json(C.ANALYSIS / f"stageA_{s}.json") for s in ("D0", "D1")}
    figure_teacher_ladder(stageA)
    figure_fit_dev_gap(stageA)
    figure_core_tail(comparisons, names)
    figure_linear_nl(comparisons)
    figure_task_discovery(names, {"reason": "gate closed"})
    C.log(f"analysis: {len(rows)} runs, {len(comparisons)} comparisons")
    print(json.dumps({"n_runs": len(rows), "B": b_gates, "C": c_gates,
                      "A": stageA_gates_out}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()

"""Aggregate metrics, paired scaffold bootstrap, pair-resolution tables and figures."""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def load_predictions() -> dict[str, dict]:
    """name -> {pred (4200), target kind, scope, selection, variant}."""
    out: dict[str, dict] = {}
    fix = np.load(A.RUNS / "fixed_knots" / "predictions.npz")
    for arm, kind in (("A-Q2", "Q2"), ("A-CONT", "CONT")):
        for v in ("FROZEN", "FIXED-OLS", "FIXED-OLS-rtol1e-8", "FIXED-DROP-OPT"):
            out[f"{v}:{arm}"] = {
                "pred": np.asarray(fix[f"{arm}__{v}"], dtype=np.float64),
                "target": kind, "scope": "D_fit-only", "variant": v,
                "selection": "frozen checkpoint" if v == "FROZEN" else "direct solve on frozen knots",
                "stability": "unstable" if v.startswith("FIXED-OLS") else "stable"}
    ridge = np.load(A.RUNS / "ridge" / "phaseC_predictions.npz")
    for model in ("ADD-4", "ADD-16"):
        for target in ("Q2", "CONT"):
            for var, key in (("FULL", f"{model}__FULL__{target}"), ("OOF", f"{model}__OOF__{target}")):
                out[f"{model}:{var}:{target}"] = {
                    "pred": np.asarray(ridge[key], dtype=np.float64), "target": target,
                    "scope": "D_fit-only", "variant": var,
                    "selection": "3-fold scaffold CV over the fixed df grid", "stability": "stable"}
    joint = np.load(A.RUNS / "joint" / "phaseD_predictions.npz")
    for target in ("Q2", "CONT"):
        for var, key in (("FULL", f"ADD-16+JOINT__FULL__{target}"),
                         ("OOF", f"ADD-16+JOINT__OOF__{target}")):
            out[f"ADD+JOINT:{var}:{target}"] = {
                "pred": np.asarray(joint[key], dtype=np.float64), "target": target,
                "scope": "D_fit-only", "variant": var,
                "selection": "3-fold scaffold CV over the fixed df grid", "stability": "stable"}
    dec = np.load(A.RUNS / "ridge" / "phaseE_decomposition_predictions.npz")
    for model in ("ADD-4", "ADD-16", "ADD-16+JOINT"):
        tag = "ADD+JOINT" if model.endswith("JOINT") else model
        for comp in ("C", "R", "y"):
            out[f"{tag}:DECOMP-{comp}"] = {
                "pred": np.asarray(dec[f"{model}__{comp}"], dtype=np.float64),
                "target": {"C": "Q2", "R": "R_FINE", "y": "CONT"}[comp],
                "scope": "D_fit-only", "variant": f"DECOMP-{comp}",
                "selection": "fixed CONT-selected smoother", "stability": "stable"}
    mf = np.load(A.RUNS / "M-FINE" / "M-FINE_predictions.npz")
    out["M-FINE:BEST:R"] = {"pred": np.asarray(mf["pred_all_best"], dtype=np.float64),
                            "target": "R_FINE", "scope": "D_fit-only",
                            "variant": "BEST", "selection": "official Valid R-RMSE",
                            "stability": "stable"}
    out["M-FINE:FINAL:R"] = {"pred": np.asarray(mf["pred_all_final"], dtype=np.float64),
                             "target": "R_FINE", "scope": "D_fit-only",
                             "variant": "FINAL", "selection": "epoch 240 (no selection)",
                             "stability": "stable"}
    # frozen TDSS neural references
    for arm, kind in (("A-Q2", "Q2"), ("A-CONT", "CONT"), ("M-Q2", "Q2"), ("M-CONT", "CONT"),
                      ("G-Q2", "Q2"), ("G-CONT", "CONT")):
        z = np.load(A.TDSS / f"runs/{arm}/{arm}_predictions.npz")
        scope = "D_fit-only" if arm.startswith(("A-", "M-")) else "official-Train fit (D_check in-sample)"
        out[f"{arm}:FROZEN-BEST"] = {
            "pred": np.asarray(z["pred_all_best"], dtype=np.float64), "target": kind,
            "scope": scope, "variant": "FROZEN-BEST",
            "selection": "official Valid (native target)",
            "stability": "stable"}
    return out


def target_vector(kind: str) -> np.ndarray:
    return A.target("CONT") if kind == "CONT" else (
        A.target("Q2") if kind == "Q2" else (A.y_raw() - A.target("Q2")))


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    preds = load_predictions()
    main_rows: list[dict] = []
    pair_tables: dict[str, dict] = {}
    for name, rec in preds.items():
        kind = rec["target"]
        y = target_vector(kind)
        const = float(y[R["fit"]].mean())
        for split in A.SPLIT_ROWS:
            rr = R[split]
            if not np.all(np.isfinite(rec["pred"][rr])):
                continue
            m = A.full_metrics(y[rr], rec["pred"][rr], const)
            main_rows.append({
                "model": name, "target": kind, "scope": rec["scope"],
                "variant": rec["variant"], "selection": rec["selection"],
                "stability": rec["stability"], "split": split,
                **{k: v for k, v in m.items() if not isinstance(v, dict)},
            })
        for split in ("check", "valid"):
            if not np.all(np.isfinite(rec["pred"][R[split]])):
                continue
            pm = A.pair_direction_metrics(R[split], {"model": rec["pred"]})
            pair_tables.setdefault(split, {})[name] = pm["model"]
    A.write_csv(A.ANALYSIS / "main_metrics.csv", main_rows)

    # ---------------- paired scaffold bootstrap ------------------------------
    pairs: dict[str, dict] = {"splits": {}, "spec": {
        "n_boot": 1000, "seed": A.SEED, "cluster": "RDKit Murcko scaffold",
        "ci": "95% percentile", "same_draw_all_arms": True,
        "metric": "native skill = 1 - MSE(model)/MSE(constant D_fit target mean)",
        "note": "differences are model A - model B on the same draw; a CI crossing zero is not evidence of equivalence"}}
    comparisons = [
        ("ADD-16:FULL:CONT", "ADD-4:FULL:CONT"),
        ("ADD-16:FULL:Q2", "ADD-4:FULL:Q2"),
        ("ADD+JOINT:FULL:CONT", "ADD-16:FULL:CONT"),
        ("ADD+JOINT:FULL:Q2", "ADD-16:FULL:Q2"),
        ("ADD+JOINT:FULL:CONT", "ADD-4:FULL:CONT"),
        ("ADD+JOINT:FULL:Q2", "ADD-4:FULL:Q2"),
        ("ADD-4:FULL:CONT", "FROZEN:A-CONT"),
        ("ADD-4:FULL:Q2", "FROZEN:A-Q2"),
        ("M-CONT:FROZEN-BEST", "ADD-16:FULL:CONT"),
        ("M-Q2:FROZEN-BEST", "ADD-16:FULL:Q2"),
        ("M-CONT:FROZEN-BEST", "ADD-4:FULL:CONT"),
        ("M-Q2:FROZEN-BEST", "ADD-4:FULL:Q2"),
        
        ("FIXED-DROP-OPT:A-CONT", "FROZEN:A-CONT"),
        
        ("FIXED-DROP-OPT:A-Q2", "FROZEN:A-Q2"),
        ("M-FINE:BEST:R", "ADD-4:DECOMP-R"),
        ("M-FINE:BEST:R", "ADD-16:DECOMP-R"),
        ("M-FINE:BEST:R", "ADD+JOINT:DECOMP-R"),
        ("ADD+JOINT:DECOMP-R", "ADD-4:DECOMP-R"),
    ]
    for split in ("check", "valid"):
        draw = A.bootstrap_draws(split)
        rr, W, inv = draw["rows"], draw["W"], draw["inv"]
        rec: dict = {}
        # per-model draws
        per: dict[str, dict] = {}
        for name, r in preds.items():
            if r["stability"] != "stable":
                continue
            kind = r["target"]
            y = target_vector(kind)[rr]
            const = float(target_vector(kind)[R["fit"]].mean())
            mse_b, base_b, skill_b = A.boot_weighted_mse(y, r["pred"][rr], W, inv, const)
            per[name] = {"skill_draws": skill_b, "mse_draws": mse_b, "base": base_b,
                         "target": kind,
                         "point_skill": float(1 - np.mean((r["pred"][rr] - y) ** 2) / np.mean((y - const) ** 2)),
                         "point_mse": float(np.mean((r["pred"][rr] - y) ** 2))}
        for a, b in comparisons:
            if a not in per or b not in per:
                continue
            assert per[a]["target"] == per[b]["target"], (a, b)
            ds = per[a]["skill_draws"] - per[b]["skill_draws"]
            dm = per[a]["mse_draws"] - per[b]["mse_draws"]
            rec[f"{a} - {b}"] = {
                "target": per[a]["target"],
                "skill_a": per[a]["point_skill"], "skill_b": per[b]["point_skill"],
                "mse_a": per[a]["point_mse"], "mse_b": per[b]["point_mse"],
                "delta_skill": float(per[a]["point_skill"] - per[b]["point_skill"]),
                "delta_skill_ci95": A.ci(ds),
                "delta_mse": float(per[a]["point_mse"] - per[b]["point_mse"]),
                "delta_mse_ci95": A.ci(dm),
                "prob_delta_skill_gt_0": float(np.mean(ds > 0)),
            }
        point_only = {}
        for a, b in (("FIXED-OLS:A-CONT", "FROZEN:A-CONT"), ("FIXED-OLS-rtol1e-8:A-CONT", "FROZEN:A-CONT"),
                     ("FIXED-OLS:A-Q2", "FROZEN:A-Q2"), ("FIXED-OLS-rtol1e-8:A-Q2", "FROZEN:A-Q2")):
            if a not in preds or b not in preds:
                continue
            y = target_vector(preds[a]["target"])[rr]
            const = float(target_vector(preds[a]["target"])[R["fit"]].mean())
            sa = float(1 - np.mean((preds[a]["pred"][rr] - y) ** 2) / np.mean((y - const) ** 2))
            sb = float(1 - np.mean((preds[b]["pred"][rr] - y) ** 2) / np.mean((y - const) ** 2))
            point_only[f"{a} - {b}"] = {
                "target": preds[a]["target"], "skill_a": sa, "skill_b": sb,
                "delta_skill_point": sa - sb,
                "stability": "NUMERICALLY_UNSTABLE: min-norm least-squares interpolation of the "
                             "frozen-knot additive design; held-out predictions are not a usable model",
                "bootstrapped": False}
        rec["_point_only_unstable"] = point_only
        pairs["splits"][split] = rec
    pairs["pair_resolution"] = pair_tables
    A.write_json(A.ANALYSIS / "paired_contrasts.json", pairs)

    # ---------------- figures ------------------------------------------------
    A.FIGURES.mkdir(parents=True, exist_ok=True)
    sat = json.loads((A.ANALYSIS / "saturated_additive_space.json").read_text())
    sel = json.loads((A.ANALYSIS / "ridge_selection.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    names = ["SAT-SIZE", "SAT-RAWCOUNT", "INIT4", "SAT-NORM"]
    vals = [sat["designs"][n]["targets"]["CONT"]["tolerances"]["1e-08"]["mse_min"] for n in names]
    vals_q2 = [sat["designs"][n]["targets"]["Q2"]["tolerances"]["1e-08"]["mse_min"] for n in names]
    xs = np.arange(len(names))
    ax[0].bar(xs - 0.2, vals, 0.38, label="CONT", color="#4477aa")
    ax[0].bar(xs + 0.2, vals_q2, 0.38, label="Q2", color="#cc6677")
    for i, (v, vq) in enumerate(zip(vals, vals_q2)):
        ax[0].annotate(f"{v:.3g}", (i - 0.2, v), ha="center", va="bottom", fontsize=7)
        ax[0].annotate(f"{vq:.3g}", (i + 0.2, vq), ha="center", va="bottom", fontsize=7)
    refs = {"ADD actual": sat["reference_actual_fit_error"]["A-CONT"]["d_fit_mse"],
            "MLP actual": sat["reference_actual_fit_error"]["M-CONT"]["d_fit_mse"],
            "GINE actual": sat["reference_actual_fit_error"]["G-CONT"]["d_fit_mse"]}
    for k, (nm, v) in enumerate(refs.items()):
        ax[0].axhline(v, ls="--", lw=1, color=f"C{k+2}")
        ax[0].annotate(f"{nm} {v:.3f}", (len(names) - 0.55, v), fontsize=7, color=f"C{k+2}")
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylabel("minimum D_fit MSE (native units)")
    ax[0].set_title("a. saturated additive floor vs actual fit error", fontsize=9)
    ax[0].set_yscale("log")
    ax[0].legend(fontsize=8)
    mdl = ["ADD-4", "ADD-16", "ADD-16+JOINT"]
    curves = []
    with (A.ANALYSIS / "ridge_cv_curves.csv").open() as fh:
        curves += [r for r in csv.DictReader(fh)]
    with (A.ANALYSIS / "phaseD_cv_curves.csv").open() as fh:
        curves += [r for r in csv.DictReader(fh)]
    for k, m in enumerate(mdl):
        for tg, ls in (("CONT", "-"), ("Q2", "--")):
            for f in (0, 1, 2):
                rows = sorted([r for r in curves if r["model"] == m and r["target"] == tg
                               and r["fold"] == str(f) and r["feasible"] == "True"],
                              key=lambda r: int(r["df_target"]))
                if not rows:
                    continue
                ax[1].plot([int(r["df_target"]) for r in rows],
                           [float(r["ratio"]) for r in rows], ls, color=f"C{k}", lw=1, alpha=0.45)
        if m in sel["selection"]:
            selmap = sel["selection"][m]["CONT"]["grid"]
        else:
            jsel = json.loads((A.ANALYSIS / "joint_kernel.json").read_text())
            selmap = jsel["selection"]["CONT"]["grid"]
        pts = sorted([(int(a), b["mean_ratio"]) for a, b in selmap.items()
                      if b["mean_ratio"] is not None])
        if pts:
            ax[1].plot([a for a, _ in pts], [b for _, b in pts], "o-", color=f"C{k}", ms=3,
                       label=f"{m.replace('ADD-16+', '')} (CONT mean)")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("target effective df")
    ax[1].set_ylabel("mean fold-val MSE / fold-train var")
    ax[1].set_title("b. internal CV curves (thin: individual folds)", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(A.FIGURES / "fig1_capacity_and_cv.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    show = [("A-CONT:FROZEN-BEST", "frozen ADD"), ("ADD-4:FULL:CONT", "ADD-4 ridge"),
            ("ADD-16:FULL:CONT", "ADD-16 ridge"), ("ADD+JOINT:FULL:CONT", "ADD+JOINT"),
            ("M-CONT:FROZEN-BEST", "frozen MLP"), ("G-CONT:FROZEN-BEST", "frozen GINE*")]
    xs = np.arange(len(show))
    for j, split in enumerate(("check", "valid")):
        sk = []
        for name, _ in show:
            r = preds[name]
            y = target_vector(r["target"])[R[split]]
            const = float(target_vector(r["target"])[R["fit"]].mean())
            sk.append(float(1 - np.mean((r["pred"][R[split]] - y) ** 2) / np.mean((y - const) ** 2)))
        ax[j].bar(xs, sk, color=["#4477aa"] * 4 + ["#66aa55"] * 2)
        ax[j].set_xticks(xs)
        ax[j].set_xticklabels([s for _, s in show], rotation=35, ha="right", fontsize=7)
        ax[j].set_ylabel("native MSE skill (CONT)")
        ax[j].set_title(f"{'a' if j == 0 else 'b'}. CONT skill on {split}", fontsize=9)
        ax[j].set_ylim(0, 0.8)
    ax[1].annotate("* GINE was fitted on official Train", (0.02, 0.02), xycoords="axes fraction",
                   fontsize=7)
    fig.tight_layout()
    fig.savefig(A.FIGURES / "fig3_heldout_spaces.png", dpi=160)
    plt.close(fig)

    fine = json.loads((A.ANALYSIS / "fine_residual_decomposition.json").read_text())
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    models = ["ADD-4", "ADD-16", "ADD-16+JOINT"]
    labels = ["ADD-4", "ADD-16", "ADD+JOINT"]
    comps = {"C": "C (coarse)", "R_300": "R @df300", "R_600": "R @df600"}
    xs = np.arange(len(models))
    for k, (key, lab) in enumerate(comps.items()):
        vals = []
        for m in models:
            if key == "C":
                vals.append(fine["models"][m]["components"]["C"]["check"]["explained_variance_this_split"])
            else:
                vals.append(fine["models"][m]["R_at_common_df"][key.split("_")[1]]["check"]["explained_variance_this_split"])
        ax[0].bar(xs + (k - 1) * 0.26, vals, 0.26, label=lab, color=f"C{k}")
    mf = json.loads((A.RUNS / "M-FINE" / "M-FINE.json").read_text())
    r_std = float(np.std(target_vector("R_FINE")[R["check"]]))
    ev = 1 - mf["best_metrics"]["check_rmse"] ** 2 / r_std ** 2
    ax[0].axhline(ev, ls=":", color="k", lw=1)
    ax[0].annotate(f"MLP-FINE R EV {ev:.2f}", (0.02, ev), fontsize=7)
    ax[0].set_xticks(xs)
    ax[0].set_xticklabels(labels, fontsize=8)
    ax[0].set_ylabel("D_check explained variance")
    ax[0].set_title("a. coarse C vs fine R predictability", fontsize=9)
    ax[0].legend(fontsize=7)
    dec = {m: fine["models"][m]["error_decomposition"]["check"] for m in models}
    ax[1].bar(xs - 0.2, [dec[m]["mse_C_component"] for m in models], 0.38, label="C component", color="#4477aa")
    ax[1].bar(xs + 0.2, [dec[m]["mse_R_component"] for m in models], 0.38, label="R component", color="#cc6677")
    for i, m in enumerate(models):
        ax[1].annotate(f"MSE_y={dec[m]['mse_y']:.3f}", (i, max(dec[m]["mse_C_component"],
                                                                dec[m]["mse_R_component"]) + 0.02),
                       ha="center", fontsize=7)
    ax[1].set_xticks(xs)
    ax[1].set_xticklabels(labels, fontsize=8)
    ax[1].set_ylabel("D_check MSE contribution")
    ax[1].set_title("b. prediction-error split (cross term excluded)", fontsize=9)
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(A.FIGURES / "fig4_fine_residual.png", dpi=160)
    plt.close(fig)

    print(f"aggregate wall clock {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()

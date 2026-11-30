"""ASKL-v0 figures (max 6) and the machine-readable run manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K

ORDER_A = ["A-CORE", "A-ALL", "A-CORE-DROP", "A-ALL-DROP", "A-CORE-L2", "A-ALL-L2",
           "A-CORE-RIDGE", "A-ALL-RIDGE", "A-CORE-LOGREG", "A-ALL-LOGREG"]
ORDER_B = ["B-RAW", "B-DETAIL", "B-RESOLUTION", "B-ERASE"]
ORDER_C = ["POINT(A-CORE)", "PAIR-REAL(A-CORE)", "PAIR-NULL(A-CORE)",
           "POINT(A-ALL)", "PAIR-REAL(A-ALL)", "PAIR-NULL(A-ALL)"]


def _runs(ds: str) -> dict:
    out = {}
    for d in sorted((K.RUNS / ds).glob("*")):
        p = d / "summary.json"
        if p.is_file():
            out[d.name.replace("_seed0", "").replace("_seed1", "")] = K.read_json(p)
    return out


def _hist(arm_summary: dict) -> list[dict]:
    return arm_summary.get("history") or []


def fig_curves(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _runs(ds)
    key = "check_roc_auc" if ds == "hiv" else "check_rmse"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, group, title in ((axes[0], ORDER_A, "Phase A (exact counts)"),
                             (axes[1], ORDER_B, "Phase B (multi-resolution)")):
        plotted = False
        for arm in group:
            h = _hist(runs.get(arm, {}))
            if not h:
                continue
            ep = [r["epoch"] for r in h]
            v = [r.get(key) for r in h]
            if any(x is None for x in v):
                continue
            ax.plot(ep, v, label=arm, lw=1.4)
            plotted = True
        ax.set_title(f"{ds} — {title}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("D_check ROC-AUC" if ds == "hiv" else "D_check RMSE (logD)")
        ax.grid(alpha=0.3)
        if plotted:
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig1_learning_curves_{ds}.png", dpi=150)
    plt.close(fig)


def fig_resolution(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import asrl_data as D

    b = D.Bundle(ds)
    prop = b.proportions()
    f2m = b.f2m[b.f_keep]
    size = np.bincount(f2m, minlength=b.nM)
    mass_m = prop["mass_m"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, sel_name, sel in ((axes[0], "Coarse parent", b.m2c), (axes[1], "MID parent", f2m)):
        n_child = np.bincount(sel, minlength=(b.nC if sel_name == "Coarse parent" else b.nM))
        mass = mass_m if sel_name == "Coarse parent" else prop["mass_f"]
        idx = sel if sel_name == "Coarse parent" else sel
        m = np.bincount(idx, weights=mass, minlength=n_child.size)
        bins = [1, 2, 3, 5, 10, 20, 10 ** 9]
        lab, val = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            s = (n_child >= lo) & (n_child < hi)
            if s.sum() == 0:
                continue
            lab.append(f"{lo}-{hi if hi < 10**8 else '+'}")
            val.append(float(m[s].sum() / max(m.sum(), 1e-12)))
        ax.bar(lab, val, color="#4477aa")
        ax.set_title(f"{ds}: fit mass by number of {'FULL' if sel_name == 'MID parent' else 'MID'} children")
        ax.set_ylabel("fraction of fit occurrence mass")
        ax.set_xlabel("children per parent")
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig2_resolution_support_{ds}.png", dpi=150)
    plt.close(fig)


def fig_arms(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = _runs(ds)
    key = "check_roc_auc" if ds == "hiv" else "check_rmse"
    fig, ax = plt.subplots(figsize=(9, 3.8))
    labels, vals, colors = [], [], []
    for arm in ORDER_A + ORDER_B + ORDER_C:
        s = runs.get(arm)
        if not s or "check" not in s and key not in (s.get("final") or {}):
            continue
        v = None
        pred = Path(s["_dir"]) / "chosen_predictions.npz" if "_dir" in s else None
        if pred is not None and pred.is_file():
            z = np.load(pred)
            import asrl_data as D

            b = D.Bundle(ds)
            if ds == "hiv":
                v = K.auc_ap(b.y[b.check], K.sigmoid(np.asarray(z["check_logit"])))["roc_auc"]
            else:
                v = K.rmse(b.y[b.check], np.asarray(z["check"]))
        if v is None:
            continue
        labels.append(arm)
        vals.append(v)
        colors.append("#4477aa" if arm in ORDER_A else
                      ("#cc6677" if arm in ORDER_B else "#228833"))
    ax.bar(range(len(vals)), vals, color=colors)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("D_check ROC-AUC" if ds == "hiv" else "D_check RMSE")
    ax.grid(alpha=0.3, axis="y")
    ax.set_title(f"{ds}: selected-checkpoint D_check performance")
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig3_arms_{ds}.png", dpi=150)
    plt.close(fig)


def fig_unseen(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = K.ANALYSIS / f"unseen_structure_transfer_{ds}.json"
    if not p.is_file():
        return
    d = K.read_json(p)
    arms = list(d["arms"])
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    vals = []
    for a in arms:
        r = d["arms"][a]
        if "open_closed" not in r:
            continue
        c = r["open_closed"]["check"]
        vals.append((a, c.get("delta_auc_open_minus_closed",
                              -c.get("delta_rmse_open_minus_closed", 0.0))))
    if not vals:
        return
    ax.bar([v[0] for v in vals], [v[1] for v in vals], color="#aa7744")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("OPEN − CLOSED (D_check)")
    ax.set_title(f"{ds}: value of coarse observations for truly unseen FULL identities")
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig4_unseen_{ds}.png", dpi=150)
    plt.close(fig)


def fig_pairs(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import asrl_data as D

    runs = _runs(ds)
    b = D.Bundle(ds)
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    labels, vals = [], []
    for arm in ORDER_C:
        s = runs.get(arm)
        if not s:
            continue
        p = Path(s["_dir"]) / "chosen_predictions.npz"
        if not p.is_file():
            continue
        z = np.load(p)
        v = (K.auc_ap(b.y[b.check], K.sigmoid(np.asarray(z["check_logit"])))["roc_auc"]
             if ds == "hiv" else K.rmse(b.y[b.check], np.asarray(z["check"])))
        labels.append(arm)
        vals.append(v)
    if vals:
        ax.bar(labels, vals, color="#228833")
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("D_check ROC-AUC" if ds == "hiv" else "D_check RMSE")
        ax.set_title(f"{ds}: comparison supervision (REAL vs matched NULL)")
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig5_pairs_{ds}.png", dpi=150)
    plt.close(fig)


def fig_cases(ds: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p = K.ANALYSIS / f"refinement_cases_{ds}.json"
    if not p.is_file():
        return
    d = K.read_json(p)
    cases = d.get("cases") or []
    if not cases:
        return
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(cases))
    ax.bar(x - 0.2, [c["mean_abs_delta_prediction"] for c in cases], width=0.4,
           label="mean |Δprediction|")
    ax.bar(x + 0.2, [c["frac_utility_positive"] for c in cases], width=0.4,
           label="frac. U>0")
    ax.set_xticks(x)
    ax.set_xticklabels([f"f{c['f']}\ndoc={c['doc_freq_fit']}" for c in cases], fontsize=7)
    ax.set_title(f"{ds}: frozen fine-detail coarsening on D_check (model {d['arm']})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(K.FIGURES / f"fig6_cases_{ds}.png", dpi=150)
    plt.close(fig)


def manifest() -> dict:
    cfg_path = K.CONFIGS / "frozen.json"
    out = {"round_id": K.ROUND_ID, "git": K.git_state(), "environment": K.environment(),
           "frozen_config": K.read_json(cfg_path),
           "frozen_config_sha256": K.sha256_file(cfg_path),
           "assets": {}, "runs": {}, "analysis_files": {}}
    for ds in ("hiv", "lipo"):
        for name in (f"askl_{ds}.npz", f"askl_{ds}_refit.npz"):
            p = K.DATA / name
            if p.is_file():
                out["assets"][name] = {"sha256": K.sha256_file(p), "bytes": p.stat().st_size}
        runs = {}
        for d in sorted((K.RUNS / ds).glob("*")):
            s = d / "summary.json"
            if s.is_file():
                j = K.read_json(s)
                runs[d.name] = {
                    "arm": j.get("arm"), "seed": j.get("seed"),
                    "best_epoch": j.get("best_epoch"),
                    "best_check_score": j.get("best_check_score"),
                    "n_params": j.get("n_params"), "seconds": j.get("seconds"),
                    "epochs": j.get("epochs"), "kind": j.get("kind"),
                    "spec": j.get("spec"), "git_commit": (j.get("git") or {}).get("commit"),
                    "env": {k: (j.get("environment") or {}).get(k)
                            for k in ("gpu", "torch", "hostname")},
                    "files": {f.name: K.sha256_file(f) for f in sorted(d.iterdir())
                              if f.is_file()},
                }
        out["runs"][ds] = runs
    for p in sorted(K.ANALYSIS.glob("*")):
        if p.is_file() and p.suffix in (".json", ".csv", ".md"):
            out["analysis_files"][p.name] = K.sha256_file(p)
    K.write_json(K.ROUND / "run_manifest.json", out)
    return out


TOPICS = (("curves", "learning_curves"), ("resolution_support", "resolution_support"),
          ("arms", "arms"), ("unseen", "unseen"), ("pairs", "pairs"), ("cases", "cases"))


def _stack(topics) -> None:
    """One file per figure topic: HIV panel above the Lipo panel (protocol: <=6)."""
    from PIL import Image

    for i, (topic, name) in enumerate(topics, start=1):
        paths = [K.FIGURES / f"fig{i}_{name}_{ds}.png" for ds in ("hiv", "lipo")]
        if not all(p.is_file() for p in paths):
            print(f"[fig] stack skipped for {topic}")
            continue
        ims = [Image.open(p) for p in paths]
        w = max(im.width for im in ims)
        out = Image.new("RGB", (w, sum(im.height for im in ims)), "white")
        y = 0
        for im in ims:
            out.paste(im, ((w - im.width) // 2, y))
            y += im.height
        out.save(K.FIGURES / f"fig{i}_{topic}.png")
        for p in paths:
            p.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--manifest", action="store_true")
    args = ap.parse_args()
    K.FIGURES.mkdir(parents=True, exist_ok=True)
    if args.figures:
        for ds in ("hiv", "lipo"):
            for fn in (fig_curves, fig_resolution, fig_arms, fig_unseen, fig_pairs, fig_cases):
                try:
                    fn(ds)
                except Exception as exc:  # keep the round moving
                    print(f"[fig] {fn.__name__}({ds}) skipped: {exc!r}")
        _stack(TOPICS)
        print("figures written to", K.rel(K.FIGURES))
    if args.manifest:
        m = manifest()
        print(f"manifest: {len(m['runs'].get('hiv', {}))} hiv runs, "
              f"{len(m['runs'].get('lipo', {}))} lipo runs")


if __name__ == "__main__":
    main()

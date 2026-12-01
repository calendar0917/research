"""SDLG-v0 pre-defined analysis: metrics, paired bootstrap, branch decisions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import asrl_data as D

NEW = K.RUNS
ASK = K.ASKL_RUNS
FIXED = {"hiv": (1, 2, 5, 10, 20, 50), "lipo": (10, 30, 60, 120, 240)}


def metric(name, y, p):
    if name == "hiv":
        m = K.auc_ap(y, p)
        return {"auc": m["roc_auc"], "ap": m["ap"]}
    return {"rmse": K.rmse(y, p), "mae": K.mae(y, p), "spearman": K.spearman(y, p)}


def load_arm(dataset, arm, tag="seed0", root=NEW):
    d = root / dataset / f"{arm}_{tag}"
    if not (d / "summary.json").exists():
        return None
    s = json.loads((d / "summary.json").read_text())
    z = dict(np.load(d / "epoch_predictions.npz"))
    c = dict(np.load(d / "chosen_predictions.npz"))
    return {"dir": d, "summary": s, "epochs": z, "chosen": c, "dataset": dataset,
            "arm": arm, "best_epoch": int(s["best_epoch"])}


def arm_numbers(a, b):
    ds = a["dataset"]
    y = b.y
    out = {"dataset": ds, "arm": a["arm"], "seed": a["summary"]["seed"],
           "best_epoch": a["best_epoch"], "n_params": a["summary"]["n_params"],
           "seconds": a["summary"]["seconds"], "phase": a["summary"]["spec"].get("phase"),
           "parameterisation": a["summary"]["spec"].get("parameterisation"),
           "l2_struct": a["summary"]["spec"].get("l2_struct"),
           "group_prior": bool(a["summary"]["spec"].get("group_penalty")),
           "run_dir": K.rel(a["dir"])}
    for split in ("check", "valid"):
        rows = getattr(b, split)
        for mode in ("open", "closed"):
            key = f"{split}_logit" if split in a["chosen"] else None
            if mode == "closed":
                key = f"{split}_closed_logit"
            elif split == "check":
                key = "check_logit"
            if key is None or key not in a["chosen"]:
                continue
            m = metric(ds, y[rows], a["chosen"][key])
            for k, v in m.items():
                out[f"{split}_{mode}_{k}"] = v
        rec = a["summary"]["final"]
        for k, v in rec.items():
            if k.startswith(f"{split}_") and isinstance(v, (int, float)):
                out[f"final_{k}"] = v
    return out


def fixed_rows(a, b):
    ds = a["dataset"]
    rows = []
    for ep in FIXED[ds]:
        rec = {"dataset": ds, "arm": a["arm"], "seed": a["summary"]["seed"], "epoch": ep}
        for split in ("check", "valid"):
            rr = getattr(b, split)
            for mode in ("open", "closed"):
                key = f"ep{ep}_{split}" if mode == "open" else f"ep{ep}_{split}_closed"
                if key not in a["epochs"]:
                    continue
                m = metric(ds, b.y[rr], a["epochs"][key])
                for k, v in m.items():
                    rec[f"{split}_{mode}_{k}"] = v
        rows.append(rec)
    return rows


def contrast(ds, b, a, c, split="check", mode="open"):
    """Gain of candidate over baseline, positive = improvement."""
    rr = getattr(b, split)
    y = b.y[rr]
    boot = K.ClusterBootstrap(b.scaffold[rr], n_boot=K.N_BOOT, seed=K.SEED)
    base = a["chosen"][f"{split}_logit" if mode == "open" else f"{split}_closed_logit"]
    cand = c["chosen"][f"{split}_logit" if mode == "open" else f"{split}_closed_logit"]
    if ds == "hiv":
        r = boot.paired_auc_ap(y, base, cand)
    else:
        r = boot.paired_rmse(y, base, cand)
    r.update({"dataset": ds, "split": split, "mode": mode,
              "baseline": a["arm"], "candidate": c["arm"]})
    return r


def first_layer_support_contrib(a, b):
    d = a["dir"]
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    W = ck["state_dict"]["W"].numpy()
    spec = a["summary"]["spec"]
    use = spec.get("use", "all" if spec.get("kind", "flat") == "flat" else "full")
    X = {"core": b.core, "all": b.all}[use]
    assert X.shape[1] == W.shape[0]
    rows = b.check
    Xc = X[rows]
    rms = np.sqrt(np.asarray(Xc.multiply(Xc).mean(axis=0)).ravel())  # per column
    contrib = np.sqrt((rms ** 2) * (W ** 2).mean(axis=1))
    start = b.nP
    ids = b.a_core_f if use == "core" else b.a_all_f
    n_extra = X.shape[1] - start - ids.size
    if n_extra > 0:
        pass
    z = np.load(K.ANALYSIS / f"group_assignments_{b.name}.npz")
    support = np.asarray(z["support"], np.int64)
    bin_id = np.asarray(z["support_bin"], np.int8)
    z.close()
    out = {}
    for i, lab in enumerate(("1-2", "3-5", "6-15", "16+")):
        sel = np.flatnonzero(bin_id == i)
        if sel.size:
            out[lab] = float(np.sqrt(np.mean(contrib[start + sel] ** 2)))
    out["noneligible_full"] = float(np.sqrt(np.mean(
        np.concatenate([contrib[start + np.flatnonzero(bin_id < 0)],
                        contrib[start + ids.size:]] ) ** 2))) \
        if (bin_id < 0).any() else None
    out["primitive_block"] = float(np.sqrt(np.mean(contrib[:start] ** 2))) if start else None
    return out


def family_data_audit(ds, b):
    z = np.load(K.ANALYSIS / f"group_assignments_{ds}.npz")
    fam_r = np.asarray(z["fam_real"])
    fam_n = np.asarray(z["fam_null"])
    ids = np.asarray(z["ids"])
    z.close()
    X = b.xF[b.fit][:, ids].astype(np.float64)
    Xb = (X > 0).astype(np.float64)

    def cooc(fam):
        vals = []
        for c in np.unique(fam[fam >= 0]).tolist():
            sel = np.flatnonzero(fam == c)
            if sel.size < 2:
                continue
            A = Xb[:, sel]
            inter = A.T @ A
            union = A.sum(0)[:, None] + A.sum(0)[None, :] - inter
            jac = inter / np.maximum(union, 1)
            vals.append(jac[np.triu_indices(sel.size, 1)])
        return float(np.mean(np.concatenate(vals))) if vals else float("nan")

    def corr(fam):
        vals = []
        Xc = X - X.mean(0)
        sd = Xc.std(0)
        for c in np.unique(fam[fam >= 0]).tolist():
            sel = np.flatnonzero(fam == c)
            if sel.size < 2:
                continue
            Z = Xc[:, sel] / np.maximum(sd[sel], 1e-12)
            C = (Z.T @ Z) / X.shape[0]
            vals.append(C[np.triu_indices(sel.size, 1)])
        return float(np.mean(np.concatenate(vals))) if vals else float("nan")

    support = np.asarray(np.load(K.ANALYSIS / f"group_assignments_{ds}.npz")["support"])
    return {"real_family_mean_jaccard": cooc(fam_r),
            "null_family_mean_jaccard": cooc(fam_n),
            "real_family_mean_feature_corr": corr(fam_r),
            "null_family_mean_feature_corr": corr(fam_n),
            "real_support_mean": float(support[fam_r >= 0].mean()),
            "null_support_mean": float(support[fam_n >= 0].mean())}


def main():
    bundles = {ds: D.Bundle(ds) for ds in ("hiv", "lipo")}
    runs = {}
    for ds in ("hiv", "lipo"):
        for arm in ("R-RAW", "R-DETAIL", "G-ISO", "G-REAL", "G-NULL"):
            runs[(ds, arm)] = load_arm(ds, arm)
        if ds == "lipo":
            runs[(ds, "V-CORE-L2")] = load_arm(ds, "V-CORE-L2", "seed1")
            runs[(ds, "V-ALL-L2")] = load_arm(ds, "V-ALL-L2", "seed1")
    runs = {k: v for k, v in runs.items() if v is not None}

    rows, fixed_out = [], []
    for (ds, arm), a in runs.items():
        rows.append(arm_numbers(a, bundles[ds]))
        fixed_out.extend(fixed_rows(a, bundles[ds]))
    K.write_csv(K.ANALYSIS / "corrected_detail_metrics.csv",
                [r for r in rows if (r["dataset"], r["arm"]) in
                 {(d, x) for d in ("hiv", "lipo") for x in ("R-RAW", "R-DETAIL")}])
    K.write_csv(K.ANALYSIS / "l2_replication.csv",
                [r for r in rows if r["arm"] in ("V-CORE-L2", "V-ALL-L2", "G-ISO")])
    K.write_csv(K.ANALYSIS / "main_metrics.csv", rows)
    K.write_csv(K.ANALYSIS / "fixed_epoch_metrics.csv", fixed_out)

    paired = {}
    # phase R (closed selection, report open as compatibility)
    for ds in ("hiv", "lipo"):
        if (ds, "R-RAW") in runs and (ds, "R-DETAIL") in runs:
            for split in ("check", "valid"):
                for mode in ("closed", "open"):
                    if mode == "closed" and ds == "lipo":
                        continue  # flat exact-count readers have no unseen fallback
                    paired[f"{ds}/R-DETAIL_vs_R-RAW/{split}_{mode}"] = contrast(
                        ds, bundles[ds], runs[(ds, "R-RAW")], runs[(ds, "R-DETAIL")],
                        split, mode)
    # phase G
    for ds in ("hiv", "lipo"):
        for base, cand in (("G-ISO", "G-REAL"), ("G-NULL", "G-REAL"),
                           ("G-ISO", "G-NULL")):
            for split in ("check", "valid"):
                paired[f"{ds}/{cand}_vs_{base}/{split}"] = contrast(
                    ds, bundles[ds], runs[(ds, base)], runs[(ds, cand)], split, "open")
    # phase V, seed 1, fresh matched pair
    lipo = bundles["lipo"]
    if ("lipo", "V-CORE-L2") in runs and ("lipo", "V-ALL-L2") in runs:
        for split in ("check", "valid"):
            paired[f"lipo/V-ALL-L2_vs_V-CORE-L2_seed1/{split}"] = contrast(
                "lipo", lipo, runs[("lipo", "V-CORE-L2")], runs[("lipo", "V-ALL-L2")],
                split, "open")
    # phase V historical seed 0
    hist = {a: load_arm("lipo", f"A-{a}-L2", "seed0", root=ASK)
            for a in ("CORE", "ALL")}
    if all(v is not None for v in hist.values()):
        for split in ("check", "valid"):
            paired[f"lipo/A-ALL-L2_vs_A-CORE-L2_seed0/{split}"] = contrast(
                "lipo", lipo, hist["CORE"], hist["ALL"], split, "open")
    K.write_json(K.ANALYSIS / "paired_contrasts.json", paired)

    # seed replication table (seed 0 historical + seed 1 fresh + mean)
    l2 = {}
    for arm, key in (("CORE-L2", "A-CORE-L2"), ("ALL-L2", "A-ALL-L2")):
        s0 = arm_numbers(hist[arm], lipo)
        s1 = arm_numbers(runs[("lipo", f"V-{arm}")], lipo) \
            if ("lipo", f"V-{arm}") in runs else None
        l2[arm] = {"seed0": s0, "seed1": s1}
    gains = {}
    for seed, k0, k1 in (("seed0", hist["CORE"], hist["ALL"]),
                         ("seed1", runs.get(("lipo", "V-CORE-L2")),
                          runs.get(("lipo", "V-ALL-L2")))):
        if k0 is None or k1 is None:
            continue
        gains[seed] = {}
        for split in ("check", "valid"):
            y = lipo.y[getattr(lipo, split)]
            base = k0["chosen"][f"{split}_logit"]
            cand = k1["chosen"][f"{split}_logit"]
            gains[seed][split] = {"gain_rmse_all_minus_core": float(
                K.rmse(y, base) - K.rmse(y, cand))}
    l2["gains"] = gains
    l2["sign_consistent_check"] = bool(
        len(gains) == 2 and all(g["check"]["gain_rmse_all_minus_core"] > 0
                                for g in gains.values()))
    l2["sign_consistent_valid"] = bool(
        len(gains) == 2 and all(g["valid"]["gain_rmse_all_minus_core"] > 0
                                for g in gains.values()))
    K.write_json(K.ANALYSIS / "l2_seed_replication.json", l2)

    # G audit
    audit = {"families": {}, "arms": {}, "families_data": {}, "engineering": {}}
    for ds in ("hiv", "lipo"):
        p = K.ANALYSIS / f"family_audit_{ds}.json"
        audit["families"][ds] = json.loads(p.read_text()) if p.exists() else None
    for ds in ("hiv", "lipo"):
        audit["families_data"][ds] = family_data_audit(ds, bundles[ds])
        for arm in ("G-ISO", "G-REAL", "G-NULL"):
            a = runs.get((ds, arm))
            if a is None:
                continue
            h = a["summary"]["history"]
            fin = h[-1]
            rec = {"best_epoch": a["best_epoch"], "n_params": a["summary"]["n_params"],
                   "final": {k: v for k, v in fin.items()
                             if k.startswith(("group_", "check_", "valid_"))},
                   "penalty_over_task": a["summary"].get("penalty_over_task"),
                   "support_contrib": first_layer_support_contrib(a, bundles[ds])}
            audit["arms"][f"{ds}/{arm}"] = rec
    # engineering: G-ISO must reproduce the historical A-*-L2 seed0 arm exactly
    repro = {}
    for ds, arm in (("hiv", "A-CORE-L2"), ("lipo", "A-ALL-L2")):
        h = load_arm(ds, arm, "seed0", root=ASK)
        g = runs.get((ds, "G-ISO"))
        if h is not None and g is not None:
            diffs = {}
            for split in ("check", "valid"):
                y = bundles[ds].y[getattr(bundles[ds], split)]
                mh = metric(ds, y, h["chosen"][f"{split}_logit"])
                mg = metric(ds, y, g["chosen"][f"{split}_logit"])
                diffs[split] = {k: float(abs(mh[k] - mg[k])) for k in mh}
            repro[ds] = diffs
    audit["engineering"]["iso_reproduces_askl_seed0_max_metric_diff"] = repro
    audit["engineering"]["gates"] = json.loads(
        (K.ANALYSIS / "verification.json").read_text())["gates"]
    K.write_json(K.ANALYSIS / "group_prior_audit.json", audit)

    # branch decisions (pre-defined)
    decision = {"phase_R": {}, "phase_V": {}, "phase_G": {}, "flags": []}
    for ds in ("hiv", "lipo"):
        c = paired.get(f"{ds}/R-DETAIL_vs_R-RAW/check_open")
        if c:
            gain = c.get("gain_auc", c.get("gain_rmse"))
            decision["phase_R"][ds] = {"check_gain_detail_over_raw": gain,
                                      "check_ci": c.get("auc_diff_ci", c.get("rmse_diff_ci")),
                                      "valid_gain": paired.get(
                                          f"{ds}/R-DETAIL_vs_R-RAW/valid_open", {}).get(
                                              "gain_auc", paired.get(
                                                  f"{ds}/R-DETAIL_vs_R-RAW/valid_open", {}).get("gain_rmse"))}
    decision["phase_V"] = {"sign_consistent_check": l2["sign_consistent_check"],
                           "sign_consistent_valid": l2["sign_consistent_valid"],
                           "gains": gains}
    # support / intervention gates
    support_ok = True
    intervention_ok = True
    fam_audit = {ds: json.loads((K.ANALYSIS / f"family_audit_{ds}.json").read_text())
                 for ds in ("hiv", "lipo")
                 if (K.ANALYSIS / f"family_audit_{ds}.json").exists()}
    for ds in ("hiv", "lipo"):
        f = fam_audit.get(ds, {})
        if not f:
            support_ok = False
            continue
        support_ok &= f["family_stats"]["p"] >= 100 and \
            f["eligible_fit_occurrence_mass_fraction"] >= 0.2
        intervention_ok &= (f["null"]["types_changed_fraction"] >= 0.5
                            and f["null"]["original_pairs_broken"] >= 0.4)
    checks = {}
    for ds in ("hiv", "lipo"):
        for other in ("ISO", "NULL"):
            c = paired.get(f"{ds}/G-REAL_vs_G-{other}/check")
            if c:
                checks[f"real_vs_{other}_{ds}"] = c.get(
                    "gain_auc", c.get("gain_rmse"))
        c = paired.get(f"{ds}/G-REAL_vs_G-ISO/valid")
        v = paired.get(f"{ds}/G-REAL_vs_G-NULL/valid")
        if c:
            checks[f"real_vs_ISO_valid_{ds}"] = c.get("gain_auc", c.get("gain_rmse"))
        if v:
            checks[f"real_vs_NULL_valid_{ds}"] = v.get("gain_auc", v.get("gain_rmse"))
    thr = {"hiv": 0.008, "lipo": 0.02}
    real_beats = {}
    for ds in ("hiv", "lipo"):
        ok = True
        for other in ("ISO", "NULL"):
            g = checks.get(f"real_vs_{other}_{ds}")
            ok &= g is not None and g >= thr[ds]
        real_beats[ds] = bool(ok)
    null_gains = {ds: checks.get(f"real_vs_NULL_{ds}") for ds in ("hiv", "lipo")}
    generic = all((checks.get(f"real_vs_ISO_{ds}") or 0) > 0 and
                  abs(null_gains[ds] or 0) < thr[ds] for ds in ("hiv", "lipo"))
    gates_ok = bool(json.loads((K.ANALYSIS / "verification.json").read_text())["pass"])
    if not (support_ok and intervention_ok and gates_ok):
        decision["phase_G"]["case"] = "D_UNRESOLVED"
        decision["flags"].append("UNRESOLVED")
        decision["phase_G"]["gap"] = {"support_ok": support_ok,
                                      "intervention_ok": intervention_ok,
                                      "gates_ok": gates_ok}
    elif any(real_beats.values()):
        decision["phase_G"]["case"] = "A_PROMISING"
        decision["flags"].append("STRUCTURE_DISTINCTION_PRIOR_PROMISING")
    elif generic:
        decision["phase_G"]["case"] = "B_GENERIC"
        decision["flags"].append("GENERIC_ANISOTROPIC_REGULARISATION_SIGNAL")
    elif all((checks.get(f"real_vs_ISO_{ds}") or 0) < thr[ds] for ds in ("hiv", "lipo")):
        decision["phase_G"]["case"] = "C_UNSUPPORTED"
        decision["flags"].append("STRUCTURE_DISTINCTION_PRIOR_UNSUPPORTED")
    else:
        decision["phase_G"]["case"] = "D_UNRESOLVED"
        decision["flags"].append("UNRESOLVED")
    decision["phase_G"]["thresholds"] = thr
    decision["phase_G"]["gains"] = checks
    K.write_json(K.ANALYSIS / "branch_decisions.json", decision)
    print(json.dumps({"metrics": len(rows), "paired": len(paired),
                      "decision": decision["phase_G"], "flags": decision["flags"],
                      "l2": {k: l2.get(k) for k in ("sign_consistent_check",
                                                    "sign_consistent_valid")}},
                     indent=2, default=float))


if __name__ == "__main__":
    main()

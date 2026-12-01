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


def improvement(ds, r):
    """Positive = candidate better (Lipo RMSE decrease, HIV AUC increase)."""
    return r.get("gain_auc") if ds == "hiv" else -r.get("gain_rmse")


def chosen_key(ds, split, mode):
    if mode == "closed":
        return f"{split}_closed_logit" if ds == "hiv" else None
    return f"{split}_logit" if ds == "hiv" else split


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
            key = chosen_key(ds, split, mode)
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
    base = a["chosen"][chosen_key(ds, split, mode)]
    cand = c["chosen"][chosen_key(ds, split, mode)]
    if ds == "hiv":
        r = boot.paired_auc_ap(y, base, cand)
    else:
        r = boot.paired_rmse(y, base, cand)
    r["improvement"] = improvement(ds, r)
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
    support = np.asarray(z["support"])
    z.close()
    X = b.xF[b.fit][:, ids].astype(np.float64)

    def stats(fam):
        jac_v, cor_v = [], []
        for c in np.unique(fam[fam >= 0]).tolist():
            sel = np.flatnonzero(fam == c)
            if sel.size < 2:
                continue
            A = np.asarray(X[:, sel].todense())
            B = (A > 0).astype(np.float64)
            inter = B.T @ B
            counts = B.sum(0)
            union = counts[:, None] + counts[None, :] - inter
            jac_v.append((inter / np.maximum(union, 1))[np.triu_indices(sel.size, 1)])
            A = A - A.mean(0)
            sd = A.std(0)
            Z = A / np.maximum(sd, 1e-12)
            C = (Z.T @ Z) / A.shape[0]
            cor_v.append(C[np.triu_indices(sel.size, 1)])
        return (float(np.mean(np.concatenate(jac_v))) if jac_v else float("nan"),
                float(np.mean(np.concatenate(cor_v))) if cor_v else float("nan"))

    jr, cr = stats(fam_r)
    jn, cn = stats(fam_n)
    return {"real_family_mean_jaccard": jr, "null_family_mean_jaccard": jn,
            "real_family_mean_feature_corr": cr, "null_family_mean_feature_corr": cn,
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
    histB = []
    for ds in ("hiv", "lipo"):
        for arm in ("B-RAW", "B-DETAIL"):
            a = load_arm(ds, arm, "seed0", root=ASK)
            if a is not None:
                rec = arm_numbers(a, bundles[ds])
                rec["phase"] = "historical_B"
                rec["saved_eval_parameterisation"] = "raw" if arm == "B-RAW" else "detail"
                histB.append(rec)
    K.write_csv(K.ANALYSIS / "corrected_detail_metrics.csv",
                [r for r in rows if (r["dataset"], r["arm"]) in
                 {(d, x) for d in ("hiv", "lipo") for x in ("R-RAW", "R-DETAIL")}] + histB)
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
    for arm, key in (("CORE-L2", "CORE"), ("ALL-L2", "ALL")):
        s0 = arm_numbers(hist[key], lipo)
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
            base = k0["chosen"][split]
            cand = k1["chosen"][split]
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
                key = chosen_key(ds, split, "open")
                mh = metric(ds, y, h["chosen"][key])
                mg = metric(ds, y, g["chosen"][key])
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
        c = paired.get(f"{ds}/R-DETAIL_vs_R-RAW/check_closed") or \
            paired.get(f"{ds}/R-DETAIL_vs_R-RAW/check_open")
        if c:
            v = paired.get(f"{ds}/R-DETAIL_vs_R-RAW/valid_closed") or \
                paired.get(f"{ds}/R-DETAIL_vs_R-RAW/valid_open")
            decision["phase_R"][ds] = {
                "check_improvement_detail_over_raw": improvement(ds, c),
                "check_ci": c.get("auc_diff_ci", c.get("rmse_diff_ci")),
                "valid_improvement": improvement(ds, v) if v else None}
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
                checks[f"real_vs_{other}_{ds}"] = improvement(ds, c)
        c = paired.get(f"{ds}/G-REAL_vs_G-ISO/valid")
        v = paired.get(f"{ds}/G-REAL_vs_G-NULL/valid")
        if c:
            checks[f"real_vs_ISO_valid_{ds}"] = improvement(ds, c)
        if v:
            checks[f"real_vs_NULL_valid_{ds}"] = improvement(ds, v)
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
    # phase R interpretation flags (dataset-specific; thresholds from the protocol)
    rflags = []
    rh = decision["phase_R"].get("hiv", {})
    rl = decision["phase_R"].get("lipo", {})
    if (rh.get("check_improvement_detail_over_raw") or 0) > 0 and \
            (rh.get("valid_improvement") or 0) > 0:
        rflags.append("DETAIL_PARAMETERISATION_RETAINS_WEAK_SIGNAL_HIV")
    if (rl.get("check_improvement_detail_over_raw") is not None and
            rl["check_improvement_detail_over_raw"] < 0.01 and
            (rl.get("valid_improvement") or 0) <= 0):
        rflags.append("HISTORICAL_DETAIL_GAIN_IMPLEMENTATION_CONFOUNDED_LIPO")
    decision["phase_R"]["flags"] = rflags
    # phase V replication flags
    vflags = []
    if l2["sign_consistent_check"]:
        vflags.append("LIPO_ALL_L2_CHECK_ADVANTAGE_REPLICATES_ACROSS_SEEDS")
    if not l2["sign_consistent_valid"]:
        vflags.append("LIPO_ALL_L2_VALID_ADVANTAGE_NOT_REPLICATED")
    decision["phase_V"]["flags"] = vflags
    decision["flags"].extend(rflags + vflags)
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

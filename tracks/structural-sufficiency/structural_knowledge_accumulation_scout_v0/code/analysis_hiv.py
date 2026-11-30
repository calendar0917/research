"""Route B analysis + branch decisions (CPU, no new training).

Consumes the pulled H-FROZEN / H-ALL / H-SUPPORTED reports, curves, checkpoints
and row predictions.  Produces the HIV main metrics, paired contrasts, TAIL
dependency diagnostics, molecule-group breakdown, resource profile and branch
decisions.  The frozen H-ALL checkpoint is only *probed*; nothing is retrained.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
import torch

import skascout_common as K
import routeB_train as B

ARMS = ["FROZEN", "ALL", "SUPPORTED"]
TAG = {"FROZEN": "hiv-frozen", "ALL": "hiv-all", "SUPPORTED": "hiv-supported"}


def load_report(arm):
    return K.read_json(K.RUNS / TAG[arm] / "report.json")


def load_curve(arm):
    z = np.load(K.RUNS / TAG[arm] / "curve.npz")
    return {k: np.asarray(z[k]) for k in z.files}


def load_pred(arm):
    z = np.load(K.RUNS / TAG[arm] / "predictions.npz")
    return {k: np.asarray(z[k]) for k in z.files}


def load_arm_sparse(name):
    path = {"FROZEN": "hiv_core_sparse.npz", "ALL": "hiv_all_sparse.npz",
            "SUPPORTED": "hiv_supported_sparse.npz"}[name]
    z = np.load(K.DATA / path, allow_pickle=False)
    shape = tuple(int(v) for v in z["shape"])
    X = sp.csr_matrix((np.asarray(z["data"], np.float32),
                       np.asarray(z["indices"], np.int64),
                       np.asarray(z["indptr"], np.int64)), shape=shape)
    z.close()
    return X


def load_all_model():
    rep = load_report("ALL")
    model = B.build_model(rep["n_shared"], rep["n_tail"])
    ck = torch.load(K.RUNS / TAG["ALL"] / "best.pt", map_location="cpu",
                    weights_only=False)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, rep


def predict(model, Xsh, Xex, size, rows, device="cpu", batch=4096):
    xs_all = []
    with torch.no_grad():
        for start in range(0, rows.size, batch):
            sel = rows[start:start + batch]
            out = model(torch.from_numpy(size[sel]),
                        B.sparse_batch(Xsh, sel, torch.device("cpu")),
                        B.sparse_batch(Xex, sel, torch.device("cpu")) if Xex is not None else None)
            xs_all.append(out.detach().numpy())
    return np.concatenate(xs_all).astype(np.float64)


def main() -> None:
    t0 = time.perf_counter()
    lab = np.load(K.DATA / "hiv_labels_allowed.npz", allow_pickle=False)
    y = np.asarray(lab["y"], np.int8)
    n_atoms = np.asarray(lab["n_atoms"], np.int64)
    split_code = np.asarray(lab["split_code"], np.int8)
    scaff = np.asarray(lab["scaffold_code"], np.int64)
    tail_mass_raw = np.asarray(lab["tail_mass_raw"], np.float64)
    n_bonds = np.asarray(lab["n_bonds"], np.int64)
    rows = np.asarray(lab["rows"], np.int64)
    valid = np.where(split_code == 1)[0]
    train = np.where(split_code == 0)[0]

    reg = np.load(K.DATA / "hiv_type_registry.npz", allow_pickle=False)
    tail_group = np.asarray(reg["tail_group"], np.int64)
    tail_df = np.asarray(reg["doc_freq_train_tail"], np.int64)
    tail_sf = np.asarray(reg["scaffold_freq_train_tail"], np.int64)
    sup_ids = np.asarray(reg["supported_tail_ids"], np.int64)
    reg.close()

    reports = {a: load_report(a) for a in ARMS}
    curves = {a: load_curve(a) for a in ARMS}
    preds = {a: load_pred(a) for a in ARMS}

    # ---------------- main metrics table ----------------------------------
    main_rows = []
    for a in ARMS:
        r = reports[a]
        main_rows.append({
            "arm": a, "full_types": 3652 + r["n_tail"], "n_tail": r["n_tail"],
            "parameters": r["n_params"], "first_layer_parameters": r["first_layer_params"],
            "train_auc": r["best_train"]["roc_auc"], "train_ap": r["best_train"]["ap"],
            "valid_auc": r["best_valid"]["roc_auc"],
            "valid_ap": r["best_valid"]["ap"],
            "valid_bce": r["best_valid"]["bce"],
            "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
            "wall_seconds": r["wall_seconds"],
            "gpu_peak_allocated_mb": r["peak_memory"]["peak_allocated_bytes"] / 2 ** 20,
            "gpu_peak_reserved_mb": r["peak_memory"]["peak_reserved_bytes"] / 2 ** 20,
            "train_seconds_median": float(np.median(curves[a]["train_seconds"])),
            "eval_seconds_median": float(np.median(curves[a]["eval_seconds"])),
            "columns": r["columns"], "nnz_shared": r["nnz_shared"],
            "nnz_extra": r["nnz_extra"],
        })
        for ep in (1, 2, 5, 10, 20, 50):
            i = ep - 1
            if i < curves[a]["valid_auc"].size:
                main_rows[-1][f"valid_auc_ep{ep}"] = float(curves[a]["valid_auc"][i])
                main_rows[-1][f"valid_ap_ep{ep}"] = float(curves[a]["valid_ap"][i])
    K.write_csv(K.ANALYSIS / "hiv_main_metrics.csv", main_rows)

    # ---------------- paired scaffold-cluster bootstrap -------------------
    vr = valid
    contrasts = {"hiv_best_checkpoint": [], "matched_epoch_curve": []}
    for cand, base in (("ALL", "FROZEN"), ("SUPPORTED", "FROZEN"),
                       ("SUPPORTED", "ALL")):
        c = K.paired_hiv(preds[base]["best_valid_logit"],
                         preds[cand]["best_valid_logit"], y[vr], scaff[vr])
        c.update({"candidate": cand, "baseline": base,
                  "candidate_best_epoch": reports[cand]["best_epoch"],
                  "baseline_best_epoch": reports[base]["best_epoch"]})
        contrasts["hiv_best_checkpoint"].append(c)
    for ep in (1, 2, 5, 10, 20, 50):
        i = ep - 1
        contrasts["matched_epoch_curve"].append({
            "epoch": ep,
            "delta_auc_all_minus_frozen": float(curves["ALL"]["valid_auc"][i] -
                                                curves["FROZEN"]["valid_auc"][i]),
            "delta_ap_all_minus_frozen": float(curves["ALL"]["valid_ap"][i] -
                                               curves["FROZEN"]["valid_ap"][i]),
            "delta_auc_supported_minus_frozen": float(curves["SUPPORTED"]["valid_auc"][i] -
                                                      curves["FROZEN"]["valid_auc"][i]),
            "delta_auc_supported_minus_all": float(curves["SUPPORTED"]["valid_auc"][i] -
                                                   curves["ALL"]["valid_auc"][i]),
        })

    # ---------------- TAIL dependency (frozen H-ALL checkpoint) -----------
    Xall = load_arm_sparse("ALL")
    n_shared = reports["ALL"]["n_shared"]
    Xsh = Xall[:, :n_shared].tocsr()
    Xex_full = Xall[:, n_shared:].tocsr()
    Xex = Xex_full[valid].tocsr()
    Xsh_v = Xsh[valid].tocsr()
    del Xex_full, Xsh, Xall
    size = K.hiv_size_block(n_atoms, n_bonds, split_code == 0)
    size_v = size[valid]
    model, rep_all = load_all_model()
    z_norm = predict(model, Xsh_v, Xex, size_v, np.arange(vr.size))
    logit = preds["ALL"]["best_valid_logit"]
    replay_max_abs = float(np.abs(z_norm - logit).max())
    assert replay_max_abs < 1e-3, replay_max_abs

    from sklearn.metrics import average_precision_score, roc_auc_score

    def met(z):
        p = K._sigmoid(z)
        return float(roc_auc_score(y[vr], p)), float(average_precision_score(y[vr], p))

    base_auc, base_ap = met(logit)
    abl = {"all_tail_zeroed": None, "by_support_group": []}
    z0 = predict(model, Xsh_v, None, size_v, np.arange(vr.size))
    abl["all_tail_zeroed"] = {
        "logit_rms_change": float(np.sqrt(np.mean((z0 - logit) ** 2))),
        "max_abs_change": float(np.abs(z0 - logit).max()),
        "auc": met(z0)[0], "ap": met(z0)[1],
        "delta_auc": met(z0)[0] - base_auc, "delta_ap": met(z0)[1] - base_ap,
    }
    W = model.extra.weight.detach().numpy().T  # (n_tail, 128)
    group_names = ["1-2_scaffolds", "3-5_scaffolds", "6-15_scaffolds", "16+_scaffolds"]
    for gi, gname in enumerate(group_names):
        cols = np.where(tail_group == gi)[0]
        Xg = Xex[:, cols].tocsr()
        mask = np.ones(Xex.shape[1], np.float32)
        mask[cols] = 0.0
        Xz = (Xex @ sp.diags(mask)).tocsr()
        zg = predict(model, Xsh_v, Xz, size_v, np.arange(vr.size))
        mass = np.asarray(Xg.sum(axis=1)).ravel()
        contrib = np.asarray(Xg @ W[cols], np.float64)
        nz = mass > 0
        abl["by_support_group"].append({
            "group": gname, "n_types": int(cols.size),
            "n_valid_molecules_with_mass": int(nz.sum()),
            "mass_mean": float(mass.mean()), "mass_median_nonzero": float(np.median(mass[nz])) if nz.any() else 0.0,
            "logit_rms_change": float(np.sqrt(np.mean((zg - logit) ** 2))),
            "delta_auc": met(zg)[0] - base_auc, "delta_ap": met(zg)[1] - base_ap,
            "contrib_norm_mean": float(np.linalg.norm(contrib, axis=1).mean()),
            "corr_mass_abs_dlogit": float(np.corrcoef(mass[nz], np.abs(zg - logit)[nz])[0, 1])
            if nz.sum() > 2 else None,
            "corr_mass_contrib_norm": float(np.corrcoef(
                mass[nz], np.linalg.norm(contrib, axis=1)[nz])[0, 1]) if nz.sum() > 2 else None,
        })
    K.write_json(K.ANALYSIS / "hiv_tail_dependency.json", {
        "replay_max_abs_diff_vs_saved_valid_logits": replay_max_abs,
        "checkpoint": reports["ALL"]["checkpoint"],
        "checkpoint_sha256": reports["ALL"]["checkpoint_sha256"],
        "valid_auc": base_auc, "valid_ap": base_ap,
        "ablation": abl,
        "note": ("frozen-model reliance only; not evidence that TAIL structures "
                 "generalise or that any weight is a chemical contribution"),
    })

    # ---------------- molecule groups by label-free TAIL mass -------------
    nz_train = tail_mass_raw[train][tail_mass_raw[train] > 0]
    thr = float(np.median(nz_train))
    g = np.where(tail_mass_raw[valid] == 0, 0,
                 np.where(tail_mass_raw[valid] <= thr, 1, 2))
    zg = {a: preds[a]["best_valid_logit"] for a in ("FROZEN", "ALL")}
    bce = {a: np.logaddexp(0.0, zg[a]) - y[vr] * zg[a] for a in zg}
    mol_rows = []
    for gi, gname in enumerate(("zero", "low", "high")):
        sel = np.where(g == gi)[0]
        if sel.size == 0:
            continue
        rec = {"group": gname, "n": int(sel.size),
               "n_positive": int(y[vr][sel].sum()),
               "n_negative": int(sel.size - y[vr][sel].sum()),
               "n_scaffolds": int(np.unique(scaff[vr][sel]).size),
               "mean_atoms": float(n_atoms[vr][sel].mean()),
               "tail_mass_mean": float(tail_mass_raw[vr][sel].mean()),
               "negative_to_positive_ratio": (float((sel.size - y[vr][sel].sum()) /
                                                    max(y[vr][sel].sum(), 1)))}
        for a in ("FROZEN", "ALL"):
            p = K._sigmoid(zg[a][sel])
            yy = y[vr][sel]
            if np.unique(yy).size > 1:
                rec[f"{a.lower()}_auc"] = float(roc_auc_score(yy, p))
                rec[f"{a.lower()}_ap"] = float(average_precision_score(yy, p))
            else:
                rec[f"{a.lower()}_auc"] = None
                rec[f"{a.lower()}_ap"] = None
            rec[f"{a.lower()}_bce"] = float(bce[a][sel].mean())
        rec["paired_bce_all_minus_frozen"] = float((bce["ALL"][sel] - bce["FROZEN"][sel]).mean())
        rec["bce_improved_fraction"] = float(np.mean(bce["ALL"][sel] < bce["FROZEN"][sel]))
        rec["descriptive_only"] = bool(y[vr][sel].sum() < 20)
        mol_rows.append(rec)
    contrasts["molecule_groups"] = mol_rows
    contrasts["tail_mass_threshold"] = {"train_nonzero_median_raw_count": thr}

    # ---------------- pre-training function preservation (CPU, exact) -----
    m_fr = B.build_model(4406, 0).eval()
    m_al = B.build_model(4406, 50179).eval()
    shared_equal = all(torch.equal(m_fr.state_dict()[k], m_al.state_dict()[k])
                       for k in ("first.weight", "first.bias", "h2.weight", "h2.bias",
                                 "out.weight", "out.bias"))
    extra_zero = bool(torch.all(m_al.extra.weight == 0))
    smp = np.arange(128)
    Xc = load_arm_sparse("ALL")[:, :4406][smp].tocsr()
    sz = size[smp]
    with torch.no_grad():
        zf = m_fr(torch.from_numpy(sz), B.sparse_batch(Xc, np.arange(128), torch.device("cpu")))
        za = m_al(torch.from_numpy(sz), B.sparse_batch(Xc, np.arange(128), torch.device("cpu")),
                  B.sparse_batch(load_arm_sparse("ALL")[:, 4406:][smp].tocsr(),
                                 np.arange(128), torch.device("cpu")))
    pretrain = {"shared_parameters_bit_identical": bool(shared_equal),
                "tail_weights_bit_zero": extra_zero,
                "max_abs_logit_diff_on_128_molecules": float((zf - za).abs().max()),
                "n": int(smp.size),
                "note": ("GPU sparse-CSR reductions are not bit-reproducible across "
                         "separate processes; the authoritative equality check is this "
                         "CPU replay of the identical initialisation")}
    contrasts["pretrain_function_preservation"] = pretrain
    del m_fr, m_al, Xc

    # ---------------- coverage cross-check (remote vs local) --------------
    remote_cov = K.read_json(K.ANALYSIS / "hiv_inventory_coverage.remote.json") \
        if (K.ANALYSIS / "hiv_inventory_coverage.remote.json").is_file() else None
    local_cov = K.read_json(K.ANALYSIS / "hiv_inventory_coverage.json")
    hash_check = None
    if remote_cov is not None:
        hash_check = {
            "labels_sha_match": remote_cov["labels"]["sha256"] == local_cov["labels"]["sha256"],
            "cache_sha_match": all(remote_cov["caches"][k]["sha256"] ==
                                   local_cov["caches"][k]["sha256"] for k in local_cov["caches"]),
            "registry_sha_match": remote_cov["registry"]["sha256"] == local_cov["registry"]["sha256"],
            "local": {k: local_cov["caches"][k]["sha256"][:16] for k in local_cov["caches"]},
            "remote": {k: remote_cov["caches"][k]["sha256"][:16] for k in remote_cov["caches"]},
        }
    contrasts["asset_hash_local_vs_remote"] = hash_check

    K.write_json(K.ANALYSIS / "paired_contrasts.json",
                 {**K.read_json(K.ANALYSIS / "paired_contrasts.json"),
                  **contrasts,
                  "n_boot": K.N_BOOT, "seed": K.SEED})

    # ---------------- resource profile -----------------------------------
    profile = {"hiv": {a: {k: reports[a][k] for k in (
        "columns", "n_params", "first_layer_params", "wall_seconds",
        "train_seconds_total", "eval_seconds_total", "seconds_per_epoch_median",
        "epochs_run", "peak_memory")} | {"nnz_shared": reports[a]["nnz_shared"],
                                         "nnz_extra": reports[a]["nnz_extra"]}
        for a in ARMS},
        "route_a_seconds": K.read_json(K.ANALYSIS / "routeA_decision.json").get(
            "seconds", None),
        "notes": ("measured on res A100-SXM4-40GB, process backend, torch 2.5.1+cu124, "
                  "driver 550.163.01; epoch = 128 train batches of 256 + full Train/Valid "
                  "evaluation"),
        "gpu_hours_total": float(sum(reports[a]["wall_seconds"] for a in ARMS) / 3600.0)}
    K.write_json(K.ANALYSIS / "resource_profile.json", profile)

    # ---------------- branch decisions -----------------------------------
    routeA = K.read_json(K.ANALYSIS / "routeA_decision.json")
    main = {r["arm"]: r for r in main_rows}
    gain_auc = main["ALL"]["valid_auc"] - main["FROZEN"]["valid_auc"]
    gain_ap = main["ALL"]["valid_ap"] - main["FROZEN"]["valid_ap"]
    tail_used = abs(abl["all_tail_zeroed"]["logit_rms_change"]) > 1e-3
    early = reports["FROZEN"]["best_epoch"] <= 2 and reports["ALL"]["best_epoch"] <= 2
    supported_vs = {
        "vs_frozen_auc": main["SUPPORTED"]["valid_auc"] - main["FROZEN"]["valid_auc"],
        "vs_all_auc": main["SUPPORTED"]["valid_auc"] - main["ALL"]["valid_auc"],
    }
    hiv = {
        "gain_auc_all_minus_frozen_best": gain_auc,
        "gain_ap_all_minus_frozen_best": gain_ap,
        "tail_used_by_frozen_model": tail_used,
        "best_epochs": {a: reports[a]["best_epoch"] for a in ARMS},
        "early_selection_sensitive": bool(early),
        "supported_contrast": supported_vs,
        "promising_gate": {"auc_gain_min": 0.005, "ap_not_below": -0.005},
    }
    if (gain_auc >= 0.005 and gain_ap >= -0.005 and tail_used and not early):
        hiv["label"] = "HIV_EXPANDED_LIBRARY_PROMISING"
    elif (supported_vs["vs_frozen_auc"] >= 0.005 and
          supported_vs["vs_all_auc"] >= 0.005 and tail_used):
        hiv["label"] = "SUPPORTED_EXPANSION_SIGNAL"
    else:
        hiv["label"] = "NO_INCREMENTAL_LIBRARY_SIGNAL"
    hiv["caveats"] = [
        "single seed; best-epoch selection at epoch 1-2 makes the checkpoint contrast transient",
        "valid AUC/AP used only for checkpoint selection; Test untouched",
        "H-FROZEN/H-ALL/H-SUPPORTED differ in columns, parameters and support distribution, "
        "so the arms do not isolate the causal effect of low-support types",
    ]
    combined = {
        "round_id": K.ROUND_ID,
        "route_A": {"label": routeA.get("label"), "summary": {
            k: routeA.get(k) for k in ("base_check", "base_valid", "tail_check",
                                       "tail_valid", "core_check", "core_valid",
                                       "tail_gain_vs_base_check",
                                       "joint_gain_vs_base_check")}},
        "route_B": hiv,
        "overall": ("NO_INCREMENTAL_LIBRARY_SIGNAL"
                    if routeA.get("label") != "MATCHED_TAIL_GAIN"
                    and hiv["label"] == "NO_INCREMENTAL_LIBRARY_SIGNAL"
                    else ("UNRESOLVED" if "UNRESOLVED" in
                          (routeA.get("label"), hiv["label"]) else
                          "SEE_ROUTE_LABELS")),
        "what_this_does_not_say": [
            "no result shows that structural identity is useless in chemistry",
            "a negative valid AUC at a transient checkpoint is not evidence against all "
            "structure-count models",
            "budget was sufficient for every core contrast; no arm was truncated",
        ],
    }
    K.write_json(K.ANALYSIS / "branch_decisions.json", combined)
    print(f"[analysis] routeA={combined['route_A']['label']} routeB={hiv['label']} "
          f"gain_auc={gain_auc:+.4f} gain_ap={gain_ap:+.4f} "
          f"tail_used={tail_used} {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

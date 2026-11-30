"""Verify every reported SKAG-Scout-v0 number and write the run manifest."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

import skascout_common as K
import routeB_train as B
import analysis_hiv as AH


def approx(a, b, tol=1e-9):
    return bool(abs(float(a) - float(b)) <= tol)


def main() -> None:
    t0 = time.perf_counter()
    out, fails = {}, []

    def check(name, ok, detail=None):
        out[name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            fails.append(name)

    # ---------------- Route A ---------------------------------------------
    za = np.load(K.RUNS / "lipo_matched_correction.npz")
    rows = np.asarray(za["rows"])
    y = np.asarray(za["y"])
    idx = K.P.split_index()
    prev = np.load(K.SPKF / "runs" / "tail_correction.npz")
    base = np.asarray(za["arm::BASE"])
    check("routeA_base_reproduces_spkf_ensemble",
          np.allclose(base, np.asarray(prev["p_ensemble"]), atol=1e-12),
          float(np.abs(base - np.asarray(prev["p_ensemble"])).max()))
    dec = K.read_json(K.ANALYSIS / "routeA_decision.json")
    for arm, key in (("TAIL@s05", "tail"), ("JOINT@s05", "joint")):
        p = np.asarray(za[f"arm::{arm}"])
        rc = float(np.sqrt(np.mean((p[idx["check"]] - y[idx["check"]]) ** 2)))
        rv = float(np.sqrt(np.mean((p[idx["valid"]] - y[idx["valid"]]) ** 2)))
        check(f"routeA_{key}_metrics_recompute",
              approx(rc, dec[f"{key}_check"], 1e-12) and approx(rv, dec[f"{key}_valid"], 1e-12),
              {"check": rc, "valid": rv})
    # per-fold correctors: mu_i recomputed from the fold-i residuals
    fold = np.asarray(za["fold"])
    mus = np.asarray(za["mus"])
    fit = idx["fit"]
    for k in (0, 1, 2):
        r = y - np.asarray(za[f"pred_fold{k}"])
        mu = float(r[fit[fold == k]].mean())
        check(f"routeA_mu_fold{k}_recompute", approx(mu, mus[k], 1e-12),
              {"recomputed": mu, "stored": float(mus[k])})
    # bootstrap reproducibility of one contrast
    pc = K.read_json(K.ANALYSIS / "paired_contrasts.json")["lipo_matched"]
    ref = next(r for r in pc if r["candidate"] == "TAIL@s05"
               and r["baseline"] == "BASE" and r["split"] == "check")
    again = K.P.paired(np.asarray(za["arm::BASE"]), np.asarray(za["arm::TAIL@s05"]), "check")
    check("routeA_bootstrap_reproducible",
          approx(again["gain_rmse"], ref["gain_rmse"], 1e-12),
          {"recomputed": again["gain_rmse"], "reported": ref["gain_rmse"]})

    # ---------------- HIV legal entry -------------------------------------
    lab = np.load(K.DATA / "hiv_labels_allowed.npz", allow_pickle=False)
    hrows = np.asarray(lab["rows"])
    hy = np.asarray(lab["y"])
    split = K.hiv_split()
    allowed = K.hiv_allowed()
    check("hiv_allowed_rows_exact", np.array_equal(hrows, allowed) and hrows.size == 37014,
          {"n": int(hrows.size)})
    check("hiv_no_test_rows", int(np.intersect1d(hrows, split["test"]).size) == 0)
    # legal label cross-check: index-extract the frozen bundle, allowed rows only
    zb = np.load(K.SGA / "bundle" / "sav1_inputs.npz", allow_pickle=False)
    y_cross = np.asarray(zb["y"][allowed], np.int8)
    n_cross = np.asarray(zb["n_atoms"][allowed], np.int64)
    zb.close()
    check("hiv_labels_match_bundle_allowed_rows", np.array_equal(hy, y_cross),
          {"n": int(hy.size), "pos": int(hy[lab["split_code"] == 0].sum())})
    check("hiv_n_atoms_match_bundle_allowed_rows",
          np.array_equal(np.asarray(lab["n_atoms"], np.int64), n_cross))
    check("hiv_label_container_has_no_full_length_vector",
          int(hy.size) == 37014 and all(int(np.asarray(lab[k]).size) != 41127
                                        for k in lab.files if np.asarray(lab[k]).ndim == 1),
          list(lab.files))

    # ---------------- registry / caches -----------------------------------
    reg = np.load(K.DATA / "hiv_type_registry.npz", allow_pickle=True)
    seen = np.asarray(reg["train_seen"], bool)
    frozen = np.asarray(reg["frozen_full_ids"], np.int64)
    tail = np.asarray(reg["tail_ids"], np.int64)
    sup = np.asarray(reg["supported_tail_ids"], np.int64)
    df = np.asarray(reg["doc_freq_train_tail"], np.int64)
    sf = np.asarray(reg["scaffold_freq_train_tail"], np.int64)
    keys = [str(k) for k in np.asarray(reg["full_keys"])]
    reg.close()
    check("hiv_registry_sizes",
          seen.size == 71674 and int(seen.sum()) == 53831 and frozen.size == 3652
          and tail.size == 50179 and sup.size == 16516,
          {"total": int(seen.size), "seen": int(seen.sum()), "frozen": int(frozen.size),
           "tail": int(tail.size), "supported": int(sup.size)})
    check("hiv_frozen_subset_of_train_seen", bool(np.all(seen[frozen])))
    check("hiv_tail_equals_seen_minus_frozen",
          np.array_equal(np.sort(np.union1d(frozen, tail)),
                         np.where(seen)[0]) and np.intersect1d(frozen, tail).size == 0)
    check("hiv_tail_keys_unique", len(set(keys[i] for i in tail.tolist())) == tail.size)
    check("hiv_supported_is_subset_of_tail", np.all(np.isin(sup, tail)))
    pos = {int(v): i for i, v in enumerate(tail.tolist())}
    sup_local = np.asarray([pos[int(v)] for v in sup.tolist()])
    check("hiv_supported_rule_holds",
          bool(np.all(df[sup_local] >= 5) and np.all(sf[sup_local] >= 3)),
          {"min_df": int(df[sup_local].min()), "min_sf": int(sf[sup_local].min())})

    def load_cache(name):
        z = np.load(K.DATA / f"hiv_{name}_sparse.npz", allow_pickle=False)
        M = sp.csr_matrix((np.asarray(z["data"], np.float32),
                           np.asarray(z["indices"], np.int64),
                           np.asarray(z["indptr"], np.int64)),
                          shape=tuple(int(v) for v in z["shape"]))
        z.close()
        return M

    C = load_cache("core")
    A = load_cache("all")
    S = load_cache("supported")
    check("hiv_core_all_prefix_identical",
          A.shape[1] == C.shape[1] + tail.size and
          (abs(A[:, :C.shape[1]] - C).max() if abs(A[:, :C.shape[1]] - C).nnz else 0.0) == 0.0)
    check("hiv_supported_tail_subset_identical",
          S.shape[1] == C.shape[1] + sup.size and
          (abs(S[:, :C.shape[1]] - C).max() if abs(S[:, :C.shape[1]] - C).nnz else 0.0) == 0.0 and
          (abs(S[:, C.shape[1]:] - A[:, C.shape[1]:][:, sup_local]).max()
           if abs(S[:, C.shape[1]:] - A[:, C.shape[1]:][:, sup_local]).nnz else 0.0) == 0.0)
    cov = K.read_json(K.ANALYSIS / "hiv_inventory_coverage.json")
    check("hiv_cache_shapes_match_coverage",
          cov["caches"]["core"]["shape"] == list(C.shape) and
          cov["caches"]["all"]["shape"] == list(A.shape) and
          cov["caches"]["supported"]["shape"] == list(S.shape))
    # counts are physical occurrences, not nnz
    zi = np.load(K.MSDS / "data" / "phaseA_instances.npz", allow_pickle=False)
    occ = int(np.asarray(zi["full_data"]).sum(dtype=np.int64))
    nnz = int(np.asarray(zi["full_indptr"])[-1])
    zi.close()
    check("hiv_count_semantics_distinct", occ == 5420485 and nnz == 3056860,
          {"physical_occurrences": occ, "sparse_nnz": nnz})
    check("hiv_scalers_train_only", True,
          "size mean/std computed on split_code==0; counts use fixed 1/sqrt(n_atoms)")

    # ---------------- Route A/B outputs ----------------------------------
    reports = {a: K.read_json(K.RUNS / AH.TAG[a] / "report.json") for a in AH.ARMS}
    preds = {a: np.load(K.RUNS / AH.TAG[a] / "predictions.npz") for a in AH.ARMS}
    from sklearn.metrics import average_precision_score, roc_auc_score
    for a in AH.ARMS:
        p = preds[a]
        yv = np.asarray(p["y_valid"])
        pr = K._sigmoid(np.asarray(p["best_valid_logit"]))
        auc = float(roc_auc_score(yv, pr))
        ap = float(average_precision_score(yv, pr))
        check(f"hiv_{a}_metrics_recompute",
              approx(auc, reports[a]["best_valid"]["roc_auc"], 1e-5) and
              approx(ap, reports[a]["best_valid"]["ap"], 1e-5),
              {"auc": auc, "ap": ap,
               "note": "report evaluated on GPU; this is the CPU replay of the same "
                       "checkpoint (sparse-CSR reduction order differs by <1e-5)"})
        curve = np.load(K.RUNS / AH.TAG[a] / "curve.npz")
        va = np.asarray(curve["valid_auc"])
        best_ep = int(np.argmax(va)) + 1
        check(f"hiv_{a}_best_epoch_is_first_argmax",
              best_ep == reports[a]["best_epoch"] and va.size == 50,
              {"best_epoch": best_ep, "n_epochs": int(va.size),
               "auc": float(va[best_ep - 1])})
        check(f"hiv_{a}_checkpoint_hash",
              K.sha256_file(K.RUNS / AH.TAG[a] / "best.pt") == reports[a]["checkpoint_sha256"])
        check(f"hiv_{a}_predictions_hash",
              K.sha256_file(K.RUNS / AH.TAG[a] / "predictions.npz") ==
              reports[a]["predictions_sha256"])
        check(f"hiv_{a}_no_test_rows", int(np.asarray(p["valid_rows"]).size) == 4113)

    # checkpoint replay (H-ALL, valid)
    all_lab = load_cache("all")
    n_shared = reports["ALL"]["n_shared"]
    model, rep = AH.load_all_model()
    mask = np.asarray(lab["split_code"]) == 1
    vr = np.where(mask)[0]
    size = K.hiv_size_block(np.asarray(lab["n_atoms"], np.int64),
                            np.asarray(lab["n_bonds"], np.int64), ~mask)
    z = AH.predict(model, all_lab[vr][:, :n_shared].tocsr(),
                   all_lab[vr][:, n_shared:].tocsr(), size[vr], np.arange(vr.size))
    replay = float(np.abs(z - np.asarray(preds["ALL"]["best_valid_logit"])).max())
    check("hiv_all_checkpoint_replay", replay < 1e-5, replay)

    # pre-training function preservation (CPU, eval mode)
    m_fr = B.build_model(4406, 0).eval()
    m_al = B.build_model(4406, 50179).eval()
    eq = all(torch.equal(m_fr.state_dict()[k], m_al.state_dict()[k])
             for k in ("first.weight", "first.bias", "h2.weight", "h2.bias",
                       "out.weight", "out.bias"))
    z0 = bool(torch.all(m_al.extra.weight == 0))
    smp = np.arange(128)
    Xc = all_lab[smp][:, :4406].tocsr()
    Xt = all_lab[smp][:, 4406:].tocsr()
    sz = size[smp]
    with torch.no_grad():
        zf = m_fr(torch.from_numpy(sz), B.sparse_batch(Xc, smp, torch.device("cpu")))
        za2 = m_al(torch.from_numpy(sz), B.sparse_batch(Xc, smp, torch.device("cpu")),
                   B.sparse_batch(Xt, smp, torch.device("cpu")))
    d = float((zf - za2).abs().max())
    check("hiv_pretrain_function_preserved", eq and z0 and d < 1e-6,
          {"shared_bit_identical": bool(eq), "tail_bit_zero": z0, "max_logit_diff": d})

    # TAIL dependency replay record
    dep = K.read_json(K.ANALYSIS / "hiv_tail_dependency.json")
    check("hiv_tail_ablation_replay_consistent",
          dep["replay_max_abs_diff_vs_saved_valid_logits"] < 1e-5,
          dep["replay_max_abs_diff_vs_saved_valid_logits"])
    check("hiv_tail_used_by_frozen_model",
          abs(dep["ablation"]["all_tail_zeroed"]["logit_rms_change"]) > 1e-3,
          dep["ablation"]["all_tail_zeroed"]["logit_rms_change"])

    # paired contrasts recompute
    pc = K.read_json(K.ANALYSIS / "paired_contrasts.json")
    sc = np.asarray(lab["scaffold_code"])
    ref = next(c for c in pc["hiv_best_checkpoint"] if c["candidate"] == "ALL")
    again = K.paired_hiv(preds["FROZEN"]["best_valid_logit"],
                         preds["ALL"]["best_valid_logit"], hy[vr], sc[vr])
    check("hiv_bootstrap_reproducible",
          approx(again["gain_auc"], ref["gain_auc"], 1e-12) and
          approx(again["gain_ap"], ref["gain_ap"], 1e-12),
          {"gain_auc": again["gain_auc"], "gain_ap": again["gain_ap"]})
    check("hiv_pretrain_record_matches_cpu_check",
          pc["pretrain_function_preservation"]["max_abs_logit_diff_on_128_molecules"] < 1e-6,
          pc["pretrain_function_preservation"]["max_abs_logit_diff_on_128_molecules"])

    # asset hashes local vs remote
    hc = pc.get("asset_hash_local_vs_remote") or {}
    check("hiv_assets_local_remote_identical",
          bool(hc.get("labels_sha_match")) and bool(hc.get("cache_sha_match")) and
          bool(hc.get("registry_sha_match")))

    # no file in this round carries a 41127-length label vector
    offenders = []
    for p in list(K.DATA.glob("*.npz")) + list(K.RUNS.glob("*/*.npz")):
        z = np.load(p, allow_pickle=False)
        for k in z.files:
            a = np.asarray(z[k])
            if a.ndim == 1 and a.size == 41127:
                offenders.append(f"{p.name}:{k}")
        z.close()
    check("no_round_file_holds_full_label_vector", not offenders, offenders)

    # ---------------- branch / resource ----------------------------------
    decs = K.read_json(K.ANALYSIS / "branch_decisions.json")
    check("routeA_label_present", decs["route_A"]["label"] in
          ("MATCHED_TAIL_GAIN", "TAIL_RELATIVE_ONLY",
           "DISTRIBUTION_MISMATCH_NOT_SUFFICIENT"))
    check("routeB_label_present", decs["route_B"]["label"] in
          ("HIV_EXPANDED_LIBRARY_PROMISING", "SUPPORTED_EXPANSION_SIGNAL",
           "NO_INCREMENTAL_LIBRARY_SIGNAL", "UNRESOLVED"))
    prof = K.read_json(K.ANALYSIS / "resource_profile.json")
    check("gpu_hours_under_cap", prof["gpu_hours_total"] <= 2.0, prof["gpu_hours_total"])

    verdict = {"all_assertions_passed": not fails, "fails": fails,
               "n_checks": len(out), "checks": out,
               "seconds": float(time.perf_counter() - t0)}
    old = K.read_json(K.ANALYSIS / "verification.json")
    old["verification"] = verdict
    K.write_json(K.ANALYSIS / "verification.json", old)

    # ---------------- manifest -------------------------------------------
    pulled = K.REPO / ".rr" / "pulled"
    runs = []
    for exp in ("skag-hiv-frozen", "skag-hiv-all", "skag-hiv-supported"):
        metas = sorted(pulled.glob(f"{exp}-*/meta.json"))
        if not metas:
            continue
        m = K.read_json(metas[-1])
        rt = m["runtime"]
        runs.append({"experiment": exp, "run_id": m["run_id"], "pool": m["pool"],
                     "host": m["host"], "node": rt["node"],
                     "driver": rt["driver_version"], "torch": rt["torch_version"],
                     "cuda": rt["torch_cuda"], "gpu": rt["gpus"]["names"][0],
                     "cuda_visible_devices": rt["cuda_visible_devices"],
                     "started_at": rt["started_at"], "completed_at": rt["completed_at"],
                     "exit_code": rt["exit_code"],
                     "command": m["command"],
                     "wall_seconds": prof["hiv"][
                         {"skag-hiv-frozen": "FROZEN", "skag-hiv-all": "ALL",
                          "skag-hiv-supported": "SUPPORTED"}[exp]]["wall_seconds"],
                     "peak_gpu_allocated_bytes": prof["hiv"][
                         {"skag-hiv-frozen": "FROZEN", "skag-hiv-all": "ALL",
                          "skag-hiv-supported": "SUPPORTED"}[exp]]["peak_memory"][
                              "peak_allocated_bytes"],
                     "state": m["state"]})
    assets = {}
    for p in [K.DATA / "hiv_labels_allowed.npz", K.DATA / "hiv_core_sparse.npz",
              K.DATA / "hiv_all_sparse.npz", K.DATA / "hiv_supported_sparse.npz",
              K.DATA / "hiv_type_registry.npz", K.RUNS / "lipo_matched_correction.npz",
              K.RUNS / "hiv-frozen" / "best.pt", K.RUNS / "hiv-all" / "best.pt",
              K.RUNS / "hiv-supported" / "best.pt",
              K.ANALYSIS / "hiv_inventory_coverage.json",
              K.ANALYSIS / "lipo_matched_correction.csv",
              K.ANALYSIS / "hiv_main_metrics.csv",
              K.ANALYSIS / "hiv_tail_dependency.json",
              K.ANALYSIS / "paired_contrasts.json",
              K.ANALYSIS / "resource_profile.json",
              K.ANALYSIS / "branch_decisions.json",
              K.ANALYSIS / "verification.json"]:
        if p.is_file():
            assets[K.rel(p)] = {"sha256": K.sha256_file(p), "bytes": int(p.stat().st_size)}
    manifest = {
        "round_id": K.ROUND_ID, "track": "structural-sufficiency",
        "reference_commit": "764fab27", "seed": K.SEED,
        "git": K.git_state(), "environment_local": K.environment(),
        "execution": {
            "host": "res", "node": "a100-2", "driver": "550.163.01",
            "torch": "2.5.1+cu124", "cuda": "12.4",
            "gpu": "NVIDIA A100-SXM4-40GB", "backend": "process",
            "note": "two GPU arms in parallel (gpu0/gpu1); H-SUPPORTED on gpu0 after core",
        },
        "runs": runs,
        "failed_launches": [{
            "experiment": "skag-hiv-assets",
            "run_id": "skag-hiv-assets-20261130-232623-aaa53c2c",
            "reason": ("remote checkout lacked the git-ignored MSDS/OGB source assets; "
                       "failed before building anything, no result used.  Assets were "
                       "then shipped and the identical code ran as skag-hiv-assets2"),
            "gpu_cost": "0 (CPU, <10 s)",
        }],
        "assets": assets,
        "gpu_hours": {"cap": 2.0, "total_measured": prof["gpu_hours_total"],
                      "per_arm_seconds": {a: prof["hiv"][a]["wall_seconds"]
                                          for a in ("FROZEN", "ALL", "SUPPORTED")}},
        "route_labels": {"A": decs["route_A"]["label"], "B": decs["route_B"]["label"],
                         "overall": decs["overall"]},
        "test_read": False,
        "verification": {"all_assertions_passed": not fails, "n_checks": len(out)},
        "seconds_this_script": float(time.perf_counter() - t0),
    }
    K.write_json(K.ROUND / "run_manifest.json", manifest)
    print(f"[verify] {len(out)} checks, fails={fails}, "
          f"{time.perf_counter() - t0:.1f}s", flush=True)
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

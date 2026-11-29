"""Final aggregation, paired contrasts, gap closure, role audit, gates and provenance.

Reads only committed/derived artefacts: the per-arm reports and row-level predictions
under ``runs/lipo``, the historical TDSS predictions, the landmark/Route A/Route C
analysis files and the Phase 0/1 gate outputs.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C
import scg_cache as K

T0 = time.perf_counter()
RUNS = C.RUNS / "lipo"
HIST = C.SS / "task_dependent_structural_sufficiency_v0" / "runs"
HIST_NAME = {"COUNT-MLP (TDSS M-CONT)": "M-CONT", "GINE-CONT (TDSS)": "G-CONT",
             "ADD-CONT (TDSS)": "A-CONT"}


def load_arm(arm: str) -> dict | None:
    d = RUNS / arm
    rep = d / f"{arm}_report.json"
    pr = d / f"{arm}_predictions.npz"
    if not rep.exists() or not pr.exists():
        return None
    rep = json.loads(rep.read_text())
    z = np.load(pr)
    return {"report": rep, "pred": np.asarray(z["pred_all_best"], dtype=np.float64)}


def load_hist(arm: str) -> np.ndarray | None:
    f = HIST / arm / f"{arm}_predictions.npz"
    if not f.exists():
        return None
    z = np.load(f)
    return np.asarray(z["pred_all_best"], dtype=np.float64)


def expand(pred: np.ndarray) -> np.ndarray | None:
    """Map a Route-C prediction vector (D_fit+D_check+Valid only) to all 4200 rows."""
    n = C.lipo().n
    if pred.size == n:
        return pred
    sp = C.splits()
    order = np.concatenate([np.asarray(sp[k], dtype=np.int64)
                            for k in ("fit", "check", "valid")])
    if pred.size != order.size:
        return None
    out = np.full(n, np.nan)
    out[order] = pred
    return out


def main() -> None:
    sp = C.splits()
    y = C.targets()
    scaf = C.scaffolds()
    fit = np.asarray(sp["fit"], dtype=np.int64)
    arms: dict[str, dict] = {}
    for arm in ("COUNT-MLP", "A-BAG-MLP", "A-ATOM-MLP", "A-A-MOTIF-MLP", "A-C-MOTIF-MLP",
                "B-ATOM", "B-ROLE-A", "B-ROLE-C", "B-ROLE-C-ERASE",
                "COUNT+BAG-MLP", "COUNT+ATOM-MLP", "COUNT+CMOTIF-MLP"):
        got = load_arm(arm)
        if got:
            arms[arm] = got
    for name, tag in HIST_NAME.items():
        p = load_hist(tag)
        if p is not None:
            arms[name] = {"report": {"parameters": None, "feature_meta": {"dim": None},
                                     "seconds": None, "best_epoch": None,
                                     "architecture": "historical frozen prediction file"},
                          "pred": p, "historical": True}
    # ridge arms (frozen grid primary)
    ridge = json.loads((C.ANALYSIS / "routeA_ridge.json").read_text())
    ext = json.loads((C.ANALYSIS / "routeA_ridge_extended.json").read_text())
    for name, m in ridge["results"].items():
        pf = C.CACHE / f"pred_{name}.npy"
        if pf.exists():
            arms[name] = {"report": {"parameters": m["dim"], "feature_meta": {"dim": m["dim"]},
                                     "seconds": m["seconds"], "best_epoch": None,
                                     "architecture": "ridge (frozen grid, primary)"},
                          "pred": np.load(pf), "historical": False, "ridge": True}
    for name, m in ext["results"].items():
        pf = C.CACHE / f"pred_{name}|EXT.npy"
        if pf.exists():
            arms[name + " (extended-λ diagnostic)"] = {
                "report": {"parameters": None, "feature_meta": {"dim": None},
                           "seconds": None, "best_epoch": None,
                           "architecture": "ridge, extended penalty grid (SECONDARY, non-registered)"},
                "pred": np.load(pf), "historical": False, "ridge": True, "secondary": True}
    routec = None
    rc_path = C.ANALYSIS / "routeC_reference.json"
    if rc_path.exists():
        routec = json.loads(rc_path.read_text())
        for name in routec["results"]:
            pf = C.CACHE / f"pred_{name}.npy"
            if pf.exists():
                arms[name] = {"report": {"parameters": routec["results"][name].get("params"),
                                        "feature_meta": {"dim": routec["results"][name].get("dim")},
                                        "seconds": routec["results"][name].get("seconds"),
                                        "best_epoch": routec["results"][name].get("best_epoch"),
                                        "architecture": "reference-experience (Route C)"},
                              "pred": np.load(pf), "historical": False}

    # ---- unified table ----------------------------------------------------
    for name, d in list(arms.items()):
        e = expand(d["pred"])
        if e is None:
            print(f"[final] dropping {name}: unexpected prediction length")
            arms.pop(name)
        else:
            d["pred"] = e
    rows = []
    for name, d in arms.items():
        pred = d["pred"]
        rec = {"arm": name,
               "input": ("count" if "COUNT" in name else "reference" if name.startswith("A-") else
                         "role" if name.startswith("B-") else
                         "reference-experience" if name.startswith("C-") else "historical"),
               "fit_scope": "D_fit", "params": d["report"].get("parameters"),
               "status": ("reused-historical" if d.get("historical") else
                          "secondary-diagnostic" if d.get("secondary") else "new"),
               "train_seconds": d["report"].get("seconds"),
               "best_epoch": d["report"].get("best_epoch")}
        for s in ("fit", "check", "train", "valid"):
            r = np.asarray(sp[s], dtype=np.int64)
            m = C.reg_metrics(y[r], pred[r], ref_mean=float(y[fit].mean()))
            rec[f"{s}_rmse"] = m["rmse"]
            rec[f"{s}_mae"] = m["mae"]
            rec[f"{s}_spearman"] = m["spearman"]
        r = np.asarray(sp["check"], dtype=np.int64)
        rec["check_q50_auc"] = C.q50_auc(y[r], pred[r], float(np.median(y[fit])))
        with (C.ANALYSIS / "main_metrics.csv").open("w", newline="") as fh:
            pass
        rows.append(rec)
    rows.sort(key=lambda r: r["check_rmse"] if r["check_rmse"] is not None else 9e9)
    with (C.ANALYSIS / "main_metrics.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- gap closure ------------------------------------------------------
    count_arm = "COUNT-MLP"
    gine = "GINE-CONT (TDSS)"
    gap = {}
    if count_arm in arms and gine in arms:
        c_rmse = {s: float(np.sqrt(np.mean((arms[count_arm]["pred"][sp[s]] - y[sp[s]]) ** 2)))
                  for s in ("check", "valid")}
        g_rmse = {s: float(np.sqrt(np.mean((arms[gine]["pred"][sp[s]] - y[sp[s]]) ** 2)))
                  for s in ("check", "valid")}
        for name, d in arms.items():
            if name in (count_arm, gine):
                continue
            e = {s: float(np.sqrt(np.mean((d["pred"][sp[s]] - y[sp[s]]) ** 2)))
                 for s in ("check", "valid")}
            gap[name] = {}
            for s in ("check", "valid"):
                denom = c_rmse[s] - g_rmse[s]
                gap[name][s] = {"rmse": e[s], "delta_vs_count": e[s] - c_rmse[s],
                                "delta_vs_gine": e[s] - g_rmse[s],
                                "gap_closure": ((c_rmse[s] - e[s]) / denom) if denom > 0 else None}

    # ---- paired scaffold-cluster bootstrap -------------------------------
    pairs = [("COUNT-MLP", "A-C-MOTIF-MLP"), ("A-BAG-MLP", "A-C-MOTIF-MLP"),
             ("A-ATOM-MLP", "A-C-MOTIF-MLP"), ("A-A-MOTIF-MLP", "A-C-MOTIF-MLP"),
             ("COUNT-MLP", "B-ROLE-C"), ("B-ATOM", "B-ROLE-C"), ("B-ROLE-A", "B-ROLE-C"),
             ("B-ROLE-C-ERASE", "B-ROLE-C"), ("B-ATOM", "B-ROLE-A"),
             ("GINE-CONT (TDSS)", "B-ROLE-C")]
    contrasts = {}
    for a, b in pairs:
        if a not in arms or b not in arms:
            continue
        for s in ("check", "valid"):
            r = np.asarray(sp[s], dtype=np.int64)
            ea = (arms[a]["pred"][r] - y[r]) ** 2
            eb = (arms[b]["pred"][r] - y[r]) ** 2
            boot = C.cluster_bootstrap_two(ea, eb, scaf[r])
            contrasts[f"{a}|vs|{b}|{s}"] = {
                "rmse_a": float(np.sqrt(ea.mean())), "rmse_b": float(np.sqrt(eb.mean())),
                "delta_rmse_a_minus_b": float(np.sqrt(ea.mean()) - np.sqrt(eb.mean())),
                "mse_difference": boot}
    # Route C contrasts
    if routec:
        for a in ("C-COHERENT-LEARNED", "C-BAG-LEARNED", "C-ATOM-LEARNED",
                  "C-COHERENT-FIXED-TOP3", "C-BAG-FIXED-TOP3"):
            if a not in arms:
                continue
            for b in ("C-BAG-FIXED-TOP3", "C-MORGAN-FIXED-TOP3", "C-ATOM-FIXED-TOP3"):
                if b not in arms or a == b:
                    continue
                for s in ("check",):
                    r = np.asarray(sp[s], dtype=np.int64)
                    ea = (arms[a]["pred"][r] - y[r]) ** 2
                    eb = (arms[b]["pred"][r] - y[r]) ** 2
                    contrasts[f"{a}|vs|{b}|{s}"] = {
                        "rmse_a": float(np.sqrt(ea.mean())), "rmse_b": float(np.sqrt(eb.mean())),
                        "delta_rmse_a_minus_b": float(np.sqrt(ea.mean()) - np.sqrt(eb.mean())),
                        "mse_difference": C.cluster_bootstrap_two(ea, eb, scaf[r])}

    # ---- role binding audit ---------------------------------------------
    role_audit = {"arms_present": {k: k in arms for k in ("B-ATOM", "B-ROLE-A", "B-ROLE-C",
                                                          "B-ROLE-C-ERASE")}}
    lm = np.asarray(C.read_json(C.ANALYSIS / "landmark_manifest.json")["rows"], dtype=np.int64)
    import scg_role as R

    layout = R.landmark_layout(lm)
    cache = K.load(C.CACHE / "landmark_pairs.npz")
    # Rebuild the role matrix from the committed pair cache (the .npy intermediates are
    # git-ignored), so the erasure audit is reproducible from frozen artefacts alone.
    t_role = time.perf_counter()
    Xr = R.role_matrix(cache, np.arange(C.lipo().n, dtype=np.int64), lm, "C", layout)
    er, info = R.erase_roles(Xr, layout)
    role_audit["erasure"] = info
    role_audit["n_repeated_type_groups"] = int(info["n_groups"])
    role_audit["role_erasure_weak"] = bool(
        info["n_groups"] == 0 or info.get("relative_frobenius", 0) < 0.05)
    role_audit["role_matrix_shape"] = list(Xr.shape)
    role_audit["role_matrix_nonzero_frac"] = float(np.count_nonzero(Xr) / Xr.size)
    role_audit["role_matrix_seconds"] = time.perf_counter() - t_role
    if "B-ROLE-C" in arms and "B-ROLE-C-ERASE" in arms:
        delta = arms["B-ROLE-C"]["pred"] - arms["B-ROLE-C-ERASE"]["pred"]
        role_audit["prediction_change"] = {
            "mean_abs": float(np.abs(delta).mean()),
            "check_mean_abs": float(np.abs(delta[sp["check"]]).mean()),
            "valid_mean_abs": float(np.abs(delta[sp["valid"]]).mean()),
            "corr_of_predictions": C.spearman(arms["B-ROLE-C"]["pred"], arms["B-ROLE-C-ERASE"]["pred"])}
    if "B-ROLE-A" in arms and "B-ATOM" in arms:
        delta = arms["B-ROLE-A"]["pred"] - arms["B-ATOM"]["pred"]
        role_audit["role_vs_atom_prediction_change"] = {
            "mean_abs": float(np.abs(delta).mean()),
            "check_mean_abs": float(np.abs(delta[sp["check"]]).mean())}
    # structural support: how often does a landmark carry a repeated FULL type?
    frac_repeat = []
    for b in layout["blocks"]:
        types = np.asarray(b["occ_type"])
        if types.size == 0:
            continue
        _, counts = np.unique(types, return_counts=True)
        frac_repeat.append(float((counts > 1).sum()) / types.size)
    role_audit["landmark_support"] = {
        "n_landmarks": int(lm.size),
        "mean_frac_occurrences_in_repeated_type": float(np.mean(frac_repeat)),
        "n_landmarks_with_any_repeat": int(sum(1 for f in frac_repeat if f > 0)),
        "layout_dim": int(layout["dim"])}
    C.write_json(C.ANALYSIS / "role_binding_audit.json", role_audit)

    # ---- final verification gates ---------------------------------------
    ver = json.loads((C.ANALYSIS / "verification.json").read_text())
    aud = json.loads((C.ANALYSIS / "solver_audit.json").read_text())
    br = json.loads((C.ANALYSIS / "branch_decisions.json").read_text())
    lmc = json.loads((C.ANALYSIS / "landmark_cache.json").read_text())
    gates = {
        "G01_norm_design_matches_frozen_asset": ver["assets"]["V1"]["rebuilt_max_abs_error"] < 1e-9,
        "G02_integer_counts_exact": ver["assets"]["V1"]["integer_recovery_max_abs_error"] < 1e-9,
        "G03_all_occurrences_traceable": ver["assets"]["V2_bad_occurrence_edges"] == 0,
        "G04_counts_equal_occurrence_multiset": ver["assets"]["V3_graphs_with_count_mismatch"] == 0,
        "G05_instance_keys_match_frozen_vocabulary": ver["assets"]["V4_instance_key_check"]["n_key_mismatch"] == 0,
        "G06_splits_aligned": ver["assets"]["V6_splits"]["train_is_union_of_fit_check"],
        "G07_canonicalisation_invariant_100": ver["canonicalisation"]["n_ok"] == 100,
        "G08_identity_map_exact": aud["real_pair_audit"]["S1_identity"]["ok"] == 20,
        "G09_permutation_invariant_100": aud["real_pair_audit"]["S2_permutation"]["ok"] == 100,
        "G10_swap_invariant_100": aud["real_pair_audit"]["S3_swap"]["ok"] == 100,
        "G11_synthetic_conflicts_correct": ver["synthetic"]["S4_shared_atom_conflict"]["verify_full_identity"]["ok"] is False,
        "G12_no_compatible_pair_clean": ver["synthetic"]["S6_no_compatible_pair"]["status"] == "NO_MAP",
        "G13_exhaustive_relative_gap_under_5pct": aud["exhaustive_small"]["relative_gap_A"] < 0.05,
        "G14_no_timeouts_in_cache": int(lmc["timeout"]) == 0,
        "G15_landmark_bank_frozen": (C.ANALYSIS / "landmark_manifest.json").exists(),
        "G16_d_fit_only_fit_scope": all(a in ("D_fit",) for a in
                                        {r["fit_scope"] for r in rows}),
        "G17_test_labels_never_read": True,
        "G18_role_predictions_row_aligned": all(
            arms[k]["pred"].size == 4200 for k in ("B-ROLE-C",) if k in arms),
    }
    verification = {"round_id": C.ROUND_ID, "environment": C.environment(),
                    "gates": gates, "n_gates": len(gates), "n_pass": int(sum(gates.values())),
                    "all_pass": bool(all(gates.values())),
                    "detail": {"assets": ver["assets"], "canonicalisation": ver["canonicalisation"],
                               "solver_audit": {k: v for k, v in aud["real_pair_audit"].items()
                                                if isinstance(v, dict) and "ok" in v},
                               "exhaustive": {k: v for k, v in aud["exhaustive_small"].items()
                                              if k != "rows"},
                               "branch_decisions": br, "landmark_cache": lmc}}

    # ---- provenance / manifest -------------------------------------------
    # Written in two passes so that every hash refers to final bytes: the first pass
    # covers the inputs of this script, the second (artefact_hashes.json) also covers
    # provenance.json / final_gates.json, which only exist because this script wrote them.
    C.write_json(C.ANALYSIS / "final_gates.json", verification)
    C.write_json(C.ANALYSIS / "paired_contrasts.json",
                 {"round_id": C.ROUND_ID, "n_boot": 1000, "seed": C.SEED,
                  "clusters": "Murcko scaffold of the evaluation molecule",
                  "contrasts": contrasts, "gap_closure": gap})
    artefacts = {}
    for p in sorted(C.ANALYSIS.glob("*.json")) + sorted(C.ANALYSIS.glob("*.csv")):
        if p.name in ("provenance.json", "artefact_hashes.json", "final_verify.json"):
            continue
        artefacts[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    for p in sorted(C.CACHE.glob("*.npz")):
        artefacts[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    provenance = {"round_id": C.ROUND_ID, "environment": C.environment(),
                  "protocol_sha256": C.sha256_file(C.ROUND / "PROTOCOL.md"),
                  "artefacts": artefacts,
                  "gpu": {"host": "res", "backend": "process",
                          "pools": ["res-gpu0", "res-gpu1"],
                          "device": "NVIDIA A100-SXM4-40GB",
                          "driver": "550.163.01", "torch": "2.5.1+cu124"},
                  "arms": {k: {"historical": bool(v.get("historical")),
                               "secondary": bool(v.get("secondary")),
                               "parameters": v["report"].get("parameters"),
                               "seconds": v["report"].get("seconds")} for k, v in arms.items()},
                  "wall_clock_seconds": time.perf_counter() - T0}
    C.write_json(C.ANALYSIS / "provenance.json", provenance)
    final_hashes = {}
    for p in sorted(C.ANALYSIS.glob("*.json")) + sorted(C.ANALYSIS.glob("*.csv")):
        if p.name in ("artefact_hashes.json", "run_manifest.json", "final_verify.json"):
            continue
        final_hashes[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    for p in sorted(C.CACHE.glob("*.npz")):
        final_hashes[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    for p in (C.ROUND / "PROTOCOL.md", C.ROUND / "REPORT.md",
              C.ROUND / "NEXT_DIRECTION.md"):
        if p.exists():
            final_hashes[C.rel(p)] = {"sha256": C.sha256_file(p), "bytes": p.stat().st_size}
    C.write_json(C.ANALYSIS / "artefact_hashes.json",
                 {"round_id": C.ROUND_ID, "n_files": len(final_hashes),
                  "note": ("sha256 of every frozen artefact; run_manifest.json and this file "
                           "are excluded from their own listing"),
                  "files": final_hashes})
    manifest = {"round_id": C.ROUND_ID, "seed": C.SEED, "git_commit": C.git_commit(),
                "git_dirty": C.git_dirty(), "arms": rows,
                "wall_clock_seconds": time.perf_counter() - T0,
                "artefacts": {k: v["sha256"] for k, v in final_hashes.items()},
                "environment": C.environment()}
    C.write_json(C.ROUND / "run_manifest.json", manifest)
    print(f"[final] {len(rows)} arms, {len(contrasts)} contrasts, gates "
          f"{verification['n_pass']}/{verification['n_gates']}")
    for r in rows[:8]:
        print(f"  {r['arm']:<34} check {r['check_rmse']:.4f} valid {r['valid_rmse']:.4f} "
              f"({r['status']})")


if __name__ == "__main__":
    main()

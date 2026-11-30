"""Phase 0 — asset verification and vocabulary coverage accounting (CPU)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import sucb_common as U
import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C


def coverage(meta: dict) -> dict:
    frozen = meta["frozen"]
    z = meta["srsr"]
    graph = z["graph"]
    kk = z["k"]
    idfu = z["id_fu"]
    keys = z["fu_keys"]
    seen_ids = set(int(x) for x in meta["seen_ids"].tolist())
    frozen_keys = set(str(frozen["key"][int(c)]) for c in np.where(frozen["order"] >= 3)[0])
    allowed = U.allowed_rows()
    pos = U.row_index()
    idx = U.split_index()
    scaf = np.asarray(L.scaffolds())[allowed]

    m34 = np.isin(kk, (3, 4))
    key_of_instance = np.asarray([keys[int(i)] for i in idfu[m34].tolist()], dtype=object)
    seen_mask = np.asarray([int(i) in seen_ids for i in idfu[m34].tolist()])
    frozen_mask = np.asarray([str(k) in frozen_keys for k in key_of_instance], bool)
    cat = np.where(frozen_mask, "FROZEN",
                   np.where(seen_mask, "SEEN_BUT_EXCLUDED", "TRULY_UNSEEN"))
    mol = np.asarray([pos[int(g)] for g in graph[m34].tolist()], np.int64)

    out = {"definition": {
        "FROZEN": "size-3/4 type in the original frozen FULL vocabulary (795 types)",
        "SEEN_BUT_EXCLUDED": "type occurs in D_fit but is not in the frozen vocabulary",
        "TRULY_UNSEEN": "type never occurs in D_fit"},
        "overall": {}, "by_split": {}}
    groups = [("allowed", np.ones(allowed.size, bool))] + [
        (s, np.isin(np.arange(allowed.size), idx[s]))
        for s in ("fit", "check", "valid", "train")]
    for name, gmask in groups:
        mg = gmask[mol]
        tot = int(mg.sum())
        rec = {"n_size34_instances": tot,
               "n_molecules": int(gmask.sum()),
               "n_molecules_with_size34": int(np.unique(mol[mg]).size)}
        molpos = np.unique(mol[mg])
        rec["n_scaffolds_with_size34"] = int(np.unique(scaf[molpos]).size)
        for c in ("FROZEN", "SEEN_BUT_EXCLUDED", "TRULY_UNSEEN"):
            m = mg & (cat == c)
            types = set(str(x) for x in key_of_instance[m])
            mm = np.unique(mol[m])
            rec[c] = {
                "occurrences": int(m.sum()),
                "mass_fraction": float(m.sum() / max(1, tot)),
                "unique_types": int(len(types)),
                "molecule_support": int(mm.size),
                "scaffold_support": int(np.unique(scaf[mm]).size) if mm.size else 0,
                "molecule_support_fraction": float(mm.size / max(1, int(gmask.sum()))),
            }
        if name == "allowed":
            out["overall"] = rec
        else:
            out["by_split"][name] = rec
    rec = out["overall"]
    n_seen = int(len(seen_ids))
    n_seen_frozen = int(sum(1 for i in seen_ids if keys[i] in frozen_keys))
    out["truncation_decomposition"] = {
        "outside_frozen_occurrences": rec["SEEN_BUT_EXCLUDED"]["occurrences"] + rec["TRULY_UNSEEN"]["occurrences"],
        "outside_frozen_mass_fraction": 1.0 - rec["FROZEN"]["mass_fraction"],
        "seen_but_excluded_share_of_outside": (rec["SEEN_BUT_EXCLUDED"]["occurrences"]
                                               / max(1, rec["SEEN_BUT_EXCLUDED"]["occurrences"]
                                                     + rec["TRULY_UNSEEN"]["occurrences"])),
        "n_frozen_types": 795,
        "n_seen_size34_types": n_seen,
        "n_seen_but_excluded_types": int(n_seen - n_seen_frozen),
        "n_truly_unseen_types_in_allowed": int(len(set(str(x) for x in key_of_instance)) - n_seen),
    }
    return out


def c2_replay() -> dict:
    import torch

    inv = U.load_inventory()
    path = U.LSCF / "runs" / "C2-MOTIF-EARLY" / "best.pt"
    blob = torch.load(path, map_location="cpu", weights_only=False)
    model = M.CompositionModel("post", (1, 2, 3, 4))
    model.load_state_dict(blob["state_dict"])
    model.eval()
    batcher = T.CompositionBatcher(inv, "cpu")
    allowed = U.allowed_rows()
    pred = np.zeros(allowed.size)
    with torch.no_grad():
        for s in range(0, allowed.size, 256):
            part = np.arange(s, min(s + 256, allowed.size), dtype=np.int64)
            b = batcher.batch(part)
            pred[part] = model(b, batcher.atom_tensor()).cpu().numpy()
    mu, sd = U.target_scaler()
    raw = pred * sd + mu
    hist = U.historical_pred("MOTIF-EARLY")
    ref_rmse = C.rmse(U.labels()[U.split_index()["check"]], hist[U.split_index()["check"]])
    replay_rmse = C.rmse(U.labels()[U.split_index()["check"]], raw[U.split_index()["check"]])
    return {"checkpoint": U.rel(path),
            "checkpoint_sha256": U.sha256_file(path),
            "max_abs_diff": float(np.abs(raw - hist).max()),
            "replay_check_rmse": float(replay_rmse),
            "historical_check_rmse": float(ref_rmse),
            "best_epoch": int(blob.get("best_epoch", -1)),
            "state_hash": M.state_hash(model)}


def main() -> None:
    t0 = time.perf_counter()
    y = U.labels()
    rows = C.rows()
    idx = U.split_index()
    allowed = U.allowed_rows()
    lip = U.lipo()
    ver: dict = {"round_id": U.ROUND_ID, "seed": U.SEED, "git": U.git_state(),
                 "environment": U.environment(), "assets": {}, "checks": {}}
    checks = ver["checks"]

    # --- splits / labels -------------------------------------------------
    checks["allowed_rows"] = {
        "n_allowed": int(allowed.size),
        "split_sizes": {s: int(idx[s].size) for s in ("fit", "check", "train", "valid")},
        "expected": {"fit": 2659, "check": 701, "train": 3360, "valid": 420},
        "no_test_rows": bool(not np.isin(allowed, rows["test"]).any()),
        "test_not_read": "official Test rows absent from every split map and any model/statistic",
        "label_rows": "3780 allowed rows only",
        "fit_check_overlap": int(np.intersect1d(idx["fit"], idx["check"]).size),
        "train_valid_overlap": int(np.intersect1d(idx["train"], idx["valid"]).size),
        "n_test_labels_finite": int(np.isfinite(y).sum()) - int(allowed.size),
        "fold_sizes": np.bincount(L.fit_folds()).tolist(),
        "n_scaffolds_fit": int(np.unique(np.asarray(L.scaffolds())[allowed][idx["fit"]]).size),
    }
    assert checks["allowed_rows"]["split_sizes"] == checks["allowed_rows"]["expected"]
    assert checks["allowed_rows"]["fit_check_overlap"] == 0
    assert checks["allowed_rows"]["train_valid_overlap"] == 0
    assert not np.isin(allowed, rows["test"]).any()

    # --- FROZEN-INV counts ----------------------------------------------
    frozen = U.frozen_counts()
    cm = U.counts_meta(frozen)
    checks["frozen_inventory"] = {
        **cm,
        "size1_equals_atoms": bool(cm["n_atoms_set"] == int(lip.n_atoms[allowed].sum())),
        "size2_equals_physical_bonds": bool(cm["n_physical_bonds_set"] == int(lip.n_bonds[allowed].sum())),
        "size34_equals_137621": bool(cm["n_size34_occurrences_set"] == 137621),
        "n_motif_types": int((frozen["order"] >= 3).sum()),
        "counts_sha256": U.array_sha256(np.asarray(frozen["X"].sum(axis=0)).ravel()),
        "inventory_sha256": U.sha256_file(U.LSCF / "data" / "inventory.npz"),
        "inventory_sha256_16": U.sha256_file(U.LSCF / "data" / "inventory.npz")[:16],
    }
    assert checks["frozen_inventory"]["size1_equals_atoms"]
    assert checks["frozen_inventory"]["size2_equals_physical_bonds"]
    assert checks["frozen_inventory"]["size34_equals_137621"]

    # --- ALL-SEEN-INV + independent cross-check -------------------------
    allm = U.all_seen_counts()
    Xa = allm["X"]
    z = allm["srsr"]
    m34 = np.isin(z["k"], (3, 4))
    n_inst = int(m34.sum())
    seen_ids = set(int(x) for x in allm["seen_ids"].tolist())
    seen_mask = np.asarray([int(i) in seen_ids for i in z["id_fu"].tolist()], bool)
    m34_seen = m34 & seen_mask
    per_mol_inst = np.bincount(np.asarray([U.row_index()[int(g)] for g in z["graph"][m34_seen].tolist()],
                                          np.int64), minlength=allowed.size)
    per_mol_all = np.asarray(Xa[:, allm["order"] >= 3].sum(axis=1)).ravel()
    # common 795 frozen columns must be identical in FROZEN-INV and ALL-SEEN-INV
    f34 = np.where(frozen["order"] >= 3)[0]
    all_key_col = {k: i for i, k in enumerate(allm["key"])}
    common = [int(all_key_col[str(frozen["key"][int(c)])]) for c in f34.tolist()]
    diff = frozen["X"][:, f34] - Xa[:, common]
    common_ok = bool(diff.nnz == 0 or np.abs(diff.data).max() == 0)
    checks["all_seen_inventory"] = {
        "n_columns": int(Xa.shape[1]),
        "n_primitive_columns": 636,
        "n_seen_size34_types": int(allm["n_size34_types"]),
        "nnz": int(Xa.nnz),
        "size34_instances": n_inst,
        "size34_instances_expected": 395892,
        "size34_seen_type_instances": int(allm["n_seen_instances"]),
        "size34_truly_unseen_instances": int(n_inst - allm["n_seen_instances"]),
        "each_instance_counted_once": bool(allm["n_seen_instances"] == int(per_mol_all.sum())
                                           and np.array_equal(per_mol_inst, per_mol_all)),
        "frozen_is_subset": bool(set(str(frozen["key"][int(c)]) for c in f34).issubset(set(allm["key"]))),
        "common_columns_identical": common_ok,
        "common_columns": int(len(common)),
        "per_column_counts_match_instances": bool(np.array_equal(
            np.asarray(Xa[:, 636:].sum(axis=0)).ravel(),
            np.bincount(np.asarray([allm["id_to_col"][int(i)] - 636
                                    for i in z["id_fu"][m34_seen].tolist()], np.int64),
                        minlength=allm["n_size34_types"]))),
        "seen_type_definition": "union of size-3/4 types over D_fit molecules only (no labels, no test)",
    }
    assert checks["all_seen_inventory"]["frozen_is_subset"]
    assert checks["all_seen_inventory"]["common_columns_identical"]
    assert checks["all_seen_inventory"]["each_instance_counted_once"]

    # --- coverage accounting -------------------------------------------
    cov = coverage(allm)
    U.write_json(U.ANALYSIS / "inventory_coverage.json", cov)
    checks["coverage"] = {
        "overall_occurrences": {k: cov["overall"][k]["occurrences"]
                                for k in ("FROZEN", "SEEN_BUT_EXCLUDED", "TRULY_UNSEEN")},
        "by_split_mass": {s: {k: cov["by_split"][s][k]["occurrences"]
                              for k in ("FROZEN", "SEEN_BUT_EXCLUDED", "TRULY_UNSEEN")}
                          for s in ("fit", "check", "valid")},
        "truncation": cov["truncation_decomposition"],
    }

    # --- historical predictions replay ---------------------------------
    hist = {}
    for arm, ref in (("P-COUNT", 0.7232), ("MOTIF-EARLY", 0.8827),
                     ("MOTIF-LOCAL", 0.9096), ("PRIMITIVE-LOCAL", 0.9241)):
        p = U.historical_pred(arm)
        hist[arm] = {
            "fit_rmse": float(C.rmse(y[idx["fit"]], p[idx["fit"]])),
            "check_rmse": float(C.rmse(y[idx["check"]], p[idx["check"]])),
            "valid_rmse": float(C.rmse(y[idx["valid"]], p[idx["valid"]])),
        }
        hist[arm]["matches_reference_check_1e-3"] = bool(abs(hist[arm]["check_rmse"] - ref) < 1e-3)
    checks["historical_predictions"] = hist

    # --- FULL+COARSE design consistency --------------------------------
    dense, meta = C.count_design_norm()
    d = C.design_data()
    scale = np.sqrt(np.maximum(lip.n_atoms[allowed].astype(np.float64), 1.0))
    struct = np.asarray(dense[allowed][:, 2:], np.float64)
    expected = np.hstack([np.asarray(d.C.todense())[allowed],
                          np.asarray(d.F.todense())[allowed]]) / scale[:, None]
    sl = np.column_stack([np.log1p(lip.n_atoms[allowed].astype(np.float64)),
                          np.log1p(lip.n_bonds[allowed].astype(np.float64))])
    mu = sl[idx["fit"]].mean(axis=0)
    sd = sl[idx["fit"]].std(axis=0)
    size_expected = np.clip((sl - mu) / np.where(sd > 0, sd, 1.0), -10.0, 10.0)
    checks["original_design"] = {
        "structure_columns": int(struct.shape[1]),
        "structure_max_abs_diff": float(np.abs(struct - expected).max()),
        "size_max_abs_diff": float(np.abs(np.asarray(dense[allowed][:, :2]) - size_expected).max()),
        "tolerance": "1e-6 (frozen count_design_norm is float32)",
        "size_mean": mu.tolist(), "size_std": sd.tolist(),
        "vocabulary": "USK-v0 frozen Lipophilicity D_fit vocabulary (411 COARSE + 1116 FULL)",
    }
    assert checks["original_design"]["structure_max_abs_diff"] < 1e-6
    assert checks["original_design"]["size_max_abs_diff"] < 1e-6

    # --- C2 checkpoint replay ------------------------------------------
    checks["c2_initialisation_and_replay"] = c2_replay()

    # --- zeroed evaluation-only primitive columns ----------------------
    checks["eval_only_primitive_columns"] = {
        "n_columns": int(frozen["eval_only"].sum()),
        "n_fit_supported_primitive_columns": int((frozen["fit_support"] & (frozen["order"] <= 2)).sum()),
        "policy": "columns with zero D_fit occurrence are zeroed in every design, so no "
                  "untrained reader weight can act on them",
    }
    checks["recursive_keys"] = {
        "path": U.rel(U.SPBA / "data" / "recursive_keys.npz"),
        "sha256": U.sha256_file(U.SPBA / "data" / "recursive_keys.npz"),
    }
    checks["srsr_instances"] = {
        "path": U.rel(U.SRSR / "data" / "instances_v1.npz"),
        "sha256": U.sha256_file(U.SRSR / "data" / "instances_v1.npz"),
        "test_instances_dropped_on_load": True,
        "allowed_size34_instances": n_inst,
    }
    checks["labels_asset"] = {
        "sha256": U.sha256_file(U.SPBA / "data" / "labels_allowed.npz"),
        "n_rows": int(np.load(U.SPBA / "data" / "labels_allowed.npz")["row_id"].size),
    }
    ver["seconds"] = time.perf_counter() - t0
    ver["all_assertions_passed"] = True
    U.write_json(U.ANALYSIS / "verification.json", ver)
    cache = U.checkpoint_all_seen(allm)
    U.write_json(U.DATA / "all_seen_cache.json", cache)
    print(f"[phase0] done in {ver['seconds']:.1f}s "
          f"checks={len(checks)} all_seen_cols={Xa.shape[1]}", flush=True)


if __name__ == "__main__":
    main()

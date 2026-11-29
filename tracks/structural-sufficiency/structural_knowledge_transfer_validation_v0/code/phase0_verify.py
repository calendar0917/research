"""Phase 0 — asset verification and historical reference reproduction.

Every gate is a recomputation.  A failed gate stops the dependent analysis; the gates are
re-run at delivery time by ``final_verify.py`` where possible.
"""

from __future__ import annotations

import ast
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ktv_common as K  # noqa: E402
import ask_common as A  # noqa: E402


def gate(name: str, ok: bool, detail: dict | None = None) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail or {}}


def main() -> None:
    t0 = time.perf_counter()
    R = K.rows()
    fit, chk, valid = R["fit"], R["check"], R["valid"]
    Xall = K.X()
    gates: list[dict] = []

    # 1 -- NORM design identity ------------------------------------------------
    d = A.C.check_data()
    Xref, meta = d.design("NORM", fit, None)
    Xref = np.asarray(Xref.toarray(), dtype=np.float64)
    diff = float(np.abs(Xall - Xref).max())
    gates.append(gate("norm_design_identity", diff == 0.0 and Xall.shape == (4200, 1529),
                      {"max_abs_diff": diff, "shape": list(Xall.shape),
                       "n_columns_meta": meta["n_columns"], "design_sha256": K.structures().design_sha256,
                       "n_size_clipped": meta["n_size_clipped"]}))

    # 2 -- integer count recovery ---------------------------------------------
    counts = A.X_counts()
    n_atoms = np.asarray(A.n_atoms(), dtype=np.float64)
    scale = np.sqrt(np.maximum(n_atoms, 1.0))
    struct = Xall[:, 2:]
    rec = struct * scale[:, None]
    rec_err = float(np.abs(rec - np.round(rec)).max())
    int_err = float(np.abs(counts - np.round(counts)).max())
    redev = float(np.abs(struct - counts / scale[:, None]).max())
    gates.append(gate("integer_count_recovery",
                      rec_err <= 1e-9 and int_err == 0.0 and redev <= 1e-9,
                      {"max_frac_err": rec_err, "max_non_integer_counts": int_err,
                       "max_norm_roundtrip": redev, "n_struct_columns": int(counts.shape[1]),
                       "n_nonzero_fit": int((counts[fit] > 0).sum())}))

    # 3 -- labels / rows -------------------------------------------------------
    z = np.load(K.USK / "data" / "lipo_design_cf_fitvocab_v1.npz")
    y = K.y()
    y_design = np.asarray(z["y"], dtype=np.float64)
    fold = R["fold"]
    sizes = {int(f): int((fold == f).sum()) for f in np.unique(fold)}
    scaf = np.asarray(A.scaffolds(), dtype=str)
    overlap = 0
    for f in np.unique(fold):
        for g in np.unique(fold):
            if f < g:
                overlap += len(set(scaf[fit[fold == f]]) & set(scaf[fit[fold == g]]))
    gates.append(gate("labels_rows_folds",
                      float(np.abs(y - y_design).max()) == 0.0
                      and fit.size == 2659 and chk.size == 701 and valid.size == 420
                      and fold.size == 2659 and sizes == {0: 886, 1: 886, 2: 887}
                      and overlap == 0,
                      {"max_label_diff": float(np.abs(y - y_design).max()),
                       "sizes": {"fit": int(fit.size), "check": int(chk.size), "valid": int(valid.size)},
                       "fold_sizes": sizes, "fold_val_scaffolds": {int(f): int(np.unique(scaf[fit[fold == f]]).size) for f in np.unique(fold)},
                       "scaffold_overlap_between_folds": int(overlap),
                       "fit_rows_sha256": K.hash_array(np.sort(fit)),
                       "fold_array_sha256": K.hash_array(fold),
                       "y_sha256": K.hash_array(y)}))

    # 4 -- canonical key content and invariance -------------------------------
    S = K.structures()
    rng = np.random.default_rng(0)
    inv_ok = 0
    for s in range(K.N_FULL):
        key = S.full_keys[s]
        attrs = S.attrs(s)
        edges = S.edges(s)
        perm = rng.permutation(attrs.shape[0])
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        attrs2 = attrs[perm]
        edges2 = [(int(inv[i]), int(inv[j]), e) for i, j, e in edges]
        if K.canon_key(attrs2, edges2) == key:
            inv_ok += 1
    shapes = {int(n): int((S.n_nodes == n).sum()) for n in np.unique(S.n_nodes)}
    n_topo = S.n_topo
    topo_sizes = sorted((S.topo_groups[g].size for g in S.topo_groups), reverse=True)
    gates.append(gate("canonical_keys",
                      inv_ok == K.N_FULL and len(S.coarse_keys) == K.N_COARSE,
                      {"n_full": K.N_FULL, "n_coarse": K.N_COARSE,
                       "renumbering_invariance": f"{inv_ok}/{K.N_FULL}",
                       "n_nodes_histogram": shapes, "n_topology_groups": n_topo,
                       "topology_group_sizes": topo_sizes,
                       "full_keys_sha256": S.keys_sha256,
                       "example_full_key": repr(S.full_keys[0]),
                       "example_topo_name": S.topo_names[0]}))

    # 5 -- parent mapping recovered from the FULL key -------------------------
    coarse_lookup = {repr(k): i for i, k in enumerate(S.coarse_keys)}
    parent_ok = 0
    missing = 0
    for s in range(K.N_FULL):
        pk = K.parent_key_of_full(S.full_keys[s])
        idx = coarse_lookup.get(repr(pk))
        if idx is None:
            missing += 1
        elif idx == int(S.parent[s]):
            parent_ok += 1
    gates.append(gate("parent_mapping", parent_ok == K.N_FULL and missing == 0,
                      {"recovered": parent_ok, "n_full": K.N_FULL, "missing_parent": missing,
                       "n_distinct_parents": int(np.unique(S.parent).size)}))

    # 6 -- atom / bond field content ------------------------------------------
    vals = {c: np.unique(np.concatenate([S.attrs(s)[:, c] for s in range(0, K.N_FULL, 37)])).tolist()
            for c in range(9)}
    bvals = {c: np.unique(np.array([e[2][c] for s in range(0, K.N_FULL, 37)
                                    for e in S.edges(s)])).tolist() for c in range(3)}
    coarse_parent_ok = all(
        K.canon_key(S.attrs(s)[:, K.COARSE_ATOM_COLS],
                    [(i, j, tuple(e[c] for c in K.COARSE_BOND_COLS)) for i, j, e in S.edges(s)])
        == S.coarse_keys[int(S.parent[s])] for s in range(0, K.N_FULL, 11))
    gates.append(gate("atom_bond_fields", coarse_parent_ok,
                      {"atom_field_values_sampled": vals, "bond_field_values_sampled": bvals,
                       "atom_names": K.FROZEN["structures"]["atom_fields"]["names"],
                       "bond_names": K.FROZEN["structures"]["bond_fields"]["names"],
                       "coarse_atom_indices": list(K.COARSE_ATOM_COLS),
                       "coarse_bond_indices": list(K.COARSE_BOND_COLS),
                       "coarse_parent_recanonicalisation_sample_ok": bool(coarse_parent_ok)}))

    # 7 -- ASKC ADD-4 restriction identity ------------------------------------
    full_spec = A.make_basis(Xall[fit], K.Q4, "ADD4-ALL", scale_by_rms=True)
    cs_spec = K.cs_basis(fit)
    rest_ok = (np.allclose(full_spec.knots[:K.BASE], cs_spec.knots, equal_nan=True)
               and np.allclose(full_spec.scale[:K.BASE], cs_spec.scale)
               and np.array_equal(full_spec.keep[:K.BASE], cs_spec.keep))
    gates.append(gate("askc_add4_coarse_size_restriction", bool(rest_ok),
                      {"width_all": int(full_spec.width()), "width_cs": int(cs_spec.width()),
                       "width_full": int(full_spec.width()) - int(cs_spec.width()),
                       "n_input_columns": int(full_spec.knots.shape[0]),
                       "keep_equal": bool(np.array_equal(full_spec.keep[:K.BASE], cs_spec.keep)),
                       "knots_max_diff": float(np.nanmax(np.abs(full_spec.knots[:K.BASE] - cs_spec.knots))),
                       "scale_max_diff": float(np.abs(full_spec.scale[:K.BASE] - cs_spec.scale).max())}))
    np.savez_compressed(K.RUNS / "add4_cs_basis_full_fit.npz",
                        knots=cs_spec.knots, scale=cs_spec.scale, keep=cs_spec.keep)

    # 8 -- historical metrics reproduced --------------------------------------
    def rmse(pred: np.ndarray, rr: np.ndarray) -> float:
        return float(np.sqrt(np.mean((pred[rr] - y[rr]) ** 2)))

    hist: dict[str, dict[str, float]] = {}
    td = A.TDSS / "runs"
    hist["TDSS_ADD_CONT"] = {"d_check_rmse": 0.8079, "valid_rmse": 0.8609}
    hist["ASKC_ADD_4"] = {"d_check_rmse": 0.8276, "valid_rmse": 0.8668}
    hist["ASKC_ADD_16"] = {"d_check_rmse": 0.9298, "valid_rmse": 0.9303}
    hist["ASKC_ADD_JOINT"] = {"d_check_rmse": 0.8634}
    hist["TDSS_MLP_CONT"] = {"d_check_rmse": 0.7176, "valid_rmse": 0.7504}
    hist["TDSS_GINE_CONT"] = {"d_check_rmse": 0.6332, "valid_rmse": 0.6874}
    got: dict[str, dict[str, float]] = {}
    for name, path in (("TDSS_ADD_CONT", td / "A-CONT/A-CONT_predictions.npz"),
                       ("TDSS_MLP_CONT", td / "M-CONT/M-CONT_predictions.npz"),
                       ("TDSS_GINE_CONT", td / "G-CONT/G-CONT_predictions.npz")):
        zz = np.load(path)
        pred = np.full(4200, np.nan)
        pred[np.asarray(zz["rows_all"], dtype=np.int64)] = np.asarray(zz["pred_all_best"], dtype=np.float64)
        got[name] = {"d_check_rmse": rmse(pred, chk), "valid_rmse": rmse(pred, valid),
                     "source": K.rel(path)}
    ridge = np.load(K.ASKC / "runs/ridge/phaseC_predictions.npz")
    got["ASKC_ADD_4"] = {"d_check_rmse": rmse(ridge["ADD-4__FULL__CONT"], chk),
                         "valid_rmse": rmse(ridge["ADD-4__FULL__CONT"], valid)}
    got["ASKC_ADD_16"] = {"d_check_rmse": rmse(ridge["ADD-16__FULL__CONT"], chk),
                          "valid_rmse": rmse(ridge["ADD-16__FULL__CONT"], valid)}
    joint = np.load(K.ASKC / "runs/joint/phaseD_predictions.npz")
    got["ASKC_ADD_JOINT"] = {"d_check_rmse": rmse(joint["ADD-16+JOINT__FULL__CONT"], chk)}
    hist_err = {k: {m: abs(got[k][m] - hist[k][m]) for m in hist[k]} for k in hist}
    ok_hist = all(v <= 2e-4 for k in hist_err for v in hist_err[k].values())
    gates.append(gate("historical_metrics_reproduced", ok_hist,
                      {"quoted": hist, "recomputed": got, "abs_error": hist_err,
                       "fit_scope_note": "TDSS ADD/MLP/GINE were fitted on official Train, "
                                         "so their D_check values are in-sample; ASKC ADD-4/16/JOINT were fitted on D_fit"}))

    # 9 -- frozen CHECK vocabulary and its D_fit support ----------------------
    sup = K.support(fit)
    hf = sup["h_full"]
    gates.append(gate("check_vocabulary_support",
                      int(hf.min()) >= 3 and int((hf <= 5).sum()) > 0,
                      {"full_min_scaffold_support_D_fit": int(hf.min()),
                       "full_median_scaffold_support_D_fit": float(np.median(hf)),
                       "n_full_rare_D_fit": int((hf <= 5).sum()),
                       "n_full_seen_D_fit": int((hf > 5).sum()),
                       "note": "D_check/Valid can therefore only expose RARE, not true COLD, "
                               "for the final D_fit model"}))

    # 10 -- asset hashes ------------------------------------------------------
    hash_gates = {"design": S.design_sha256 == K.FROZEN["structures"]["sha256"],
                  "internal_splits": K.sha256_file(K.USK / "data/internal_splits.npz")
                  == K.FROZEN["dataset"]["internal_splits"]["sha256"]}
    gates.append(gate("asset_hashes", all(hash_gates.values()),
                      {**hash_gates, "design_sha256": S.design_sha256,
                       "internal_splits_sha256": K.sha256_file(K.USK / "data/internal_splits.npz")}))

    # 11 -- no Test label is used --------------------------------------------
    test_rows = R["test"]
    gates.append(gate("test_not_used",
                      bool(test_rows.size == 420 and not np.isin(test_rows, np.r_[fit, chk, valid]).any()
                           and K.FROZEN["dataset"]["test_policy"].startswith("Test labels are never")),
                      {"test_rows": int(test_rows.size),
                       "rows_used_for_fitting": int(fit.size),
                       "rows_used_for_reporting": int(fit.size + chk.size + valid.size)}))

    payload = {
        "round_id": K.ROUND_ID, "phase": "phase0", "seed": K.SEED,
        "n_gates": len(gates), "gates": gates,
        "phase0_all_pass": all(g["ok"] for g in gates),
        "wall_clock_seconds": time.perf_counter() - t0,
        "environment": K.environment(),
    }
    K.write_json(K.ANALYSIS / "verification.json", payload)
    print(f"phase0 gates {sum(g['ok'] for g in gates)}/{len(gates)} "
          f"({time.perf_counter() - t0:.1f}s)")
    for g in gates:
        if not g["ok"]:
            print("FAILED", g["gate"], json.dumps(g["detail"], indent=2)[:2000])


if __name__ == "__main__":
    main()

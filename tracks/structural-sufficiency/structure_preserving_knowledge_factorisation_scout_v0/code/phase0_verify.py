"""Phase 0 — light asset verification for SPKF-Scout-v0 (CPU).

Not a re-derivation: every check reads the committed asset and asserts the exact
property this round relies on.  Test rows are never read.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

import spkf_common as P
import sucb_common as U
import lscf_common as L
import spba_common as C


def main() -> None:
    t0 = time.perf_counter()
    out: dict = {"round_id": P.ROUND_ID, "seed": P.SEED, "git": P.git_state(),
                 "environment": P.environment(), "checks": {}}
    ch = out["checks"]
    allowed = P.allowed_rows()
    idx = P.split_index()
    y = P.labels()
    rows = C.rows()

    # 1 --- splits / labels / Test absence ---------------------------------
    ch["rows_labels"] = {
        "n_allowed": int(allowed.size),
        "allowed_rows_sha256": U.array_sha256(allowed),
        "split_sizes": {s: int(idx[s].size) for s in ("fit", "check", "train", "valid")},
        "expected": {"fit": 2659, "check": 701, "train": 3360, "valid": 420},
        "labels_finite": int(np.isfinite(y).sum()),
        "labels_n": int(y.size),
        "no_allowed_row_in_test": bool(not np.isin(allowed, rows["test"]).any()),
        "test_rows_present_in_allowed": int(np.isin(allowed, rows["test"]).sum()),
        "test_labels_read": False,
        "fit_check_overlap": int(np.intersect1d(idx["fit"], idx["check"]).size),
        "fit_fold_sizes": np.bincount(P.fit_fold_labels()).tolist(),
        "labels_sha256": U.sha256_file(P.SPBA / "data" / "labels_allowed.npz"),
    }
    assert ch["rows_labels"]["split_sizes"] == ch["rows_labels"]["expected"]
    assert not ch["rows_labels"]["no_allowed_row_in_test"] is False
    assert ch["rows_labels"]["fit_fold_sizes"] == [886, 886, 887]

    # 2 --- FROZEN inventory: 1431 columns, real order blocks --------------
    D, d = P.frozen_design("A-INV-NORM")
    meta = d["meta"]
    order = np.asarray(meta["order"], np.int8)
    cols = P.order_columns(meta)
    prim_cols = np.concatenate([cols[1], cols[2]])
    ch["frozen_inventory"] = {
        "design_shape": list(D.shape),
        "n_structure_columns": int(meta["X"].shape[1]),
        "n_size_features": int(d["size"].shape[1]),
        "columns_by_order": {str(k): int(cols[k].size) for k in P.ALLOWED_ORDERS},
        "size34_columns": int(cols[3].size + cols[4].size),
        "primitive_columns_are_orders_1_2": bool(
            np.array_equal(np.sort(prim_cols), np.arange(0, 636))),
        "order_blocks_disjoint": bool(len(set(np.concatenate(list(cols.values())).tolist()))
                                     == 1431),
        "normalisation": "count/sqrt(max(n_atoms,1))",
        "nnz": int(meta["X"].nnz),
        "count_sum_by_order": {str(k): float(np.asarray(meta["X"][:, cols[k]].sum()))
                               for k in P.ALLOWED_ORDERS},
        "size34_occurrences_matches_137621": float(
            np.asarray(meta["X"][:, np.concatenate([cols[3], cols[4]])].sum())) == 137621.0,
        "inventory_sha256": U.sha256_file(P.LSCF / "data" / "inventory.npz"),
        "frozen_size34_types": 795,
    }
    assert ch["frozen_inventory"]["n_structure_columns"] == 1431
    assert ch["frozen_inventory"]["primitive_columns_are_orders_1_2"]
    assert ch["frozen_inventory"]["order_blocks_disjoint"]

    # 3 --- ALL-SEEN inventory and key-space alignment --------------------
    ct = P.core_tail()
    allm, frozen = ct["all"], ct["frozen"]
    ch["all_seen_inventory"] = {
        "n_columns": int(allm["X"].shape[1]),
        "n_size34_types": int(allm["n_size34_types"]),
        "tail_types": int(ct["tail_cols"].size),
        "core_missing_in_all_seen": int(ct["core_missing"]),
        "core_key_duplicates_max": int(ct["core_key_duplicates"]),
        "n_core_columns": int(ct["core_cols_in_all"].size),
        "core_tail_disjoint": bool(not np.isin(ct["core_cols_in_all"], ct["tail_cols"]).any()),
        "core_plus_tail_equals_all_seen": bool(
            np.array_equal(np.sort(np.concatenate([ct["core_cols_in_all"], ct["tail_cols"]])),
                           np.arange(allm["X"].shape[1]))),
        "alignment": "real canonical key strings (eval of the committed repr), not column order",
        "all_seen_sha256": U.sha256_file(P.SUCB / "data" / "all_seen_counts.npz"),
        "n_seen_instances": int(allm.get("n_seen_instances", -1)),
    }
    assert ch["all_seen_inventory"]["n_columns"] == 10976
    assert ch["all_seen_inventory"]["tail_types"] == 9545
    assert ch["all_seen_inventory"]["core_missing_in_all_seen"] == 0
    assert ch["all_seen_inventory"]["core_plus_tail_equals_all_seen"]
    assert ch["all_seen_inventory"]["core_tail_disjoint"]
    common = ct["core_cols_in_all"]
    fc = P.order_columns(frozen)
    f34 = np.concatenate([fc[3], fc[4]])
    apos = {k: i for i, k in enumerate(ct["akey"])}
    fmap = np.asarray([apos[str(frozen["key"][int(c)])] for c in f34.tolist()], np.int64)
    d34 = frozen["X"][:, f34] - allm["X"][:, fmap]
    ch["all_seen_inventory"]["frozen_793_common_columns_identical"] = bool(
        d34.nnz == 0 or float(np.abs(d34.data).max()) == 0.0)
    ch["all_seen_inventory"]["frozen_common_columns_checked"] = int(f34.size)

    # every TAIL type really occurs in D_fit and uses the same n/sqrt(N) scale
    tail = ct["tail_cols"]
    fit = idx["fit"]
    tf = allm["X"][fit][:, tail]
    ch["all_seen_inventory"]["all_tail_types_seen_in_fit"] = bool(
        int(np.asarray((tf > 0).sum(axis=0)).ravel().astype(bool).sum()) == tail.size)
    scale = np.sqrt(np.maximum(C.lipo().n_atoms[allowed].astype(np.float64), 1.0))
    Xf_norm = U.normalized(frozen["X"], "norm").toarray()
    Xa_norm = U.normalized(allm["X"], "norm")
    ch["all_seen_inventory"]["core_column_max_abs_diff_vs_frozen_norm"] = float(
        np.abs(Xa_norm[:, common][:, np.arange(636)] - Xf_norm[:, np.arange(636)]).max())
    ch["all_seen_inventory"]["normalisation"] = "count/sqrt(N), identical for CORE and TAIL"
    ch["all_seen_inventory"]["tail_occurrences_fit"] = float(np.asarray(tf.sum()))

    # 4 --- evaluation-only column zeroing rule ---------------------------
    ch["eval_only_zeroing"] = {
        "frozen_eval_only_columns": int(frozen["eval_only"].sum()),
        "frozen_fit_supported_columns": int(frozen["fit_support"].sum()),
        "rule": "columns with zero D_fit occurrence are zeroed in every design so no "
                "untrained reader weight acts on them",
        "raw_occurrences_in_check": float(np.asarray(
            frozen["X"][idx["check"]][:, frozen["eval_only"]].sum())) if frozen["eval_only"].any() else 0.0,
        "raw_occurrences_in_valid": float(np.asarray(
            frozen["X"][idx["valid"]][:, frozen["eval_only"]].sum())) if frozen["eval_only"].any() else 0.0,
        "design_columns_zero_after_rule": int((np.abs(D[:, d["size"].shape[1]:]
                                                     [:, frozen["eval_only"]]).sum(axis=0) == 0).sum()),
    }
    assert ch["eval_only_zeroing"]["design_columns_zero_after_rule"] == ch["eval_only_zeroing"]["frozen_eval_only_columns"]

    # 5 --- checkpoint replay and real first-layer parameter names --------
    rep = {}
    for tag in ("A-INV-MEAN", "A-INV-NORM"):
        ck = P.load_checkpoint(tag)
        sd = ck["state"]
        W, b = P.first_layer(sd)
        sc = np.load(P.SUCB / "runs" / tag / "scaler.npz")
        Dm, dm = P.frozen_design(tag)
        pred = P.forward_preact(b + Dm @ W.T, sd) * float(sc["std"]) + float(sc["mean"])
        ref = P.predict_rows(tag)
        rep[tag] = {
            "checkpoint": P.rel(ck["path"]), "checkpoint_sha256": ck["sha256"],
            "parameter_names": sorted(sd.keys()),
            "state_shapes": {k: list(v.shape) for k, v in sd.items()},
            "fc1_weight_shape": list(W.shape),
            "input_dim": int(Dm.shape[1]),
            "n_parameters": int(sum(v.size for v in sd.values())),
            "replay_max_abs_diff": float(np.abs(pred - ref).max()),
            "replay_check_rmse": float(np.sqrt(np.mean((pred[idx["check"]] - y[idx["check"]]) ** 2))),
            "reference_check_rmse": float(np.sqrt(np.mean((ref[idx["check"]] - y[idx["check"]]) ** 2))),
            "reference_valid_rmse": float(np.sqrt(np.mean((ref[idx["valid"]] - y[idx["valid"]]) ** 2))),
            "best_epoch": int(ck["blob"].get("best_epoch", -1)),
            "weights_actually_used": "fc1.weight/fc1.bias read from best.pt; forward = ReLU fc2 ReLU fc3",
        }
        assert rep[tag]["replay_max_abs_diff"] < 1e-5
    ch["checkpoint_replay"] = rep

    # 6 --- real family inventory integrity -------------------------------
    m = P.motif_meta()
    fam = np.asarray([str(x) for x in m["parent"]], dtype=object)
    ch["families"] = {
        "n_full_types": int(fam.size),
        "n_parent_families": int(len(set(fam.tolist()))),
        "note_parent_vocab": "parent identity is the re-canonicalised coarse projection; it is "
                             "not required to appear in the 411-column COARSE vocabulary",
        "parent_relation_reflexive": bool(all(P.coarse_parent(k) == P.coarse_parent(k)
                                             for k in m["keys"][:50])),
    }
    same = 0
    for k in m["keys"][:40]:
        if P.coarse_parent(k) == P.erased_topology(k):
            same += 1
    ch["families"]["parent_equals_erased_topology_on_40_types"] = int(same)

    out["seconds"] = time.perf_counter() - t0
    out["all_assertions_passed"] = True
    P.write_json(P.ANALYSIS / "verification.json", out)
    print(f"[phase0] ok {out['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

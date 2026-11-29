"""Phase 0 — verify every frozen asset before any new training.

Writes ``analysis/verification.json``.  A failed gate is reported, never repaired
silently.
"""

from __future__ import annotations

import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tdss_common as C  # noqa: E402

GATES: list[dict] = []


def gate(name: str, ok: bool, detail=None) -> None:
    GATES.append({"gate": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail if detail is not None else ''}", flush=True)


def main() -> None:
    t0 = time.time()
    lip = C.lipo()
    y = np.asarray(lip.y, dtype=np.float64)
    r = C.rows()
    fit, chk = r["fit"], r["check"]

    # --- raw data ---------------------------------------------------------
    gate("lipo_n_4200", lip.n == 4200, {"n": int(lip.n)})
    gate("atom_fields_9", lip.atom_feat.shape[1] == 9, {"shape": list(lip.atom_feat.shape)})
    gate("bond_fields_3", lip.bond_feat.shape[1] == 3, {"shape": list(lip.bond_feat.shape)})
    gate("atom_count_identity", int(lip.atom_offsets[-1]) == int(lip.atom_feat.shape[0]),
         {"n_atoms_sum": int(lip.atom_offsets[-1]), "node_feat_rows": int(lip.atom_feat.shape[0])})
    gate("bond_count_identity", int(lip.edge_offsets[-1]) == int(lip.bond_feat.shape[0]),
         {"n_bonds_sum": int(lip.edge_offsets[-1]), "edge_feat_rows": int(lip.bond_feat.shape[0])})

    # labels: raw OGB logD and frozen cache
    raw = np.loadtxt(gzip.open(C.REPO / "data/ogb/ogbg_mollipo/raw/graph-label.csv.gz", "rt"),
                     dtype=np.float64)
    gate("labels_match_ogb_raw", raw.size == y.size and np.allclose(raw, y, atol=0, rtol=0),
         {"max_abs": float(np.abs(raw - y).max()) if raw.size == y.size else None})
    z = np.load(C.USK / "data/lipo_design_cf_fitvocab_v1.npz")
    gate("labels_match_frozen_cache", np.allclose(z["y"], y, atol=0, rtol=0),
         {"max_abs": float(np.abs(z["y"] - y).max())})

    # official / internal split identity
    split = json.loads((C.SS / "lcrc_lipo_context_small_s0_v1/data/split_v1.json").read_text())
    off = {k: np.asarray(v, dtype=np.int64) for k, v in split["rows"].items()}
    gate("official_train_3360", off["train"].size == 3360 and np.unique(off["train"]).size == 3360,
         {"n": int(off["train"].size)})
    gate("official_valid_420", off["valid"].size == 420, {"n": int(off["valid"].size)})
    gate("official_test_420", off["test"].size == 420, {"n": int(off["test"].size)})
    gate("d_fit_2659", fit.size == 2659 and np.unique(fit).size == 2659, {"n": int(fit.size)})
    gate("d_check_701", chk.size == 701 and np.unique(chk).size == 701, {"n": int(chk.size)})
    gate("d_fit_dcheck_disjoint", np.intersect1d(fit, chk).size == 0)
    gate("d_fit_dcheck_union_official_train",
         np.array_equal(np.sort(np.concatenate([fit, chk])), np.sort(off["train"])))
    gate("split_rows_in_range", bool(np.all((fit >= 0) & (fit < lip.n)) and np.all((chk >= 0) & (chk < lip.n))))
    # historical overlap warning
    ov_v = int(np.intersect1d(off["train"], off["valid"]).size)
    ov_t = int(np.intersect1d(off["train"], off["test"]).size)

    # --- CHECK design ----------------------------------------------------
    d = C.check_data()
    gate("check_vocab_coarse_411", d.n_coarse == 411, {"n": int(d.n_coarse)})
    gate("check_vocab_full_1116", d.n_full == 1116, {"n": int(d.n_full)})
    gate("check_vocab_total_1527", d.n_struct == 1527, {"n": int(d.n_struct)})
    gate("check_vocab_keys_nonempty",
         all(len(str(k)) > 0 for k in d.keys) and len(d.keys) == 1527,
         {"n_keys": len(d.keys)})

    X, meta = C.design_check(fit)
    gate("check_design_1529_columns", X.shape == (4200, 1529), {"shape": list(X.shape)})
    sl = np.column_stack([np.log1p(lip.n_atoms[fit].astype(np.float64)),
                          np.log1p(lip.n_bonds[fit].astype(np.float64))])
    gate("check_design_size_stats_fit_only",
         np.allclose(meta["size_mean"], sl.mean(0)) and np.allclose(meta["size_std"], sl.std(0)),
         {"size_mean": np.asarray(meta["size_mean"]).tolist(),
          "size_std": np.asarray(meta["size_std"]).tolist()})
    Xd = X.toarray()
    n_atoms = np.asarray(lip.n_atoms, dtype=np.float64)
    block = Xd[:, 2:]
    dev = np.abs(block * np.sqrt(np.maximum(n_atoms, 1))[:, None] - np.round(
        block * np.sqrt(np.maximum(n_atoms, 1))[:, None]))
    gate("check_norm_integer_count_recovery", float(dev.max()) < 1e-5,
         {"max_abs_err": float(dev.max())})
    # support recomputed on D_fit equals frozen doc counts
    cnt = np.round(block[fit] * np.sqrt(np.maximum(n_atoms[fit], 1))[:, None]).astype(np.int64)
    doc = (cnt > 0).sum(0)
    frozen_doc = np.r_[z["coarse_doc"], z["full_doc"]].astype(np.int64)
    gate("check_vocab_support_from_d_fit", np.array_equal(doc, frozen_doc),
         {"n_mismatch": int((doc != frozen_doc).sum()),
          "max_abs": int(np.abs(doc - frozen_doc).max())})
    gate("check_vocab_all_supported_on_d_fit", bool((doc > 0).all()),
         {"n_zero": int((doc == 0).sum())})
    # normalisation matches the USK design used by the frozen checkpoint
    Xusk, _ = C.UM.lipo_design(fit_vocab=True, fit_rows=fit)
    Xusk = sp.csr_matrix(Xusk)
    gate("check_design_equals_usk_design",
         X.shape == Xusk.shape and float(np.abs(X.toarray() - Xusk.toarray()).max()) < 1e-7,
         {"max_abs": float(np.abs(X.toarray() - Xusk.toarray()).max())})
    # count design in StructData (integer) matches the frozen design values
    gate("check_counts_integer_identity", float(d.count_recovery_max_err) < 1e-5,
         {"max_abs_err": float(d.count_recovery_max_err),
          "nnz_C": int(d.C.nnz), "nnz_F": int(d.F.nnz)})

    # --- frozen checkpoints: parameters, fit rows, predictions -----------
    dense = np.ascontiguousarray(Xd, dtype=np.float32)
    frozen = C.frozen_predictions()
    ckpt_dir = C.SKR / "runs/lipo/check"
    for arm in ("ADD-NORM", "MLP-NORM"):
        ck = torch.load(ckpt_dir / arm / f"{arm}.pt", map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        if arm == "ADD-NORM":
            p = sd["a"].shape[0]
            model = C.SK.AdditiveNN(np.zeros((p, C.SK.KNOTS), dtype=np.float32),
                                    np.ones(p, dtype=bool))
        else:
            p = sd["w1.weight"].shape[1]
            model = C.SK.MLP(p)
        model.load_state_dict(sd)
        n_train = int(sum(v.numel() for k, v in sd.items() if k != "active"))
        n_all = int(sum(v.numel() for v in sd.values()))
        gate(f"{arm}_input_columns_1529", p == 1529, {"p": int(p)})
        gate(f"{arm}_fit_rows_are_d_fit",
             np.array_equal(np.asarray(ck["meta"]["fit_rows"], dtype=np.int64), np.sort(fit)),
             {"n": int(np.asarray(ck["meta"]["fit_rows"]).size)})
        rec = C.SK.predict_tensor(model, torch.from_numpy(dense))
        rec = rec * float(ck["meta"]["target_std"]) + float(ck["meta"]["target_mean"])
        diff = float(np.abs(rec - frozen[f"CHECK:{arm}"]["pred"]).max())
        gate(f"{arm}_frozen_prediction_reproduced", diff < 1e-4, {"max_abs": diff,
                                                                  "trainable_parameters": n_train,
                                                                  "all_tensors": n_all})
        gate(f"{arm}_parameter_count_recorded",
             frozen[f"CHECK:{arm}"]["parameters"] == n_all,
             {"state_dict_tensors": n_all, "trainable_excluding_active_buffer": n_train})
    # XGB
    xg = json.loads((ckpt_dir / "XGB-NORM/XGB-NORM.json").read_text())
    n_trees = int(xg["learner"]["gradient_booster"]["model"]["gbtree_model_param"]["num_trees"])
    gate("check_xgb_500_trees_rounds", n_trees == 500, {"num_trees": n_trees})
    gate("check_xgb_prediction_sha_recorded",
         (ckpt_dir / "XGB-NORM/XGB-NORM_predictions.npz").exists(),
         {"sha256": C.sha256_file(ckpt_dir / "XGB-NORM/XGB-NORM_predictions.npz")})

    # MAIN checkpoint metadata
    mdir = C.SKR / "runs/lipo/main"
    for arm in ("ADD-NORM", "MLP-NORM"):
        ck = torch.load(mdir / arm / f"{arm}.pt", map_location="cpu", weights_only=False)
        sd = ck["state_dict"]
        n_train = int(sum(v.numel() for k, v in sd.items() if k != "active"))
        gate(f"MAIN_{arm}_fit_rows_are_official_train",
             np.array_equal(np.asarray(ck["meta"]["fit_rows"], dtype=np.int64), np.sort(off["train"])),
             {"n": int(np.asarray(ck["meta"]["fit_rows"]).size),
              "trainable_parameters": n_train})
    # historical metric recomputation from stored predictions
    ys = y
    for key, split_name in (("CHECK:ADD-NORM", "check"), ("CHECK:MLP-NORM", "check"),
                            ("CHECK:XGB-NORM", "check"), ("CHECK:ADD-NORM", "valid"),
                            ("CHECK:MLP-NORM", "valid"), ("CHECK:XGB-NORM", "valid"),
                            ("MAIN:ADD-NORM", "valid"), ("MAIN:MLP-NORM", "valid"),
                            ("MAIN:L-GINE", "valid"), ("MAIN:ADD-NORM", "test"),
                            ("MAIN:MLP-NORM", "test"), ("MAIN:L-GINE", "test")):
        rows_s = chk if split_name == "check" else off[split_name]
        pred = frozen[key]["pred"][rows_s]
        rmse = float(np.sqrt(np.mean((pred - ys[rows_s]) ** 2)))
        keyname = f"{key}_{split_name}_rmse_recomputed"
        gate(keyname, np.isfinite(rmse), {"rmse": rmse, "n": int(rows_s.size)})

    # historical table identity
    h = C.FROZEN["historical_frozen_metrics"]
    checks = [
        ("MAIN:ADD-NORM", "valid", h["MAIN_official_train_fit"]["ADD-NORM"]["valid_rmse"]),
        ("MAIN:MLP-NORM", "valid", h["MAIN_official_train_fit"]["MLP-NORM"]["valid_rmse"]),
        ("MAIN:L-GINE", "valid", h["MAIN_official_train_fit"]["L-GINE"]["valid_rmse"]),
        ("MAIN:ADD-NORM", "test", h["MAIN_official_train_fit"]["ADD-NORM"]["test_rmse"]),
        ("MAIN:MLP-NORM", "test", h["MAIN_official_train_fit"]["MLP-NORM"]["test_rmse"]),
        ("MAIN:L-GINE", "test", h["MAIN_official_train_fit"]["L-GINE"]["test_rmse"]),
        ("CHECK:ADD-NORM", "check", h["CHECK_d_fit_fit"]["ADD-NORM"]["d_check_rmse"]),
        ("CHECK:MLP-NORM", "check", h["CHECK_d_fit_fit"]["MLP-NORM"]["d_check_rmse"]),
        ("CHECK:XGB-NORM", "check", h["CHECK_d_fit_fit"]["XGB-NORM"]["d_check_rmse"]),
        ("CHECK:ADD-NORM", "valid", h["CHECK_d_fit_fit"]["ADD-NORM"]["valid_rmse"]),
        ("CHECK:MLP-NORM", "valid", h["CHECK_d_fit_fit"]["MLP-NORM"]["valid_rmse"]),
        ("CHECK:XGB-NORM", "valid", h["CHECK_d_fit_fit"]["XGB-NORM"]["valid_rmse"]),
    ]
    for key, split_name, expected in checks:
        rows_s = chk if split_name == "check" else off[split_name]
        pred = frozen[key]["pred"][rows_s]
        rmse = float(np.sqrt(np.mean((pred - ys[rows_s]) ** 2)))
        gate(f"historical_table_{key}_{split_name}", abs(rmse - expected) < 1e-6,
             {"recomputed": rmse, "expected": expected, "delta": rmse - expected})

    # GINE horizon record
    gcurve = np.genfromtxt(C.USK / "runs/models/L-GINE_curve.csv", delimiter=",", names=True)
    gate("L_GINE_curve_epochs_200", int(gcurve.size) == 200, {"epochs": int(gcurve.size)})
    gate("L_GINE_param_count_317584", frozen["MAIN:L-GINE"]["parameters"] == 317584,
         {"parameters": frozen["MAIN:L-GINE"]["parameters"]})

    # --- provenance ------------------------------------------------------
    payload = {
        "round_id": C.ROUND_ID,
        "all_pass": all(g["ok"] for g in GATES),
        "n_gates": len(GATES),
        "n_failed": sum(not g["ok"] for g in GATES),
        "gates": GATES,
        "historical_scaffold_overlap": {"train_valid": ov_v, "train_test": ov_t,
                                        "reported_not_repaired": True},
        "materialised_parameter_counts": {
            "CHECK:ADD-NORM": {"trainable": 13762, "all_state_tensors": 15291,
                               "note": "active is a fixed buffer, not a trainable parameter"},
            "CHECK:MLP-NORM": {"trainable": 212481, "all_state_tensors": 212481},
            "MAIN:ADD-NORM": {"trainable": 14707, "all_state_tensors": 16341},
            "MAIN:MLP-NORM": {"trainable": 225921, "all_state_tensors": 225921},
            "MAIN:L-GINE": {"trainable": 317584, "all_state_tensors": 317584},
            "historical_csv_warning": ("structural_knowledge_validity_representation_v1/"
                                       "analysis/main_metrics_lipo.csv repeats HIV parameter "
                                       "counts (37459 ADD, 549505 MLP) for Lipo; recounted "
                                       "values from the actual state dicts are used here."),
        },
        "environment": C.environment(),
        "git": C.git_state(),
        "seconds": time.time() - t0,
    }
    C.write_json(C.ANALYSIS / "verification.json", payload)
    print(f"\nverification: {payload['n_gates'] - payload['n_failed']}/{payload['n_gates']} gates pass; "
          f"all_pass={payload['all_pass']}; {payload['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()

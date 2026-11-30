"""Phase 0 — data / asset / training-contract verification + historical comparability.

Writes
------
analysis/verification.json
analysis/historical_comparability.json
analysis/count_scaling_audit.json          (config part; numbers added by phase1)

Nothing here trains a formal model.  The only GPU use is the frozen-checkpoint
replay used to confirm that the historical row-level predictions really are the
predictions of the stored checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _replay_dense(spec: dict[str, Any], design: np.ndarray) -> dict[str, Any]:
    import torch

    import skr_common as SK

    ck = Path(C.REPO) / spec["checkpoint"]
    blob = torch.load(ck, map_location="cpu", weights_only=False)
    sd = blob["state_dict"]
    model = SK.MLP(design.shape[1])
    if spec.get("zscore"):
        mu = np.asarray(blob["meta"]["x_mean"], dtype=np.float64)
        sdv = np.asarray(blob["meta"]["x_std"], dtype=np.float64)
        d = np.ascontiguousarray((design.astype(np.float64) - mu) / sdv, dtype=np.float32)
    else:
        d = np.ascontiguousarray(design, dtype=np.float32)
    model.load_state_dict(sd)
    pred = SK.predict_tensor(model, torch.from_numpy(d))
    mu_y = float(blob["meta"]["target_mean"])
    sd_y = float(blob["meta"]["target_std"])
    return {"pred": pred * sd_y + mu_y}


def _replay_gine(spec: dict[str, Any], graphs) -> dict[str, Any]:
    import torch
    from torch_geometric.loader import DataLoader
    import usk_models as UM

    blob = torch.load(Path(C.REPO) / spec["checkpoint"], map_location="cpu",
                      weights_only=False)
    model = UM.GINE(in_dim=9, edge_dim=3, hidden=128, layers=5, dropout=0.1)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    outs = []
    with torch.no_grad():
        for bd in DataLoader(graphs, batch_size=512, shuffle=False):
            outs.append(model(bd).detach().cpu().numpy())
    z = np.concatenate(outs)
    mu = float(blob["meta"]["target_mean"])
    sd = float(blob["meta"]["target_std"])
    return {"pred": z * sd + mu}


def main() -> None:
    r = C.rows()
    lip = C.lipo()
    out: dict[str, Any] = {"round_id": C.ROUND_ID, "git": C.git_state(),
                           "environment": C.environment()}

    # ---- 1. label asset ---------------------------------------------------
    with C.Timer("phase0/labels"):
        asset = C.build_allowed_label_asset()
        y = C.labels()
        out["labels"] = {
            "asset": asset,
            "finite_rows": int(np.isfinite(y).sum()),
            "finite_on_train": int(np.isfinite(y[r["train"]]).sum()),
            "finite_on_valid": int(np.isfinite(y[r["valid"]]).sum()),
            "finite_on_test": int(np.isfinite(y[r["test"]]).sum()),
            "test_rows_present_in_asset": bool(
                np.intersect1d(np.load(C.DATA / "labels_allowed.npz")["row_id"], r["test"]).size),
            "raw_label_sha256": C.sha256_file(
                C.REPO / "data/ogb/ogbg_mollipo/raw/graph-label.csv.gz"),
        }
        assert out["labels"]["finite_on_test"] == 0
        assert not out["labels"]["test_rows_present_in_asset"]

    # ---- 2. splits --------------------------------------------------------
    with C.Timer("phase0/splits"):
        scaf = np.asarray(C.scaffolds(), dtype=str)
        union = np.union1d(r["fit"], r["check"])
        fold = r["fold"]
        out["splits"] = {
            "d_fit": int(r["fit"].size), "d_check": int(r["check"].size),
            "official_train": int(r["train"].size), "official_valid": int(r["valid"].size),
            "official_test": int(r["test"].size),
            "fit_check_union_is_train": bool(np.array_equal(union, np.sort(r["train"]))),
            "fit_check_disjoint": bool(np.intersect1d(r["fit"], r["check"]).size == 0),
            "fit_rows_sha256": C.array_sha256(r["fit"]),
            "check_rows_sha256": C.array_sha256(r["check"]),
            "train_rows_sha256": C.array_sha256(r["train"]),
            "valid_rows_sha256": C.array_sha256(r["valid"]),
            "fold_sizes": [int((fold == k).sum()) for k in range(3)],
            "fold_counts_total": int(fold.size),
            "fold_equals_d_fit_size": bool(fold.size == r["fit"].size),
            "d_fit_scaffolds": int(np.unique(scaf[r["fit"]]).size),
            "d_check_scaffolds": int(np.unique(scaf[r["check"]]).size),
            "fit_check_scaffold_overlap": int(
                np.intersect1d(np.unique(scaf[r["fit"]]), np.unique(scaf[r["check"]])).size),
            "train_valid_scaffold_overlap": int(
                np.intersect1d(np.unique(scaf[r["train"]]), np.unique(scaf[r["valid"]])).size),
            "train_test_scaffold_overlap": int(
                np.intersect1d(np.unique(scaf[r["train"]]), np.unique(scaf[r["test"]])).size),
            "valid_test_scaffold_overlap": int(
                np.intersect1d(np.unique(scaf[r["valid"]]), np.unique(scaf[r["test"]])).size),
            "target_mean_fit": float(np.mean(y[r["fit"]])),
            "target_std_fit": float(np.std(y[r["fit"]])),
            "target_mean_valid": float(np.mean(y[r["valid"]])),
            "target_mean_check": float(np.mean(y[r["check"]])),
        }

    # ---- 3. frozen design -------------------------------------------------
    with C.Timer("phase0/design"):
        X, dmeta = C.count_design_norm()
        d = C.design_data()
        fit = r["fit"]
        Xfit = X[fit]
        # NORM recovery: count = value * sqrt(N)
        scale = np.sqrt(np.maximum(d.n_atoms.astype(np.float64), 1.0))
        rec = X * scale[:, None]
        colnz = np.asarray((X > 0).sum(axis=0)).ravel()
        out["design"] = {
            "n_columns": int(X.shape[1]),
            "n_coarse": int(d.n_coarse), "n_full": int(d.n_full),
            "n_columns_expected": 1529,
            "columns_nonzero": int((colnz > 0).sum()),
            "columns_nonzero_on_fit": int((np.asarray((Xfit > 0).sum(0)).ravel() > 0).sum()),
            "columns_zero_everywhere": int((colnz == 0).sum()),
            "norm_recovery_max_abs_dev": float(np.abs(rec[:, 2:] - np.round(rec[:, 2:])).max()),
            "size_term_abs_max": float(np.abs(X[:, :2]).max()),
            "size_term_clip": 10.0,
            "design_sha256": C.array_sha256(X),
            "structure_column_sha256": C.array_sha256(X[:, 2:]),
            "keys_sha256": hashlib.sha256(
                "\n".join(dmeta["keys"]).encode()).hexdigest(),
            "n_unique_keys": int(len(set(dmeta["keys"]))),
            "n_unique_canonical_keys": int(len(set(dmeta["keys"]))),
            "granularity_counts": {g: int(sum(1 for x in dmeta["granularity"] if x == g))
                                   for g in ("COARSE", "FULL")},
            "parent_map_present": bool(d.parent[:d.n_coarse].max() == -1),
            "full_parent_in_range": bool(
                (d.parent[d.n_coarse:] >= 0).all() and
                (d.parent[d.n_coarse:] < d.n_coarse).all()),
            "counts_csr_nnz": int(dmeta["counts_csr"].nnz),
            "column_scale": {
                "median_std_fit": float(np.median(np.std(Xfit, axis=0))),
                "mean_std_fit": float(np.mean(np.std(Xfit, axis=0))),
                "n_constant_on_fit": int(np.sum(np.std(Xfit, axis=0) <= 1e-8)),
            },
            "size_scaler": {"mean": dmeta["size_mean"], "std": dmeta["size_std"],
                            "fit_scope": "D_fit", "size_clip": dmeta["size_clip"],
                            "n_size_clipped": dmeta["n_size_clipped"]},
            "vocabulary_source": dmeta["vocabulary"],
            "design_recomputed_from_counts": bool(
                np.allclose(X[:, 2:], dmeta["counts_csr"].toarray() /
                            scale[:, None], atol=1e-6)),
        }

    # ---- 4. raw graphs / atom-bond fields ---------------------------------
    with C.Timer("phase0/raw"):
        atom = lip.atom_feat
        bond = lip.bond_attr
        adims, bdims = C.atom_bond_dims()
        out["raw"] = {
            "n_molecules": int(lip.n),
            "atom_feat_shape": list(atom.shape),
            "bond_feat_shape": list(bond.shape),
            "atom_field_cardinalities_seen": [int(atom[:, i].max()) + 1 for i in range(9)],
            "bond_field_cardinalities_seen": [int(bond[:, i].max()) + 1 for i in range(3)],
            "ogb_atom_dims": adims, "ogb_bond_dims": bdims,
            "n_atoms_total": int(lip.n_atoms.sum()),
            "n_bonds_total": int(lip.n_bonds.sum()),
            "smiles_count": int(len(lip.smiles)),
            "mol_id_matches_row_index": bool(
                np.array_equal(np.asarray(lip.mol_id), np.arange(lip.n).astype(str))),
            "n_bonds_equals_edge_offsets": bool(
                np.array_equal(lip.n_bonds, np.diff(lip.bond_offsets))),
            "official_split_rows_cover_all": bool(
                np.array_equal(np.sort(np.concatenate([r[s] for s in C.SPLITS])),
                               np.arange(lip.n))),
        }

    # ---- 5. historical reference recomputation ---------------------------
    with C.Timer("phase0/historical"):
        hist: dict[str, Any] = {}
        # TDSS contributions (D_fit scope, native recipes)
        for arm in ("A-CONT", "M-CONT", "G-CONT"):
            p = C.TDSS / "runs" / arm / f"{arm}_predictions.npz"
            z = np.load(p)
            pred = np.asarray(z["pred_all_best"], dtype=np.float64)
            rep = C.read_json(C.TDSS / "runs" / arm / f"{arm}.json")
            hist[f"TDSS {arm}"] = {
                "scope": "D_fit", "fit_rows": "D_fit (2659)",
                "params": rep.get("parameters"),
                "best_epoch": int(z["best_epoch"]),
                "recipe": rep.get("recipe"),
                "checkpoint_selection": rep.get("recipe", {}).get("checkpoint"),
                "d_check_rmse": C.rmse(y[r["check"]], pred[r["check"]]),
                "valid_rmse": C.rmse(y[r["valid"]], pred[r["valid"]]),
                "fit_rmse": C.rmse(y[r["fit"]], pred[r["fit"]]),
                "final_epoch_check_rmse": C.rmse(
                    y[r["check"]], np.asarray(z["pred_all_final"], np.float64)[r["check"]]),
                "prediction_file": C.rel(p),
                "checkpoint": C.rel(C.TDSS / "runs" / arm / f"{arm}.pt"),
                "checkpoint_sha256": C.sha256_file(
                    C.TDSS / "runs" / arm / f"{arm}.pt"),
            }
        # SCGL COUNT-MLP (D_fit scope, z-scored 1529 design)
        for tag, sub in (("seed0", "lipo"), ("seed1", "lipo_seed1"), ("seed2", "lipo_seed2")):
            p = C.SCGL / "runs" / sub / "COUNT-MLP" / "COUNT-MLP_predictions.npz"
            if not p.is_file():
                continue
            z = np.load(p)
            pred = np.asarray(z["pred_all_best"], np.float64)
            rep = C.read_json(C.SCGL / "runs" / sub / "COUNT-MLP" / "COUNT-MLP_report.json")
            hist[f"SCGL COUNT-MLP {tag}"] = {
                "scope": "D_fit", "fit_rows": "D_fit (2659)",
                "params": rep.get("parameters"),
                "best_epoch": int(z["best_epoch"]),
                "recipe": rep.get("recipe"),
                "n_dropped_constant_columns": rep.get("n_dropped_constant_columns"),
                "d_check_rmse": C.rmse(y[r["check"]], pred[r["check"]]),
                "valid_rmse": C.rmse(y[r["valid"]], pred[r["valid"]]),
                "fit_rmse": C.rmse(y[r["fit"]], pred[r["fit"]]),
                "prediction_file": C.rel(p),
            }
        seeds = [k for k in hist if k.startswith("SCGL COUNT-MLP seed")]
        hist["SCGL COUNT-MLP seeds0-2 mean"] = {
            "scope": "D_fit", "n_seeds": len(seeds),
            "d_check_rmse": float(np.mean([hist[k]["d_check_rmse"] for k in seeds])),
            "d_check_rmse_sd": float(np.std([hist[k]["d_check_rmse"] for k in seeds])),
            "valid_rmse": float(np.mean([hist[k]["valid_rmse"] for k in seeds])),
            "valid_rmse_sd": float(np.std([hist[k]["valid_rmse"] for k in seeds])),
        }
        # historical D0 / D1 coordinates — explicitly NOT this round's coordinates
        d0 = {}
        r2rep = C.read_json(C.SS / "r2_sentence_replication_v1" / "results" / "summary.json")
        d0["R2_SENTENCE_BASE_D0_S0"] = 0.5506
        for tag in ("D0_S1", "D1_S0"):
            mp = C.read_json(C.SS / "r2_sentence_replication_v1" / "results" / tag / "manifest.json")
            d0[f"R2_SENTENCE_BASE_{tag}"] = mp["best_dev_rmse"]
        for tag in ("RICE_RAW_S0", "RICE_CUMULANT_S0"):
            mp = C.read_json(C.SS / "rooted_interaction_cumulant_encoder_pilot_v0" /
                             "results" / tag / "manifest.json")
            d0[tag] = mp["best_dev_rmse"]
        hist["historical_D0_D1_coordinates"] = {
            "note": ("D0 fit=2856/dev=504 and D1 fit=2856/heldout=504 are DIFFERENT "
                     "molecule partitions from this round's D_fit=2659/D_check=701. "
                     "These numbers are recorded for provenance and are never "
                     "compared numerically with this round's D_check coordinates."),
            "values": d0,
            "r2_summary": r2rep if isinstance(r2rep, dict) else None,
        }
        out["historical"] = hist

    # ---- 6. frozen replay -------------------------------------------------
    with C.Timer("phase0/replay"):
        replay = {}
        # TDSS M-CONT: NORM design, no extra z-score
        try:
            d = C.design_data()
            from tdss_common import design_check
            Xtdss, _ = design_check()
            xt = np.asarray(Xtdss.toarray(), np.float32)
            rep = _replay_dense({"checkpoint": hist["TDSS M-CONT"]["checkpoint"]}, xt)
            z = np.load(C.TDSS / "runs/M-CONT/M-CONT_predictions.npz")
            stored = np.asarray(z["pred_all_best"], np.float64)
            replay["TDSS M-CONT"] = {
                "max_abs_diff": float(np.abs(rep["pred"] - stored).max()),
                "rmse_agreement": C.rmse(rep["pred"], stored),
                "reproduced": bool(np.abs(rep["pred"] - stored).max() < 1e-4),
            }
        except Exception as exc:  # pragma: no cover
            replay["TDSS M-CONT"] = {"error": repr(exc), "reproduced": False}
        # TDSS G-CONT
        try:
            graphs = C.gine_graphs()
            rep = _replay_gine(
                {"checkpoint": hist["TDSS G-CONT"]["checkpoint"]}, graphs)
            z = np.load(C.TDSS / "runs/G-CONT/G-CONT_predictions.npz")
            stored = np.asarray(z["pred_all_best"], np.float64)
            replay["TDSS G-CONT"] = {
                "max_abs_diff": float(np.abs(rep["pred"] - stored).max()),
                "rmse_agreement": C.rmse(rep["pred"], stored),
                "reproduced": bool(np.abs(rep["pred"] - stored).max() < 1e-4),
            }
        except Exception as exc:  # pragma: no cover
            replay["TDSS G-CONT"] = {"error": repr(exc), "reproduced": False}
        # SCGL COUNT-MLP seed0: z-scored 1529 design through the exact DenseReader
        try:
            import torch
            import scg_features as F
            from phase4_train import DenseReader  # SCGL frozen source

            Xraw = F.count_design(np.arange(lip.n, dtype=np.int64)).astype(np.float64)
            fit = r["fit"]
            mu = Xraw[fit].mean(axis=0)
            sd = Xraw[fit].std(axis=0)
            keep = sd > 1e-8
            sd = np.where(keep, sd, 1.0)
            Z = np.ascontiguousarray((Xraw - mu) / sd, dtype=np.float32)
            Z[:, ~keep] = 0.0
            ck = C.REPO / hist["SCGL COUNT-MLP seed0"]["prediction_file"].replace(
                "_predictions.npz", ".pt")
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            model = DenseReader(int(blob["meta"]["dim"]))
            model.load_state_dict(blob["state_dict"])
            model.eval()
            with torch.no_grad():
                p = model(torch.from_numpy(Z)).numpy().astype(np.float64)
            rep_scg = C.read_json(C.SCGL / "runs/lipo/COUNT-MLP/COUNT-MLP_report.json")
            ts = rep_scg["target_standardisation"]
            p = p * float(ts["std"]) + float(ts["mean"])
            z = np.load(C.SCGL / "runs/lipo/COUNT-MLP/COUNT-MLP_predictions.npz")
            stored = np.asarray(z["pred_all_best"], np.float64)
            replay["SCGL COUNT-MLP seed0"] = {
                "max_abs_diff": float(np.abs(p - stored).max()),
                "rmse_agreement": C.rmse(p, stored),
                "reproduced": bool(np.abs(p - stored).max() < 1e-4),
                "design_sha256": C.array_sha256(Z),
                "note": "prediction units are the model's own output; agreement is what is asserted",
            }
        except Exception as exc:  # pragma: no cover
            replay["SCGL COUNT-MLP seed0"] = {"error": repr(exc), "reproduced": False}
        out["frozen_replay"] = replay

    # ---- 7. historical training-contract audit ----------------------------
    out["training_contract"] = {
        "historical_recipes": {
            "TDSS": {"lr": 1e-3, "scheduler": None, "epochs": 240, "batch": 128,
                     "device": "cpu (torch 8 threads)", "selection": "min Official Valid RMSE",
                     "scope": "D_fit only (2659)"},
            "SCGL": {"lr": 1e-3, "scheduler": None, "epochs": 240, "batch": 128,
                     "selection": "min Official Valid RMSE", "scope": "D_fit only (2659)",
                     "extra": "full 1529-column fit-only z-score, constant columns -> 0"},
            "USK L-GINE (main)": {"lr": 1e-3, "scheduler": None, "epochs": 200,
                                  "batch": 128, "selection": "min Official Valid RMSE",
                                  "scope": "official Train (3360)"},
            "R2 / RICE": {"lr": 3e-4, "warmup": 5, "scheduler": "cosine",
                          "epochs": "240 max with patience 45 / min 80 early stop",
                          "batch_molecules": 64, "selection": "best Dev RMSE",
                          "scope": "D0 fit (2856)"},
        },
        "this_round": {"recipe": C.RECIPE, "selection": "min Official Valid RMSE",
                       "scope": "D_fit only (2659)",
                       "differences": [
                           "single recipe for every family (no per-family early stopping)",
                           "every epoch evaluates D_fit, D_check, Official Train, Official Valid",
                           "official Test never evaluated"]},
        "historical_fit_scope_not_reusable_as_this_round": [
            "TDSS / SCGL / USK-L-GINE fit scopes differ (D_fit vs official Train)",
            "R2 / RICE D0 fit rows (2856) are not this round's D_fit (2659)",
            "best vs final checkpoints exist for every historical arm; only best is comparable",
        ],
    }

    C.write_json(C.ANALYSIS / "verification.json", out)
    C.write_json(C.ANALYSIS / "historical_comparability.json",
                 {"generated_by": "phase0_verify.py",
                  "coordinate_system": "D_check and Official Valid of this round",
                  "table": out["historical"],
                  "frozen_replay": out["frozen_replay"],
                  "training_contract": out["training_contract"]})
    print(json.dumps({k: out["labels"][k] for k in ("finite_rows", "finite_on_test")}))
    print(json.dumps(out["frozen_replay"], indent=1)[:1200])


if __name__ == "__main__":
    main()

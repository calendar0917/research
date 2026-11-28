"""Model-arm driver for USK-v0 (all formal models, seed 0).

Tasks
-----
``throughput``   one-epoch timing probe per arm (no results are reported from it)
``hiv-diag``     three D_fit scaffold-fold ADD diagnostics (fixed 7 epochs, no selection)
``hiv-fitvocab`` ADD on D_fit with the D_fit-only vocabulary, checked on D_check
``hiv-gine``     plain GINE reference on official Train (100 epochs)
``lipo-main``    L-ADD, L-JOINT and the plain GINE reference on official Train
``lipo-diag``    three D_fit scaffold-fold ADD diagnostics + D_fit-only-vocabulary ADD
``lipo-xgb``     L-XGB with the historical XGB-ALL recipe (CPU)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

import usk_common as K
import usk_models as M


def _internal() -> dict:
    return dict(np.load(K.DATA / "internal_splits.npz"))


def _out(name: str) -> Path:
    return K.RUNS / name


def hiv_diag(replicate_of: str = "add") -> None:
    internal = _internal()
    hiv = K.HIV()
    X, meta = M.hiv_design(fit_vocab=False)
    fit = np.asarray(internal["hiv_fit"])
    folds = np.asarray(internal["hiv_fold"])
    check = np.asarray(internal["hiv_check"])
    for k in range(3):
        holdout = fit[folds == k]
        train_k = fit[folds != k]
        rows = {"train": train_k, "valid": np.sort(holdout), "test": check}
        p = M.train_additive("hiv", f"H-DIAG-FOLD{k}", X, hiv.y, rows, epochs=7,
                             fit_rows=train_k, out_dir=_out("diag"),
                             select_best=False,
                             source="FROZEN_VOCAB_TRANSDUCTIVE_DIAGNOSTIC",
                             extra_meta={"diagnostic": "scaffold fold sensitivity",
                                         "holdout_rows": int(holdout.size),
                                         "vocabulary": meta["vocabulary"]})
    K.write_json(K.ANALYSIS / "diag_hiv.json",
                 {"folds": 3, "epochs": 7, "vocabulary": meta["vocabulary"],
                  "n_columns": int(X.shape[1]),
                  "fold_rows": [int((folds == k).sum()) for k in range(3)]})


def hiv_diag_mlp(epochs: int = 7) -> None:
    """Plain MLP on the same frozen design, D_fit only, fixed epochs (out-of-sample check)."""
    internal = _internal()
    hiv = K.HIV()
    X, meta = M.hiv_design(fit_vocab=False)
    fit = np.asarray(internal["hiv_fit"])
    check = np.asarray(internal["hiv_check"])
    rows = {"train": fit, "valid": np.sort(check), "test": hiv.rows["test"]}
    M.train_mlp("hiv", "H-DIAG-MLP", X, hiv.y, rows, epochs=epochs, fit_rows=fit,
                out_dir=_out("diag"))


def lipo_diag_joint(epochs: int = 120) -> None:
    internal = _internal()
    lipo = K.Lipo()
    fit = np.asarray(internal["lipo_fit"])
    check = np.asarray(internal["lipo_check"])
    X, meta = M.lipo_design(fit_rows=fit)
    rows = {"train": fit, "valid": np.sort(check), "test": lipo.rows["test"]}
    M.train_additive  # keep import used
    M.train_mlp("lipo", "L-DIAG-JOINT", X, lipo.y, rows, epochs=epochs, fit_rows=fit,
                out_dir=_out("diag"))


def hiv_fitvocab() -> None:
    internal = _internal()
    hiv = K.HIV()
    X, meta = M.hiv_design(fit_vocab=True)
    fit = np.asarray(internal["hiv_fit"])
    check = np.asarray(internal["hiv_check"])
    rows = {"train": fit, "valid": np.sort(check), "test": hiv.rows["test"]}
    M.train_additive("hiv", "H-FITVOCAB", X, hiv.y, rows, epochs=7, fit_rows=fit,
                     out_dir=_out("diag"), select_best=False,
                     source="D_fit-only vocabulary",
                     extra_meta={"diagnostic": "D_check check without Train-transductive vocab",
                                 "vocabulary": meta["vocabulary"],
                                 "n_coarse": meta["n_coarse"], "n_full": meta["n_full"]})


def hiv_gine(epochs: int) -> None:
    hiv = K.HIV()
    graphs = ogb_graphs("hiv")
    X = sp.csr_matrix((hiv.n, 1))
    M.train_gine("hiv", "H-GINE", X, hiv.y, hiv.rows, epochs=epochs,
                 fit_rows=hiv.rows["train"], out_dir=_out("models"), graphs=graphs)


def lipo_main(epochs_add: int = M.EPOCHS_LIPO, epochs_gine: int = 200) -> None:
    lipo = K.Lipo()
    X, meta = M.lipo_design()
    tr = lipo.rows["train"]
    M.train_additive("lipo", "L-ADD", X, lipo.y, lipo.rows, epochs=epochs_add, fit_rows=tr,
                     out_dir=_out("models"), source="USK-v0", extra_meta={"design": meta})
    M.train_mlp("lipo", "L-JOINT", X, lipo.y, lipo.rows, epochs=epochs_add, fit_rows=tr,
                out_dir=_out("models"))
    graphs = ogb_graphs("lipo")
    M.train_gine("lipo", "L-GINE", X, lipo.y, lipo.rows, epochs=epochs_gine, fit_rows=tr,
                 out_dir=_out("models"), graphs=graphs)


def lipo_gine(epochs_gine: int = 200) -> None:
    lipo = K.Lipo()
    X, meta = M.lipo_design()
    graphs = ogb_graphs("lipo")
    M.train_gine("lipo", "L-GINE", X, lipo.y, lipo.rows, epochs=epochs_gine,
                 fit_rows=lipo.rows["train"], out_dir=_out("models"), graphs=graphs)


def lipo_diag(epochs_add: int = 120) -> None:
    internal = _internal()
    lipo = K.Lipo()
    fit = np.asarray(internal["lipo_fit"])
    folds = np.asarray(internal["lipo_fold"])
    check = np.asarray(internal["lipo_check"])
    X, meta = M.lipo_design(fit_rows=fit)
    for k in range(3):
        holdout = fit[folds == k]
        train_k = fit[folds != k]
        rows = {"train": train_k, "valid": np.sort(holdout), "test": check}
        M.train_additive("lipo", f"L-DIAG-FOLD{k}", X, lipo.y, rows, epochs=epochs_add,
                         fit_rows=train_k, out_dir=_out("diag"), select_best=False,
                         source="FROZEN_VOCAB_TRANSDUCTIVE_DIAGNOSTIC",
                         extra_meta={"diagnostic": "scaffold fold sensitivity"})
    Xf, metaf = M.lipo_design(fit_vocab=True, fit_rows=fit)
    rows = {"train": fit, "valid": np.sort(check), "test": lipo.rows["test"]}
    M.train_additive("lipo", "L-FITVOCAB", Xf, lipo.y, rows, epochs=epochs_add, fit_rows=fit,
                     out_dir=_out("diag"), select_best=False, source="D_fit-only vocabulary",
                     extra_meta={"diagnostic": "D_check check with D_fit-only vocab",
                                 "vocabulary": metaf["vocabulary"],
                                 "n_coarse": metaf["n_coarse"], "n_full": metaf["n_full"]})
    K.write_json(K.ANALYSIS / "diag_lipo.json",
                 {"folds": 3, "epochs": epochs_add, "n_columns": int(X.shape[1]),
                  "fold_rows": [int((folds == k).sum()) for k in range(3)]})


def lipo_xgb() -> None:
    import xgboost as xgb

    lipo = K.Lipo()
    X, meta = M.lipo_design()
    tr = lipo.rows["train"]
    mu = float(lipo.y[tr].mean())
    sd = float(lipo.y[tr].std())
    params = {"max_depth": 5, "eta": 0.03, "subsample": 0.8, "colsample_bytree": 0.8,
              "lambda": 5, "min_child_weight": 1, "tree_method": "hist", "seed": K.SEED,
              "objective": "reg:squarederror", "verbosity": 0}
    dtrain = xgb.DMatrix(X[tr].toarray(), label=(lipo.y[tr] - mu) / sd)
    t0 = time.perf_counter()
    booster = xgb.train(params, dtrain, num_boost_round=500)
    preds, curve = {}, []
    for s in K.SPLITS:
        p = booster.predict(xgb.DMatrix(X[lipo.rows[s]].toarray())) * sd + mu
        preds[s] = p
    curve = [{"rounds": 500, "valid_rmse": K.reg_metrics(lipo.y[lipo.rows["valid"]],
                                                         preds["valid"])["rmse"]}]
    seconds = time.perf_counter() - t0
    payload = {"round_id": K.ROUND_ID, "arm": "L-XGB", "task": "lipo",
               "architecture": "XGBoost reg:squarederror on the Lipo structural design",
               "recipe": dict(params, num_boost_round=500,
                              target_standardisation={"mean": mu, "std": sd},
                              selection="fixed 500 rounds, no search",
                              selection_reads_test=False),
               "parameters": {"n_boosted_rounds": int(booster.num_boosted_rounds())},
               "seconds": seconds, "best_epoch": 500, "curve": curve,
               "metrics": {s: K.reg_metrics(lipo.y[lipo.rows[s]], preds[s]) for s in K.SPLITS},
               "evidence_label": {"train": "TRAIN", "valid": "VALID",
                                  "test": "EXPOSED_DEVELOPMENT_TEST"},
               "design": meta, "git": K.git_state(), "environment": K.environment()}
    out = _out("models")
    out.mkdir(parents=True, exist_ok=True)
    booster.save_model(str(out / "L-XGB.json"))
    payload["checkpoint"] = {"path": K.rel(out / "L-XGB.json"),
                             "sha256": K.sha256_file(out / "L-XGB.json")}
    np.savez_compressed(out / "L-XGB_predictions.npz",
                        **{f"pred_{s}": preds[s] for s in K.SPLITS},
                        rows_train=lipo.rows["train"], rows_valid=lipo.rows["valid"],
                        rows_test=lipo.rows["test"], arm="L-XGB")
    K.write_json(K.ANALYSIS / "model_reports" / "L-XGB.json", payload)
    print(f"[lipo-xgb] {payload['metrics']} ({seconds:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# graph objects
# ---------------------------------------------------------------------------


def ogb_graphs(dataset: str) -> list:
    """OGB-style PyG graphs with the raw 9 atom / 3 bond categorical columns.

    Physical bonds are read once and then used as *both* directions, because a GINE
    layer needs a symmetric neighbourhood for the mean-pooled readout to be well
    defined.  Bond attributes are identical in both directions.
    """
    import gzip

    import pandas as pd
    import torch
    from torch_geometric.data import Data

    if dataset == "hiv":
        root = K.HIV_OGB_RAW
        num_nodes = np.loadtxt(gzip.open(root / "raw" / "num-node-list.csv.gz", "rt"),
                               dtype=np.int64)
        num_edges = np.loadtxt(gzip.open(root / "raw" / "num-edge-list.csv.gz", "rt"),
                               dtype=np.int64)
        with gzip.open(root / "raw" / "node-feat.csv.gz", "rt") as fh:
            node_feat = pd.read_csv(fh, header=None).values.astype(np.int64)
        with gzip.open(root / "raw" / "edge.csv.gz", "rt") as fh:
            edge = pd.read_csv(fh, header=None).values.astype(np.int64)
        with gzip.open(root / "raw" / "edge-feat.csv.gz", "rt") as fh:
            edge_feat = pd.read_csv(fh, header=None).values.astype(np.int64)
        a_off = np.zeros(num_nodes.size + 1, dtype=np.int64)
        np.cumsum(num_nodes, out=a_off[1:])
        e_off = np.zeros(num_edges.size + 1, dtype=np.int64)
        np.cumsum(num_edges, out=e_off[1:])
    else:
        lipo = K.Lipo()
        num_nodes = lipo.n_atoms.astype(np.int64)
        node_feat = lipo.atom_feat.astype(np.int64)
        a_off = np.zeros(num_nodes.size + 1, dtype=np.int64)
        np.cumsum(num_nodes, out=a_off[1:])
    out = []
    for g in range(num_nodes.size):
        x = torch.from_numpy(node_feat[a_off[g]:a_off[g + 1]]).long()
        if dataset == "hiv":
            src = edge[e_off[g]:e_off[g + 1], 0]
            dst = edge[e_off[g]:e_off[g + 1], 1]
            ef = edge_feat[e_off[g]:e_off[g + 1]]
        else:
            lo, hi = int(lipo.bond_offsets[g]), int(lipo.bond_offsets[g + 1])
            src = lipo.bond_u[lo:hi].astype(np.int64)
            dst = lipo.bond_v[lo:hi].astype(np.int64)
            ef = lipo.bond_attr[lo:hi].astype(np.int64)
        ei = np.concatenate([np.stack([src, dst], axis=1), np.stack([dst, src], axis=1)], axis=0)
        ea = np.concatenate([ef, ef], axis=0)
        out.append(Data(x=x, edge_index=torch.from_numpy(ei.T.copy()).long(),
                        edge_attr=torch.from_numpy(ea).long()))
    return out


def throughput() -> None:
    """One-epoch timings (with full three-split evaluation) for budget planning."""
    out = {}
    hiv = K.HIV()
    Xh, _ = M.hiv_design(fit_vocab=False)
    t0 = time.perf_counter()
    M.train_additive("hiv", "T-HIV-ADD", Xh, hiv.y, hiv.rows, epochs=1,
                     fit_rows=hiv.rows["train"], out_dir=_out("probe"))
    out["hiv_add_1ep_seconds"] = time.perf_counter() - t0
    lipo = K.Lipo()
    Xl, _ = M.lipo_design()
    t0 = time.perf_counter()
    M.train_additive("lipo", "T-LIPO-ADD", Xl, lipo.y, lipo.rows, epochs=1,
                     fit_rows=lipo.rows["train"], out_dir=_out("probe"))
    out["lipo_add_1ep_seconds"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    M.train_mlp("lipo", "T-LIPO-JOINT", Xl, lipo.y, lipo.rows, epochs=1,
                fit_rows=lipo.rows["train"], out_dir=_out("probe"))
    out["lipo_joint_1ep_seconds"] = time.perf_counter() - t0
    g = ogb_graphs("lipo")
    t0 = time.perf_counter()
    M.train_gine("lipo", "T-LIPO-GINE", Xl, lipo.y, lipo.rows, epochs=1,
                 fit_rows=lipo.rows["train"], out_dir=_out("probe"), graphs=g)
    out["lipo_gine_1ep_seconds"] = time.perf_counter() - t0
    gh = ogb_graphs("hiv")
    t0 = time.perf_counter()
    M.train_gine("hiv", "T-HIV-GINE", Xh, hiv.y, hiv.rows, epochs=1,
                 fit_rows=hiv.rows["train"], out_dir=_out("probe"), graphs=gh)
    out["hiv_gine_1ep_seconds"] = time.perf_counter() - t0
    K.write_json(K.ANALYSIS / "throughput.json", out)
    print(f"[throughput] {out}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True,
                    choices=("throughput", "hiv-diag", "hiv-fitvocab", "hiv-gine",
                             "lipo-main", "lipo-gine", "lipo-diag", "lipo-xgb",
                             "hiv-diag-mlp", "lipo-diag-joint"))
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--epochs-gine", type=int, default=200)
    args = ap.parse_args()
    K.RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if args.task == "throughput":
        throughput()
    elif args.task == "hiv-diag":
        hiv_diag()
    elif args.task == "hiv-diag-mlp":
        hiv_diag_mlp(args.epochs or 7)
    elif args.task == "lipo-diag-joint":
        lipo_diag_joint(args.epochs or 120)
    elif args.task == "hiv-fitvocab":
        hiv_fitvocab()
    elif args.task == "hiv-gine":
        hiv_gine(args.epochs or 100)
    elif args.task == "lipo-gine":
        lipo_gine(args.epochs_gine)
    elif args.task == "lipo-main":
        lipo_main(args.epochs or M.EPOCHS_LIPO, args.epochs_gine)
    elif args.task == "lipo-diag":
        lipo_diag(args.epochs or 120)
    elif args.task == "lipo-xgb":
        lipo_xgb()
    print(f"[done] {args.task} {time.perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

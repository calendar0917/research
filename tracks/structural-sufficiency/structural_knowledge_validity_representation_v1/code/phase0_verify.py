"""Phase 0 — asset identity, exact integer counts, design identity, frozen predictions."""

from __future__ import annotations

import gzip
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skr_common as K


def gate(name: str, ok: bool, detail) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail}


def main() -> None:
    gates: list[dict] = []
    hiv = K.U.HIV()
    lipo = K.U.Lipo()
    raw_root = Path(K.REPO) / "data" / "ogb" / "ogbg_molhiv"

    # ---- official HIV identity ------------------------------------------
    y = np.loadtxt(gzip.open(raw_root / "raw" / "graph-label.csv.gz", "rt"), dtype=np.float64)
    gates.append(gate("hiv_labels_match_ogb_raw", np.array_equal(hiv.y.astype(np.float64), y),
                      {"n": int(y.size), "pos": int(y.sum())}))
    for s in K.U.SPLITS:
        idx = np.loadtxt(gzip.open(raw_root / "split" / "scaffold" / f"{s}.csv.gz", "rt"),
                         dtype=np.int64)
        gates.append(gate(f"hiv_split_{s}_match", np.array_equal(hiv.rows[s], idx),
                          {"n": int(idx.size)}))
    raw = np.load(K.U.HIV_RAW)
    n_atoms_raw = np.diff(raw["atom_ptr"]).astype(np.int64)
    n_bonds_raw = (np.diff(raw["bond_ptr"]) // 2).astype(np.int64)
    gates.append(gate("hiv_atom_count_identity", np.array_equal(n_atoms_raw, hiv.n_atoms),
                      {"max_abs": int(np.abs(n_atoms_raw - hiv.n_atoms).max())}))
    gates.append(gate("hiv_physical_bond_count_identity", np.array_equal(n_bonds_raw, hiv.n_bonds),
                      {"max_abs": int(np.abs(n_bonds_raw - hiv.n_bonds).max())}))
    gates.append(gate("hiv_smiles_identity_n", int(raw["smiles"].size) == hiv.n,
                      {"n_smiles": int(raw["smiles"].size)}))

    # ---- official Lipo identity ----------------------------------------
    root = Path(K.U.LIPO_OGB)
    lab = np.loadtxt(gzip.open(root / "raw" / "graph-label.csv.gz", "rt"), dtype=np.float64)
    nodes = np.loadtxt(gzip.open(root / "raw" / "num-node-list.csv.gz", "rt"), dtype=np.int64)
    edges = np.loadtxt(gzip.open(root / "raw" / "num-edge-list.csv.gz", "rt"), dtype=np.int64)
    gates.append(gate("lipo_labels_match_ogb_raw", np.allclose(lipo.y, lab, atol=1e-12),
                      {"n": int(lab.size)}))
    gates.append(gate("lipo_atom_count_identity", np.array_equal(lipo.n_atoms, nodes),
                      {"max_abs": int(np.abs(lipo.n_atoms - nodes).max())}))
    gates.append(gate("lipo_bond_count_identity", np.array_equal(lipo.n_bonds, edges),
                      {"max_abs": int(np.abs(lipo.n_bonds - edges).max())}))
    for s in K.U.SPLITS:
        idx = np.loadtxt(gzip.open(root / "split" / "scaffold" / f"{s}.csv.gz", "rt"),
                         dtype=np.int64)
        gates.append(gate(f"lipo_split_{s}_match", np.array_equal(lipo.rows[s], idx),
                          {"n": int(idx.size)}))

    # ---- integer counts / sparse semantics ------------------------------
    for dataset in ("hiv", "lipo"):
        for scope in ("main", "check"):
            ds = K.data(dataset, scope)
            for name, M in (("C", ds.C), ("F", ds.F)):
                data = M.data
                gates.append(gate(f"{dataset}_{scope}_{name}_integer_counts",
                                  data.dtype.kind in "iu" and data.min() >= 0
                                  and np.array_equal(data, np.round(data)),
                                  {"min": int(data.min()), "max": int(data.max()),
                                   "recovery_max_abs_err": ds.count_recovery_max_err}))
                gates.append(gate(f"{dataset}_{scope}_{name}_no_explicit_zero",
                                  bool(np.all(data > 0)), {"n": int(data.size)}))
                gates.append(gate(f"{dataset}_{scope}_{name}_canonical_csr",
                                  M.has_canonical_format,
                                  {"nnz": int(M.nnz), "shape": list(M.shape)}))
            # NORM design must equal count/sqrt(N) recovered exactly, RAW count/sqrt(Nref)
            fit = (ds.rows["train"] if scope == "main" else K.internal()[f"{dataset}_fit"])
            Xn, mn = ds.design("NORM", fit)
            Xr, mr = ds.design("RAW", fit)
            cn = sp.hstack([ds.C, ds.F], format="csr").astype(np.float64)
            n = np.sqrt(np.maximum(ds.n_atoms.astype(np.float64), 1.0))
            rec = sp.diags(n) @ Xn[:, 2:]
            err = abs(rec - cn).max() if cn.nnz else 0.0
            gates.append(gate(f"{dataset}_{scope}_norm_times_sqrtN_is_count", err < 1e-8,
                              {"max_abs_err": float(err), "n_ref": mr["n_ref"]}))
            rec_raw = Xr[:, 2:] * np.sqrt(mr["n_ref"])
            err_raw = abs(rec_raw - cn).max() if cn.nnz else 0.0
            gates.append(gate(f"{dataset}_{scope}_raw_times_sqrtNref_is_count",
                              err_raw < 1e-8, {"max_abs_err": float(err_raw)}))
            gates.append(gate(f"{dataset}_{scope}_same_nonzero_pattern",
                              np.array_equal(Xn[:, 2:].tocoo().col, Xr[:, 2:].tocoo().col)
                              and np.array_equal(Xn[:, 2:].tocoo().row, Xr[:, 2:].tocoo().row),
                              {"nnz": int(Xn[:, 2:].nnz)}))
            # parent map and containment
            parent = ds.parent
            ok_parent = bool(np.all(parent >= -1) and np.all(parent < ds.n_coarse))
            gates.append(gate(f"{dataset}_{scope}_parent_index_valid", ok_parent,
                              {"n_full": int(ds.n_full),
                               "n_mapped": int((parent >= 0).sum())}))
            Pm = ds.structure_counts()
            full = Pm[:, ds.n_coarse:]
            par = Pm[:, parent[parent >= 0]]
            ok_contain = bool(np.all((full - par).data <= 0))
            gates.append(gate(f"{dataset}_{scope}_full_count_le_parent_count", ok_contain,
                              {"max_violation": float(max(0.0, (full - par).max()))}))

    # ---- frozen model prediction reproduction --------------------------
    X, meta = K.data("hiv", "main").design("NORM", hiv.rows["train"])
    blob = torch.load(K.SFL / "analysis" / "models" / "H-NN-ADD_best.pt",
                      map_location="cpu", weights_only=False)
    sd = blob["state_dict"]
    model = K.AdditiveNN(np.asarray(sd["t"]), np.asarray(sd["active"]) > 0)
    model.load_state_dict(sd)
    model.eval()
    xt = torch.from_numpy(np.ascontiguousarray(X.toarray(), dtype=np.float32))
    with torch.no_grad():
        z = model(xt).numpy()
    stored = np.load(K.SFL / "analysis" / "predictions" / "H-NN-ADD.npz")
    errs = {s: float(np.abs(z[hiv.rows[s]] - stored[f"pred_{s}"]).max()) for s in K.U.SPLITS}
    gates.append(gate("frozen_add_nn_reproduced", max(errs.values()) < 1e-5,
                      {"max_abs_by_split": errs,
                       "valid_auc": K.U.roc_auc(hiv.y[hiv.rows["valid"]],
                                                z[hiv.rows["valid"]])}))
    fp = K.U.FrozenPreds()
    for name in fp.sources:
        try:
            zz = fp.logit(name)
            ok = np.isfinite(zz).all()
            gates.append(gate(f"frozen_pred_{name}_finite", ok,
                              {"min": float(np.nanmin(zz)), "max": float(np.nanmax(zz))}))
        except Exception as exc:
            gates.append(gate(f"frozen_pred_{name}_finite", False, {"error": str(exc)}))

    # ---- row-id identity of new/eval artefacts -------------------------
    internal = K.internal()
    for dataset in ("hiv", "lipo"):
        ds = K.data(dataset, "main")
        fit = internal[f"{dataset}_fit"]
        check = internal[f"{dataset}_check"]
        gates.append(gate(f"{dataset}_d_fit_disjoint_from_check",
                          len(set(fit.tolist()) & set(check.tolist())) == 0,
                          {"n_fit": int(fit.size), "n_check": int(check.size)}))
        gates.append(gate(f"{dataset}_d_fit_check_partition_train",
                          set(fit.tolist()) | set(check.tolist()) ==
                          set(ds.rows["train"].tolist()),
                          {"n_train": int(ds.rows["train"].size)}))
        folds = internal[f"{dataset}_fold"]
        gates.append(gate(f"{dataset}_fold_partition_fit",
                          folds.size == fit.size and set(np.unique(folds).tolist()) == {0, 1, 2},
                          {"counts": np.bincount(folds).tolist()}))

    payload = {"round_id": K.ROUND_ID, "n_gates": len(gates),
               "n_pass": int(sum(g["ok"] for g in gates)),
               "all_pass": bool(all(g["ok"] for g in gates)), "gates": gates}
    K.write_json(K.ANALYSIS / "verification.json", payload)
    print(f"[verify] {payload['n_pass']}/{payload['n_gates']} gates pass", flush=True)
    for g in gates:
        if not g["ok"]:
            print("FAIL", g, flush=True)


if __name__ == "__main__":
    main()

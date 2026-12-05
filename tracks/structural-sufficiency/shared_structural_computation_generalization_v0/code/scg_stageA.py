"""Stage A: can the complete real structure space linearly explain the frozen
Teacher's local response on held-out molecules?

CPU-only.  The Teacher cache is read through an explicit Train-only whitelist and
is used *only* as the response of a frozen function; no Teacher quantity is ever
used to train, select or stop a task model.

Fit molecules -> fit; Dev molecules -> evaluate.  Never a random split of one
molecule's atoms.  Standardisation, dictionary, descriptors and ridge strength
are Fit-only.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import lsmr

import scg_common as C
import scg_assets as A
import rs_struct as S

ALPHAS = (0.01, 1.0, 100.0, 1000.0)
TEACHER_KEYS = ("train_z", "train_atom_ptr", "train_row_id", "train_n_atoms",
                "train_atom_row", "schema", "k", "z_sha256")


# ---------------------------------------------------------------------------
# teacher alignment
# ---------------------------------------------------------------------------


def load_teacher() -> dict[str, Any]:
    t = C.teacher_load(TEACHER_KEYS)
    tr = np.load(C.DATA / "TR" / "x.npz", allow_pickle=False)
    out = {
        "sha256": str(t["_sha256"]), "keys_read": list(TEACHER_KEYS),
        "z": t["train_z"].astype(np.float64),
        "atom_ptr": t["train_atom_ptr"].astype(np.int64),
        "row_id": t["train_row_id"].astype(np.int64),
        "n_atoms": t["train_n_atoms"].astype(np.int64),
        "atom_row": t["train_atom_row"].astype(np.int64),
        "schema": str(t["schema"]), "k": int(t["k"]),
        "z_sha256": str(t["z_sha256"]),
        "atom_ptr_identical_to_round": bool(np.array_equal(
            t["train_atom_ptr"], np.asarray(tr["graph_atom_ptr"]))),
        "row_ids_identical_to_round": bool(np.array_equal(
            t["train_row_id"], np.asarray(tr["row_id"]))),
    }
    if not (out["atom_ptr_identical_to_round"] and out["row_ids_identical_to_round"]):
        raise RuntimeError("teacher cache atom/row identity mismatch")
    if out["z"].shape[0] != int(out["atom_ptr"][-1]):
        raise RuntimeError("teacher z / atom pointer mismatch")
    return out


def split_design(split: str, teacher: Mapping[str, Any]) -> dict[str, Any]:
    """Fit/Dev atom indices into the teacher cache, in split row order."""
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    row_id = np.asarray(x["row_id"], np.int64)
    is_fit = np.asarray(x["is_fit"], bool)
    tr_pos = {int(r): i for i, r in enumerate(teacher["row_id"].tolist())}
    order = np.asarray([tr_pos[int(r)] for r in row_id.tolist()], np.int64)
    ptr = teacher["atom_ptr"]
    graph_atom_ptr = np.asarray(x["graph_atom_ptr"], np.int64)
    if not np.array_equal(graph_atom_ptr[1:] - graph_atom_ptr[:-1],
                          ptr[order + 1] - ptr[order]):
        raise RuntimeError("per-graph atom count mismatch against the teacher cache")
    atom_ids = np.concatenate([
        np.arange(int(ptr[j]), int(ptr[j + 1]), dtype=np.int64) for j in order.tolist()
    ])
    y = teacher["z"][atom_ids]
    n_fit_graphs = int(is_fit.sum())
    stop = int(graph_atom_ptr[n_fit_graphs])
    mean = y[:stop].mean(axis=0)
    std = y[:stop].std(axis=0)
    yz = (y - mean) / std
    return {"x": x, "atom_ids": atom_ids, "y": y, "y_std": yz,
            "mean": mean, "std": std, "n_fit_graphs": n_fit_graphs,
            "row_id": row_id, "is_fit": is_fit}


# ---------------------------------------------------------------------------
# linear / ridge solves with correct LSMR diagnostics
# ---------------------------------------------------------------------------


def ridge_solve(x: sp.csr_matrix, y: np.ndarray, alpha: float, *,
                maxiter: int = 4000, atol: float = 1e-9) -> dict[str, Any]:
    n, p = x.shape
    design = sp.hstack([x, np.ones((n, 1))], format="csr")
    if alpha > 0:
        eye = sp.hstack([sp.identity(p, format="csr") * np.sqrt(alpha),
                         sp.csr_matrix((p, 1))], format="csr")
        design = sp.vstack([design, eye], format="csr")
    rhs_len = design.shape[0]
    coefs = []
    diag = []
    for c in range(y.shape[1]):
        rhs = np.zeros(rhs_len)
        rhs[:n] = y[:, c]
        t = time.perf_counter()
        res = lsmr(design, rhs, atol=atol, btol=atol, conlim=1e10,
                   maxiter=int(maxiter), show=False)
        coef = np.asarray(res[0])
        istop, itn, normar, normA, condA, normx = (res[1], res[2], res[3],
                                                   res[4], res[5], res[6])
        resid = design @ coef - rhs
        diag.append({
            "channel": c, "istop": int(istop), "iterations": int(itn),
            "norm_ar": float(normar), "norm_A": float(normA),
            "cond_A": float(condA), "norm_x": float(normx),
            "residual_l2": float(np.linalg.norm(resid)),
            "relative_residual": float(np.linalg.norm(resid) / max(1e-12, np.linalg.norm(rhs))),
            "converged": bool(int(istop) in (1, 2)),
            "seconds": float(time.perf_counter() - t)})
        coefs.append(coef)
    return {"coef": np.stack(coefs, axis=1), "diagnostics": diag,
            "all_converged": all(d["converged"] for d in diag),
            "design_shape": [int(design.shape[0]), int(design.shape[1])],
            "max_iterations": max(d["iterations"] for d in diag) if diag else 0}


def r2_per_channel(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    ss_res = np.sum((y - pred) ** 2, axis=0)
    ss_tot = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def inner_split(split: str, row_id: np.ndarray, is_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fixed scaffold-group 85/15 split of the Fit rows (seed 1703)."""
    info = C.load_split(split)
    scaffold = info["scaffold_by_row"]
    fit_rows = row_id[is_fit]
    groups: dict[str, list[int]] = {}
    for rid in fit_rows.tolist():
        groups.setdefault(str(scaffold[int(rid)]), []).append(int(rid))
    names = sorted(groups)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    order = rng.permutation(len(names))
    n_train_groups = int(np.floor(0.85 * len(names)))
    train_rows: list[int] = []
    val_rows: list[int] = []
    for j, gi in enumerate(order.tolist()):
        (train_rows if j < n_train_groups else val_rows).extend(groups[names[gi]])
    return np.asarray(sorted(train_rows), np.int64), np.asarray(sorted(val_rows), np.int64)


def graph_mask(row_id_graph: np.ndarray, row_per_atom: np.ndarray,
               rows: Sequence[int]) -> np.ndarray:
    """Atom mask for the graphs whose canonical row id is in ``rows``.

    ``row_id_graph`` is per graph; ``row_per_atom`` is the graph index of every
    atom in the mask's target order.
    """
    wanted = np.zeros(int(row_id_graph.size), bool)
    pos = {int(r): i for i, r in enumerate(row_id_graph.tolist())}
    wanted[[pos[int(r)] for r in rows]] = True
    return wanted[row_per_atom]


def select_alpha(x: sp.csr_matrix, y: np.ndarray, design: Mapping[str, Any]) -> dict[str, Any]:
    m_tr = graph_mask(design["row_id"], design["row_per_atom"], design["inner_train"])
    m_va = graph_mask(design["row_id"], design["row_per_atom"], design["inner_val"])
    x_tr, y_tr = x[m_tr], y[m_tr]
    x_va, y_va = x[m_va], y[m_va]
    records = []
    for alpha in ALPHAS:
        t = time.perf_counter()
        fit = ridge_solve(x_tr, y_tr, alpha, maxiter=1500, atol=1e-6)
        pred = np.asarray(x_va @ fit["coef"][:-1] + fit["coef"][-1])
        sse = float(np.sum((y_va - pred) ** 2))
        records.append({"alpha": float(alpha), "inner_val_sse": sse,
                        "inner_val_r2_mean": float(np.mean(r2_per_channel(y_va, pred))),
                        "all_converged": fit["all_converged"],
                        "max_iterations": fit["max_iterations"],
                        "seconds": float(time.perf_counter() - t)})
        C.log(f"  alpha {alpha}: inner val SSE {sse:.1f} "
              f"({time.perf_counter() - t:.1f}s, it={fit['max_iterations']})")
    best = min(records, key=lambda r: r["inner_val_sse"])
    return {"records": records, "alpha": float(best["alpha"]),
            "criterion": "Fit-internal scaffold-group 85/15 SSE"}


def fit_and_eval(x: sp.csr_matrix, y: np.ndarray, design: Mapping[str, Any],
                 alpha: float) -> dict[str, Any]:
    fit = ridge_solve(x[design["fit_mask"]], y[design["fit_mask"]], alpha)
    coef = fit["coef"]
    pred_fit = np.asarray(x[design["fit_mask"]] @ coef[:-1] + coef[-1])
    pred_dev = np.asarray(x[design["dev_mask"]] @ coef[:-1] + coef[-1])
    y_fit = y[design["fit_mask"]]
    y_dev = y[design["dev_mask"]]
    return {"alpha": float(alpha), "fit_r2": r2_per_channel(y_fit, pred_fit).tolist(),
            "fit_r2_mean": float(np.mean(r2_per_channel(y_fit, pred_fit))),
            "dev_r2": r2_per_channel(y_dev, pred_dev).tolist(),
            "dev_r2_mean": float(np.mean(r2_per_channel(y_dev, pred_dev))),
            "fit_sse": float(np.sum((y_fit - pred_fit) ** 2)),
            "dev_sse": float(np.sum((y_dev - pred_dev) ** 2)),
            "coef": coef, "diagnostics": fit["diagnostics"],
            "all_converged": fit["all_converged"],
            "design_shape": fit["design_shape"],
            "max_iterations": fit["max_iterations"]}


# ---------------------------------------------------------------------------
# MLP arms (response diagnostic only)
# ---------------------------------------------------------------------------


def train_mlp(x: sp.csr_matrix, y: np.ndarray, design: Mapping[str, Any],
              hidden: int, *, seed: int = 0, max_epochs: int = 200,
              patience: int = 20, batch: int = 256, lr: float = 1e-3,
              dense_q: np.ndarray | None = None) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    torch.set_num_threads(4)
    fit_mask, dev_mask = design["fit_mask"], design["dev_mask"]
    inner_train, inner_val = design["inner_train"], design["inner_val"]
    xt = torch.as_tensor(x[fit_mask].toarray() if dense_q is None else dense_q[fit_mask],
                         dtype=torch.float32)
    xd = torch.as_tensor(x[dev_mask].toarray() if dense_q is None else dense_q[dev_mask],
                         dtype=torch.float32)
    yt = torch.as_tensor(y[fit_mask], dtype=torch.float32)
    yd = torch.as_tensor(y[dev_mask], dtype=torch.float32)
    fit_rpa = design["row_per_atom"][fit_mask]
    m_tr = torch.as_tensor(graph_mask(design["row_id"], fit_rpa, inner_train))
    m_va = torch.as_tensor(graph_mask(design["row_id"], fit_rpa, inner_val))
    model = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], hidden), torch.nn.SiLU(),
                                torch.nn.Linear(hidden, y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = {"inner_val_sse": float("inf"), "epoch": 0}
    bad = 0
    curve = []
    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        order = torch.randperm(xt.shape[0])
        loss_sum = 0.0
        for start in range(0, order.numel(), batch):
            idx = order[start:start + batch]
            opt.zero_grad()
            pred = model(xt[idx])
            loss = F.mse_loss(pred, yt[idx])
            loss.backward()
            opt.step()
            loss_sum += float(loss)
        model.eval()
        with torch.no_grad():
            sse = float(((model(xt[m_va]) - yt[m_va]) ** 2).sum())
        curve.append({"epoch": epoch, "train_mse": loss_sum / max(1, order.numel() / batch),
                      "inner_val_sse": sse})
        if sse < best["inner_val_sse"] - 1e-9:
            best = {"inner_val_sse": sse, "epoch": epoch}
            bad = 0
        else:
            bad += 1
        if bad >= patience and epoch >= 10:
            break
    # retrain on the full Fit with the selected epoch count
    torch.manual_seed(int(seed))
    model = torch.nn.Sequential(torch.nn.Linear(xt.shape[1], hidden), torch.nn.SiLU(),
                                torch.nn.Linear(hidden, y.shape[1]))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, int(best["epoch"]) + 1):
        model.train()
        order = torch.randperm(xt.shape[0])
        for start in range(0, order.numel(), batch):
            idx = order[start:start + batch]
            opt.zero_grad()
            F.mse_loss(model(xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pf = model(xt).numpy()
        pd = model(xd).numpy()
    return {"hidden": int(hidden), "epochs": int(best["epoch"]),
            "inner_val_sse": best["inner_val_sse"],
            "fit_r2": r2_per_channel(yt.numpy(), pf).tolist(),
            "fit_r2_mean": float(np.mean(r2_per_channel(yt.numpy(), pf))),
            "dev_r2": r2_per_channel(yd.numpy(), pd).tolist(),
            "dev_r2_mean": float(np.mean(r2_per_channel(yd.numpy(), pd))),
            "fit_sse": float(np.sum((yt.numpy() - pf) ** 2)),
            "dev_sse": float(np.sum((yd.numpy() - pd) ** 2)),
            "curve_tail": curve[-3:]}


# ---------------------------------------------------------------------------
# stage driver
# ---------------------------------------------------------------------------


def _design_common(split: str, data: Mapping[str, Any]) -> dict[str, Any]:
    x = data["x"]
    row_id = np.asarray(x["row_id"], np.int64)
    is_fit = np.asarray(x["is_fit"], bool)
    row_per_atom = np.repeat(np.arange(row_id.size),
                             np.diff(np.asarray(x["graph_atom_ptr"], np.int64)))
    # atom rows of the split are ordered Fit-then-Dev, same as teacher atoms
    inner_train, inner_val = inner_split(split, row_id, is_fit)
    stop = int(np.asarray(x["graph_atom_ptr"])[int(is_fit.sum())])
    fit_mask = np.zeros(int(row_per_atom.size), bool)
    fit_mask[:stop] = True
    dev_mask = ~fit_mask
    return {"row_per_atom": row_per_atom, "row_id": row_id, "fit_mask": fit_mask,
            "dev_mask": dev_mask, "inner_train": inner_train,
            "inner_val": inner_val, "stop": stop}


def _sparse(split: str, cols: np.ndarray, transform: str = "RAW") -> sp.csr_matrix:
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    role_k = np.asarray(x["role_k"], np.int64)
    n_atoms = int(np.asarray(x["graph_atom_ptr"])[-1])
    vals = np.asarray(x["x_val"]).astype(np.float32)
    if transform == "LOG":
        vals = np.log1p(vals)
    elif transform == "RAW-SCALED":
        scale = A.size_scale_of(split, role_k)
        vals = vals / scale[np.asarray(x["x_idx"], np.int64)]
    mat = sp.csr_matrix((vals, np.asarray(x["x_idx"], np.int64),
                         np.asarray(x["x_ptr"], np.int64)), shape=(n_atoms, role_k.size))
    return mat[:, cols]


def run(split: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    teacher = load_teacher()
    data = split_design(split, teacher)
    design = _design_common(split, data)
    y = data["y_std"]
    x = data["x"]
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    all_ids = np.arange(int(np.asarray(x["role_k"]).size))
    role_k = np.asarray(x["role_k"], np.int64)
    out: dict[str, Any] = {
        "schema": "sscg-stageA-v1", "split": split,
        "isolation": {
            "teacher_sha256": teacher["sha256"],
            "teacher_keys_read": teacher["keys_read"],
            "teacher_atom_ptr_identical": teacher["atom_ptr_identical_to_round"],
            "teacher_row_ids_identical": teacher["row_ids_identical_to_round"],
            "fit_only_standardisation": True,
            "use": "expression diagnostic only; never used for task training/selection",
        },
        "n_fit_atoms": int(design["fit_mask"].sum()),
        "n_dev_atoms": int(design["dev_mask"].sum()),
        "n_fit_molecules": int(np.asarray(data["is_fit"]).sum()),
        "n_dev_molecules": int((~np.asarray(data["is_fit"])).sum()),
        "inner_split": {"n_inner_train": int(design["inner_train"].size),
                        "n_inner_val": int(design["inner_val"].size)},
        "test_accessed": False,
    }
    C.log(f"{split}: {out['n_fit_atoms']} Fit atoms / {out['n_dev_atoms']} Dev atoms")

    # --- CORE -------------------------------------------------------------
    x_core = _sparse(split, core_ids)
    out["CORE"] = {"shape": list(x_core.shape), "nnz": int(x_core.nnz),
                   "zero_columns": int(len(core_ids) - np.unique(x_core.indices).size)}
    al = select_alpha(x_core, y, design)
    out["CORE"]["alpha_selection"] = al
    out["CORE"]["linear_raw"] = {k: v for k, v in fit_and_eval(
        x_core, y, design, 0.0).items() if k != "coef"}
    out["CORE"]["ridge"] = {k: v for k, v in fit_and_eval(
        x_core, y, design, al["alpha"]).items() if k != "coef"}
    out["CORE"]["mlp"] = train_mlp(x_core, y, design, 128)
    C.log(f"{split}: CORE done linear={out['CORE']['linear_raw']['dev_r2_mean']:.4f} "
          f"ridge a={al['alpha']} {out['CORE']['ridge']['dev_r2_mean']:.4f} "
          f"mlp {out['CORE']['mlp']['dev_r2_mean']:.4f}")

    # --- ALL --------------------------------------------------------------
    x_all = _sparse(split, all_ids)
    out["ALL"] = {"shape": list(x_all.shape), "nnz": int(x_all.nnz),
                  "zero_columns": int(x_all.shape[1] - np.unique(x_all.indices).size)}
    al_all = select_alpha(x_all, y, design)
    out["ALL"]["alpha_selection"] = al_all
    out["ALL"]["linear_raw"] = {k: v for k, v in fit_and_eval(
        x_all, y, design, 0.0).items() if k != "coef"}
    out["ALL"]["ridge"] = {k: v for k, v in fit_and_eval(
        x_all, y, design, al_all["alpha"]).items() if k != "coef"}
    c = out["ALL"]["ridge"]
    C.log(f"{split}: ALL ridge (a={al_all['alpha']}) fit={c['fit_r2_mean']:.4f} "
          f"dev={c['dev_r2_mean']:.4f} conv={c['all_converged']}")
    # shared linear / MLP on the共同 D, RAW-SCALED
    q = A.q_matrix(split, "RAW-SCALED", "all")["q"]
    out["ALL"]["shared_linear"] = _shared_linear(q, y, design)
    out["ALL"]["shared_mlp"] = train_mlp(None, y, design, 64, dense_q=q)
    C.log(f"{split}: ALL shared-linear dev={out['ALL']['shared_linear']['dev_r2_mean']:.4f} "
          f"shared-mlp dev={out['ALL']['shared_mlp']['dev_r2_mean']:.4f}")

    # --- order ladder -----------------------------------------------------
    ladder = []
    prev_dev_sse = None
    for k in C.DICT_SIZES:
        cols = np.flatnonzero(role_k <= k)
        xk = _sparse(split, cols)
        fit = fit_and_eval(xk, y, design, al_all["alpha"])
        qk = _shared_q(split, cols)
        shared = _shared_linear(qk, y, design)
        dup = _collision(xk)
        coverage = _coverage(xk, design["dev_mask"])
        rec = {"k": int(k), "n_roles": int(cols.size), "n_types": int(
                   np.unique(np.asarray(x["role_type"])[cols]).size),
               "fit_r2_mean": fit["fit_r2_mean"], "dev_r2_mean": fit["dev_r2_mean"],
               "fit_r2": fit["fit_r2"], "dev_r2": fit["dev_r2"],
               "fit_sse": fit["fit_sse"], "dev_sse": fit["dev_sse"],
               "all_converged": fit["all_converged"],
               "max_iterations": fit["max_iterations"],
               "shared_linear_dev_r2_mean": shared["dev_r2_mean"],
               "shared_linear_fit_r2_mean": shared["fit_r2_mean"],
               "dev_sse_reduction_vs_previous": (None if prev_dev_sse is None
                                                 else float(prev_dev_sse - fit["dev_sse"])),
               "collision": dup, "coverage": coverage}
        ladder.append(rec)
        prev_dev_sse = fit["dev_sse"]
        C.log(f"{split}: ladder k<={k} roles={cols.size} dev_r2={fit['dev_r2_mean']:.4f} "
              f"shared={shared['dev_r2_mean']:.4f}")
    out["ladder"] = ladder

    # --- support strata (A4) on topic arms --------------------------------
    atom_class = np.asarray(x["atom_class"], np.int64)
    out["support_strata"] = {}
    for name, qmat in (("ALL_RIDGE", None), ("ALL_SHARED_LINEAR", q)):
        if qmat is None:
            coef = _coef_from_fit(x_all, y, design, al_all["alpha"])
            pred_dev = np.asarray(x_all[design["dev_mask"]] @ coef[:-1] + coef[-1])
        else:
            coef = _shared_coef(qmat, y, design)
            pred_dev = np.asarray(qmat[design["dev_mask"]] @ coef[:-1] + coef[-1])
        y_dev = y[design["dev_mask"]]
        row_per_atom = design["row_per_atom"][design["dev_mask"]]
        cls = atom_class[design["dev_mask"]]
        strata = {}
        for value, label in ((0, "full_ego_seen"), (1, "ego_unseen_roles_seen"),
                             (2, "only_unseen_roles")):
            m = cls == value
            if not m.any():
                strata[label] = {"n_atoms": 0, "n_molecules": 0}
                continue
            sse = float(np.sum((y_dev[m] - pred_dev[m]) ** 2))
            var = float(np.sum((y_dev[m] - y_dev[m].mean(axis=0)) ** 2))
            strata[label] = {
                "n_atoms": int(m.sum()),
                "n_molecules": int(np.unique(row_per_atom[m]).size),
                "standardised_mse": float(np.mean((y_dev[m] - pred_dev[m]) ** 2)),
                "standardised_sse": sse,
                "response_variance": var,
                "r2_mean": (float(np.mean(r2_per_channel(y_dev[m], pred_dev[m])))
                            if var > 1e-6 * float(np.sum((y_dev - y_dev.mean(0)) ** 2))
                            else None)}
        out["support_strata"][name] = strata

    out["seconds"] = time.perf_counter() - t0
    C.write_json(C.ANALYSIS / f"stageA_{split}.json", out)
    C.log(f"{split}: stage A written in {out['seconds']:.1f}s")
    return out


def _collision(xk: sp.csr_matrix) -> dict[str, Any]:
    rows = xk.tocsr()
    # hash each sparse row (col,value) pair list
    keys = []
    for i in range(rows.shape[0]):
        v0, v1 = int(rows.indptr[i]), int(rows.indptr[i + 1])
        keys.append(hash((rows.indices[v0:v1].tobytes(),
                          np.round(rows.data[v0:v1], 6).tobytes())))
    _, counts = np.unique(np.asarray(keys, np.int64), return_counts=True)
    return {"n_unique_rows": int(counts.size), "n_atoms": int(rows.shape[0]),
            "repeat_fraction": float(1.0 - counts.size / rows.shape[0]),
            "max_row_multiplicity": int(counts.max())}


def _coverage(xk: sp.csr_matrix, dev_mask: np.ndarray) -> dict[str, Any]:
    d = xk[dev_mask]
    nz = np.diff(d.indptr) > 0
    return {"dev_atoms_with_any_role": int(nz.sum()),
            "dev_atom_coverage": float(nz.mean()),
            "nnz_per_dev_atom": float(d.nnz / max(1, d.shape[0]))}


def _shared_q(split: str, cols: np.ndarray) -> np.ndarray:
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    u = _sparse(split, cols, transform="RAW-SCALED")
    return np.asarray(u @ np.asarray(d["basis"])[cols], np.float32)


def _shared_coef(q: np.ndarray, y: np.ndarray, design: Mapping[str, Any]) -> np.ndarray:
    """Least-squares shared response with a fixed relative singular-value cutoff.

    ``rcond=1e-6`` is a numerical-stability choice for rank-deficient or
    near-constant q columns (a truncated pseudo-inverse).  It is not a tuned
    regulariser: the relative cutoff is fixed for every shared arm.
    """
    xf = np.concatenate([q[design["fit_mask"]],
                         np.ones((int(design["fit_mask"].sum()), 1), np.float32)], axis=1)
    coef, *_ = np.linalg.lstsq(xf.astype(np.float64), y[design["fit_mask"]],
                               rcond=1e-6)
    return coef


def _shared_linear(q: np.ndarray, y: np.ndarray, design: Mapping[str, Any]) -> dict[str, Any]:
    coef = _shared_coef(q, y, design)
    pf = np.concatenate([q[design["fit_mask"]], np.ones((int(design["fit_mask"].sum()), 1),
                                                       np.float32)], axis=1) @ coef
    pd = np.concatenate([q[design["dev_mask"]], np.ones((int(design["dev_mask"].sum()), 1),
                                                       np.float32)], axis=1) @ coef
    yf, yd = y[design["fit_mask"]], y[design["dev_mask"]]
    return {"fit_r2": r2_per_channel(yf, pf).tolist(),
            "fit_r2_mean": float(np.mean(r2_per_channel(yf, pf))),
            "dev_r2": r2_per_channel(yd, pd).tolist(),
            "dev_r2_mean": float(np.mean(r2_per_channel(yd, pd))),
            "fit_sse": float(np.sum((yf - pf) ** 2)),
            "dev_sse": float(np.sum((yd - pd) ** 2))}


def _coef_from_fit(x: sp.csr_matrix, y: np.ndarray, design: Mapping[str, Any],
                   alpha: float) -> np.ndarray:
    fit = ridge_solve(x[design["fit_mask"]], y[design["fit_mask"]], alpha)
    return fit["coef"]


def run_tr_anchor() -> dict[str, Any]:
    """Reproduce the historical CORE 0.8206 / ALL 0.9950 Train linear anchor."""
    teacher = load_teacher()
    y = teacher["z"]
    mean, std = y.mean(axis=0), y.std(axis=0)
    yz = (y - mean) / std
    out: dict[str, Any] = {"schema": "sscg-stageA-anchor-v1",
                           "teacher_sha256": teacher["sha256"], "test_accessed": False}
    x = np.load(C.DATA / "TR" / "x.npz", allow_pickle=False)
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    all_ids = np.arange(int(np.asarray(x["role_k"]).size))
    for name, cols in (("CORE", core_ids), ("ALL", all_ids)):
        mat = _sparse("TR", cols)
        fit = ridge_solve(mat, yz, 0.0, maxiter=4000, atol=1e-10)
        pred = np.asarray(mat @ fit["coef"][:-1] + fit["coef"][-1])
        r2 = r2_per_channel(yz, pred)
        out[name] = {"shape": list(mat.shape), "nnz": int(mat.nnz),
                     "r2": r2.tolist(), "r2_mean": float(np.mean(r2)),
                     "all_converged": fit["all_converged"],
                     "diagnostics": fit["diagnostics"]}
        C.log(f"TR anchor {name}: R2 {float(np.mean(r2)):.4f} "
              f"conv={fit['all_converged']}")
    C.write_json(C.ANALYSIS / "stageA_TR_anchor.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None)
    parser.add_argument("--anchor", action="store_true")
    args = parser.parse_args()
    if args.anchor:
        run_tr_anchor()
    else:
        run(args.split)


if __name__ == "__main__":
    main()

"""Cache-backed tensors for one (split, mode) asset pair.

The role-count matrix is kept sparse.  A batch builds a coalesced COO matrix for
the atoms of the batch's graphs; nothing ever allocates a dense
``n_atoms x n_roles`` array.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import rs_common as C


@dataclass
class SplitTensors:
    split: str
    mode: str
    p: int
    k: int
    hidden: int
    transform: str
    graph_atom_ptr: np.ndarray
    n_atoms: np.ndarray
    x_ptr: np.ndarray
    x_idx: np.ndarray
    x_val: np.ndarray
    y_std: np.ndarray
    y_raw: np.ndarray
    row_id: np.ndarray
    is_fit: np.ndarray
    fit_index: np.ndarray
    dev_index: np.ndarray
    col_scale: np.ndarray | None = None
    b: np.ndarray | None = None
    b_mean: np.ndarray | None = None
    b_std: np.ndarray | None = None
    node_label: np.ndarray | None = None

    @property
    def n_graphs(self) -> int:
        return int(self.n_atoms.size)

    def subset(self, indices: np.ndarray) -> "SplitTensors":
        idx = np.asarray(indices, np.int64)
        return SplitTensors(
            split=self.split, mode=self.mode, p=self.p, k=self.k,
            hidden=self.hidden, transform=self.transform,
            graph_atom_ptr=self.graph_atom_ptr, n_atoms=self.n_atoms,
            x_ptr=self.x_ptr, x_idx=self.x_idx, x_val=self.x_val,
            y_std=self.y_std, y_raw=self.y_raw, row_id=self.row_id,
            is_fit=self.is_fit, fit_index=idx, dev_index=self.dev_index,
            col_scale=self.col_scale, b=self.b, b_mean=self.b_mean,
            b_std=self.b_std, node_label=self.node_label)


def _transform_values(vals: np.ndarray, transform: str,
                      col_scale: np.ndarray | None) -> np.ndarray:
    v = vals.astype(np.float32)
    if transform == "raw":
        return v
    if transform == "log1p":
        return np.log1p(v).astype(np.float32)
    if transform == "rms":
        return v  # scaling applied per column below
    raise KeyError(transform)


def load_split(split: str, mode: str, transform: str = "raw",
               variant: str = "real") -> SplitTensors:
    base = C.DATA / split
    with np.load(base / f"{mode}_x.npz", allow_pickle=False) as handle:
        payload = {key: np.asarray(handle[key]) for key in handle.files}
    if variant == "perm":
        with np.load(base / "perm_x.npz", allow_pickle=False) as handle:
            for key in ("x_ptr", "x_idx", "x_val"):
                payload[key] = np.asarray(handle[key])
    with np.load(base / f"{mode}_desc.npz", allow_pickle=False) as handle:
        desc = {key: np.asarray(handle[key]) for key in handle.files}
    is_fit = payload["is_fit"].astype(bool)
    fit_index = np.flatnonzero(is_fit)
    dev_index = np.flatnonzero(~is_fit)
    col_scale = None
    vals = payload["x_val"].astype(np.float32)
    if transform == "rms":
        if "col_rms" not in payload:
            raise KeyError("rms transform requires the CORE cache col_rms")
        col_scale = np.maximum(payload["col_rms"].astype(np.float32), 1.0e-6)
        vals = vals / col_scale[payload["x_idx"]]
    elif transform in ("raw", "log1p"):
        vals = _transform_values(vals, transform, None)
    else:
        raise KeyError(transform)
    return SplitTensors(
        split=split, mode=mode, p=int(payload["role_occ"].size),
        k=C.K_RESPONSE, hidden=C.HIDDEN,
        transform=transform,
        graph_atom_ptr=payload["graph_atom_ptr"],
        n_atoms=payload["n_atoms"],
        x_ptr=payload["x_ptr"],
        x_idx=payload["x_idx"].astype(np.int64),
        x_val=vals,
        y_std=payload["y_std"].astype(np.float32),
        y_raw=payload["y_raw"].astype(np.float32),
        row_id=payload["row_id"],
        is_fit=is_fit, fit_index=fit_index, dev_index=dev_index,
        col_scale=col_scale,
        b=(payload["b"].astype(np.float32) if "b" in payload else None),
        b_mean=(payload["b_mean"].astype(np.float32) if "b_mean" in payload else None),
        b_std=(payload["b_std"].astype(np.float32) if "b_std" in payload else None),
        node_label=payload["node_label"].astype(np.int64))


def graph_slices(data: SplitTensors, indices: Sequence[int]) -> dict[str, np.ndarray]:
    """Raw (numpy) COO pieces for a set of graphs, with batch-local atom rows."""
    idx = np.asarray(indices, np.int64)
    counts = data.n_atoms[idx].astype(np.int64)
    atom_off = np.zeros(idx.size + 1, np.int64)
    atom_off[1:] = np.cumsum(counts)
    rows_parts = []
    col_parts = []
    val_parts = []
    for j, gi in enumerate(idx.tolist()):
        a0 = int(data.graph_atom_ptr[gi])
        a1 = int(data.graph_atom_ptr[gi + 1])
        v0, v1 = int(data.x_ptr[a0]), int(data.x_ptr[a1])
        if v1 <= v0:
            continue
        local = a0 + np.arange(a1 - a0, dtype=np.int64)
        lens = np.diff(data.x_ptr[a0:a1 + 1])
        rep = np.repeat(local, lens)
        rows_parts.append(rep + int(atom_off[j]) - a0)
        col_parts.append(data.x_idx[v0:v1])
        val_parts.append(data.x_val[v0:v1])
    n_atoms_batch = int(atom_off[-1])
    if rows_parts:
        rows = np.concatenate(rows_parts)
        cols = np.concatenate(col_parts)
        vals = np.concatenate(val_parts)
    else:
        rows = np.zeros(0, np.int64)
        cols = np.zeros(0, np.int64)
        vals = np.zeros(0, np.float32)
    atom_graph = np.repeat(np.arange(idx.size, dtype=np.int64), counts)
    return {"rows": rows, "cols": cols, "vals": vals, "n_atoms": n_atoms_batch,
            "atom_graph": atom_graph, "graph_index": idx,
            "n_graphs": int(idx.size)}


def make_batch(data: SplitTensors, indices: Sequence[int], device,
               need_x: bool = True) -> dict[str, Any]:
    parts = graph_slices(data, indices)
    gi = parts["graph_index"]
    n = torch.as_tensor(data.n_atoms[gi].astype(np.float32), device=device)
    y = torch.as_tensor(data.y_std[gi], device=device).view(-1)
    batch: dict[str, Any] = {"n": n, "y": y, "graph_index": gi}
    if data.b is not None:
        b = torch.as_tensor(data.b[gi], device=device)
        if data.b_mean is not None:
            b = (b - torch.as_tensor(data.b_mean, device=device)) / torch.as_tensor(
                data.b_std, device=device)
        batch["b"] = b
        batch["logn"] = torch.log1p(n)
    if need_x:
        rows = torch.as_tensor(parts["rows"], device=device)
        cols = torch.as_tensor(parts["cols"], device=device)
        vals = torch.as_tensor(parts["vals"], device=device)
        x = torch.sparse_coo_tensor(torch.stack([rows, cols]), vals,
                                    size=(parts["n_atoms"], data.p), device=device)
        batch["x"] = x.coalesce()
        batch["atom_graph"] = torch.as_tensor(parts["atom_graph"], device=device)
    return batch


def predict(model, data: SplitTensors, indices: Sequence[int], device,
            batch_size: int = C.EVAL_BATCH_SIZE,
            label_mean: float | None = None,
            label_std: float | None = None) -> dict[str, np.ndarray]:
    model.eval()
    preds = np.zeros(np.asarray(indices).size, np.float64)
    order = np.asarray(indices, np.int64)
    with torch.no_grad():
        for start in range(0, order.size, batch_size):
            chunk = order[start:start + batch_size]
            batch = make_batch(data, chunk, device)
            out = model(batch).detach().float().cpu().numpy().reshape(-1)
            preds[start:start + chunk.size] = out
    y_raw = data.y_raw[order].astype(np.float64)
    mean = (float(np.mean(data.y_raw[data.fit_index]))
            if label_mean is None else float(label_mean))
    std = (float(np.std(data.y_raw[data.fit_index]))
           if label_std is None else float(label_std))
    pred_raw = preds * std + mean
    resid = pred_raw - y_raw
    return {
        "index": order,
        "row_id": data.row_id[order],
        "pred_std": preds,
        "pred_raw": pred_raw,
        "y_raw": y_raw,
        "resid": resid,
        "rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
        "mae_raw": float(np.mean(np.abs(resid))),
    }

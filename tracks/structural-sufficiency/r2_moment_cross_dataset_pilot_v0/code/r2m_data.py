"""Batching, normalisation and split bookkeeping on top of the R2 cache.

``collate`` rebuilds exactly the batch keys the frozen encoder reads
(``gwic_tensor.collate`` semantics) but from flat arrays with vectorised ragged
gathers instead of per-molecule Python loops.  Nothing about the *content* of a
batch changes: only the assembly is faster.

Normalisation statistics (atom scalars, graph scalars) are Fit-only, exactly as
in the frozen GWIC/QSR pipeline.  Labels outside the Fit/Valid rows are NaN.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

import r2m_common as C


class Cache:
    """One loaded dataset cache."""

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self.name = str(payload["name"])
        self.meta = dict(payload["meta"])
        self.arrays = payload["arrays"]
        self.labels = np.asarray(payload["labels"])
        self.n_rows = int(self.meta["rows"])
        self.fit_rows = np.arange(int(self.meta["fit_rows"]), dtype=np.int64)
        self.eval_rows = np.arange(int(self.meta["fit_rows"]),
                                    int(self.meta["fit_rows"]) + int(self.meta["eval_rows"]),
                                    dtype=np.int64)
        self.atom_dims = [int(x) for x in self.meta["atom_dims"]]
        self.bond_dims = [int(x) for x in self.meta["bond_dims"]]

    # -- statistics ------------------------------------------------------
    def normalisers(self, scalar_rows: np.ndarray | None = None) -> dict[str, np.ndarray]:
        rows = self.fit_rows if scalar_rows is None else np.asarray(scalar_rows, np.int64)
        mol_atom_ptr = self._mol_atom_ptr
        scalars = np.concatenate(
            [np.asarray(self.arrays["atom_scalars"][int(mol_atom_ptr[r]):
                                                   int(mol_atom_ptr[r + 1])])
             for r in rows.tolist()]).astype(np.float64)
        graph = self.graph_scalars(rows)
        atom_mean = scalars.mean(axis=0)
        atom_scale = np.where(scalars.std(axis=0) > 1e-12, scalars.std(axis=0), 1.0)
        graph_mean = graph.mean(axis=0)
        graph_scale = np.where(graph.std(axis=0) > 1e-12, graph.std(axis=0), 1.0)
        return {"atom_scalar_mean": atom_mean.astype(np.float32),
                "atom_scalar_scale": atom_scale.astype(np.float32),
                "graph_mean": graph_mean.astype(np.float32),
                "graph_scale": graph_scale.astype(np.float32)}

    def graph_scalars(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.arrays["graph_scalars"][np.asarray(rows, np.int64)], np.float64)

    def graph_scalars_recomputed(self, rows: np.ndarray) -> np.ndarray:
        """Independent recomputation from the raw per-atom/per-bond arrays."""
        out = []
        for r in np.asarray(rows, np.int64).tolist():
            a0, a1 = int(self._mol_atom_ptr[r]), int(self._mol_atom_ptr[r + 1])
            b0, b1 = int(self._mol_bond_ptr[r]), int(self._mol_bond_ptr[r + 1])
            out.append(_graph_scalars_from_arrays(self.arrays, a0, a1, b0, b1,
                                                  self.name == "zinc"))
        return np.asarray(out, np.float64)

    # -- lazily derived molecule pointers --------------------------------
    @property
    def _mol_atom_ptr(self) -> np.ndarray:
        if getattr(self, "_atom_ptr", None) is None:
            self._atom_ptr = np.concatenate(
                [np.zeros(1, np.int64),
                 np.cumsum(np.asarray(self.arrays["n_atoms"], np.int64))])
        return self._atom_ptr

    @property
    def _mol_bond_ptr(self) -> np.ndarray:
        if getattr(self, "_bond_ptr", None) is None:
            self._bond_ptr = np.concatenate(
                [np.zeros(1, np.int64),
                 np.cumsum(np.asarray(self.arrays["n_bonds"], np.int64))])
        return self._bond_ptr


def _graph_scalars_from_arrays(arrays: Mapping[str, np.ndarray], a0: int, a1: int,
                               b0: int, b1: int, zinc: bool) -> np.ndarray:
    """The 8 graph descriptors, recomputed from the cache (audit path)."""
    n = a1 - a0
    m = b1 - b0
    scal = np.asarray(arrays["atom_scalars"][a0:a1], np.float64)
    deg = scal[:, 0]
    in_cycle = scal[:, 2]
    bu = np.asarray(arrays["bond_u"][b0:b1], np.int64)
    bv = np.asarray(arrays["bond_v"][b0:b1], np.int64)
    bf = np.asarray(arrays["bond_feat"][b0:b1], np.int64)
    n_comp = _n_components(n, bu, bv)
    if zinc:
        mark = np.zeros(n, bool)
        for e in range(m):
            if int(bf[e, 0]) == 4:
                mark[int(bu[e])] = True
                mark[int(bv[e])] = True
        eighth = float(mark.mean()) if n else 0.0
    else:
        atom_feat = np.asarray(arrays["atom_feat"][a0:a1], np.int64)
        eighth = float(atom_feat[:, 7].mean()) if n else 0.0
    return np.asarray([
        np.log1p(n), np.log1p(m), float(m - n + n_comp), float(n_comp),
        float(deg.mean()) if n else 0.0, float(deg.max()) if n else 0.0,
        float(in_cycle.mean()) if n else 0.0, eighth,
    ], np.float64)


def _n_components(n: int, bond_u: np.ndarray, bond_v: np.ndarray) -> int:
    parent = list(range(int(n)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in zip(np.asarray(bond_u).tolist(), np.asarray(bond_v).tolist()):
        ru, rv = find(int(u)), find(int(v))
        if ru != rv:
            parent[ru] = rv
    return len({find(i) for i in range(int(n))})


# ---------------------------------------------------------------------------
# vectorised ragged gather
# ---------------------------------------------------------------------------
def _repeat_index(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Concatenate ``arange(starts[i], starts[i] + counts[i])`` for all i."""
    counts = np.asarray(counts, np.int64)
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    starts = np.asarray(starts, np.int64)
    exclusive = np.concatenate([[0], np.cumsum(counts)[:-1]])
    base = np.repeat(starts - exclusive, counts)
    return base + np.arange(total, dtype=np.int64)


def _gather(arrays: Mapping[str, np.ndarray], key: str, ptr: np.ndarray,
            owner_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ragged gather for one per-owner array family.

    ``owner_ids`` are the selected owner ids in batch order (global ids).  The
    pointer array ``ptr`` is globally indexed and has length ``n_owner + 1``.
    """
    p0 = np.asarray(ptr[owner_ids], np.int64)
    p1 = np.asarray(ptr[owner_ids + 1], np.int64)
    counts = p1 - p0
    index = _repeat_index(p0, counts)
    if index.size:
        block = arrays[key]
        values = np.asarray(block[index])
    else:
        block = arrays[key]
        values = np.zeros((0,) + tuple(block.shape[1:]), block.dtype)
    seg = np.repeat(np.arange(owner_ids.size, dtype=np.int64), counts)
    return values, seg, counts


def collate(cache: Cache, rows: Sequence[int], device: Any = "cpu") -> dict[str, Any]:
    """Build the frozen encoder batch for ``rows`` (cache row ids)."""
    arrays = cache.arrays
    rows = np.asarray(rows, np.int64)
    n_mol = int(rows.size)
    mol_atom_ptr = cache._mol_atom_ptr
    mol_bond_ptr = cache._mol_bond_ptr

    atom_start = np.asarray(mol_atom_ptr[rows], np.int64)
    atom_count = np.asarray(mol_atom_ptr[rows + 1] - mol_atom_ptr[rows], np.int64)
    bond_start = np.asarray(mol_bond_ptr[rows], np.int64)
    bond_count = np.asarray(mol_bond_ptr[rows + 1] - mol_bond_ptr[rows], np.int64)

    atom_ids = _repeat_index(atom_start, atom_count)
    atom_mol = np.repeat(np.arange(n_mol, dtype=np.int64), atom_count)
    atom_off = np.concatenate([[0], np.cumsum(atom_count)])
    atom_base = atom_off[atom_mol]

    bond_ids = _repeat_index(bond_start, bond_count)
    bond_mol = np.repeat(np.arange(n_mol, dtype=np.int64), bond_count)
    bond_off = np.concatenate([[0], np.cumsum(bond_count)])
    bond_base = bond_off[bond_mol]
    atom_bond_base = bond_off[atom_mol]

    out: dict[str, Any] = {
        "atom_feat": np.asarray(arrays["atom_feat"][atom_ids], np.int64),
        "atom_scalars": np.asarray(arrays["atom_scalars"][atom_ids], np.float32),
        "bond_feat": (np.asarray(arrays["bond_feat"][bond_ids], np.int64)
                      if bond_ids.size else np.zeros((0, len(cache.bond_dims)), np.int64)),
        "atom_mol": atom_mol,
        "bond_mol": bond_mol,
        "graph_scalars": np.asarray(arrays["graph_scalars"][rows], np.float32),
        "n_molecules": n_mol,
        "n_atoms": int(atom_ids.size),
        "n_bonds": int(bond_ids.size),
        "rows": rows,
        "mol_atom_ptr": atom_off,
    }
    if bond_ids.size:
        # bond endpoint ids are molecule-local *atom* ids, offset by the
        # molecule's atom base (``atom_off`` is indexed by molecule slot)
        bu = np.asarray(arrays["bond_u"][bond_ids], np.int64) + atom_off[bond_mol]
        bv = np.asarray(arrays["bond_v"][bond_ids], np.int64) + atom_off[bond_mol]
        out["bond_index"] = np.stack([bu, bv], axis=1)
    else:
        out["bond_index"] = np.zeros((0, 2), np.int64)

    for key in ("dist1_atoms", "dist2_atoms", "path_cat", "path_end_type",
                "path_closure", "path_end_atom", "r2_bond", "r2_bond_bucket"):
        values, seg, _counts = _gather(arrays, key, np.asarray(
            arrays[{"dist1_atoms": "dist1_ptr", "dist2_atoms": "dist2_ptr",
                    "path_cat": "path_ptr", "path_end_type": "path_ptr",
                    "path_closure": "path_ptr", "path_end_atom": "path_ptr",
                    "r2_bond": "r2_bond_ptr", "r2_bond_bucket": "r2_bond_ptr"}[key]]),
            atom_ids)
        if key in ("dist1_atoms", "dist2_atoms", "path_end_atom"):
            values = values.astype(np.int64) + atom_base[seg]
        elif key == "r2_bond":
            values = values.astype(np.int64) + atom_bond_base[seg]
        out[key] = values
        if key in ("dist1_atoms", "dist2_atoms"):
            out[key.replace("_atoms", "_seg")] = seg
        elif key in ("path_cat", "path_end_type", "path_closure", "path_end_atom"):
            out["path_seg"] = seg
        else:
            out["r2_seg"] = seg
            if key == "r2_bond_bucket":
                out["r2_bucket_seg"] = seg * 3 + values.astype(np.int64)

    tensors = {}
    for key, value in out.items():
        if isinstance(value, np.ndarray):
            dtype = torch.float32 if value.dtype == np.float32 else torch.long
            tensors[key] = torch.as_tensor(value, dtype=dtype)
        else:
            tensors[key] = value
    if device != "cpu":
        tensors = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
                   for k, v in tensors.items()}
    return tensors


def collate_structs(structs: Sequence[Mapping[str, Any]], device: Any = "cpu",
                    graph_scalars: Sequence[np.ndarray] | None = None
                    ) -> dict[str, Any]:
    """Reference batching straight from per-molecule structures (checks only).

    This is the explicit Python-loop assembly; ``collate`` must agree with it
    tensor-for-tensor (``r2m_checks.check_collate_parity``).
    """
    graphs = ([np.asarray(g, np.float32) for g in graph_scalars]
              if graph_scalars is not None
              else [np.asarray(s["graph_scalars"], np.float32) for s in structs])
    n_mol = len(structs)
    atom_off, bond_off = 0, 0
    atom_mol, bond_mol = [], []
    atom_feat, atom_scalars, bond_feat = [], [], []
    bond_index = []
    d1, d1_seg, d2, d2_seg = [], [], [], []
    path_cat, path_end, path_clo, path_atom, path_seg = [], [], [], [], []
    r2_bond, r2_bucket, r2_seg = [], [], []
    for m, st in enumerate(structs):
        n = int(st["n_atoms"])
        st_m = int(st["n_bonds"])
        atom_feat.append(np.asarray(st["atom_feat"], np.int64))
        atom_scalars.append(np.asarray(st["atom_scalars"], np.float32))
        atom_mol.append(np.full(n, m, np.int64))
        bond_mol.append(np.full(st_m, m, np.int64))
        bond_feat.append(np.asarray(st["bond_feat"], np.int64))
        bu = np.asarray(st["bond_u"], np.int64) + atom_off
        bv = np.asarray(st["bond_v"], np.int64) + atom_off
        bond_index.append(np.stack([bu, bv], axis=1) if st_m else np.zeros((0, 2), np.int64))
        for v in range(n):
            lo, hi = int(st["dist1_ptr"][v]), int(st["dist1_ptr"][v + 1])
            d1.append(np.asarray(st["dist1_atoms"][lo:hi], np.int64) + atom_off)
            d1_seg.append(np.full(hi - lo, atom_off + v, np.int64))
            lo, hi = int(st["dist2_ptr"][v]), int(st["dist2_ptr"][v + 1])
            d2.append(np.asarray(st["dist2_atoms"][lo:hi], np.int64) + atom_off)
            d2_seg.append(np.full(hi - lo, atom_off + v, np.int64))
        for v in range(n):
            lo, hi = int(st["path_ptr"][v]), int(st["path_ptr"][v + 1])
            path_cat.append(np.asarray(st["path_cat"][lo:hi], np.int64))
            path_end.append(np.asarray(st["path_end_type"][lo:hi], np.int64))
            path_clo.append(np.asarray(st["path_closure"][lo:hi], np.int64))
            path_atom.append(np.asarray(st["path_end_atom"][lo:hi], np.int64) + atom_off)
            path_seg.append(np.full(hi - lo, atom_off + v, np.int64))
            lo, hi = int(st["r2_bond_ptr"][v]), int(st["r2_bond_ptr"][v + 1])
            r2_bond.append(np.asarray(st["r2_bond"][lo:hi], np.int64) + bond_off)
            r2_bucket.append(np.asarray(st["r2_bond_bucket"][lo:hi], np.int64))
            r2_seg.append(np.full(hi - lo, atom_off + v, np.int64))
        atom_off += n
        bond_off += st_m

    def cat(parts, width=0):
        if any(p.size for p in parts):
            return np.concatenate([p for p in parts if p.size], axis=0)
        return np.zeros((0, width), np.int64) if width else np.zeros(0, np.int64)

    out = {
        "atom_feat": cat(atom_feat), "atom_scalars": cat(atom_scalars, 5),
        "bond_feat": cat(bond_feat, len(structs[0]["bond_feat"][0]) if structs[0]["n_bonds"]
                         else 3),
        "bond_index": cat(bond_index, 2), "atom_mol": cat(atom_mol),
        "bond_mol": cat(bond_mol), "graph_scalars": np.stack(graphs, axis=0),
        "dist1_atoms": cat(d1), "dist1_seg": cat(d1_seg),
        "dist2_atoms": cat(d2), "dist2_seg": cat(d2_seg),
        "path_cat": cat(path_cat), "path_end_type": cat(path_end),
        "path_closure": cat(path_clo), "path_end_atom": cat(path_atom),
        "path_seg": cat(path_seg), "r2_bond": cat(r2_bond),
        "r2_bucket": cat(r2_bucket), "r2_seg": cat(r2_seg),
        "r2_bucket_seg": cat(r2_seg) * 3 + cat(r2_bucket),
        "n_molecules": n_mol, "n_atoms": atom_off, "n_bonds": bond_off,
        "rows": np.arange(n_mol, dtype=np.int64),
        "mol_atom_ptr": np.concatenate([[0], np.cumsum([int(s["n_atoms"]) for s in structs])]),
    }
    tensors = {}
    for key, value in out.items():
        if isinstance(value, np.ndarray):
            tensors[key] = torch.as_tensor(
                value, dtype=torch.float32 if value.dtype == np.float32 else torch.long)
        else:
            tensors[key] = value
    return tensors

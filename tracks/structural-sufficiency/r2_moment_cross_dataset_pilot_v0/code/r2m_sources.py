"""Dataset adapters: official ZINC subset and official ``ogbg-molpcba``.

Both adapters emit the same *view* dict the frozen GWIC-v0 structure builder
consumes (``row/n_atoms/n_bonds/atom_feat/bond_feat/bond_u/bond_v/degree/
min_ring/in_cycle/atom_scalars/graph_scalars``), so exactly one local encoder sees
both datasets.

ZINC (PyG ``ZINC(subset=True)``)
    Only two categorical attributes exist in the official release: the atom-type
    index (``x[:,0]``, vocabulary 0..20) and the bond-type index
    (``edge_attr``, 1..4 = single/double/triple/aromatic).  The OGB-only columns
    (chirality, formal charge, total H, radical electrons, hybridization,
    aromatic atom flag, in-ring flag) do **not** exist and are not synthesised:
    ``atom_dims=[21]``, ``bond_dims=[5]`` describe exactly what is available.
    Degree / minimum ring size / ring membership are recomputed deterministically
    from the real bond table with the frozen ``molecular_graph`` code (identical
    semantics to the Lipo cache).

PCBA (official ``ogbg-molpcba``)
    Official SMILES are featurised with OGB's own ``smiles2graph`` (the same code
    path that produced the official ``processed`` tensors), giving the full
    ``atom_dims=[119,4,11,11,9,5,7,2,2]`` / ``bond_dims=[5,6,2]`` input.  Ring /
    degree descriptors come from the same deterministic graph code as ZINC.

Targets never cross the split boundary: PCBA labels are read from the official
row-ordered label file and only official-Train / official-Valid rows are
extracted; official-Test rows are never indexed.
"""

from __future__ import annotations

import gzip
import csv
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

import r2m_common as C

#: official OGB category widths (read from the installed OGB release, pinned in
#: ``configs/pilot.json`` and re-checked at cache build time)
_ATOM_FEATURE_DIMS = [119, 5, 12, 12, 10, 6, 6, 2, 2]
_BOND_FEATURE_DIMS = [5, 6, 2]


def official_feature_dims() -> tuple[list[int], list[int]]:
    """``ogb.utils.features.get_{atom,bond}_feature_dims`` (authoritative)."""
    from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims

    atom = [int(x) for x in get_atom_feature_dims()]
    bond = [int(x) for x in get_bond_feature_dims()]
    if atom != _ATOM_FEATURE_DIMS or bond != _BOND_FEATURE_DIMS:
        raise ValueError(f"official OGB dims changed: {atom} / {bond}")
    return atom, bond


def atom_scalars(degree: np.ndarray, min_ring: np.ndarray,
                 in_cycle: np.ndarray) -> np.ndarray:
    """The frozen GWIC-v0 atom scalar block (5 columns)."""
    degree = np.asarray(degree, np.float64)
    min_ring = np.asarray(min_ring, np.float64)
    in_cycle = np.asarray(in_cycle, np.float64)
    return np.stack([degree, min_ring, in_cycle, np.log1p(degree),
                     (degree == 0).astype(np.float64)], axis=1)


def ring_descriptors(n_atoms: int, bond_u: np.ndarray, bond_v: np.ndarray
                     ) -> dict[str, np.ndarray]:
    """Graph-only degree / ring descriptors (frozen ``molecular_graph`` code)."""
    import molecular_graph as MG

    n = int(n_atoms)
    degree = MG.degrees(n, np.asarray(bond_u, np.int64), np.asarray(bond_v, np.int64))
    adj: list[list[tuple[int, int, int]]] = [[] for _ in range(n)]
    for e, (u, v) in enumerate(zip(np.asarray(bond_u, np.int64).tolist(),
                                   np.asarray(bond_v, np.int64).tolist())):
        adj[int(u)].append((int(v), 0, int(e)))
        adj[int(v)].append((int(u), 0, int(e)))
    min_ring = MG.min_ring_size_per_atom(n, adj)
    ring = MG.biconnected_ring_analysis(n, np.asarray(bond_u, np.int64),
                                        np.asarray(bond_v, np.int64))
    _comp_of_atom, n_components, _comp_size = MG.connected_components(
        n, np.asarray(bond_u, np.int64), np.asarray(bond_v, np.int64))
    return {"degree": degree, "min_ring": min_ring,
            "in_cycle": np.asarray(ring["ring_atom"], np.int64),
            "n_components": int(n_components)}


def graph_scalars_ogb(n_atoms: int, n_bonds: int, degree: np.ndarray,
                      in_cycle: np.ndarray, atom_feat: np.ndarray,
                      n_components: int) -> np.ndarray:
    """The frozen 8 graph descriptors, OGB convention (aromatic atom fraction)."""
    return np.asarray([
        np.log1p(n_atoms), np.log1p(n_bonds),
        float(n_bonds - n_atoms + int(n_components)), float(n_components),
        float(degree.mean()) if degree.size else 0.0,
        float(degree.max()) if degree.size else 0.0,
        float(in_cycle.mean()) if in_cycle.size else 0.0,
        float(atom_feat[:, 7].mean()) if atom_feat.size else 0.0,
    ], np.float64)


def _zinc_aromatic_atom_fraction(n_atoms: int, bond_u: np.ndarray, bond_v: np.ndarray,
                                bond_feat: np.ndarray) -> float:
    if n_atoms == 0 or bond_feat.size == 0:
        return 0.0
    mark = np.zeros(int(n_atoms), bool)
    for e in range(int(bond_feat.shape[0])):
        if int(bond_feat[e, 0]) == 4:
            mark[int(bond_u[e])] = True
            mark[int(bond_v[e])] = True
    return float(mark.mean())


# ---------------------------------------------------------------------------
# PCBA
# ---------------------------------------------------------------------------
def read_split_csv(path: Path) -> np.ndarray:
    """Official scaffold split file: a bare column of dataset row ids.

    The frozen OGB files carry no header (the first line *is* row id 0), so every
    line is data; a non-integer first line is treated as a header if ever present.
    """
    rows: list[int] = []
    with gzip.open(path, "rt") as handle:
        for i, row in enumerate(csv.reader(handle)):
            field = row[0].strip()
            if not field:
                continue
            try:
                rows.append(int(field))
            except ValueError:
                if i == 0:
                    continue
                raise
    return np.asarray(rows, np.int64)


def pcba_split(root: Path) -> dict[str, np.ndarray]:
    base = Path(root) / "split" / "scaffold"
    return {name: read_split_csv(base / f"{name}.csv.gz")
            for name in ("train", "valid", "test")}


def pcba_smiles(root: Path) -> list[str]:
    path = Path(root) / "mapping" / "mol.csv.gz"
    with gzip.open(path, "rt") as handle:
        reader = csv.DictReader(handle)
        return [str(row["smiles"]) for row in reader]


def pcba_labels(root: Path) -> np.ndarray:
    """Official label matrix, row-ordered (contains Test rows; never indexed)."""
    import pandas as pd

    # the official ``graph-label.csv.gz`` has no header row and is row-ordered
    frame = pd.read_csv(Path(root) / "raw" / "graph-label.csv.gz", header=None)
    return frame.to_numpy(dtype=np.float32)


def pcba_source(root: Path) -> dict[str, Any]:
    root = Path(root)
    split = pcba_split(root)
    smiles = pcba_smiles(root)
    labels = pcba_labels(root)
    n_all = len(smiles)
    if labels.shape[0] != n_all:
        raise ValueError(f"PCBA labels {labels.shape[0]} != molecules {n_all}")
    union = np.concatenate([split["train"], split["valid"], split["test"]])
    if np.unique(union).size != n_all or not np.array_equal(np.sort(union), np.arange(n_all)):
        raise ValueError("PCBA official splits do not partition the dataset")
    if np.intersect1d(split["train"], split["valid"]).size:
        raise ValueError("PCBA train/valid overlap")
    hashes = {rel: C.sha256_file(root / rel) for rel in C.PCBA_SOURCE_SHA256}
    for rel, expected in C.PCBA_SOURCE_SHA256.items():
        if hashes[rel] != expected:
            raise ValueError(f"PCBA source sha mismatch for {rel}")
    atom_dims, bond_dims = official_feature_dims()
    return {
        "root": str(root),
        "smiles": smiles,
        "split": split,
        "labels": labels,
        "hashes": hashes,
        "n_all": int(n_all),
        "atom_dims": atom_dims,
        "bond_dims": bond_dims,
    }


def _mol_from_smiles(smiles: str) -> tuple[Any, int]:
    """OGB's parse path, with an explicit, recorded fallback for 2/437,929 rows.

    ``Chem.MolFromSmiles(smiles)`` is exactly what ``ogb.utils.mol.smiles2graph``
    does.  Two aluminium-hydride complexes in the official molpcba SMILES file are
    rejected by RDKit 2026.9.1 sanitisation; for those rows only we parse with
    ``sanitize=False`` and re-sanitise with everything except the valence
    property check.  The resulting atom/bond features are byte-identical to the
    official ``processed`` tensors (verified in ``r2m_checks``), so no attribute
    is invented and no row is dropped.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is not None:
        return mol, 0
    raw = Chem.MolFromSmiles(str(smiles), sanitize=False)
    if raw is None:
        raise ValueError(f"SMILES {smiles!r} is unparsable even without sanitisation")
    Chem.SanitizeMol(raw, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL
                     ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    return raw, 1


def view_from_smiles(index: int, smiles: str) -> dict[str, Any]:
    """One PCBA molecule -> frozen-builder view (official OGB featurisation)."""
    from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector

    mol, mode = _mol_from_smiles(smiles)
    node = np.asarray([atom_to_feature_vector(atom) for atom in mol.GetAtoms()], np.int64)
    n = int(node.shape[0])
    if n < 1:
        raise ValueError(f"PCBA SMILES at source row {index} parsed to 0 atoms")
    pairs: list[tuple[int, int]] = []
    feats: list[np.ndarray] = []
    for bond in mol.GetBonds():
        i, j = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
        pairs.append((i, j))
        feats.append(np.asarray(bond_to_feature_vector(bond), np.int64))
    if pairs:
        arr = np.asarray(pairs, np.int64)
        bu, bv = arr[:, 0], arr[:, 1]
        bf = np.stack(feats, axis=0)
    else:
        bu = np.zeros(0, np.int64)
        bv = np.zeros(0, np.int64)
        bf = np.zeros((0, 3), np.int64)
    ring = ring_descriptors(n, bu, bv)
    return {
        "row": int(index),
        "parse_mode": int(mode),
        "n_atoms": n,
        "n_bonds": int(bu.size),
        "atom_feat": node,
        "bond_feat": bf,
        "bond_u": bu,
        "bond_v": bv,
        "degree": ring["degree"],
        "min_ring": ring["min_ring"],
        "in_cycle": ring["in_cycle"],
        "atom_scalars": atom_scalars(ring["degree"], ring["min_ring"], ring["in_cycle"]),
        "graph_scalars": graph_scalars_ogb(n, int(bu.size), ring["degree"],
                                           ring["in_cycle"], node,
                                           ring["n_components"]),
    }


# ---------------------------------------------------------------------------
# ZINC (PyG subset)
# ---------------------------------------------------------------------------
def zinc_source(root: Path) -> dict[str, Any]:
    import torch
    from torch_geometric.data import Data  # noqa: F401  (pickle unpickling)

    root = Path(root)
    base = root / "subset" / "processed"
    hashes = {name: C.sha256_file(base / name) for name in C.ZINC_ARCHIVE_SHA256}
    for name, expected in C.ZINC_ARCHIVE_SHA256.items():
        if hashes[name] != expected:
            raise ValueError(f"ZINC archive sha mismatch for {name}")
    out: dict[str, Any] = {"graphs": {}, "hashes": hashes, "root": str(root)}
    for split in ("train", "valid"):
        payload = torch.load(base / C.ZINC_SPLIT_FILE[split], map_location="cpu",
                             weights_only=False)
        # PyG ``InMemoryDataset`` payload: (concatenated tensors, slices, Data class)
        if isinstance(payload, tuple) and len(payload) == 3 and isinstance(payload[1], dict):
            blocks, slices = payload[0], payload[1]
            n_graphs = int(len(slices["x"]) - 1)
            def _slice(key: str, i: int) -> Any:
                lo, hi = int(slices[key][i]), int(slices[key][i + 1])
                # PyG concatenates ``edge_index`` along the column axis
                return (blocks[key][:, lo:hi] if key == "edge_index"
                        else blocks[key][lo:hi])

            graphs = [{key: _slice(key, i) for key in blocks}
                      for i in range(n_graphs)]
        else:
            graphs = list(payload)
        out["graphs"][split] = graphs
        out[f"n_{split}"] = len(graphs)
    if out["n_train"] != 10000 or out["n_valid"] != 1000:
        raise ValueError(f"unexpected ZINC sizes {out['n_train']}/{out['n_valid']}")
    atom_vocab = 0
    for split in ("train", "valid"):
        for data in out["graphs"][split]:
            atom_vocab = max(atom_vocab, int(np.asarray(data["x"]).max()) + 1)
    out["atom_dims"] = [int(atom_vocab)]
    out["bond_dims"] = [5]
    return out


def view_from_zinc(data: Any, index: int) -> dict[str, Any]:
    """One PyG ZINC graph -> frozen-builder view.

    ``data.x`` is ``[n, 1]`` (atom-type index) and ``data.edge_attr`` is ``[2m]``
    (bond-type index, one entry per directed edge).
    """
    import torch

    atom = np.asarray(torch.as_tensor(data["x"]).view(-1).to(torch.int64).cpu(),
                      np.int64).reshape(-1, 1)
    edge_index = np.asarray(torch.as_tensor(data["edge_index"]).to(torch.int64).cpu(), np.int64)
    edge_attr = np.asarray(torch.as_tensor(data["edge_attr"]).view(-1).to(torch.int64).cpu(),
                           np.int64).reshape(-1, 1)
    n = int(atom.shape[0])
    if edge_index.shape[1] == 0:
        bu = np.zeros(0, np.int64)
        bv = np.zeros(0, np.int64)
        bf = np.zeros((0, 1), np.int64)
    else:
        keep = edge_index[0] < edge_index[1]
        bu = edge_index[0, keep]
        bv = edge_index[1, keep]
        bf = edge_attr[keep]
    ring = ring_descriptors(n, bu, bv)
    # Slot 8 cannot be the OGB atom-aromatic flag (ZINC has no such attribute);
    # it is the fraction of atoms incident to an aromatic-typed bond, derived
    # from the real bond types and never invented.
    graph = np.asarray([
        np.log1p(n), np.log1p(int(bu.size)),
        float(int(bu.size) - n + int(ring["n_components"])), float(ring["n_components"]),
        float(ring["degree"].mean()) if n else 0.0,
        float(ring["degree"].max()) if n else 0.0,
        float(ring["in_cycle"].mean()) if n else 0.0,
        _zinc_aromatic_atom_fraction(n, bu, bv, bf),
    ], np.float64)
    return {
        "row": int(index),
        "n_atoms": n,
        "n_bonds": int(bu.size),
        "atom_feat": atom,
        "bond_feat": bf,
        "bond_u": bu,
        "bond_v": bv,
        "degree": ring["degree"],
        "min_ring": ring["min_ring"],
        "in_cycle": ring["in_cycle"],
        "atom_scalars": atom_scalars(ring["degree"], ring["min_ring"], ring["in_cycle"]),
        "graph_scalars": graph,
    }

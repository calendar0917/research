"""Exact rooted-structure identities used by this round.

Three frozen families, decoded from the historical ``lipo_v1`` feature cache
(``lcrc_pcba_scale_pilot_v1/cache/pcba_v1``):

* ``A``  : ``atom_type`` of the atom itself.  key = ``(atom_type,)``
* ``S1`` : rooted one-bond structure, key = ``(root_atom_type, nbr_code)`` where
           the historical formula is ``nbr_code = atom_type[neighbour]*5 + (bond_type-1)``.
* ``S2`` : rooted real simple two-bond path, key =
           ``(root_atom_type, path_cat, path_end63, path_closure)`` where
           ``path_cat = atom_type[middle]*25 + (bt1-1)*5 + (bt2-1)`` and
           ``path_end63 = atom_type[end]*5 + (bt2-1)``.

The formulas are the frozen ones named by ``pcba_spec.json``
(``nbr_code_formula`` / ``path_code_formula`` / ``path_end_code_formula``) and
implemented in ``lcrc_benchmark_positioning_fast_v1/code/bp_graph.py``.  No
integer code is re-interpreted in this round.

EXACT here means collision-free *with respect to the discrete attributes the
historical cache stores* (atom class, bond class, rooted path direction and
closure).  It is not a full OGB-attribute graph identity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import pit_common as C

N_NBR = C.N_NBR_CODES  # 80
N_CAT = C.N_PATH_CATS  # 400
A_SPACE = C.N_ATOM_TYPES  # 16
S1_SPACE = A_SPACE * N_NBR  # 1280
S2_SPACE = A_SPACE * N_CAT * N_NBR * 2  # 1_024_000

FAMILY_SPACE = {"A": A_SPACE, "S1": S1_SPACE, "S2": S2_SPACE}

CACHE_FIELDS = (
    "atom_ptr",
    "atom_type",
    "bond_ptr",
    "bond_index",
    "bond_type",
    "nbr_ptr",
    "nbr_code",
    "path_ptr",
    "path_cat",
    "path_end63",
    "path_closure",
    "path_end",
    "gids",
)


def load_cache(root: Path | str = C.CACHE_SRC) -> dict[str, np.ndarray]:
    """Memory-map the historical structure cache (read-only)."""
    root = Path(root)
    out: dict[str, np.ndarray] = {}
    for name in CACHE_FIELDS:
        f = root / f"{name}.npy"
        if not f.exists():
            raise FileNotFoundError(f"missing historical cache field: {f}")
        out[name] = np.load(f, mmap_mode="r", allow_pickle=False)
    return out


def keys_s1(root_type: np.ndarray, nbr_code: np.ndarray) -> np.ndarray:
    return root_type.astype(np.int64) * N_NBR + nbr_code.astype(np.int64)


def keys_s2(
    root_type: np.ndarray, path_cat: np.ndarray, path_end63: np.ndarray, path_closure: np.ndarray
) -> np.ndarray:
    return (
        ((root_type.astype(np.int64) * N_CAT + path_cat.astype(np.int64)) * N_NBR + path_end63.astype(np.int64)) * 2
        + path_closure.astype(np.int64)
    )


def decode_s1(key: int) -> dict[str, int]:
    return {"root_atom_type": int(key) // N_NBR, "nbr_code": int(key) % N_NBR}


def decode_s2(key: int) -> dict[str, int]:
    key = int(key)
    closure = key % 2
    key //= 2
    end63 = key % N_NBR
    key //= N_NBR
    cat = key % N_CAT
    root = key // N_CAT
    return {
        "root_atom_type": root,
        "middle_atom_type": cat // (C.N_BOND_TYPES * C.N_BOND_TYPES),
        "bond1": (cat % (C.N_BOND_TYPES * C.N_BOND_TYPES)) // C.N_BOND_TYPES + 1,
        "bond2": cat % C.N_BOND_TYPES + 1,
        "end_atom_type": end63 // C.N_BOND_TYPES,
        "end_bond_type": end63 % C.N_BOND_TYPES + 1,
        "path_closure": closure,
    }


def atom_type_names() -> tuple[str, ...]:
    spec = C.load_spec()
    names = tuple(spec.get("atom_type_names", ()))
    if len(names) != C.N_ATOM_TYPES:
        raise RuntimeError(f"unexpected atom_type_names length {len(names)}")
    return names


def bond_type_names() -> tuple[str, ...]:
    spec = C.load_spec()
    names = tuple(spec.get("bond_type_names", ()))
    if len(names) != C.N_BOND_TYPES:
        raise RuntimeError(f"unexpected bond_type_names length {len(names)}")
    return names


def describe_s2(key: int, at_names: Sequence[str] | None = None, bt_names: Sequence[str] | None = None) -> str:
    at_names = at_names or atom_type_names()
    bt_names = bt_names or bond_type_names()
    d = decode_s2(key)
    return (
        f"{at_names[d['root_atom_type']]}-[{bt_names[d['bond1'] - 1]}]-"
        f"{at_names[d['middle_atom_type']]}-[{bt_names[d['bond2'] - 1]}]-"
        f"{at_names[d['end_atom_type']]}"
        + (":closure" if d["path_closure"] else ":open")
    )


def describe_s1(key: int, at_names: Sequence[str] | None = None, bt_names: Sequence[str] | None = None) -> str:
    at_names = at_names or atom_type_names()
    bt_names = bt_names or bond_type_names()
    d = decode_s1(key)
    nb = d["nbr_code"]
    return f"{at_names[d['root_atom_type']]}-[{bt_names[nb % C.N_BOND_TYPES]}]-{at_names[nb // C.N_BOND_TYPES]}"


# ---------------------------------------------------------------------------
# per-molecule record extraction
# ---------------------------------------------------------------------------


def molecule_keys(
    cache: Mapping[str, np.ndarray], a0: int, a1: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Return ``(atom_type_records, s1_keys, s2_keys, n_atoms)`` for one molecule.

    ``a0``/``a1`` are the molecule's atom offsets in the concatenated atom array.
    The rooted record order is exactly the historical one (root-major), and the
    returned arrays preserve multiplicity (one entry per historical occurrence).
    """
    atom_type = cache["atom_type"]
    nbr_ptr = cache["nbr_ptr"]
    path_ptr = cache["path_ptr"]
    n_atoms = int(a1 - a0)
    at = np.asarray(atom_type[a0:a1], dtype=np.int64)

    s1_lo, s1_hi = int(nbr_ptr[a0]), int(nbr_ptr[a1])
    deg1 = np.diff(np.asarray(nbr_ptr[a0 : a1 + 1], dtype=np.int64))
    root1 = np.repeat(np.arange(n_atoms, dtype=np.int64), deg1)
    nbr = np.asarray(cache["nbr_code"][s1_lo:s1_hi], dtype=np.int64)
    k1 = keys_s1(at[root1], nbr)

    s2_lo, s2_hi = int(path_ptr[a0]), int(path_ptr[a1])
    deg2 = np.diff(np.asarray(path_ptr[a0 : a1 + 1], dtype=np.int64))
    root2 = np.repeat(np.arange(n_atoms, dtype=np.int64), deg2)
    k2 = keys_s2(
        at[root2],
        np.asarray(cache["path_cat"][s2_lo:s2_hi]),
        np.asarray(cache["path_end63"][s2_lo:s2_hi]),
        np.asarray(cache["path_closure"][s2_lo:s2_hi]),
    )
    return at, k1, k2, n_atoms


def unique_counts(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if keys.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    uq, cnt = np.unique(keys, return_counts=True)
    return uq.astype(np.int64, copy=False), cnt.astype(np.int64, copy=False)


def address_tables(vocab: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """key -> global address lookup tables (``-1`` = not recorded)."""
    out: dict[str, np.ndarray] = {}
    for fam in C.FAMILIES:
        space = FAMILY_SPACE[fam]
        table = np.full(space, -1, dtype=np.int64)
        fam_vocab = vocab["families"][fam]
        base = int(fam_vocab["base"])
        for i, key in enumerate(fam_vocab["keys"]):
            table[int(key)] = base + i
        out[fam] = table
    return out


def family_of_address(addr: np.ndarray, vocab: Mapping[str, Any]) -> np.ndarray:
    """0=A, 1=S1, 2=S2 for each global address."""
    out = np.full(int(vocab["dim"]), 3, dtype=np.int8)
    for i, fam in enumerate(C.FAMILIES):
        v = vocab["families"][fam]
        out[int(v["base"]) : int(v["base"]) + int(v["size"])] = i
    return out


def count_molecule(
    at: np.ndarray,
    k1: np.ndarray,
    k2: np.ndarray,
    tables: Mapping[str, np.ndarray],
    n_atoms: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate one molecule into ``(addresses, counts, unrecorded_per_family)``."""
    scale = float(np.sqrt(max(n_atoms, 1)))
    addr_parts = []
    cnt_parts = []
    unrec = np.zeros(3, dtype=np.int64)
    for fi, (fam, keys) in enumerate((("A", at), ("S1", k1), ("S2", k2))):
        uq, cnt = unique_counts(keys)
        if uq.size == 0:
            continue
        addr = tables[fam][uq]
        keep = addr >= 0
        if not keep.all():
            unrec[fi] = int(cnt[~keep].sum())
        if keep.any():
            addr_parts.append(addr[keep])
            cnt_parts.append(cnt[keep])
    if not addr_parts:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), unrec
    addr = np.concatenate(addr_parts)
    cnt = np.concatenate(cnt_parts)
    order = np.argsort(addr, kind="stable")
    addr = addr[order]
    cnt = cnt[order]
    # keep the scale explicit so a caller cannot silently drop it
    assert scale > 0
    return addr, cnt, unrec


# ---------------------------------------------------------------------------
# CSR container
# ---------------------------------------------------------------------------


class StructureCSR:
    """CSR view over ``indices`` (int32 addresses) / ``counts`` (int16)."""

    def __init__(self, indptr: np.ndarray, indices: np.ndarray, counts: np.ndarray, n_atoms: np.ndarray,
                 unrecorded: np.ndarray, dim: int, rows: np.ndarray | None = None):
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.counts = np.asarray(counts, dtype=np.int16)
        self.n_atoms = np.asarray(n_atoms, dtype=np.int32)
        self.unrecorded = np.asarray(unrecorded, dtype=np.int32)
        self.dim = int(dim)
        self.rows = None if rows is None else np.asarray(rows, dtype=np.int64)
        if self.indptr.size != self.n_atoms.size + 1:
            raise ValueError("CSR indptr length mismatch")
        if self.indptr[-1] != self.counts.size:
            raise ValueError("CSR nnz mismatch")

    @property
    def n_rows(self) -> int:
        return int(self.n_atoms.size)

    def row_slice(self, row: int) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = int(self.indptr[row]), int(self.indptr[row + 1])
        return self.indices[lo:hi], self.counts[lo:hi]

    def batch(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorised gather of a batch.

        Returns ``(offsets, idx, vals, size_features_raw)`` where ``offsets`` is
        the embedding-bag offset array, ``vals = count / sqrt(n_atoms)`` and the
        size features are the raw (unstandardised) 5-d auxiliary block.
        """
        rows = np.asarray(rows, dtype=np.int64)
        lens = self.indptr[rows + 1] - self.indptr[rows]
        total = int(lens.sum())
        offsets = np.zeros(rows.size, dtype=np.int64)
        np.cumsum(lens[:-1], out=offsets[1:])
        if total:
            starts = self.indptr[rows]
            pos = np.repeat(starts - offsets, lens) + np.arange(total, dtype=np.int64)
            idx = self.indices[pos].astype(np.int64)
            cnt = self.counts[pos].astype(np.float32)
        else:  # pragma: no cover - every molecule has at least one atom record
            idx = np.zeros(0, dtype=np.int64)
            cnt = np.zeros(0, dtype=np.float32)
        scale = np.sqrt(np.maximum(self.n_atoms[rows], 1)).astype(np.float32)
        vals = cnt / np.repeat(scale, lens)
        size_raw = np.empty((rows.size, C.N_SIZE), dtype=np.float32)
        nat = self.n_atoms[rows].astype(np.float32)
        size_raw[:, 0] = np.log1p(nat)
        size_raw[:, 1] = np.log1p(self.n_bonds[rows].astype(np.float32))
        size_raw[:, 2:] = self.unrecorded[rows].astype(np.float32) / scale[:, None]
        return offsets, idx, vals, size_raw

    def set_n_bonds(self, n_bonds: np.ndarray) -> None:
        self.n_bonds = np.asarray(n_bonds, dtype=np.int32)

    def dense_blocks(self, rows: np.ndarray) -> np.ndarray:
        """Dense ``[B, dim]`` structure matrix (used for the equivalence check)."""
        rows = np.asarray(rows, dtype=np.int64)
        out = np.zeros((rows.size, self.dim), dtype=np.float32)
        for i, r in enumerate(rows.tolist()):
            addr, cnt = self.row_slice(r)
            if addr.size:
                out[i, addr] = cnt.astype(np.float32) / float(np.sqrt(max(int(self.n_atoms[r]), 1)))
        return out

    def save(self, path: Path | str) -> None:
        C.atomic_save_npz(
            path,
            indptr=self.indptr,
            indices=self.indices,
            counts=self.counts,
            n_atoms=self.n_atoms,
            n_bonds=self.n_bonds,
            unrecorded=self.unrecorded,
        )

    @classmethod
    def load(cls, path: Path | str, dim: int, rows: np.ndarray | None = None) -> "StructureCSR":
        with np.load(path, allow_pickle=False) as z:
            obj = cls(z["indptr"], z["indices"], z["counts"], z["n_atoms"], z["unrecorded"], dim, rows)
            obj.set_n_bonds(z["n_bonds"])
        return obj

    def identity(self) -> dict[str, Any]:
        h = __import__("hashlib").sha256()
        for name in ("indptr", "indices", "counts", "n_atoms", "n_bonds", "unrecorded"):
            h.update(name.encode())
            h.update(np.ascontiguousarray(getattr(self, name)).tobytes())
        return {
            "n_rows": self.n_rows,
            "dim": self.dim,
            "nnz": int(self.counts.size),
            "sha256": h.hexdigest(),
        }

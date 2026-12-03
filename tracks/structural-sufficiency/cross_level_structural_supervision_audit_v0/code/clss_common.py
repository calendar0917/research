"""Shared, label-free utilities for CLSS-v0.

This module never reads any property label.  It contains only graph identity,
fragmentation, capping, signatures, hashing and generic statistics helpers.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROUND = "cross-level-structural-supervision-audit-v0"
HASH_SALT = b"clss-v0|"


# ---------------------------------------------------------------------------
# paths / config / json
# ---------------------------------------------------------------------------

def repo_root() -> Path:
    here = Path(__file__).resolve()
    # .../tracks/structural-sufficiency/<round>/code/clss_common.py
    return here.parents[4]


def track_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def resolve(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    return p if p.is_absolute() else repo_root() / p


def load_config() -> dict[str, Any]:
    with open(track_dir() / "configs" / "frozen.json", "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | os.PathLike[str], chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def config_sha256(cfg: dict[str, Any]) -> str:
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256_text(raw)


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return round(obj, 10)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def json_dump(path: str | os.PathLike[str], obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(obj), f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def read_json(path: str | os.PathLike[str]) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def stable_hash_u64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


def obs_hash_u64(packed: np.ndarray) -> int:
    return int.from_bytes(hashlib.blake2b(HASH_SALT + packed.astype("<i4").tobytes(), digest_size=8).digest(), "little")


def quantiles(values: Sequence[float], qs: Sequence[float] = (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)) -> dict[str, float]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {}
    out = {}
    for q in qs:
        out[f"q{int(round(q * 100)):02d}"] = float(np.quantile(a, q))
    out["mean"] = float(np.mean(a))
    out["sd"] = float(np.std(a, ddof=0))
    out["n"] = int(len(a))
    return out


def distribution(values: Sequence[float], bins: int = 20) -> dict[str, Any]:
    a = np.asarray(values, dtype=np.float64)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return {"n": 0}
    hist, edges = np.histogram(a, bins=min(bins, max(1, len(a))))
    return {
        "n": int(len(a)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
        "mean": float(np.mean(a)),
        "sd": float(np.std(a, ddof=0)),
        "quantiles": quantiles(a),
        "histogram": {"counts": hist.astype(int).tolist(), "edges": [float(x) for x in edges]},
    }


# ---------------------------------------------------------------------------
# RDKit identity / fragmentation / capping
# ---------------------------------------------------------------------------

def parse_smiles(smiles: str) -> Chem.Mol | None:
    if smiles is None:
        return None
    try:
        return Chem.MolFromSmiles(str(smiles))
    except Exception:
        return None


def canon(mol: Chem.Mol, stereo: bool = True) -> str:
    return Chem.MolToSmiles(mol, isomericSmiles=bool(stereo), canonical=True)


def n_heavy(mol: Chem.Mol) -> int:
    return int(mol.GetNumHeavyAtoms())


def n_components(mol: Chem.Mol) -> int:
    return len(Chem.GetMolFrags(mol))


def _atom_props(atom: Chem.Atom) -> tuple:
    return (
        int(atom.GetAtomicNum()),
        int(atom.GetFormalCharge()),
        bool(atom.GetIsAromatic()),
        int(atom.GetIsotope()),
        str(atom.GetChiralTag()),
        int(atom.GetNumRadicalElectrons()),
        int(atom.GetNumExplicitHs()),
        bool(atom.GetNoImplicit()),
        int(atom.GetAtomMapNum()),
    )


def _bond_props(bond: Chem.Bond) -> tuple:
    return (
        str(bond.GetBondType()),
        bool(bond.GetIsAromatic()),
        str(bond.GetStereo()),
        bool(bond.GetIsConjugated()),
    )


def find_dummies(mol: Chem.Mol) -> list[int]:
    return [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 0]


def fragment_key_from_mol(mol: Chem.Mol, keep: Iterable[int], dummy_src: int) -> str:
    """Build a rooted fragment key: keep ``keep`` plus ``dummy_src`` as dummy.

    The dummy keeps the original bond slot and is attached to the cut neighbour
    on the kept side; all dummy atom properties are reset exactly as in the
    historical SFEC implementation.
    """
    keep_set = {int(x) for x in keep}
    keep_set.add(int(dummy_src))
    ordered = sorted(keep_set)
    newidx = {old: i for i, old in enumerate(ordered)}
    rw = Chem.RWMol(mol)
    for old in range(rw.GetNumAtoms() - 1, -1, -1):
        if old not in keep_set:
            rw.RemoveAtom(old)
    d = newidx[int(dummy_src)]
    a = rw.GetAtomWithIdx(d)
    a.SetAtomicNum(0)
    a.SetFormalCharge(0)
    a.SetIsAromatic(False)
    a.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    a.SetNoImplicit(True)
    a.SetNumExplicitHs(0)
    a.SetNumRadicalElectrons(0)
    a.SetIsotope(0)
    a.SetAtomMapNum(0)
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    nbrs = m.GetAtomWithIdx(d).GetNeighbors()
    if len(nbrs) != 1:
        raise RuntimeError(f"fragment dummy has {len(nbrs)} neighbours")
    return canon(m)


def cap_fragment(fragment_key: str) -> dict[str, Any]:
    """Hydrogen-terminate a rooted fragment and verify the operation.

    Returns a dict with the capped canonical isomeric SMILES (``cap``), the
    root atom index in the fragment, whether the root carries defined
    tetrahedral chirality, and legality flags.  No property value is computed.
    """
    out: dict[str, Any] = {
        "cap": None,
        "legal": False,
        "error": None,
        "n_heavy": None,
        "root_idx": None,
        "root_symbol": None,
        "chiral_root_before": None,
        "chiral_root_after": None,
        "stereo_preserved": None,
        "atom_props_preserved": None,
        "bond_props_preserved": None,
        "n_dummies": None,
    }
    try:
        mol = Chem.MolFromSmiles(fragment_key)
        if mol is None:
            out["error"] = "parse_failed"
            return out
        dummies = find_dummies(mol)
        out["n_dummies"] = len(dummies)
        if len(dummies) != 1:
            out["error"] = f"n_dummies={len(dummies)}"
            return out
        d = dummies[0]
        dn = mol.GetAtomWithIdx(d).GetNeighbors()
        if len(dn) != 1:
            out["error"] = f"dummy_neighbours={len(dn)}"
            return out
        root = int(dn[0].GetIdx())
        out["root_idx"] = root
        out["root_symbol"] = mol.GetAtomWithIdx(root).GetSymbol()
        out["chiral_root_before"] = str(mol.GetAtomWithIdx(root).GetChiralTag())
        out["n_heavy"] = n_heavy(mol)

        # Snapshot non-dummy atom and bond properties.
        atoms_before = {a.GetIdx(): _atom_props(a) for a in mol.GetAtoms() if a.GetIdx() != d}
        bonds_before = {}
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i == d or j == d:
                continue
            bonds_before[tuple(sorted((i, j)))] = _bond_props(b)

        rw = Chem.RWMol(mol)
        h = rw.GetAtomWithIdx(d)
        h.SetAtomicNum(1)
        h.SetFormalCharge(0)
        h.SetIsAromatic(False)
        h.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        h.SetNoImplicit(True)
        h.SetNumExplicitHs(0)
        h.SetNumRadicalElectrons(0)
        h.SetIsotope(0)
        h.SetAtomMapNum(0)
        capped = rw.GetMol()
        Chem.SanitizeMol(capped)

        out["chiral_root_after"] = str(capped.GetAtomWithIdx(root).GetChiralTag())
        # Atom indices are unchanged by RWMol replacement; compare all except dummy.
        atoms_after = {a.GetIdx(): _atom_props(a) for a in capped.GetAtoms() if a.GetIdx() != d}
        bonds_after = {}
        for b in capped.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i == d or j == d:
                continue
            bonds_after[tuple(sorted((i, j)))] = _bond_props(b)
        out["atom_props_preserved"] = atoms_before == atoms_after
        out["bond_props_preserved"] = bonds_before == bonds_after
        out["stereo_preserved"] = out["chiral_root_before"] == out["chiral_root_after"]

        if not out["atom_props_preserved"] or not out["bond_props_preserved"]:
            out["error"] = "property_changed"
            return out
        if not out["stereo_preserved"]:
            out["error"] = "stereo_changed_by_cap"
            return out

        no_h = Chem.RemoveHs(capped)
        if n_components(no_h) != 1:
            out["error"] = "cap_not_single_component"
            return out
        out["cap"] = canon(no_h)
        out["legal"] = True
        return out
    except Exception as exc:  # noqa: BLE001 - record and exclude, never crash Phase A
        out["error"] = f"{type(exc).__name__}:{exc}"
        return out



def cap_fragment_fast(fragment_key: str) -> tuple[str | None, bool, bool, str | None]:
    """Lightweight dummy->H cap used for bulk C-side support statistics.

    Returns ``(cap_smiles, legal, root_chiral, error)``.  The full
    :func:`cap_fragment` is used for every S-side occurrence and for samples.
    """
    try:
        mol = Chem.MolFromSmiles(fragment_key)
        if mol is None:
            return None, False, False, "parse_failed"
        dummies = find_dummies(mol)
        if len(dummies) != 1:
            return None, False, False, f"n_dummies={len(dummies)}"
        d = dummies[0]
        dn = mol.GetAtomWithIdx(d).GetNeighbors()
        if len(dn) != 1:
            return None, False, False, f"dummy_neighbours={len(dn)}"
        root = int(dn[0].GetIdx())
        root_chiral = mol.GetAtomWithIdx(root).GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED
        rw = Chem.RWMol(mol)
        h = rw.GetAtomWithIdx(d)
        h.SetAtomicNum(1)
        h.SetFormalCharge(0)
        h.SetIsAromatic(False)
        h.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
        h.SetNoImplicit(True)
        h.SetNumExplicitHs(0)
        h.SetNumRadicalElectrons(0)
        h.SetIsotope(0)
        h.SetAtomMapNum(0)
        capped = rw.GetMol()
        Chem.SanitizeMol(capped)
        no_h = Chem.RemoveHs(capped)
        if n_components(no_h) != 1:
            return None, False, bool(root_chiral), "cap_not_single_component"
        return canon(no_h), True, bool(root_chiral), None
    except Exception as exc:  # noqa: BLE001
        return None, False, False, f"{type(exc).__name__}:{exc}"

def reconstruct_parent(s_key: str, c_key: str, bond_type: int = 1) -> dict[str, Any]:
    """Reconnect rooted S/C fragments and return exact/graph comparison data."""
    out = {
        "ok": False,
        "graph_ok": False,
        "smiles": None,
        "error": None,
        "s_root_idx": None,
        "c_root_idx": None,
    }
    try:
        ms = Chem.MolFromSmiles(s_key)
        mc = Chem.MolFromSmiles(c_key)
        if ms is None or mc is None:
            out["error"] = "parse_failed"
            return out
        ds = find_dummies(ms)
        dc = find_dummies(mc)
        if len(ds) != 1 or len(dc) != 1:
            out["error"] = "dummy_count"
            return out
        rs = ms.GetAtomWithIdx(ds[0]).GetNeighbors()
        rc = mc.GetAtomWithIdx(dc[0]).GetNeighbors()
        if len(rs) != 1 or len(rc) != 1:
            out["error"] = "root_count"
            return out
        rs_idx = int(rs[0].GetIdx())
        rc_idx = int(rc[0].GetIdx())
        out["s_root_idx"] = rs_idx
        out["c_root_idx"] = rc_idx

        rws = Chem.RWMol(ms)
        rwc = Chem.RWMol(mc)
        rws.RemoveAtom(ds[0])
        rwc.RemoveAtom(dc[0])
        rs2 = rs_idx - (1 if ds[0] < rs_idx else 0)
        rc2 = rc_idx - (1 if dc[0] < rc_idx else 0)
        comb = Chem.RWMol(Chem.CombineMols(rws.GetMol(), rwc.GetMol()))
        bt = {
            1: Chem.BondType.SINGLE,
            2: Chem.BondType.DOUBLE,
            3: Chem.BondType.TRIPLE,
            4: Chem.BondType.AROMATIC,
        }.get(int(bond_type), Chem.BondType.SINGLE)
        comb.AddBond(rs2, rws.GetNumAtoms() + rc2, bt)
        mol = comb.GetMol()
        Chem.SanitizeMol(mol)
        out["smiles"] = canon(mol)
        out["ok"] = True
        return out
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}:{exc}"
        return out


def same_graph(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    ma = Chem.MolFromSmiles(a)
    mb = Chem.MolFromSmiles(b)
    if ma is None or mb is None:
        return False
    return canon(ma, stereo=False) == canon(mb, stereo=False)


# ---------------------------------------------------------------------------
# composition signature / scaffold
# ---------------------------------------------------------------------------

def composition_signature(mol: Chem.Mol, halogen_grouped: bool = False) -> tuple:
    elements: dict[str, int] = {}
    charges: dict[str, int] = {}
    hydrogens: dict[str, int] = {}
    aromatic_atoms = 0
    for atom in mol.GetAtoms():
        z = int(atom.GetAtomicNum())
        if halogen_grouped and z in (9, 17, 35, 53):
            el = "HAL"
        else:
            el = atom.GetSymbol()
        elements[el] = elements.get(el, 0) + 1
        q = int(atom.GetFormalCharge())
        charges[str(q)] = charges.get(str(q), 0) + 1
        h = int(atom.GetTotalNumHs())
        hb = "4+" if h >= 4 else str(h)
        hydrogens[hb] = hydrogens.get(hb, 0) + 1
        if atom.GetIsAromatic():
            aromatic_atoms += 1
    bonds: dict[str, int] = {}
    for bond in mol.GetBonds():
        if bond.GetIsAromatic():
            t = "AROMATIC"
        else:
            t = str(bond.GetBondType())
        bonds[t] = bonds.get(t, 0) + 1
    heavy = n_heavy(mol)
    return (
        heavy,
        tuple(sorted(elements.items())),
        tuple(sorted(charges.items(), key=lambda x: int(x[0]))),
        aromatic_atoms,
        heavy - aromatic_atoms,
        tuple(sorted(hydrogens.items())),
        tuple(sorted(bonds.items())),
    )


def signature_dict(sig: tuple) -> dict[str, Any]:
    heavy, elements, charges, arom, nonarom, hydrogens, bonds = sig
    return {
        "heavy_atoms": int(heavy),
        "elements": {k: int(v) for k, v in elements},
        "formal_charges": {k: int(v) for k, v in charges},
        "aromatic_atoms": int(arom),
        "nonaromatic_atoms": int(nonarom),
        "hydrogen_counts": {k: int(v) for k, v in hydrogens},
        "bond_types": {k: int(v) for k, v in bonds},
    }


def scaffold_smiles(mol: Chem.Mol) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=True)
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# arrays / panels / stats
# ---------------------------------------------------------------------------

def unique_rows_with_first(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unique rows and the first original index for each unique row.

    ``arr`` must be 2-D.  Rows are compared exactly.
    """
    a = np.ascontiguousarray(arr)
    if len(a) == 0:
        return a.copy(), np.zeros(0, dtype=np.int64)
    order = np.lexsort(tuple(a[:, j] for j in range(a.shape[1] - 1, -1, -1)))
    sa = a[order]
    keep = np.r_[True, np.any(sa[1:] != sa[:-1], axis=1)]
    uniq = sa[keep]
    first = order[np.flatnonzero(keep)]
    return uniq, first


def greedy_disjoint(
    obs: np.ndarray,
    *,
    col_C: int,
    col_A: int,
    col_B: int,
    col_molA: int,
    col_molB: int,
    hashes: np.ndarray,
) -> np.ndarray:
    """Greedy PANEL-DISJOINT selection in fixed hash order.

    Returns selected row indices into ``obs``.
    """
    if len(obs) == 0:
        return np.zeros(0, dtype=np.int64)
    order = lexsort_with_hash(obs, hashes)
    used_anchor: set[int] = set()
    used_parent: set[int] = set()
    used_context: set[int] = set()
    selected: list[int] = []
    for k in order:
        C = int(obs[k, col_C])
        A = int(obs[k, col_A])
        B = int(obs[k, col_B])
        ma = int(obs[k, col_molA])
        mb = int(obs[k, col_molB])
        if A in used_anchor or B in used_anchor:
            continue
        if ma in used_parent or mb in used_parent:
            continue
        if C in used_context:
            continue
        used_anchor.add(A)
        used_anchor.add(B)
        used_parent.add(ma)
        used_parent.add(mb)
        used_context.add(C)
        selected.append(int(k))
    return np.asarray(selected, dtype=np.int64)


def lexsort_with_hash(obs: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """Hash-primary order with full-row lexicographic tie-break."""
    keys = [hashes]
    for j in range(obs.shape[1] - 1, -1, -1):
        keys.append(obs[:, j])
    return np.lexsort(tuple(keys))


def pearson(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 2:
        return float("nan")
    sa, sb = np.std(a), np.std(b)
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def rankdata_average(x: Sequence[float]) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(len(a), dtype=np.float64)
    i = 0
    while i < len(a):
        j = i + 1
        while j < len(a) and a[order[j]] == a[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 2:
        return float("nan")
    return pearson(rankdata_average(a), rankdata_average(b))


def sign_agreement(x: Sequence[float], y: Sequence[float]) -> dict[str, Any]:
    a = np.asarray(x, dtype=np.float64)
    b = np.asarray(y, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b) & (a != 0) & (b != 0)
    a, b = a[m], b[m]
    n = int(len(a))
    if n == 0:
        return {"n_nonzero": 0, "agreement": None, "same": 0, "opposite": 0,
                "positive_positive": 0, "positive_negative": 0,
                "negative_positive": 0, "negative_negative": 0}
    same = int(np.sum(np.sign(a) == np.sign(b)))
    pp = int(np.sum((a > 0) & (b > 0)))
    pn = int(np.sum((a > 0) & (b < 0)))
    np_ = int(np.sum((a < 0) & (b > 0)))
    nn = int(np.sum((a < 0) & (b < 0)))
    return {
        "n_nonzero": n,
        "agreement": same / n,
        "same": same,
        "opposite": n - same,
        "positive_positive": pp,
        "positive_negative": pn,
        "negative_positive": np_,
        "negative_negative": nn,
    }


def mae_rmse(pred: Sequence[float], true: Sequence[float]) -> dict[str, float]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(true, dtype=np.float64)
    m = np.isfinite(p) & np.isfinite(t)
    p, t = p[m], t[m]
    if len(p) == 0:
        return {"n": 0, "mae": None, "rmse": None, "median_ae": None}
    err = p - t
    return {
        "n": int(len(p)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "median_ae": float(np.median(np.abs(err))),
    }


def nanmedian(values: Sequence[float]) -> tuple[float, int, int]:
    a = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(a)
    n = int(len(a))
    n_nan = int(np.sum(~finite))
    if not np.any(finite):
        return float("nan"), n, n_nan
    return float(np.median(a[finite])), n, n_nan


class Timer:
    def __init__(self, name: str):
        self.name = name
        self.t0 = time.perf_counter()
        self.cpu0 = time.process_time()

    def stop(self) -> dict[str, float]:
        return {
            "name": self.name,
            "wall_seconds": round(time.perf_counter() - self.t0, 3),
            "cpu_seconds": round(time.process_time() - self.cpu0, 3),
        }


def peak_rss_mb() -> float:
    try:
        import resource

        return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    except Exception:
        return float("nan")

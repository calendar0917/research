"""Structural data assembly for CLSS-v0.  No property label is read here."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem

import clss_common as C

ACCESS_LOG: list[dict[str, Any]] = []


def _log_access(kind: str, path: str | Path, detail: Any = None) -> None:
    ACCESS_LOG.append({"kind": kind, "path": str(path), "detail": detail})


# ---------------------------------------------------------------------------
# shared library container
# ---------------------------------------------------------------------------

@dataclass
class Library:
    identities: list[str]
    id_index: dict[str, int]
    n_heavy: np.ndarray
    n_components: np.ndarray
    row_ids: list[list[int]]
    representative_raw: list[str]
    mols: list[Chem.Mol | None]
    is_anchor: np.ndarray
    is_parent: np.ndarray
    dataset: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.identities)

    def anchor_ids(self) -> np.ndarray:
        return np.flatnonzero(self.is_anchor)

    def parent_ids(self) -> np.ndarray:
        return np.flatnonzero(self.is_parent)

    def row_count(self, idx: int) -> int:
        return len(self.row_ids[idx])

    def all_row_counts(self) -> np.ndarray:
        return np.asarray([len(x) for x in self.row_ids], dtype=np.int32)


# ---------------------------------------------------------------------------
# MolLipo
# ---------------------------------------------------------------------------

def load_mollipo_bundle(cfg: dict[str, Any]) -> tuple[Library, list[dict[str, Any]], dict[str, Any]]:
    path = C.resolve(cfg["paths"]["mollipo_npz"])
    _log_access("npz", path, {"members_accessed": cfg["datasets"]["mollipo"]["npz_members_structural"]})
    z = np.load(path, allow_pickle=False)
    names = set(z.files)
    required = ["row_ids_train", "raw_train_smiles", "raw_train_n_components",
                "raw_train_atom_ptr", "raw_train_edge_ptr",
                "raw_train_atom_class", "raw_train_edge_class"]
    missing = [x for x in required if x not in names]
    if missing:
        raise RuntimeError(f"MolLipo npz missing structural members: {missing}")
    row_ids = np.asarray(z["row_ids_train"], dtype=np.int64)
    raw = [str(x) for x in z["raw_train_smiles"]]
    ncomp_raw = np.asarray(z["raw_train_n_components"], dtype=np.int32)
    atom_ptr = np.asarray(z["raw_train_atom_ptr"], dtype=np.int64)
    edge_ptr = np.asarray(z["raw_train_edge_ptr"], dtype=np.int64)
    atom_class = np.asarray(z["raw_train_atom_class"])
    edge_class = np.asarray(z["raw_train_edge_class"])

    identities: list[str] = []
    raw_rep: list[str] = []
    mols: list[Chem.Mol | None] = []
    ncomp: list[int] = []
    nheavy: list[int] = []
    id_index: dict[str, int] = {}
    row_lists: list[list[int]] = []
    parse_fail = 0
    multi = 0
    mismatch_atom = 0
    mismatch_bond = 0
    for i, s in enumerate(raw):
        mol = C.parse_smiles(s)
        if mol is None:
            parse_fail += 1
            continue
        key = C.canon(mol)
        nc = C.n_components(mol)
        if nc != int(ncomp_raw[i]):
            mismatch += 1
        # raw graph consistency
        n_atoms_graph = int(atom_ptr[i + 1] - atom_ptr[i])
        n_bonds_graph = int(edge_ptr[i + 1] - edge_ptr[i])
        if n_atoms_graph != mol.GetNumAtoms():
            mismatch_atom += 1
        if n_bonds_graph not in (mol.GetNumBonds(), 2 * mol.GetNumBonds()):
            mismatch_bond += 1
        if nc != 1:
            multi += 1
        if key not in id_index:
            id_index[key] = len(identities)
            identities.append(key)
            raw_rep.append(s)
            mols.append(mol)
            ncomp.append(nc)
            nheavy.append(C.n_heavy(mol))
            row_lists.append([])
        j = id_index[key]
        row_lists[j].append(int(row_ids[i]))

    lib = Library(
        identities=identities,
        id_index=id_index,
        n_heavy=np.asarray(nheavy, dtype=np.int32),
        n_components=np.asarray(ncomp, dtype=np.int32),
        row_ids=row_lists,
        representative_raw=raw_rep,
        mols=mols,
        is_anchor=np.asarray([(x <= int(cfg["roles"]["anchor_max_heavy"]) and nc == 1)
                              for x, nc in zip(nheavy, ncomp)], dtype=bool),
        is_parent=np.asarray([(x >= int(cfg["roles"]["parent_min_heavy"]) and nc == 1)
                              for x, nc in zip(nheavy, ncomp)], dtype=bool),
        dataset="mollipo",
        meta={
            "npz": str(path),
            "npz_sha256": C.sha256_file(path),
            "n_rows_train": int(len(raw)),
            "n_unique_identities": len(identities),
            "parse_fail_rows": parse_fail,
            "multi_component_rows": multi,
            "graph_smiles_atom_mismatch_rows": mismatch_atom,
            "graph_smiles_bond_mismatch_rows": mismatch_bond,
            "row_id_min": int(row_ids.min()),
            "row_id_max": int(row_ids.max()),
        },
    )
    _log_access("npz", path, {"train_rows": len(raw), "identities": len(identities)})

    cells = build_mollipo_cells(cfg, lib)
    stereo_meta = filter_mollipo_stereo(cfg, lib, cells)
    lib.meta.update(stereo_meta)
    return lib, cells, lib.meta


def build_mollipo_cells(cfg: dict[str, Any], lib: Library) -> list[dict[str, Any]]:
    max_s = int(cfg["roles"]["max_s_heavy"])
    min_c = int(cfg["roles"]["min_env_heavy"])
    cells: list[dict[str, Any]] = []
    for pid in lib.parent_ids().tolist():
        mol = lib.mols[pid]
        if mol is None:
            continue
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            u, v = int(bond.GetBeginAtomIdx()), int(bond.GetEndAtomIdx())
            rw = Chem.RWMol(mol)
            rw.RemoveBond(u, v)
            frags = Chem.GetMolFrags(rw)
            if len(frags) != 2:
                continue
            f0, f1 = set(frags[0]), set(frags[1])
            if u in f0:
                su, sv = f0, f1
            else:
                su, sv = f1, f0
            for side, other, dsrc, usrc in ((su, sv, v, u), (sv, su, u, v)):
                nS, nC = len(side), len(other)
                if nS < 1 or nS > max_s or nC < min_c:
                    continue
                try:
                    s_key = C.fragment_key_from_mol(mol, side, dsrc)
                    c_key = C.fragment_key_from_mol(mol, other, usrc)
                except Exception:
                    continue
                cap_s = C.cap_fragment(s_key)
                cap_c = C.cap_fragment(c_key)
                cap_s_ok = bool(cap_s["legal"] and cap_s["cap"] in lib.id_index
                                and lib.is_anchor[lib.id_index[cap_s["cap"]]])
                cap_c_ok = bool(cap_c["legal"] and cap_c["cap"] in lib.id_index)
                cells.append({
                    "parent_idx": int(pid),
                    "parent_identity": lib.identities[pid],
                    "cut_id": int(bond.GetIdx()),
                    "bond_type": 1,
                    "S_key": s_key,
                    "C_key": c_key,
                    "cap_S": cap_s["cap"],
                    "cap_C": cap_c["cap"],
                    "nS": int(nS),
                    "nC": int(nC),
                    "cap_S_ok": cap_s_ok,
                    "cap_C_ok": cap_c_ok,
                    "cap_S_status": cap_s["error"] if not cap_s["legal"] else "OK",
                    "cap_C_status": cap_c["error"] if not cap_c["legal"] else "OK",
                    "S_root_chiral": cap_s["chiral_root_before"] != str(Chem.ChiralType.CHI_UNSPECIFIED),
                    "C_root_chiral": cap_c["chiral_root_before"] != str(Chem.ChiralType.CHI_UNSPECIFIED),
                })
    # Deduplicate symmetry-equivalent cuts inside one parent.
    seen: dict[tuple, dict[str, Any]] = {}
    repeated = 0
    for cell in cells:
        key = (cell["parent_idx"], cell["S_key"], cell["C_key"], cell["bond_type"])
        if key in seen:
            seen[key]["duplicate_cut_count"] = seen[key].get("duplicate_cut_count", 1) + 1
            repeated += 1
            continue
        cell["duplicate_cut_count"] = 1
        seen[key] = cell
    out = list(seen.values())
    for cell in out:
        cell["cap_S_id"] = lib.id_index.get(cell["cap_S"], -1) if cell["cap_S"] else -1
        cell["cap_C_id"] = lib.id_index.get(cell["cap_C"], -1) if cell["cap_C"] else -1
    return out


def filter_mollipo_stereo(cfg: dict[str, Any], lib: Library,
                          cells: list[dict[str, Any]]) -> dict[str, Any]:
    """Reconstruct parents for cells that can enter a two-anchor observation.

    Exact isomeric reconstruction keeps the cell; graph-only reconstruction is
    marked AMBIGUOUS_STEREO and excluded from the main analysis.
    """
    contexts: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        if cell["cap_S_ok"]:
            contexts[(cell["C_key"], cell["bond_type"])].append(cell)
    n_need = 0
    n_exact = 0
    n_graph_only = 0
    n_error = 0
    bad: list[dict[str, Any]] = []
    for (c_key, b), entries in contexts.items():
        if len(entries) < 2:
            continue
        for cell in entries:
            n_need += 1
            parent = lib.identities[int(cell["parent_idx"])]
            rec = C.reconstruct_parent(cell["S_key"], c_key, int(b))
            cell["recon_smiles"] = rec["smiles"]
            cell["recon_ok"] = bool(rec["ok"])
            if not rec["ok"]:
                n_error += 1
                cell["stereo_ok"] = False
                if len(bad) < 10:
                    bad.append({"error": rec["error"], "S_key": cell["S_key"], "C_key": c_key})
                continue
            if rec["smiles"] == parent:
                n_exact += 1
                cell["stereo_ok"] = True
                cell["recon_status"] = "RECON_OK"
            elif C.same_graph(rec["smiles"], parent):
                n_graph_only += 1
                cell["stereo_ok"] = False
                cell["recon_status"] = "AMBIGUOUS_STEREO"
            else:
                n_error += 1
                cell["stereo_ok"] = False
                cell["recon_status"] = "RECON_FAIL"
                if len(bad) < 10:
                    bad.append({"recon": rec["smiles"], "parent": parent,
                                "S_key": cell["S_key"], "C_key": c_key})
    if n_error:
        raise RuntimeError(f"MolLipo parent reconstruction failure: {bad[:3]}")
    # Cells in single contexts cannot enter an observation; they keep True.
    for cell in cells:
        cell.setdefault("stereo_ok", True)
        cell.setdefault("recon_status", "NOT_REQUIRED")
    return {
        "stereo_cells_need_reconstruction": int(n_need),
        "stereo_cells_exact": int(n_exact),
        "stereo_cells_graph_only": int(n_graph_only),
        "stereo_cells_error": int(n_error),
    }


def mollipo_observations(cfg: dict[str, Any], lib: Library,
                         cells: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return obs int arrays and parent identity arrays.

    obs columns: C_id, bond, A, B, S_A_id, S_B_id
    parent columns: mol_A, mol_B
    """
    anchor_order = sorted(lib.anchor_ids().tolist(), key=lambda x: lib.identities[int(x)])
    anchor_rank = {int(i): r for r, i in enumerate(anchor_order)}
    contexts: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for cell in cells:
        if cell["cap_S_ok"] and cell.get("stereo_ok", True):
            contexts[(cell["C_key"], cell["bond_type"])].append(cell)
    s_keys = sorted({cell["S_key"] for cell in cells})
    s_id = {k: i for i, k in enumerate(s_keys)}
    ctx_keys = sorted([k for k, e in contexts.items() if len(e) >= 2],
                      key=lambda x: (x[0], x[1]))
    ctx_id = {k: i for i, k in enumerate(ctx_keys)}
    obs_list: list[tuple[int, int, int, int, int, int]] = []
    par_list: list[tuple[int, int]] = []
    same_cap = 0
    same_cap_keys: set[tuple] = set()
    raw = 0
    for c_key, b in ctx_keys:
        entries = contexts[(c_key, b)]
        by_s: dict[str, dict[str, Any]] = {}
        for e in entries:
            by_s.setdefault(e["S_key"], e)
        vals = sorted(by_s.values(), key=lambda e: e["S_key"])
        for i in range(len(vals)):
            for j in range(i + 1, len(vals)):
                ei, ej = vals[i], vals[j]
                ai, aj = int(ei["cap_S_id"]), int(ej["cap_S_id"])
                if ai == aj:
                    same_cap += 1
                    same_cap_keys.add((ai, ei["S_key"], ej["S_key"], c_key, b))
                    continue
                if anchor_rank[ai] < anchor_rank[aj]:
                    A, B = ai, aj
                    SA, SB = ei["S_key"], ej["S_key"]
                    ma, mb = ei["parent_idx"], ej["parent_idx"]
                else:
                    A, B = aj, ai
                    SA, SB = ej["S_key"], ei["S_key"]
                    ma, mb = ej["parent_idx"], ei["parent_idx"]
                raw += 1
                obs_list.append((ctx_id[(c_key, b)], b, A, B, s_id[SA], s_id[SB]))
                par_list.append((ma, mb))
    if obs_list:
        obs = np.asarray(obs_list, dtype=np.int64)
        parents = np.asarray(par_list, dtype=np.int64)
        check = np.column_stack([obs, parents])
        order = np.lexsort(tuple(check[:, j] for j in range(check.shape[1] - 1, -1, -1)))
        sc = check[order]
        dup = np.all(sc[1:, :6] == sc[:-1, :6], axis=1)
        bad = dup & np.any(sc[1:, 6:] != sc[:-1, 6:], axis=1)
        if np.any(bad):
            raise RuntimeError("MolLipo observation key maps to multiple parent identities")
        uniq, first = C.unique_rows_with_first(obs)
        obs = uniq
        parents = parents[first]
    else:
        obs = np.zeros((0, 6), dtype=np.int64)
        parents = np.zeros((0, 2), dtype=np.int64)
    meta = {
        "raw_pair_observations": int(raw),
        "dedup_observations": int(len(obs)),
        "same_cap_diff_root_pairs": int(len(same_cap_keys)),
        "same_cap_raw_pairs": int(same_cap),
        "S_keys": s_keys,
        "C_keys": [k[0] for k in ctx_keys],
        "C_bonds": [int(k[1]) for k in ctx_keys],
    }
    return obs.astype(np.int32), parents.astype(np.int32), meta


# ---------------------------------------------------------------------------
# PCQM
# ---------------------------------------------------------------------------

@dataclass
class PcqmBundle:
    lib: Library
    cells: dict[str, np.ndarray]
    obs: np.ndarray
    obs_parents: np.ndarray
    obs_cell_idx: np.ndarray
    S_info: dict[str, Any]
    C_info: dict[str, Any]
    cell_meta: dict[str, Any]
    meta: dict[str, Any]


def _load_train_split(cfg: dict[str, Any]) -> np.ndarray:
    import torch

    path = C.resolve(cfg["paths"]["pcqm_split_dict"])
    _log_access("torch", path, {"keys": ["train"]})
    d = torch.load(path, map_location="cpu", weights_only=False)
    return np.asarray(d["train"], dtype=np.int64)


def load_pcqm_bundle(cfg: dict[str, Any], prefix_tag: str) -> PcqmBundle:
    prefixes = {x["tag"]: x for x in cfg["datasets"]["pcqm"]["prefixes"]}
    if prefix_tag not in prefixes:
        raise ValueError(prefix_tag)
    spec = prefixes[prefix_tag]
    n_rows = int(spec["rows"])
    asset = C.resolve(cfg["paths"][spec["asset"]])
    gids_path = C.resolve(cfg["paths"]["pcqm_gids"])
    smiles_path = C.resolve(cfg["paths"]["pcqm_smiles"])

    gids = np.load(gids_path, mmap_mode="r")[:n_rows].astype(np.int64)
    _log_access("npy", gids_path, {"rows": n_rows})
    train = _load_train_split(cfg)
    train_set = np.zeros(int(max(train.max(), gids.max()) + 1), dtype=bool)
    train_set[train] = True
    if not np.all(train_set[gids]):
        bad = int(np.sum(~train_set[gids]))
        raise RuntimeError(f"DATA_ISOLATION: {bad} PCQM gids are outside official Train")

    M = pq.read_table(asset.with_suffix(".M.parquet"),
                      columns=["mol_id", "mol_key", "split_id", "row_id", "n_atoms", "scaffold_id"]).to_pydict()
    _log_access("parquet", asset.with_suffix(".M.parquet"), {"rows": len(M["mol_id"])})
    mol_id = np.asarray(M["mol_id"], dtype=np.int64)
    mol_key = [str(x) for x in M["mol_key"]]
    n_atoms = np.asarray(M["n_atoms"], dtype=np.int32)
    rep_row = np.asarray(M["row_id"], dtype=np.int64)
    split_id = np.asarray(M["split_id"], dtype=np.int32)
    if not np.all(split_id == 0):
        raise RuntimeError("DATA_ISOLATION: PCQM M table contains non-Train split_id")
    gid_set = set(int(x) for x in gids.tolist())
    if not all(int(x) in gid_set for x in rep_row.tolist()):
        raise RuntimeError("DATA_ISOLATION: PCQM M row_id outside permitted prefix")
    if len(set(mol_key)) != len(mol_key):
        raise RuntimeError("PCQM M table has duplicate complete identities")

    id_index = {k: i for i, k in enumerate(mol_key)}
    # Stream the permitted prefix of smiles.jsonl and map every row to a mol_id.
    row_mol = np.full(n_rows, -1, dtype=np.int32)
    parse_fail = 0
    unmapped = 0
    t0 = time.perf_counter()
    with open(smiles_path, "r", encoding="utf-8") as f:
        for i in range(n_rows):
            line = f.readline()
            if not line:
                raise RuntimeError(f"smiles.jsonl shorter than permitted prefix at row {i}")
            raw = json.loads(line)
            mol = C.parse_smiles(raw)
            if mol is None:
                parse_fail += 1
                continue
            key = C.canon(mol)
            j = id_index.get(key)
            if j is None:
                unmapped += 1
                continue
            row_mol[i] = j
    _log_access("jsonl", smiles_path, {"rows": n_rows, "seconds": round(time.perf_counter() - t0, 2)})

    # M row_id must map back to the same mol_id.
    gid_to_pos = np.full(int(gids.max()) + 1, -1, dtype=np.int32)
    gid_to_pos[gids] = np.arange(n_rows, dtype=np.int32)
    m_pos = gid_to_pos[rep_row]
    if np.any(m_pos < 0):
        raise RuntimeError("PCQM M representative row not in permitted prefix")
    bad_map = int(np.sum(row_mol[m_pos] != mol_id))
    if bad_map:
        raise RuntimeError(f"PCQM row->identity map disagrees with M table for {bad_map} rows")

    # Row ids per mol_id.
    order = np.argsort(row_mol, kind="stable")
    sorted_mol = row_mol[order]
    sorted_gid = gids[order]
    starts = np.flatnonzero(np.r_[True, sorted_mol[1:] != sorted_mol[:-1]])
    ends = np.r_[starts[1:], len(sorted_mol)]
    row_lists: list[list[int]] = [[] for _ in range(len(mol_key))]
    for s, e, mid in zip(starts, ends, sorted_mol[starts]):
        if int(mid) >= 0:
            row_lists[int(mid)] = sorted_gid[s:e].astype(int).tolist()

    lib = Library(
        identities=mol_key,
        id_index=id_index,
        n_heavy=n_atoms,
        n_components=np.ones(len(mol_key), dtype=np.int32),
        row_ids=row_lists,
        representative_raw=[mol_key[i] for i in range(len(mol_key))],
        mols=[None] * len(mol_key),
        is_anchor=(n_atoms <= int(cfg["roles"]["anchor_max_heavy"])),
        is_parent=(n_atoms >= int(cfg["roles"]["parent_min_heavy"])),
        dataset=prefix_tag,
        meta={
            "asset": str(asset),
            "n_rows": n_rows,
            "n_identities": len(mol_key),
            "parse_fail_rows": parse_fail,
            "unmapped_rows": unmapped,
            "gids_in_official_train": int(np.sum(train_set[gids])),
            "row_identity_mismatch": bad_map,
        },
    )

    S = pq.read_table(asset.with_suffix(".S.parquet")).to_pydict()
    _log_access("parquet", asset.with_suffix(".S.parquet"), {"rows": len(S["S_id"])})
    S_info = build_pcqm_S_info(S, lib)
    cells, obs, obs_parents, obs_cell_idx, C_info, cell_meta = build_pcqm_cells_obs(
        cfg, asset, lib, S_info, asset.with_suffix(".C.parquet")
    )
    meta = dict(lib.meta)
    meta.update({
        "cell_meta": cell_meta,
        "S_info": {k: v for k, v in S_info.items() if k not in ("cap", "root_chiral")},
        "C_info_summary": C_info["summary"],
    })
    return PcqmBundle(lib=lib, cells=cells, obs=obs, obs_parents=obs_parents,
                      obs_cell_idx=obs_cell_idx, S_info=S_info, C_info=C_info,
                      cell_meta=cell_meta, meta=meta)


def build_pcqm_S_info(S: dict[str, Any], lib: Library) -> dict[str, Any]:
    keys = [str(x) for x in S["S_key"]]
    cap = []
    legal = []
    cap_id = []
    root_chiral = []
    status = []
    for k in keys:
        r = C.cap_fragment(k)
        cap.append(r["cap"])
        legal.append(bool(r["legal"]))
        cid = lib.id_index.get(r["cap"], -1) if r["cap"] else -1
        cap_id.append(cid)
        root_chiral.append(bool(r["chiral_root_before"] != str(Chem.ChiralType.CHI_UNSPECIFIED)))
        status.append("OK" if r["legal"] else str(r["error"]))
    cap_id_arr = np.asarray(cap_id, dtype=np.int32)
    cap_ok = np.asarray([(cid >= 0 and bool(lib.is_anchor[cid])) for cid in cap_id_arr], dtype=bool)
    return {
        "S_id": np.asarray(S["S_id"], dtype=np.int32),
        "S_key": keys,
        "nS": np.asarray(S["nS"], dtype=np.int32),
        "cap": cap,
        "cap_id": cap_id_arr,
        "cap_ok": cap_ok,
        "legal": np.asarray(legal, dtype=bool),
        "root_chiral": np.asarray(root_chiral, dtype=bool),
        "status": status,
        "n_types": len(keys),
        "n_cap_ok_types": int(cap_ok.sum()),
        "n_legal_types": int(np.sum(legal)),
        "n_root_chiral_types": int(np.sum(root_chiral)),
    }


def build_pcqm_C_info(path: Path, lib: Library) -> dict[str, Any]:
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    cap_ok = np.zeros(n, dtype=bool)
    legal = np.zeros(n, dtype=bool)
    root_chiral = np.zeros(n, dtype=bool)
    cap_ids = np.full(n, -1, dtype=np.int32)
    offset = 0
    t0 = time.perf_counter()
    for batch in pf.iter_batches(batch_size=100_000, columns=["C_key"]):
        keys = batch.column(0).to_pylist()
        for k in keys:
            r = C.cap_fragment(str(k))
            idx = offset
            legal[idx] = bool(r["legal"])
            root_chiral[idx] = bool(r["chiral_root_before"] != str(Chem.ChiralType.CHI_UNSPECIFIED))
            if r["legal"] and r["cap"] in lib.id_index:
                cid = lib.id_index[r["cap"]]
                cap_ids[idx] = cid
                cap_ok[idx] = True
            offset += 1
    if offset != n:
        raise RuntimeError(f"C parquet row count mismatch {offset} vs {n}")
    _log_access("parquet", path, {"rows": n, "c_side_cap_seconds": round(time.perf_counter() - t0, 2)})
    return {
        "cap_ok": cap_ok,
        "legal": legal,
        "root_chiral": root_chiral,
        "cap_id": cap_ids,
        "summary": {
            "n_types": int(n),
            "n_legal_types": int(legal.sum()),
            "n_cap_in_library_types": int(cap_ok.sum()),
            "n_root_chiral_types": int(root_chiral.sum()),
            "seconds": round(time.perf_counter() - t0, 2),
        },
    }


def build_pcqm_cells_obs(cfg: dict[str, Any], asset: Path, lib: Library,
                         S_info: dict[str, Any], C_path: Path
                         ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    z = np.load(asset.with_suffix(".npz"), allow_pickle=False)
    _log_access("npz", asset.with_suffix(".npz"), {"members": z.files})
    Cid = np.asarray(z["C_id"], dtype=np.int64)
    Sid = np.asarray(z["S_id"], dtype=np.int64)
    Mid = np.asarray(z["mol_id"], dtype=np.int64)
    B = np.asarray(z["bond_type"], dtype=np.int64)
    cut = np.asarray(z["cut_id"], dtype=np.int64)
    split = np.asarray(z["split_id"], dtype=np.int64)
    reasm_graph = np.asarray(z["reasm_graph"], dtype=np.int8)
    reasm_stereo = np.asarray(z["reasm_stereo"], dtype=np.int8)
    n_atoms = lib.n_heavy[Mid]
    if not np.all(split == 0):
        raise RuntimeError("DATA_ISOLATION: PCQM cells contain non-Train split_id")
    if not np.all(B == 1):
        raise RuntimeError("Unexpected non-single PCQM cut bond type")
    parent_ok = n_atoms >= int(cfg["roles"]["parent_min_heavy"])
    cap_ok = S_info["cap_ok"][Sid]
    mask = parent_ok & cap_ok
    parent_idx = np.flatnonzero(parent_ok)
    raw_legal = np.stack([Cid[parent_idx], B[parent_idx], Sid[parent_idx], Mid[parent_idx]], axis=1)
    legal_uniq, _ = C.unique_rows_with_first(raw_legal)
    n_unique_legal_cells = int(len(legal_uniq))
    n_unique_legal_parents = int(len(np.unique(legal_uniq[:, 3])))
    idx = np.flatnonzero(mask)
    needed_cids = np.unique(Cid[idx])
    C_info = build_pcqm_C_info_needed(C_path, lib, needed_cids)
    raw = np.stack([Cid[idx], B[idx], Sid[idx], Mid[idx]], axis=1)
    uniq, first = C.unique_rows_with_first(raw)
    cell_idx = idx[first]
    # Parent identity must be unique for a given (C,S,b).
    # check via grouping on (C,b,S)
    order = np.lexsort((uniq[:, 2], uniq[:, 1], uniq[:, 0]))
    su = uniq[order]
    same = np.all(su[1:, [0, 1, 2]] == su[:-1, [0, 1, 2]], axis=1)
    if np.any(same):
        # same structural cell with different mol_id: identity inconsistency
        raise RuntimeError("PCQM cell identity: same (C,S,b) maps to multiple mol_id")

    Cv = uniq[:, 0].astype(np.int64)
    Bv = uniq[:, 1].astype(np.int64)
    Sv = uniq[:, 2].astype(np.int64)
    Mv = uniq[:, 3].astype(np.int64)

    # Contexts and the subset that can produce observations.
    ctx = Cv * 8 + Bv
    order = np.lexsort((Sv, ctx))
    Cs, Bs, Ss, Ms = Cv[order], Bv[order], Sv[order], Mv[order]
    cell_order = cell_idx[order]
    ctx_sorted = Cs * 8 + Bs
    starts = np.flatnonzero(np.r_[True, ctx_sorted[1:] != ctx_sorted[:-1]])
    ends = np.r_[starts[1:], len(ctx_sorted)]
    need_recon = np.zeros(len(uniq), dtype=bool)
    multi_ctx = 0
    for s, e in zip(starts, ends):
        if len(np.unique(Ss[s:e])) >= 2:
            need_recon[s:e] = True
            multi_ctx += 1

    # Reconstruct every cell that can enter an observation.
    stereo_ok = np.zeros(len(uniq), dtype=np.uint8)
    graph_ok = np.zeros(len(uniq), dtype=np.uint8)
    recon_smiles = np.full(len(uniq), "", dtype=object)
    recon_errors = 0
    graph_failures: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for k in np.flatnonzero(need_recon):
        s_key = S_info["S_key"][int(Ss[k])]
        c_key = str(C_info["C_key"][int(Cs[k])])
        parent_key = lib.identities[int(Ms[k])]
        r = C.reconstruct_parent(s_key, c_key, int(Bs[k]))
        if not r["ok"]:
            recon_errors += 1
            if len(graph_failures) < 20:
                graph_failures.append({"cell": int(k), "error": r["error"],
                                       "S_key": s_key, "C_key": c_key})
            continue
        recon_smiles[k] = r["smiles"]
        if r["smiles"] == parent_key:
            stereo_ok[k] = 1
            graph_ok[k] = 1
        elif C.same_graph(r["smiles"], parent_key):
            graph_ok[k] = 1
        else:
            if len(graph_failures) < 20:
                graph_failures.append({"cell": int(k), "recon": r["smiles"],
                                       "parent": parent_key, "S_key": s_key, "C_key": c_key})
    recon_seconds = time.perf_counter() - t0
    n_need = int(need_recon.sum())
    n_graph_fail = int(np.sum(need_recon & (graph_ok == 0)))
    if n_graph_fail:
        raise RuntimeError(f"PCQM parent reconstruction graph mismatch for {n_graph_fail} cells: {graph_failures[:3]}")

    # Rebuild observations using only stereo-ok cells.  The SFEC stereo flag is
    # used conservatively: a cell is excluded if either independent
    # reconstruction or the historical stereo check reports ambiguity.
    flag_sorted = reasm_stereo[cell_order]
    recon_sorted = stereo_ok[order].copy()
    need_sorted = need_recon[order]
    stereo_final = recon_sorted.copy()
    stereo_final[need_sorted] &= (flag_sorted[need_sorted] != 0)
    cells = {
        "C_id": Cs.astype(np.int32),
        "bond": Bs.astype(np.int8),
        "S_id": Ss.astype(np.int32),
        "mol_id": Ms.astype(np.int32),
        "cell_idx": cell_order.astype(np.int64),
        "cut_id": cut[cell_order].astype(np.int32),
        "reasm_graph": reasm_graph[cell_order],
        "reasm_stereo": flag_sorted,
        "stereo_ok": stereo_final,
        "stereo_ok_recon": recon_sorted,
        "graph_ok": graph_ok[order],
        "need_recon": need_sorted,
    }
    cells_all = dict(cells)
    cells_all["stereo_ok"] = np.ones_like(cells["stereo_ok"], dtype=np.uint8)
    _, _, _, obs_meta_all = _pcqm_obs_from_cells(cfg, lib, cells_all, S_info, C_info)
    obs, parents, obs_cells, obs_meta = _pcqm_obs_from_cells(cfg, lib, cells, S_info, C_info)
    meta = {
        "n_cells_total": int(len(Cid)),
        "n_cells_parent_ge13": int(parent_ok.sum()),
        "n_unique_legal_cells": n_unique_legal_cells,
        "n_unique_legal_parents": n_unique_legal_parents,
        "n_unique_anchored_parents": int(len(np.unique(uniq[:, 3]))),
        "n_cells_anchored": int(mask.sum()),
        "n_unique_anchored_cells": int(len(uniq)),
        "n_multi_contexts": int(multi_ctx),
        "n_cells_need_reconstruction": n_need,
        "n_cells_recon_exact": int(stereo_ok.sum()),
        "n_cells_recon_graph_only": int(np.sum(need_recon & (graph_ok == 1) & (stereo_ok == 0))),
        "n_cells_stereo_final": int(stereo_final.sum()),
        "n_cells_excluded_by_sfec_stereo_flag": int(np.sum(need_sorted & (flag_sorted == 0) & (recon_sorted == 1))),
        "n_cells_excluded_by_recon_but_flag_pass": int(np.sum(need_sorted & (flag_sorted == 1) & (recon_sorted == 0))),
        "n_cells_recon_error": int(recon_errors),
        "n_cells_graph_fail": n_graph_fail,
        "reconstruction_seconds": round(recon_seconds, 2),
        "reasm_stereo_checked": int(np.sum(reasm_stereo != -1)),
        "reasm_stereo_fail": int(np.sum(reasm_stereo == 0)),
        "reasm_stereo_pass": int(np.sum(reasm_stereo == 1)),
        "reasm_graph_checked": int(np.sum(reasm_graph != -1)),
        "reasm_graph_fail": int(np.sum(reasm_graph == 0)),
        "reasm_graph_pass": int(np.sum(reasm_graph == 1)),
        "obs": obs_meta,
        "obs_all_before_stereo_filter": obs_meta_all,
    }
    return cells, obs, parents, obs_cells, C_info, meta


def build_pcqm_C_info_needed(path: Path, lib: Library,
                             needed_cids: np.ndarray) -> dict[str, Any]:
    """Evaluate C-side caps only for contexts that can contain an observation.

    A cut whose S side is not anchored can never satisfy the both-sides
    requirement, so its C cap does not need to be materialised.  This keeps the
    million-scale support audit within budget while leaving the both-sides
    numerator/denominator exact.
    """
    pf = pq.ParquetFile(path)
    n = pf.metadata.num_rows
    needed = np.zeros(n, dtype=bool)
    needed[np.asarray(needed_cids, dtype=np.int64)] = True
    cap_ok = np.zeros(n, dtype=bool)
    legal = np.zeros(n, dtype=bool)
    root_chiral = np.zeros(n, dtype=bool)
    cap_ids = np.full(n, -1, dtype=np.int32)
    key_store: dict[int, str] = {}
    offset = 0
    t0 = time.perf_counter()
    for batch in pf.iter_batches(batch_size=100_000, columns=["C_key"]):
        col = batch.column(0)
        m = len(col)
        local = np.flatnonzero(needed[offset:offset + m])
        for li in local:
            gi = offset + int(li)
            ks = str(col[int(li)].as_py())
            key_store[gi] = ks
            cap, leg, chiral, _err = C.cap_fragment_fast(ks)
            legal[gi] = bool(leg)
            root_chiral[gi] = bool(chiral)
            if leg and cap in lib.id_index:
                cid = lib.id_index[cap]
                cap_ids[gi] = cid
                cap_ok[gi] = True
        offset += m
    if offset != n:
        raise RuntimeError(f"C parquet row count mismatch {offset} vs {n}")
    _log_access("parquet", path, {
        "rows": n, "c_types_evaluated": int(needed.sum()),
        "c_side_cap_seconds": round(time.perf_counter() - t0, 2),
    })
    return {
        "cap_ok": cap_ok,
        "legal": legal,
        "root_chiral": root_chiral,
        "cap_id": cap_ids,
        "C_key": key_store,
        "summary": {
            "n_types_total": int(n),
            "n_types_evaluated": int(needed.sum()),
            "n_types_evaluated_fraction": float(needed.sum()) / float(n),
            "n_legal_types_evaluated": int(legal.sum()),
            "n_cap_in_library_types_evaluated": int(cap_ok.sum()),
            "n_root_chiral_types_evaluated": int(root_chiral.sum()),
            "seconds": round(time.perf_counter() - t0, 2),
        },
    }


def _pcqm_obs_from_cells(cfg: dict[str, Any], lib: Library,
                         cells: dict[str, np.ndarray],
                         S_info: dict[str, Any],
                         C_info: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    anchor_rank = {int(i): r for r, i in enumerate(sorted(
        lib.anchor_ids().tolist(), key=lambda x: lib.identities[int(x)]))}
    # group by context using only stereo-ok cells
    keep = cells["stereo_ok"].astype(bool)
    Cv = cells["C_id"][keep].astype(np.int64)
    Bv = cells["bond"][keep].astype(np.int64)
    Sv = cells["S_id"][keep].astype(np.int64)
    Mv = cells["mol_id"][keep].astype(np.int64)
    cell_idx = cells["cell_idx"][keep].astype(np.int64)
    ctx = Cv * 8 + Bv
    order = np.lexsort((Sv, ctx))
    Cs, Bs, Ss, Ms = Cv[order], Bv[order], Sv[order], Mv[order]
    cis = cell_idx[order]
    cs = Cs * 8 + Bs
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    obs_list: list[tuple[int, int, int, int, int, int]] = []
    par_list: list[tuple[int, int]] = []
    cell_list: list[tuple[int, int]] = []
    same_cap = 0
    same_cap_keys: set[tuple] = set()
    raw = 0
    for s, e in zip(starts, ends):
        if e - s < 2:
            continue
        # one entry per rooted S; parent is determined by (S,C)
        first: dict[int, int] = {}
        for k in range(s, e):
            first.setdefault(int(Ss[k]), k)
        ks = list(first.values())
        if len(ks) < 2:
            continue
        for ii in range(len(ks)):
            for jj in range(ii + 1, len(ks)):
                ki, kj = ks[ii], ks[jj]
                si, sj = int(Ss[ki]), int(Ss[kj])
                ai, aj = int(S_info["cap_id"][si]), int(S_info["cap_id"][sj])
                if ai == aj:
                    same_cap += 1
                    same_cap_keys.add((ai, si, sj, int(Cs[ki]), int(Bs[ki])))
                    continue
                if anchor_rank[ai] < anchor_rank[aj]:
                    A, B = ai, aj
                    SA, SB = si, sj
                    ma, mb = int(Ms[ki]), int(Ms[kj])
                    ca, cb = int(cis[ki]), int(cis[kj])
                else:
                    A, B = aj, ai
                    SA, SB = sj, si
                    ma, mb = int(Ms[kj]), int(Ms[ki])
                    ca, cb = int(cis[kj]), int(cis[ki])
                raw += 1
                obs_list.append((int(Cs[ki]), int(Bs[ki]), A, B, SA, SB))
                par_list.append((ma, mb))
                cell_list.append((ca, cb))
    if obs_list:
        obs = np.asarray(obs_list, dtype=np.int64)
        parents = np.asarray(par_list, dtype=np.int64)
        obs_cells = np.asarray(cell_list, dtype=np.int64)
        # A given (C,b,S_A,S_B) must reconstruct one unique parent pair.
        check = np.column_stack([obs, parents])
        order = np.lexsort(tuple(check[:, j] for j in range(check.shape[1] - 1, -1, -1)))
        sc = check[order]
        dup = np.all(sc[1:, :6] == sc[:-1, :6], axis=1)
        bad = dup & np.any(sc[1:, 6:] != sc[:-1, 6:], axis=1)
        if np.any(bad):
            raise RuntimeError("PCQM observation key maps to multiple parent identities")
        uniq, first = C.unique_rows_with_first(obs)
        obs = uniq
        parents = parents[first]
        obs_cells = obs_cells[first]
    else:
        obs = np.zeros((0, 6), dtype=np.int64)
        parents = np.zeros((0, 2), dtype=np.int64)
        obs_cells = np.zeros((0, 2), dtype=np.int64)
    meta = {
        "raw_pair_observations": int(raw),
        "dedup_observations": int(len(obs)),
        "same_cap_diff_root_pairs": int(len(same_cap_keys)),
        "same_cap_raw_pairs": int(same_cap),
    }
    return obs.astype(np.int32), parents.astype(np.int32), obs_cells.astype(np.int32), meta

"""Dataset preparation: MolLipo, PyG ZINC and the PCQM crossed-function panel.

Every builder is label-free until the stage named ``attach`` runs.  Feature
vocabularies, cut selection, split assignment, context sampling and reference
selection depend only on structure, split membership and frozen hashes.  Labels
are read only after ``panel_freeze.json`` has been written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

import osfi_common as C
import osfi_cut as K
import osfi_graph as G

from rdkit import Chem


# ------------------------------------------------------------------------ vocab
def build_vocab(atom_values: Iterable[int], charge_values: Iterable[int], h_values: Iterable[int],
                bond_values: Iterable[int], with_charge: bool = True) -> dict[str, Any]:
    atoms = sorted(set(int(v) for v in atom_values))
    charges = sorted(set(int(v) for v in charge_values))
    hs = sorted(set(int(v) for v in h_values))
    bonds = sorted(set(int(v) for v in bond_values))
    vocab = {
        "atom": {v: i for i, v in enumerate(atoms)},
        "atom_values": atoms,
        "atom_unk": len(atoms),
        "bond": {v: i for i, v in enumerate(bonds)},
        "bond_values": bonds,
        "with_charge": bool(with_charge),
    }
    if with_charge:
        vocab["charge"] = {v: i for i, v in enumerate(charges)}
        vocab["charge_unk"] = len(charges)
        vocab["h"] = {v: i for i, v in enumerate(hs)}
        vocab["h_unk"] = len(hs)
    vocab["fields"] = fields_of(vocab)
    return vocab


def fields_of(vocab: dict[str, Any]) -> list[list[int]]:
    fields: list[list[int]] = [["atom", len(vocab["atom"]) + 1]]   # +1 DUMMY code
    if vocab["with_charge"]:
        fields.append(["charge", len(vocab["charge"]) + 1])
        fields.append(["hcount", len(vocab["h"]) + 1])
    fields.append(["bond", len(vocab["bond"])])
    return fields


def spec_of(vocab: dict[str, Any]) -> G.FeatSpec:
    fields = [(n, v) for n, v in vocab["fields"] if n != "bond"]
    return G.make_spec(fields, vocab["fields"][-1][1])


def clamp_bucket(value: int, lo: int, hi: int) -> int:
    return int(min(max(int(value), lo), hi))


# --------------------------------------------------------------- molecule -> graph
def mol_arrays(mol: Chem.Mol, vocab: dict[str, Any], dummy_atoms: Sequence[int] = (),
               with_h: bool = True) -> dict[str, Any]:
    """Real attributed graph from an RDKit molecule (optionally with dummies)."""
    dummy_set = set(int(a) for a in dummy_atoms)
    n = mol.GetNumAtoms()
    atom = np.zeros(n, dtype=np.int16)
    bis = mol.GetBonds()
    eu = np.asarray([b.GetBeginAtomIdx() for b in bis], dtype=np.int32)
    ev = np.asarray([b.GetEndAtomIdx() for b in bis], dtype=np.int32)
    bcode = np.asarray([K.BOND_CODES.get(b.GetBondType(), 5) for b in bis], dtype=np.int16)
    ebt = np.asarray([vocab["bond"].get(int(c), -1) for c in bcode.tolist()], dtype=np.int16)
    if (ebt < 0).any():
        raise ValueError("bond code outside the frozen vocabulary")
    dummy = np.zeros(n, dtype=np.int16)
    for i, a in enumerate(mol.GetAtoms()):
        if i in dummy_set:
            atom[i] = len(vocab["atom"])  # dedicated DUMMY slot, never a real element
            dummy[i] = 1
        else:
            atom[i] = vocab["atom"].get(int(a.GetAtomicNum()), vocab["atom_unk"])
    extra: dict[str, np.ndarray] = {"dummy": dummy}
    if vocab["with_charge"]:
        ch = np.zeros(n, dtype=np.int16)
        hc = np.zeros(n, dtype=np.int16)
        for i, a in enumerate(mol.GetAtoms()):
            c = int(a.GetFormalCharge())
            ch[i] = vocab["charge"].get(clamp_bucket(c, -3, 3), vocab["charge_unk"])
            h = int(a.GetTotalNumHs()) if with_h else 0
            hc[i] = vocab["h"].get(clamp_bucket(h, 0, 4), vocab["h_unk"])
        extra["charge"] = ch
        extra["hcount"] = hc
    return {"atom": atom, "eu": eu, "ev": ev, "ebt": ebt, "extra": extra}


def fragment_graph_rdkit(frag_mol: Chem.Mol, root: int, dummy: int,
                         vocab: dict[str, Any]) -> dict[str, Any]:
    arr = mol_arrays(frag_mol, vocab, dummy_atoms=[dummy])
    return G.make_graph(arr["atom"], arr["eu"], arr["ev"], arr["ebt"], root=int(root),
                        extra=arr["extra"])


def full_graph_rdkit(mol: Chem.Mol, vocab: dict[str, Any]) -> dict[str, Any]:
    arr = mol_arrays(mol, vocab)
    return G.make_graph(arr["atom"], arr["eu"], arr["ev"], arr["ebt"], root=-1, extra=arr["extra"])


def typed_graph(atoms: np.ndarray, eu: np.ndarray, ev: np.ndarray, ebt: np.ndarray,
                root: int = -1, dummy: np.ndarray | None = None) -> dict[str, Any]:
    extra = {"dummy": dummy} if dummy is not None else {}
    return G.make_graph(atoms, eu, ev, ebt, root=root, extra=extra)


# ---------------------------------------------------------------------- MolLipo
def load_lipo_mols() -> dict[str, Any]:
    C.verify_sha(C.LIPO_NPZ, "lipo_npz")
    z = np.load(C.LIPO_NPZ, allow_pickle=True)
    C.verify_sha(C.D0_SPLIT, "d0_split")
    d0 = C.read_json(C.D0_SPLIT)
    labels = np.asarray(z["labels_train"], dtype=np.float64)
    n = len(labels)
    row_ids = np.asarray(z["row_ids_train"], dtype=np.int64)
    # D0 rows are indices in the *original* ogbg-mollipo row space; map them to
    # positions inside the isolated official-Train cache and verify identity.
    pos_of = {int(r): i for i, r in enumerate(row_ids.tolist())}
    if len(pos_of) != n:
        raise RuntimeError("official Train row ids are not unique")
    def _to_pos(rows):
        out = []
        for r in rows:
            r = int(r)
            if r not in pos_of:
                raise RuntimeError(f"D0 row {r} is not in the isolated official Train cache")
            out.append(pos_of[r])
        return np.asarray(sorted(out), dtype=np.int64)
    fit_rows = _to_pos(d0["train_sub_rows"])
    dev_rows = _to_pos(d0["dev_rows"])
    if len(fit_rows) != 2856 or len(dev_rows) != 504:
        raise RuntimeError("D0 split sizes changed")
    if len(np.intersect1d(fit_rows, dev_rows)) != 0:
        raise RuntimeError("D0 Fit/Dev overlap")
    if len(np.union1d(fit_rows, dev_rows)) != n:
        raise RuntimeError("D0 split does not cover official Train")
    smiles = [str(s) for s in z["raw_train_smiles"]]
    mols = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise RuntimeError(f"MolLipo SMILES {i} failed to parse")
        mols.append(mol)
    return {
        "mols": mols, "labels": labels, "fit_rows": fit_rows, "dev_rows": dev_rows,
        "smiles": smiles, "row_ids": row_ids,
        "n_components": np.asarray(z["raw_train_n_components"]),
        "sha256": C.LIPO_NPZ_SHA,
    }


def prepare_lipo() -> dict[str, Any]:
    """Cut freeze + vocab + per-molecule graph bundle for MolLipo (no labels used)."""
    raw = load_lipo_mols()
    mols = raw["mols"]
    fit = raw["fit_rows"]
    atoms, charges, hs, bonds = [], [], [], []
    for i in fit.tolist():
        mol = mols[i]
        for a in mol.GetAtoms():
            atoms.append(int(a.GetAtomicNum()))
            charges.append(clamp_bucket(int(a.GetFormalCharge()), -3, 3))
            hs.append(clamp_bucket(int(a.GetTotalNumHs()), 0, 4))
        for b in mol.GetBonds():
            bonds.append(K.BOND_CODES.get(b.GetBondType(), 5))
    vocab = build_vocab(atoms, charges, hs, bonds, with_charge=True)
    spec = spec_of(vocab)
    fit_set = set(int(v) for v in fit.tolist())
    samples: list[dict[str, Any]] = []
    cut_rows: list[dict[str, Any]] = []
    reassembly_fail = 0
    for i in range(len(mols)):
        mol = mols[i]
        cuts = K.rdkit_cuts(mol, max_s=C.CUT["max_small_side_atoms"],
                            min_c=C.CUT["min_context_atoms"],
                            ratio=C.CUT["min_context_to_small_ratio"])
        chosen = K.select_unique(cuts, C.SALTS["cut"])
        rec = {
            "row": int(i), "split": ("fit" if i in fit_set else "dev"),
            "n_atoms": int(mol.GetNumAtoms()),
            "n_candidates": 0 if chosen is None else int(chosen["n_candidates"]),
            "has_cut": chosen is not None,
        }
        g_full = full_graph_rdkit(mol, vocab)
        g_c = g_s = None
        if chosen is not None:
            g_c = fragment_graph_rdkit(chosen["C_mol"], chosen["C_root"], chosen["C_dummy"], vocab)
            g_s = fragment_graph_rdkit(chosen["S_mol"], chosen["S_root"], chosen["S_dummy"], vocab)
            chk = K.verify_reassembly_mol(mol, chosen)
            rec["reassembly_ok"] = bool(chk["ok"])
            if not chk["ok"]:
                reassembly_fail += 1
            rec.update({
                "C_key": chosen["C_key"], "S_key": chosen["S_key"],
                "cut_sha256": chosen["cut_sha256"], "cut_order": int(chosen["cut_order"]),
                "bond_code": int(chosen["bond_code"]),
                "n_S": int(chosen["n_S"]), "n_C": int(chosen["n_C"]),
                "S_port": int(chosen["S_port"]), "C_port": int(chosen["C_port"]),
            })
        samples.append({
            "row": int(i), "full": g_full, "C": g_c, "S": g_s,
            "label": float(raw["labels"][i]),
            "S_key": rec.get("S_key"), "C_key": rec.get("C_key"),
            "S_id": (int(C.digest_int(rec["S_key"]) % (2 ** 31)) if rec.get("S_key") else -1),
        })
        cut_rows.append(rec)
    coverage = float(np.mean([r["has_cut"] for r in cut_rows]))
    return {
        "dataset": "mollipo", "vocab": vocab, "spec": spec.as_dict(),
        "samples": samples, "cut_rows": cut_rows, "coverage": coverage,
        "labels": raw["labels"], "fit_rows": fit, "dev_rows": raw["dev_rows"],
        "reassembly_fail": int(reassembly_fail),
        "smiles": raw["smiles"],
    }


# ------------------------------------------------------------------------- ZINC
def load_zinc_cache(split: str, mmap: bool = True) -> dict[str, Any]:
    import torch

    path = C.ZINC_TRAIN if split == "train" else C.ZINC_VALID
    obj = torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
    return obj


def zinc_graphs(cache: dict[str, Any]) -> list[dict[str, Any]]:
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    bt = np.asarray(cache["bond_type"], dtype=np.int64)
    n_mol = int(cache["n_molecules"])
    out = []
    for m in range(n_mol):
        a0, a1 = int(ap[m]), int(ap[m + 1])
        b0, b1 = int(bp[m]), int(bp[m + 1])
        eu = bi[b0:b1, 0]
        ev = bi[b0:b1, 1]
        out.append({"atom": at[a0:a1].astype(np.int16),
                    "eu": eu.astype(np.int32), "ev": ev.astype(np.int32),
                    "ebt": bt[b0:b1].astype(np.int16)})
    return out


def prepare_zinc() -> dict[str, Any]:
    tr = load_zinc_cache("train")
    va = load_zinc_cache("valid")
    tr_graphs = zinc_graphs(tr)
    va_graphs = zinc_graphs(va)
    atoms, bonds = [], []
    for g in tr_graphs:
        atoms.extend(g["atom"].tolist())
        bonds.extend((g["ebt"] + 1).tolist())      # 1..3 single/double/triple codes
    vocab = build_vocab(atoms, [], [], bonds, with_charge=False)
    spec = spec_of(vocab)
    samples: list[dict[str, Any]] = []
    cut_rows: list[dict[str, Any]] = []
    reassembly_fail = 0
    for split, graphs, labels in (("train", tr_graphs, np.asarray(tr["labels"], dtype=np.float64)),
                                  ("valid", va_graphs, np.asarray(va["labels"], dtype=np.float64))):
        for i, raw in enumerate(graphs):
            atom = np.asarray([vocab["atom"][int(a)] for a in raw["atom"].tolist()], dtype=np.int16)
            ebt = np.asarray([vocab["bond"][int(b)] for b in (raw["ebt"] + 1).tolist()], dtype=np.int16)
            n = len(atom)
            eu, ev = raw["eu"], raw["ev"]
            cuts = K.typed_cuts(n, atom, eu, ev, ebt,
                                max_s=C.CUT["max_small_side_atoms"],
                                min_c=C.CUT["min_context_atoms"],
                                ratio=C.CUT["min_context_to_small_ratio"])
            # drop the RDKit-only keys the typed path does not produce
            for cc in cuts:
                cc.pop("S_mol", None)
            chosen = K.select_unique(cuts, C.SALTS["cut"])
            rec = {"row": int(i), "split": split, "n_atoms": int(n),
                   "n_candidates": 0 if chosen is None else int(chosen["n_candidates"]),
                   "has_cut": chosen is not None}
            g_full = typed_graph(atom, eu, ev, ebt, root=-1)
            g_c = g_s = None
            if chosen is not None:
                sf, cf = chosen["S_frag"], chosen["C_frag"]
                g_s = typed_graph(sf["atom"], sf["eu"], sf["ev"], sf["ebt"], root=sf["root"],
                                  dummy=np.isin(np.arange(len(sf["atom"])), [sf["dummy"]]).astype(np.int16))
                g_c = typed_graph(cf["atom"], cf["eu"], cf["ev"], cf["ebt"], root=cf["root"],
                                  dummy=np.isin(np.arange(len(cf["atom"])), [cf["dummy"]]).astype(np.int16))
                chk = K.verify_reassembly_typed({"n": n, "atom": atom, "eu": eu, "ev": ev, "ebt": ebt}, chosen)
                rec["reassembly_ok"] = bool(chk["ok"])
                reassembly_fail += 0 if chk["ok"] else 1
                rec.update({"C_key": chosen["C_key"], "S_key": chosen["S_key"],
                            "cut_sha256": chosen["cut_sha256"], "cut_order": int(chosen["cut_order"]),
                            "bond_code": int(chosen["bond_code"]),
                            "n_S": int(chosen["n_S"]), "n_C": int(chosen["n_C"]),
                            "S_port": int(chosen["S_port"]), "C_port": int(chosen["C_port"])})
            samples.append({"row": int(i), "split": split, "label": float(labels[i]),
                            "full": g_full, "C": g_c, "S": g_s,
                            "S_key": rec.get("S_key"), "C_key": rec.get("C_key"),
                            "S_id": (int(C.digest_int(rec["S_key"]) % (2 ** 31))
                                     if rec.get("S_key") else -1)})
            cut_rows.append(rec)
    return {
        "dataset": "zinc", "vocab": vocab, "spec": spec.as_dict(),
        "samples": samples, "cut_rows": cut_rows,
        "coverage": float(np.mean([r["has_cut"] for r in cut_rows])),
        "reassembly_fail": int(reassembly_fail),
        "n_train": int(tr["n_molecules"]), "n_valid": int(va["n_molecules"]),
    }


# ----------------------------------------------------------------- radius-2 keys
def radius2_signature_sets(graphs: Sequence[tuple[np.ndarray, list[tuple[int, int, int]]]]):
    """Exact typed radius-2 rooted signatures (same construction as DCC-L audit)."""
    sets: list[set[str]] = []
    per_atom: list[list[str]] = []
    for atoms, bonds in graphs:
        nbrs: list[list[tuple[int, int]]] = [[] for _ in range(len(atoms))]
        for u, v, t in bonds:
            nbrs[u].append((t, v))
            nbrs[v].append((t, u))
        one = [f"r1({int(atoms[i])};" + ",".join(sorted(f"{t}-{int(atoms[j])}" for t, j in nbrs[i])) + ")"
               for i in range(len(atoms))]
        two = [f"r2({one[i]};" + ",".join(sorted(f"{t}-{one[j]}" for t, j in nbrs[i])) + ")"
               for i in range(len(atoms))]
        sets.append(set(two))
        per_atom.append(two)
    return sets, per_atom

"""Stage A for MolLipo (3,360 isolated Official Train molecules).

The exact double-bridge catalogue is enumerated directly on the real graphs:
every single-bond bridge gives a one-cut cell ``(C, S)``; contexts with at least
two S types are then cut a second time and grouped by the two-port core ``C0``.
A rectangle is kept only when all four assembled molecules are real rows of the
same isolated dataset with distinct molecule identity and exact reassembly.

ZINC is not decoded: its Official Train10000 raw graphs are integer type codes
and the round forbids inferring chemistry from them.  Only the frozen one-cut
support facts are reported, with an explicit ``RESOURCE_BLOCKED`` status.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any

import numpy as np
from rdkit import Chem

import tgs_common as C
import tgs_fragment as F


def log(msg: str) -> None:
    print(f"[tgs] {msg}", flush=True)


def lipo_rows() -> list[dict[str, Any]]:
    z = np.load(C.LIPO_NPZ, allow_pickle=False)
    return [
        {"mol_id": i, "smiles": str(s), "label": float(y)}
        for i, (s, y) in enumerate(zip(z["raw_train_smiles"], z["labels_train"]))
    ]


def one_cut_cells(mols: dict[int, Chem.Mol]) -> dict[str, dict[int, int]]:
    """``C_key -> {S_key -> mol_id}`` from every real single-bond bridge cut."""
    cells: dict[str, dict[int, int]] = defaultdict(dict)
    for mol_id, mol in mols.items():
        n = mol.GetNumAtoms()
        bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
        bu = np.asarray([a for a, _ in bonds], dtype=np.int64)
        bv = np.asarray([b for _, b in bonds], dtype=np.int64)
        for eid in F.FP.find_bridges(n, bu, bv):
            bond = mol.GetBondWithIdx(int(eid))
            if bond.GetBondType() != Chem.BondType.SINGLE:
                continue
            a, b = int(bu[eid]), int(bv[eid])
            lab = F.FP.component_labels(n, bu, bv, skip_edge=int(eid))
            sa = np.flatnonzero(lab == lab[a])
            sb = np.flatnonzero(lab == lab[b])
            if len(sa) > len(sb):
                sa, sb = sb, sa
                a, b = b, a
            if not (1 <= len(sa) <= C.MAX_PENDANT and len(sb) >= C.MIN_CORE_ATOMS):
                continue
            s_key, _, _ = F.FP._rooted_key(mol, sa, b)
            c_mol, c_root, _ = F.FP._fragment_mol(mol, sb, a)
            c_key = Chem.MolToSmiles(c_mol, isomericSmiles=True, canonical=True)
            cells[c_key].setdefault(s_key, int(mol_id))
    return cells


def build(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mols: dict[int, Chem.Mol] = {}
    smiles_of: dict[int, str] = {}
    index: dict[str, int] = {}
    for r in rows:
        mol = Chem.MolFromSmiles(r["smiles"])
        if mol is None:
            continue
        mols[r["mol_id"]] = mol
        smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        smiles_of[r["mol_id"]] = smi
        index.setdefault(smi, r["mol_id"])
    log(f"lipo: parsed {len(mols)} molecules, {len(index)} unique identities")

    cells = one_cut_cells(mols)
    multi = {c: s for c, s in cells.items() if len(s) >= 2}
    log(f"lipo: one-cut cells={sum(len(v) for v in cells.values())} "
        f"contexts={len(cells)} contexts_with_ge2_S={len(multi)}")

    core_t: dict[str, dict[str, int]] = defaultdict(dict)   # C0_key -> T_key -> C_key
    n_second = 0
    for c_key in multi:
        mol = Chem.MolFromSmiles(c_key)
        if mol is None or len(mol.GetAtoms()) < C.MIN_CORE_ATOMS + 1:
            continue
        for cut in F.cut_all_pendants(mol):
            n_second += 1
            core_t[cut["core"]["core_key"]].setdefault(cut["t_key"], c_key)
    log(f"lipo: second cuts={n_second} two-port cores={len(core_t)}")

    ctx_s = {c: {s: m for s, m in v.items()} for c, v in cells.items()}
    cand: list[dict[str, Any]] = []
    for ck, tmap in core_t.items():
        if len(tmap) < 2:
            continue
        tkeys = sorted(tmap)
        for i in range(len(tkeys)):
            for j in range(i + 1, len(tkeys)):
                t0, t1 = tkeys[i], tkeys[j]
                s0 = ctx_s[tmap[t0]]
                s1 = ctx_s[tmap[t1]]
                common = sorted(set(s0) & set(s1))
                for a in range(len(common)):
                    for b2 in range(a + 1, len(common)):
                        sa, sb = common[a], common[b2]
                        s_lo, s_hi = (sa, sb) if sa < sb else (sb, sa)
                        if len({s0[sa], s0[sb], s1[sa], s1[sb]}) != 4:
                            continue
                        cand.append(
                            {
                                "core_key": ck, "T0": t0, "T1": t1,
                                "S0": s_lo, "S1": s_hi,
                                "C0_id": tmap[t0], "C1_id": tmap[t1],
                                "m00": s0[s_lo], "m10": s0[s_hi],
                                "m01": s1[s_lo], "m11": s1[s_hi],
                            }
                        )
    log(f"lipo: candidate rectangles={len(cand)}")

    # exact reassembly against the stored molecule identity
    verified = []
    fail = defaultdict(int)
    for rec in cand:
        core = None
        for cid, tk in ((rec["C1_id"], rec["T1"]),):
            mol = Chem.MolFromSmiles(cid)
            for cut in F.cut_all_pendants(mol):
                if cut["core"]["core_key"] == rec["core_key"] and cut["t_key"] == tk:
                    core = cut
                    break
        if core is None:
            fail["cut_not_found"] += 1
            continue
        ok = True
        for s_key, m_id, t_key in (
            (rec["S0"], rec["m00"], rec["T0"]),
            (rec["S1"], rec["m10"], rec["T0"]),
            (rec["S0"], rec["m01"], rec["T1"]),
            (rec["S1"], rec["m11"], rec["T1"]),
        ):
            tc = core if t_key == rec["T1"] else None
            if tc is None:
                mol = Chem.MolFromSmiles(rec["C0_id"])
                for cut in F.cut_all_pendants(mol):
                    if cut["t_key"] == t_key and cut["core"]["core_key"] == rec["core_key"]:
                        tc = cut
                        break
            if tc is None:
                ok = False
                fail["t_cut_missing"] += 1
                break
            sm = Chem.MolFromSmiles(s_key)
            got = F.assemble3(tc["core"], sm, tc["t_mol"], stereo=True)
            if got != smiles_of[m_id]:
                ok = False
                fail["mismatch"] += 1
                break
        if ok:
            verified.append(rec)
    log(f"lipo: verified={len(verified)} failures={dict(fail)}")
    for i, r in enumerate(verified):
        r["rect_id"] = i
        r["core_group_key"] = r["core_key"]
        r["split"] = "Fit" if C.key_hash(r["core_key"]) % 100 < 75 else "Check"
    return {
        "tag": "lipo",
        "n_molecules": len(mols),
        "n_contexts": len(cells),
        "n_contexts_ge2": len(multi),
        "n_second_cuts": n_second,
        "n_cores": len(core_t),
        "n_candidate": len(cand),
        "n_verified": len(verified),
        "failures": dict(fail),
        "rectangles": verified,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lipo", choices=["lipo", "zinc"])
    args = ap.parse_args()
    if args.dataset == "zinc":
        cells = np.load(C.SFEC0_DATA / "cells_zinc.npz")
        uni = np.load(C.SFEC0_DATA / "cells_zinc.universe.npz")
        C.write_json(
            "structure_support_zinc.json",
            {
                "tag": "zinc",
                "status": "RESOURCE_BLOCKED",
                "reason": (
                    "ZINC Official Train10000 raw graphs are stored as integer atom/bond "
                    "type codes only. The round forbids inferring chemical properties from "
                    "those codes, and re-deriving exact two-port certificates on the raw "
                    "coloured graphs would have displaced the PCQM label and model audit."
                ),
                "frozen_one_cut_facts": {
                    "n_cells": int(len(cells["row_id"])),
                    "n_molecules": int(len(np.unique(cells["mol_id"]))),
                    "n_contexts": int(len(np.unique(cells["C_id"]))),
                    "n_primary_s_types": int(uni["primary"].sum()),
                    "note": "precondition counts only; no two-site rectangle was built",
                },
            },
        )
        log("zinc: RESOURCE_BLOCKED (raw type codes not decoded)")
        return
    out = build(lipo_rows())
    C.write_json("catalog_lipo.json", {k: v for k, v in out.items() if k != "rectangles"})
    rows = out["rectangles"]
    if rows:
        cols = ["rect_id", "core_group_key", "core_key", "split", "S0", "S1", "T0", "T1",
                "C0_id", "C1_id", "m00", "m10", "m01", "m11"]
        C.write_csv("catalog_lipo.csv", cols, [[r[c] for c in cols] for r in rows])
    log(f"lipo: wrote {len(rows)} rectangles")


if __name__ == "__main__":
    main()

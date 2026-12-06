"""Stage A/B bridge: freeze a label-blind rectangle manifest, then read labels.

The manifest is written **before** any label is touched.  Only after the file
exists on disk does the script open the label array, and only for the frozen
molecule rows.  This is the concrete implementation of the "structure selected
before label read" gate.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd
from rdkit import Chem

import tgs_common as C
import tgs_features as FT
import tgs_fragment as F


def log(msg: str) -> None:
    print(f"[tgs] {msg}", flush=True)


def build_manifest(tag: str) -> dict[str, Any]:
    cat = pd.read_csv(C.ANALYSIS_DIR / f"catalog_{tag}.csv", dtype={"T0": str, "T1": str})
    prefix = "pcqm_train_1m" if tag == "pcqm_train" else "pcqm_valid"
    ctab = pd.read_parquet(C.SFEC0_DATA / f"cells_{prefix}.C.parquet")
    ckey = ctab.C_key.to_numpy()
    rows: list[dict[str, Any]] = []
    for r in cat.itertuples(index=False):
        cid = int(r.C1_id)
        mol = Chem.MolFromSmiles(str(ckey[cid]))
        found = None
        for cc in F.cut_all_pendants(mol):
            if cc["core"]["core_key"] == r.core_key and cc["t_key"] == r.T1:
                found = cc
                break
        if found is None:
            continue
        core = found["core"]
        if core["core_group_key"] != r.core_group_key:
            continue
        sp = FT.shortest_path_summary(core)
        if not sp:
            continue
        s0k, s1k = str(r.S0_key), str(r.S1_key)
        n_s0 = FT.fragment_shape(s0k)
        n_s1 = FT.fragment_shape(s1k)
        n_t0 = FT.fragment_shape(str(r.T0))
        n_t1 = FT.fragment_shape(str(r.T1))
        rows.append(
            {
                "tag": tag,
                "rect_id": int(r.rect_id),
                "core_group_key": r.core_group_key,
                "core_key": r.core_key,
                "split": r.split,
                "S0_key": s0k,
                "S1_key": s1k,
                "T0_key": str(r.T0),
                "T1_key": str(r.T1),
                "E1": f"{s0k}->{s1k}",
                "E2": f"{str(r.T0)}->{str(r.T1)}",
                "edit_pair": "||".join(sorted([f"{s0k}->{s1k}", f"{str(r.T0)}->{str(r.T1)}"])),
                "C0_id": int(r.C0_id),
                "C1_id": int(r.C1_id),
                "m00": int(r.m00),
                "m10": int(r.m10),
                "m01": int(r.m01),
                "m11": int(r.m11),
                "core_n_atoms": sp["core_n_atoms"],
                "core_n_bonds": sp["core_n_bonds"],
                "n_S0": n_s0["n_atoms"],
                "n_S1": n_s1["n_atoms"],
                "n_T0": n_t0["n_atoms"],
                "n_T1": n_t1["n_atoms"],
                "port1_atom": core["root1"],
                "port2_atom": core["root2"],
                "d": sp["d"],
                "d_bin": sp["d_bin"],
                "n_shortest_paths": sp["n_shortest_paths"],
                "log1p_paths": sp["log1p_paths"],
                "same_biconnected": sp["same_biconnected"],
                "core_atom_types": json.dumps(sp["core_atom_types"], sort_keys=True),
                "path_atoms": json.dumps(sp["path_atoms"], sort_keys=True),
                "path_bonds": json.dumps(sp["path_bonds"], sort_keys=True),
                "path_triples": json.dumps(sp["path_triples"], sort_keys=True),
                "port_atom_types": json.dumps(sp["port_atom_types"]),
                "port_degrees": json.dumps(sp["port_degrees"]),
                "port_onehop": json.dumps(sp["port_onehop"]),
            }
        )
    return {"tag": tag, "rows": rows}


def write_manifest(rows: list[dict[str, Any]], tag: str) -> None:
    cols = list(rows[0].keys())
    C.write_csv(
        "rectangle_manifest.csv"
        if tag == "pcqm_train"
        else f"rectangle_manifest_{tag}.csv",
        cols,
        [[r[c] for c in cols] for r in rows],
    )


def read_pcqm_rows(tag: str) -> dict[int, int]:
    prefix = "pcqm_train_1m" if tag == "pcqm_train" else "pcqm_valid"
    mtab = pd.read_parquet(C.SFEC0_DATA / f"cells_{prefix}.M.parquet", columns=["mol_id", "row_id"])
    return dict(zip(mtab.mol_id.astype(int), mtab.row_id.astype(int)))


def attach_labels(tag: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    labels = np.load(C.SFEC1_DATA / "pcqm_labels.npy", mmap_mode="r")
    m2r = read_pcqm_rows(tag)
    out = []
    for r in rows:
        try:
            y = {
                "y00": float(labels[m2r[r["m00"]]]),
                "y10": float(labels[m2r[r["m10"]]]),
                "y01": float(labels[m2r[r["m01"]]]),
                "y11": float(labels[m2r[r["m11"]]]),
            }
        except KeyError:
            continue
        r = dict(r)
        r.update(y)
        r["dS_T0"] = y["y10"] - y["y00"]
        r["dS_T1"] = y["y11"] - y["y01"]
        r["dT_S0"] = y["y01"] - y["y00"]
        r["dT_S1"] = y["y11"] - y["y10"]
        r["I_true"] = y["y11"] - y["y10"] - y["y01"] + y["y00"]
        out.append(r)
    return out


def support_stats(rows: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"tag": tag, "status": C.INSUFFICIENT, "n_rectangles": 0}
    cores = {r["core_group_key"] for r in rows}
    mols = set()
    for r in rows:
        mols |= {r["m00"], r["m10"], r["m01"], r["m11"]}
    e1 = {r["E1"] for r in rows}
    e2 = {r["E2"] for r in rows}
    pair = Counter(r["edit_pair"] for r in rows)
    fit = [r for r in rows if r["split"] == "Fit"]
    chk = [r for r in rows if r["split"] == "Check"]
    fit_core = {r["core_group_key"] for r in fit}
    chk_core = {r["core_group_key"] for r in chk}
    pair_fit_core: dict[str, set[str]] = defaultdict(set)
    for r in fit:
        pair_fit_core[r["edit_pair"]].add(r["core_group_key"])
    pair_chk_core: dict[str, set[str]] = defaultdict(set)
    for r in chk:
        pair_chk_core[r["edit_pair"]].add(r["core_group_key"])
    repeated = [
        p for p in pair
        if len(pair_fit_core[p]) >= 3 and len(pair_chk_core[p]) >= 2
    ]
    chk_repeated = [r for r in chk if r["edit_pair"] in set(repeated)]
    bins = {b: {r["core_group_key"] for r in rows if r["d_bin"] == b} for b in C.DIST_BINS}
    # molecule-disjoint sensitivity subset (global greedy by hash)
    order = sorted(rows, key=lambda r: (C.key_hash(r["core_group_key"] + r["E1"] + r["E2"]), r["rect_id"]))
    used: set[int] = set()
    disjoint = []
    for r in order:
        m = {r["m00"], r["m10"], r["m01"], r["m11"]}
        if m & used:
            continue
        used |= m
        disjoint.append(r)
    # core / molecule dependency summary
    core_mols: dict[str, set[int]] = defaultdict(set)
    mol_cores: dict[int, set[str]] = defaultdict(set)
    for r in rows:
        for k in ("m00", "m10", "m01", "m11"):
            core_mols[r["core_group_key"]].add(r[k])
            mol_cores[r[k]].add(r["core_group_key"])
    shared_mol = sum(1 for v in mol_cores.values() if len(v) > 1)
    multi_rect_core = sum(1 for v in core_mols.values() if v.__len__() > 4)
    gates = {
        "fit_rect_ge_100": len(fit) >= 100,
        "fit_core_ge_30": len(fit_core) >= 30,
        "check_rect_ge_50": len(chk) >= 50,
        "check_core_ge_20": len(chk_core) >= 20,
        "repeated_pairs_ge_10": len(repeated) >= 10,
        "repeated_check_rect_ge_50": len(chk_repeated) >= 50,
        "no_molecule_cross_role": all(
            len({r["split"] for r in rows if r[k] == m}) <= 1
            for m in mols for k in ("m00", "m10", "m01", "m11")
        ),
        "two_distance_bins_ge_10_cores": sum(1 for b in C.DIST_BINS if len(bins[b]) >= 10) >= 2,
    }
    passed = all(gates.values())
    return {
        "tag": tag,
        "status": "SUPPORT_OK" if passed else C.INSUFFICIENT,
        "n_rectangles": n,
        "n_cores": len(cores),
        "n_molecules": len(mols),
        "n_edit1_types": len(e1),
        "n_edit2_types": len(e2),
        "n_edit_pair_types": len(pair),
        "edit_pair_type_counts_top": pair.most_common(20),
        "n_repeated_pair_types": len(repeated),
        "n_check_rect_in_repeated": len(chk_repeated),
        "distance_bin_counts": {b: sum(1 for r in rows if r["d_bin"] == b) for b in C.DIST_BINS},
        "distance_bin_cores": {b: len(bins[b]) for b in C.DIST_BINS},
        "fit_rectangles": len(fit),
        "fit_cores": len(fit_core),
        "check_rectangles": len(chk),
        "check_cores": len(chk_core),
        "molecule_disjoint_rectangles": len(disjoint),
        "molecule_disjoint_cores": len({r["core_group_key"] for r in disjoint}),
        "molecules_shared_across_cores": shared_mol,
        "cores_with_extra_rectangles": multi_rect_core,
        "gates": gates,
        "passed": bool(passed),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pcqm_train")
    args = ap.parse_args()
    mf = C.ANALYSIS_DIR / ("rectangle_manifest.csv" if args.tag == "pcqm_train"
                           else f"rectangle_manifest_{args.tag}.csv")
    if mf.exists():
        rows = pd.read_csv(mf).to_dict("records")
        log(f"manifest already frozen: {mf.name} ({len(rows)} rows)")
    else:
        built = build_manifest(args.tag)
        rows = built["rows"]
        write_manifest(rows, args.tag)
        log(f"froze label-blind manifest {mf.name} ({len(rows)} rows)")
    tagged = attach_labels(args.tag, rows)
    supp = support_stats(tagged, args.tag)
    C.write_json(f"structure_support_{args.tag}.json", supp)
    log(json.dumps({k: supp[k] for k in ("status", "n_rectangles", "n_cores", "fit_rectangles",
                                         "check_rectangles", "n_edit_pair_types")}, indent=0))
    cols = list(tagged[0].keys())
    out = "rectangle_labeled.csv" if args.tag == "pcqm_train" else f"rectangle_labeled_{args.tag}.csv"
    C.write_csv(out, cols, [[r[c] for c in cols] for r in tagged])
    log(f"wrote {out}")


if __name__ == "__main__":
    main()

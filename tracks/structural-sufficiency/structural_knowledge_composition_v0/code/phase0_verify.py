"""Phase 0 — minimum correctness gates for Structural Knowledge Composition v0.

Fails loudly on any mismatch: identity of data rows/labels/splits, the frozen
prediction units, exact integer count recovery, B/E/F key-to-column resolution in
both vocabularies, the B-in-E containment on canonical keys, and F's COARSE
projection with the physical edges of B.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
import skc_common as K


def gate(name: str, ok: bool, detail) -> dict:
    return {"gate": name, "ok": bool(ok), "detail": detail}


def main() -> None:
    lp = K.lipo()
    tgt = K.targets()
    chk = K.predictions("check")
    main = K.predictions("main")
    gates: list[dict] = []

    # -- 1. rows / labels / splits --------------------------------------
    z_design = np.load(K.USK / "data" / "lipo_design_cf_fitvocab_v1.npz")
    y = np.asarray(z_design["y"], dtype=np.float64)
    gates.append(gate("labels_match_ogb", bool(np.allclose(y, lp.y, atol=1e-12)),
                      {"source": "lipo_design_cf_fitvocab_v1.npz y vs U.Lipo().y",
                       "n": int(y.size)}))
    gates.append(gate("official_split_sizes",
                      {k: int(v.size) for k, v in lp.split.items()} ==
                      {"train": 3360, "valid": 420, "test": 420},
                      {k: int(v.size) for k, v in lp.split.items()}))
    gates.append(gate("internal_partition",
                      int(lp.d_fit.size) == 2659 and int(lp.d_check.size) == 701 and
                      int(np.intersect1d(lp.d_fit, lp.d_check).size) == 0 and
                      int(np.union1d(lp.d_fit, lp.d_check).size) == 3360,
                      {"D_fit": int(lp.d_fit.size), "D_check": int(lp.d_check.size),
                       "union": int(np.union1d(lp.d_fit, lp.d_check).size)}))
    gates.append(gate("atom_bond_counts_positive",
                      bool(np.all(lp.n_atoms > 0) and np.all(lp.n_bonds > 0)),
                      {"n_atoms_min": int(lp.n_atoms.min()), "n_atoms_max": int(lp.n_atoms.max())}))

    # -- 2. integer counts ----------------------------------------------
    gates.append(gate("integer_counts_recoverable",
                      lp.C_err < 1e-6 and lp.F_err < 1e-6,
                      {"C_max_dev": lp.C_err, "F_max_dev": lp.F_err,
                       "rule": "round(value*sqrt(n_atoms))"}))
    # round-trip: int / sqrt(N) must equal the frozen design values
    scale = np.sqrt(np.maximum(lp.n_atoms.astype(np.float64), 1.0))
    rep = np.repeat(scale, np.diff(lp.C.indptr))
    dev = float(np.abs(lp.C.data * rep - np.round(lp.C.data * rep)).max())
    repF = np.repeat(scale, np.diff(lp.F.indptr))
    devF = float(np.abs(lp.F.data * repF - np.round(lp.F.data * repF)).max())
    back_C = lp.C_int.astype(np.float64).tocsr(copy=True)
    back_C.data = back_C.data / rep
    back_F = lp.F_int.astype(np.float64).tocsr(copy=True)
    back_F.data = back_F.data / repF
    ref_C = lp.C.tocsr(copy=True)
    ref_F = lp.F.tocsr(copy=True)
    ref_C.sort_indices()
    ref_F.sort_indices()
    back_C.sort_indices()
    back_F.sort_indices()
    same_pattern = (np.array_equal(ref_C.indptr, back_C.indptr) and
                    np.array_equal(ref_C.indices, back_C.indices) and
                    np.array_equal(ref_F.indptr, back_F.indptr) and
                    np.array_equal(ref_F.indices, back_F.indices))
    max_back = float(max(np.abs(back_C.data - ref_C.data).max(),
                         np.abs(back_F.data - ref_F.data).max()))
    gates.append(gate("count_roundtrip_exact",
                      dev < 1e-12 and devF < 1e-12 and same_pattern and max_back < 1e-12,
                      {"C_max_residual_dev": dev, "F_max_residual_dev": devF,
                       "max_abs_roundtrip_error_after_sort": max_back,
                       "identical_nonzero_pattern": bool(same_pattern),
                       "note": ("The frozen designs are not index-sorted inside rows; both "
                                "sides are sorted before the round-trip comparison.")}))

    # -- 3. frozen predictions: units and metric reproduction -----------
    ref = {"ADD-NORM": 0.8069, "MLP-NORM": 0.7427, "XGB-NORM": 0.8313, "SIZE-ONLY": 1.1841}
    rows = lp.d_check
    pred_detail = {}
    ok_units = True
    for arm, expected in ref.items():
        p = chk[arm]
        got = K.rmse(y[rows], p[rows])
        pred_detail[arm] = {"dcheck_rmse": round(got, 4), "reference": expected,
                            "abs_diff": abs(got - expected),
                            "mean": float(p.mean()), "min": float(p.min()),
                            "max": float(p.max())}
        ok_units &= abs(got - expected) < 5e-4 and 0.0 < p.mean() < 4.0
    gates.append(gate("frozen_check_predictions_original_units", ok_units, pred_detail))
    gates.append(gate("prediction_units_not_standardised",
                      all(abs(float(p.mean()) - float(y.mean())) < 0.5 for p in chk.values()),
                      {"y_mean": float(y.mean()),
                       "pred_means": {k: round(float(v.mean()), 4) for k, v in chk.items()}}))
    main_ref = {("ADD-NORM", "valid"): 0.8470, ("ADD-NORM", "test"): 0.7611,
                ("MLP-NORM", "valid"): 0.7156, ("MLP-NORM", "test"): 0.6702}
    main_detail = {}
    ok_main = True
    for (arm, split), expected in main_ref.items():
        if arm not in main:
            ok_main = False
            main_detail[f"{arm}/{split}"] = "MISSING"
            continue
        got = K.rmse(y[lp.split[split]], main[arm][lp.split[split]])
        main_detail[f"{arm}/{split}"] = {"rmse": round(got, 4), "reference": expected}
        ok_main &= abs(got - expected) < 5e-4
    gates.append(gate("frozen_main_predictions_reproduce", ok_main, main_detail))

    # -- 4. B/E/F identity by canonical key in both vocabularies --------
    lp_main = K.Lipo()
    lp_main._load_vocab("main")
    id_detail = {}
    ok_ids = True
    for sym in ("B", "E", "F"):
        spec = tgt[sym]
        mcol = lp_main.key_index(spec["key"], spec["granularity"])
        id_detail[sym] = {
            "check_column": int(spec["column"]),
            "check_block_index": int(spec["column"] - (0 if spec["granularity"] == "COARSE"
                                                       else lp.n_coarse)),
            "main_column": int(mcol),
            "granularity": spec["granularity"],
            "n_nodes": int(spec["n_nodes"]),
            "key": spec["key"],
        }
        ok_ids &= mcol >= 0
    # the round brief's CHECK columns must be the key-derived ones
    ok_ids &= (tgt["B"]["column"] == 208 and tgt["E"]["column"] == 95 and tgt["F"]["column"] == 615)
    gates.append(gate("BEF_keys_resolve_in_both_vocabularies", ok_ids, id_detail))
    id_detail["note"] = ("CHECK column numbering is the structure-block index; the MAIN "
                         "vocabulary has different numbers and is resolved by key only.")
    gates.append(gate("BEF_check_columns_match_brief",
                      tgt["B"]["column"] == 208 and tgt["E"]["column"] == 95
                      and tgt["F"]["column"] == 615,
                      {k: int(tgt[k]["column"]) for k in ("B", "E", "F")}))

    # -- 5. attribute decoding -----------------------------------------
    sem = K.attr_semantics()
    decoded = {}
    ok_decode = True
    for sym in ("B", "E", "F"):
        spec = tgt[sym]
        parsed = spec["parsed"]
        nodes = [tuple(int(v) for v in n) for n in parsed["nodes"]]
        bonds = [(int(i), int(j), tuple(int(v) for v in a)) for i, j, a in parsed["edges"]]
        decoded[sym] = K.decode_instance(nodes, bonds, spec["granularity"])
        if sym == "B":
            types = [d["element"] for d in decoded[sym]["atoms"]]
            ok_decode &= types.count("C") == 1 and types.count("O") == 2
            btypes = [e["bond_type"] for e in decoded[sym]["bonds"]]
            ok_decode &= sorted(btypes) == ["DOUBLE", "SINGLE"]
        if sym == "F":
            types = [d["element"] for d in decoded[sym]["atoms"]]
            ok_decode &= sorted(types) == ["C", "O"]
            ok_decode &= decoded[sym]["bonds"][0]["bond_type"] == "SINGLE"
            ok_decode &= decoded[sym]["atoms"][1]["num_h"] == 1
    gates.append(gate("BEF_attribute_decode_consistent", ok_decode, decoded))

    # -- 6. B is an induced attributed connected subgraph of E ----------
    pb, pe = tgt["B"]["parsed"], tgt["E"]["parsed"]
    bn = [tuple(int(v) for v in n) for n in pb["nodes"]]
    be = {tuple(sorted((int(i), int(j)))): tuple(int(v) for v in a) for i, j, a in pb["edges"]}
    en = [tuple(int(v) for v in n) for n in pe["nodes"]]
    ee = {tuple(sorted((int(i), int(j)))): tuple(int(v) for v in a) for i, j, a in pe["edges"]}
    # map B node attrs onto E node attrs, require all B edges present in E and no extra
    # E edge inside the mapped B node set (induced subgraph requirement)
    import itertools
    containments = []
    for perm in itertools.permutations(range(len(en)), len(bn)):
        if [en[p] for p in perm] != bn:
            continue
        inv = {p: i for i, p in enumerate(perm)}
        mapped = {tuple(sorted((inv[a], inv[b]))): e
                  for (a, b), e in ee.items() if a in inv and b in inv}
        if mapped == be:
            containments.append([int(p) for p in perm])
    # also record the alternative composition: E minus one carbon = B
    gates.append(gate("B_is_induced_subgraph_of_E",
                      len(containments) > 0,
                      {"B_node_count": len(bn), "E_node_count": len(en),
                       "attributed_isomorphism_embeddings": containments,
                       "B_edges": {f"{a}-{b}": list(v) for (a, b), v in be.items()},
                       "E_edges": {f"{a}-{b}": list(v) for (a, b), v in ee.items()}}))

    # -- 7. F's COARSE projection and its position inside B -------------
    fpar = tgt["F"]["parsed"]
    atom_cols = K.FROZEN["ogb_feature_semantics"]["coarse_atom_columns"]
    bond_cols = K.FROZEN["ogb_feature_semantics"]["coarse_bond_columns"]
    f_coarse_nodes = [tuple(int(n[c]) for c in atom_cols) for n in fpar["nodes"]]
    f_coarse_edges = [(int(i), int(j), tuple(int(a[c]) for c in bond_cols))
                      for i, j, a in fpar["edges"]]
    # the frozen designs store str(canonical_key) so the projection is looked up by its
    # canonical (minimum-orientation) form; both relabelings are tried explicitly.
    proj_key_fwd = (tuple(f_coarse_nodes),
                    tuple((int(i), int(j), tuple(int(v) for v in a))
                          for i, j, a in f_coarse_edges))
    proj_key_rev = ((tuple(f_coarse_nodes[1]), tuple(f_coarse_nodes[0])),
                    ((1, 0, tuple(int(v) for v in f_coarse_edges[0][2])),))
    proj_canon = min(proj_key_fwd, proj_key_rev)
    proj_str = str(proj_canon)
    proj_col = lp.key_index(proj_str, "COARSE")
    proj_family = (int(lp.coarse_family[proj_col]) if proj_col >= 0 else None)
    gates.append(gate("F_coarse_projection_is_2node_CO_single_bond",
                      proj_col >= 0,
                      {"projection_key": proj_str, "column": int(proj_col),
                       "family": proj_family,
                       "family_name": (str(U_FAMILIES()[proj_family]) if proj_family is not None
                                       else None),
                       "F_atom_attrs_full": fpar["nodes"],
                       "B_atom_attrs_coarse": [list(n) for n in bn]}))

    # F must be compatible with the single C-O edge of B: same element pair and
    # the same single bond type after projection.
    b_single = [e for (a, b), e in be.items() if e == (0,)]
    f_proj_bond = f_coarse_edges[0][2]
    gates.append(gate("F_coarse_bond_matches_B_single_edge",
                      f_proj_bond == b_single[0],
                      {"B_single_edge_bond_type": list(b_single[0]),
                       "F_projected_bond": list(f_proj_bond),
                       "interpretation": ("F is a FULL refinement of the same physical "
                                          "C-O single edge type that B contains; whether it "
                                          "lies inside a specific B instance is measured per "
                                          "instance in Phase 1, not assumed.")}))

    # -- 8. re-enumeration matches frozen counts ------------------------
    en = K.enumeration()
    rec_detail = {}
    ok_rec = True
    for sym in ("B", "E", "F"):
        cnt_dev = int(np.abs(en.counts[sym].astype(np.int64)
                             - lp.structure_counts()[:, tgt[sym]["column"]].toarray().ravel()
                             ).max())
        rec_detail[sym] = {"max_abs_count_difference": cnt_dev,
                           "document_frequency_enum": int((en.counts[sym] > 0).sum()),
                           "document_frequency_design": int(
                               (lp.structure_counts()[:, tgt[sym]["column"]] > 0).sum())}
        ok_rec &= cnt_dev == 0
    gates.append(gate("instance_enumeration_matches_frozen_counts", ok_rec, rec_detail))

    # -- 9. official split scaffold overlap (reported, not repaired) ----
    sc = lp.scaffold
    overlap = {}
    for a in ("train", "valid", "test"):
        for b in ("train", "valid", "test"):
            if a < b:
                overlap[f"{a}_{b}"] = int(len(set(sc[lp.split[a]]) & set(sc[lp.split[b]])))
    gates.append(gate("scaffold_overlap_reported", True, overlap))

    payload = {
        "round_id": K.ROUND_ID,
        "environment": K.environment(),
        "n_gates": len(gates),
        "n_passed": int(sum(g["ok"] for g in gates)),
        "gates": gates,
        "asset_hashes": {
            "lipo_design_check": K.sha256_file(
                K.USK / "data" / "lipo_design_cf_fitvocab_v1.npz"),
            "lipo_design_main": K.sha256_file(K.USK / "data" / "lipo_design_cf_v1.npz"),
            "internal_splits": K.sha256_file(K.USK / "data" / "internal_splits.npz"),
            "BEF_keys": K.sha256_file(K.CONFIGS / "frozen.json"),
        },
        "structures": {sym: {k: v for k, v in tgt[sym].items() if k != "key_tuple"}
                       for sym in tgt},
    }
    K.write_json(K.ANALYSIS / "verification.json", payload)
    bad = [g["gate"] for g in gates if not g["ok"]]
    print(f"[phase0] {len(gates) - len(bad)}/{len(gates)} gates pass")
    if bad:
        print("[phase0] FAILED:", bad)
        raise SystemExit(1)


def U_FAMILIES():
    return K.U.FAMILIES


if __name__ == "__main__":
    main()

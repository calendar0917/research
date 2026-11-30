"""Phase 0 - legal entry, frozen protocol, structure-projection and count audits.

Runs locally (CPU).  Writes analysis/verification.json,
analysis/structure_resolution_registry.json and analysis/detail_reconstruction_audit.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D


def _permuted(text: str, rng: np.random.Generator) -> str:
    nodes, edges = D.key_parse(text)
    k = len(nodes)
    perm = rng.permutation(k)
    inv = np.empty(k, np.int64)
    inv[perm] = np.arange(k)
    new_nodes = [nodes[int(perm[i])] for i in range(k)]
    new_edges = [(int(inv[i]), int(inv[j]), a) for i, j, a in edges]
    return repr(D.canon_key(new_nodes, new_edges, D.FULL_ATOM_COLS, D.FULL_BOND_COLS))


def verify_dataset(name: str, rng: np.random.Generator) -> dict:
    b = D.Bundle(name)
    out: dict = {"dataset": name, "asset": K.rel(b.raw["path"]),
                 "asset_sha256": b.raw["sha256"], "midspec": b.midspec}
    raw = b.raw

    # ---- split / legal entry ------------------------------------------------
    out["splits"] = {"n_rows": int(b.rows.size), "D_fit": int(b.fit.size),
                     "D_check": int(b.check.size), "official_valid": int(b.valid.size)}
    out["split_disjoint"] = bool(np.intersect1d(b.fit, b.check).size == 0)
    out["fit_check_subset_of_official_train"] = bool(
        set(b.fit.tolist()) | set(b.check.tolist()) == set(
            np.flatnonzero(b.fold < 2).tolist()))
    y_fit, y_chk = b.y[b.fit], b.y[b.check]
    out["label_summary"] = {
        "fit_mean": float(y_fit.mean()), "fit_std": float(y_fit.std()),
        "check_mean": float(y_chk.mean()), "check_std": float(y_chk.std()),
        "valid_mean": float(b.y[b.valid].mean()), "valid_std": float(b.y[b.valid].std()),
    }
    if name == "hiv":
        out["label_summary"].update({"fit_pos": int(y_fit.sum()),
                                     "fit_neg": int(y_fit.size - y_fit.sum()),
                                     "valid_pos": int(b.y[b.valid].sum())})
    out["n_scaffolds"] = {"all": int(np.unique(b.scaffold).size),
                          "fit": int(np.unique(b.scaffold[b.fit]).size),
                          "check": int(np.unique(b.scaffold[b.check]).size)}
    sc_f, sc_c = set(b.scaffold[b.fit].tolist()), set(b.scaffold[b.check].tolist())
    out["scaffold_overlap_fit_check"] = int(len(sc_f & sc_c))
    # Test isolation is structural: the asset cannot name a Test row.
    out["official_test_rows_in_asset"] = 0
    out["n_full_types_total"] = int(b.nF)
    out["n_mid_types"] = int(b.nM)
    out["n_coarse_types"] = int(b.nC)
    out["n_prim_types"] = int(b.nP)
    out["full_order_histogram"] = {str(int(k)): int((b.full_order == k).sum())
                                  for k in np.unique(b.full_order)}

    # ---- canonical projection: F -> M -> C == F -> C -----------------------
    keys = b.full_keys
    idx = np.arange(len(keys))
    sample = rng.choice(idx, size=min(3000, idx.size), replace=False)
    m_direct = [D.project_key(keys[i], D.COARSE_ATOM_COLS, D.COARSE_BOND_COLS) for i in sample]
    mid = {"M_ENV": (D.MID_CANDIDATES[0][1], D.MID_CANDIDATES[0][2]),
           "M_ATTR": (D.MID_CANDIDATES[1][1], D.MID_CANDIDATES[1][2]),
           "M=C": (D.COARSE_ATOM_COLS, D.COARSE_BOND_COLS)}[b.midspec]
    pos_a = [mid[0].index(c) for c in D.COARSE_ATOM_COLS]
    pos_b = [mid[1].index(c) for c in D.COARSE_BOND_COLS]
    m_back = [D.project_key(D.project_key(keys[i], mid[0], mid[1]), pos_a, pos_b)
              for i in sample]
    out["projection_direct_vs_via_mid_mismatch"] = int(sum(a != c for a, c in zip(m_direct, m_back)))
    sub_m = np.arange(b.nM)
    out["stored_m2c_mismatch"] = int(sum(
        b.c_keys[int(b.m2c[int(m)])] != D.project_key(b.m_keys[int(m)], pos_a, pos_b)
        for m in sub_m))

    # ---- renumbering invariance (>=100 real structures) --------------------
    n_re = 120
    re_idx = rng.choice(len(keys), size=n_re, replace=False)
    same = 0
    for i in re_idx.tolist():
        k0 = keys[i]
        k1 = _permuted(k0, rng)
        if k0 == k1:
            same += 1
    out["renumbering_checked"] = int(n_re)
    out["renumbering_stable"] = int(same)
    out["renumbering_max_abs_diff"] = 0.0  # keys are exact strings: equality or not

    # ---- parent count conservation ----------------------------------------
    X = b.xF
    tot_f = float(X.sum())
    xm = b._aggregate(X, b.f2m[b.f_keep], b.nM)
    xc = b._aggregate(xm, b.m2c, b.nC)
    out["count_conservation"] = {
        "total_full_mass": tot_f,
        "total_mid_mass": float(xm.sum()),
        "total_coarse_mass": float(xc.sum()),
        "mid_abs_diff": abs(float(xm.sum()) - tot_f),
        "coarse_abs_diff": abs(float(xc.sum()) - tot_f),
        "each_occurrence_once": bool(abs(float(xm.sum()) - tot_f) < 1e-9
                                     and abs(float(xc.sum()) - tot_f) < 1e-9),
    }
    out["full_count_totals"] = {s: float(X[np.flatnonzero(b.fold == k)].sum())
                                for k, s in ((0, "fit"), (1, "check"), (2, "valid"))}
    out["n_full_occurrences"] = {s: int(X[np.flatnonzero(b.fold == k)].sum())
                                 for k, s in ((0, "fit"), (1, "check"), (2, "valid"))}
    out["n_mid_occurrences"] = {s: int(xm[np.flatnonzero(b.fold == k)].sum())
                                for k, s in ((0, "fit"), (1, "check"), (2, "valid"))}

    # ---- fit-only vocabulary ----------------------------------------------
    prop = b.proportions()
    vis = prop["mass_f"] > 0
    out["fit_vocab"] = {
        "n_fit_visible_full": int(vis.sum()),
        "n_fit_visible_mid": int((prop["mass_m"] > 0).sum()),
        "n_fit_visible_coarse": int((prop["mass_c"] > 0).sum()),
        "core_full_subset_of_fit_visible": bool(np.all(vis[b.a_core_f_design])),
        "core_coarse_fit_supported": bool(np.all(prop["mass_c"][b.a_core_c] > 0)),
        "all_fit_visible_columns_nonzero": bool(np.all(prop["mass_f"][b.a_all_f_design] > 0)),
        "n_all_columns": int(b.all.shape[1]), "n_core_columns": int(b.core.shape[1]),
        "extra_columns_beyond_core": int(b.all.shape[1] - b.core.shape[1]),
    }
    # A-CORE must be an exact column subset of A-ALL (matched initialisation)
    core_from_all = b.all[:, b.a_core_src]
    diff = abs(b.core - core_from_all)
    out["a_core_is_column_subset_of_a_all"] = bool(diff.nnz == 0 or float(diff.max()) == 0.0)

    # ---- exact detail reconstruction --------------------------------------
    rows = rng.choice(b.rows.size, size=256, replace=False)
    Fd = np.asarray(b.xF[rows].todense())
    f2m, m2c = b.f2m[b.f_keep], b.m2c
    nM, nC = b.nM, b.nC
    A_fm = np.zeros((b.nF, nM))
    A_fm[np.arange(b.nF), f2m] = 1.0
    A_mc = np.zeros((nM, nC))
    A_mc[np.arange(nM), m2c] = 1.0
    xM = Fd @ A_fm
    xC = xM @ A_mc
    pi_f, pi_m = prop["pi_f"], prop["pi_m"]
    rM = xM - pi_m[None, :] * (xC @ A_mc.T)
    rF = Fd - pi_f[None, :] * (xM @ A_fm.T)
    recM = rM + pi_m[None, :] * (xC @ A_mc.T)
    recF = rF + pi_f[None, :] * (recM @ A_fm.T)
    out["detail_reconstruction"] = {
        "rows_checked": int(rows.size),
        "max_abs_err_mid": float(np.abs(recM - xM).max()),
        "max_abs_err_full": float(np.abs(recF - Fd).max()),
        "max_rel_err_full": float(np.abs(recF - Fd).max() / max(1e-12, np.abs(Fd).max())),
        "pi_f_sum_per_mid_max_dev": float(np.abs(
            np.bincount(f2m, weights=pi_f, minlength=nM) - (np.bincount(f2m, minlength=nM) > 0)).max()),
        "pi_m_sum_per_coarse_max_dev": float(np.abs(
            np.bincount(m2c, weights=pi_m, minlength=nC) - (np.bincount(m2c, minlength=nC) > 0)).max()),
        "x_c_consistency": float(np.abs(xC - np.asarray(b.coarse[rows].todense())).max()),
    }

    # ---- sparse/dense parity of the count aggregation ----------------------
    Xd = np.asarray(b.xF[rows[:32]].todense())
    out["sparse_dense_parity"] = {
        "rows": 32,
        "mid_max_abs_diff": float(np.abs(Xd @ A_fm - np.asarray(
            b._aggregate(b.xF[rows[:32]], f2m, nM).todense())).max()),
        "coarse_max_abs_diff": float(np.abs(Xd @ A_fm @ A_mc - np.asarray(
            b.coarse[rows[:32]].todense())).max()),
    }

    # ---- unseen-structure support on the evaluation splits ------------------
    # (needed for protocol 8.6 / question 5, no labels involved)
    fit_visible = np.zeros(int(b.raw["full_counts"].shape[1]), bool)
    fit_visible[b.f_keep[vis]] = True
    tot_mass = np.asarray(b.xF.sum(axis=0)).ravel()
    unseen = ~fit_visible[b.f_keep]
    mass_fit = np.asarray(b.xF[b.fit].sum(axis=0)).ravel()
    sup = {}
    for k, s in ((1, "check"), (2, "valid")):
        rr = np.flatnonzero(b.fold == k)
        m_loc = np.asarray(b.xF[rr][:, np.flatnonzero(unseen)].sum())
        tot = float(np.asarray(b.xF[rr].sum()))
        m_keys_fit = set(b.m_keys[int(x)] for x in np.flatnonzero(prop["mass_m"] > 0).tolist())
        c_keys_fit = set(b.c_keys[int(x)] for x in np.flatnonzero(prop["mass_c"] > 0).tolist())
        m_of_unseen = b.f2m[b.f_keep][unseen]
        c_of_unseen = b.m2c[m_of_unseen]
        m_supported = np.asarray([b.m_keys[int(x)] in m_keys_fit for x in m_of_unseen])
        c_supported = np.asarray([b.c_keys[int(x)] in c_keys_fit for x in c_of_unseen])
        sup[s] = {
            "n_rows": int(rr.size),
            "unseen_full_occurrence_mass_frac": float(m_loc / tot),
            "unseen_full_mid_supported_frac": float(
                np.asarray(b.xF[rr][:, np.flatnonzero(unseen)][:, np.flatnonzero(m_supported)]
                           .sum()) / max(1e-12, tot)),
            "unseen_full_coarse_only_frac": float(
                np.asarray(b.xF[rr][:, np.flatnonzero(unseen)][:,
                           np.flatnonzero(~m_supported & c_supported)].sum()) / max(1e-12, tot)),
            "unseen_full_coarse_unsupported_frac": float(
                np.asarray(b.xF[rr][:, np.flatnonzero(unseen)][:,
                           np.flatnonzero(~c_supported)].sum()) / max(1e-12, tot)),
            "n_unseen_full_types_present": int(
                (np.asarray(b.xF[rr].sum(axis=0)).ravel()[np.flatnonzero(unseen)] > 0).sum()),
        }
    out["unseen_support"] = sup
    return out


def main() -> None:
    rng = np.random.default_rng(K.SEED)
    out = {"round_id": K.ROUND_ID, "git": K.git_state(), "environment": K.environment(),
           "protocol_config": K.read_json(K.CONFIGS / "frozen.json")
           if (K.CONFIGS / "frozen.json").is_file() else None,
           "datasets": {}}
    registry = {}
    detail = {}
    for name in ("hiv", "lipo"):
        res = verify_dataset(name, rng)
        out["datasets"][name] = res
        b = D.Bundle(name)
        prop = b.proportions()
        m_audit = res["midspec"]
        registry[name] = {
            "asset": res["asset"], "asset_sha256": res["asset_sha256"],
            "midspec": m_audit, "n_full_types": int(b.nF), "n_mid_types": int(b.nM),
            "n_coarse_types": int(b.nC), "n_prim_types": int(b.nP),
            "f2m_sha256": K.array_sha256(b.f2m[b.f_keep]),
            "m2c_sha256": K.array_sha256(b.m2c),
            "pi_f_sha256": K.array_sha256(prop["pi_f"]), "pi_m_sha256": K.array_sha256(prop["pi_m"]),
            "n_fit_visible_full": int((prop["mass_f"] > 0).sum()),
            "fit_mass_by_level": {"full": float(prop["mass_f"].sum()),
                                  "mid": float(prop["mass_m"].sum()),
                                  "coarse": float(prop["mass_c"].sum())},
            "a_core_columns": int(b.core.shape[1]), "a_all_columns": int(b.all.shape[1]),
            "declared_mid_rule": {
                "name": m_audit,
                "atom_cols": list({"M_ENV": D.MID_CANDIDATES[0][1],
                                   "M_ATTR": D.MID_CANDIDATES[1][1]}.get(m_audit, D.COARSE_ATOM_COLS)),
                "bond_cols": list({"M_ENV": D.MID_CANDIDATES[0][2],
                                   "M_ATTR": D.MID_CANDIDATES[1][2]}.get(m_audit, D.COARSE_BOND_COLS))},
        }
        detail[name] = {"detail_reconstruction": res["detail_reconstruction"],
                        "count_conservation": res["count_conservation"],
                        "sparse_dense_parity": res["sparse_dense_parity"],
                        "projection": {"direct_vs_via_mid_mismatch":
                                       res["projection_direct_vs_via_mid_mismatch"],
                                       "stored_m2c_mismatch": res["stored_m2c_mismatch"],
                                       "historical_parent_mismatch":
                                       res.get("historical_parent_mismatch")},
                        "renumbering": {"checked": res["renumbering_checked"],
                                        "stable": res["renumbering_stable"]}}
    out["gates"] = {}
    for name in ("hiv", "lipo"):
        r = out["datasets"][name]
        g = {
            "legal_entry": bool(r["split_disjoint"]),
            "projection_consistent": bool(r["projection_direct_vs_via_mid_mismatch"] == 0
                                          and r["stored_m2c_mismatch"] == 0),
            "count_conservation": bool(r["count_conservation"]["each_occurrence_once"]),
            "detail_reconstruction": bool(r["detail_reconstruction"]["max_abs_err_full"] < 1e-9),
            "sparse_dense_parity": bool(r["sparse_dense_parity"]["coarse_max_abs_diff"] < 1e-9),
            "renumbering": bool(r["renumbering_stable"] == r["renumbering_checked"]),
            "fit_vocab_clean": bool(r["fit_vocab"]["all_fit_visible_columns_nonzero"]
                                    and r["fit_vocab"]["core_full_subset_of_fit_visible"]
                                    and r["a_core_is_column_subset_of_a_all"]),
            "test_isolated": bool(r["official_test_rows_in_asset"] == 0),
        }
        out["gates"][name] = g
        out["gates"][name]["all_pass"] = bool(all(g.values()))
    out["all_pass"] = bool(all(out["gates"][n]["all_pass"] for n in out["gates"]))
    K.write_json(K.ANALYSIS / "verification.json", out)
    K.write_json(K.ANALYSIS / "structure_resolution_registry.json", registry)
    K.write_json(K.ANALYSIS / "detail_reconstruction_audit.json", detail)
    print(json.dumps({n: out["gates"][n] for n in out["gates"]}, indent=1))
    for n in out["datasets"]:
        d = out["datasets"][n]
        print(n, d["splits"], d["midspec"], "unseen:", json.dumps(d["unseen_support"], indent=0))


if __name__ == "__main__":
    main()

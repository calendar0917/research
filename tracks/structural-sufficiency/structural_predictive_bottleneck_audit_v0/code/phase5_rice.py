"""Phase 5 — RICE structural interaction decomposition audit.

5.1 mathematical verification of ``Phi(S,v) = sum_{T subset S, v in T} kappa(T,v)``
    on the real support lattice, against the independent brute-force reference
5.2 RAW vs CUM per-order response / cumulant magnitudes, LayerNorm scales,
    gradient magnitudes (from the matched P1 arms)
5.3 frozen high-order block interventions on the P-RICE-CUM checkpoint

No new chemical potential is introduced.  Blanket statement kept everywhere:
kappa is a latent algebraic decomposition of the learned energy, never a measured
molecular property.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import itertools
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C
import spba_train as T

ORDER_OFFSETS = {2: 0, 3: 1, 4: 2}


# ---------------------------------------------------------------------------
# 5.1 verification
# ---------------------------------------------------------------------------


def verify_math(n_molecules: int = 12) -> dict[str, Any]:
    import torch

    import gwic_data as GD
    import rice_energy as E
    import rice_model as RM
    import rice_structure as S
    import rice_tensor as TT

    bundle = T.build_graph_bundle()
    raw = bundle["raw"]
    rng = np.random.default_rng(C.SEED)
    pick = np.sort(rng.choice(C.rows()["fit"], size=n_molecules, replace=False))
    model, info = RM.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                bundle["norm"],
                                config=C.read_json(C.RICE / "configs" / "rice.json"))
    model.eval()
    out: dict[str, Any] = {"n_molecules": int(pick.size),
                           "parameters": info["parameters"]["total"],
                           "phi_kappa_identity": [], "disconnected_kappa_max": 0.0,
                           "root_slot_is_zero": True,
                           "internal_bond_completeness": True,
                           "tensor_shapes": {},
                           "permutation_invariance": []}
    for r in pick.tolist():
        mol = GD.molecule_view(raw, int(r))
        st = S.build_molecule({**mol, "graph_scalars": bundle["graph_scalars"][int(r)]})
        b = TT.collate([int(r)], {int(r): st}, raw, "cpu")
        with torch.no_grad():
            aux = model(b, arm="RICE_CUMULANT", return_aux=True)
        with torch.no_grad():
            u_t, j_t = model.potentials(b)      # (n_atoms, C, 2) and (n_bonds, C, 3)
        u_flat = u_t.detach().numpy().astype(np.float64)
        j = j_t.detach().numpy().astype(np.float64)
        bond_list = [(int(a), int(c), int(k)) for k, (a, c) in
                     enumerate(zip(st.bond_u.tolist(), st.bond_v.tolist()))]
        # brute force over every subset of R2(root) for a few roots
        for root in range(min(4, st.n_atoms)):
            dist = S._bfs_dist(st.n_atoms, S._adjacency(
                st.n_atoms, st.n_bonds, st.bond_u, st.bond_v)[0], root)
            radius = [int(x) for x in np.nonzero((dist >= 0) & (dist <= 2))[0]]
            ref = E.brute_force_kappa(u_flat, j, st.n_atoms, bond_list, root, radius)
            # every subset (connected or not) reconstructed from kappa
            max_err = 0.0
            for key, phi_val in ref["phi"].items():
                recon = np.zeros_like(phi_val)
                ks = sorted(key)
                for sub_size in range(1, len(ks) + 1):
                    for combo in itertools.combinations([x for x in ks if x != root],
                                                        sub_size - 1):
                        sub = frozenset((root,) + combo)
                        recon = recon + ref["kappa"][sub]
                max_err = max(max_err, float(np.abs(recon - phi_val).max()))
            out["phi_kappa_identity"].append({"row": int(r), "root": int(root),
                                              "n_subsets": len(ref["phi"]),
                                              "max_abs_err": max_err,
                                              "n_radius_atoms": len(radius)})
            for key, val in ref["kappa"].items():
                if not E.reference_is_connected(sorted(key), bond_list):
                    out["disconnected_kappa_max"] = max(
                        out["disconnected_kappa_max"], float(np.abs(val).max()))
        # root identity and internal-bond completeness for every stored support
        for size in (2, 3, 4):
            atoms = st.atoms[size]
            if atoms.shape[0] == 0:
                continue
            if int((atoms[:, 0] < 0).sum()) != 0:
                out["root_slot_is_zero"] = False
            for row_i in range(min(atoms.shape[0], 200)):
                Sset = set(int(x) for x in atoms[row_i] if x >= 0)
                real = {(min(a, c), max(a, c)) for a, c, _ in bond_list
                        if a in Sset and c in Sset}
                stored = set()
                for term in range(6):
                    bid = int(st.bonds[size][row_i, term])
                    if bid >= 0:
                        a, c = bond_list[bid][0], bond_list[bid][1]
                        stored.add((min(a, c), max(a, c)))
                if stored != real:
                    out["internal_bond_completeness"] = False
        for size in (2, 3, 4):
            out["tensor_shapes"][f"atoms_{size}"] = list(b[f"atoms_{size}"].shape)
            out["tensor_shapes"][f"bonds_{size}"] = list(b[f"bonds_{size}"].shape)
            out["tensor_shapes"][f"bslot_{size}"] = list(b[f"bslot_{size}"].shape)
            out["tensor_shapes"][f"phi_{size}"] = list(aux["phi"][size].shape)
            out["tensor_shapes"][f"kappa_{size}"] = list(aux["kappa"][size].shape)
    out["all_identities_hold"] = all(x["max_abs_err"] < 1e-9
                                     for x in out["phi_kappa_identity"])
    out["max_identity_error"] = max(x["max_abs_err"] for x in out["phi_kappa_identity"])
    out["ledger"] = {"RAW": "aggregates Phi", "CUMULANT": "aggregates kappa",
                     "shared_parameters": True, "shared_supports": True,
                     "shared_Phi_computation": True}
    return out


# ---------------------------------------------------------------------------
# 5.2 RAW vs CUM response magnitudes / gradients
# ---------------------------------------------------------------------------


def magnitude_audit(n_molecules: int = 256) -> dict[str, Any]:
    import torch
    import rice_energy as E
    import rice_model as RM
    import rice_tensor as TT

    bundle = T.build_graph_bundle()
    structs = T.build_rice_structs(bundle)
    rows = np.sort(C.rows()["fit"][:n_molecules])
    cfg = C.read_json(C.RICE / "configs" / "rice.json")
    model, info = RM.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                bundle["norm"], config=cfg)
    model.eval()
    out: dict[str, Any] = {}
    b = TT.collate(rows.tolist(), structs, bundle["raw"], "cpu")
    with torch.no_grad():
        aux = model(b, arm="RICE_CUMULANT", return_aux=True)
    for name, values in (("phi", aux["phi"]), ("kappa", aux["kappa"])):
        rec = {}
        for size in (2, 3, 4):
            v = values[size]
            rec[f"order{size}"] = {
                "n_supports": int(v.shape[0]),
                "rms": float(torch.sqrt((v ** 2).mean())),
                "mean_abs": float(v.abs().mean()),
                "max_abs": float(v.abs().max()),
            }
        rec["order1"] = {"n_supports": int(aux["u_flat"].shape[0]),
                         "rms": float(torch.sqrt((aux["u_flat"] ** 2).mean()))}
        # per-order pooled block scale before / after the LayerNorm
        norms = {}
        for order in (1, 2, 3, 4):
            pooled = torch.cat([aux["words"][order]["sum"],
                                aux["words"][order]["mean"],
                                aux["words"][order]["std"]], dim=1) if order > 1 else None
            if pooled is None:
                continue
            post = model.order_norm[order - 1](pooled)
            norms[f"order{order}"] = {
                "pre_ln_rms": float(torch.sqrt((pooled ** 2).mean())),
                "post_ln_rms": float(torch.sqrt((post ** 2).mean())),
                "pre_ln_max_abs": float(pooled.abs().max()),
                "log1p_count_mean": float(aux["words"][order]["count"].log1p().mean()),
            }
        rec["layer_norm_scales"] = norms
        out[name] = rec
    return out


# ---------------------------------------------------------------------------
# 5.3 frozen high-order block interventions
# ---------------------------------------------------------------------------


def block_means(rows: np.ndarray, structs, bundle, model) -> dict[int, np.ndarray]:
    import torch
    import rice_tensor as TT

    acc = {2: [], 3: [], 4: []}
    with torch.no_grad():
        for s in range(0, rows.size, 256):
            part = rows[s:s + 256]
            b = TT.collate(part.tolist(), structs, bundle["raw"], "cpu")
            aux = model(b, arm="RICE_CUMULANT", return_aux=True)
            for order in (2, 3, 4):
                w = aux["words"][order]
                pooled = torch.cat([w["sum"], w["mean"], w["std"]], dim=1)
                acc[order].append(pooled.numpy())
    return {k: np.concatenate(v, axis=0).mean(axis=0) for k, v in acc.items()}


def block_interventions() -> dict[str, Any]:
    import torch
    import rice_model as RM
    import rice_tensor as TT

    bundle = T.build_graph_bundle()
    structs = T.build_rice_structs(bundle)
    rows = T.allowed_rows()
    cfg = C.read_json(C.RICE / "configs" / "rice.json")
    model, info = RM.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                bundle["norm"], config=cfg)
    rep = C.report_json("P-RICE-CUM")
    blob = torch.load(C.REPO / rep["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    fit = C.rows()["fit"]
    means = block_means(fit, structs, bundle, model)
    y = C.labels()
    pos = {int(r): k for k, r in enumerate(rows.tolist())}

    mu_y, sd_y = C.target_scaler()

    def predict(override_orders: tuple[int, ...] | None = None,
                size_off: tuple[int, ...] = ()) -> np.ndarray:
        out = np.zeros(rows.size, np.float64)
        with torch.no_grad():
            for s in range(0, rows.size, 256):
                part = rows[s:s + 256]
                b = TT.collate(part.tolist(), structs, bundle["raw"], "cpu")
                kw = {}
                if override_orders:
                    kw["block_override"] = {o: torch.from_numpy(means[o])
                                            for o in override_orders}
                if size_off:
                    kw["size_off"] = size_off
                    kw["size_off_counts"] = False
                o = model(b, arm="RICE_CUMULANT", return_aux=False, **kw)["yhat_std"]
                out[s:s + part.size] = o.numpy() * sd_y + mu_y
        return out

    base = predict()
    stored = C.predict_all("P-RICE-CUM")
    ref = np.array([stored[pos[int(r)]] for r in rows.tolist()])
    variants = {"order4": (4,), "order3_4": (3, 4), "order2_3_4": (2, 3, 4)}
    res: dict[str, Any] = {
        "base_reconstruction_max_abs_diff": float(np.abs(base - ref).max()),
        "block_variance_D_fit": {f"order{o}": float(np.var(means[o])) for o in (2, 3, 4)},
        "variants": {},
    }
    for name, orders in variants.items():
        p = predict(override_orders=orders)
        rec = {"orders": list(orders),
               "pred_rms_change": float(np.sqrt(np.mean((p - base) ** 2))),
               "pred_mae_change": float(np.mean(np.abs(p - base)))}
        for s in ("fit", "check", "train", "valid"):
            idx = np.array([pos[int(r)] for r in C.rows()[s]])
            rec[f"{s}_rmse"] = C.rmse(y[C.rows()[s]], p[idx])
            rec[f"{s}_rmse_change"] = rec[f"{s}_rmse"] - C.rmse(y[C.rows()[s]], base[idx])
        res["variants"][name] = rec
    p_low = predict(size_off=(3, 4))
    rec = {"orders": [3, 4], "mode": "response channels zeroed, count channels kept"}
    for s in ("fit", "check", "train", "valid"):
        idx = np.array([pos[int(r)] for r in C.rows()[s]])
        rec[f"{s}_rmse"] = C.rmse(y[C.rows()[s]], p_low[idx])
        rec[f"{s}_rmse_change"] = rec[f"{s}_rmse"] - C.rmse(y[C.rows()[s]], base[idx])
    res["variants"]["cum_low_frozen"] = rec
    return res


def main() -> None:
    out: dict[str, Any] = {}
    with C.Timer("phase5/math"):
        out["math_verification"] = verify_math()
    with C.Timer("phase5/magnitudes"):
        out["magnitude_audit"] = magnitude_audit()
    with C.Timer("phase5/interventions"):
        out["block_interventions"] = block_interventions()
    # matched-arm comparison from the P1 reports
    cmp = {}
    for arm in ("P-RICE-RAW", "P-RICE-CUM"):
        rep = C.report_json(arm)
        if rep:
            cmp[arm] = {"metrics_best": rep["metrics_best"],
                        "metrics_final": rep["metrics_final"],
                        "best_epoch": rep["best_epoch"],
                        "active_parameters": rep["active_parameters"]}
    cur = {}
    for arm in ("P-RICE-RAW", "P-RICE-CUM"):
        p = C.RUNS / arm / "curve.csv"
        if p.is_file():
            import csv

            with p.open() as fh:
                rows = list(csv.DictReader(fh))
            cur[arm] = {"first_epoch": rows[0], "best_grad_norm_mean":
                        float(np.mean([float(r["grad_norm_mean"]) for r in rows])),
                        "final_epoch": rows[-1]}
    out["matched_arms"] = cmp
    out["curves_summary"] = cur
    out["interpretation_boundary"] = [
        "Phi and kappa are a deterministic invertible decomposition on the complete "
        "support lattice; that does NOT imply the pooled sentence keeps the same information.",
        "A CUM advantage is evidence about the interaction-decomposition inductive bias, "
        "not evidence of a physical higher-order energy.",
        "kappa is latent and algebraic; it is never a measured molecular property.",
    ]
    C.write_json(C.ANALYSIS / "rice_factorisation_audit.json", out)
    print(json.dumps({k: out["math_verification"][k] for k in
                      ("all_identities_hold", "max_identity_error",
                       "disconnected_kappa_max", "root_slot_is_zero",
                       "internal_bond_completeness")}, indent=1))


if __name__ == "__main__":
    main()

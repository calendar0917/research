"""Phase 0 — fast data / frozen-asset / structure / invariance verification."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np

import lscf_common as L
import lscf_gates as G
import lscf_structure as S
import spba_common as C


def data_checks() -> dict:
    r = L.rows()
    y = L.labels()
    allowed = L.allowed_rows()
    scaf = L.scaffolds()
    asset = L.SPBA / "data" / "labels_allowed.npz"
    out = {
        "n_graphs": int(C.lipo().n),
        "splits": {k: int(r[k].size) for k in ("fit", "check", "train", "valid", "test")},
        "allowed_rows": int(allowed.size),
        "label_finite_outside_allowed": int(np.sum(np.isfinite(y) & ~np.isin(
            np.arange(y.size), allowed))),
        "label_finite_on_test": int(np.sum(np.isfinite(y[r["test"]]))),
        "test_rows_in_allowed": int(np.intersect1d(allowed, r["test"]).size),
        "fit_check_overlap": int(np.intersect1d(r["fit"], r["check"]).size),
        "train_valid_overlap": int(np.intersect1d(r["train"], r["valid"]).size),
        "n_scaffolds_fit": int(np.unique(scaf[r["fit"]]).size),
        "fold_sizes": {str(k): int(np.sum(L.fit_folds() == k)) for k in range(3)},
        "target_mean_fit": float(y[r["fit"]].mean()),
        "target_std_fit": float(y[r["fit"]].std()),
        "label_asset": L.rel(L.SPBA / "data" / "labels_allowed.npz"),
        "label_asset_sha256": L.sha256_file(L.SPBA / "data" / "labels_allowed.npz"),
    }
    with np.load(L.SPBA / "data" / "labels_allowed.npz") as z:
        rid = np.asarray(z["row_id"], np.int64)
    out["label_asset_rows"] = int(rid.size)
    out["label_asset_equals_allowed"] = bool(np.array_equal(rid, allowed))
    out["label_asset_test_intersection"] = int(np.intersect1d(rid, r["test"]).size)
    return out


def frozen_checks(inv: dict) -> dict:
    d = C.design_data()
    keys = [eval(k) if isinstance(k, str) else tuple(k) for k in d.keys]
    full = [(i, keys[i]) for i in range(len(keys)) if str(d.granularity[i]) == "FULL"]
    node_widths = Counter(len(k[0]) for _, k in full)
    edge_widths = Counter(len(k[1][0][2]) if k[1] else -1 for _, k in full)
    atom_widths = Counter(len(k[0][0]) for _, k in full)
    return {
        "n_coarse": int(d.n_coarse), "n_full": int(d.n_full),
        "family_counts": dict(Counter(str(x) for x in d.family)),
        "full_node_widths": {str(k): int(v) for k, v in node_widths.items()},
        "full_atom_attribute_widths": {str(k): int(v) for k, v in atom_widths.items()},
        "full_edge_bond_attribute_widths": {str(k): int(v) for k, v in edge_widths.items()},
        "vocab_asset": L.rel(L.USK / "data" / "lipo_design_cf_fitvocab_v1.npz"),
        "vocab_asset_sha256": L.sha256_file(L.USK / "data" / "lipo_design_cf_fitvocab_v1.npz"),
        "inventory_descriptor_dim": int(inv["desc_dim"]),
        "schema_atom_dims": L.ATOM_DIMS, "schema_bond_dims": L.BOND_DIMS,
        "checkpoints_present": {k: L.FROZEN[k].is_file() for k in L.FROZEN},
        "checkpoints_sha256": {k: (L.sha256_file(L.FROZEN[k]) if L.FROZEN[k].is_file() else None)
                               for k in L.FROZEN},
        "predictions_present": {a: (L.SPBA / "runs" / a / "predictions.npz").is_file()
                                for a in ("P-GINE2", "P-R2", "P-COUNT", "P-GINE5")},
    }


def main() -> None:
    data = data_checks()
    if not (L.DATA / "inventory.npz").is_file():
        inv = S.build_inventory()
    else:
        inv = S.load_inventory()
    stats = S.inventory_statistics(inv)
    sig = S.signature_support(inv)
    gates = G.run_all_gates(inv)
    frozen = frozen_checks(inv)
    payload = {"round_id": L.ROUND_ID, "data": data, "frozen_assets": frozen,
               "inventory_statistics": stats, "local_signature_support": sig,
               "engineering_gates": gates,
               "git": L.git_state(), "environment": L.environment()}
    L.write_json(L.ANALYSIS / "verification.json", payload)
    L.write_json(L.ANALYSIS / "structure_inventory.json",
                 {"statistics": stats, "signature_support": sig})
    print(json.dumps({"data_ok": data["label_finite_on_test"] == 0
                      and data["test_rows_in_allowed"] == 0,
                      "gates": gates["all_passed"],
                      "inventory": {k: stats[k] for k in
                                    ("n_motif_occurrences", "n_oov_motif_occurrences",
                                     "n_motif_types_used", "n_unique_rooted_content")}},
                     indent=1), flush=True)


if __name__ == "__main__":
    main()

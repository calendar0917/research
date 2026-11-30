"""Phase 4 — why does the R2 local computation help?

4.0  audit of the actual pre-backbone root feature blocks
4.1  UNBIND validity gate (label-free, checked before any training)
4.2  frozen-checkpoint interventions on the P-R2 best checkpoint
4.3  matched retraining is executed by the GPU shard (R2-EARLY / R2-UNBIND)

Interventions are label-free and deterministic.  The UNBIND rule is never
strengthened after seeing predictive performance.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C
import spba_train as T


def load_model():
    import torch
    import gwic_model as GM
    import spba_r2

    bundle = T.build_graph_bundle()
    cfg = C.read_json(C.GWIC / "configs" / "gwic.json")
    model, info = GM.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                bundle["norm"], use_words=False, config=cfg)
    model.__class__ = spba_r2.R2Variant
    rep = C.report_json("P-R2")
    blob = torch.load(C.REPO / rep["checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return bundle, model, info, rep


# ---------------------------------------------------------------------------
# 4.0 block audit
# ---------------------------------------------------------------------------


def block_audit(bundle, model) -> dict[str, Any]:
    import torch
    import gwic_tensor as GT

    rows = C.rows()["fit"][:32]
    b = GT.collate(rows.tolist(), T.build_r2_structs(bundle), bundle["raw"], "cpu")
    a = model.embed_atoms(b["atom_feat"])
    braw = model.embed_bonds_raw(b["bond_feat"])
    bb = model.encode_bonds(a, b["bond_index"], braw)
    with torch.no_grad():
        model.encode_x(b, a, bb, return_blocks=True)
        blk = model._last_blocks
    widths = {k: int(v.shape[1]) for k, v in blk.items() if torch.is_tensor(v)}
    return {
        "backbone_in_dim": int(model.backbone_in_dim),
        "readout_in_dim": int(model.readout_in_dim),
        "blocks": {
            "a": {"width": 48, "content": "root atom embedding (OGB 9 categorical fields)"},
            "bsum": {"width": 24, "content": "sum of encoded incident bonds"},
            "bmean": {"width": 24, "content": "mean of encoded incident bonds"},
            "nbr_sum": {"width": 16, "content": "S1 joint (neighbour atom type, bond type) sum"},
            "path_sum": {"width": 72, "content": "S2 typed rooted 2-path summary "
                                                  "[path emb, end type, joint, closure]"},
            "content_sum": {"width": 48, "content": "S2 gate x end-atom embedding"},
            "r2_sum": {"width": 24, "content": "all real induced bonds of R2(v), sum"},
            "r2_mean": {"width": 24, "content": "same, mean"},
            "r2_bucket": {"width": 72, "content": "R2 bonds bucketed by min distance to root"},
            "d1_sum": {"width": 48, "content": "R2 atoms at distance exactly 1"},
            "d1_mean": {"width": 48},
            "d2_sum": {"width": 48, "content": "R2 atoms at distance exactly 2"},
            "d2_mean": {"width": 48},
            "scal": {"width": 5, "content": "fit-standardised atom scalars"},
            "r2_scal": {"width": 3, "content": "log1p R2 atom/bond counts"},
        },
        "measured_widths": {k: v for k, v in widths.items() if k in
                            ("path_sum", "content_sum", "x", "nbr_sum")},
        "readout": "[h_sum, h_mean, h_std, a_mean, a_std, b_mean, b_std, g]",
        "note": ("the input comes from the full R2 support but the internal representation "
                 "is a set of typed statistics, not a lossless local graph encoder"),
        "n_roots_example_batch": int(b["n_atoms"]),
    }


# ---------------------------------------------------------------------------
# 4.1 UNBIND gate
# ---------------------------------------------------------------------------


def unbind_gate(bundle, model) -> dict[str, Any]:
    import gwic_tensor as GT
    import spba_r2

    structs = T.build_r2_structs(bundle)
    keys = ("n_molecules", "n_roots", "roots_with_changed_s2", "molecules_changed")
    out: dict[str, Any] = {}
    total = {k: 0 for k in keys}
    total.update({"path_ok": True, "content_ok": True, "gm_ok": True})
    for split in ("fit", "check", "train", "valid"):
        rows = C.rows()[split]
        agg = {k: 0 for k in keys}
        agg.update({"path_ok": True, "content_ok": True, "gm_ok": True,
                    "max_pred_change": 0.0})
        for s in range(0, rows.size, 64):
            b = GT.collate(rows[s:s + 64].tolist(), structs, bundle["raw"], "cpu")
            st = spba_r2.intervention_strength(model, b)
            agg["n_molecules"] += st["n_molecules"]
            agg["n_roots"] += st["n_roots"]
            agg["roots_with_changed_s2"] += st["roots_with_changed_s2"]
            agg["molecules_changed"] += st["molecules_with_changed_joint_row_multiset"]
            agg["path_ok"] &= st["path_sum_multiset_preserved"]
            agg["content_ok"] &= st["content_sum_multiset_preserved"]
            agg["gm_ok"] &= st["graph_mean_preserved"]
            agg["max_pred_change"] = max(agg["max_pred_change"],
                                         st["prediction_max_abs_change"])
        total["n_molecules"] += agg["n_molecules"]
        total["n_roots"] += agg["n_roots"]
        total["roots_with_changed_s2"] += agg["roots_with_changed_s2"]
        total["molecules_changed"] += agg["molecules_changed"]
        total["path_ok"] &= agg["path_ok"]
        total["content_ok"] &= agg["content_ok"]
        total["gm_ok"] &= agg["gm_ok"]
        agg["root_fraction_changed"] = agg["roots_with_changed_s2"] / max(1, agg["n_roots"])
        agg["molecule_fraction_changed"] = agg["molecules_changed"] / max(1, agg["n_molecules"])
        out[split] = agg
    thr = float(C.read_json(C.CONFIGS / "frozen.json")["r2"]
                ["unbind_min_changed_molecule_fraction"])
    gate = {
        "per_split": out,
        "threshold_molecule_fraction": thr,
        "block_multisets_preserved": bool(total["path_ok"] and total["content_ok"]),
        "graph_mean_preserved": bool(total["gm_ok"]),
        "root_fraction_changed_overall": total["roots_with_changed_s2"] / max(1, total["n_roots"]),
        "molecule_fraction_changed_overall": (total["molecules_changed"]
                                              / max(1, total["n_molecules"])),
        "evaluation_split_molecule_fraction": out["check"]["molecule_fraction_changed"],
        "passes": bool(out["check"]["molecule_fraction_changed"] >= thr
                       and total["path_ok"] and total["content_ok"] and total["gm_ok"]),
        "verdict": ("ROOT_BINDING_STRONG" if out["check"]["molecule_fraction_changed"] >= thr
                    else "ROOT_BINDING_NULL_WEAK"),
    }
    return gate


# ---------------------------------------------------------------------------
# 4.2 frozen interventions
# ---------------------------------------------------------------------------


def _predict_variant(model, structs, raw, rows, **kw) -> np.ndarray:
    import torch
    import spba_r2

    mu, sd = C.target_scaler()
    out = np.zeros(rows.size, np.float64)
    with torch.no_grad():
        for s in range(0, rows.size, 256):
            part = rows[s:s + 256]
            b = spba_r2._collate(part, structs, raw, "cpu")
            if kw.get("row_perm_molecules"):
                import torch as _t

                x_rows = []
                mol = b["atom_mol"].numpy()
                for m in range(int(b["n_molecules"])):
                    take = np.nonzero(mol == m)[0]
                    x_rows.append(np.roll(take, 1))
                kw2 = {k: v for k, v in kw.items() if k != "row_perm_molecules"}
                o = model.forward_variant(b, row_perm=np.concatenate(x_rows), **kw2)
            else:
                o = model.forward_variant(b, **kw)
            out[s:s + part.size] = o["yhat_std"].numpy() * sd + mu
    return out


def fit_block_means(model, structs, raw, fit) -> dict[str, Any]:
    import torch
    import spba_r2

    keys = ("h_sum", "h_mean", "h_std", "a_mean", "a_std", "b_mean", "b_std", "g")
    acc = {k: [] for k in keys}
    with torch.no_grad():
        for s in range(0, fit.size, 256):
            b = spba_r2._collate(fit[s:s + 256], structs, raw, "cpu")
            aux = model.forward_variant(b, return_aux=True)
            for k in keys:
                acc[k].append(aux[k].numpy())
    return {k: np.concatenate(v).mean(axis=0) for k, v in acc.items()}


def frozen_interventions(bundle, model) -> dict[str, Any]:
    structs = T.build_r2_structs(bundle)
    raw = bundle["raw"]
    rows = T.allowed_rows()
    y = C.labels()
    pos = {int(r): k for k, r in enumerate(rows.tolist())}
    fit = C.rows()["fit"]
    means = fit_block_means(model, structs, raw, fit)
    base = _predict_variant(model, structs, raw, rows)
    stored = C.predict_all("P-R2")
    ref = np.array([stored[pos[int(r)]] for r in rows.tolist()])

    variants = {
        "EARLY": lambda: _predict_variant(model, structs, raw, rows, early=True),
        "UNBIND": lambda: _predict_variant(model, structs, raw, rows, unbind=True),
        "ROW_PERM_NEGATIVE_CONTROL": lambda: _predict_variant(
            model, structs, raw, rows, row_perm_molecules=True),
        "READOUT_H_MEAN": lambda: _predict_variant(
            model, structs, raw, rows,
            h_override={k: means[k] for k in ("h_sum", "h_mean", "h_std")}),
        "READOUT_AB_MEAN": lambda: _predict_variant(
            model, structs, raw, rows,
            ab_override={k: means[k] for k in ("a_mean", "a_std", "b_mean", "b_std")}),
        "READOUT_G_MEAN": lambda: _predict_variant(
            model, structs, raw, rows, g_override=means["g"]),
    }
    out: dict[str, Any] = {
        "base_reconstruction_max_abs_diff": float(np.abs(base - ref).max()),
        "n_rows": int(rows.size),
        "variants": {},
    }
    for name, fn in variants.items():
        p = fn()
        rec = {"pred_rms_change": float(np.sqrt(np.mean((p - base) ** 2))),
               "pred_mae_change": float(np.mean(np.abs(p - base))),
               "pred_max_abs_change": float(np.abs(p - base).max())}
        for s in ("fit", "check", "train", "valid"):
            idx = np.array([pos[int(r)] for r in C.rows()[s]])
            rec[f"{s}_rmse"] = C.rmse(y[C.rows()[s]], p[idx])
            rec[f"{s}_rmse_change"] = rec[f"{s}_rmse"] - C.rmse(y[C.rows()[s]], base[idx])
        out["variants"][name] = rec
        np.savez_compressed(C.DATA / f"r2_frozen_{name}.npz", pred=p, rows=rows)
        print(f"[phase4] {name}: check {rec['check_rmse']:.4f} "
              f"({rec['check_rmse_change']:+.4f}) rms_change={rec['pred_rms_change']:.4f}",
              flush=True)
    out["fit_block_means"] = {k: v.tolist() for k, v in means.items()}
    out["interpretation"] = (
        "Frozen interventions may move the input off the training distribution. They "
        "measure the checkpoint's dependence on a block, not the task value of the "
        "information in that block.")
    return out


def main() -> None:
    bundle, model, info, rep = load_model()
    out: dict[str, Any] = {"parameters": info["parameters"]["total"],
                           "best_epoch": rep["best_epoch"]}
    with C.Timer("phase4/blocks"):
        out["block_audit"] = block_audit(bundle, model)
    with C.Timer("phase4/gate"):
        out["unbind_gate"] = unbind_gate(bundle, model)
    with C.Timer("phase4/frozen"):
        out["frozen_interventions"] = frozen_interventions(bundle, model)
    # matched retraining results, if the shard already produced them
    for arm in ("R2-EARLY", "R2-UNBIND", "R2-GLOBAL-ONLY"):
        r = C.report_json(arm)
        if r:
            out.setdefault("matched_retraining", {})[arm] = {
                "metrics_best": r["metrics_best"], "metrics_final": r["metrics_final"],
                "best_epoch": r["best_epoch"],
                "active_parameters": r["active_parameters"],
                "total_parameters": r["total_parameters"]}
    C.write_json(C.ANALYSIS / "local_binding_audit.json", out)
    print(json.dumps({"gate_passes": out["unbind_gate"]["passes"],
                      "molecule_fraction_changed":
                          out["unbind_gate"]["molecule_fraction_changed_overall"]},
                     indent=1))


if __name__ == "__main__":
    main()

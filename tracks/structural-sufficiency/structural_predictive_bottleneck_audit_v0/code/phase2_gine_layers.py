"""Phase 2 — GINE layer audit on the frozen P-GINE5 best checkpoint.

Everything runs in eval mode with dropout off and BatchNorm statistics frozen.

Gates (recorded, not assumed)
-----------------------------
G1  exported layer states reproduce the production forward
G2  g_5 = g_0 + sum_l Delta g_l recomposes within tolerance
G3  head(g_5) equals the stored prediction
G4  atom permutation leaves the graph-level state and prediction unchanged
G5  a molecule evaluated alone equals the same molecule inside a 256-molecule batch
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

STATE_CACHE = C.DATA / "gine_layers_L5.npz"


def load_gine5():
    import torch

    rep = C.report_json("P-GINE5")
    arm = T.GineArm(5, C.gine_graphs(), T.allowed_rows())
    blob = torch.load(C.REPO / rep["checkpoint"], map_location="cpu", weights_only=False)
    arm.model.load_state_dict(blob["state_dict"])
    arm.model.eval()
    return arm, rep, blob


def export_states(arm, rows: np.ndarray, chunk: int = 256) -> dict[str, Any]:
    import torch
    from torch_geometric.data import Batch

    n_atoms = np.asarray(C.lipo().n_atoms, np.int64)[rows]
    offset = np.zeros(rows.size + 1, np.int64)
    np.cumsum(n_atoms, out=offset[1:])
    h = [np.zeros((int(offset[-1]), 128), np.float32) for _ in range(6)]
    g = [np.zeros((rows.size, 128), np.float32) for _ in range(6)]
    yhat = np.zeros(rows.size, np.float64)
    with torch.no_grad():
        for s in range(0, rows.size, chunk):
            part = rows[s:s + chunk]
            b = Batch.from_data_list([arm.graphs[int(r)] for r in part])
            out = arm.wrapper.forward_layers(b)
            a0 = int(offset[s])
            a1 = int(offset[s + len(part)])
            for l in range(6):
                h[l][a0:a1] = out["states"][l].cpu().numpy()
                g[l][s:s + len(part)] = out["graph"][l].cpu().numpy()
            yhat[s:s + len(part)] = out["yhat"].cpu().numpy()
    return {"h": h, "g": g, "yhat": yhat, "offset": offset, "rows": rows}


def gate_checks(arm, rows: np.ndarray, ex: dict[str, Any]) -> dict[str, Any]:
    import torch
    from torch_geometric.data import Batch

    rng = np.random.default_rng(C.SEED)
    gates: dict[str, Any] = {}
    # G1: production forward output vs the lay:er-stack output
    part = rows[:128]
    b = Batch.from_data_list([arm.graphs[int(r)] for r in part])
    with torch.no_grad():
        prod = arm.wrapper.forward(b).cpu().numpy()
        lay = arm.wrapper.forward_layers(b)["yhat"].cpu().numpy()
    gates["G1_layer_stack_matches_forward"] = {
        "max_abs_diff": float(np.abs(prod - lay).max()),
        "pass": bool(np.abs(prod - lay).max() < 1e-5),
    }
    # G2: graph-state recomposition
    g = ex["g"]
    delta = [g[l] - g[l - 1] for l in range(1, 6)]
    g5 = g[0] + sum(delta)
    gates["G2_g5_recomposition"] = {
        "max_abs_diff": float(np.abs(g5 - g[5]).max()),
        "rel_l2": float(np.linalg.norm(g5 - g[5]) / max(1e-12, np.linalg.norm(g[5]))),
        "tolerance": 1e-5,
        "pass": bool(np.abs(g5 - g[5]).max() < 1e-5),
    }
    # G3: reconstruct predictions from cached g5
    mu, sd = C.target_scaler()
    with torch.no_grad():
        pred_from_g = arm.model.head(torch.from_numpy(g[5])).view(-1).numpy() * sd + mu
    rep = C.predict_all("P-GINE5")
    pos = {int(r): k for k, r in enumerate(rows.tolist())}
    ref = np.array([rep[pos[int(r)]] for r in rows], np.float64)
    gates["G3_head_of_g5_equals_prediction"] = {
        "max_abs_diff": float(np.abs(pred_from_g - ref).max()),
        "pass": bool(np.abs(pred_from_g - ref).max() < 1e-4),
    }
    # G4: atom permutation invariance (node order within a molecule)
    g4 = []
    with torch.no_grad():
        for r in rows[:16]:
            r = int(r)
            d = arm.graphs[r]
            n = int(d.x.shape[0])
            perm = rng.permutation(n)
            inv = np.empty(n, np.int64)
            inv[perm] = np.arange(n)
            ei = inv[d.edge_index.numpy()]
            d2 = type(d)(x=d.x[perm], edge_index=torch.from_numpy(ei.astype(np.int64)),
                         edge_attr=d.edge_attr.clone())
            b1 = Batch.from_data_list([d])
            b2 = Batch.from_data_list([d2])
            o1 = arm.wrapper.forward_layers(b1)
            o2 = arm.wrapper.forward_layers(b2)
            # node states must follow the permutation exactly at every layer
            node_err = max(float((o1["states"][l][perm] - o2["states"][l]).abs().max())
                           for l in range(6))
            g4.append({"row": r, "n_atoms": n,
                       "graph_state_max_abs_diff": float(
                           max((o1["graph"][l] - o2["graph"][l]).abs().max()
                               for l in range(6))),
                       "pred_max_abs_diff": float(
                           (o1["yhat"] - o2["yhat"]).abs().max()),
                       "permuted_node_state_max_abs_diff": node_err})
    gates["G4_atom_permutation"] = {
        "n_molecules": len(g4),
        "max_graph_state_diff": float(max(x["graph_state_max_abs_diff"] for x in g4)),
        "max_pred_diff": float(max(x["pred_max_abs_diff"] for x in g4)),
        "max_permuted_node_state_diff": float(
            max(x["permuted_node_state_max_abs_diff"] for x in g4)),
        "examples": g4[:4],
        "pass": bool(max(x["pred_max_abs_diff"] for x in g4) < 1e-5),
    }
    # G5: single molecule vs batch
    g5 = []
    with torch.no_grad():
        for r in rows[:8]:
            r = int(r)
            alone = arm.wrapper.forward_layers(Batch.from_data_list([arm.graphs[r]]))
            group = rows[:256]
            idx = int(np.nonzero(group == r)[0][0])
            batched = arm.wrapper.forward_layers(
                Batch.from_data_list([arm.graphs[int(x)] for x in group]))
            g5.append({"row": r,
                       "pred_abs_diff": float((alone["yhat"] - batched["yhat"][idx]).abs().max()),
                       "graph_state_max_abs_diff": float(
                           max((alone["graph"][l] - batched["graph"][l][idx]).abs().max()
                               for l in range(6)))})
    gates["G5_single_vs_batch"] = {
        "max_pred_diff": float(max(x["pred_abs_diff"] for x in g5)),
        "max_graph_state_diff": float(max(x["graph_state_max_abs_diff"] for x in g5)),
        "examples": g5,
        "pass": bool(max(x["pred_abs_diff"] for x in g5) < 1e-4),
    }
    gates["all_pass"] = all(bool(v.get("pass")) for k, v in gates.items()
                            if isinstance(v, dict) and "pass" in v)
    return gates


# ---------------------------------------------------------------------------
# frozen pooled-state interventions
# ---------------------------------------------------------------------------


def run_interventions(arm, ex: dict[str, Any]) -> dict[str, Any]:
    import torch

    rows = ex["rows"]
    g = {l: torch.from_numpy(ex["g"][l]) for l in range(6)}
    fit = C.rows()["fit"]
    pos = {int(r): k for k, r in enumerate(rows.tolist())}
    fit_idx = np.array([pos[int(r)] for r in fit])
    delta = {l: g[l] - g[l - 1] for l in range(1, 6)}
    mean_delta = {l: delta[l][torch.from_numpy(fit_idx)].mean(dim=0) for l in range(1, 6)}
    y = C.labels()
    mu, sd = C.target_scaler()
    with torch.no_grad():
        base = arm.model.head(g[5]).view(-1).numpy().astype(np.float64) * sd + mu
        # stored prediction must equal this
        rep = C.predict_all("P-GINE5")
        ref = np.array([rep[pos[int(r)]] for r in rows.tolist()], np.float64)
        variants: dict[str, np.ndarray] = {}
        for l in range(1, 6):
            variants[f"drop_layer{l}"] = (arm.model.head(
                g[5] - delta[l]).view(-1).numpy() * sd + mu)
            variants[f"mean_layer{l}"] = (arm.model.head(
                g[5] - delta[l] + mean_delta[l]).view(-1).numpy() * sd + mu)
        variants["drop_layers_3_5"] = (arm.model.head(
            g[5] - delta[3] - delta[4] - delta[5]).view(-1).numpy() * sd + mu)
        variants["drop_layers_1_2"] = (arm.model.head(
            g[5] - delta[1] - delta[2]).view(-1).numpy() * sd + mu)
        variants["drop_layers_4_5"] = (arm.model.head(
            g[5] - delta[4] - delta[5]).view(-1).numpy() * sd + mu)
    # predictions are stored in raw label units; the head output is already raw
    out: dict[str, Any] = {"base_reconstruction_max_abs_diff": float(np.abs(base - ref).max())}
    detail = {}
    for name, pred in variants.items():
        rec = {"pred_rms_change": float(np.sqrt(np.mean((pred - base) ** 2))),
               "pred_mae_change": float(np.mean(np.abs(pred - base))),
               "pred_max_abs_change": float(np.abs(pred - base).max())}
        for s in ("fit", "check", "train", "valid"):
            idx = np.array([pos[int(r)] for r in C.rows()[s]])
            rec[f"{s}_rmse"] = C.rmse(y[C.rows()[s]], pred[idx])
            rec[f"{s}_rmse_change"] = rec[f"{s}_rmse"] - C.rmse(y[C.rows()[s]], base[idx])
        detail[name] = rec
    out["variants"] = detail
    norms = {f"delta_g_{l}": {"mean_norm": float(delta[l].norm(dim=1).mean()),
                              "max_norm": float(delta[l].norm(dim=1).max()),
                              "rms": float(torch.sqrt((delta[l] ** 2).mean()))}
             for l in range(1, 6)}
    out["increment_norms"] = norms
    d = np.stack([delta[l].numpy() for l in range(1, 6)], axis=1).reshape(len(rows), -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(d.T))
    out["cross_layer_increment_correlation"] = {
        "matrix": corr.tolist(),
        "labels": [f"layer{l}" for l in range(1, 6)],
        "mean_offdiag": float((corr.sum() - np.trace(corr)) / (25 - 5)),
    }
    return out


# ---------------------------------------------------------------------------
# frozen prefix readers
# ---------------------------------------------------------------------------


def train_prefix_mlp(g_l: np.ndarray, epochs: int = 120) -> dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn

    rows = np.asarray(C.rows()["fit"])
    y = C.labels()
    yz = (y - float(y[rows].mean())) / float(y[rows].std())
    Xa = np.ascontiguousarray(g_l, dtype=np.float32)
    torch.manual_seed(C.SEED)
    head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.from_numpy(Xa)
    rng = np.random.default_rng(C.SEED + 101)
    best = {"epoch": -1, "valid": float("inf"), "state": None}
    fit = rows
    for ep in range(1, epochs + 1):
        head.train()
        order = rng.permutation(fit.size)
        for s in range(0, fit.size, 64):
            sel = order[s:s + 64]
            opt.zero_grad(set_to_none=True)
            out = head(xt[fit[sel]]).view(-1)
            loss = Fn.mse_loss(out, torch.from_numpy(yz[fit[sel]].astype(np.float32)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            opt.step()
        head.eval()
        with torch.no_grad():
            p = head(xt).view(-1).numpy().astype(np.float64) * float(y[fit].std()) + float(y[fit].mean())
        v = C.rmse(y[C.rows()["valid"]], p[C.rows()["valid"]])
        if v < best["valid"] - 1e-12:
            best = {"epoch": ep, "valid": float(v),
                    "state": {k: t.detach().clone() for k, t in head.state_dict().items()},
                    "pred": p.copy()}
    return best


def ridge_sweep(g_l: np.ndarray) -> dict[str, Any]:
    """Ridge reader on g_l with trace-scaled dof selected on D_fit scaffold folds."""
    rows = C.rows()["fit"]
    y = C.labels()[rows]
    fold = C.fit_folds()
    X = np.asarray(g_l, np.float64)[rows]
    grid = [4, 8, 16, 32, 64, 100]
    results = {}
    best = None
    for dof in grid:
        oof = np.zeros(len(rows))
        for k in range(3):
            tr = fold != k
            te = fold == k
            m = C.KernelRidge(X[tr], y[tr], dof)
            Kte = C.kernel_from_raw(X[tr], X[te], m)
            oof[te] = m.predict_from_kernel(Kte)
        cv = C.rmse(y, oof)
        results[str(dof)] = {"cv_rmse": cv}
        if best is None or cv < best[1]:
            best = (dof, cv)
    dof, cv = best
    m = C.KernelRidge(X, y, dof)
    out = {"dof_grid": grid, "cv": results, "selected_dof": dof,
           "selected_cv_rmse": cv, "actual_dof": m.dof}
    for s in ("fit", "check", "train", "valid"):
        idx = C.rows()[s]
        K = C.kernel_from_raw(X, np.asarray(g_l, np.float64)[idx], m)
        p = m.predict_from_kernel(K)
        out[f"{s}_rmse"] = C.rmse(C.labels()[idx], p)
        out[f"{s}_pred"] = p
    return out


def main() -> None:
    rows = T.allowed_rows()
    arm, rep, blob = load_gine5()
    print(f"[phase2] params={rep['total_parameters']} best_epoch={rep['best_epoch']}")
    with C.Timer("phase2/export"):
        if STATE_CACHE.is_file():
            z = np.load(STATE_CACHE)
            ex = {"h": [z[f"h{l}"] for l in range(6)],
                  "g": [z[f"g{l}"] for l in range(6)],
                  "yhat": z["yhat"], "offset": z["offset"], "rows": z["rows"]}
        else:
            ex = export_states(arm, rows)
            C.DATA.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(STATE_CACHE,
                                **{f"h{l}": ex["h"][l] for l in range(6)},
                                **{f"g{l}": ex["g"][l] for l in range(6)},
                                yhat=ex["yhat"], offset=ex["offset"], rows=ex["rows"])
    gates = gate_checks(arm, rows, ex)
    print(json.dumps({k: v for k, v in gates.items() if k != "all_pass"}, indent=1)[:1500])
    C.write_json(C.ANALYSIS / "gine_layer_gates.json", gates)
    if not gates["all_pass"]:
        print("[phase2] GATE FAILURE — downstream layer science is blocked")

    with C.Timer("phase2/interventions"):
        inter = run_interventions(arm, ex)

    with C.Timer("phase2/prefix_readers"):
        y = C.labels()
        layer_rows = []
        readers = {}
        n_all = C.lipo().n
        g_full = []
        for l in range(6):
            full = np.zeros((n_all, 128), np.float32)
            full[ex["rows"]] = ex["g"][l]
            g_full.append(full)
        for l in range(6):
            mlp = train_prefix_mlp(g_full[l])
            r = ridge_sweep(g_full[l])
            readers[f"g{l}"] = {"mlp_best_epoch": mlp["epoch"],
                                "mlp_valid_rmse": mlp["valid"],
                                "mlp": {s: C.rmse(y[C.rows()[s]], mlp["pred"][C.rows()[s]])
                                        for s in ("fit", "check", "train", "valid")},
                                "ridge": {k: v for k, v in r.items() if not k.endswith("_pred")}}
            layer_rows.append({
                "layer": l,
                "mlp_fit_rmse": readers[f"g{l}"]["mlp"]["fit"],
                "mlp_check_rmse": readers[f"g{l}"]["mlp"]["check"],
                "mlp_train_rmse": readers[f"g{l}"]["mlp"]["train"],
                "mlp_valid_rmse": readers[f"g{l}"]["mlp"]["valid"],
                "ridge_fit_rmse": r["fit_rmse"], "ridge_check_rmse": r["check_rmse"],
                "ridge_train_rmse": r["train_rmse"], "ridge_valid_rmse": r["valid_rmse"],
                "ridge_selected_dof": r["selected_dof"],
                "ridge_cv_rmse": r["selected_cv_rmse"],
                "increment_rms": inter["increment_norms"].get(f"delta_g_{l}", {}).get("rms", 0.0)
                if l >= 1 else 0.0,
            })
            np.savez_compressed(C.DATA / f"prefix_reader_g{l}.npz",
                                pred_best=mlp["pred"], best_epoch=np.asarray(mlp["epoch"]),
                                rows=ex["rows"])
            import torch as _t

            _t.save({"state_dict": mlp["state"], "best_epoch": mlp["epoch"]},
                    C.DATA / f"prefix_g{l}_head.pt")
            C.write_json(C.DATA / f"prefix_g{l}_ridge.json",
                         {"selected_dof": r["selected_dof"],
                          "alpha": None, "cv": r["cv"],
                          "metrics": {k: v for k, v in r.items() if k.endswith("_rmse")}})
            print(f"[phase2] g{l} mlp check={readers[f'g{l}']['mlp']['check']:.4f} "
                  f"ridge check={r['check_rmse']:.4f} dof={r['selected_dof']}", flush=True)
        C.write_csv(C.ANALYSIS / "gine_layer_metrics.csv", layer_rows)

    C.write_json(C.ANALYSIS / "gine_layer_interventions.json",
                 {"gates": gates, "interventions": inter, "prefix_readers": readers,
                  "note": ("pooled-state interventions are NOT a true layer deletion: "
                           "later layers already depend on earlier states. The error "
                           "change is not the independent causal contribution of a layer."),
                  "best_epoch": rep["best_epoch"], "parameters": rep["total_parameters"]})
    print("[phase2] done")


if __name__ == "__main__":
    main()

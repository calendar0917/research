"""Phase A — GINE as a local-function diagnostic reference.

A.1 frozen h_v export + replay check
A.2 frozen readers A-LINEAR / A-POST / A-LOCAL
A.3 end-to-end A-GINE2-POST / A-GINE2-LOCAL (matched)

Run on GPU1 first; CPU works too (slower).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C
import spba_train as ST


def export_frozen_gine(device: str = "cpu") -> dict:
    cache = L.DATA / "gine2_h.npz"
    allowed = L.allowed_rows()
    graphs = C.gine_graphs()
    arm = ST.GineArm(2, graphs, allowed, batch_mol=256).to(device)
    blob = torch.load(L.FROZEN["P-GINE2"], map_location="cpu", weights_only=False)
    arm.model.load_state_dict(blob["state_dict"])
    arm.model.eval()
    n_atoms = int(np.sum([C.lipo().n_atoms[int(r)] for r in allowed.tolist()]))
    H = np.zeros((n_atoms, 128), np.float32)
    pred = np.zeros(allowed.size, np.float64)
    pos = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, allowed.size, 256):
            rows = allowed[s:s + 256]
            from torch_geometric.data import Batch
            b = Batch.from_data_list([graphs[int(r)] for r in rows.tolist()]).to(device)
            out = arm.wrapper.forward_layers(b)
            h = out["states"][-1].cpu().numpy()
            H[pos:pos + h.shape[0]] = h
            pos += h.shape[0]
            pred[s:s + rows.size] = out["yhat"].cpu().numpy()
    mu, sd = L.target_scaler()
    pred_raw = pred * sd + mu
    ref = C.load_predictions("P-GINE2")
    p_ref = np.asarray(ref["pred_best"], np.float64)
    diff = float(np.abs(pred_raw - p_ref).max())
    np.savez_compressed(cache, H=H, pred_std=pred, pred_raw=pred_raw,
                        row_id=allowed, best_epoch=blob.get("best_epoch", -1))
    return {"cache": L.rel(cache), "n_atoms": int(H.shape[0]),
            "replay_max_abs_diff": diff,
            "replay_equal": bool(diff < 1e-4),
            "check_rmse": C.rmse(L.labels()[C.rows()["check"]],
                                 pred_raw[T.indices_of(allowed)["check"]]),
            "reference_check_rmse": C.report_json("P-GINE2")["metrics_best"]["check"]["rmse"],
            "seconds": time.perf_counter() - t0,
            "checkpoint_sha256": L.sha256_file(L.FROZEN["P-GINE2"])}


def linear_reader(H: np.ndarray, inv: dict, tag: str = "A-LINEAR") -> dict:
    t0 = time.perf_counter()
    idx = T.indices_of(inv["allowed_rows"])
    fit = idx["fit"]
    mean_h = np.zeros((int(inv["n_mol"]), H.shape[1]), np.float64)
    for m in range(int(inv["n_mol"])):
        a0, a1 = int(inv["mol_atom_ptr"][m]), int(inv["mol_atom_ptr"][m + 1])
        mean_h[m] = H[a0:a1].mean(axis=0)
    y = L.labels()[inv["allowed_rows"]]
    fold = L.fit_folds()
    grid = [10, 30, 60, 100]
    Xf = mean_h[fit]
    best = None
    cv = {}
    for dof in grid:
        oof = np.full(fit.size, np.nan)
        for k in range(3):
            tr, te = fold != k, fold == k
            model = C.KernelRidge(Xf[tr], y[fit][tr], dof)
            # fit-only centering for the fold: KernelRidge's own mu is the fold mean
            Ke = (Xf[te] - model.mu) @ (Xf[tr] - model.mu).T
            oof[te] = model.predict_from_kernel(Ke)
        r = C.rmse(y[fit], oof)
        cv[str(dof)] = r
        if best is None or r < best[1]:
            best = (dof, r)
    dof, cvr = best
    model = C.KernelRidge(Xf, y[fit], dof)
    pred = np.zeros(int(inv["n_mol"]))
    K = (mean_h - model.mu) @ (Xf - model.mu).T
    pred = model.predict_from_kernel(K)
    out_dir = L.RUNS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", row_id=inv["allowed_rows"],
                        pred_best=pred, pred_final=pred, best_epoch=np.asarray(0))
    metrics = {s: C.point_metrics(y[idx[s]], pred[idx[s]])
               for s in ("fit", "check", "train", "valid")}
    rep = {"tag": tag, "kind": "linear_ridge", "dof_grid": grid, "selected_dof": int(dof),
           "cv_rmse": float(cvr), "cv_all": cv, "metrics_best": metrics,
           "metrics_final": metrics, "n_features": int(H.shape[1]),
           "best_epoch": 0, "seconds": time.perf_counter() - t0,
           "parameter_ledger": {"total": int(H.shape[1]) + 1},
           "total_parameters": int(H.shape[1]) + 1,
           "active_parameters": int(H.shape[1]) + 1,
           "info": {"representation": "frozen P-GINE2 h_v graph mean",
                    "equivalence": "p = b + w^T mean_v h_v = b + mean_v(w^T h_v)"},
           "evidence": {"test": "NOT READ"}}
    L.write_json(out_dir / "report.json", rep)
    return rep


def build_readers(H: np.ndarray, inv: dict, tag_post: str, tag_local: str,
                  device: str) -> tuple[dict, dict]:
    post = M.build_reader("post", H.shape[1])
    shared = M.matched_state(post)
    local = M.build_reader("local", H.shape[1], shared_init=shared)
    res = {}
    for model, tag, kind in ((post, tag_post, "post"), (local, tag_local, "local")):
        arm = T.HReaderArm(model, H, inv["atom_mol"], inv["mol_atom_ptr"], device,
                           L.READER)
        rep = T.train(arm, tag, inv["allowed_rows"], L.READER,
                      info={"kind": kind, "representation": "frozen P-GINE2 h_v",
                            "shared_init_hash": M.state_hash(model),
                            "reader_recipe": dict(L.READER)})
        res[kind] = rep
    rep0 = L.read_json(L.RUNS / tag_post / "report.json")
    rep1 = L.read_json(L.RUNS / tag_local / "report.json")
    res["init_identical"] = bool(rep0["init_state_sha256"] == rep1["init_state_sha256"])
    return res


def gine_e2e(device: str, tag_post: str, tag_local: str) -> dict:
    graphs = C.gine_graphs()
    out = {}
    models = {}
    for kind, tag in (("post", tag_post), ("local", tag_local)):
        model = M.GineScalar(kind, layers=2)
        M.init_blocks(model)
        models[kind] = model
    same = M.state_hash(models["post"]) == M.state_hash(models["local"])
    if not same:
        models["local"].load_state_dict(models["post"].state_dict())
    # encoder init must match the historical P-GINE2 encoder
    hist = L.read_json(L.SPBA / "runs" / "P-GINE2" / "report.json")["info"]["shared_init_hashes"]
    now = ST.shared_hash(models["post"].model)
    enc_match = {k: bool(now[k] == hist[k]) for k in ("atom_encoder", "bond_encoder")}
    for kind, tag in (("post", tag_post), ("local", tag_local)):
        arm = T.GineArmLscf(models[kind], graphs, device, L.RECIPE)
        rep = T.train(arm, tag, L.allowed_rows(), L.RECIPE,
                      info={"kind": "GINE2-mapped-" + kind,
                            "layers": 2,
                            "shared_init_hash": M.state_hash(models[kind]),
                            "encoder_init_matches_P-GINE2": enc_match,
                            "only_head_replaced": True,
                            "comparison_note": ("encoder initialisation is bit-identical to "
                                                "P-GINE2; the readout is new, so the pair is "
                                                "strictly matched within this round and "
                                                "non-strict against the historical P-GINE2")})
        out[kind] = rep
    out["pair_init_identical"] = same
    out["encoder_init_match"] = enc_match
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stage", default="all",
                    choices=("frozen", "readers", "e2e", "all"))
    a = ap.parse_args()
    inv = S.load_inventory()
    out = {}
    t0 = time.perf_counter()
    if a.stage in ("frozen", "all"):
        out["export"] = export_frozen_gine(a.device)
        print("[phaseA] replay", out["export"]["replay_max_abs_diff"], flush=True)
    if a.stage in ("readers", "all"):
        z = np.load(L.DATA / "gine2_h.npz")
        H = np.asarray(z["H"], np.float32)
        out["A-LINEAR"] = linear_reader(H, inv)
        out["readers"] = build_readers(H, inv, "A-POST", "A-LOCAL", a.device)
    if a.stage in ("e2e", "all"):
        out["e2e"] = gine_e2e(a.device, "A-GINE2-POST", "A-GINE2-LOCAL")
    out["seconds"] = time.perf_counter() - t0
    L.write_json(L.ANALYSIS / "phaseA.json", out)
    print("[phaseA] done", flush=True)


if __name__ == "__main__":
    main()

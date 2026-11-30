"""Phase B — local scalar functions without message passing (frozen P-R2).

B.1 frozen h_v export + replay check, B-POST / B-LOCAL readers
B.2 B-R2-POST / B-R2-LOCAL end-to-end pair (h_v path only)
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T
import spba_common as C
import spba_train as ST
import spba_r2 as R2


def setup(device: str):
    bundle = ST.build_graph_bundle()
    structs = ST.build_r2_structs(bundle)
    return bundle, structs


def frozen_r2(bundle, structs, device: str) -> dict:
    import gwic_model as GM

    cache = L.DATA / "r2_h.npz"
    cfg = L.read_json(L.GWIC / "configs" / "gwic.json")
    model, info = GM.build_model(bundle["atom_dims"], bundle["bond_dims"], L.SEED,
                                 bundle["norm"], use_words=False, config=cfg)
    model.__class__ = R2.R2Variant
    blob = torch.load(L.FROZEN["P-R2"], map_location="cpu", weights_only=False)
    model.load_state_dict(blob["state_dict"])
    model.to(device).eval()
    allowed = L.allowed_rows()
    n_atoms = int(sum(C.lipo().n_atoms[int(r)] for r in allowed.tolist()))
    H = np.zeros((n_atoms, 96), np.float32)
    pred = np.zeros(allowed.size, np.float64)
    pos = 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for s in range(0, allowed.size, 128):
            rows = allowed[s:s + 128]
            b = R2._collate(rows, structs, bundle["raw"], device)
            aux = model.forward_variant(b, return_aux=True)
            h = aux["h"].cpu().numpy()
            H[pos:pos + h.shape[0]] = h
            pos += h.shape[0]
            pred[s:s + rows.size] = aux["yhat_std"].cpu().numpy()
    mu, sd = L.target_scaler()
    pred_raw = pred * sd + mu
    ref = C.load_predictions("P-R2")
    diff = float(np.abs(pred_raw - np.asarray(ref["pred_best"], np.float64)).max())
    np.savez_compressed(cache, H=H, pred_std=pred, pred_raw=pred_raw,
                        row_id=allowed, best_epoch=blob.get("best_epoch", -1))
    idx = T.indices_of(allowed)
    return {"cache": L.rel(cache), "n_atoms": int(H.shape[0]),
            "replay_max_abs_diff": diff, "replay_equal": bool(diff < 1e-6),
            "check_rmse": C.rmse(L.labels()[C.rows()["check"]], pred_raw[idx["check"]]),
            "reference_check_rmse": C.report_json("P-R2")["metrics_best"]["check"]["rmse"],
            "seconds": time.perf_counter() - t0,
            "checkpoint_sha256": L.sha256_file(L.FROZEN["P-R2"])}


def readers(H: np.ndarray, inv: dict, device: str) -> dict:
    post = M.build_reader("post", H.shape[1])
    shared = M.matched_state(post)
    local = M.build_reader("local", H.shape[1], shared_init=shared)
    res = {}
    for model, tag, kind in ((post, "B-POST", "post"), (local, "B-LOCAL", "local")):
        arm = T.HReaderArm(model, H, inv["atom_mol"], inv["mol_atom_ptr"], device,
                           L.READER)
        rep = T.train(arm, tag, inv["allowed_rows"], L.READER,
                      info={"kind": kind, "representation": "frozen P-R2 h_v",
                            "shared_init_hash": M.state_hash(model),
                            "reader_recipe": dict(L.READER)})
        res[kind] = rep
    res["init_identical"] = bool(
        L.read_json(L.RUNS / "B-POST" / "report.json")["init_state_sha256"]
        == L.read_json(L.RUNS / "B-LOCAL" / "report.json")["init_state_sha256"])
    return res


def r2_e2e(bundle, structs, device: str) -> dict:
    out = {}
    models = {}
    for kind in ("post", "local"):
        model = M.R2Scalar(bundle, kind)
        M.init_blocks(model)
        models[kind] = model
    same = M.state_hash(models["post"]) == M.state_hash(models["local"])
    if not same:
        models["local"].load_state_dict(models["post"].state_dict())
    for kind, tag in (("post", "B-R2-POST"), ("local", "B-R2-LOCAL")):
        arm = T.R2ArmLscf(models[kind], bundle, structs, device, L.RECIPE)
        rep = T.train(arm, tag, L.allowed_rows(), L.RECIPE,
                      info={"kind": "R2-" + kind,
                            "shared_init_hash": M.state_hash(models[kind]),
                            "h_v_path_only": True,
                            "removed_inputs": ["h_sum/h_std bypass",
                                               "raw atom/bond global bypass",
                                               "graph scalar bypass"],
                            "zeroed_unseen_categories": models[kind].zeroed,
                            "comparison_note": ("both arms remove the historical bypass "
                                                "inputs, so the difference to P-R2 is not "
                                                "attributable to the scalar readout alone")})
        out[kind] = rep
    out["pair_init_identical"] = same
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--stage", default="all", choices=("frozen", "readers", "e2e", "all"))
    a = ap.parse_args()
    inv = S.load_inventory()
    bundle, structs = setup(a.device)
    out = {}
    t0 = time.perf_counter()
    if a.stage in ("frozen", "all"):
        out["export"] = frozen_r2(bundle, structs, a.device)
        print("[phaseB] replay", out["export"]["replay_max_abs_diff"], flush=True)
    if a.stage in ("readers", "all"):
        z = np.load(L.DATA / "r2_h.npz")
        out["readers"] = readers(np.asarray(z["H"], np.float32), inv, a.device)
    if a.stage in ("e2e", "all"):
        out["e2e"] = r2_e2e(bundle, structs, a.device)
    out["seconds"] = time.perf_counter() - t0
    L.write_json(L.ANALYSIS / "phaseB.json", out)
    print("[phaseB] done", flush=True)


if __name__ == "__main__":
    main()

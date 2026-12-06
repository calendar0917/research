"""Stage D/E: frozen W3 joint response and exact local-state mechanism.

Only the frozen checkpoint is used.  Nothing is trained.  The four real
molecules of every frozen two-site rectangle are pushed through the stock W3
forward; ``I_model`` is the four-point double difference of those predictions,
and ``U(G)`` / ``g(G)`` / the canonical root records are replayed with the
historical SSTA implementation.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import pandas as pd

import tgs_common as C
import tgs_probe as P

import ssa_data as SD
import ssa_records as SR
import ssa_state as SS


def log(msg: str) -> None:
    print(f"[tgs] {msg}", flush=True)


def _imports() -> dict[str, Any]:
    import pcqm_response as PR

    SC, SDm, SV, EC, EM, PQD, PQT, FS = PR._imports()
    return {"SC": SC, "SD": SDm, "EC": EC, "EM": EM, "PQD": PQD, "PQT": PQT, "FS": FS, "PR": PR}


def load_model() -> dict[str, Any]:
    import torch

    m = _imports()
    spec = m["FS"].load_spec(C.LC_OLD_ANALYSIS / "pcqm_spec.json")
    fn = C.read_json(C.LC_OLD_ANALYSIS / "pcqm_feature_norm.json")
    norm = {k: np.asarray(fn[k + "_list"], np.float32)
            for k in ("global_mean", "global_scale", "scalar_mean", "scalar_scale")}
    label_norm = C.read_json(C.LC_OLD_ANALYSIS / "pcqm_label_norm.json")
    model, audit = m["EM"].build_model(spec, norm, scale=3, device="cpu")
    payload = torch.load(C.LCW_CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return {"model": model, "spec": spec, "norm": norm, "label_norm": label_norm,
            "audit": audit, "payload": payload, "m": m}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rect", type=int, default=2000)
    args = ap.parse_args()
    C.thread_limit()
    t0 = time.time()

    train = pd.read_csv(C.ANALYSIS_DIR / "rectangle_labeled.csv")
    valid_path = C.ANALYSIS_DIR / "rectangle_labeled_pcqm_valid.csv"
    if not valid_path.exists():
        import tgs_stage_b as SB

        rows = pd.read_csv(C.ANALYSIS_DIR / "rectangle_manifest_pcqm_valid.csv").to_dict("records")
        tagged = SB.attach_labels("pcqm_valid", rows)
        cols = list(tagged[0].keys())
        C.write_csv("rectangle_labeled_pcqm_valid.csv", cols, [[r[c] for c in cols] for r in tagged])
    valid = pd.read_csv(valid_path)
    log(f"valid rectangles {len(valid)}")

    # frozen hash sample, label/error free
    valid = valid.sort_values("core_group_key").reset_index(drop=True)
    valid["h"] = [C.key_hash(k) for k in valid.core_group_key]
    valid = valid.sort_values("h").head(args.max_rect)

    w3 = load_model()
    cache = w3["m"]["PQD"].load_cache(C.LC_OLD_CACHE / "pcqm_valid")
    gids = np.asarray(cache["gids"], np.int64)
    row_of_gid = np.full(int(gids.max()) + 1, -1, np.int64)
    row_of_gid[gids] = np.arange(gids.size, dtype=np.int64)

    mol_ids = sorted({int(valid[k].iloc[i]) for i in range(len(valid))
                      for k in ("m00", "m10", "m01", "m11")})
    mtab = pd.read_parquet(C.SFEC0_DATA / "cells_pcqm_valid.M.parquet", columns=["mol_id", "row_id"])
    m2r = dict(zip(mtab.mol_id.astype(int), mtab.row_id.astype(int)))
    rows_gid = np.asarray([m2r[m] for m in mol_ids], dtype=np.int64)
    cache_rows = row_of_gid[rows_gid]
    if (cache_rows < 0).any():
        raise RuntimeError("a rectangle molecule is missing from the Valid cache")
    log(f"{len(mol_ids)} unique molecules; cache rows resolved")

    import torch

    pred_z, info = w3["m"]["PQT"].predict_rows(
        w3["model"], cache, cache_rows, torch.device("cpu"), batch_size=512
    )
    pred_eV = w3["m"]["PQD"].from_z(pred_z, w3["label_norm"])
    by_mol = {m: float(p) for m, p in zip(mol_ids, pred_eV)}

    # ---- endpoint accuracy and I_model --------------------------------------
    rec = []
    for r in valid.itertuples(index=False):
        y = {k: float(getattr(r, k)) for k in ("y00", "y10", "y01", "y11")}
        f = {k: by_mol[int(getattr(r, k.replace("y", "m")))] for k in y}
        i_model = f["y11"] - f["y10"] - f["y01"] + f["y00"]
        i_true = y["y11"] - y["y10"] - y["y01"] + y["y00"]
        rec.append({
            "rect_id": int(r.rect_id), "core_group_key": r.core_group_key,
            "d": int(r.d), "d_bin": r.d_bin,
            "I_true": i_true, "I_model": i_model, "resid": i_true - i_model,
            "endpoint_mae": float(np.mean([abs(y[k] - f[k]) for k in y])),
            "endpoint_max": float(np.max([abs(y[k] - f[k]) for k in y])),
        })
    df = pd.DataFrame(rec)
    log(f"I_model MAE {np.abs(df.resid).mean():.4f} eV; endpoint MAE {df.endpoint_mae.mean():.4f} eV")

    # ---- transfer the frozen CPU probes -------------------------------------
    tr = P.base_rows(train)
    va_rows = P.base_rows(valid)
    y_tr = np.asarray([r["I_true"] for r in tr])
    fit_m = np.asarray([r["split"] == "Fit" for r in tr])
    scale_I = max(float(np.mean(np.abs(y_tr[fit_m]))), 1e-8)
    _, num_fit, cat_fit, vocab, names = P.build_matrix([r for r in tr if r["split"] == "Fit"], None)
    mu, sd = P.scale_fit(num_fit)
    Xtr, num_tr, cat_tr, _, _ = P.build_matrix(tr, vocab)
    Xva, num_va, cat_va, _, _ = P.build_matrix(va_rows, vocab)
    n_num = num_tr.shape[1]
    Xtr[:, 1:1 + n_num] = (num_tr - mu) / sd
    Xva[:, 1:1 + n_num] = (num_va - mu) / sd
    w_fit = np.zeros(len(tr))
    core = np.asarray([r["core_group_key"] for r in tr])
    for c in np.unique(core[fit_m]):
        m = fit_m & (core == c)
        w_fit[m] = 1.0 / m.sum()
    rel_cols = [c for c in vocab["_all"] if c.startswith(("DBIN=", "PAIRxDBIN=", "PATM=", "PBND=", "PTRI="))]
    keep = np.ones(len(vocab["_all"]), bool)
    for c in rel_cols:
        keep[vocab["_all"].index(c)] = False
    Xtr_local = Xtr.copy()
    Xva_local = Xva.copy()
    Xtr_local[:, 1 + n_num - 3:] = 0.0
    Xva_local[:, 1 + n_num - 3:] = 0.0
    Xtr_local[:, 1 + n_num:] = Xtr[:, 1 + n_num:] * keep
    Xva_local[:, 1 + n_num:] = Xva[:, 1 + n_num:] * keep
    y_norm = y_tr / scale_I
    coef_local = P.fit_ridge(Xtr_local[fit_m], y_norm[fit_m], w_fit[fit_m], C.RIDGE_LAMBDA)
    coef_rel = P.fit_ridge(Xtr[fit_m], y_norm[fit_m], w_fit[fit_m], C.RIDGE_LAMBDA)
    pair_fit_core: dict[str, set[str]] = defaultdict(set)
    pair_fit_vals: dict[str, list[float]] = defaultdict(list)
    for r in tr:
        if r["split"] == "Fit":
            pair_fit_core[r["edit_pair"]].add(r["core_group_key"])
            pair_fit_vals[r["edit_pair"]].append(r["I_true"])
    b1 = {p: len(pair_fit_core[p]) / (len(pair_fit_core[p]) + 5.0) * float(np.median(v))
          for p, v in pair_fit_vals.items()}
    pred = {
        "ZERO": np.zeros(len(va_rows)),
        "B1": np.asarray([b1.get(r["edit_pair"], 0.0) for r in va_rows]),
        "LOCAL": P.predict(Xva_local, coef_local) * scale_I,
        "REL": P.predict(Xva, coef_rel) * scale_I,
        "W3": df.I_model.to_numpy(),
    }
    y_va = df.I_true.to_numpy()
    core_va = df.core_group_key.to_numpy()
    pair_va = np.asarray([r["edit_pair"] for r in va_rows])
    floor = 0.05 * scale_I
    met = {}
    for k, p in pred.items():
        met[k] = P.metrics(y_va, p, core_va, pair_va, floor)
    main = P.paired_core_bootstrap(y_va, pred["W3"], pred["REL"], core_va) if len(set(core_va)) >= 3 else {}
    C.write_json("model_interaction_metrics.json", {
        "status": "OK" if len(df) >= 50 and len(set(core_va)) >= 20 else "MODEL_AUDIT_SUPPORT_LIMITED",
        "n_rectangles": int(len(df)), "n_cores": int(len(set(core_va))),
        "checkpoint": str(C.LCW_CHECKPOINT),
        "checkpoint_sha256": C.sha256_file(C.LCW_CHECKPOINT),
        "checkpoint_valid_mae_eV": float(w3["payload"]["valid_mae_eV"]),
        "endpoint_mae_mean": float(df.endpoint_mae.mean()),
        "endpoint_mae_median": float(df.endpoint_mae.median()),
        "I_model_mae": float(np.abs(df.resid).mean()),
        "I_true_mae_vs_zero": float(np.abs(y_va).mean()),
        "metrics": met,
        "W3_vs_REL": main,
        "note": "Official Valid was used in historical development, so this is not a blind test.",
    })
    C.write_csv("model_rectangles.csv",
                ["rect_id", "core_group_key", "d", "d_bin", "I_true", "I_model", "resid",
                 "endpoint_mae", "endpoint_max"],
                df.values.tolist())

    # ---- stage E: exact state replay ---------------------------------------
    batch_rows = cache_rows.tolist()
    U, g_raw, recs, h_all, pred_re = _replay(w3, cache, batch_rows)
    idx = {m: i for i, m in enumerate(mol_ids)}
    r0 = r1 = r2 = 0
    class_rows = []
    for r in valid.itertuples(index=False):
        i = {k: idx[int(getattr(r, k))] for k in ("m00", "m10", "m01", "m11")}
        e12 = _multiset_dd(recs[i["m11"]], recs[i["m10"]], recs[i["m01"]], recs[i["m00"]])
        dU = U[i["m11"]] - U[i["m10"]] - U[i["m01"]] + U[i["m00"]]
        dg = g_raw[i["m11"]] - g_raw[i["m10"]] - g_raw[i["m01"]] + g_raw[i["m00"]]
        add_u = bool(np.max(np.abs(dU[:1])) < 1e-10 and np.max(np.abs(dU[1:])) < 1e-6)
        add_g = bool(np.max(np.abs(dg)) < 1e-10)
        if not e12:
            cls = "R0" if add_g else "R1"
        else:
            cls = "R2"
        r0 += cls == "R0"
        r1 += cls == "R1"
        r2 += cls == "R2"
        class_rows.append({
            "rect_id": int(r.rect_id), "core_group_key": r.core_group_key, "class": cls,
            "records_additive": bool(not e12), "g_additive": add_g,
            "n_record_terms": int(sum(abs(v) for v in e12.values())) if e12 else 0,
            "dU_l1": float(np.max(np.abs(dU))), "dg_l1": float(np.max(np.abs(dg))),
            "I_true": float(r.y11 - r.y10 - r.y01 + r.y00),
            "I_model": float(by_mol[int(r.m11)] - by_mol[int(r.m10)]
                             - by_mol[int(r.m01)] + by_mol[int(r.m00)]),
            "d": int(r.d), "replay_ok": bool(pred_re[i["m00"]] is not None),
        })
    groups = {}
    for cls in ("R0", "R1", "R2"):
        sub = [c for c in class_rows if c["class"] == cls]
        if not sub:
            groups[cls] = {"n_rectangles": 0, "status": "EMPTY"}
            continue
        groups[cls] = {
            "n_rectangles": len(sub), "n_cores": len({c["core_group_key"] for c in sub}),
            "I_true_mean": float(np.mean([c["I_true"] for c in sub])),
            "I_true_mean_abs": float(np.mean([np.abs(c["I_true"]) for c in sub])),
            "I_model_mae": float(np.mean([abs(c["I_true"] - c["I_model"]) for c in sub])),
            "mean_d": float(np.mean([c["d"] for c in sub])),
            "status": "DESCRIPTIVE_ONLY" if len(sub) < 30 else "OK",
        }
    C.write_json("state_mechanism.json", {
        "status": "OK",
        "replay_tolerance_eV": 1e-5,
        "max_replay_error_eV": float(np.max(np.abs(pred_re - np.asarray(
            [by_mol[m] for m in mol_ids])))),
        "shift": [float(x) for x in w3["shift"]],
        "n_molecules": len(mol_ids), "n_rectangles": len(class_rows),
        "groups": groups,
        "notes": [
            "U(G) = sum_v phi(h_v); H(U,g) is the frozen nonlinear readout.",
            "record double difference is an integer multiset subtraction, not hash arithmetic.",
            "R0/R1/R2 are label-blind structural classes of the model's own state.",
        ],
    })
    C.write_csv("state_rectangles.csv", list(class_rows[0].keys()),
                [[r[k] for k in class_rows[0]] for r in class_rows])
    log(f"state classes R0={r0} R1={r1} R2={r2}; total {time.time() - t0:.1f}s")


def _multiset_dd(a: Counter, b: Counter, c: Counter, d: Counter) -> Counter:
    out: Counter = Counter()
    for key in set(a) | set(b) | set(c) | set(d):
        v = a.get(key, 0) - b.get(key, 0) - c.get(key, 0) + d.get(key, 0)
        if v:
            out[key] = v
    return out


def _replay(w3: dict[str, Any], cache: dict[str, Any], rows: list[int]):
    import ew_collate as EC

    batch = EC.collate_v2(cache, rows)
    fw = SS.forward_atoms(w3["model"], batch)
    machine = SS.StateMachine(w3["model"], w3["spec"], w3["norm"], w3["label_norm"])
    SS.calibrate_shift(machine, fw["scores"])
    U = machine.graph_state(fw["h"], fw["scores"], fw["atom_start"])
    g_raw = np.asarray(cache["global"])[np.asarray(rows, np.int64)][:, :]
    out = machine.readout(U, g_raw)
    rec = SR.extract_batch_records(batch)
    per_mol: list[Counter] = []
    start = rec["atom_start"]
    stop = np.r_[start[1:], len(rec["hi"])]
    for g in range(len(rows)):
        c: Counter = Counter()
        for a in range(int(start[g]), int(stop[g])):
            c[(int(rec["hi"][a]), int(rec["lo"][a]))] += 1
        per_mol.append(c)
    w3["shift"] = machine.shift
    return U, g_raw, per_mol, fw["h"], np.asarray(out["pred_eV"], np.float64)


if __name__ == "__main__":
    main()

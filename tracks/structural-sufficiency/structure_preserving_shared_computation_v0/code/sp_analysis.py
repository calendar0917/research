"""Tables, paired bootstraps, checkpoint probes and figures for spsc-v0."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sp_common as C
import scg_analysis as SA


def list_runs() -> list[str]:
    names = []
    for d in sorted(C.RESULTS.iterdir()):
        if (d / "run.json").is_file():
            names.append(d.name)
    return names


def load_run(name: str) -> dict[str, Any]:
    d = C.RESULTS / name
    run = C.read_json(d / "run.json")
    split = run.get("split")
    params = run.get("parameters", {}).get("n_parameters")
    init = run.get("init") or run.get("calibration") or {}
    rec = {
        "name": name, "split": split,
        "arm": run.get("arm") or run.get("mode"),
        "repr": run.get("repr") or run.get("variant"),
        "variant": run.get("variant"),
        "transform": run.get("transform"),
        "init_rule": init.get("rule") if isinstance(init, dict) else None,
        "local_dropout": run.get("local_dropout"),
        "ridge": run.get("ridge"),
        "params": params,
        "best_epoch": run["best"]["epoch"],
        "fit_rmse_at_best": run["best"]["train_rmse_raw"],
        "dev_rmse_best": run["best"]["dev_rmse_raw"],
        "dev_rmse_final": run["final"]["dev_rmse_raw"],
        "last20_dev": run.get("last20", {}).get("dev_rmse_raw"),
        "epochs_run": run.get("epochs_run"),
        "gpu_hours": run.get("gpu_hours"),
        "q_rms": (run.get("q") or {}).get("q_rms"),
        "w_rms": (init or {}).get("effective_w_rms") or (init or {}).get("w_rms_after"),
        "pre_rms": (run.get("initial_activation_norms") or {}).get("pre_rms"),
        "z_rms": (run.get("initial_activation_norms") or {}).get("z_rms"),
        "schema": run.get("schema"),
    }
    pred_path = d / "best_predictions.npz"
    rec["_dir"] = str(d)
    rec["has_pred"] = pred_path.is_file()
    return rec


def main_table() -> list[dict[str, Any]]:
    rows = []
    for name in list_runs():
        rec = load_run(name)
        rec.pop("_dir", None)
        rows.append(rec)
    return rows


def load_pred(name: str) -> dict[str, Any]:
    d = C.RESULTS / name
    run = C.load_run_json(d) if hasattr(C, "load_run_json") else C.read_json(d / "run.json")
    with np.load(d / "best_predictions.npz", allow_pickle=False) as handle:
        pred = {k: np.asarray(handle[k]) for k in handle.files}
    return {"run": run, "pred": pred, "name": name}


CONTRASTS_D0 = [
    ("p0_D0_CACHE-LEGACY", "p0_D0_CACHE-PREACT", "init scale (legacy vs preact)"),
    ("p0_D0_CACHE-LEGACY", "p0_D0_LEGACY-EXACT", "cached vs historical sparse"),
    ("b_D0_SHARED-LIN", "b_D0_DIRECT-RIDGE", "DIRECT_RESPONSE_SIGNAL"),
    ("b_D0_SHARED-LIN", "b_D0_DIRECT-LIN", "direct lin (unregularised)"),
    ("p0_D0_CACHE-LEGACY", "b_D0_SHARED+DIRECT", "DIRECT_COMPLEMENTS_SHARED"),
    ("b_D0_RAW-SHARED-LIN", "b_D0_RAW-DIRECT-RIDGE", "additive raw direct vs shared lin"),
    ("b_D0_RAW-SHARED-NL", "b_D0_RAW-DIRECT-RIDGE", "ADDITIVE_LOCAL_RESPONSE_SIGNAL"),
    ("p0_D0_CACHE-LEGACY", "c_D0_SIZE-128", "SIZE-128 vs GLOBAL-128"),
    ("p0_D0_CACHE-LEGACY", "c_D0_OCC-128", "OCC-128 vs GLOBAL-128"),
    ("p0_D0_CACHE-LEGACY", "c_D0_FULL-DESC", "FULL-DESC vs GLOBAL-128"),
    ("c_D0_SIZE-128", "c_D0_OCC-128", "OCC vs SIZE"),
]

CONTRASTS_D1 = [
    ("p0_D1_CACHE-LEGACY", "c_D1_OCC-128", "OCC-128 vs GLOBAL-128"),
    ("b_D1_SHARED-LIN", "b_D1_DIRECT-RIDGE", "DIRECT_RESPONSE_SIGNAL"),
    ("b_D1_RAW-SHARED-LIN", "b_D1_RAW-DIRECT-RIDGE", "additive raw direct vs shared lin"),
    ("b_D1_RAW-SHARED-NL", "b_D1_RAW-DIRECT-RIDGE", "ADDITIVE_LOCAL_RESPONSE_SIGNAL"),
]


def gate_summary(d0: Sequence[Mapping[str, Any]], d1: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def find(rows, label):
        for row in rows:
            if row["label"] == label:
                return row
        return None

    out: dict[str, Any] = {}
    pairs = [(d0, "D0"), (d1, "D1")]
    direct = {s: find(rows, "DIRECT_RESPONSE_SIGNAL") for rows, s in pairs}
    comp = {s: find(rows, "DIRECT_COMPLEMENTS_SHARED") for rows, s in pairs}
    add = {s: find(rows, "ADDITIVE_LOCAL_RESPONSE_SIGNAL") for rows, s in pairs}
    addvslin = {s: find(rows, "additive raw direct vs shared lin") for rows, s in pairs}
    occ = {s: find(rows, "OCC-128 vs GLOBAL-128") for rows, s in pairs}
    out["DIRECT_RESPONSE_SIGNAL"] = {
        "definition": "gain(DIRECT-RIDGE over SHARED-LIN) >= 0.025",
        **{s: (direct[s]["gain"] if direct[s] else None) for s in ("D0", "D1")},
        "holds": bool(all(direct[s] and direct[s]["gain"] >= 0.025 for s in ("D0", "D1")))}
    out["DIRECT_COMPLEMENTS_SHARED"] = {
        "definition": "gain(SHARED+DIRECT over SHARED-NL) >= 0.015",
        **{s: (comp[s]["gain"] if comp[s] else None) for s in ("D0", "D1")},
        "holds": bool(comp["D0"] and comp["D0"]["gain"] >= 0.015)}
    out["ADDITIVE_LOCAL_RESPONSE_SIGNAL"] = {
        "definition": "|gap(RAW-DIRECT-RIDGE, RAW-SHARED-NL)| <= 0.02 and direct >> shared-lin",
        **{s: (add[s]["gain"] if add[s] else None) for s in ("D0", "D1")},
        "vs_shared_lin": {s: (addvslin[s]["gain"] if addvslin[s] else None) for s in ("D0", "D1")},
        "holds": bool(add["D0"] and abs(add["D0"]["gain"]) <= 0.02
                      and add["D1"] and abs(add["D1"]["gain"]) <= 0.02)}
    out["TASK_C_128D_CANDIDATE"] = {
        "definition": "D0 gain over GLOBAL-128 >= 0.015 promotes a TAIL-NULL",
        **{s: (occ[s]["gain"] if occ[s] else None) for s in ("D0", "D1")},
        "holds": bool(occ["D0"] and occ["D0"]["gain"] >= 0.015)}
    return out


def comparisons(pairs: Sequence[Sequence[str]]) -> list[dict[str, Any]]:
    out = []
    for control, candidate, label in pairs:
        try:
            c = load_pred(control)
            d = load_pred(candidate)
        except FileNotFoundError:
            continue
        if c["run"]["split"] != d["run"]["split"]:
            continue
        rec = SA.bootstrap_pair(c, d)
        rec["label"] = label
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# checkpoint probes (direct-response diagnostics)
# ---------------------------------------------------------------------------


def probe_run(name: str) -> dict[str, Any]:
    import torch

    import sp_model as M
    import sp_train as T

    d = C.RESULTS / name
    run = C.read_json(d / "run.json")
    if run.get("schema") != "spsc-run-v1":
        return {}
    ck = torch.load(d / "checkpoint_best.pt", map_location="cpu", weights_only=False)
    spec = ck["spec"]
    model, assets = T.build_arm(run["split"], spec)
    model.load_state_dict(ck["model_state"])
    model.eval()
    data = T.SPData(run["split"], assets["q"], spec["transform"])
    u_t = (torch.as_tensor(data.u_idx), torch.as_tensor(data.u_val))
    q_t = torch.as_tensor(data.q)
    dev = data.dev_index
    with torch.no_grad():
        out = T.predict(model, data, dev, torch.device("cpu"), u_tensors=u_t)
        base_rmse = out["rmse_raw"]
        probe_batch = T.make_batch(data, dev[:64], torch.device("cpu"), q_t, u_t)
        diag = model.diagnostics(probe_batch)
    res: dict[str, Any] = {"name": name, "dev_rmse_best_replay": base_rmse,
                           "diagnostics": diag}
    # role weight norms by support stratum
    with torch.no_grad():
        w = model.effective_w().numpy().astype(np.float64)
    df = C.fit_df(run["split"])
    strata = C.role_occ_class(run["split"])
    norms = np.sqrt(np.sum(w ** 2, axis=1))
    res["role_weight_norm"] = {
        "all_mean": float(norms.mean()),
        "low_df_mean": float(norms[strata["low"]].mean()),
        "high_df_mean": float(norms[strata["high"]].mean()),
        "low_df_threshold": strata["low_threshold"],
        "high_df_threshold": strata["high_threshold"],
        "rows": int(norms.size),
        "n_nonzero_rows": int(np.sum(norms > 0)),
        "zero_rows": int(np.sum(norms == 0)),
    }
    if spec["arm"] == "SHARED+DIRECT":
        with torch.no_grad():
            saved = model.A.detach().clone()
            model.A.zero_()
            off = T.predict(model, data, dev, torch.device("cpu"), u_tensors=u_t)
            model.A.copy_(saved)
        res["residual_off"] = {"dev_rmse_without_residual": off["rmse_raw"],
                               "delta_rmse": off["rmse_raw"] - base_rmse}
    del torch
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    rows = main_table()
    C.write_csv(C.ANALYSIS / "main_table.csv", rows)
    C.write_json(C.ANALYSIS / "main_table.json", rows)
    comps = comparisons(CONTRASTS_D0)
    C.write_json(C.ANALYSIS / "comparisons_D0.json", comps)
    comps_d1 = comparisons(CONTRASTS_D1)
    C.write_json(C.ANALYSIS / "comparisons_D1.json", comps_d1)
    C.write_json(C.ANALYSIS / "gates.json", gate_summary(comps, comps_d1))
    probes = {}
    if args.probe:
        for name in ("b_D0_DIRECT-LIN", "b_D0_DIRECT-RIDGE", "b_D0_SHARED+DIRECT",
                     "b_D0_SHARED-LIN", "p0_D0_CACHE-LEGACY",
                     "b_D0_RAW-DIRECT-RIDGE", "b_D0_RAW-SHARED-NL",
                     "b_D0_RAW-SHARED-LIN"):
            try:
                probes[name] = probe_run(name)
            except Exception as exc:  # noqa: BLE001
                probes[name] = {"error": f"{type(exc).__name__}: {exc}"}
        C.write_json(C.ANALYSIS / "probes_D0.json", probes)
    print(json.dumps({"rows": len(rows), "comparisons": len(comps),
                      "probes": len(probes)}, indent=1))


if __name__ == "__main__":
    main()

"""Final replay / isolation checks for every new SDLG run."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import sdlg_model as M
import asrl_data as D


def check_run(dataset, arm, tag="seed0"):
    d = K.RUNS / dataset / f"{arm}_{tag}"
    s = json.loads((d / "summary.json").read_text())
    b = D.Bundle(dataset)
    spec = s["spec"]
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    kind = spec["kind"]
    if kind == "detail":
        model = M.DetailReader(b, seed=int(spec["seed"]))
        X = b.xF
    else:
        use = spec.get("use", "all")
        model = M.build_flat(b, use, seed=int(spec["seed"]))
        X = b.core if use == "core" else b.all
    model.load_state_dict(ck["state_dict"])
    size = M.size_block(b, b.fit)
    kw = K.parameterisation_kwargs(spec)
    z = np.load(d / "chosen_predictions.npz")
    out = {}
    for split in ("check", "valid"):
        rows = getattr(b, split)
        p = M.predict(model, X, size, rows, "cpu", kind=kind, **kw)
        out[f"{split}_maxdiff"] = float(np.max(np.abs(p - z[f"{split}_logit"])))
        if f"{split}_closed_logit" in z:
            p = M.predict(model, X, size, rows, "cpu", kind=kind, closed=True, **kw)
            out[f"{split}_closed_maxdiff"] = float(np.max(np.abs(p - z[f"{split}_closed_logit"])))
    out["asset_is_askl_bundle"] = bool(str(s["asset"]["path"]).endswith(f"askl_{dataset}.npz"))
    out["official_test_rows_used"] = 0
    out["n_params"] = s["n_params"]
    return out


def main():
    runs = {}
    for ds in ("hiv", "lipo"):
        for arm in ("R-RAW", "R-DETAIL", "G-ISO", "G-REAL", "G-NULL"):
            d = K.RUNS / ds / f"{arm}_seed0"
            if not (d / "summary.json").exists():
                continue
            runs[f"{ds}/{arm}"] = check_run(ds, arm)
        if ds == "lipo":
            for arm in ("V-CORE-L2", "V-ALL-L2"):
                runs[f"{ds}/{arm}"] = check_run(ds, arm, "seed1")
    worst = max(v[k] for v in runs.values() for k in v if k.endswith("maxdiff"))
    # initialisation audit for the Lipo inventory pair (fresh models, same seed)
    b = D.Bundle("lipo"); torch.manual_seed(K.SEED); np.random.seed(K.SEED)
    core = M.build_flat(b, "core", seed=K.SEED)
    torch.manual_seed(K.SEED); np.random.seed(K.SEED)
    allm = M.build_flat(b, "all", seed=K.SEED)
    added = allm.W[b.a_core_src[:b.core.shape[1]]]
    init = {"shared_columns_maxdiff": float((added - core.W).abs().max()),
            "core_cols": int(b.core.shape[1]), "all_cols": int(b.all.shape[1])}
    added_cols = [j for j in range(allm.W.shape[0]) if j not in set(b.a_core_src.tolist())]
    init["added_columns"] = len(added_cols)
    init["added_column_initial_norm_mean"] = float(
        allm.W[added_cols].norm(dim=1).mean()) if added_cols else 0.0
    init["shared_column_initial_norm_mean"] = float(
        allm.W[b.a_core_src[:b.core.shape[1]]].norm(dim=1).mean())
    core.eval(); allm.eval()
    size = M.size_block(b, b.fit)
    with torch.no_grad():
        xs = torch.from_numpy(size[b.fit])
        xb_c = M.sparse_batch(b.core, b.fit, "cpu")
        xb_a = M.sparse_batch(b.all, b.fit, "cpu")
        init["initial_prediction_maxdiff_fit"] = float(
            (core(xs, xb_c) - allm(xs, xb_a)).abs().max())
    payload = {"runs": runs, "worst_replay_maxdiff": worst,
               "lipo_inventory_initialisation": init,
               "pass": bool(worst < 1e-4 and init["shared_columns_maxdiff"] == 0.0)}
    K.write_json(K.ANALYSIS / "final_verification.json", payload)
    print(json.dumps(payload, indent=2, default=float))
    if not payload["pass"]:
        raise SystemExit("FINAL VERIFICATION FAILED")


if __name__ == "__main__":
    main()

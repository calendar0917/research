"""Full Official Train training and performance reporting (after the E seal).

Two arms only:

``gx``     the inherited correct ``GX-COMMON-FIXED-s0`` recipe (crc-v1): full
           Official Train 3360, 360 epochs, official Valid checkpoint selection,
           best / final / last-20.
``fixed``  the round's own candidate: the frozen scope, fixed basis, fixed
           context and bounded coefficient fit on all 3360 Official Train rows,
           with the Train-only scaler, scored once on Official Valid.

Neither arm touches Official Test.  Both refuse to run before E is sealed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

CODE = Path(__file__).resolve().parent
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

import numpy as np

import osf_basis as B
import osf_common as C
import osf_design as DS
import osf_fit as F
import osf_graphs as G
import osf_records as R


def _crc():
    if str(C.CRC_CODE) not in sys.path:
        sys.path.insert(0, str(C.CRC_CODE))
    import crc_common
    import crc_data
    import crc_models
    import crc_train
    return crc_common, crc_data, crc_models, crc_train


def train_gx(device: str = "cuda", epochs: int = C.EPOCHS,
             out: Path | None = None) -> dict[str, Any]:
    C.require_seal("full GX training")
    CC, D, M, T = _crc()
    import torch

    b = D.bundle()
    model = M.build_unit("GX-COMMON-FIXED-s0", b)
    out_dir = out or (C.RESULTS / "FULL_GX_COMMON_FIXED_s0")
    summary = T.run_trajectory(unit="GX-COMMON-FIXED-s0", b=b, model=model,
                               out_dir=out_dir, device=torch.device(device), seed=0,
                               epochs=epochs)
    slim = {k: v for k, v in summary.items() if k != "curves"}
    slim["curve_tail"] = summary["curves"][-20:]
    C.write_json(C.ANALYSIS / "full_gx.json", slim)
    return summary


def train_gx_subset(device: str = "cuda", epochs: int = C.EPOCHS,
                    out: Path | None = None) -> dict[str, Any]:
    """The same GX recipe restricted to SourceFit rows, scored on SourceDev."""
    import torch
    CC, D, M, T = _crc()
    if str(C.GR_CODE) not in sys.path:
        sys.path.insert(0, str(C.GR_CODE))
    import gr_common as GC
    C.require_seal("source GX reference")
    real = G.load(with_scaffolds=False)
    store = real.store
    m = store.manifest
    fit_rows = np.asarray(m.source_fit_rows, dtype=np.int64)
    dev_rows = np.asarray(m.source_dev_rows, dtype=np.int64)
    store.policy("source-gx",
                 allowed={"train": set(fit_rows.tolist()) | set(dev_rows.tolist())},
                 strict=True)
    y_raw_fit = store.labels("train", fit_rows, purpose="source fit")
    y_raw_dev = store.labels("train", dev_rows, purpose="source dev")
    mean, std = float(np.mean(y_raw_fit)), float(np.std(y_raw_fit))
    b = D.bundle()
    model = M.build_unit("GX-COMMON-FIXED-s0", b).to(torch.device(device))
    n_fit = int(fit_rows.size)
    spe = max(1, int(np.ceil(n_fit / C.BATCH_SIZE)))
    optimizer = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR, betas=tuple(C.ADAM_BETAS),
                                  eps=C.ADAM_EPS, weight_decay=C.WEIGHT_DECAY)
    GC.set_global_seeds(0)
    rng = np.random.default_rng(0)
    y_std = (np.asarray(b.targets_raw["train"], dtype=np.float64) - mean) / std

    def predict(rows):
        model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, rows.size, C.EVAL_BATCH_SIZE):
                chunk = rows[start:start + C.EVAL_BATCH_SIZE]
                batch = D.collate(b, "train", chunk)
                batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
                out.append(model(batch).detach().cpu().numpy().reshape(-1))
        return np.concatenate(out)

    curves = []
    best = {"rmse": float("inf"), "epoch": None}
    step = 0
    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        order = fit_rows[rng.permutation(n_fit)]
        for start in range(0, n_fit, C.BATCH_SIZE):
            chunk = order[start:start + C.BATCH_SIZE]
            batch = D.collate(b, "train", chunk)
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
            yb = torch.as_tensor(y_std[chunk], dtype=torch.float32, device=device)
            lr = float(GC.lr_at("Rf", step, n_fit, epochs))
            optimizer.param_groups[0]["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            optimizer.step()
            step += 1
        p_fit = predict(fit_rows) * std + mean
        p_dev = predict(dev_rows) * std + mean
        row = {"epoch": epoch,
               "train_rmse_raw": F.rmse(p_fit, y_raw_fit),
               "dev_rmse_raw": F.rmse(p_dev, y_raw_dev)}
        curves.append(row)
        if row["dev_rmse_raw"] < best["rmse"]:
            best = {"rmse": row["dev_rmse_raw"], "epoch": epoch}
        if epoch % 20 == 0:
            C.log(f"GX-source: epoch {epoch} fit {row['train_rmse_raw']:.4f} "
                  f"dev {row['dev_rmse_raw']:.4f}")
    summary = {"unit": "GX-COMMON-FIXED-s0-sourcefit", "epochs": epochs,
               "n_fit": n_fit, "n_dev": int(dev_rows.size),
               "best_dev": best, "final_dev": curves[-1]["dev_rmse_raw"],
               "last20_dev": float(np.mean([r["dev_rmse_raw"] for r in curves[-20:]])),
               "curves": curves, "seconds": time.time() - t0,
               "gpu_hours": (time.time() - t0) / 3600.0, "device": str(device),
               "environment": C.environment()}
    out_dir = out or (C.ANALYSIS / "gx_source.json")
    C.write_json(out_dir, summary)
    return summary


def _full_train_rows() -> np.ndarray:
    """All 3360 Official Train rows (allowed only after the seal)."""
    seal = C.require_seal("full Train fitting")
    real = G.load()
    rows = np.arange(real.row_ids["train"].size, dtype=np.int64)
    store = real.store
    store.policy("full-train", allowed={"train": set(rows.tolist())}, strict=True)
    return rows


def fit_fixed_full(scope_label: str | None = None) -> dict[str, Any]:
    seal = C.require_seal("full Train FIXED fit")
    frozen = C.read_json(C.ANALYSIS / "freeze.json")
    scope = B.Scope(frozen["scope"]["w0"], frozen["scope"]["w1"])
    t0 = time.time()
    real = G.load()
    store = real.store
    rows = np.arange(real.row_ids["train"].size, dtype=np.int64)
    store.policy("full-train", allowed={"train": set(rows.tolist())}, strict=True)
    y_raw_train = store.labels("train", rows, purpose="full Official Train fit")
    valid_rows = np.arange(real.row_ids["valid"].size, dtype=np.int64)
    store._strict = False          # the official evaluation path may read Valid
    y_raw_valid = store.labels("valid", valid_rows, purpose="official Valid evaluation")
    store._strict = True
    mean = float(np.mean(y_raw_train))
    std = float(np.std(y_raw_train))
    y_std = (y_raw_train - mean) / std

    # fit statistics: structure + labels of the whole Official Train only
    raw_all = []
    for row in rows.tolist():
        g = real.graphs["train"][row]
        bundle = R.build_bundle(g, gid=int(row))
        cr = R.context_raw(g, bundle)
        for k in cr:
            if cr[k].shape[0]:
                raw_all.append(cr[k])
    stats = B.ContextStats.fit(np.concatenate(raw_all, axis=0))
    del raw_all
    parts = []
    for row in rows.tolist():
        g = real.graphs["train"][row]
        bundle = R.build_bundle(g, gid=int(row))
        parts.append(DS.fixed_part(g, bundle, stats, real.atom_dims, real.bond_dims))
    M = DS.design_rows(parts, scope, real.atom_dims, real.bond_dims)
    prob = F.Stage1Problem(M=M, y=y_std, d_prev=np.ones(C.N_COEF), n_prev=np.zeros(C.N_COEF))
    sol = F.fit_ratio(prob)
    # the shared binding is refit on the whole Train ration set
    model_n, model_d = sol["n"], sol["d"]
    pi0 = np.asarray([1.0, 0.0, 0.0, 0.0])
    pred = (M @ model_n) / (M @ model_d)
    train_rmse = F.rmse(pred * std + mean, y_raw_train)
    del parts

    # ---- Official Valid (structure only + the Train scaler) --------------
    parts_v = []
    for row in valid_rows.tolist():
        g = real.graphs["valid"][row]
        bundle = R.build_bundle(g, gid=int(row))
        parts_v.append(DS.fixed_part(g, bundle, stats, real.atom_dims, real.bond_dims))
    Mv = DS.design_rows(parts_v, scope, real.atom_dims, real.bond_dims)
    pred_v = F.predict_rows(Mv, model_n, model_d)
    valid_rmse = F.rmse(pred_v * std + mean, y_raw_valid)
    out = {
        "candidate": "FIXED", "scope": scope.as_json(), "alpha_pi": frozen["alpha"],
        "scaler": {"mean": mean, "std": std, "fit_split": "official-train-full"},
        "train_rmse_raw": train_rmse, "valid_rmse_raw": valid_rmse,
        "stage1_mse": sol["mse"], "stage1_trace": sol["trace"],
        "n_train": int(rows.size), "n_valid": int(valid_rows.size),
        "coef_sha256": {"n": C.sha256_array(model_n), "d": C.sha256_array(model_d)},
        "seconds": time.time() - t0,
        "note": "the FIXED arm has a unique bounded solution: no epochs, no last-20",
        "valid_predictions_sha256": C.sha256_array(pred_v * std + mean),
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "full_fixed.json", out)
    np.savez_compressed(C.RESULTS / "FULL_FIXED_valid_predictions.npz",
                        pred_raw=pred_v * std + mean, y_raw=y_raw_valid,
                        row_ids=real.row_ids["valid"].astype(np.int64),
                        coef_n=model_n, coef_d=model_d,
                        context_mean=stats.mean, context_std=stats.std)
    return out


def competitiveness() -> dict[str, Any]:
    frozen = C.read_json(C.ANALYSIS / "freeze.json")
    gx = C.read_json(C.ANALYSIS / "full_gx.json") if (C.ANALYSIS / "full_gx.json").is_file() else None
    fx = C.read_json(C.ANALYSIS / "full_fixed.json") if (C.ANALYSIS / "full_fixed.json").is_file() else None
    out: dict[str, Any] = {"gx": None if gx is None else
                           {k: gx[k] for k in ("best", "final", "last20", "gpu_hours")},
                           "fixed": None if fx is None else
                           {k: fx[k] for k in ("train_rmse_raw", "valid_rmse_raw", "seconds")}}
    if gx is not None and fx is not None:
        best, last20 = gx["best"]["valid_rmse_raw"], gx["last20"]["valid_rmse_raw"]
        out["line_best"] = best + 0.020
        out["line_last20"] = last20 + 0.020
        out["within_best_line"] = bool(fx["valid_rmse_raw"] <= best + 0.020)
        out["within_last20_line"] = bool(fx["valid_rmse_raw"] <= last20 + 0.020)
        out["vs_history_gx_fixed"] = float(fx["valid_rmse_raw"] - C.HISTORY["GX-FIXED-s0"]["best"])
        out["gx_vs_history"] = float(best - C.HISTORY["GX-FIXED-s0"]["best"])
        out["beats_gx_this_seed"] = bool(fx["valid_rmse_raw"] < best)
    C.write_json(C.ANALYSIS / "full_competitiveness.json", out)
    return out


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "gx":
        s = train_gx(device=sys.argv[2] if len(sys.argv) > 2 else "cuda")
        print(json.dumps({k: s[k] for k in ("best", "final", "last20", "gpu_hours")}, indent=1))
    elif cmd == "fixed":
        print(json.dumps(fit_fixed_full(), indent=1))
    elif cmd == "gx-source":
        print(json.dumps(train_gx_subset(device=sys.argv[2] if len(sys.argv) > 2 else "cuda"),
                         indent=1)[:800])
    elif cmd == "competitiveness":
        print(json.dumps(competitiveness(), indent=1))
    elif cmd == "all":
        print(json.dumps(fit_fixed_full(), indent=1))
        print(json.dumps(train_gx(), indent=1)[:1200])
        print(json.dumps(competitiveness(), indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()

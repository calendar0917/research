"""OPEN / CLOSED evaluation of a trained B-route model (protocol 8.6).

OPEN  : every FULL occurrence is scored at the highest resolution the fit scope
        actually supports (FULL parameter, else its MID parent, else COARSE).
CLOSED: every FULL occurrence unseen in D_fit is removed from the B-route
        contribution (its C/M mass too); the size/base block is untouched.

No retraining and no evaluation-label-driven identity: the unseen identities are
whatever the real canonical projection produces.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M


def evaluate(dataset: str, arms=("B-RAW", "B-DETAIL", "B-RESOLUTION")) -> dict:
    b = D.Bundle(dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    size = M.size_block(b, b.fit)
    out: dict = {"dataset": dataset, "midspec": b.midspec, "arms": {}}
    for arm in arms:
        ck_path = K.RUNS / dataset / f"{arm}_seed0" / "model.pt"
        if not ck_path.is_file():
            out["arms"][arm] = {"skipped": "missing checkpoint"}
            continue
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        torch.manual_seed(int(ck["spec"].get("seed", K.SEED)))
        model = M.DetailReader(b, seed=int(ck["spec"].get("seed", K.SEED)))
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        raw = ck["spec"].get("parameterisation", "detail") == "raw"
        preds = {}
        for tag, rows in (("fit", b.fit), ("check", b.check), ("valid", b.valid)):
            for mode, kw in (("open", {}), ("closed", {"closed": True})):
                preds[f"{tag}_{mode}"] = M.predict(model, b.xF, size, rows, device,
                                                   kind="detail", raw=raw, **kw)
        if b.name == "lipo":  # back to raw logD units
            preds = {k: v * float(ck["y_sd"]) + float(ck["y_mu"]) for k, v in preds.items()}
        rec = {"raw": raw, "best_epoch": ck.get("best_epoch"), "metrics": {}}
        for tag, rows in (("check", b.check), ("valid", b.valid)):
            for mode in ("open", "closed"):
                rec["metrics"][f"{tag}_{mode}"] = M._metrics(
                    b.name, b.y[rows], preds[f"{tag}_{mode}"])
        rec["open_closed"] = {}
        for tag, rows in (("check", b.check), ("valid", b.valid)):
            p_open, p_closed = preds[f"{tag}_open"], preds[f"{tag}_closed"]
            if b.name == "lipo":
                rec["open_closed"][tag] = {
                    "rmse_open": K.rmse(b.y[rows], p_open),
                    "rmse_closed": K.rmse(b.y[rows], p_closed),
                    "delta_rmse_open_minus_closed": float(K.rmse(b.y[rows], p_open)
                                                          - K.rmse(b.y[rows], p_closed)),
                    "n_changed_rows": int(np.sum(np.abs(p_open - p_closed) > 1e-9)),
                }
            else:
                m_open = K.auc_ap(b.y[rows], K.sigmoid(p_open))
                m_closed = K.auc_ap(b.y[rows], K.sigmoid(p_closed))
                rec["open_closed"][tag] = {
                    "auc_open": m_open["roc_auc"], "auc_closed": m_closed["roc_auc"],
                    "ap_open": m_open["ap"], "ap_closed": m_closed["ap"],
                    "delta_auc_open_minus_closed": float(m_open["roc_auc"] - m_closed["roc_auc"]),
                    "delta_ap_open_minus_closed": float(m_open["ap"] - m_closed["ap"]),
                    "n_changed_rows": int(np.sum(np.abs(p_open - p_closed) > 1e-9)),
                }
        outdir = K.RUNS / dataset / f"{arm}_seed0"
        np.savez_compressed(outdir / "open_closed.npz", **preds)
        out["arms"][arm] = rec
        print(f"[open/closed] {dataset} {arm}: " +
              json.dumps({k: {kk: round(float(vv), 4) for kk, vv in v.items()
                              if isinstance(vv, float)} for k, v in rec["open_closed"].items()}),
              flush=True)
    K.write_json(K.ANALYSIS / f"unseen_structure_transfer_{dataset}.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    args = ap.parse_args()
    evaluate(args.dataset)


if __name__ == "__main__":
    main()

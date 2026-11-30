"""Phase D — conditional K=4 local response (launched only if triggered)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import lscf_common as L
import lscf_model as M
import lscf_structure as S
import lscf_train as T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--kind", default="local", choices=("local", "post"))
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    tag = a.tag or ("K4-LOCAL" if a.kind == "local" else "K4-EARLY")
    inv = S.load_inventory()
    model = M.CompositionK4(a.kind, (1, 2, 3, 4))
    M.init_blocks(model)
    arm = T.CompositionArm(model, inv, a.device, tag)
    rep = T.train(arm, tag, inv["allowed_rows"], L.RECIPE,
                  info={"kind": "K4-" + a.kind, "K": 4,
                        "inventory": "same as C1",
                        "no_graph_bypass": True,
                        "shared_init_hash": M.state_hash(model),
                        "parameter_ledger": arm.ledger})
    L.write_json(L.ANALYSIS / f"phaseD_{tag}.json",
                 {k: rep[k] for k in ("tag", "best_epoch", "seconds", "gpu_hours",
                                      "metrics_best", "metrics_final",
                                      "parameter_ledger", "init_state_sha256")})
    print(json.dumps({"check": rep["metrics_best"]["check"]["rmse"],
                      "valid": rep["metrics_best"]["valid"]["rmse"],
                      "best_epoch": rep["best_epoch"]}, indent=1), flush=True)


if __name__ == "__main__":
    main()

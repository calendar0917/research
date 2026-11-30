"""Phase C — real basic-structure composition functions (GPU0 priority)."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

import lscf_common as L
import lscf_gates as G
import lscf_model as M
import lscf_structure as S
import lscf_train as T

ARMS = (
    ("C1-MOTIF-LOCAL", "local", (1, 2, 3, 4),
     "primitives + frozen FULL size-3/4 real occurrences; composition then graph mean"),
    ("C2-MOTIF-EARLY", "post", (1, 2, 3, 4),
     "same inventory/encoder/function; graph mean of z_v before the local nonlinearity"),
    ("C3-PRIMITIVE-LOCAL", "local", (1, 2),
     "only real size-1/size-2 objects; size-3/4 blocks fixed at zero"),
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arms", default="all")
    ap.add_argument("--epochs", type=int, default=None)
    a = ap.parse_args()
    inv = S.load_inventory()
    t0 = time.perf_counter()
    gates = G.run_all_gates(inv, verbose=False)
    if not gates["all_passed"]:
        raise SystemExit("engineering gates failed; refusing to train")
    want = [x.strip() for x in a.arms.split(",")] if a.arms != "all" else None
    out = {"engineering_gates": gates, "arms": {}}
    models = {}
    for tag, kind, orders, desc in ARMS:
        if want is not None and tag not in want:
            continue
        model = M.build_composition_model(kind, orders)
        models[tag] = model
        arm = T.CompositionArm(model, inv, a.device, tag)
        rep = T.train(arm, tag, inv["allowed_rows"], L.RECIPE, epochs=a.epochs,
                      info={"kind": kind, "orders": list(orders), "description": desc,
                            "inventory": "real primitives + frozen FULL size-3/4 occurrences",
                            "no_message_passing": True, "no_gine_or_r2_state": True,
                            "shared_init_hash": M.state_hash(model),
                            "active_orders": list(orders),
                            "inactive_orders": [k for k in (1, 2, 3, 4) if k not in orders]})
        out["arms"][tag] = {k: rep[k] for k in ("tag", "best_epoch", "seconds", "gpu_hours",
                                                "metrics_best", "metrics_final",
                                                "active_parameters", "parameter_ledger",
                                                "init_state_sha256", "recipe")}
    init_hashes = {k: M.state_hash(v) for k, v in models.items()}
    out["shared_init"] = {"hashes": init_hashes,
                          "identical": bool(len(set(init_hashes.values())) == 1)}
    out["seconds"] = time.perf_counter() - t0
    L.write_json(L.ANALYSIS / "phaseC.json", out)
    print(json.dumps({k: {"check": v["metrics_best"]["check"]["rmse"],
                          "valid": v["metrics_best"]["valid"]["rmse"],
                          "best_epoch": v["best_epoch"]}
                      for k, v in out["arms"].items()}, indent=1), flush=True)


if __name__ == "__main__":
    main()

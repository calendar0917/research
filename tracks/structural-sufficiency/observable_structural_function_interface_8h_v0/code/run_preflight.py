"""Throughput preflight: two epochs per path, never used for model selection."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import osfi_common as C
import osfi_graph as G
import osfi_train as T
from run_arm import CACHE_NAMES, index_arrays


def main() -> None:
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="mollipo:FULL,zinc:FULL")
    ap.add_argument("--epochs", type=int, default=2)
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {"device": str(device), "env": C.env_info(), "git": C.git_sha(), "runs": {}}
    for spec_ in args.arms.split(","):
        dataset, arm = spec_.split(":")
        t0 = time.time()
        data = torch.load(C.CACHE / f"{CACHE_NAMES[dataset]}.pt", map_location="cpu",
                          weights_only=False)
        spec = G.spec_from_dict(data["spec"])
        fit, ev = index_arrays(dataset, data)
        m = T.run_arm(dataset, arm, data["samples"], fit, ev, spec,
                      C.RESULTS / "preflight" / dataset / arm, device,
                      epochs=args.epochs, log=lambda s: print(s, flush=True))
        per = m["seconds"] / max(1, args.epochs)
        out["runs"][f"{dataset}:{arm}"] = {
            "seconds_for_epochs": m["seconds"], "epochs": args.epochs,
            "seconds_per_epoch": per,
            "projected_horizon_seconds": per * T.RECIPES[dataset]["epochs"],
            "projected_horizon_minutes": per * T.RECIPES[dataset]["epochs"] / 60,
            "n_parameters": m["n_parameters"],
            "peak_memory_mb": float(torch.cuda.max_memory_allocated() / 2 ** 20)
            if device.type == "cuda" else None,
            "steps_per_epoch": m["steps_per_epoch"],
        }
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        print(json.dumps(out["runs"][f"{dataset}:{arm}"], indent=1))
    C.write_json(C.ANALYSIS / "timing_preflight.json", out)


if __name__ == "__main__":
    main()

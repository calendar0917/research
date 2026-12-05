"""Formal arm runner for branch A (and, if ever promoted, branch C).

The runner refuses to start an arm that is not in the frozen queue, and refuses
a branch C arm unless ``protocol_freeze.json`` records the observable-function
interface as feasible and the carrier gate was passed.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import osfi_common as C
import osfi_graph as G
import osfi_train as T

BRANCH_A = {
    "mollipo": ["FULL", "CUT-DENSE-BIND", "CUT-DENSE-MEAN"],
    "zinc": ["FULL", "CUT-DENSE-BIND", "CUT-DENSE-MEAN"],
}
BRANCH_C = ["CUT-FREE-BIND", "CUT-ANCHOR-BIND"]


CACHE_NAMES = {"mollipo": "lipo", "zinc": "zinc"}


def load_cache(name: str) -> dict:
    import torch

    return torch.load(C.CACHE / f"{CACHE_NAMES[name]}.pt", map_location="cpu", weights_only=False)


def index_arrays(dataset: str, data: dict) -> tuple[np.ndarray, np.ndarray]:
    if dataset == "mollipo":
        fit = np.asarray(data["fit_rows"], dtype=np.int64)
        dev = np.asarray(data["dev_rows"], dtype=np.int64)
        return fit, dev
    if dataset == "zinc":
        split = np.asarray([s["split"] for s in data["samples"]])
        return np.flatnonzero(split == "train"), np.flatnonzero(split == "valid")
    raise ValueError(dataset)


def reference_channels(data: dict, k_ref: int) -> tuple[list[int], dict[int, int]]:
    """Branch C reference selection: Fit molecule document frequency of S types."""
    fit, _ = index_arrays("mollipo", data) if "fit_rows" in data else index_arrays("zinc", data)
    counts: dict[int, int] = {}
    for j in fit.tolist():
        s = data["samples"][j]
        if s.get("S") is None:
            continue
        sid = int(s["S_id"]) if "S_id" in s else int(s.get("sid", -1))
        counts[sid] = counts.get(sid, 0) + 1
    # sample-level S ids are derived from the frozen cut keys in this runner
    order = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    refs = [int(k) for k, _ in order[: k_ref + 1]]
    channel = {int(k): 0 for k in refs}
    for i, k in enumerate(refs[1:], start=1):
        channel[int(k)] = i
    return refs, channel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mollipo", "zinc"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tag", default="branchA")
    args = ap.parse_args()
    import torch

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = load_cache(args.dataset)
    spec = G.spec_from_dict(data["spec"])
    fit, ev = index_arrays(args.dataset, data)
    arm = args.arm
    kw: dict = {"d": 96}
    if arm in BRANCH_C:
        freeze = C.read_json(C.ANALYSIS / "protocol_freeze.json")
        if freeze.get("selected_space") is None:
            raise SystemExit("branch C is not eligible: the observable-function screen did not pass")
        refs, channel = reference_channels(data, int(freeze["k_ref"]))
        kw.update(k_ref=int(freeze["k_ref"]),
                  space="quadratic" if freeze["selected_space"] == "quadratic" else "linear",
                  ref_ids=refs, ref_channel=channel)
    elif arm not in BRANCH_A[args.dataset]:
        raise SystemExit(f"arm {arm} is not part of branch A for {args.dataset}")

    out_dir = C.RESULTS / args.tag / args.dataset / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.log"

    def log(msg: str) -> None:
        print(msg, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    log(f"start {args.dataset}/{arm} device={device} fit={len(fit)} eval={len(ev)}")
    t0 = time.time()
    metrics = T.run_arm(args.dataset, arm, data["samples"], fit, ev, spec, out_dir, device,
                        epochs=args.epochs, log=log, **kw)
    metrics["seconds_wall"] = time.time() - t0
    metrics["git"] = {"sha": C.git_sha(), "dirty": C.git_dirty()}
    metrics["env"] = C.env_info()
    metrics["data_cache_sha256"] = C.sha256_file(C.CACHE / f"{CACHE_NAMES[args.dataset]}.pt")
    C.write_json(out_dir / "metrics.json", metrics)
    log(f"done {args.dataset}/{arm} best={metrics['best']['score']:.5f} "
        f"final={metrics['final']} seconds={metrics['seconds']}")


if __name__ == "__main__":
    main()

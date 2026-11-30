"""Phase C training: POINT vs POINT+PAIR-REAL vs POINT+PAIR-NULL (protocol 10.5-10.6).

POINT is the Phase A arm chosen as the reference (identical spec, identical seed,
identical batch order); the two pair arms differ only in the pair pool.  Pairs
enter the training loss only: inference is one forward pass of one model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M
from run_arm import ARM_SPEC

BASE_ARM = {"hiv": "A-CORE", "lipo": "A-CORE"}
PAIRS_PER_STEP = {"hiv": 128, "lipo": 32}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", required=True, choices=["POINT", "PAIR-REAL", "PAIR-NULL"])
    ap.add_argument("--seed", type=int, default=K.SEED)
    ap.add_argument("--base-arm", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    base = args.base_arm or BASE_ARM[args.dataset]
    spec = dict(ARM_SPEC[base])
    spec["arm"] = f"{args.arm}({base})"
    spec["seed"] = args.seed
    spec["phase"] = "C"
    if args.arm != "POINT":
        z = np.load(K.DATA / f"pairs_{args.dataset}.npz", allow_pickle=False)
        tag = "real" if args.arm == "PAIR-REAL" else "null"
        pair = {"i": np.asarray(z[f"{tag}_i"], np.int64),
                "j": np.asarray(z[f"{tag}_j"], np.int64),
                "dy": np.asarray(z[f"{tag}_dy"], np.float64),
                "kind": tag, "n_per_step": PAIRS_PER_STEP[args.dataset]}
        spec["pair"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in pair.items()}
    b = D.Bundle(args.dataset)
    tag = f"seed{args.seed}"
    out = Path(args.out) if args.out else (K.RUNS / args.dataset / f"{args.arm}_{tag}")
    summary = M.train_arm(b, spec, out_dir=out, verbose=True)
    summary["git"] = K.git_state()
    summary["environment"] = K.environment()
    summary["asset"] = {"path": b.raw["path"], "sha256": b.raw["sha256"],
                        "midspec": b.midspec}
    K.write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("arm", "best_epoch", "best_check_score",
                                              "n_params", "seconds")}, indent=1))


if __name__ == "__main__":
    main()

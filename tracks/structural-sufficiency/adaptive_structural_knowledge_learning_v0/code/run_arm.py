"""Train one ASKL-v0 arm on one dataset (remote GPU entry point).

Usage (from the repo root)::

    uv run python -m tracks.structural-sufficiency...  # not needed; plain path
    python tracks/structural-sufficiency/adaptive_structural_knowledge_learning_v0/code/run_arm.py \
        --dataset hiv --arm A-CORE --seed 0

Every arm is one independent single model.  Nothing is ensembled.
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

ARM_SPEC = {
    # Phase A: exact-count flat readers
    "A-CORE": {"kind": "flat", "use": "core"},
    "A-ALL": {"kind": "flat", "use": "all"},
    "A-CORE-DROP": {"kind": "flat", "use": "core", "struct_dropout": 0.25},
    "A-ALL-DROP": {"kind": "flat", "use": "all", "struct_dropout": 0.25},
    "A-CORE-L2": {"kind": "flat", "use": "core", "l2_struct": 0.003},
    "A-ALL-L2": {"kind": "flat", "use": "all", "l2_struct": 0.003},
    # Phase B: multi-resolution
    "B-RAW": {"kind": "detail", "parameterisation": "raw"},
    "B-DETAIL": {"kind": "detail", "parameterisation": "detail"},
    "B-RESOLUTION": {"kind": "detail", "parameterisation": "detail", "resolution": True},
    "B-ERASE": {"kind": "detail", "parameterisation": "detail", "resolution": True,
                "erase": True},
    "B-MID-ONLY": {"kind": "detail", "parameterisation": "detail", "mid_only": True},
    "B-DETAIL-HIDDEN": {"kind": "detail", "parameterisation": "detail", "hidden": True},
    "B-RESOLUTION-HIDDEN": {"kind": "detail", "parameterisation": "detail",
                            "resolution": True, "hidden": True},
    "SELECT-TASK": {"kind": "detail", "parameterisation": "detail", "resolution": True,
                    "selection": "task"},
    "SELECT-FREQ": {"kind": "detail", "parameterisation": "detail", "resolution": True,
                    "selection": "freq"},
    "SELECT-RANDOM": {"kind": "detail", "parameterisation": "detail", "resolution": True,
                      "selection": "random"},
}


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=K.SEED)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--hidden-identities", default="", help="npz with a 'ids' array")
    ap.add_argument("--selection", default="", help="npz with a 'ids' array (fine budget)")
    ap.add_argument("--pairs", default="", help="npz with pair index arrays")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


def build_spec(args) -> tuple[dict, dict | None, dict | None]:
    base = dict(ARM_SPEC[args.arm])
    spec = dict(base)
    spec["arm"] = args.arm
    spec["seed"] = args.seed
    if args.epochs:
        spec["epochs"] = args.epochs
    hidden = None
    if args.hidden_identities or spec.pop("hidden", False):
        path = args.hidden_identities
        if not path:
            raise SystemExit("--hidden-identities is required for a HIDDEN arm")
        hidden = np.asarray(np.load(path)["ids"], np.int64)
        spec["hidden_identities"] = path
    sel = None
    if spec.pop("selection", None):
        if not args.selection:
            raise SystemExit("--selection is required for a SELECT arm")
        sel = np.asarray(np.load(args.selection)["ids"], np.int64)
        spec["selection"] = args.selection
    spec.pop("mid_only", None)
    return spec, hidden, sel


def main(argv=None) -> None:
    args = parse_args(argv)
    spec, hidden, _sel = build_spec(args)
    b = D.Bundle(args.dataset, hidden_f=hidden)
    if spec.get("parameterisation") == "detail" and hidden is not None:
        # hidden identities keep their coarse content only (protocol 9.3)
        b.hidden_note = "F identity hidden; C/M occurrence mass retained"
    tag = args.tag or f"seed{args.seed}"
    out = Path(args.out) if args.out else (K.RUNS / args.dataset / f"{args.arm}_{tag}")
    summary = M.train_arm(b, spec, out_dir=out, verbose=True)
    summary["git"] = K.git_state()
    summary["environment"] = K.environment()
    summary["asset"] = {"path": b.raw["path"], "sha256": b.raw["sha256"],
                        "midspec": b.midspec}
    if hidden is not None:
        summary["hidden_identities"] = {"path": args.hidden_identities,
                                        "n": int(hidden.size),
                                        "sha256": K.array_sha256(hidden)}
    K.write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("arm", "dataset", "seed", "best_epoch",
                                              "best_check_score", "n_params", "seconds",
                                              "mask_audit", "penalty_over_task")},
                     indent=1, default=float))
    print(f"[done] {K.rel(out)}")


if __name__ == "__main__":
    main()

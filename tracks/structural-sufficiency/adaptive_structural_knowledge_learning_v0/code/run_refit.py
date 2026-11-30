"""Final full-Train refit of a frozen champion (protocol 12.2).

The architecture, projection rules, loss, recipe and checkpoint epoch are frozen
from the internal (D_check) development phase.  Only the *supervision scope*
changes to the complete Official Train; all fit-only statistics (supports,
registry, conditional proportions, target scaler) are rebuilt on that scope.

Official Valid is recorded for every epoch.  It cannot change the checkpoint:
the reported predictions come from the pre-frozen epoch.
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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", required=True)
    ap.add_argument("--baseline", default="")
    ap.add_argument("--epoch", type=int, required=True)
    ap.add_argument("--seed", type=int, default=K.SEED)
    args = ap.parse_args(argv)

    if not (K.DATA / f"askl_{args.dataset}_refit.npz").exists():
        build = D.build_hiv if args.dataset == "hiv" else D.build_lipo
        build(refit=True)
    b = D.Bundle(args.dataset, refit=True)
    plan = [("champion", args.arm)] + ([("baseline", args.baseline)] if args.baseline else [])
    out_all = {"dataset": args.dataset, "frozen_epoch": args.epoch, "runs": {},
               "refit_scope": {"n_train_rows": int(b.fit.size),
                               "n_valid_rows": int(b.valid.size),
                               "n_fit_visible_full": int(b.nF_param),
                               "n_mid_types": int(b.nM_param),
                               "n_coarse_types": int(b.nC_param)},
               "asset": {"path": b.raw["path"], "sha256": b.raw["sha256"]}}
    for role, arm in plan:
        spec = dict(ARM_SPEC[arm])
        spec["arm"] = f"REFIT-{arm}"
        spec["seed"] = args.seed
        spec["frozen_epoch"] = args.epoch
        spec["save_epochs"] = [args.epoch]
        spec["phase"] = "refit"
        out = K.RUNS / args.dataset / f"REFIT-{arm}_seed{args.seed}"
        summary = M.train_arm(b, spec, out_dir=out, verbose=True)
        summary["git"] = K.git_state()
        summary["environment"] = K.environment()
        summary["asset"] = out_all["asset"]
        summary["refit_scope"] = out_all["refit_scope"]
        summary["frozen_epoch"] = args.epoch
        summary["role"] = role
        K.write_json(out / "summary.json", summary)
        out_all["runs"][role] = {"arm": arm, "dir": K.rel(out),
                                 "best_epoch_ignored": summary["best_epoch"],
                                 "n_params": summary["n_params"],
                                 "seconds": summary["seconds"],
                                 "final": summary["final"]}
        print(f"[refit] {args.dataset} {role} {arm} at epoch {args.epoch} -> {K.rel(out)}")
    K.write_json(K.ANALYSIS / f"refit_{args.dataset}.json", out_all)


if __name__ == "__main__":
    main()

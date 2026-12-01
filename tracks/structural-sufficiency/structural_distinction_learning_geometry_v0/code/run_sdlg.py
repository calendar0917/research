"""One SDLG-v0 arm through the formal training entry (remote GPU entry point)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import sdlg_model as M
import asrl_data as D
import sdlg_families as F

ARMS = {
    # Phase R: corrected RAW / DETAIL matched pair (ASKL B inventory)
    "R-RAW": {"kind": "detail", "parameterisation": "raw", "select": "closed"},
    "R-DETAIL": {"kind": "detail", "parameterisation": "detail", "select": "closed"},
    # Phase V: ASKL A-inventory L2 replication
    "V-CORE-L2": {"kind": "flat", "use": "core", "l2_struct": 0.003},
    "V-ALL-L2": {"kind": "flat", "use": "all", "l2_struct": 0.003},
    # Phase G: trace-matched group prior
    "G-ISO": {"kind": "flat", "l2_struct": 0.003},
    "G-REAL": {"kind": "flat", "l2_struct": 0.003, "group": "real"},
    "G-NULL": {"kind": "flat", "l2_struct": 0.003, "group": "null"},
}
USE = {"hiv": "core", "lipo": "all"}


def build_spec(args, b) -> tuple[dict, np.ndarray | None]:
    spec = dict(ARMS[args.arm])
    spec["arm"] = args.arm
    spec["seed"] = args.seed
    spec["phase"] = args.phase
    if spec["kind"] == "flat":
        spec.setdefault("use", USE[args.dataset])
    fam = None
    group = spec.pop("group", None)
    if group:
        z = np.load(K.ANALYSIS / f"group_assignments_{args.dataset}.npz")
        fam_full = np.asarray(z[f"fam_{group}"], np.int64)
        ids = np.asarray(z["ids"], np.int64)
        z.close()
        n_cols = int((b.core if spec["use"] == "core" else b.all).shape[1])
        n_c = int(b.a_core_c.size)
        fam = np.concatenate([-np.ones(b.nP, np.int64), fam_full, -np.ones(n_c, np.int64)])
        assert fam.size == n_cols, (fam.size, n_cols)
        p = int((fam >= 0).sum())
        g = int(np.unique(fam[fam >= 0]).size)
        spec["group_penalty"] = {"fam": fam.tolist(), "ratio": K.GROUP_RATIO,
                                 "lambda": K.GROUP_LAMBDA, "p": p, "g": g,
                                 "q": float(p - g) / p, "n_input_full": int(ids.size)}
        assert p <= ids.size
    if args.epochs:
        spec["epochs"] = int(args.epochs)
    return spec, fam


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--phase", required=True)
    ap.add_argument("--seed", type=int, default=K.SEED)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    t0 = time.time()
    b = D.Bundle(args.dataset)
    spec, fam = build_spec(args, b)
    tag = args.tag or f"seed{args.seed}"
    out = Path(args.out) if args.out else (K.RUNS / args.dataset / f"{args.arm}_{tag}")
    summary = M.train_arm(b, spec, out_dir=out, verbose=True)
    summary["git"] = K.git_state()
    summary["environment"] = K.environment()
    summary["asset"] = {"path": b.raw["path"], "sha256": b.raw["sha256"]}
    summary["wall_seconds"] = time.time() - t0
    if fam is not None:
        np.savez_compressed(out / "group_assignment.npz", fam=fam,
                            fam_sha256=np.asarray(K.array_sha256(fam)))
    K.write_json(out / "summary.json", summary)
    print(json.dumps({k: summary[k] for k in ("arm", "dataset", "seed", "best_epoch",
                                              "best_check_score", "n_params", "seconds",
                                              "mask_audit", "penalty_over_task")},
                     indent=1, default=float))
    print(f"[done] {K.rel(out)}")


if __name__ == "__main__":
    main()

"""Save the frozen CV fold IDs and the per-fold basis identities (traceability only)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ask_common as A  # noqa: E402
import kernel_engine as KE  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    R = A.rows()
    fit = R["fit"]
    folds = A.folds()
    X = A.X_norm()
    scaf = A.scaffolds()
    out: dict = {
        "fold_source": "understandable_structural_knowledge_v0/data/internal_splits.npz:lipo_fold",
        "fold_sha256": A.sha256_file(A.SS / "understandable_structural_knowledge_v0" / "data" / "internal_splits.npz"),
        "n_fit": int(fit.size),
        "folds": {},
        "basis_per_fold": {},
        "note": ("fold assignment is a frozen label-free asset; knots and basis scales are "
                 "rebuilt per fold from the fold-training rows and are reproducible from the "
                 "row ids below"),
    }
    for f in sorted(np.unique(folds)):
        rows_f = fit[folds == f]
        tr = fit[folds != f]
        out["folds"][str(f)] = {
            "n_val_rows": int(rows_f.size), "n_train_rows": int(tr.size),
            "val_rows_hash": A.hash_array(np.sort(rows_f)),
            "train_rows_hash": A.hash_array(np.sort(tr)),
            "val_scaffolds": int(np.unique(scaf[rows_f]).size),
            "train_scaffolds": int(np.unique(scaf[tr]).size),
            "val_rows": rows_f.tolist(),
        }
        for model in ("ADD-4", "ADD-16"):
            spec = A.make_basis(X[tr], KE.KNOT_QUANTILES[model], model, scale_by_rms=True)
            out["basis_per_fold"][f"{model}|fold{f}"] = {
                "knots_hash": A.hash_array(spec.knots), "scale_hash": A.hash_array(spec.scale),
                "keep_hash": A.hash_array(spec.keep.astype(np.uint8)),
                "width_kept": int(spec.width()),
                **spec.identities()}
    out["wall_clock_seconds"] = time.perf_counter() - t0
    A.write_json(A.ANALYSIS / "cv_folds.json", out)
    print({f: v["n_val_rows"] for f, v in out["folds"].items()})


if __name__ == "__main__":
    main()

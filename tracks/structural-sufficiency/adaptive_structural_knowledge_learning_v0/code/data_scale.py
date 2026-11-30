"""Phase D 11.4 - one 50% training-size diagnostic (MolHIV, protocol-preferred).

Half of D_fit is selected by a deterministic hash of the *scaffold group* (no
scaffold is split, no row is chosen by its error).  Every fit-only asset is then
rebuilt on that scope: supports, the fit-visible FULL vocabulary, the conditional
proportions and the size/target scalers.  D_check and Official Valid stay
untouched.  This changes training rows, vocabulary coverage and the number of
optimisation steps at the same time; it is not a clean causal test of "support".
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M


def _half(b: D.Bundle) -> np.ndarray:
    """Deterministic scaffold-hash half of D_fit (whole scaffold groups only)."""
    groups = {}
    for sc, row in zip(b.scaffold[b.fit].tolist(), b.fit.tolist()):
        groups.setdefault(int(sc), []).append(int(row))
    order = sorted(groups, key=lambda sc: hashlib.sha256(f"askl50:{int(sc)}".encode()).hexdigest())
    chosen, n = [], 0
    for sc in order:
        if n >= b.fit.size / 2:
            break
        chosen.extend(groups[sc])
        n += len(groups[sc])
    rows = np.asarray(sorted(chosen), np.int64)
    assert 0.47 < rows.size / b.fit.size < 0.53, rows.size
    return rows


def main() -> None:
    ds = "hiv"
    b_full = D.Bundle(ds)
    fit_pos = _half(b_full)
    fit_rows = b_full.rows[fit_pos]  # build_hiv takes raw OGB row ids
    info = D.build_hiv(fit_subset=fit_rows, suffix="_half")
    b = D.Bundle("hiv_half")
    assert b.fit.size == fit_pos.size, (b.fit.size, fit_pos.size)
    print(f"[50%] n_fit={b.fit.size} n_check={b.check.size} "
          f"fit_visible_full={b.nF_param} (full: {b_full.nF_param})", flush=True)
    out = {"dataset": ds, "fit_rows": int(b.fit.size), "full_fit_rows": int(b_full.fit.size),
           "n_fit_visible_full": int(b.nF_param),
           "n_fit_visible_full_reference": int(b_full.nF_param),
           "n_scaffolds_fit": int(np.unique(b.scaffold[b.fit]).size),
           "asset": info, "runs": {}}
    for arm in ("A-CORE", "A-ALL"):
        spec = {"arm": f"SCALE50-{arm}", "kind": "flat", "use": "core" if arm == "A-CORE" else "all",
                "seed": K.SEED, "phase": "scale"}
        outdir = K.RUNS / ds / f"SCALE50-{arm}_seed0"
        s = M.train_arm(b, spec, out_dir=outdir, verbose=True)
        s["git"] = K.git_state()
        s["environment"] = K.environment()
        K.write_json(outdir / "summary.json", s)
        h = s["history"]
        key = "check_roc_auc"
        best = max(h, key=lambda r: r.get(key, -1))
        out["runs"][arm] = {"best_epoch": s["best_epoch"], "best_check_auc": s["best_check_score"],
                            "valid_auc_at_best_epoch": best.get("valid_roc_auc"),
                            "valid_ap_at_best_epoch": best.get("valid_ap"),
                            "fit_auc_at_best_epoch": best.get("fit_roc_auc"),
                            "n_params": s["n_params"], "seconds": s["seconds"],
                            "n_steps_per_epoch": int(np.ceil(b.fit.size / K.RECIPE["hiv"]["batch"]))}
        print(f"  [{arm}] ep{s['best_epoch']} check_auc={s['best_check_score']:.4f} "
              f"valid_auc={best.get('valid_roc_auc'):.4f}", flush=True)
    # reference: the same two arms on the full D_fit (already trained)
    for arm in ("A-CORE", "A-ALL"):
        p = K.RUNS / ds / f"{arm}_seed0" / "summary.json"
        if p.is_file():
            s = K.read_json(p)
            out[f"reference_{arm}"] = {"best_epoch": s["best_epoch"],
                                        "best_check_auc": s["best_check_score"],
                                        "valid_auc_at_best_epoch": [r for r in s["history"]
                                                                    if r["epoch"] == s["best_epoch"]][0].get("valid_roc_auc")}
    K.write_json(K.ANALYSIS / "data_scale_diagnostic.json", out)
    print(json.dumps(out["runs"], indent=1))


if __name__ == "__main__":
    main()

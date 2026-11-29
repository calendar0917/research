"""How large would an organisation-specific effect have to be to be detectable?

The round's null is a whole-population statement (every D_check molecule contributes to
every RMSE).  If the effect were confined to the molecules whose organisation actually
differs from their reference -- 5.0 % of pairs in Phase 1B -- the effective sample would be
~35 of 701 D_check molecules.  This script measures the sampling noise at that sample size,
so the report can state the minimum detectable effect instead of implying that a
subpopulation effect was excluded.

No fitting, no training: it only resamples existing prediction files.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C

PAIRS = (("COUNT-MLP", "A-C-MOTIF-MLP"), ("COUNT-MLP", "A-BAG-MLP"),
         ("A-BAG-MLP", "A-C-MOTIF-MLP"))
SIZES = (35, 70, 140, 701)
N_BOOT = 2000


def load(arm: str) -> np.ndarray:
    p = C.RUNS / "lipo" / arm / f"{arm}_predictions.npz"
    return np.asarray(np.load(p)["pred_all_best"], dtype=np.float64)


def main() -> None:
    sp = C.splits()
    y = C.targets()
    r = np.asarray(sp["check"], dtype=np.int64)
    rng = np.random.default_rng(C.SEED)
    out = {"round_id": C.ROUND_ID, "n_check": int(r.size), "n_boot": N_BOOT,
           "organisation_differing_share": 0.05,
           "note": ("minimum detectable paired RMSE difference at a given effective sample "
                    "size; 35 = 5 % of D_check, the size of the organisation-differing "
                    "stratum implied by Phase 1B"),
           "contrasts": {}}
    print(f"{'contrast':<34}{'n':>6}{'dRMSE':>9}{'95% half-width':>17}{'MDE':>8}")
    for a, b in PAIRS:
        pa, pb = load(a)[r], load(b)[r]
        ea, eb = (pa - y[r]) ** 2, (pb - y[r]) ** 2
        d_full = float(np.sqrt(ea.mean()) - np.sqrt(eb.mean()))
        rec = {"delta_rmse_full": d_full, "by_size": {}}
        for n in SIZES:
            deltas = np.empty(N_BOOT)
            for i in range(N_BOOT):
                sel = rng.choice(r.size, size=n, replace=True)
                deltas[i] = np.sqrt(ea[sel].mean()) - np.sqrt(eb[sel].mean())
            lo, hi = np.percentile(deltas, [2.5, 97.5])
            half = float((hi - lo) / 2)
            rec["by_size"][str(n)] = {"ci_low": float(lo), "ci_high": float(hi),
                                      "half_width": half,
                                      "min_detectable_abs_effect": half}
            print(f"{a + ' vs ' + b:<34}{n:>6}{d_full:>9.3f}{half:>17.3f}{half:>8.3f}")
        out["contrasts"][f"{a}|vs|{b}"] = rec
    C.write_json(C.ANALYSIS / "subgroup_power.json", out)


if __name__ == "__main__":
    main()

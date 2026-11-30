"""Seed-1 replication of the pre-declared key mechanism contrast (protocol 9.4).

Only one contrast per dataset is replicated: the conditional-detail
parameterisation (B-DETAIL vs B-RAW).  Frozen recipe, frozen epoch policy (best
D_check), same paired scaffold bootstrap as the main analysis.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D

KEY = {"hiv": ("B-DETAIL", "B-RAW"), "lipo": ("B-DETAIL", "B-RAW")}


def _load(ds: str, arm: str, seed: int) -> dict:
    p = K.RUNS / ds / f"{arm}_seed{seed}" / "summary.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


def _pred(ds: str, arm: str, seed: int) -> dict:
    p = K.RUNS / ds / f"{arm}_seed{seed}" / "chosen_predictions.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=False)
    return {k: np.asarray(z[k]) for k in z.files}


def main() -> None:
    out = {}
    for ds, (cand, base) in KEY.items():
        b = D.Bundle(ds)
        rec = {"dataset": ds, "contrast": f"{cand} vs {base}"}
        for seed in (0, 1):
            sc, sb = _load(ds, cand, seed), _load(ds, base, seed)
            pc, pb = _pred(ds, cand, seed), _pred(ds, base, seed)
            if not sc or not sb or "check" not in pc or "check" not in pb:
                rec[f"seed{seed}"] = {"available": False}
                continue
            y = b.y[b.check]
            boot = K.ClusterBootstrap(b.scaffold[b.check], seed=K.SEED)
            if ds == "hiv":
                c = boot.paired_auc_ap(y, pb["check_logit"], pc["check_logit"])
            else:
                c = boot.paired_rmse(y, pb["check"], pc["check"])
            rec[f"seed{seed}"] = {"available": True,
                                  "best_epoch": [sc.get("best_epoch"), sb.get("best_epoch")],
                                  "check": c}
            print(f"[{ds}] seed{seed} {cand} vs {base}: " +
                  (f"dAUC={c['gain_auc']:+.4f} CI[{c['auc_diff_ci'][0]:+.4f},{c['auc_diff_ci'][1]:+.4f}] "
                   f"dAP={c['gain_ap']:+.4f}" if ds == "hiv" else
                   f"dRMSE={c['gain_rmse']:+.4f} CI[{c['rmse_diff_ci'][0]:+.4f},{c['rmse_diff_ci'][1]:+.4f}] "
                   f"p_better={c['p_cand_better']:.2f}"))
        gains = [rec[f"seed{s}"]["check"]["gain_" + ("auc" if ds == "hiv" else "rmse")]
                 for s in (0, 1) if rec[f"seed{s}"].get("available")]
        same_sign = len(gains) == 2 and np.sign(gains[0]) == np.sign(gains[1])
        rec["sign_consistent"] = bool(same_sign)
        rec["mean_gain"] = float(np.mean(gains)) if gains else None
        rec["n_seeds"] = len(gains)
        out[ds] = rec
    K.write_json(K.ANALYSIS / "seed_check.json", out)


if __name__ == "__main__":
    main()

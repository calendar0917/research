"""Post-hoc seed-variability diagnostic (NOT a registered arm, no arm selection uses it).

Repeats four arms (COUNT-MLP, A-BAG-MLP, A-C-MOTIF-MLP, B-ROLE-C-ERASE) at seeds 1 and 2 so
that the single-seed contrasts in ``REPORT.md`` can be compared with the training-seed spread
of the same recipe.  Seed 0 lives in ``runs/lipo``; seeds 1/2 live in ``runs/lipo_seed<S>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C

ARMS = ("COUNT-MLP", "A-BAG-MLP", "A-ATOM-MLP", "A-A-MOTIF-MLP", "A-C-MOTIF-MLP",
        "B-ROLE-C", "B-ROLE-C-ERASE")


def load(arm: str, seed: int) -> dict | None:
    root = C.RUNS / ("lipo" if seed == 0 else f"lipo_seed{seed}") / arm
    rep = root / f"{arm}_report.json"
    pr = root / f"{arm}_predictions.npz"
    if not rep.exists() or not pr.exists():
        return None
    return {"report": json.loads(rep.read_text()),
            "pred": np.asarray(np.load(pr)["pred_all_best"], dtype=np.float64)}


def main() -> None:
    sp = C.splits()
    y = C.targets()
    scaf = C.scaffolds()
    rows = []
    table: dict[str, dict[str, list]] = {}
    for arm in ARMS:
        for seed in (0, 1, 2):
            got = load(arm, seed)
            if not got:
                continue
            pred = got["pred"]
            rec = {"arm": arm, "seed": seed,
                   "best_epoch": got["report"].get("best_epoch"),
                   "seconds": got["report"].get("seconds")}
            for s in ("fit", "check", "train", "valid"):
                r = np.asarray(sp[s], dtype=np.int64)
                rec[f"{s}_rmse"] = C.reg_metrics(y[r], pred[r],
                                                 ref_mean=float(y[sp["fit"]].mean()))["rmse"]
            rows.append(rec)
            table.setdefault(arm, {}).setdefault("preds", []).append(pred)
            table[arm].setdefault("seeds", []).append(seed)
    summary = {}
    for arm, d in table.items():
        check = np.asarray([r["check_rmse"] for r in rows if r["arm"] == arm])
        valid = np.asarray([r["valid_rmse"] for r in rows if r["arm"] == arm])
        preds = d["preds"]
        # seed-to-seed agreement of the predictions themselves
        corr = []
        for i in range(len(preds)):
            for j in range(i + 1, len(preds)):
                corr.append(C.spearman(preds[i], preds[j]))
        summary[arm] = {"seeds": d["seeds"],
                        "check_rmse": check.tolist(), "valid_rmse": valid.tolist(),
                        "check_mean": float(check.mean()), "check_sd": float(check.std(ddof=1))
                        if check.size > 1 else 0.0,
                        "valid_mean": float(valid.mean()), "valid_sd": float(valid.std(ddof=1))
                        if valid.size > 1 else 0.0,
                        "check_range": float(check.max() - check.min()),
                        "valid_range": float(valid.max() - valid.min()),
                        "prediction_spearman_min": float(min(corr)) if corr else None}
    # paired, seed-matched contrasts where both arms have the same seeds
    contrasts = {}
    for a, b in (("COUNT-MLP", "A-BAG-MLP"), ("COUNT-MLP", "A-C-MOTIF-MLP"),
                 ("A-BAG-MLP", "A-C-MOTIF-MLP"), ("A-A-MOTIF-MLP", "A-C-MOTIF-MLP"),
                 ("A-ATOM-MLP", "A-C-MOTIF-MLP"),
                 ("B-ROLE-C-ERASE", "B-ROLE-C")):
        if a not in summary or b not in summary:
            continue
        r = np.asarray(sp["check"], dtype=np.int64)
        ea = [(np.asarray(np.load(C.RUNS / ("lipo" if s == 0 else f"lipo_seed{s}") / a /
                                  f"{a}_predictions.npz")["pred_all_best"], dtype=np.float64)[r] - y[r]) ** 2 for s in
              summary[a]["seeds"] if (C.RUNS / ("lipo" if s == 0 else f"lipo_seed{s}") / a /
                                      f"{a}_predictions.npz").exists()]
        eb = [(np.asarray(np.load(C.RUNS / ("lipo" if s == 0 else f"lipo_seed{s}") / b /
                                  f"{b}_predictions.npz")["pred_all_best"], dtype=np.float64)[r] - y[r]) ** 2 for s in
              summary[b]["seeds"] if (C.RUNS / ("lipo" if s == 0 else f"lipo_seed{s}") / b /
                                      f"{b}_predictions.npz").exists()]
        n = min(len(ea), len(eb))
        contrasts[f"{a}|vs|{b}"] = {
            "per_seed_delta_rmse": [float(np.sqrt(ea[i].mean()) - np.sqrt(eb[i].mean()))
                                    for i in range(n)],
            "mean_delta_rmse": float(np.mean([np.sqrt(ea[i].mean()) - np.sqrt(eb[i].mean())
                                              for i in range(n)])),
            "n_seed_pairs": n}
    out = {"round_id": C.ROUND_ID, "note": ("POST-HOC diagnostic: seeds 1 and 2 for four arms; "
                                            "no registered decision uses these numbers"),
           "rows": rows, "summary": summary, "seed_matched_contrasts": contrasts,
           "environment": C.environment()}
    C.write_json(C.ANALYSIS / "seed_spread.json", out)
    print(f"{'arm':<18}{'seeds':<10}{'check mean±sd':<22}{'range':<8}{'valid mean±sd':<22}")
    for arm, s in summary.items():
        print(f"{arm:<18}{str(s['seeds']):<10}"
              f"{s['check_mean']:.4f} ± {s['check_sd']:.4f}      "
              f"{s['check_range']:.4f}  {s['valid_mean']:.4f} ± {s['valid_sd']:.4f}")
    for k, v in contrasts.items():
        print(f"{k:<34} mean ΔRMSE {v['mean_delta_rmse']:+.4f} per seed {v['per_seed_delta_rmse']}")


if __name__ == "__main__":
    main()

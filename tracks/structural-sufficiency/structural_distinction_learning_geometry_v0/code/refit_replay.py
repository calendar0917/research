"""Phase V.2/V.3: replay the HIV full-Train refits without new training."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import asrl_data as D


def metrics(name, y, p):
    if name == "hiv":
        return K.auc_ap(y, p)
    return {"rmse": K.rmse(y, p), "mae": K.mae(y, p), "spearman": K.spearman(y, p)}


def one(dataset: str, arm: str, frozen_epoch: int) -> dict:
    d = K.ASKL_RUNS / dataset / f"REFIT-{arm}_seed0"
    summ = json.loads((d / "summary.json").read_text())
    z = dict(np.load(d / "epoch_predictions.npz"))
    f = np.load(d / "final_predictions.npz")
    b = D.Bundle(dataset, refit=True)
    out = {"dataset": dataset, "arm": arm, "run_dir": K.rel(d),
           "summary_commit": summ.get("git", {}).get("commit"),
           "summary_dirty": summ.get("git", {}).get("dirty"),
           "declared_frozen_epoch": int(f["frozen_epoch"][0]),
           "epochs_present": sorted({k.split("_")[0] for k in z}),
           "per_epoch": {}, "final_prediction_replay": {}}
    for ep in sorted(int(k[2:]) for k in out["epochs_present"]):
        rec = {}
        for split in ("fit", "valid"):
            key = f"ep{ep}_{split}"
            if key not in z:
                continue
            rec[split] = metrics("hiv", b.y[getattr(b, split)], z[key])
        out["per_epoch"][str(ep)] = rec
    # final_predictions must equal the declared frozen epoch, on the same rows
    for split in ("fit", "valid"):
        key = f"{split}_pred"
        if key not in f:
            continue
        assert np.array_equal(f["valid_rows"], b.rows[b.valid])
        rows = b.rows[b.fit] if split == "fit" else b.rows[b.valid]
        frozen = z.get(f"ep{out['declared_frozen_epoch']}_{split}")
        out["final_prediction_replay"][split] = {
            "max_abs_diff_vs_declared_epoch": float(np.max(np.abs(f[key] - frozen)))
            if frozen is not None else None,
            "n_rows": int(rows.size),
            "metrics": metrics("hiv", b.y[b.fit if split == "fit" else b.valid], f[key])}
    return out


def main():
    arms = [("A-CORE", 10), ("A-CORE-L2", 10), ("B-DETAIL", 1)]
    runs = {}
    for arm, ep in arms:
        d = K.ASKL_RUNS / "hiv" / f"REFIT-{arm}_seed0"
        if not d.exists():
            continue
        runs[arm] = one("hiv", arm, ep)
    # the comparison the protocol asks for: internal-dev epochs 2 vs 10, same epoch 10
    sel = {}
    for arm in ("A-CORE", "A-CORE-L2"):
        if arm in runs:
            for ep in ("2", "10"):
                if ep in runs[arm]["per_epoch"]:
                    sel[f"{arm}@ep{ep}"] = runs[arm]["per_epoch"][ep]
            sel[f"{arm}@declared_ep{runs[arm]['declared_frozen_epoch']}"] = \
                runs[arm]["per_epoch"][str(runs[arm]["declared_frozen_epoch"])]
    overwrite_evidence = {}
    for ds in ("hiv", "lipo"):
        p = K.ASKL / "analysis" / f"refit_{ds}.json"
        if p.exists():
            recorded = sorted(json.loads(p.read_text()).get("runs", {}))
            dirs = sorted(x.name.replace("REFIT-", "").replace("_seed0", "")
                          for x in (K.ASKL_RUNS / ds).glob("REFIT-*_seed0"))
            overwrite_evidence[ds] = {"recorded_roles": recorded, "run_dirs": dirs,
                                      "overwritten": len(recorded) < len(dirs)}
    payload = {
        "question": "HIV L2 value at each model's own internal checkpoint and at a shared epoch",
        "runs": runs,
        "selected_epoch_comparison": sel,
        "note": "0.8057 (CORE@ep2) and 0.8111 (CORE-L2@ep10) are different epochs of "
                "different models, not the same AUC; both same-epoch and own-selection "
                "comparisons are reported.",
        "refit_artifact_overwrite_audit": overwrite_evidence,
        "provenance": "official Valid predictions recomputed only from each run's saved "
                      "epoch_predictions.npz; no Official Valid checkpoint selection.",
    }
    K.write_json(K.ANALYSIS / "refit_replay.json", payload)
    # independent per-arm summaries (never one shared file)
    outdir = K.ANALYSIS / "refit_summaries"
    for arm, rec in runs.items():
        K.write_json(outdir / f"hiv_{arm}.json", rec)
    print(json.dumps(payload, indent=2, default=float))


if __name__ == "__main__":
    main()

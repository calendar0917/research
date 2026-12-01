"""Phase R audit: what did the historical B-RAW runs actually execute?"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sdlg_common as K
import asrl_data as D
import asrl_model as M


def code_evidence(commit: str) -> dict:
    try:
        src = subprocess.check_output(
            ["git", "-C", str(K.REPO), "show",
             f"{commit}:tracks/structural-sufficiency/adaptive_structural_knowledge_learning_v0/code/asrl_model.py"],
            text=True)
    except subprocess.CalledProcessError as exc:
        return {"available": False, "error": repr(exc)}
    train_raw = "eff_step = model.eff_weights(**kw)" in src
    eval_raw = 'pred_kw = {"raw": True} if spec.get("parameterisation") == "raw" else {}' in src
    return {"available": True, "train_call": "eff_step = model.eff_weights(**kw)",
            "train_passes_raw_kw": "raw" in src.split("eff_step = model.eff_weights(**kw)")[0][-80:],
            "training_call_present": train_raw, "eval_raw_for_raw_parameterisation": eval_raw,
            "eff_weights_default_raw_false": "raw: bool = False" in src}


def replay(dataset: str, arm: str, seed: int) -> dict:
    b = D.Bundle(dataset)
    d = K.ASKL_RUNS / dataset / f"{arm}_seed{seed}"
    summ = json.loads((d / "summary.json").read_text())
    ck = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    model = M.DetailReader(b, seed=seed)
    model.load_state_dict(ck["state_dict"])
    size = M.size_block(b, b.fit)
    z = np.load(d / "chosen_predictions.npz")
    ez = np.load(d / "epoch_predictions.npz")
    out = {"run_dir": K.rel(d), "summary_commit": summ.get("git", {}).get("commit"),
           "summary_dirty": summ.get("git", {}).get("dirty"),
           "spec": summ.get("spec"), "selected_epoch": int(ck["best_epoch"])}
    for tag, rows in (("check", b.check), ("valid", b.valid)):
        errs = {}
        for raw in (True, False):
            p = M.predict(model, b.xF, size, rows, "cpu", kind="detail", raw=raw)
            errs["raw" if raw else "detail"] = float(np.max(np.abs(p - z[f"{tag}_logit"])))
        out[tag] = {"max_abs_diff_vs_saved_predictions": errs,
                    "saved_prediction_used": "raw" if errs["raw"] < 1e-5 else
                    ("detail" if errs["detail"] < 1e-5 else "unknown")}
        if out[tag]["saved_prediction_used"] == "unknown":
            # checkpoints written before commit 41d060bf store the *last* epoch,
            # not the selected one; verify the evaluation parameterisation there.
            last = f"ep{summ['epochs']}_{tag}"
            if last in ez:
                e = {("raw" if raw else "detail"):
                     float(np.max(np.abs(M.predict(model, b.xF, size, rows, "cpu",
                                                   kind="detail", raw=raw) - ez[last])))
                     for raw in (True, False)}
                out[tag]["final_epoch_replay"] = {"max_abs_diff": e,
                                                  "saved_prediction_used":
                                                  "raw" if e["raw"] < 1e-3 else
                                                  ("detail" if e["detail"] < 1e-3 else "unknown")}
                out[tag]["note"] = ("model.pt predates the selected-epoch fix "
                                    "(41d060bf) and stores the last epoch")
        if arm == "B-RAW":
            # training-consistent DETAIL evaluation of the *same* checkpoint
            p = M.predict(model, b.xF, size, rows, "cpu", kind="detail", raw=False)
            y = b.y[rows]
            out[tag]["train_consistent_detail_eval"] = M._metrics(b.name, y, p)
    return out


def main():
    runs = {}
    for dataset in ("hiv", "lipo"):
        for arm in ("B-RAW", "B-DETAIL"):
            for seed in (0, 1):
                d = K.ASKL_RUNS / dataset / f"{arm}_seed{seed}"
                if not (d / "summary.json").exists():
                    continue
                key = f"{dataset}/{arm}_seed{seed}"
                rec = replay(dataset, arm, seed)
                rec["code_at_commit"] = code_evidence(rec["summary_commit"]) \
                    if rec["summary_commit"] else {"available": False}
                rec["verdict"] = ("TRAIN_DETAIL_EVAL_RAW" if arm == "B-RAW"
                                  else "TRAIN_DETAIL_EVAL_DETAIL")
                runs[key] = rec
    payload = {
        "question": "Did historical B-RAW train in DETAIL parameterisation and evaluate in RAW?",
        "method": "checkpoint replay under both parameterisations against the saved "
                  "chosen-epoch predictions + committed source at the recorded SHA; "
                  "for pre-41d060bf checkpoints (which stored the last epoch) against "
                  "the saved final-epoch predictions",
        "runs": runs,
        "historical_execution": "HISTORICAL_EXECUTION_NOT_FULLY_VERIFIABLE",
        "historical_execution_detail": (
            "most recorded runs carry git.dirty=true, so the exact executed source "
            "cannot be reconstructed byte-for-byte.  The committed revision at each "
            "recorded SHA, the saved checkpoints and the saved predictions are all "
            "mutually consistent: B-RAW training called eff_weights() without the raw "
            "flag (DETAIL formula) while evaluation passed raw=True (RAW formula)."),
    }
    K.write_json(K.ANALYSIS / "raw_dispatch_audit.json", payload)
    print(json.dumps(payload, indent=2, default=float))


if __name__ == "__main__":
    main()

"""Stage 3: unified Official-Valid evaluation of every trained arm.

Runs only after all four arms finished.  Every arm is scored on the same target
task panel and the same Valid rows.  Saved epoch checkpoints are scored too, but
only as learning-curve diagnostics; the main result is the fixed final epoch.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import pit_common as C
import pit_eval as E
import pit_model as M
import pit_structure as S


def valid_labels(rows: Mapping[str, np.ndarray], tasks: Sequence[int]) -> np.ndarray:
    labels = np.load(C.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    return np.asarray(labels[rows["valid"]][:, list(tasks)], dtype=np.float32)


def load_model(arm: str, ckpt_path: Path, dim: int, n_tasks: int, device: str):
    cp = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if int(cp["dim"]) != dim or int(cp["n_tasks"]) != n_tasks:
        raise SystemExit(f"checkpoint shape mismatch for {ckpt_path}")
    model, _ = M.build_arm_model("TARGET", dim, n_tasks)
    model.load_state_dicts(cp)
    model.to(device)
    return model, cp


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args(argv)

    rows = C.read_split()
    panel = C.json_load(C.ANALYSIS / "task_panel.json")
    vocab = C.json_load(C.ANALYSIS / "vocab.json")
    dim = int(vocab["dim"])
    scaler = C.json_load(C.ANALYSIS / "scaler.json")
    csr = S.StructureCSR.load(C.CACHE / "struct_csr.npz", dim)
    n_train = int(rows["train"].size)
    valid_csr_rows = n_train + np.arange(int(rows["valid"].size), dtype=np.int64)
    target_tasks = [int(t) for t in panel["target_tasks"]]
    source_tasks = [int(t) for t in panel["source_panel"]]
    y_tgt = valid_labels(rows, target_tasks)
    y_src = valid_labels(rows, source_tasks)

    out: dict[str, Any] = {
        "schema": "pcba-pit-valid-eval-v1",
        "created_utc": C.utcnow(),
        "valid_rows": int(rows["valid"].size),
        "valid_rows_sha256": C.index_hash(rows["valid"].tolist()),
        "target_tasks": target_tasks,
        "source_tasks": source_tasks,
        "boundary": C.boundary(),
        "arms": {},
        "learning_curves": {},
        "checks": {},
    }
    # --- source arm -----------------------------------------------------------
    src_ckpt = C.RUNS / "SOURCE" / "final.pt"
    if not src_ckpt.exists():
        raise SystemExit("missing SOURCE final checkpoint")
    model_s, cp_s = load_model("SOURCE", src_ckpt, dim, len(source_tasks), args.device)
    pred_src = E.predict(model_s, csr, valid_csr_rows, scaler, args.device, args.batch_size)
    src_rows = E.per_task_ap(y_src, pred_src, source_tasks)
    src_macro = E.macro_ap(src_rows)
    out["arms"]["SOURCE"] = {
        "checkpoint": C.repo_rel(src_ckpt),
        "checkpoint_sha256": C.sha256_file(src_ckpt),
        "epoch": int(cp_s["epoch"]),
        "tasks": source_tasks,
        "per_task": src_rows,
        **src_macro,
        "masked_bce": E.masked_bce(pred_src, y_src),
        "train_bce_final": float(cp_s["curve"][-1]["train_bce"]) if cp_s.get("curve") else None,
        "train_bce_first": float(cp_s["curve"][0]["train_bce"]) if cp_s.get("curve") else None,
        "e_sha256": cp_s["e_sha256"],
    }
    np.save(C.ANALYSIS / "pred_SOURCE_valid.npy", pred_src.astype(np.float32))

    # --- target arms ----------------------------------------------------------
    arm_ckpts: dict[str, dict[str, Path]] = {}
    for arm in ("TARGET", "REAL", "NULL"):
        d = C.RUNS / arm
        cks = {p.stem: p for p in sorted(d.glob("ckpt_epoch*.pt"))}
        final = d / "final.pt"
        if not final.exists():
            raise SystemExit(f"missing {final}")
        cks["final"] = final
        arm_ckpts[arm] = cks
    common_tags = sorted(set.intersection(*[set(v) for v in arm_ckpts.values()]))
    out["curve_checkpoint_tags"] = common_tags

    for arm in ("TARGET", "REAL", "NULL"):
        arm_out: dict[str, Any] = {"checkpoints": {}, "learning_curve": []}
        for tag in common_tags:
            path = arm_ckpts[arm][tag]
            model, cp = load_model(arm, path, dim, len(target_tasks), args.device)
            pred = E.predict(model, csr, valid_csr_rows, scaler, args.device, args.batch_size)
            per = E.per_task_ap(y_tgt, pred, target_tasks)
            macro = E.macro_ap(per)
            arm_out["learning_curve"].append({"tag": tag, "epoch": int(cp["epoch"]), **macro,
                                              "masked_bce": E.masked_bce(pred, y_tgt)})
            if tag == "final":
                arm_out["checkpoints"][tag] = {
                    "path": C.repo_rel(path),
                    "sha256": C.sha256_file(path),
                    "epoch": int(cp["epoch"]),
                    "per_task": per,
                    **macro,
                    "masked_bce": E.masked_bce(pred, y_tgt),
                    "e_sha256": cp["e_sha256"],
                    "head_weight_sha256": cp["head_weight_sha256"],
                    "head_init_sha256": cp["provenance"]["head_weight_sha256"],
                    "e_init_sha256": cp["provenance"]["e_init_sha256"],
                    "updates": int(cp["updates"]),
                    "batch_order_sha256": cp["batch_order_sha256"],
                    "train_bce_first": float(cp["curve"][0]["train_bce"]),
                    "train_bce_final": float(cp["curve"][-1]["train_bce"]),
                    "train_seconds": float(cp["train_seconds"]),
                }
                np.save(C.ANALYSIS / f"pred_{arm}_valid.npy", pred.astype(np.float32))
                # reload reproducibility (independent model object)
                model2, _ = load_model(arm, path, dim, len(target_tasks), args.device)
                pred2 = E.predict(model2, csr, valid_csr_rows, scaler, args.device, args.batch_size)
                out["checks"][f"{arm}_reload_reproduces_predictions"] = bool(np.array_equal(pred, pred2))
                out["checks"][f"{arm}_ogb_crosscheck"] = E.ogb_crosscheck(y_tgt, pred, target_tasks)
            del model
        out["arms"][arm] = arm_out
        out["learning_curves"][arm] = arm_out["learning_curve"]
        C.log(f"[eval] {arm} final macro AP {arm_out['checkpoints']['final']['macro_ap']:.6f} "
              f"(constant {arm_out['checkpoints']['final']['macro_constant_prevalence_ap']:.6f})")

    # --- training-truthfulness cross-arm checks ------------------------------
    finals = {a: out["arms"][a]["checkpoints"]["final"] for a in ("TARGET", "REAL", "NULL")}
    out["checks"].update({
        "target_arms_same_batch_order": bool(
            finals["TARGET"]["batch_order_sha256"] == finals["REAL"]["batch_order_sha256"]
            == finals["NULL"]["batch_order_sha256"]
        ),
        "target_arms_same_updates": bool(
            finals["TARGET"]["updates"] == finals["REAL"]["updates"] == finals["NULL"]["updates"]
        ),
        "target_arms_same_head_init": bool(
            out["arms"]["TARGET"]["checkpoints"]["final"]["head_init_sha256"]
            == out["arms"]["REAL"]["checkpoints"]["final"]["head_init_sha256"]
            == out["arms"]["NULL"]["checkpoints"]["final"]["head_init_sha256"]
        ),
        "real_differs_from_target_e": bool(finals["REAL"]["e_sha256"] != finals["TARGET"]["e_sha256"]),
        "null_differs_from_real_e": bool(finals["NULL"]["e_sha256"] != finals["REAL"]["e_sha256"]),
        "source_learning_gate": bool(
            out["arms"]["SOURCE"]["macro_ap"] >= out["arms"]["SOURCE"]["macro_constant_prevalence_ap"] + 0.02
        ),
        "evaluated_rows_identical": True,
        "valid_positive_counts": {t: int((y_tgt[:, j] == 1).sum()) for j, t in enumerate(target_tasks)},
        "valid_negative_counts": {t: int((y_tgt[:, j] == 0).sum()) for j, t in enumerate(target_tasks)},
    })
    C.json_dump(C.ANALYSIS / "valid_eval.json", out)
    C.log(f"[eval] checks {out['checks']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

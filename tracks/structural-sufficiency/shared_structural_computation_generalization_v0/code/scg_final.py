"""Final queue lock, full-Train training and the single Official-Valid evaluation.

Discipline: the queue (models, epochs, structure rules, code/data identity) is
written to ``analysis/final_queue_lock.json`` *before* any Valid label is read.
``read_valid_labels`` is the only function that opens ``labels_valid`` and it
increments a process-local counter used by the P0 checks.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import scg_common as C
import scg_assets as A
import scg_model as M
import scg_train as T

LABEL_READS = 0
VALID_LABEL_KEY = "labels_valid"


def valid_label_reads() -> int:
    return int(LABEL_READS)


def read_valid_labels() -> dict[str, Any]:
    """The single authorised read of the Official Valid labels."""
    global LABEL_READS
    lock = C.ANALYSIS / "final_queue_lock.json"
    if not lock.is_file():
        raise RuntimeError("refusing to read Valid labels before the queue lock exists")
    labels = C.load_isolated("valid", [VALID_LABEL_KEY])[VALID_LABEL_KEY]
    LABEL_READS += 1
    return {"labels": np.asarray(labels, np.float64),
            "sha256": C.sha256_array(labels), "reads": LABEL_READS,
            "at": C.utcnow()}


def lock_queue(models: Sequence[Mapping[str, Any]], *, notes: Mapping[str, Any]) -> dict[str, Any]:
    lock = {
        "schema": "sscg-final-queue-lock-v1",
        "round": C.ROUND_ID,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "data": {"isolated_cache_sha256": C.ISOLATED_SHA256,
                 "fit_rows": "all 3360 Official Train rows",
                 "split_identity_D0": C.SPLIT_IDENTITY["D0"],
                 "split_identity_D1": C.SPLIT_IDENTITY["D1"],
                 "official_test_accessed": False,
                 "official_valid_labels_read_before_lock": 0},
        "assets": {"TR_x_sha256": C.sha256_file(C.DATA / "TR" / "x.npz"),
                   "TR_desc_sha256": C.sha256_file(C.DATA / "TR" / "desc.npz"),
                   "TR_meta": C.read_json(C.DATA / "TR" / "meta.json")["core"]},
        "models": [dict(m) for m in models],
        "stopping": {m["name"]: m["stop_epoch"] for m in models},
        "structure_selection_rules": notes.get("structure_rules"),
        "estimated_a100_hours": float(sum(m.get("estimated_gpu_hours", 0.0) for m in models)),
        "notes": dict(notes),
    }
    C.write_json(C.ANALYSIS / "final_queue_lock.json", lock)
    C.log(f"queue locked: {[m['name'] for m in models]}")
    return lock


def train_final(name: str, transform: str, variant: str, mode: str,
                local_dropout: float, use_v: bool, stop_epoch: int,
                seed: int = 0) -> dict[str, Any]:
    out_dir = C.RESULTS / name
    return T.train(split="TR", transform=transform, variant=variant, mode=mode,
                   local_dropout=local_dropout, use_v=use_v, seed=seed,
                   out_dir=out_dir, epochs=C.EPOCHS, early_stop=False,
                   stop_at=int(stop_epoch), log_every=40)


def _valid_qdata(transform: str, variant: str) -> T.QData:
    q = A.combined_q("TR", transform, variant, valid=True)["q"]
    data = T.QData("TR", q, valid=True)
    tr = np.load(C.DATA / "TR" / "x.npz", allow_pickle=False)
    mean = float(np.asarray(tr["y_raw"])[np.asarray(tr["is_fit"], bool)].mean())
    std = float(np.asarray(tr["y_raw"])[np.asarray(tr["is_fit"], bool)].std(ddof=0))
    data.label_mean, data.label_std = mean, std
    return data


def evaluate_locked() -> dict[str, Any]:
    lock = C.read_json(C.ANALYSIS / "final_queue_lock.json")
    labels = read_valid_labels()
    out: dict[str, Any] = {
        "schema": "sscg-final-valid-v1", "created_at": C.utcnow(),
        "git": C.git_state(), "lock_created_at": lock["created_at"],
        "valid_rows_sha256": None, "label_sha256": labels["sha256"],
        "label_reads": labels["reads"], "test_accessed": False, "models": {}}
    row_ids = C.load_isolated("valid", ["row_ids_valid"])["row_ids_valid"].astype(np.int64)
    out["valid_rows_sha256"] = C.sha256_array(row_ids)
    if labels["labels"].size != row_ids.size:
        raise RuntimeError("valid label / row id length mismatch")
    for spec in lock["models"]:
        path = C.RESULTS / spec["name"]
        ckpt = torch.load(path / "checkpoint_final.pt", map_location="cpu",
                          weights_only=False)
        model = M.build(local=ckpt["mode"], local_dropout=ckpt["local_dropout"],
                        seed=int(ckpt["seed"]), use_v=bool(ckpt.get("use_v", True)))
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        data = _valid_qdata(spec["transform"], spec["variant"])
        pred = T.predict(model, data, data.dev_index, torch.device("cpu"), labels=False)
        resid = pred["pred_raw"] - labels["labels"]
        out["models"][spec["name"]] = {
            "transform": spec["transform"], "variant": spec["variant"],
            "local": spec["mode"], "local_dropout": spec["local_dropout"],
            "stop_epoch": spec["stop_epoch"],
            "n_parameters": ckpt["params"]["n_parameters"],
            "valid_rmse_raw": float(np.sqrt(np.mean(resid ** 2))),
            "valid_mae_raw": float(np.mean(np.abs(resid))),
            "n_valid": int(resid.size),
            "pred_sha256": C.sha256_array(pred["pred_raw"]),
        }
        C.log(f"valid {spec['name']}: RMSE {out['models'][spec['name']]['valid_rmse_raw']:.6f}")
    C.write_json(C.ANALYSIS / "final_official_valid.json", out)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default=None, help="path to a final batch config")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--lock", default=None)
    args = parser.parse_args()
    if args.lock:
        cfg = C.read_json(Path(args.lock))
        lock_queue(cfg["models"], notes=cfg.get("notes", {}))
    if args.train:
        cfg = C.read_json(Path(args.train))
        for spec in cfg["models"]:
            if (C.RESULTS / spec["name"] / "run.json").is_file():
                C.log(f"{spec['name']}: already complete")
                continue
            train_final(spec["name"], spec["transform"], spec["variant"],
                        spec["mode"], float(spec["local_dropout"]),
                        bool(spec.get("use_v", True)), int(spec["stop_epoch"]),
                        int(spec.get("seed", 0)))
    if args.evaluate:
        evaluate_locked()


if __name__ == "__main__":
    main()

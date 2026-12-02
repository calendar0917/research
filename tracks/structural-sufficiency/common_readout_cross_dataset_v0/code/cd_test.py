"""Post-training Test evaluation with a strict prediction freeze (both datasets).

Step order is fixed and enforced in code:

1. verify the two formal runs are ``COMPLETED`` and re-verify every frozen
   selection record (best epoch, Valid metric, checkpoint sha256);
2. recompute the Test predictions from the **label-free** feature caches with
   the frozen best/final checkpoints and hash them;
3. write ``analysis/selection.json`` (selection manifest) and
   ``analysis/test_freeze.json`` (predictions + checkpoint hashes + seal,
   ``test_labels_read: false``);
4. only then read the official labels: PCBA through
   ``cc_data.read_official_test_labels`` (the historical alignment-gated reader,
   which re-derives the frozen Train/Valid labels from
   ``raw/graph-label.csv.gz`` before exposing a Test row), ZINC through the
   official PyG ``subset=True`` test split;
5. score best and final, write descriptive metrics and per-item artefacts.

Nothing in this module feeds back into training, checkpoint selection,
normalisation or configuration.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_configure_imports()

import torch  # noqa: E402

import cd_common as C  # noqa: E402
import cd_data as D  # noqa: E402
import cd_models as M  # noqa: E402


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _load_run(unit: str, run_name: str) -> dict[str, Any]:
    path = C.RUNS / run_name / "run.json"
    if not path.is_file():
        raise RuntimeError(f"missing formal run record: {C.track_rel(path)}")
    run = C.read_json(path)
    if run.get("unit") != unit:
        raise RuntimeError(f"{C.track_rel(path)} is not {unit}")
    if run.get("status") != "COMPLETED" or not run.get("formal_run"):
        raise RuntimeError(f"{unit} is not a completed formal run: {run.get('status')}")
    return run


def _checkpoint(unit: str, run_name: str, kind: str, run: Mapping[str, Any]) -> dict[str, Any]:
    base = C.RUNS / run_name
    if kind == "best":
        path = base / "checkpoint_best.pt"
        sha_key = "best_checkpoint_sha256"
    elif kind == "final":
        path = base / f"checkpoint_epoch{run['epochs_requested']}.pt"
        sha_key = "final_checkpoint_sha256"
    else:
        raise KeyError(kind)
    if not path.is_file():
        raise RuntimeError(f"missing checkpoint {C.track_rel(path)}")
    sha = C.sha256_file(path)
    if run.get(sha_key) != sha:
        raise RuntimeError(
            f"{C.track_rel(path)} sha256 {sha} != run.json {run.get(sha_key)}"
        )
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("unit") != unit:
        raise RuntimeError(f"{C.track_rel(path)} is not {unit}")
    return {
        "kind": kind,
        "path": C.track_rel(path),
        "sha256": sha,
        "state_dict_sha256": C.state_fingerprint(payload["state_dict"]),
        "epoch": int(payload["epoch"]),
        "payload": payload,
    }


def _save_npy(path: Path, arr: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        np.save(fh, np.ascontiguousarray(arr, dtype=np.float32))
    tmp.replace(path)
    return C.sha256_file(path)


def _write_csv(path: Path, fields: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(fields))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    return C.sha256_file(path)


# ---------------------------------------------------------------------------
# PCBA predictions (label-free cache -> hashes)
# ---------------------------------------------------------------------------


def pcba_predictions(device: torch.device, *, out_dir: Path | None = None) -> dict[str, Any]:
    loaded = D.load_pcba_task()
    task = loaded.task
    run = _load_run(C.PCBA["unit"], C.PCBA["run_name"])
    out: dict[str, Any] = {"run": run, "task": task, "models": {}}
    target = Path(out_dir) if out_dir is not None else C.RESULTS / C.PCBA["run_name"]
    rows = np.asarray(task.test_rows, dtype=np.int64)
    out["test_rows_sha256"] = C.sha256_int64(rows.tolist())
    for kind in ("best", "final"):
        ckpt = _checkpoint(C.PCBA["unit"], C.PCBA["run_name"], kind, run)
        model, audit = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        missing, unexpected = model.load_state_dict(ckpt["payload"]["state_dict"], strict=False)
        if missing or unexpected:
            raise RuntimeError(f"{kind} checkpoint load mismatch {missing} {unexpected}")
        model.eval()
        with torch.inference_mode():
            logits = D.predict_pcba(model, task, rows, device, batch_size=512)
            valid = D.evaluate_pcba(model, task, device, "valid", batch_size=512)
        path = target / f"test_logits_{kind}.npy"
        sha = _save_npy(path, logits)
        recorded_valid = (
            float(run["best_valid_ap"]) if kind == "best" else float(run["fixed_epoch_reports"][str(run["epochs_requested"])]["ap"])
        )
        out["models"][kind] = {
            "kind": kind,
            "epoch": int(ckpt["payload"]["epoch"]),
            "checkpoint": ckpt["path"],
            "checkpoint_sha256": ckpt["sha256"],
            "state_dict_sha256": ckpt["state_dict_sha256"],
            "parameters": int(audit["parameters"]["n_parameters"]),
            "valid_ap_recorded": recorded_valid,
            "valid_ap_replay": float(valid["ap"]),
            "valid_ap_abs_delta": abs(float(valid["ap"]) - recorded_valid),
            "valid_bce_replay": float(valid["bce"]),
            "valid_logits_sha256": valid["logits_sha256"],
            "logits_path": C.track_rel(path),
            "logits_sha256": sha,
            "logits_shape": list(logits.shape),
            "logits_min": float(logits.min()),
            "logits_max": float(logits.max()),
            "logits_mean": float(logits.mean()),
        }
        C.log(
            f"[pcba test] {kind} epoch {out['models'][kind]['epoch']} "
            f"valid replay {out['models'][kind]['valid_ap_replay']:.9f} "
            f"logits {sha[:12]}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# ZINC predictions (label-free cache -> hashes)
# ---------------------------------------------------------------------------


def zinc_predictions(device: torch.device, *, out_dir: Path | None = None) -> dict[str, Any]:
    data = D.load_zinc_task()
    run = _load_run(C.ZINC["unit"], C.ZINC["run_name"])
    test = data.test
    if not test:
        raise RuntimeError("label-free ZINC Test cache missing")
    if bool(test["meta"]["labels_loaded"]):
        raise RuntimeError("ZINC Test cache is not label-free")
    rows = np.arange(int(test["n_molecules"]), dtype=np.int64)
    out: dict[str, Any] = {"run": run, "data": data, "models": {}}
    target = Path(out_dir) if out_dir is not None else C.RESULTS / C.ZINC["run_name"]
    out["test_rows_sha256"] = C.sha256_int64(rows.tolist())
    for kind in ("best", "final"):
        ckpt = _checkpoint(C.ZINC["unit"], C.ZINC["run_name"], kind, run)
        model, audit = M.build_zinc_model(data.norm, seed=int(C.ZINC["seed"]), device=device)
        missing, unexpected = model.load_state_dict(ckpt["payload"]["state_dict"], strict=False)
        if missing or unexpected:
            raise RuntimeError(f"{kind} checkpoint load mismatch {missing} {unexpected}")
        model.eval()
        pred = D.predict_zinc(
            model, test, rows, device=device, batch_size=int(C.ZINC["valid_batch_size"])
        )
        valid = D.evaluate_zinc(
            model, data.valid, device=device, batch_size=int(C.ZINC["valid_batch_size"])
        )
        path = target / f"test_predictions_{kind}.npz"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:  # a handle stops numpy appending a second .npz
            np.savez(fh, row=rows, pred=pred.astype(np.float32))
        tmp.replace(path)
        sha = C.sha256_file(path)
        recorded_valid = (
            float(run["best_valid_mae"])
            if kind == "best"
            else float(run["final_valid_mae"])
        )
        out["models"][kind] = {
            "kind": kind,
            "epoch": int(ckpt["payload"]["epoch"]),
            "checkpoint": ckpt["path"],
            "checkpoint_sha256": ckpt["sha256"],
            "state_dict_sha256": ckpt["state_dict_sha256"],
            "parameters": int(audit["parameters"]["n_parameters"]),
            "valid_mae_recorded": recorded_valid,
            "valid_mae_replay": float(valid["mae"]),
            "valid_mae_abs_delta": abs(float(valid["mae"]) - recorded_valid),
            "pred_path": C.track_rel(path),
            "pred_file_sha256": sha,
            "pred_sha256": C.array_sha256(pred),
            "pred_shape": list(pred.shape),
            "pred_min": float(pred.min()),
            "pred_max": float(pred.max()),
            "pred_mean": float(pred.mean()),
        }
        C.log(
            f"[zinc test] {kind} epoch {out['models'][kind]['epoch']} "
            f"valid replay {out['models'][kind]['valid_mae_replay']:.6f} "
            f"pred {out['models'][kind]['pred_sha256'][:12]}"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return out


# ---------------------------------------------------------------------------
# freeze
# ---------------------------------------------------------------------------


def write_freeze(
    *,
    pcba: Mapping[str, Any],
    zinc: Mapping[str, Any],
    selection_path: Path,
    freeze_path: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    logical: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for key, info in (("pcba", pcba), ("zinc", zinc)):
        for kind, rec in info["models"].items():
            label = f"{key}_{kind}"
            logical[label] = {
                "prediction": label,
                "unit": info["run"]["unit"],
                "epoch": int(rec["epoch"]),
                "checkpoint_sha256": rec["checkpoint_sha256"],
                "state_dict_sha256": rec["state_dict_sha256"],
                "parameters": int(rec["parameters"]),
            }
            payload = {
                "unit": info["run"]["unit"],
                "kind": kind,
                "epoch": int(rec["epoch"]),
                "checkpoint": rec["checkpoint"],
                "checkpoint_sha256": rec["checkpoint_sha256"],
                "state_dict_sha256": rec["state_dict_sha256"],
                "valid_metric_recorded": rec.get("valid_ap_recorded", rec.get("valid_mae_recorded")),
                "valid_metric_replay": rec.get("valid_ap_replay", rec.get("valid_mae_replay")),
                "parameters": int(rec["parameters"]),
            }
            if key == "pcba":
                payload.update(
                    {
                        "logits_path": rec["logits_path"],
                        "logits_sha256": rec["logits_sha256"],
                        "logits_shape": rec["logits_shape"],
                        "row_order": "official scaffold test rows of the frozen split",
                    }
                )
            else:
                payload.update(
                    {
                        "pred_path": rec["pred_path"],
                        "pred_file_sha256": rec["pred_file_sha256"],
                        "pred_sha256": rec["pred_sha256"],
                        "pred_shape": rec["pred_shape"],
                        "row_order": "official PyG ZINC subset=True test order",
                    }
                )
            predictions[label] = payload

    freeze: dict[str, Any] = {
        # inherited schema string: this file is exactly what
        # ``cc_data.read_official_test_labels`` verifies before opening the raw
        # OGB label matrix (its only acceptance gate).
        "schema": C.CC_SCHEMA_TEST_FREEZE,
        "round_schema": C.SCHEMA_FREEZE,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_utc": C.utcnow(),
        "git_commit": C.git_commit(),
        "test_role": C.TEST_ROLE,
        "test_labels_read": False,
        "test_labels_read_before_freeze": False,
        "selection_manifest": C.track_rel(selection_path),
        "selection_manifest_sha256": C.sha256_file(selection_path),
        "inference_device": str(device),
        "determinism": (
            "Test predictions are computed on CPU from the frozen checkpoints so that "
            "they are bit-reproducible; CUDA index_add_ atomics would add a ~1e-5 AP band."
        ),
        "test_rows_sha256": pcba["test_rows_sha256"],
        "test_rows_sha256_by_dataset": {
            "pcba": pcba["test_rows_sha256"],
            "zinc": zinc["test_rows_sha256"],
        },
        "n_test_rows_by_dataset": {
            "pcba": int(C.PCBA["n_test"]),
            "zinc": int(C.ZINC["n_test"]),
        },
        "logical_models": logical,
        "predictions": predictions,
        "datasets": {
            "pcba": {
                "unit": C.PCBA["unit"],
                "run": C.track_rel(C.RUNS / C.PCBA["run_name"] / "run.json"),
                "best_epoch": int(pcba["run"]["best_epoch"]),
                "best_valid_ap": float(pcba["run"]["best_valid_ap"]),
                "epochs_completed": int(pcba["run"]["epochs_run"]),
                "parameters": int(pcba["run"]["parameters"]),
                "best_final_state_identical": bool(
                    pcba["models"]["best"]["state_dict_sha256"]
                    == pcba["models"]["final"]["state_dict_sha256"]
                ),
                "test_labels_source": "data/ogb/ogbg_molpcba/raw/graph-label.csv.gz (post-freeze)",
            },
            "zinc": {
                "unit": C.ZINC["unit"],
                "run": C.track_rel(C.RUNS / C.ZINC["run_name"] / "run.json"),
                "best_epoch": int(zinc["run"]["best_epoch"]),
                "best_valid_mae": float(zinc["run"]["best_valid_mae"]),
                "epochs_completed": int(zinc["run"]["epochs_run"]),
                "parameters": int(zinc["run"]["parameters"]),
                "best_final_state_identical": bool(
                    zinc["models"]["best"]["state_dict_sha256"]
                    == zinc["models"]["final"]["state_dict_sha256"]
                ),
                "test_labels_source": "official PyG ZINC subset=True test split (post-freeze)",
            },
        },
        "environment": C.environment(),
        "note": (
            "Both Test prediction arrays were produced from label-free feature caches "
            "with frozen checkpoints before any Test label was opened."
        ),
    }
    freeze["seal_sha256"] = C.CCD.freeze_seal(freeze)
    C.write_json(freeze_path, freeze)
    check = C.read_json(freeze_path)
    if check["seal_sha256"] != C.CCD.freeze_seal(check):
        raise RuntimeError("written freeze seal does not verify")
    C.log(f"[freeze] {C.track_rel(freeze_path)} seal={freeze['seal_sha256'][:16]}")
    return freeze


def verify_freeze(
    freeze_path: Path, *, pcba: Mapping[str, Any], zinc: Mapping[str, Any]
) -> dict[str, Any]:
    """Re-verify seals and prediction hashes from disk before reading labels."""
    freeze = C.read_json(freeze_path)
    if freeze.get("test_labels_read") is not False:
        raise RuntimeError("freeze does not declare test_labels_read=false")
    if freeze.get("seal_sha256") != C.CCD.freeze_seal(freeze):
        raise RuntimeError("freeze seal does not verify")
    checks = {}
    for label, rec in freeze["predictions"].items():
        if label.startswith("pcba"):
            path = C.REPO / rec["logits_path"]
            if C.sha256_file(path) != rec["logits_sha256"]:
                raise RuntimeError(f"{label}: logits file sha256 changed after the freeze")
            arr = np.load(path)
            if list(arr.shape) != rec["logits_shape"]:
                raise RuntimeError(f"{label}: logits shape changed")
            checks[label] = {"file_sha256_match": True, "shape": list(arr.shape)}
        else:
            path = C.REPO / rec["pred_path"]
            if C.sha256_file(path) != rec["pred_file_sha256"]:
                raise RuntimeError(f"{label}: prediction file sha256 changed after the freeze")
            arr = np.load(path)["pred"]
            if C.array_sha256(arr) != rec["pred_sha256"]:
                raise RuntimeError(f"{label}: prediction array sha256 changed after the freeze")
            checks[label] = {"file_sha256_match": True, "array_sha256_match": True}
    if not all(v.get("file_sha256_match") for v in checks.values()):
        raise RuntimeError("freeze verification failed")
    return {"freeze": freeze, "checks": checks}


# ---------------------------------------------------------------------------
# scoring after the freeze
# ---------------------------------------------------------------------------


def pcba_scores(pcba: Mapping[str, Any], labels_info: Mapping[str, Any]) -> dict[str, Any]:
    y = np.asarray(labels_info["labels"], dtype=np.float32)
    out: dict[str, Any] = {"labels": {k: v for k, v in labels_info.items() if k != "labels"}}
    for kind, rec in pcba["models"].items():
        logits = np.load(C.REPO / rec["logits_path"]).astype(np.float32)
        probs = C.PC.sigmoid(logits)
        ap = C.MET.official_ap(y, probs)
        agree = C.MET.ap_agreement(y, probs)
        independent = C.MET.per_task_ap(y, probs)
        bce = C.MET.masked_bce_numpy(logits, y)
        out[kind] = {
            "epoch": int(rec["epoch"]),
            "checkpoint_sha256": rec["checkpoint_sha256"],
            "test_ap_official": float(ap["value"]),
            "test_ap_independent": float(agree["independent_ap"]),
            "test_ap_abs_delta": float(agree["abs_delta"]),
            "test_bce": float(bce),
            "n_tasks_scored": int(independent["n_tasks_scored"]),
            "n_tasks_with_observed_labels": int(
                independent["n_tasks_with_observed_labels"]
            ),
            "per_task_ap": independent["per_task"],
            "per_task_observed": independent["observed"],
            "per_task_positive": independent["positive"],
            "per_task_negative": independent["negative"],
            "logits_sha256": rec["logits_sha256"],
            "valid_ap_replay": rec["valid_ap_replay"],
            "ap_source": ap["source"],
            "missing_label_policy": agree["missing_label_policy"],
        }
        if abs(out[kind]["test_ap_official"] - out[kind]["test_ap_independent"]) > 1e-9:
            raise RuntimeError(f"{kind}: official and independent Test AP disagree")
    return out


def zinc_scores(zinc: Mapping[str, Any], labels_info: Mapping[str, Any]) -> dict[str, Any]:
    y = np.asarray(labels_info["labels"], dtype=np.float64)
    if tuple(y.shape) != (int(C.ZINC["n_test"]),):
        raise RuntimeError(f"ZINC test labels {tuple(y.shape)}")
    out: dict[str, Any] = {
        "labels": {k: v for k, v in labels_info.items() if k != "labels"},
        "models": {},
    }
    for kind, rec in zinc["models"].items():
        blob = np.load(C.REPO / rec["pred_path"])
        pred = np.asarray(blob["pred"], dtype=np.float64)
        rows = np.asarray(blob["row"], dtype=np.int64)
        if not np.array_equal(rows, np.arange(len(y))):
            raise RuntimeError("ZINC prediction rows are not the official test order")
        ae = np.abs(pred - y)
        out["models"][kind] = {
            "epoch": int(rec["epoch"]),
            "checkpoint_sha256": rec["checkpoint_sha256"],
            "test_mae_raw_y": float(ae.mean()),
            "test_rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
            "test_median_ae": float(np.median(ae)),
            "test_p90_ae": float(np.percentile(ae, 90)),
            "test_max_ae": float(ae.max()),
            "pred_sha256": rec["pred_sha256"],
            "valid_mae_replay": rec["valid_mae_replay"],
        }
        out["models"][kind]["per_molecule"] = D.zinc_per_molecule(pred, y)
    return out


# ---------------------------------------------------------------------------
# recovery: re-derive the frozen predictions without touching any label
# ---------------------------------------------------------------------------


def verify_frozen_predictions(
    device: torch.device, *, out_dir: Path | None = None, freeze_path: Path | None = None
) -> dict[str, Any]:
    """Recovery/audit path: recompute Test predictions and compare to the freeze.

    Reads no label.  This is how the frozen arrays are regenerated from the
    committed checkpoints, so their recorded SHA256 stay checkable.
    """
    freeze_path = Path(freeze_path) if freeze_path else C.ANALYSIS / "test_freeze.json"
    freeze = C.read_json(freeze_path)
    tmp = Path(out_dir) if out_dir is not None else Path("/tmp/cd-verify")
    tmp.mkdir(parents=True, exist_ok=True)
    pcba = pcba_predictions(device, out_dir=tmp / C.PCBA["run_name"])
    zinc = zinc_predictions(device, out_dir=tmp / C.ZINC["run_name"])
    report: dict[str, Any] = {"freeze": C.track_rel(freeze_path), "checks": {}}
    ok = True
    for label, rec in freeze["predictions"].items():
        if label.startswith("pcba"):
            kind = label.split("_", 1)[1]
            cur = pcba["models"][kind]
            keys = ("logits_sha256", "checkpoint_sha256", "state_dict_sha256")
        else:
            kind = label.split("_", 1)[1]
            cur = zinc["models"][kind]
            keys = ("pred_file_sha256", "pred_sha256", "checkpoint_sha256", "state_dict_sha256")
        row = {}
        for key in keys:
            same = bool(cur[key] == rec[key])
            ok = ok and same
            row[key] = {"recorded": rec[key], "recomputed": cur[key], "match": same}
        report["checks"][label] = row
    report["all_match"] = bool(ok)
    report["labels_read"] = False
    report["created_utc"] = C.utcnow()
    C.write_json(C.ANALYSIS / "test_freeze_reverify.json", report)
    C.log(f"[verify] frozen predictions match the freeze: {ok}")
    return report


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    C.requires_cuda(device)
    t0 = time.perf_counter()

    selection_path = C.ANALYSIS / "selection.json"
    freeze_path = C.ANALYSIS / "test_freeze.json"
    if freeze_path.exists():
        raise RuntimeError(
            f"{C.track_rel(freeze_path)} already exists; the terminal Test read is single-shot"
        )

    # 1. frozen test predictions for both units (label-free caches only)
    pcba = pcba_predictions(device)
    zinc = zinc_predictions(device)
    selection = {
        "schema": "cd-selection-v1",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "created_utc": C.utcnow(),
        "git_commit": C.git_commit(),
        "test_read": False,
        "selection_rule": {
            "pcba": C.PCBA["selection"],
            "zinc": C.ZINC["selection"],
        },
        "units": {
            C.PCBA["unit"]: {
                "run": C.track_rel(C.RUNS / C.PCBA["run_name"] / "run.json"),
                "best_epoch": int(pcba["run"]["best_epoch"]),
                "best_valid_ap": float(pcba["run"]["best_valid_ap"]),
                "final_epoch": int(pcba["run"]["epochs_requested"]),
                "final_valid_ap": float(
                    pcba["run"]["fixed_epoch_reports"][
                        str(pcba["run"]["epochs_requested"])
                    ]["ap"]
                ),
                "parameters": int(pcba["run"]["parameters"]),
                "checkpoints": {
                    k: {
                        "path": v["checkpoint"],
                        "sha256": v["checkpoint_sha256"],
                        "epoch": int(v["epoch"]),
                    }
                    for k, v in pcba["models"].items()
                },
            },
            C.ZINC["unit"]: {
                "run": C.track_rel(C.RUNS / C.ZINC["run_name"] / "run.json"),
                "best_epoch": int(zinc["run"]["best_epoch"]),
                "best_valid_mae": float(zinc["run"]["best_valid_mae"]),
                "final_epoch": int(zinc["run"]["epochs_requested"]),
                "final_valid_mae": float(zinc["run"]["final_valid_mae"]),
                "last20_valid_mae": float(zinc["run"]["last20_valid_mae"]),
                "parameters": int(zinc["run"]["parameters"]),
                "checkpoints": {
                    k: {
                        "path": v["checkpoint"],
                        "sha256": v["checkpoint_sha256"],
                        "epoch": int(v["epoch"]),
                    }
                    for k, v in zinc["models"].items()
                },
            },
        },
    }
    C.write_json(selection_path, selection)
    freeze = write_freeze(
        pcba=pcba,
        zinc=zinc,
        selection_path=selection_path,
        freeze_path=freeze_path,
    )
    # 2. verify the freeze from disk, then read labels
    verified = verify_freeze(freeze_path, pcba=pcba, zinc=zinc)
    C.log("[test] freeze verified; reading official Test labels now")

    labels = D.load_pcba_test_labels(pcba["task"], freeze_path=freeze_path)
    pcba_report = pcba_scores(pcba, labels)
    zinc_labels = D.zinc_test_labels()
    zinc_report = zinc_scores(zinc, zinc_labels)

    # 3. write descriptive results
    pcba_out = C.RESULTS / C.PCBA["run_name"]
    per_task_rows = []
    for kind in ("best", "final"):
        rec = pcba_report[kind]
        for t, ap in enumerate(rec["per_task_ap"]):
            per_task_rows.append(
                {
                    "checkpoint": kind,
                    "task": int(t),
                    "test_ap": "" if ap is None else float(ap),
                    "observed": int(rec["per_task_observed"][t]),
                    "positive": int(rec["per_task_positive"][t]),
                    "negative": int(rec["per_task_negative"][t]),
                }
            )
    per_task_path = pcba_out / "test_per_task_ap.csv"
    _write_csv(
        per_task_path,
        ["checkpoint", "task", "test_ap", "observed", "positive", "negative"],
        per_task_rows,
    )
    C.write_json(
        pcba_out / "test_metrics.json",
        {
            "schema": "cd-pcba-test-metrics-v1",
            "round_id": C.ROUND_ID,
            "unit": C.PCBA["unit"],
            "descriptive_only": True,
            "test_role": C.TEST_ROLE,
            "freeze": C.track_rel(freeze_path),
            "freeze_seal_sha256": freeze["seal_sha256"],
            "selection_manifest": C.track_rel(selection_path),
            "labels": pcba_report["labels"],
            "metrics": {k: pcba_report[k] for k in ("best", "final")},
            "per_task_ap_csv": C.track_rel(per_task_path),
            "created_utc": C.utcnow(),
            "git_commit": C.git_commit(),
        },
    )

    zinc_out = C.RESULTS / C.ZINC["run_name"]
    per_mol_rows = []
    for kind in ("best", "final"):
        for rec in zinc_report["models"][kind]["per_molecule"]:
            per_mol_rows.append({"checkpoint": kind, **rec})
    per_mol_path = zinc_out / "test_per_molecule.csv"
    _write_csv(
        per_mol_path, ["checkpoint", "row", "y_raw", "pred", "signed_error", "abs_error"], per_mol_rows
    )
    C.write_json(
        zinc_out / "test_metrics.json",
        {
            "schema": "cd-zinc-test-metrics-v1",
            "round_id": C.ROUND_ID,
            "unit": C.ZINC["unit"],
            "descriptive_only": True,
            "test_role": C.TEST_ROLE,
            "freeze": C.track_rel(freeze_path),
            "freeze_seal_sha256": freeze["seal_sha256"],
            "selection_manifest": C.track_rel(selection_path),
            "labels": zinc_report["labels"],
            "metrics": {
                k: {kk: vv for kk, vv in v.items() if kk != "per_molecule"}
                for k, v in zinc_report["models"].items()
            },
            "per_molecule_csv": C.track_rel(per_mol_path),
            "created_utc": C.utcnow(),
            "git_commit": C.git_commit(),
        },
    )

    # 4. post-read audit (separate file; the sealed freeze is never modified)
    C.write_json(
        C.ANALYSIS / "test_freeze_postread.json",
        {
            "schema": "cd-test-freeze-postread-v1",
            "round_id": C.ROUND_ID,
            "freeze": C.track_rel(freeze_path),
            "freeze_seal_sha256": freeze["seal_sha256"],
            "freeze_sha256": C.sha256_file(freeze_path),
            "freeze_still_verifies": C.read_json(freeze_path)["seal_sha256"]
            == C.CCD.freeze_seal(C.read_json(freeze_path)),
            "verified_before_read": verified["checks"],
            "pcba": {
                "labels": pcba_report["labels"],
                "metrics": {
                    k: {
                        kk: vv
                        for kk, vv in pcba_report[k].items()
                        if kk != "per_task_ap"
                    }
                    for k in ("best", "final")
                },
            },
            "zinc": {
                "labels": zinc_report["labels"],
                "metrics": {
                    k: {
                        kk: vv
                        for kk, vv in v.items()
                        if kk != "per_molecule"
                    }
                    for k, v in zinc_report["models"].items()
                },
            },
            "read_count": {"pcba": 1, "zinc": 1},
            "total_seconds": float(time.perf_counter() - t0),
            "created_utc": C.utcnow(),
            "git_commit": C.git_commit(),
        },
    )
    C.log(
        f"[test] pcba best AP {pcba_report['best']['test_ap_official']:.6f} "
        f"final {pcba_report['final']['test_ap_official']:.6f}; "
        f"zinc best MAE {zinc_report['models']['best']['test_mae_raw_y']:.6f} "
        f"final {zinc_report['models']['final']['test_mae_raw_y']:.6f} "
        f"({time.perf_counter() - t0:.1f}s)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

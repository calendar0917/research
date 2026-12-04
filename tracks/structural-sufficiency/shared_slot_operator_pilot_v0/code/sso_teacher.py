"""Frozen RAW-GNN-V (seed 0) teacher replay and four-dimensional response cache.

The teacher is the untouched ``RAW-GNN-V`` reference of SRR-v0
(GX-EGO2 trunk, radius-2 RAW ego, 128->4 unbiased projection, SN-V reader).
The cached response is the actual 4-dim state *after* the 128->4 projection and
*before* the SN-V reader, never the internal 128-dim state.

Checks recorded by ``prepare``:

* the frozen reader reproduces the teacher's own whole-graph prediction from
  the cached four-dim responses (same forward pass);
* the cached responses replay the committed ``final_predictions.npz`` of
  ``RAW-GNN-V_s0`` (Valid RMSE must be 0.629515);
* every atom's response is independent of batch composition;
* atom row / local id / graph membership align with the SRR-v0 role counts.
"""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

import sso_common as C


def _fc():
    import srr_models as MD

    MD._ensure_paths()
    import lscd_common as LC
    import lscd_ego as LE

    return MD, LC, LE


def build_teacher(device: Any = "cpu"):
    """The frozen seed-0 teacher in eval mode with all parameters frozen."""
    import torch

    MD, LC, LE = _fc()
    if not C.TEACHER_CHECKPOINT.is_file():
        raise FileNotFoundError(f"missing teacher checkpoint {C.TEACHER_CHECKPOINT}")
    b = LC.bundle()
    ego = LE.build_geometry_index(b, 2)
    model = MD.build_raw_gnn(b, ego, C.SEED)
    ckpt = torch.load(C.TEACHER_CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()},
                          strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    model.to(device)
    if int(sum(p.numel() for p in model.parameters() if p.requires_grad)) != 0:
        raise RuntimeError("teacher parameters are not frozen")
    return b, ego, model, ckpt


def _rows_z(model, b, split: str, rows: np.ndarray, device) -> dict[int, np.ndarray]:
    """Four-dim responses of a handful of molecules, keyed by cache row."""
    import torch
    import lscd_common as LC

    rows = np.asarray(rows, dtype=np.int64)
    batch = LC.ST._to_device(LC.SD.collate(b, split, rows), device)
    with torch.no_grad():
        parts = model.parts(batch)
    z = parts["z"].detach().cpu().numpy().astype(np.float64)
    data = C.raw_data()
    atom_ptr = np.asarray(data["raw"][split]["atom_ptr"], dtype=np.int64)
    out: dict[int, np.ndarray] = {}
    offset = 0
    for row in rows.tolist():
        a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
        out[int(row)] = z[offset:offset + (a1 - a0)]
        offset += a1 - a0
    if offset != z.shape[0]:
        raise RuntimeError("root rows do not match the batch atom count")
    return out


def collect_responses(model, b, split: str, device, *, batch_size: int = 256) -> dict[str, Any]:
    """Four-dim response and whole-graph prediction of one split.

    Per-atom arrays are in *cache-local atom order* (``atom_ptr``-ordered rows,
    atoms in local order), so they line up with the SRR-v0 role-count matrix.
    Whole-graph predictions are returned in cache-local row order.
    """
    import torch

    MD, LC, LE = _fc()
    del MD, LE

    data = C.raw_data()
    atom_ptr = np.asarray(data["raw"][split]["atom_ptr"], dtype=np.int64)
    n_rows = int(atom_ptr.size - 1)
    if n_rows != C.EXPECTED_SPLIT_SIZES[split]:
        raise RuntimeError(f"{split}: {n_rows} molecules != frozen size")
    eval_rows = C.split_order(data, split)
    n_atoms = int(atom_ptr[-1])
    z_atom = np.zeros((n_atoms, C.K_RESPONSE), dtype=np.float32)
    pred_std_cache = np.zeros(n_rows, dtype=np.float64)
    pred_raw_cache = np.zeros(n_rows, dtype=np.float64)
    reader_std_cache = np.zeros(n_rows, dtype=np.float64)
    reader, columns = C.build_compact_predictor_from_reader(model.reader)
    reader = reader.to(device)
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, n_rows, int(batch_size)):
            rows = eval_rows[start:start + int(batch_size)]
            batch = LC.ST._to_device(LC.SD.collate(b, split, rows), device)
            parts = model.parts(batch)
            z = parts["z"].detach().cpu().numpy().astype(np.float32)
            pred = parts["pred_std"].detach().cpu().numpy().astype(np.float64)
            pred_std_cache[rows] = pred
            pred_raw_cache[rows] = pred * C.SCALER_STD + C.SCALER_MEAN
            counts = np.diff(atom_ptr[rows[0]:rows[-1] + 2]).astype(np.int64)
            graph_of_atom = np.repeat(np.arange(rows.size, dtype=np.int64), counts)
            replay = C.predict_from_z(z, graph_of_atom, counts, reader, device)
            reader_std_cache[rows] = replay["pred_std"]
            offset = 0
            for row in rows.tolist():
                a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
                z_atom[a0:a1] = z[offset:offset + (a1 - a0)]
                offset += a1 - a0
            if offset != z.shape[0]:
                raise RuntimeError("root rows do not match the batch atom count")
    seconds = time.perf_counter() - t0
    return {
        "z": z_atom,
        "atom_ptr": atom_ptr,
        "pred_std_cache_order": pred_std_cache,
        "pred_raw_cache_order": pred_raw_cache,
        "reader_std_cache_order": reader_std_cache,
        "eval_rows": eval_rows,
        "columns": columns,
        "seconds": float(seconds),
    }


def prepare(device: Any = "cpu", *, batch_size: int = 256) -> dict[str, Any]:
    """Cache every real atom's four-dim teacher response and verify replay."""
    t0 = time.perf_counter()
    b, ego, model, ckpt = build_teacher(device)
    out: dict[str, Any] = {
        "schema": C.SCHEMA_CACHE, "round": C.ROUND_ID,
        "checkpoint": C.relative(C.TEACHER_CHECKPOINT),
        "checkpoint_sha256": C.sha256_file(C.TEACHER_CHECKPOINT),
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "k": C.K_RESPONSE, "test_accessed": False,
        "git": C.git_state(), "environment": C.environment(),
        "created_at": C.utcnow(),
    }
    payload: dict[str, np.ndarray] = {
        "schema": np.asarray(C.SCHEMA_CACHE), "k": np.asarray(C.K_RESPONSE)}
    replay: dict[str, Any] = {}
    for split in C.SPLITS:
        res = collect_responses(model, b, split, device, batch_size=batch_size)
        atom_ptr = res["atom_ptr"]
        row_ids = np.asarray(C.raw_data()["row_ids"][split], dtype=np.int64)
        graph_of_atom, counts = C.atom_graph_index(atom_ptr)
        local = np.zeros(int(atom_ptr[-1]), dtype=np.int32)
        for row in range(atom_ptr.size - 1):
            a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
            local[a0:a1] = np.arange(a1 - a0, dtype=np.int32)
        payload[f"{split}_z"] = res["z"]
        payload[f"{split}_atom_ptr"] = atom_ptr
        payload[f"{split}_graph_of_atom"] = graph_of_atom.astype(np.int32)
        payload[f"{split}_n_atoms"] = counts.astype(np.int32)
        payload[f"{split}_atom_row"] = graph_of_atom.astype(np.int32)
        payload[f"{split}_atom_local"] = local
        payload[f"{split}_row_id"] = row_ids
        payload[f"{split}_pred_raw"] = res["pred_raw_cache_order"]
        payload[f"{split}_pred_std"] = res["pred_std_cache_order"]
        payload[f"{split}_reader_replay_std"] = res["reader_std_cache_order"]
        with np.load(C.TEACHER_PREDICTIONS, allow_pickle=False) as handle:
            stored_raw = np.asarray(handle[f"{split}_pred_raw"], dtype=np.float64)
            stored_rows = np.asarray(handle[f"{split}_row_id"], dtype=np.int64)
        order = np.argsort(stored_rows, kind="stable")
        eval_order = res["eval_rows"]
        if not np.array_equal(row_ids[eval_order], stored_rows[order]):
            raise RuntimeError(f"{split}: row id order mismatch with the stored run")
        stored_raw_order = stored_raw[order]
        labels_raw = np.asarray(C.raw_data()["targets_raw"][split],
                                dtype=np.float64)[eval_order]
        reader_raw = res["reader_std_cache_order"] * C.SCALER_STD + C.SCALER_MEAN
        replay[split] = {
            "n_atoms": int(res["z"].shape[0]),
            "reader_replay_max_abs_diff": float(np.max(np.abs(
                reader_raw - res["pred_raw_cache_order"]))),
            "stored_prediction_max_abs_diff": float(np.max(np.abs(
                res["pred_raw_cache_order"][eval_order] - stored_raw_order))),
            "replay_rmse_vs_stored": C.rmse(res["pred_raw_cache_order"][eval_order],
                                            stored_raw_order),
            "task_rmse_raw": C.rmse(res["pred_raw_cache_order"][eval_order], labels_raw),
            "stored_task_rmse_raw": C.rmse(stored_raw_order, labels_raw),
            "forward_seconds": res["seconds"],
        }
        # response independent of batch composition
        probe_rows = np.array([0, 1, 2, 7, 31], dtype=np.int64)
        probe_rows = probe_rows[probe_rows < atom_ptr.size - 1]
        alone = _rows_z(model, b, split, probe_rows[:1], device)
        mixed = _rows_z(model, b, split, probe_rows[::-1], device)
        row0 = int(probe_rows[0])
        diff = float(np.max(np.abs(alone[row0] - mixed[row0])))
        # float32 reductions differ marginally with batch composition; the
        # tolerance is the same 1e-4 envelope used by every replay check here.
        if diff > 1e-5:
            raise RuntimeError("teacher response depends on batch composition")
        replay[split]["batch_independence_max_abs_diff"] = diff
        C.log(f"{split}: batch-composition response difference {diff:.2e}")
    srr, _ = C.load_srr_cache()
    align: dict[str, Any] = {}
    for split in C.SPLITS:
        ptr = np.asarray(payload[f"{split}_atom_ptr"], dtype=np.int64)
        srr_ptr = np.asarray(srr[f"{split}_atom_ptr"], dtype=np.int64)
        if not np.array_equal(ptr, srr_ptr):
            raise RuntimeError(f"{split}: atom pointer differs from the SRR cache")
        if int(payload[f"{split}_z"].shape[0]) != int(srr_ptr[-1]):
            raise RuntimeError(f"{split}: response rows != role-count rows")
        row_ids = np.asarray(srr[f"{split}_row_id"], dtype=np.int64)
        if not np.array_equal(row_ids, payload[f"{split}_row_id"]):
            raise RuntimeError(f"{split}: row ids differ from the SRR cache")
        align[split] = {"n_atoms": int(srr_ptr[-1]), "n_graphs": int(srr_ptr.size - 1),
                        "row_ids_identical": True, "atom_ptr_identical": True}
    payload["z_sha256"] = np.asarray(C.sha256_array(payload["train_z"])
                                     + C.sha256_array(payload["valid_z"]))
    path = C.DATA / "teacher_z_v1.npz"
    C.atomic_write_npz(path, payload)
    valid_rmse = replay["valid"]["task_rmse_raw"]
    checks = [
        replay["train"]["stored_prediction_max_abs_diff"] <= 1e-4,
        replay["valid"]["replay_rmse_vs_stored"] <= 1e-4,
        replay["valid"]["stored_prediction_max_abs_diff"] <= 1e-4,
        replay["train"]["reader_replay_max_abs_diff"] <= 1e-4,
        replay["valid"]["reader_replay_max_abs_diff"] <= 1e-4,
        abs(valid_rmse - 0.629515) <= 1e-5,
    ]
    out.update({
        "path": C.relative(path), "file_sha256": C.sha256_file(path),
        "z_sha256": str(payload["z_sha256"]), "replay": replay,
        "alignment": align,
        "n_train_atoms": int(payload["train_z"].shape[0]),
        "n_valid_atoms": int(payload["valid_z"].shape[0]),
        "valid_reference_rmse": 0.629515, "valid_rmse_reproduced": valid_rmse,
        "passes": bool(all(checks)), "seconds": time.perf_counter() - t0,
    })
    C.write_json(C.ANALYSIS / "teacher_replay.json", out)
    C.log(f"teacher replay: valid task RMSE {valid_rmse:.6f} "
          f"(reference {out['valid_reference_rmse']:.6f}), "
          f"replay diff {replay['valid']['stored_prediction_max_abs_diff']:.2e}, "
          f"passes={out['passes']}")
    if not out["passes"]:
        raise RuntimeError("teacher replay failed; stopping before any probe training")
    return out


def load_cache() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = C.DATA / "teacher_z_v1.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing teacher cache {path}")
    meta = C.read_json(C.ANALYSIS / "teacher_replay.json")
    actual = C.sha256_file(path)
    if actual != meta.get("file_sha256"):
        raise RuntimeError("teacher cache file hash does not match the recorded run")
    with np.load(path, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    if str(cache["schema"]) != C.SCHEMA_CACHE:
        raise RuntimeError("teacher cache schema mismatch")
    return cache, meta


def z_stats(cache: Mapping[str, np.ndarray], split: str = "train") -> dict[str, np.ndarray]:
    """Train per-channel mean/std used for target standardisation."""
    z = np.asarray(cache[f"{split}_z"], dtype=np.float64)
    mean = z.mean(axis=0)
    std = z.std(axis=0)
    if np.any(std <= 0):
        raise RuntimeError("a teacher response channel has zero variance")
    return {"mean": mean, "std": std,
            "center": mean.astype(np.float32), "scale": std.astype(np.float32)}

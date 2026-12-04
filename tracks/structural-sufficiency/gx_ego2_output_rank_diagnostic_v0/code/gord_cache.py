"""Frozen GX-EGO2 root-state cache.

The encoder is the committed ``GX_EGO2_s0/checkpoint_final.pt`` (5-layer GINE on
the induced radius-2 ego of every real root atom, inherited ``CommonReader``).
It is loaded bit-for-bit, put in ``eval()`` mode, all parameters and buffers are
frozen (``requires_grad=False``), and it is only ever called under
``torch.no_grad()``.  BatchNorm running statistics are therefore never updated.

For every real atom ``v`` of every molecule the cached tensor is the root state

    h_v = GX-EGO2(S_v) in R^128

in the original atom order, plus the atom -> graph map, the per-graph global
descriptor row, the graph sizes, labels and row identities.  All experiments
share this single cache.

Family B additionally caches the per-graph sum ``sum_v h_v`` (float64
accumulation then stored as float64).  The training loop may use the pooled sum
because a linear map commutes with summation; the *reported* Family B
predictions are always recomputed by the definitional node-level path and the
two are cross-checked.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

import gord_common as C
import gord_data as D

_TORCH = None


def torch():
    global _TORCH
    if _TORCH is None:
        import torch as _t

        _TORCH = _t
    return _TORCH


# ---------------------------------------------------------------------------
# frozen encoder
# ---------------------------------------------------------------------------


def load_frozen_encoder(b):
    """``GX-EGO2`` with the committed final checkpoint, in frozen eval mode."""
    import seb_models as SM

    model = SM.build_gx_ego2(b)
    ckpt = torch().load(str(C.GX_CHECKPOINT), map_location="cpu", weights_only=False)
    if ckpt.get("unit") != "GX-EGO2-s0":
        raise RuntimeError(f"unexpected checkpoint unit {ckpt.get('unit')!r}")
    state = ckpt["model_state"]
    missing = set(model.state_dict()) - set(state)
    extra = set(state) - set(model.state_dict())
    if missing or extra:
        raise RuntimeError(f"checkpoint key mismatch: missing={sorted(missing)} extra={sorted(extra)}")
    model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)
    loaded = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if C.sha256_state(loaded) != C.sha256_state(state):
        raise RuntimeError("loaded encoder state differs from the checkpoint state")
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    if any(param.requires_grad for param in model.parameters()):
        raise RuntimeError("encoder is not fully frozen")
    if model.training:
        raise RuntimeError("encoder is not in eval mode")
    return model, ckpt


def encoder_state(model) -> dict[str, Any]:
    """Parameters + buffers of the encoder (everything outside ``reader.``)."""
    state = model.state_dict()
    enc = {k: v for k, v in state.items() if not k.startswith("reader.")}
    return {
        "sha256": C.sha256_state(enc),
        "n_tensors": len(enc),
        "n_parameters": int(sum(p.numel() for p in model.parameters() if not p.requires_grad or True)),
        "encoder_parameters": int(sum(p.numel() for n, p in model.named_parameters() if not n.startswith("reader."))),
        "reader_parameters": int(sum(p.numel() for n, p in model.named_parameters() if n.startswith("reader."))),
        "training_mode": bool(model.training),
        "bn_running_mean_sha256": C.sha256_state(
            {k: v for k, v in enc.items() if k.endswith("running_mean") or k.endswith("running_var")}
        ),
    }


# ---------------------------------------------------------------------------
# the cache
# ---------------------------------------------------------------------------


def encode_split(model, b, split: str, *, batch_graphs: int = 64) -> tuple[np.ndarray, dict[str, Any]]:
    """Root states of one split in original atom order (eval, no grad)."""
    t = torch()
    sd = D.split_arrays(b, split)
    out = np.zeros((sd.n_atoms, C.HIDDEN), dtype=np.float32)
    t0 = time.perf_counter()
    written = 0
    for start in range(0, sd.n_graphs, int(batch_graphs)):
        rows = np.arange(start, min(start + int(batch_graphs), sd.n_graphs), dtype=np.int64)
        batch = to_device(C.SD.collate(b, split, rows), next(model.parameters()).device)
        with t.no_grad():
            h = model.encode(batch)
        h = h.detach().cpu().numpy().astype(np.float32)
        n_rows = int(sd.n_atom[rows].sum())
        if h.shape != (n_rows, C.HIDDEN):
            raise RuntimeError(f"{split}: root states {h.shape} != {(n_rows, C.HIDDEN)}")
        if not np.isfinite(h).all():
            raise RuntimeError(f"{split}: non-finite root state")
        out[written:written + n_rows] = h
        written += n_rows
    if written != sd.n_atoms:
        raise RuntimeError(f"{split}: wrote {written} rows, expected {sd.n_atoms}")
    report = {
        "split": split,
        "n_graphs": sd.n_graphs,
        "n_atoms": sd.n_atoms,
        "seconds": time.perf_counter() - t0,
        "root_state_sha256": C.sha256_array(out),
        "root_state_mean": float(out.mean()),
        "root_state_std": float(out.std()),
        "root_state_abs_max": float(np.abs(out).max()),
    }
    return out, report


def to_device(batch: Mapping[str, Any], device) -> dict[str, Any]:
    """Move every tensor of an inherited collate batch to the compute device."""
    return {key: (value.to(device) if hasattr(value, "to") else value)
            for key, value in batch.items()}


def pooled_sums(root: np.ndarray, graph_ptr: np.ndarray) -> np.ndarray:
    """Per-graph ``sum_v h_v`` (float64 accumulate, float64 result)."""
    sums = np.add.reduceat(np.asarray(root, dtype=np.float64), graph_ptr[:-1], axis=0)
    return np.ascontiguousarray(sums)


def build_cache(b, model, *, splits: Sequence[str] = C.SPLITS) -> dict[str, Any]:
    """Encode both splits and persist the shared cache + manifest."""
    payload: dict[str, np.ndarray] = {}
    reports: dict[str, Any] = {}
    arrays = {split: D.split_arrays(b, split) for split in splits}
    for split in splits:
        root, report = encode_split(model, b, split)
        sd = arrays[split]
        payload[f"{split}_root"] = root
        payload[f"{split}_root_sum"] = pooled_sums(root, sd.graph_ptr).astype(np.float64)
        payload[f"{split}_atom_graph"] = sd.atom_graph.astype(np.int32)
        payload[f"{split}_graph_ptr"] = sd.graph_ptr.astype(np.int64)
        payload[f"{split}_global"] = sd.global_feat.astype(np.float32)
        payload[f"{split}_n_atom"] = sd.n_atom.astype(np.int64)
        payload[f"{split}_y_std"] = sd.y_std.astype(np.float32)
        payload[f"{split}_y_raw"] = sd.y_raw.astype(np.float64)
        payload[f"{split}_row_ids"] = sd.row_ids.astype(np.int64)
        payload[f"{split}_eval_rows"] = sd.eval_rows.astype(np.int64)
        reports[split] = report
    C.atomic_write_npz(C.CACHE_PATH, payload)
    manifest = {
        "schema": C.SCHEMA_CACHE,
        "created_at": C.utcnow(),
        "path": str(C.CACHE_PATH.relative_to(C.REPO)),
        "sha256": C.sha256_file(C.CACHE_PATH),
        "checkpoint": {
            "path": str(C.GX_CHECKPOINT.relative_to(C.REPO)),
            "sha256": C.sha256_file(C.GX_CHECKPOINT),
            "unit": "GX-EGO2-s0",
            "epoch": 360,
        },
        "encoder": encoder_state(model),
        "encoder_state_sha256": C.sha256_state(model.state_dict()),
        "hidden": C.HIDDEN,
        "splits": reports,
        "test_accessed": False,
    }
    C.write_json(C.CACHE_MANIFEST, manifest)
    return {"manifest": manifest, "arrays": payload}


def load_cache() -> dict[str, np.ndarray]:
    if not C.CACHE_PATH.is_file():
        raise FileNotFoundError(f"root-state cache missing: {C.CACHE_PATH} (run gord_run.py cache)")
    with np.load(C.CACHE_PATH, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


class RootCache:
    """In-memory view of the cached root states.

    The large per-split tensors are moved to the compute device once; only the
    small per-batch index arrays are built on the CPU and transferred.
    """

    def __init__(self, arrays: Mapping[str, np.ndarray]) -> None:
        self.arrays = dict(arrays)
        self.splits = {split: D.SplitData(
            split=split,
            n_graphs=int(self.arrays[f"{split}_n_atom"].size),
            n_atoms=int(self.arrays[f"{split}_root"].shape[0]),
            graph_ptr=self.arrays[f"{split}_graph_ptr"],
            atom_graph=self.arrays[f"{split}_atom_graph"].astype(np.int64),
            global_feat=self.arrays[f"{split}_global"],
            n_atom=self.arrays[f"{split}_n_atom"],
            y_std=self.arrays[f"{split}_y_std"],
            y_raw=self.arrays[f"{split}_y_raw"],
            row_ids=self.arrays[f"{split}_row_ids"],
            eval_rows=self.arrays[f"{split}_eval_rows"],
        ) for split in C.SPLITS}
        self._device: dict[tuple[str, str], dict[str, Any]] = {}

    def root(self, split: str) -> np.ndarray:
        return self.arrays[f"{split}_root"]

    def root_sum(self, split: str) -> np.ndarray:
        return self.arrays[f"{split}_root_sum"]

    def device_tensors(self, split: str, device) -> dict[str, Any]:
        t = torch()
        key = (split, str(device))
        cached = self._device.get(key)
        if cached is None:
            cached = {
                "root": t.as_tensor(self.root(split), dtype=t.float32, device=device),
                "root_sum": t.as_tensor(self.root_sum(split), dtype=t.float32, device=device),
                "global": t.as_tensor(self.splits[split].global_feat, dtype=t.float32, device=device),
            }
            self._device[key] = cached
        return cached

    def batch(self, split: str, rows: Sequence[int], device=None) -> dict[str, Any]:
        """Readout batch: cached states, atom map, global rows, graph count."""
        t = torch()
        sd = self.splits[split]
        base = sd.batch(rows)
        dev = self.device_tensors(split, device)
        idx = t.as_tensor(base["atom_idx"], dtype=t.long, device=device)
        return {
            "h": dev["root"].index_select(0, idx),
            "atom_batch": t.as_tensor(base["atom_batch"], dtype=t.long, device=device),
            "global": dev["global"].index_select(0, t.as_tensor(base["rows"], dtype=t.long, device=device)),
            "n_graphs": int(base["n_graphs"]),
            "rows": base["rows"],
        }

    def pooled_batch(self, split: str, rows: Sequence[int], device=None) -> dict[str, Any]:
        """Family B training batch: per-graph sums instead of per-atom rows."""
        t = torch()
        rows = np.asarray(rows, dtype=np.int64)
        dev = self.device_tensors(split, device)
        return {
            "S": dev["root_sum"].index_select(0, t.as_tensor(rows, dtype=t.long, device=device)),
            "n_graphs": int(rows.size),
            "rows": rows,
        }

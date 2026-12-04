"""Frozen asset verification and cache-backed split data.

Only the whitelisted frozen arrays are materialised.  The dense ``*_x`` array
inside the SRR-v0 cache is never touched (the CSR arrays carry the same
information); Official Test keys are rejected before any array is read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import torch

import nl_common as C

_NEEDED_CACHE_KEYS = tuple(
    f"{split}_{name}"
    for split in C.SPLITS
    for name in ("atom_ptr", "x_csr_ptr", "x_csr_col", "x_csr_val", "b",
                 "n_atoms", "row_id", "target_raw", "y_std",
                 "cat_ptr", "cat_id", "cat_n")
)


def verify_assets() -> dict[str, Any]:
    """Verify every frozen input by SHA-256 and structural identity."""
    out: dict[str, Any] = {"checks": {}, "passes": True}

    def add(name: str, detail: Any, ok: bool) -> None:
        out["checks"][name] = {"detail": detail, "passes": bool(ok)}
        if not ok:
            out["passes"] = False

    iso = C.sha256_file(C.ISOLATED_CACHE)
    add("isolated_cache_sha256", iso, iso == C.EXPECTED["isolated_cache"])

    with np.load(C.ISOLATED_CACHE, allow_pickle=False) as handle:
        keys = list(handle.files)
        bad = sorted(k for k in keys if "test" in k.lower())
        add("isolated_cache_has_no_test_keys", bad, not bad)
        splits = tuple(str(x) for x in handle["split_names"].tolist())
        add("isolated_cache_splits", splits, splits == C.SPLITS)
        sizes = {split: int(handle[f"row_ids_{split}"].size) for split in C.SPLITS}
        atoms = {split: int(handle[f"raw_{split}_atom_ptr"][-1]) for split in C.SPLITS}
        add("isolated_split_sizes", sizes, sizes == C.EXPECTED_SPLIT_SIZES)
        add("isolated_atom_totals", atoms, atoms == C.EXPECTED_ATOMS)

    srr_cache = C.sha256_file(C.SRR_CACHE)
    add("srr_cache_v1_sha256", srr_cache, srr_cache == C.EXPECTED["srr_cache_v1"])
    manifest = C.read_json(C.SRR_CACHE_MANIFEST)
    add("srr_manifest_cache_sha256",
        {"manifest": manifest["cache"]["sha256"], "actual": srr_cache},
        manifest["cache"]["sha256"] == srr_cache)
    add("srr_manifest_isolated_sha256",
        manifest.get("isolated_cache_sha256"),
        manifest.get("isolated_cache_sha256") == C.EXPECTED["isolated_cache"])

    dict_npz = C.sha256_file(C.SRR_DICTIONARY)
    add("srr_dictionary_npz_sha256", dict_npz, dict_npz == C.EXPECTED["srr_dictionary_npz"])
    dict_json = C.read_json(C.SRR_DICTIONARY_JSON)
    add("srr_dictionary_content_sha256",
        {"json": dict_json.get("content_sha256")},
        dict_json.get("content_sha256") == C.EXPECTED["srr_dictionary_content"])
    add("srr_dictionary_role_sha256",
        {"json": dict_json.get("role_sha256")},
        dict_json.get("role_sha256") == C.EXPECTED["srr_dictionary_role"])
    add("srr_dictionary_n_roles", dict_json.get("n_roles"), dict_json.get("n_roles") == C.N_ROLES)

    # independent recomputation of the content / role hashes from the npz
    C.ensure_srr_path()
    import srr_dict as SD

    dictionary, meta = SD.load(C.SRR_DICTIONARY)
    add("srr_dictionary_recomputed",
        {"content_sha256": dictionary.content_sha256,
         "role_sha256": dictionary.role_sha256,
         "n_roles": dictionary.n_roles,
         "n_types": dictionary.n_types},
        dictionary.content_sha256 == C.EXPECTED["srr_dictionary_content"]
        and dictionary.role_sha256 == C.EXPECTED["srr_dictionary_role"]
        and int(dictionary.n_roles) == C.N_ROLES)
    add("srr_dictionary_json_file_match", meta.get("sha256"), meta.get("sha256") == dict_npz)

    with np.load(C.SRR_CACHE, allow_pickle=False) as handle:
        add("srr_cache_schema", str(handle["schema"]), str(handle["schema"]) == "srr-cache-v1")
        add("srr_cache_dictionary_sha256", str(handle["dictionary_sha256"]),
            str(handle["dictionary_sha256"]) == C.EXPECTED["srr_dictionary_content"])
        add("srr_cache_role_sha256", str(handle["role_sha256"]),
            str(handle["role_sha256"]) == C.EXPECTED["srr_dictionary_role"])
        p = int(handle["train_b"].shape[1])
        add("srr_cache_n_roles", p, p == C.N_ROLES)
        missing = [k for k in _NEEDED_CACHE_KEYS if k not in set(handle.files)]
        add("srr_cache_required_arrays", missing, not missing)
        bad = sorted(k for k in handle.files if "test" in k.lower())
        add("srr_cache_has_no_test_keys", bad, not bad)

    out["hashes"] = {
        "isolated_cache": iso,
        "srr_cache_v1": srr_cache,
        "srr_dictionary_npz": dict_npz,
        "srr_dictionary_content": dictionary.content_sha256,
        "srr_dictionary_role": dictionary.role_sha256,
    }
    out["test_accessed"] = False
    out["teacher_accessed"] = False
    return out


def load_cache_arrays() -> dict[str, np.ndarray]:
    """Load only the CSR-role-count arrays needed by this round."""
    with np.load(C.SRR_CACHE, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in _NEEDED_CACHE_KEYS}
    for split in C.SPLITS:
        if int(cache[f"{split}_b"].shape[1]) != C.N_ROLES:
            raise RuntimeError("role width mismatch")
        if int(cache[f"{split}_n_atoms"].size) != C.EXPECTED_SPLIT_SIZES[split]:
            raise RuntimeError("split size mismatch")
    return cache


def load_perm_arrays(verify: bool = True) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not C.PERM_CACHE.is_file() or not C.PERM_MANIFEST.is_file():
        raise FileNotFoundError("perm cache missing; run the prep stage first")
    manifest = C.read_json(C.PERM_MANIFEST)
    actual = C.sha256_file(C.PERM_CACHE)
    if verify:
        if actual != manifest["cache"]["sha256"]:
            raise RuntimeError("perm cache file hash mismatch")
        if manifest.get("seed") != C.PERM_SEED:
            raise RuntimeError("perm cache seed mismatch")
        if manifest.get("isolated_cache_sha256") != C.EXPECTED["isolated_cache"]:
            raise RuntimeError("perm cache isolated input mismatch")
        if manifest.get("x_source_sha256") != C.EXPECTED["srr_cache_v1"]:
            raise RuntimeError("perm cache X source mismatch")
    with np.load(C.PERM_CACHE, allow_pickle=False) as handle:
        arrays = {key: np.asarray(handle[key]) for key in handle.files
                  if key not in ("schema", "seed")}
        schema = str(handle["schema"])
    if verify and schema != C.SCHEMA_PERM:
        raise RuntimeError("perm cache schema mismatch")
    if verify:
        for key, value in manifest.get("array_sha256", {}).items():
            if key not in arrays or C.sha256_array(arrays[key]) != value:
                raise RuntimeError(f"perm cache array hash mismatch: {key}")
    return arrays, {"manifest": manifest, "sha256": actual}


def graph_b_from_csr(ptr: np.ndarray, col: np.ndarray, val: np.ndarray,
                     atom_ptr: np.ndarray, n_graphs: int, p: int) -> np.ndarray:
    """Exact per-graph role totals from CSR rows (atoms are graph-contiguous)."""
    n_atoms = int(ptr.size - 1)
    x = sp.csr_matrix((np.asarray(val, dtype=np.int64), np.asarray(col, dtype=np.int64),
                       np.asarray(ptr, dtype=np.int64)), shape=(n_atoms, int(p)))
    atom_ptr = np.asarray(atom_ptr, dtype=np.int64)
    graph_of_atom = np.repeat(np.arange(int(n_graphs), dtype=np.int64), np.diff(atom_ptr))
    indicator = sp.csr_matrix((np.ones(n_atoms, dtype=np.int64),
                               (graph_of_atom, np.arange(n_atoms, dtype=np.int64))),
                              shape=(int(n_graphs), n_atoms))
    out = np.asarray((indicator @ x).todense(), dtype=np.int64)
    if out.shape != (int(n_graphs), int(p)):
        raise RuntimeError("graph b reconstruction shape mismatch")
    return out


def assemble_batch(atom_ptr: np.ndarray, csr_ptr: np.ndarray, csr_col: np.ndarray,
                   csr_val: np.ndarray, p: int,
                   rows: Sequence[int] | np.ndarray) -> dict[str, Any]:
    """Vectorised assembly of a molecule batch into one CSR/COO block."""
    rows = np.asarray(rows, dtype=np.int64).reshape(-1)
    a0 = np.asarray(atom_ptr, dtype=np.int64)[rows]
    counts = np.asarray(atom_ptr, dtype=np.int64)[rows + 1] - a0
    total_atoms = int(counts.sum())
    offsets = np.cumsum(counts) - counts
    flat_atom = np.repeat(a0, counts) + (
        np.arange(total_atoms, dtype=np.int64) - np.repeat(offsets, counts))
    lengths = csr_ptr[flat_atom + 1] - csr_ptr[flat_atom]
    nnz = int(lengths.sum())
    starts = np.repeat(csr_ptr[flat_atom], lengths)
    within = np.arange(nnz, dtype=np.int64) - np.repeat(np.cumsum(lengths) - lengths, lengths)
    take = starts + within
    return {
        "row": np.repeat(np.arange(total_atoms, dtype=np.int64), lengths),
        "col": np.asarray(csr_col)[take].astype(np.int64),
        "val": np.asarray(csr_val)[take],
        "atom_graph": np.repeat(np.arange(rows.size, dtype=np.int64), counts),
        "n_atoms": total_atoms,
        "nnz": nnz,
    }


class SplitData:
    """One split of the frozen role-count matrix, dense-free (CSR backed)."""

    def __init__(self, cache: Mapping[str, np.ndarray], split: str,
                 variant: str = "orig", perm_arrays: Mapping[str, np.ndarray] | None = None,
                 transform: str = "raw") -> None:
        if split not in C.SPLITS:
            raise PermissionError(f"split {split} outside the frozen set")
        if variant not in ("orig", "perm"):
            raise KeyError(variant)
        self.split = split
        self.variant = variant
        self.transform = transform
        self.atom_ptr = np.asarray(cache[f"{split}_atom_ptr"], dtype=np.int64)
        self.n_atoms_int = np.asarray(cache[f"{split}_n_atoms"], dtype=np.int64)
        self.b = np.asarray(cache[f"{split}_b"], dtype=np.float32)
        self.n = self.n_atoms_int.astype(np.float32)
        self.y_raw = np.asarray(cache[f"{split}_target_raw"], dtype=np.float64)
        self.y_std = np.asarray(cache[f"{split}_y_std"], dtype=np.float32)
        self.row_id = np.asarray(cache[f"{split}_row_id"], dtype=np.int64)
        self.n_graphs = int(self.b.shape[0])
        self.p = int(self.b.shape[1])
        if variant == "orig":
            self.csr_ptr = np.asarray(cache[f"{split}_x_csr_ptr"], dtype=np.int64)
            self.csr_col = np.asarray(cache[f"{split}_x_csr_col"], dtype=np.int64)
            raw_val = np.asarray(cache[f"{split}_x_csr_val"])
        else:
            if perm_arrays is None:
                raise RuntimeError("permuted split requires the perm cache")
            self.csr_ptr = np.asarray(perm_arrays[f"{split}_x_csr_ptr"], dtype=np.int64)
            self.csr_col = np.asarray(perm_arrays[f"{split}_x_csr_col"], dtype=np.int64)
            raw_val = np.asarray(perm_arrays[f"{split}_x_csr_val"])
        if self.csr_ptr.size != int(self.atom_ptr[-1]) + 1:
            raise RuntimeError("CSR pointer length mismatch")
        if transform == "raw":
            values = raw_val.astype(np.float32)
        elif transform == "log1p":
            values = np.log1p(raw_val.astype(np.float32))
        else:
            raise KeyError(transform)
        self.csr_val = np.ascontiguousarray(values, dtype=np.float32)
        self.eval_order = np.argsort(self.row_id, kind="stable")
        if self.n_graphs != C.EXPECTED_SPLIT_SIZES[split]:
            raise RuntimeError("split size mismatch")

    # -- batch assembly ---------------------------------------------------
    def make_batch(self, rows: Sequence[int] | np.ndarray, device,
                   *, need_x: bool = True) -> dict[str, Any]:
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        out: dict[str, Any] = {
            "b": torch.as_tensor(self.b[rows], dtype=torch.float32, device=device),
            "n": torch.as_tensor(self.n[rows], dtype=torch.float32, device=device),
            "y": torch.as_tensor(self.y_std[rows], dtype=torch.float32, device=device),
        }
        if not need_x:
            return out
        packed = assemble_batch(self.atom_ptr, self.csr_ptr, self.csr_col,
                                self.csr_val, self.p, rows)
        indices = torch.from_numpy(np.stack([packed["row"], packed["col"]], axis=0))
        values = torch.from_numpy(np.ascontiguousarray(packed["val"], dtype=np.float32))
        x = torch.sparse_coo_tensor(indices, values,
                                    size=(int(packed["n_atoms"]), self.p), device=device)
        out["x"] = x
        out["atom_graph"] = torch.as_tensor(packed["atom_graph"], device=device)
        out["n_batch_atoms"] = int(packed["n_atoms"])
        out["n_batch_nnz"] = int(packed["nnz"])
        return out


def load_split(cache: Mapping[str, np.ndarray], split: str, variant: str,
               transform: str, perm_arrays: Mapping[str, np.ndarray] | None = None) -> SplitData:
    return SplitData(cache, split, variant=variant, perm_arrays=perm_arrays,
                     transform=transform)


def predict(model, data: SplitData, device, *, batch_size: int = C.EVAL_BATCH_SIZE,
            rows: np.ndarray | None = None) -> dict[str, Any]:
    order = data.eval_order if rows is None else np.asarray(rows, dtype=np.int64)
    was_training = model.training
    model.eval()
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, int(order.size), int(batch_size)):
            chunk = order[start:start + int(batch_size)]
            batch = data.make_batch(chunk, device, need_x=True)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    if was_training:
        model.train()
    pred_std = np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)
    y_raw = data.y_raw[order]
    pred_raw = pred_std * C.SCALER_STD + C.SCALER_MEAN
    return {
        "split": data.split, "rows": order, "row_id": data.row_id[order],
        "y_raw": y_raw.astype(np.float64), "pred_std": pred_std,
        "pred_raw": pred_raw, "rmse_raw": C.rmse(pred_raw, y_raw),
        "mae_raw": C.mae(pred_raw, y_raw), "n_rows": int(order.size),
    }


def prediction_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_id"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }

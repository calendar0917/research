"""Frozen constants, identities and IO for ``shared_slot_operator_pilot_v0``.

This round is a lightweight exploratory probe, not a benchmark.  It reads the
already committed SRR-v0 RAW cache, the frozen 501-type dictionary / 1,018-dim
role counts (``structure_role_response_v0``), the RAW-GNN-V seed-0 final
checkpoint and the isolated MolLipo Train/Valid cache.  Official Test is never
constructed, read or evaluated.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "shared_slot_operator_pilot_v0"
PROTOCOL_ID = "sso-pilot-v0"
SCHEMA_CACHE = "sso-teacher-cache-v1"
SCHEMA_SHARED = "sso-shared-all-cache-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"
FIGURES = ROUND / "figures"

SRR = TRACK / "structure_role_response_v0"
SRR_CODE = SRR / "code"
SRR_CACHE = SRR / "data" / "cache_v1.npz"
SRR_MANIFEST = SRR / "data" / "cache_manifest.json"
SRR_DICTIONARY = SRR / "data" / "dictionary_v1.npz"
TEACHER_DIR = SRR / "results" / "RAW-GNN-V_s0"
TEACHER_CHECKPOINT = TEACHER_DIR / "checkpoint_final.pt"
TEACHER_PREDICTIONS = TEACHER_DIR / "final_predictions.npz"

for _p in (str(SRR_CODE),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import srr_common as SC  # noqa: E402
import srr_enum as SE  # noqa: E402
import srr_graph as SG  # noqa: E402

DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
EXPECTED_ROOT_ATOMS = {"train": 90514, "valid": 11467}
EXPECTED_ISOLATED_SHA256 = SC.EXPECTED_ISOLATED_SHA256
SCALER_MEAN = SC.SCALER_MEAN
SCALER_STD = SC.SCALER_STD

K_RESPONSE = 4
ROLE_COUNT_DIM = 1018
RANK = 16
K_SIZES: tuple[int, ...] = (1, 2, 3, 4, 5)
NODE_ATTR_DIM = 28
ATOM_TYPE_DIM = 16
CHARGE_DIM = 6
H_DIM = 6
BOND_DIM = 5
NODE_BASE = SC.NODE_BASE                     # 576 atom-label ids
BOND_CLASSES = 5
NODE_ONE_HOT_SCALE = 1.0 / np.sqrt(3.0)

SEED = 0
EPOCHS = 30
ROOT_BATCH = 2048
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
MLP_WIDTH = 128

#: SMILES-free, whitelist-only input identities (no Global, no derived stats)
FORBIDDEN_INPUTS = ("global", "degree", "ring", "path", "distance_descriptor",
                    "molecule_id", "atom_index", "label", "stereo")

BUDGET = {
    "cpu_prepare_target_minutes": 15.0,
    "cpu_prepare_hard_minutes": 25.0,
    "gpu_target_a100_hours": 0.15,
    "gpu_hard_a100_hours": 0.30,
    "timing_precheck_epochs": 2,
}


# ---------------------------------------------------------------------------
# hashing / IO (identical semantics to the inherited rounds)
# ---------------------------------------------------------------------------

sha256_file = SC.sha256_file
sha256_bytes = SC.sha256_bytes
sha256_text = SC.sha256_text
sha256_array = SC.sha256_array
sha256_state = SC.sha256_state
sha256_json = SC.sha256_json
read_json = SC.read_json
write_json = SC.write_json
atomic_write_text = SC.atomic_write_text
atomic_write_npz = SC.atomic_write_npz
utcnow = SC.utcnow
rmse = SC.rmse
log = SC.log


def relative(path: Any) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def git_state() -> dict[str, Any]:
    return SC.git_state()


def environment() -> dict[str, Any]:
    return SC.environment()


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for path in sorted(TESTS.glob("*.py")):
        out[f"tests/{path.name}"] = sha256_file(path)
    out["PROTOCOL.md"] = sha256_file(ROUND / "PROTOCOL.md")
    out["configs/experiment.yaml"] = sha256_file(CONFIGS / "experiment.yaml")
    return out


# ---------------------------------------------------------------------------
# frozen inputs
# ---------------------------------------------------------------------------


def raw_data() -> dict[str, Any]:
    """Isolated MolLipo Train/Valid cache (raw whitelist arrays only)."""
    return SC.raw_cached()


def split_order(data: Mapping[str, Any], split: str) -> np.ndarray:
    return SC.split_order(data, split)


def load_srr_cache() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if not SRR_CACHE.is_file():
        raise FileNotFoundError(f"missing SRR-v0 cache {SRR_CACHE}")
    manifest = read_json(SRR_MANIFEST)
    actual = sha256_file(SRR_CACHE)
    if actual != manifest["cache"]["sha256"]:
        raise RuntimeError(f"SRR cache hash mismatch: {actual}")
    with np.load(SRR_CACHE, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    if str(cache["schema"]) != SC.SCHEMA_CACHE:
        raise RuntimeError("SRR cache schema mismatch")
    return cache, manifest


def split_cache(cache: Mapping[str, np.ndarray], split: str) -> dict[str, np.ndarray]:
    prefix = f"{split}_"
    return {key[len(prefix):]: value for key, value in cache.items()
            if key.startswith(prefix)}


def atom_graph_index(atom_ptr: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """(graph id per atom, atom count per graph) from a split atom pointer."""
    ptr = np.asarray(atom_ptr, dtype=np.int64)
    n_graphs = int(ptr.size - 1)
    counts = np.diff(ptr).astype(np.int64)
    graph_of_atom = np.repeat(np.arange(n_graphs, dtype=np.int64), counts)
    return graph_of_atom, counts


def global_offsets(cache: Mapping[str, np.ndarray]) -> dict[str, int]:
    out = {"train": 0}
    out["valid"] = int(np.asarray(cache["train_atom_ptr"])[-1])
    return out


# ---------------------------------------------------------------------------
# teacher response arithmetic shared by all probes
# ---------------------------------------------------------------------------


def teacher_graph_moments(z: np.ndarray, graph_of_atom: np.ndarray,
                          counts: np.ndarray) -> dict[str, np.ndarray]:
    """S, M, V = sum, mean, mean-of-squares of the four response channels."""
    z = np.asarray(z, dtype=np.float64)
    n_graphs = int(counts.size)
    s = np.zeros((n_graphs, K_RESPONSE), dtype=np.float64)
    for c in range(K_RESPONSE):
        s[:, c] = np.bincount(graph_of_atom, weights=z[:, c], minlength=n_graphs)
    n = counts.astype(np.float64)
    m = s / np.maximum(n, 1.0)[:, None]
    vs = np.zeros_like(s)
    for c in range(K_RESPONSE):
        vs[:, c] = np.bincount(graph_of_atom, weights=z[:, c] * z[:, c],
                               minlength=n_graphs)
    v = vs / np.maximum(n, 1.0)[:, None]
    t = np.stack([n, np.log1p(n)], axis=1)
    return {"S": s, "M": m, "V": v, "T": t, "n": n}


def build_compact_predictor_from_reader(reader) -> Any:
    """Extract the 14-column SN-V predictor from a frozen CommonReader."""
    import torch.nn as nn

    columns = np.asarray(list(range(0, 4)) + list(range(128, 132))
                         + list(range(256, 260)) + [554, 555], dtype=np.int64)
    old = reader.predictor
    new = nn.Sequential(
        nn.Linear(14, int(old[0].weight.shape[0])),
        nn.SiLU(),
        nn.Dropout(float(old[2].p)),
        nn.Linear(int(old[3].weight.shape[1]), 1),
    )
    import torch

    with torch.no_grad():
        new[0].weight.copy_(old[0].weight[:, torch.as_tensor(columns)])
        new[0].bias.copy_(old[0].bias)
        new[3].weight.copy_(old[3].weight)
        new[3].bias.copy_(old[3].bias)
    new.eval()
    return new, columns


def predict_from_z(z: np.ndarray, graph_of_atom: np.ndarray, counts: np.ndarray,
                   predictor, device="cpu") -> dict[str, np.ndarray]:
    """Frozen-reader whole-graph prediction from per-atom four-dim responses."""
    import torch

    moments = teacher_graph_moments(z, graph_of_atom, counts)
    n = moments["n"]
    features = np.concatenate([moments["S"], moments["M"], moments["V"],
                               np.stack([n, np.log1p(n)], axis=1)], axis=1)
    with torch.no_grad():
        pred_std = predictor(torch.as_tensor(features, dtype=torch.float32,
                                             device=device)).view(-1)
    pred_std = pred_std.detach().cpu().numpy().astype(np.float64)
    return {"pred_std": pred_std, "pred_raw": pred_std * SCALER_STD + SCALER_MEAN,
            "features": features, "S": moments["S"], "M": moments["M"],
            "V": moments["V"], "n": n}

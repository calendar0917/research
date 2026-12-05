"""Shared plumbing for ``quadratic-structural-response-pilot-v0``.

Every scientific choice is frozen in ``PROTOCOL.md`` and ``configs/qsr.json``.
This module only holds paths, pins, IO, hashing, metrics, statistics and the
LR schedule.  All frozen historical modules are imported through ``r2_common``
(which pins their sha256) and never written.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROUND_DIR = CODE_DIR.parent
TRACK_DIR = ROUND_DIR.parent
REPO_ROOT = TRACK_DIR.parents[1]
STRUCT = REPO_ROOT / "tracks" / "structural-sufficiency"

R2_ROUND = STRUCT / "r2_sentence_replication_v1"
R2_CODE = R2_ROUND / "code"
if str(R2_CODE) not in sys.path:
    sys.path.insert(0, str(R2_CODE))

import r2_common as RC  # noqa: E402  (pins and imports the frozen GWIC-v0 modules)
import r2_data as RD  # noqa: E402,F401  (label-safe data layer, frozen)
import gwic_common as GC  # noqa: E402  (frozen)
import gwic_data as GD  # noqa: E402,F401
import gwic_model as GM  # noqa: E402,F401
import gwic_structure as GS  # noqa: E402,F401
import gwic_tensor as GT  # noqa: E402,F401

CONFIG_PATH = ROUND_DIR / "configs" / "qsr.json"
RESULTS_DIR = ROUND_DIR / "results"
ANALYSIS_DIR = ROUND_DIR / "analysis"

#: frozen real-edit catalogue (read-only)
CATALOGUE_ROUND = STRUCT / "response_dictionary_task_transfer_s0_v1"
CATALOGUE_DIR = CATALOGUE_ROUND / "analysis" / "structure"
CATALOGUE = CATALOGUE_DIR / "catalogue_pairs.csv"
CATALOGUE_SHA256 = "64186ac5397e7cfca635f7aa620a5fe3fd60df65e750a2bbae0ccfb14ec14bcc"
COMPONENTS_CSV = CATALOGUE_DIR / "components.csv"
COMPONENTS_SHA256 = "aa280a961d9a1cd148251e58efb9f8d1b4a336f9035dcc8dc1c5e68fa0bc853e"
CORE_TABLE = CATALOGUE_DIR / "core_table.csv"
CORE_TABLE_SHA256 = "7053408bee1bcd088a74641fa8f9a38db292325f3eb7cf5738b0fe73b47beaf9"
RESPONSE_SUPPORT = (
    STRUCT / "structural_response_route_clarification_8h_v0" / "analysis" / "support.json")
RESPONSE_SUPPORT_SHA256 = (
    "992526cc7148b4badd4d17e432246f1ee2ef8435bdece64d0c8a58a7d7cdaf0f")
CATALOGUE_SUPPORT = CATALOGUE_DIR / "support.json"
CATALOGUE_SUPPORT_SHA256 = (
    "858e657377c6d3899d74ac015dc4f8a095de8b45071b21f760aa5eb7260f7d5a")

D0_SPLIT_FILE_SHA256 = RC.D0_FILE_SHA256
D0_IDENTITY = RC.D0_IDENTITY
D0_FIT_ROWS_SHA256 = RC.D0_FIT_ROWS_SHA256
D0_EVAL_ROWS_SHA256 = RC.D0_EVAL_ROWS_SHA256
RAW_CACHE_SHA256 = RC.RAW_CACHE_SHA256
TRAIN_LABELS_SHA256 = RC.TRAIN_LABELS_SHA256
GWIC_CODE_SHA256 = RC.GWIC_CODE_SHA256
GWIC_CONFIG_SHA256 = RC.GWIC_CONFIG_SHA256

STATE_DIM = 440
H_DIM = 96
ATOM_DIM = 48
BOND_DIM = 24
GRAPH_DIM = 8
BLOCK_NAMES = ("h_sum_scaled", "h_mean", "h_moment2", "a_mean", "a_moment2",
               "b_mean", "b_moment2", "graph_scalars")
BLOCK_SLICES = ((0, 96), (96, 192), (192, 288), (288, 336), (336, 384),
                (384, 408), (408, 432), (432, 440))
ENCODER_PARAMS = 312879
MLP_READOUT_PARAMS = 103297
QUAD_READOUT_PARAMS = 97461
QUAD_BETA_PARAMS = 1
QUAD_W_PARAMS = STATE_DIM
QUAD_TRI_PARAMS = STATE_DIM * (STATE_DIM + 1) // 2
ARMS = ("MLP", "QUAD")
RECORD_KINDS = ("root", "bond", "global")

# re-exported frozen helpers (identical numeric/IO conventions)
sha256_file = GC.sha256_file
sha256_json = GC.sha256_json
array_sha256 = GC.array_sha256
jsonable = GC.jsonable
write_json = GC.write_json
read_json = GC.read_json
write_csv = GC.write_csv
rmse = GC.rmse
mae = GC.mae
now_utc = GC.now_utc
seed_everything = GC.seed_everything


def load_config() -> dict[str, Any]:
    return read_json(CONFIG_PATH)


def gwic_config() -> dict[str, Any]:
    """The frozen GWIC-v0 model config (dims), sha-pinned and re-verified."""
    got = sha256_file(RC.GWIC_CONFIG)
    if got != GWIC_CONFIG_SHA256:
        raise RuntimeError(f"frozen GWIC config sha256 {got} != pin")
    return read_json(RC.GWIC_CONFIG)


def code_sha(names: Sequence[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        path = CODE_DIR / name
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def git_commit() -> str:
    return GC.git_commit()


def git_dirty() -> bool:
    import subprocess

    out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO_ROOT,
                         capture_output=True, text=True, check=False)
    return bool(out.stdout.strip())


def lr_at(step: int, warmup_steps: int, total_steps: int, peak: float, minimum: float) -> float:
    """GWIC-v0 / R2 schedule, copied verbatim from ``r2_train.lr_at``."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(peak) * (step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return float(minimum) + 0.5 * (float(peak) - float(minimum)) * (
        1.0 + math.cos(math.pi * progress))


def component_equal(values: np.ndarray, component: np.ndarray) -> tuple[float, int]:
    """Equal-weight mean over components of the within-component mean."""
    values = np.asarray(values, dtype=np.float64)
    component = np.asarray(component, dtype=np.int64)
    if values.size == 0:
        return float("nan"), 0
    uniq, inv = np.unique(component, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=uniq.size)
    counts = np.bincount(inv, minlength=uniq.size).astype(np.float64)
    per = sums / np.maximum(counts, 1.0)
    return float(per.mean()), int(uniq.size)


def component_equal_pairs(values: np.ndarray, component: np.ndarray
                          ) -> tuple[float, int]:
    """Alias with an explicit name for the response table."""
    return component_equal(values, component)


def paired_component_bootstrap(unit_new: np.ndarray, unit_ref: np.ndarray,
                               component: np.ndarray, *, n_boot: int = 2000,
                               seed: int = 1703, alpha: float = 0.05) -> dict[str, Any]:
    """Paired bootstrap over components of per-pair statistics.

    ``unit_*`` are per-pair non-negative errors (lower is better).  Each resample
    draws components with replacement, averages pairs inside a drawn component,
    and weights components equally.
    """
    unit_new = np.asarray(unit_new, dtype=np.float64)
    unit_ref = np.asarray(unit_ref, dtype=np.float64)
    component = np.asarray(component, dtype=np.int64)
    uniq = np.unique(component)
    n_comp = int(uniq.size)
    if n_comp < 2:
        return {"n_components": n_comp, "n_boot": 0, "note": "fewer than two components"}
    index = {int(c): i for i, c in enumerate(uniq.tolist())}
    comp_of_pair = np.asarray([index[int(c)] for c in component.tolist()], dtype=np.int64)
    sum_new = np.bincount(comp_of_pair, weights=unit_new, minlength=n_comp)
    sum_ref = np.bincount(comp_of_pair, weights=unit_ref, minlength=n_comp)
    cnt = np.bincount(comp_of_pair, minlength=n_comp).astype(np.float64)
    rng = np.random.default_rng(int(seed))
    draws = rng.integers(0, n_comp, size=(int(n_boot), n_comp))
    w = np.where(cnt[draws] > 0, 1.0 / np.maximum(cnt[draws], 1.0), 0.0)
    mean_new = (sum_new[draws] * w).sum(axis=1) / n_comp
    mean_ref = (sum_ref[draws] * w).sum(axis=1) / n_comp
    rmse_new = np.sqrt((sum_new[draws] * w).sum(axis=1) / n_comp)
    rmse_ref = np.sqrt((sum_ref[draws] * w).sum(axis=1) / n_comp)
    d_mean = mean_new - mean_ref
    d_rmse = rmse_new - rmse_ref
    lo, hi = alpha / 2.0, 1.0 - alpha / 2.0
    return {
        "n_components": n_comp,
        "n_pairs": int(unit_new.size),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "delta_component_mae": float(d_mean.mean()),
        "delta_component_mae_ci_low": float(np.quantile(d_mean, lo)),
        "delta_component_mae_ci_high": float(np.quantile(d_mean, hi)),
        "delta_component_rmse": float(d_rmse.mean()),
        "delta_component_rmse_ci_low": float(np.quantile(d_rmse, lo)),
        "delta_component_rmse_ci_high": float(np.quantile(d_rmse, hi)),
        "frac_resamples_new_better": float((d_mean < 0).mean()),
    }


def relative_error(reference: np.ndarray, candidate: np.ndarray) -> float:
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    denom = max(float(np.linalg.norm(ref)), 1e-300)
    return float(np.linalg.norm(ref - cand) / denom)


def environment() -> dict[str, Any]:
    import platform
    import socket

    import torch

    return {
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"),
        "cuda_visible_devices": __import__("os").environ.get("CUDA_VISIBLE_DEVICES"),
        "commit": git_commit(),
        "dirty": git_dirty(),
    }


def ledger_append(entry: Mapping[str, Any]) -> None:
    path = RESULTS_DIR / "resource_ledger.json"
    payload = read_json(path) if path.is_file() else {"round_id": "qsr-pilot-v0", "entries": []}
    payload.setdefault("entries", []).append(dict(jsonable(entry)))
    payload["gpu_hours_total"] = float(sum(
        float(item.get("gpu_hours", 0.0) or 0.0) for item in payload["entries"]))
    write_json(path, payload)

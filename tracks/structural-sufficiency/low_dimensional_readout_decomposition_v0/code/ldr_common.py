"""Frozen constants, identity and IO for ``low_dimensional_readout_decomposition_v0``.

The round holds the frozen GX-EGO2 encoder and the shared radius-2 root-state
cache fixed and compares **five matched readouts** on the same K=4 local state

    z_v = W h_v in R^4,   tilde z_v = [z_v, 0, ..., 0] in R^128

Every arm owns one unchanged ``crc_models.CommonReader`` (556-dimensional
predictor input, 124,161 parameters).  A fixed boolean block mask is applied to
the inherited pooled vector *after* its computation and *before*
``reader.predictor``:

    S           : sum
    SN          : sum + mean + size (N, log1p N)
    SN-D        : sum + mean + size + second moment + learned pooling
    SN-G        : sum + mean + size + 42 whole-graph descriptors
    FULL        : all six blocks

Nothing here trains the encoder.  Official Test is never accessed: the only
input file is the inherited physically isolated Train/Valid cache.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROUND_ID = "low_dimensional_readout_decomposition_v0"
PROTOCOL_ID = "ldr-v0"
SCHEMA_RUN = "ldr-run-v1"
SCHEMA_CHECKS = "ldr-checks-v1"
SCHEMA_CHECKPOINT = "ldr-checkpoint-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"

# ---------------------------------------------------------------------------
# read-only inherited infrastructure (previous round + its own reuse)
# ---------------------------------------------------------------------------

GORD = TRACK / "gx_ego2_output_rank_diagnostic_v0"
GORD_CODE = GORD / "code"
GORD_RESULTS = GORD / "results"
GORD_ANALYSIS = GORD / "analysis"
A4_UNIT = "A4"
A4_CHECKPOINT = GORD_RESULTS / A4_UNIT / "checkpoint_final.pt"
A4_PREDICTIONS = GORD_RESULTS / A4_UNIT / "final_predictions.npz"
A4_RUN = GORD_RESULTS / A4_UNIT / "run.json"
A4_CURVE = GORD_RESULTS / A4_UNIT / "curve.csv"

if str(GORD_CODE) not in sys.path:
    sys.path.insert(0, str(GORD_CODE))

import gord_common as G  # noqa: E402
import gord_data as GD  # noqa: E402
import gord_cache as GC  # noqa: E402
import gord_models as GM_OLD  # noqa: E402
import gord_train as GT  # noqa: E402
import gord_checks as GK  # noqa: E402

# inherited frozen identities
SPLITS: tuple[str, ...] = G.SPLITS
EXPECTED_SPLIT_SIZES = dict(G.EXPECTED_SPLIT_SIZES)
ISOLATED_CACHE = G.ISOLATED_CACHE
EXPECTED_ISOLATED_SHA256 = G.EXPECTED_ISOLATED_SHA256
SCALER_MEAN = G.SCALER_MEAN
SCALER_STD = G.SCALER_STD
SPEC_HASH = G.SPEC_HASH
NORM_FINGERPRINT = G.NORM_FINGERPRINT
HIDDEN = G.HIDDEN                 # 128
GLOBAL_DIM = G.GLOBAL_DIM         # 42
PRED_HIDDEN = G.PRED_HIDDEN       # 192
DROPOUT = G.DROPOUT               # 0.10
Z_DIM = G.Z_DIM                   # 556
READER_PARAMS = G.READER_PARAMS   # 123,649

GX_CHECKPOINT = G.GX_CHECKPOINT
GX_FINAL_PREDICTIONS = G.GX_FINAL_PREDICTIONS
CACHE_PATH = G.CACHE_PATH
CACHE_MANIFEST = G.CACHE_MANIFEST
GX_HISTORY_FINAL = G.HISTORY["GX-EGO2-s0"]["final"]     # 0.6057809881
GX_HISTORY_BEST = G.HISTORY["GX-EGO2-s0"]["best"]
SEED = G.SEED
EPOCHS = G.EPOCHS
BATCH_SIZE = G.BATCH_SIZE
EVAL_BATCH_SIZE = G.EVAL_BATCH_SIZE
PEAK_LR = G.PEAK_LR
MIN_LR = G.MIN_LR
WEIGHT_DECAY = G.WEIGHT_DECAY
GRAD_CLIP = G.GRAD_CLIP
ADAM_BETAS = G.ADAM_BETAS
ADAM_EPS = G.ADAM_EPS
LR_SCHEDULE = G.LR_SCHEDULE
ORTHO_SEED = G.ORTHO_SEED
BOOTSTRAP = dict(G.BOOTSTRAP)     # 2000 resamples, seed 1703

#: this round
K = 4
ORDINAL_UNITS = 4 * HIDDEN + GLOBAL_DIM + 2   # 556, unchanged predictor input
TOLERANCE = 0.020
HISTORY_A4 = {"best": 0.6170365767373043, "final": 0.6230164719508543,
              "last20": 0.6223504518218301}
IDENTITY_NOTE = (
    "The inherited root-state npz was pulled from a different caching pass than "
    "the remote manifest (float32 reassociation); its file/root-state hashes do "
    "not equal the manifest hashes. Identity is established by re-encoding the "
    "states with the frozen encoder and by reproducing the historical GX-EGO2 "
    "and A4 readouts, not by byte equality."
)

# ---------------------------------------------------------------------------
# the five readouts and their blocks
# ---------------------------------------------------------------------------

BLOCKS: dict[str, tuple[int, int]] = {
    "sum": (0, HIDDEN),
    "mean": (HIDDEN, 2 * HIDDEN),
    "second_moment": (2 * HIDDEN, 3 * HIDDEN),
    "learned_pooling": (3 * HIDDEN, 4 * HIDDEN),
    "global": (4 * HIDDEN, 4 * HIDDEN + GLOBAL_DIM),
    "size": (4 * HIDDEN + GLOBAL_DIM, ORDINAL_UNITS),
}
BLOCK_ORDER: tuple[str, ...] = tuple(BLOCKS)

ARMS: tuple[str, ...] = ("S", "SN", "SN-D", "SN-G", "FULL")
ARM_ORDER: tuple[str, ...] = ("FULL", "S", "SN", "SN-D", "SN-G")
ARM_BLOCKS: dict[str, tuple[str, ...]] = {
    "S": ("sum",),
    "SN": ("sum", "mean", "size"),
    "SN-D": ("sum", "mean", "second_moment", "learned_pooling", "size"),
    "SN-G": ("sum", "mean", "global", "size"),
    "FULL": ("sum", "mean", "second_moment", "learned_pooling", "global", "size"),
}
ARM_REFERENCE = "FULL"

COMPARISONS: tuple[tuple[str, str, str], ...] = (
    ("S", "SN", "S vs SN: scale/size handling gain"),
    ("SN", "SN-D", "SN vs SN-D: D gain without Global"),
    ("SN-G", "FULL", "SN-G vs FULL: D gain with Global"),
    ("SN", "SN-G", "SN vs SN-G: Global gain without D"),
    ("SN-D", "FULL", "SN-D vs FULL: Global gain with D"),
    ("S", "FULL", "S vs FULL: total readout-information gain"),
)

BUDGET = {
    "target_gpu_hours": 0.15,
    "hard_gpu_hours": 0.25,
    "target_wall_clock_minutes": 20.0,
    "timing_precheck_epochs": 3,
    "timing_precheck_arms": ["FULL", "S"],
    "analysis_target_minutes": 10.0,
    "analysis_hard_minutes": 15.0,
}


def block_mask(arm: str) -> np.ndarray:
    """Boolean length-556 mask: True where the arm keeps the block."""
    if arm not in ARM_BLOCKS:
        raise KeyError(arm)
    mask = np.zeros(ORDINAL_UNITS, dtype=bool)
    for name in ARM_BLOCKS[arm]:
        lo, hi = BLOCKS[name]
        mask[lo:hi] = True
    return mask


def mask_sha256(arm: str) -> str:
    mask = block_mask(arm).astype(np.uint8)
    return sha256_array(mask)


def arm_summary(arm: str) -> dict[str, Any]:
    return {
        "arm": arm,
        "k": K,
        "enabled_blocks": list(ARM_BLOCKS[arm]),
        "disabled_blocks": [b for b in BLOCK_ORDER if b not in ARM_BLOCKS[arm]],
        "mask_sha256": mask_sha256(arm),
        "global_enabled": "global" in ARM_BLOCKS[arm],
        "distribution_enabled": bool({"second_moment", "learned_pooling"} & set(ARM_BLOCKS[arm])),
    }


# ---------------------------------------------------------------------------
# hashing / IO helpers (same semantics as the inherited rounds)
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode())


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    a = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(str(a.dtype).encode())
    digest.update(str(a.shape).encode())
    digest.update(a.tobytes())
    return digest.hexdigest()


def sha256_state(state: Mapping[str, Any]) -> str:
    import torch

    digest = hashlib.sha256()
    for name in sorted(state):
        value = state[name]
        digest.update(name.encode())
        if isinstance(value, torch.Tensor):
            digest.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
        else:
            digest.update(json.dumps(value, sort_keys=True, default=str).encode())
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str))


def read_json(path: Path | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def write_json(path: Path | str, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def atomic_write_npz(path: Path | str, payload: Mapping[str, np.ndarray]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **payload)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def utcnow() -> str:
    import datetime as dt

    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_state() -> dict[str, Any]:
    def run(*args: str) -> str:
        return subprocess.check_output(list(args), cwd=str(REPO), text=True,
                                       stderr=subprocess.DEVNULL).strip()

    try:
        commit = run("git", "rev-parse", "HEAD")
        branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
        dirty = bool(run("git", "status", "--porcelain"))
    except Exception:  # pragma: no cover
        commit, branch, dirty = None, None, None
    return {"commit": commit, "branch": branch, "dirty": dirty}


def environment() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda,
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["device"] = {"index": int(torch.cuda.current_device()), "name": props.name,
                         "total_memory": int(props.total_memory), "uuid": str(props.uuid)}
    return out


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    return G.rmse(pred, target)


def log(message: str) -> None:
    print(f"[ldr] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("ldr_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    reused = {
        "gord_common.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_common.py",
        "gord_data.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_data.py",
        "gord_cache.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_cache.py",
        "gord_models.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_models.py",
        "gord_train.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_train.py",
        "gord_checks.py": G.REPO / "tracks/structural-sufficiency/gx_ego2_output_rank_diagnostic_v0/code/gord_checks.py",
        "crc_models.py": G.CRC_CODE / "crc_models.py",
        "crc_data.py": G.CRC_CODE / "crc_data.py",
        "crc_common.py": G.CRC_CODE / "crc_common.py",
        "seb_common.py": G.SEB_CODE / "seb_common.py",
        "seb_data.py": G.SEB_CODE / "seb_data.py",
        "seb_models.py": G.SEB_CODE / "seb_models.py",
        "seb_ego.py": G.SEB_CODE / "seb_ego.py",
    }
    for name, path in reused.items():
        if path.is_file():
            out[f"reused/{name}"] = sha256_file(path)
    return out

"""Frozen constants, identity and IO for ``gx_ego2_output_rank_diagnostic_v0``.

Question
--------
Can the 128-dim root state that GX-EGO2 extracts from every radius-2 local
structure be compressed to very few dimensions while keeping most of the
molecule-level predictive power?

Two families, both on the *frozen* GX-EGO2-s0 final checkpoint:

* **Family A** -- keep the inherited ``CommonReader`` (sum / mean / second
  moment / learned nonlinear pooling + global features + graph size); feed it
  ``[W_K h_v, 0...0]``.
* **Family B** -- pure local low-dimensional sum: ``phi(sum_v W_K h_v)`` with a
  single hidden layer MLP, no global features, no graph-size term, no other
  pooling.

Nothing here trains the encoder.  The encoder is loaded from the committed
``checkpoint_final.pt`` of ``structural_encoder_bottleneck_v0``, put in eval
mode, and never receives a gradient.  Official Test is never accessed: the only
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

ROUND_ID = "gx_ego2_output_rank_diagnostic_v0"
PROTOCOL_ID = "gord-v0"
SCHEMA_RUN = "gord-run-v1"
SCHEMA_CHECKS = "gord-checks-v1"
SCHEMA_CHECKPOINT = "gord-checkpoint-v1"
SCHEMA_CACHE = "gord-cache-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

#: read-only inherited rounds
SEB = TRACK / "structural_encoder_bottleneck_v0"
SEB_CODE = SEB / "code"
SEB_RESULTS = SEB / "results"
GX_UNIT = "GX_EGO2_s0"
GX_CHECKPOINT = SEB_RESULTS / GX_UNIT / "checkpoint_final.pt"
GX_FINAL_PREDICTIONS = SEB_RESULTS / GX_UNIT / "final_predictions.npz"
GX_BEST_PREDICTIONS = SEB_RESULTS / GX_UNIT / "best_predictions.npz"
GX_RUN_JSON = SEB_RESULTS / GX_UNIT / "run.json"
CRC = TRACK / "common_readout_confirmation_v1"
CRC_CODE = CRC / "code"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
CACHE_DIR = ANALYSIS / "cache"
CACHE_PATH = CACHE_DIR / "gx_ego2_root_states_v1.npz"
CACHE_MANIFEST = CACHE_DIR / "manifest.json"

for _path in (str(SEB_CODE), str(CRC_CODE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import seb_common as S  # noqa: E402
import seb_data as SD  # noqa: E402

S.prepare_imports()

import crc_common as CC  # noqa: E402
import crc_data as CRD  # noqa: E402
import crc_models as CRM  # noqa: E402

# ---------------------------------------------------------------------------
# inherited data / model identity (asserted, not assumed)
# ---------------------------------------------------------------------------

SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
ISOLATED_CACHE = S.ISOLATED_CACHE
EXPECTED_ISOLATED_SHA256 = S.EXPECTED_ISOLATED_SHA256
SCALER_MEAN = S.SCALER_MEAN
SCALER_STD = S.SCALER_STD
SPEC_HASH = S.SPEC_HASH
NORM_FINGERPRINT = S.NORM_FINGERPRINT
HIDDEN = S.COMMON_WIDTH          # 128
GLOBAL_DIM = S.GLOBAL_DIM        # 42
PRED_HIDDEN = S.PRED_HIDDEN      # 192
DROPOUT = S.DROPOUT              # 0.10
Z_DIM = S.Z_DIM
READER_PARAMS = S.READER_PARAMS  # 123,649

#: inherited historical coordinates (read-only reference, never re-tuned here)
HISTORY = {
    "GX-FIXED-s0": {"best": 0.5711874563427662, "final": 0.5898375459940420,
                    "last20": 0.5841787276945956},
    "GX-EGO2-s0": {"best": 0.5880013408, "final": 0.6057809881, "last20": 0.6033203543},
    "L-COMMON-s0": {"best": 0.6295718323, "final": 0.6553327185, "last20": 0.6557871707},
    "HSFE-s0": {"best": 0.634843},
    "L-WIDE-s0": {"best": 0.6704486129},
}
BEST_VALID_COORDINATE = 0.600

# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------

FAMILY_A_K: tuple[int, ...] = (0, 1, 4, 16, 128)
FAMILY_B_K: tuple[int, ...] = (1, 4, 16, 128)
ARMS: tuple[str, ...] = tuple(
    [f"A{k}" for k in FAMILY_A_K] + [f"B{k}" for k in FAMILY_B_K]
)
#: execution order fixed by the protocol (priority batches)
ARM_ORDER: tuple[str, ...] = ("A128", "B128", "A0", "A1", "A4", "B1", "B4", "A16", "B16")
ARM_FAMILY = {arm: arm[0] for arm in ARMS}
ARM_K = {arm: int(arm[1:]) for arm in ARMS}
FAMILY_REFERENCE = {"A": "A128", "B": "B128"}

# ---------------------------------------------------------------------------
# training protocol (frozen before the formal runs)
# ---------------------------------------------------------------------------

SEED = 0
EPOCHS = 120
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
PEAK_LR = 3.0e-4
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-3
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
LR_SCHEDULE = "per-step cosine from 3e-4 to 1e-5 over the full 120-epoch horizon (no warmup)"

#: projection initialisation: one deterministic orthogonal 128x128 matrix, the
#: first K rows are used by arm K (nested initialisation across K).
ORTHO_SEED = 20261202

#: exploratory practical tolerance of this round (NOT a statistical test)
LOW_DIM_TOLERANCE = 0.020

BUDGET = {
    "target_gpu_hours": 0.20,
    "hard_gpu_hours": 0.30,
    "target_wall_clock_minutes": 25.0,
    "hard_wall_clock_minutes": 30.0,
    "timing_precheck_epochs": 3,
    "timing_precheck_arms": ["A128", "B128"],
}

BOOTSTRAP = {"n_resamples": 2000, "seed": 1703, "split": "valid"}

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
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def log(message: str) -> None:
    print(f"[gord] {message}", flush=True)


# ---------------------------------------------------------------------------
# deterministic orthogonal projection initialiser
# ---------------------------------------------------------------------------


def orthogonal_matrix(dim: int = HIDDEN, seed: int = ORTHO_SEED) -> np.ndarray:
    """One deterministic orthonormal 128x128 matrix (rows orthonormal).

    ``QR`` of a seeded standard-normal matrix, with a deterministic sign fix
    (``diag(R) >= 0``) so the factors are unique.  Arm K uses rows ``[:K]``.
    """
    rng = np.random.default_rng(int(seed))
    a = rng.standard_normal((int(dim), int(dim)))
    q, r = np.linalg.qr(a)
    signs = np.where(np.diag(r) < 0.0, -1.0, 1.0)
    q = q * signs[None, :]
    w = np.ascontiguousarray(q.T)  # rows orthonormal
    return w.astype(np.float64)


def lr_at(step: int, total_steps: int, peak: float = PEAK_LR, minimum: float = MIN_LR) -> float:
    """Per-step cosine decay (no warmup) from ``peak`` at step 0 to ``minimum``."""
    t = min(max(int(step), 0), max(int(total_steps) - 1, 0))
    total = max(int(total_steps) - 1, 1)
    frac = 0.5 * (1.0 + np.cos(np.pi * float(t) / float(total)))
    return float(minimum + (peak - minimum) * frac)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("gord_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for name in ("seb_common.py", "seb_data.py", "seb_models.py", "seb_ego.py"):
        path = SEB_CODE / name
        if path.is_file():
            out[f"reused/{path.relative_to(REPO)}"] = sha256_file(path)
    for name in ("crc_common.py", "crc_data.py", "crc_models.py"):
        path = CRC_CODE / name
        if path.is_file():
            out[f"reused/{path.relative_to(REPO)}"] = sha256_file(path)
    return out

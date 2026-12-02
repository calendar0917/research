"""Frozen constants, identity and IO for ``common-readout-bottleneck-localization-v0``.

Everything scientific in this module is copied from the task brief and from the
two read-only historical rounds; nothing is tuned here.

Read-only reuse (never modified in this round):

* ``gnn_route_clarification_8h_v1``   -- ``gr_models.GineTrunk``/``DenseHead``,
  the ``Rf`` recipe constants, the frozen LR/seed/batch-order rules and the
  historical reference row of ``analysis/tables/stage1.csv``;
* ``lcrc_readout_context_pilot_small_v1`` -- ``cr_models.LocalTrunk`` and the
  original C1 readout ``f``/``rho`` used only by the eval-mode witness,
  ``cr_data`` (frozen graph caches, Train-only normalisation, collate);
* ``lcrc_cross_task_preparation_v1`` / ``structural-query-learning`` -- the
  frozen feature spec, adapters and raw caches underneath the above.

Official Test is never used: :data:`SPLITS` is ``("train", "valid")`` and
:func:`cbr_data.assert_split` raises on anything else.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "common-readout-bottleneck-localization-v0"
PROTOCOL_ID = "cbrl-v0"
SCHEMA_RUN = "cbrl-run-v1"
SCHEMA_CHECKS = "cbrl-checks-v1"
SCHEMA_CHECKPOINT = "cbrl-checkpoint-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

GR = TRACK / "gnn_route_clarification_8h_v1"
GR_CODE = GR / "code"
RC = TRACK / "lcrc_readout_context_pilot_small_v1"
RC_CODE = RC / "code"
SQL = REPO / "tracks/structural-query-learning"
SQL_CODE = SQL / "code"
PREP_CODE = TRACK / "lcrc_cross_task_preparation_v1/code"
DISSECT_CODE = TRACK / "lcrc_lipo_model_dissection_v1/code"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
RUNS = ROUND / "runs"

DATASET = "ogbg-mollipo"
SEED = 0
#: The only two formal arms of this round.
ARMS: tuple[str, ...] = ("L-COMMON", "GX-COMMON")
ARM_ENCODER = {"L-COMMON": "L", "GX-COMMON": "Gx"}
#: Historical native references (``Rf`` recipe, seed 0, same dataset).
HIST_ARM = {"L-COMMON": "L-native", "GX-COMMON": "Gx-native"}

#: Frozen protocol: only Train and Valid exist for this round.
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}

# ---------------------------------------------------------------------------
# unified readout definition (task brief section 5)
# ---------------------------------------------------------------------------

L_WIDTH = 64           # original LCRC-C1 local representation
COMMON_WIDTH = 128     # public interface; Gx native width, LCRC zero-padded
GLOBAL_DIM = 42
PRED_HIDDEN = 192
Z_DIM = 4 * COMMON_WIDTH + GLOBAL_DIM + 2     # 556
DROPOUT = 0.10
READER_PARAMS = COMMON_WIDTH * COMMON_WIDTH + COMMON_WIDTH + Z_DIM * PRED_HIDDEN + PRED_HIDDEN + PRED_HIDDEN + 1
#: encoder parameter counts inherited bit-for-bit from the historical constructions
ENCODER_PARAMS = {"L-COMMON": 213376, "GX-COMMON": 340485}
TOTAL_PARAMS_REFERENCE = {"L-native": 228674, "Gx-native": 379014,
                          "L-COMMON": 213376 + READER_PARAMS,
                          "GX-COMMON": 340485 + READER_PARAMS}

# ---------------------------------------------------------------------------
# training recipe -- copied verbatim from the historical ``Rf`` recipe
# ---------------------------------------------------------------------------

EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
INIT_SEED_CANONICAL = 0     # historical C1 / G0 canonical state
INIT_SEED_GX = 0            # historical Gx construction stream
INIT_SEED_READER = 0        # the single shared common-readout stream

#: Budget limits of the GPU stage (A100 hours) and the wall-clock hard stop.
BUDGET_TARGET_HOURS = 0.45
BUDGET_HARD_HOURS = 0.65
WALL_CLOCK_HARD_MINUTES = 25

# ---------------------------------------------------------------------------
# historical reference (analysis/tables/stage1.csv, dataset=ogbg-mollipo, Rf)
# ---------------------------------------------------------------------------

HIST_STAGE1_CSV = GR / "analysis/tables/stage1.csv"
HISTORICAL: dict[str, dict[str, Any]] = {
    "L-native": {
        "model": "L",
        "recipe": "Rf",
        "best_valid_rmse_raw": 0.706884841,
        "best_epoch": 124,
        "final_valid_rmse_raw": 0.7334328805,
        "last20_valid_rmse_raw": 0.732574963,
        "train_rmse_raw_at_best": 0.2390721087,
        "valid_mae_raw_at_best": 0.5078730957,
        "n_parameters": 228674,
        "encoder_params": 213376,
        "reader_params": 15298,
        "gpu_seconds_total": 566.809227,
        "curve": None,   # no per-epoch curve artefact was committed for this cell
    },
    "Gx-native": {
        "model": "Gx",
        "recipe": "Rf",
        "best_valid_rmse_raw": 0.6306711243,
        "best_epoch": 128,
        "final_valid_rmse_raw": 0.6507610446,
        "last20_valid_rmse_raw": 0.650291841,
        "train_rmse_raw_at_best": 0.2663507194,
        "valid_mae_raw_at_best": 0.4789636291,
        "n_parameters": 379014,
        "encoder_params": 340485,
        "reader_params": 38529,
        "gpu_seconds_total": 520.2994171,
        "curve": None,
    },
}
D_OLD_REFERENCE = 0.706884841 - 0.6306711243

# ---------------------------------------------------------------------------
# small IO / hashing helpers (semantics of the historical rounds)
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


def sha256_state(state: Mapping[str, Any], keys: Sequence[str] | None = None) -> str:
    import torch

    digest = hashlib.sha256()
    names = sorted(state) if keys is None else sorted(keys)
    for name in names:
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
        return subprocess.check_output(list(args), cwd=str(REPO), text=True, stderr=subprocess.DEVNULL).strip()

    try:
        commit = run("git", "rev-parse", "HEAD")
        branch = run("git", "rev-parse", "--abbrev-ref", "HEAD")
        dirty = bool(run("git", "status", "--porcelain"))
    except Exception:  # pragma: no cover - git is always present in the workflow
        commit, branch, dirty = None, None, None
    return {"commit": commit, "branch": branch, "dirty": dirty}


def environment() -> dict[str, Any]:
    import torch

    out: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_geometric": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda,
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }
    try:
        import torch_geometric

        out["torch_geometric"] = torch_geometric.__version__
    except Exception:
        pass
    device = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        device = {"index": int(torch.cuda.current_device()), "name": props.name,
                  "total_memory": int(props.total_memory), "uuid": str(props.uuid)}
    out["device"] = device
    return out


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(d)))


def log(message: str) -> None:
    print(f"[cbrl] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("cbr_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for root, names in (
        (RC_CODE, ("cr_data.py", "cr_models.py", "cr_common.py")),
        (GR_CODE, ("gr_models.py", "gr_common.py", "gr_data.py")),
        (SQL_CODE, ("sq_data.py", "sq_lcrc.py")),
        (PREP_CODE, ("adapters.py", "feature_spec.py", "lcrc_data.py")),
        (DISSECT_CODE, ("dissect_model.py",)),
    ):
        for name in names:
            path = root / name
            if path.is_file():
                rel = path.relative_to(REPO)
                out[f"reused/{rel}"] = sha256_file(path)
    return out


def historical_row(reference: str) -> dict[str, Any]:
    """Read one ``ogbg-mollipo`` ``Rf`` row from the frozen stage-1 table."""
    import csv

    model = HISTORICAL[reference]["model"]
    with HIST_STAGE1_CSV.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["dataset"] == DATASET and row["model"] == model and row["recipe"] == "Rf":
                return {key: (float(value) if key not in ("dataset", "model", "recipe", "status") else value)
                        for key, value in row.items()}
    raise KeyError(f"no {DATASET}/Rf row for model {model} in {HIST_STAGE1_CSV}")

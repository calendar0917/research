"""Frozen constants and identity for ``structural_encoder_bottleneck_v0``.

Two questions, two conditional stages:

* **Stage A -- L-WIDE.**  The inherited LCRC encoder with exactly one
  architectural change: ``LocalMLP 433 -> 192 -> 64`` becomes
  ``433 -> 396 -> 128`` and the output ``LayerNorm`` becomes 128-wide.  The
  common readout is unchanged and now consumes the real 128-wide state (the
  historical arm padded 64 -> 128 with exact zeros).  Encoder parameters
  340,504, reader 123,649, total 464,153 vs the corrected GNN's 464,134.
* **Stage B -- GX-EGO2 (conditional).**  The corrected 5-layer GINE restricted
  to the induced radius-2 ego graph of every root atom, with the inherited
  common readout fed by one root state per original atom.

Read-only inheritance (never modified here):

* ``common_readout_confirmation_v1`` -- ``crc_common`` / ``crc_data`` /
  ``crc_models`` (isolated Train/Valid cache, seed-0 initial states, the
  corrected ``directed_to_physical`` edge assembly, the ``CommonReader``);
* ``lcrc_readout_context_pilot_small_v1`` -- ``cr_models.LocalTrunk`` (the
  inherited LCRC C1 encoder) and the canonical C1 construction;
* ``gnn_route_clarification_8h_v1`` -- ``gr_models.GineTrunk`` and the ``Rf``
  recipe / LR schedule;
* ``lcrc_cross_task_preparation_v1`` / ``lcrc_lipo_model_dissection_v1`` --
  the frozen feature spec, the molecular-graph adapter, the cache/collate layer
  and ``dissect_model`` (MLP / LocalContent / canonical initialisation).

Official Test is never accessed: :data:`SPLITS` is ``("train", "valid")`` and
:func:`seb_data.assert_split` rejects anything else.  The only input file the
training process opens is the physically isolated cache inherited from the
previous round.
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

ROUND_ID = "structural_encoder_bottleneck_v0"
PROTOCOL_ID = "seb-v0"
SCHEMA_RUN = "seb-run-v1"
SCHEMA_CHECKS = "seb-checks-v1"
SCHEMA_CHECKPOINT = "seb-checkpoint-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

#: read-only inherited rounds
CRC = TRACK / "common_readout_confirmation_v1"
CRC_CODE = CRC / "code"
CRC_RESULTS = CRC / "results"
CRC_ANALYSIS = CRC / "analysis"
CBR = TRACK / "common_readout_bottleneck_localization_v0"
CBR_RESULTS = CBR / "results"
RC = TRACK / "lcrc_readout_context_pilot_small_v1"
RC_CODE = RC / "code"
GR = TRACK / "gnn_route_clarification_8h_v1"
GR_CODE = GR / "code"
SQL = REPO / "tracks/structural-query-learning"
SQL_CODE = SQL / "code"
PREP_CODE = TRACK / "lcrc_cross_task_preparation_v1/code"
DISSECT_CODE = TRACK / "lcrc_lipo_model_dissection_v1/code"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"

#: the inherited, physically isolated Train/Valid input (read-only reuse)
ISOLATED_CACHE = CRC / "data/mollipo_train_valid_v1.npz"
EXPECTED_ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"
DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}

#: frozen identities of the inherited data layer (same values as ``crc_common``)
SPEC_HASH = "a65c67f9595d9190e7c913d2594ba984a07b51300d63916de865dccca434206c"
NORM_FINGERPRINT = "3c87249a325b1a59cba819d49dfca10df5004690efa7cc2ee22945aa548db4da"
SCALER_MEAN = 2.1621607144740187
SCALER_STD = 1.211539840098397

# ---------------------------------------------------------------------------
# widths / frozen initial-state identities
# ---------------------------------------------------------------------------

L_WIDTH = 64                 # inherited LCRC trunk width
WIDE_WIDTH = 128             # Stage A widened trunk width (== common interface)
COMMON_WIDTH = 128           # inherited shared readout width
GLOBAL_DIM = 42
PRED_HIDDEN = 192
DROPOUT = 0.10
Z_DIM = 4 * COMMON_WIDTH + GLOBAL_DIM + 2
READER_PARAMS = COMMON_WIDTH * COMMON_WIDTH + COMMON_WIDTH + Z_DIM * PRED_HIDDEN + PRED_HIDDEN + PRED_HIDDEN + 1
LOCAL_COLS = 433
WIDE_HIDDEN = 396

#: Stage A expected parameter arithmetic (asserted, not assumed)
L_WIDE_ENCODER_PARAMS = 340504
L_WIDE_READER_PARAMS = READER_PARAMS
L_WIDE_TOTAL_PARAMS = L_WIDE_ENCODER_PARAMS + L_WIDE_READER_PARAMS
GX_FIXED_ENCODER_PARAMS = 340485
GX_FIXED_READER_PARAMS = READER_PARAMS
GX_FIXED_TOTAL_PARAMS = GX_FIXED_ENCODER_PARAMS + GX_FIXED_READER_PARAMS

#: inherited seed-0 state hashes (verified against the previous round's records
#: and recomputed from the actual checkpoint/initial construction at check time)
FROZEN_INIT = {
    "c1_seed0_full": "7da553949f0b5f9b284ea6b209aca9c19027f8197cd5b670d3dc0650a9770f6b",
    "lcrc_encoder_seed0": "ed0afdfaea50d4cd5568e7a2aca8ec9164cff12d9383dbad54a93e17817d9ae9",
    "gx_encoder_seed0": "c95e551d18446fe989f5ed4a9debedcf46fe29119cd3158658f48b29de514e6d",
    "reader_seed0": "2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3",
    "gx_common_fixed_full_seed0": "75fec2bc9c474fd3aa331db55ba03ad4671168e40f7a2d18ac4d12fabc47e6e3",
    "batch_order_seed0": "85582e73fe41b9e3c8fa24a3ce13afb4de63f570ae5e7ec4e4055d889ebc39c6",
}
#: Stage A: the widened modules are drawn from a dedicated, deterministic seed-0
#: stream (same PyTorch default distributions, independent of the historical
#: construction).  Hash of only those six tensors, frozen in the protocol.
WIDE_MODULE_KEYS = (
    "local.mlp.lins.0.weight", "local.mlp.lins.0.bias",
    "local.mlp.lins.1.weight", "local.mlp.lins.1.bias",
    "local.norm.weight", "local.norm.bias",
)
#: L-WIDE initial state (computed and frozen before formal training)
L_WIDE_WIDENED_MODULE_SHA256 = "bb75ae8973d0980574d3f8110143475fd3bc12214e5857300f7045ed5bc0731e"
L_WIDE_ENCODER_SHA256 = "b2584f5b97594122049c4bd529b4d991eaa05784e96a69ae45701be0b484310d"
L_WIDE_FULL_SHA256 = "14058bf059c97128011f575e3a8efd2573e2d4b9797247353affe5161a73e374"

# ---------------------------------------------------------------------------
# frozen historical reference rows (verified from committed artifacts)
# ---------------------------------------------------------------------------

HISTORY: dict[str, dict[str, Any]] = {
    "L-native-s0": {
        "seed": 0, "encoder_params": 213376, "reader_params": 15298,
        "best": 0.706884841, "best_epoch": 124, "final": 0.7334328805,
        "last20": 0.732574963, "train_at_best": 0.2390721087,
        "source": "historical Rf (gnn_route_clarification_8h_v1 stage1.csv)",
        "has_predictions": False,
    },
    "Gx-native-s0": {
        "seed": 0, "encoder_params": 340485, "reader_params": 38529,
        "best": 0.6306711243, "best_epoch": 128, "final": 0.6507610446,
        "last20": 0.650291841, "train_at_best": 0.2663507194,
        "source": "historical Rf (gnn_route_clarification_8h_v1 stage1.csv)",
        "has_predictions": False,
    },
    "L-COMMON-s0": {
        "seed": 0, "encoder_params": 213376, "reader_params": READER_PARAMS,
        "best": 0.6295718323116319, "best_epoch": 85, "final": 0.6553327185,
        "last20": 0.6557871707, "train_at_best": 0.26071359846661385,
        "source": "common_readout_bottleneck_localization_v0 (reused)",
        "has_predictions": True,
    },
    "GX-COMMON-FIXED-s0": {
        "seed": 0, "encoder_params": 340485, "reader_params": READER_PARAMS,
        "best": 0.5711874563427662, "best_epoch": 252, "final": 0.589837545994042,
        "last20": 0.5841787276945956, "train_at_best": 0.14054333962758883,
        "source": "common_readout_confirmation_v1 (repaired edge assembly)",
        "has_predictions": True,
    },
}

# ---------------------------------------------------------------------------
# formal units
# ---------------------------------------------------------------------------

UNITS: tuple[str, ...] = ("L-WIDE-s0", "GX-EGO2-s0")
UNIT_KIND = {"L-WIDE-s0": "L-wide", "GX-EGO2-s0": "Gx-ego2"}
UNIT_SEED = {"L-WIDE-s0": 0, "GX-EGO2-s0": 0}

# ---------------------------------------------------------------------------
# training recipe -- inherited verbatim from ``Rf``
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

#: GPU budget (A100 hours) and the GPU-stage wall-clock hard stop.  Stage A is
#: mandatory and Stage B is conditional; the total covers both when Stage B runs.
BUDGET_TARGET_HOURS = 0.45
BUDGET_HARD_HOURS = 0.65
WALL_CLOCK_HARD_MINUTES = 30

# ---------------------------------------------------------------------------
# Stage A decision (development scale, not a statistical equivalence test)
# ---------------------------------------------------------------------------

STAGE_A_BAND = 0.020

#: Stage B radius and reference thresholds
EGO_RADIUS = 2
STAGE_B_GAP_BANDS = {
    "prefer_local_function_best_regression_max": 0.015,
    "prefer_local_function_final_last20_regression_max": 0.020,
    "prefer_local_function_better_than_l_wide_min": 0.020,
    "reconsider_coverage_regression_min": 0.030,
}

BOOTSTRAP = {"cluster": "bemis_murcko_scaffold", "n_resamples": 2000, "seed": 1703, "split": "valid"}

# ---------------------------------------------------------------------------
# small IO / hashing helpers (identical semantics to the inherited rounds)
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
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda": torch.version.cuda,
        "hostname": platform.node(),
        "cwd": os.getcwd(),
    }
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
    print(f"[seb] {message}", flush=True)


def prepare_imports() -> None:
    for path in (str(CRC_CODE), str(RC_CODE), str(GR_CODE), str(SQL_CODE), str(PREP_CODE), str(DISSECT_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("seb_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for root, names in (
        (CRC_CODE, ("crc_common.py", "crc_data.py", "crc_models.py", "crc_train.py")),
        (RC_CODE, ("cr_common.py", "cr_models.py")),
        (GR_CODE, ("gr_models.py", "gr_common.py")),
        (SQL_CODE, ("sq_data.py", "sq_lcrc.py")),
        (PREP_CODE, ("adapters.py", "feature_spec.py", "lcrc_data.py")),
        (DISSECT_CODE, ("dissect_model.py", "dissect_common.py")),
    ):
        for name in names:
            path = root / name
            if path.is_file():
                rel = path.relative_to(REPO)
                out[f"reused/{rel}"] = sha256_file(path)
    return out

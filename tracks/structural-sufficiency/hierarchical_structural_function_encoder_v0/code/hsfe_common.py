"""Frozen constants, identity and IO for ``hierarchical_structural_function_encoder_v0``.

The round tests one architecture question: inside a fixed radius-2 induced ego,
does putting the shared nonlinear learning on the *real internal bond
components* and forming a complete structural root state after component
computation improve the generalisation of an independent structural model?

Everything scientific is inherited read-only from the previous rounds:

* ``structural_encoder_bottleneck_v0`` -- the frozen ``seb_ego`` radius-2
  induced ego engine, the ``seb_data`` collate (isolated Train/Valid cache +
  cache row ids + split key), the ``Rf`` training-loop shape and the historical
  reference rows;
* ``common_readout_confirmation_v1`` -- the isolated Train/Valid cache, the
  seed-0 historical initial states, the corrected readout, and the reference
  result artifacts;
* ``common_readout_bottleneck_localization_v0`` -- ``L-COMMON-s0``;
* ``lcrc_readout_context_pilot_small_v1`` / ``lcrc_lipo_model_dissection_v1``
  -- the original LCRC C1 atom encoder, bond encoder and scalar normalisation;
* ``gnn_route_clarification_8h_v1`` -- the ``Rf`` recipe and the LR schedule.

Only the new HSFE modules and the new composition are defined here.  Official
Test is never accessed: :data:`SPLITS` is ``("train", "valid")``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "hierarchical_structural_function_encoder_v0"
PROTOCOL_ID = "hsfe-v0"
SCHEMA_RUN = "hsfe-run-v1"
SCHEMA_CHECKS = "hsfe-checks-v1"
SCHEMA_CHECKPOINT = "hsfe-checkpoint-v1"
SCHEMA_PREPARE = "hsfe-prepare-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

#: read-only inherited rounds
SEB = TRACK / "structural_encoder_bottleneck_v0"
SEB_CODE = SEB / "code"
SEB_RESULTS = SEB / "results"
SEB_ANALYSIS = SEB / "analysis"
CRC = TRACK / "common_readout_confirmation_v1"
CRC_CODE = CRC / "code"
CRC_RESULTS = CRC / "results"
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
# HSFE architecture (frozen)
# ---------------------------------------------------------------------------

ATOM_FEAT_DIM = 51
ATOM_SCALAR_DIM = 9
BOND_FEAT_DIM = 13
ATOM_HIDDEN = 128
ATOM_OUT = 96
BOND_HIDDEN = 160
BOND_OUT = 96

SHELLS = 3
BOND_COMPONENT_IN = 2 * ATOM_OUT + BOND_OUT + 2 * SHELLS   # 294
BOND_COMPONENT_HIDDEN = 64
BOND_COMPONENT_OUT = 64
ATOM_COMPONENT_IN = ATOM_OUT + ATOM_SCALAR_DIM + SHELLS + BOND_COMPONENT_OUT + 1  # 173
ATOM_COMPONENT_HIDDEN = 128
ATOM_COMPONENT_OUT = 64
ROOT_IN = ATOM_OUT + ATOM_SCALAR_DIM + 5 * ATOM_COMPONENT_OUT + 2  # 427
ROOT_HIDDEN = 156
ROOT_WIDTH = 64

COMMON_WIDTH = 128
GLOBAL_DIM = 42
PRED_HIDDEN = 192
DROPOUT = 0.10
Z_DIM = 4 * COMMON_WIDTH + GLOBAL_DIM + 2
EGO_RADIUS = 2
NEW_MODULE_SEED = 0

#: expected parameter arithmetic (asserted, not assumed)
ATOM_ENCODER_PARAMS = ATOM_FEAT_DIM * ATOM_HIDDEN + ATOM_HIDDEN + ATOM_HIDDEN * ATOM_OUT + ATOM_OUT
BOND_ENCODER_PARAMS = (
    (3 * ATOM_OUT + BOND_FEAT_DIM) * BOND_HIDDEN + BOND_HIDDEN + BOND_HIDDEN * BOND_OUT + BOND_OUT
)
#: The task freeze names 82,816 for atom+bond, 23,040 / 30,528 / 76,944 for the
#: three new MLP groups, 213,328 encoder, 123,649 reader, 336,977 total.
CONTENT_ENCODER_PARAMS = 82816
BOND_COMPONENT_PARAMS = 23040
ATOM_COMPONENT_PARAMS = 30528
ROOT_FUNCTION_PARAMS = 76944
ENCODER_PARAMS = 213328
READER_PARAMS = 123649
TOTAL_PARAMS = 336977

#: initial-state identities frozen before formal training (filled and checked
#: by ``hsfe_run.py prepare`` / ``hsfe_checks.check_init``).
HISTORICAL_CONTENT_SHA256 = "68a165bb575dcfcf1797e58e75547ef6e6306124dfcec8e7418aa16a181f2176"
NEW_MODULE_SHA256 = "58def0889306d8d9d53c53d095c38a6711abcdbf4e55ba47b0da72d57362c61d"
HSFE_ENCODER_SHA256 = "5e56a38b96ea9e1de55cf6feda2818995d8aa2d14612b6dfe9ae89fcea1ab6cc"
HSFE_FULL_SHA256 = "c403c9b3ce1cfb8a9ffd39d2a14e327159d8a98c357420c279f890485aa2c3c8"
READER_SEED0_SHA256 = "2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3"
BATCH_ORDER_SEED0_SHA256 = "85582e73fe41b9e3c8fa24a3ce13afb4de63f570ae5e7ec4e4055d889ebc39c6"

# ---------------------------------------------------------------------------
# frozen historical reference rows (re-derived from committed artifacts)
# ---------------------------------------------------------------------------

HISTORY: dict[str, dict[str, Any]] = {
    "L-COMMON-s0": {
        "seed": 0,
        "encoder_params": 213376,
        "reader_params": 123649,
        "best": 0.6295718323116319,
        "best_epoch": 85,
        "final": 0.6553327184614035,
        "last20": 0.6557871707363987,
        "train_at_best": 0.26071359846661385,
        "gpu_hours": 0.13368765114638437,
        "results_dir": CBR_RESULTS / "L_COMMON",
        "source": "common_readout_bottleneck_localization_v0",
    },
    "L-COMMON-s1": {
        "seed": 1,
        "encoder_params": 213376,
        "reader_params": 123649,
        "best": 0.6147501059712045,
        "best_epoch": 143,
        "final": 0.6474962317359425,
        "last20": 0.6487490861099058,
        "train_at_best": 0.18801086381792007,
        "gpu_hours": 0.13944771399307582,
        "results_dir": CRC_RESULTS / "L_COMMON_s1",
        "source": "common_readout_confirmation_v1",
    },
    "GX-EGO2-s0": {
        "seed": 0,
        "encoder_params": 340485,
        "reader_params": 123649,
        "best": 0.5880013407576922,
        "best_epoch": 147,
        "final": 0.6057809881113435,
        "last20": 0.6033203543110923,
        "train_at_best": 0.2435665902440325,
        "gpu_hours": 0.2157413386896951,
        "results_dir": SEB_RESULTS / "GX_EGO2_s0",
        "source": "structural_encoder_bottleneck_v0",
    },
    "GX-FIXED-s0": {
        "seed": 0,
        "encoder_params": 340485,
        "reader_params": 123649,
        "best": 0.5711874563427662,
        "best_epoch": 252,
        "final": 0.5898375459940420,
        "last20": 0.5841787276945956,
        "train_at_best": 0.14054333962758883,
        "gpu_hours": 0.13870023393363226,
        "results_dir": CRC_RESULTS / "GX_COMMON_FIXED_s0",
        "source": "common_readout_confirmation_v1 (repaired edges)",
    },
}

# ---------------------------------------------------------------------------
# formal unit
# ---------------------------------------------------------------------------

UNITS: tuple[str, ...] = ("HSFE-s0",)
UNIT_SEED = {"HSFE-s0": 0}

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

BUDGET_TARGET_HOURS = 0.25
BUDGET_HARD_HOURS = 0.40
WALL_CLOCK_HARD_MINUTES = 25

#: promotion / signal thresholds (development scale, not equivalence tests)
PROMOTION_BEST_MAX = 0.600
PROMOTION_GAIN_VS_L_COMMON = 0.020
LOCAL_GNN_LEVEL_BEST_MAX = HISTORY["GX-EGO2-s0"]["best"]
MODEST_GAIN_MIN = 0.005

BOOTSTRAP = {
    "cluster": "bemis_murcko_scaffold",
    "n_resamples": 2000,
    "seed": 1703,
    "split": "valid",
    "pairing": "aligned_valid_predictions",
}

# ---------------------------------------------------------------------------
# small IO / hashing helpers (same semantics as the inherited rounds)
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
    print(f"[hsfe] {message}", flush=True)


def prepare_imports() -> None:
    for path in (str(SEB_CODE), str(CRC_CODE), str(RC_CODE), str(GR_CODE), str(SQL_CODE),
                 str(PREP_CODE), str(DISSECT_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("hsfe_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for root, names in (
        (SEB_CODE, ("seb_common.py", "seb_data.py", "seb_ego.py", "seb_models.py", "seb_train.py")),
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

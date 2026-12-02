"""Frozen constants, identity and IO for ``common_readout_confirmation_v1``.

This round answers two questions about the previous round
(``common_readout_bottleneck_localization_v0``):

1. does the large ``L-COMMON`` vs ``L-native`` gain reproduce at an independent
   seed (seed 1)?
2. what does the *corrected* ``GX-COMMON`` (directed edge -> physical bond
   mapping fixed) actually score?

Everything scientific is inherited read-only; nothing is tuned here.

Read-only reuse (never modified in this round):

* ``gnn_route_clarification_8h_v1``        -- ``gr_models.GineTrunk``/``DenseHead``,
  the ``Rf`` recipe constants and the LR/seed/batch-order rules;
* ``lcrc_readout_context_pilot_small_v1``  -- ``cr_models.LocalTrunk``/``ArmA``
  (the native LCRC readout ``f``/``rho``) and the canonical C1 construction;
* ``lcrc_cross_task_preparation_v1`` / ``structural-query-learning`` -- the
  frozen feature spec, the molecular-graph adapter and the cache/collate layer.

Official Test is never accessed: :data:`SPLITS` is ``("train", "valid")`` and
:func:`crc_data.assert_split` raises on anything else.  The training process
reads exactly one input file: the physically isolated Train/Valid cache built
by :mod:`crc_prepare` (``data/mollipo_train_valid_v1.npz``), which contains no
Test row, no Test target and no full-dataset label array.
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

ROUND_ID = "common_readout_confirmation_v1"
PROTOCOL_ID = "crc-v1"
SCHEMA_RUN = "crc-run-v1"
SCHEMA_CHECKS = "crc-checks-v1"
SCHEMA_CHECKPOINT = "crc-checkpoint-v1"
SCHEMA_PREPARE = "crc-prepare-v1"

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
#: the previous round, whose *initial states* seed 0 must reproduce bit-for-bit
PREV = TRACK / "common_readout_bottleneck_localization_v0"
PREV_CODE = PREV / "code"
PREV_RESULTS = PREV / "results"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
DATA = ROUND / "data"
ISOLATED_CACHE = DATA / "mollipo_train_valid_v1.npz"
ISOLATED_MANIFEST = DATA / "manifest.json"

DATASET = "ogbg-mollipo"
#: The only two splits that exist for this round.
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
N_ROWS_OFFICIAL = 4200

#: The two frozen public source caches (read once, at prepare time only).
FROZEN_SOURCES = {
    "graph_cache": {
        "path": SQL / "data/ogbg_mollipo_sq-pilot-cache-v1.npz",
        "sha256": "fe002287fa9c581278bc5430f5b4a5b26b35d9d4d5207d138f15956d93123c7c",
    },
    "lipo_raw": {
        "path": SQL / "data/ogbg_mollipo_sq-pilot-lipo-raw-v1.npz",
        "sha256": "3005aa55e766d83a237b1659ad2cabb51b8702eef6d82c203fdecf9cb3c42cc3",
    },
}
#: SHA-256 of the committed isolated cache; frozen after the prepare stage.
EXPECTED_ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"

#: Frozen feature-spec identity (file hash) and Train-only normalisation.
SPEC_HASH = "a65c67f9595d9190e7c913d2594ba984a07b51300d63916de865dccca434206c"
NORM_FINGERPRINT = "3c87249a325b1a59cba819d49dfca10df5004690efa7cc2ee22945aa548db4da"
SCALER_MEAN = 2.1621607144740187
SCALER_STD = 1.211539840098397

#: Vocabulary sizes of the frozen public graph cache, used only to shape the
#: historical G0 embedding tables (which shift the RNG stream that produced the
#: Gx convolution initialisation).  Every one of these categories already occurs
#: in Train union Valid, so this configuration is independent of any Test row;
#: :func:`crc_checks.check_data` verifies the attainment on the isolated cache.
CATEGORY_COUNTS = {
    "atom_0": 53, "atom_1": 3, "atom_2": 5, "atom_3": 7, "atom_4": 4,
    "atom_5": 1, "atom_6": 3, "atom_7": 2, "atom_8": 2,
    "bond_0": 4, "bond_1": 3, "bond_2": 2,
    "degree": 5, "ring": 10,
}

# ---------------------------------------------------------------------------
# model widths (inherited verbatim from the previous round)
# ---------------------------------------------------------------------------

L_WIDTH = 64
COMMON_WIDTH = 128
GLOBAL_DIM = 42
PRED_HIDDEN = 192
Z_DIM = 4 * COMMON_WIDTH + GLOBAL_DIM + 2     # 556
DROPOUT = 0.10
READER_PARAMS = COMMON_WIDTH * COMMON_WIDTH + COMMON_WIDTH + Z_DIM * PRED_HIDDEN + PRED_HIDDEN + PRED_HIDDEN + 1
ENCODER_PARAMS = {"L-native-s1": 213376, "L-COMMON-s1": 213376, "GX-COMMON-FIXED-s0": 340485}
READER_PARAMS_BY_UNIT = {"L-native-s1": 15298, "L-COMMON-s1": READER_PARAMS, "GX-COMMON-FIXED-s0": READER_PARAMS}
TOTAL_PARAMS = {unit: ENCODER_PARAMS[unit] + READER_PARAMS_BY_UNIT[unit] for unit in ENCODER_PARAMS}

# ---------------------------------------------------------------------------
# three formal training units only
# ---------------------------------------------------------------------------

UNITS: tuple[str, ...] = ("L-native-s1", "L-COMMON-s1", "GX-COMMON-FIXED-s0")
UNIT_KIND = {"L-native-s1": "L-native", "L-COMMON-s1": "L-common", "GX-COMMON-FIXED-s0": "Gx-common-fixed"}
UNIT_SEED = {"L-native-s1": 1, "L-COMMON-s1": 1, "GX-COMMON-FIXED-s0": 0}
UNIT_READER = {"L-native-s1": "native", "L-COMMON-s1": "common", "GX-COMMON-FIXED-s0": "common"}
#: encoder initialisation family: L units share the *same* canonical C1 stream
UNIT_INIT_FAMILY = {"L-native-s1": "c1", "L-COMMON-s1": "c1", "GX-COMMON-FIXED-s0": "gx"}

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

#: Budget of the GPU stage (A100 hours) and the wall-clock hard stop.
BUDGET_TARGET_HOURS = 0.50
BUDGET_HARD_HOURS = 0.70
WALL_CLOCK_HARD_MINUTES = 25

# ---------------------------------------------------------------------------
# frozen initial-state identities (previous round, seed 0)
# ---------------------------------------------------------------------------

#: hashes recorded by ``common_readout_bottleneck_localization_v0``
FROZEN_INIT = {
    "c1_seed0_full": "7da553949f0b5f9b284ea6b209aca9c19027f8197cd5b670d3dc0650a9770f6b",
    "g0_seed0_full": "a5882e1c1436a5905099921f924cfbe54a985b7240d3781d718cb552ead96486",
    "gx_seed0_full": "34f24eefa00e11d5c0a1cfcd3d5ca836c8b6389a6ccc4cdf0becd33ee4529aaa",
    "reader_seed0": "2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3",
    "lcrc_encoder_seed0": "ed0afdfaea50d4cd5568e7a2aca8ec9164cff12d9383dbad54a93e17817d9ae9",
    "gx_encoder_seed0": "c95e551d18446fe989f5ed4a9debedcf46fe29119cd3158658f48b29de514e6d",
    "batch_order_seed0": "85582e73fe41b9e3c8fa24a3ce13afb4de63f570ae5e7ec4e4055d889ebc39c6",
}

# ---------------------------------------------------------------------------
# results table (7 rows): history + this round's three units
# ---------------------------------------------------------------------------

PREV_RESULT_CSV = PREV / "analysis/main_metrics.csv"

HISTORY: dict[str, dict[str, Any]] = {
    "L-native-s0": {
        "source": "historical stage1.csv (gnn_route_clarification_8h_v1), Rf, seed 0",
        "seed": 0, "encoder_params": 213376, "reader_params": 15298,
        "best_valid_rmse_raw": 0.706884841, "best_epoch": 124,
        "final_valid_rmse_raw": 0.7334328805, "last20_valid_rmse_raw": 0.732574963,
        "train_rmse_raw_at_best": 0.2390721087, "gpu_hours": 566.809227 / 3600.0,
        "has_predictions": False,
    },
    "Gx-native-s0": {
        "source": "historical stage1.csv (gnn_route_clarification_8h_v1), Rf, seed 0",
        "seed": 0, "encoder_params": 340485, "reader_params": 38529,
        "best_valid_rmse_raw": 0.6306711243, "best_epoch": 128,
        "final_valid_rmse_raw": 0.6507610446, "last20_valid_rmse_raw": 0.650291841,
        "train_rmse_raw_at_best": 0.2663507194, "gpu_hours": 520.2994171 / 3600.0,
        "has_predictions": False,
    },
    "L-COMMON-s0": {
        "source": "common_readout_bottleneck_localization_v0 (reused, correctness unchanged)",
        "seed": 0, "encoder_params": 213376, "reader_params": READER_PARAMS,
        "best_valid_rmse_raw": 0.6295718323116319, "best_epoch": 85,
        "final_valid_rmse_raw": 0.6553327185, "last20_valid_rmse_raw": 0.6557871707,
        "train_rmse_raw_at_best": 0.26071359846661385, "gpu_hours": 0.13368765114638437,
        "has_predictions": True,
    },
    "GX-COMMON-s0": {
        "source": "common_readout_bottleneck_localization_v0 (edge-feature mismatch, superseded)",
        "seed": 0, "encoder_params": 340485, "reader_params": READER_PARAMS,
        "best_valid_rmse_raw": 0.6084224785900622, "best_epoch": 156,
        "final_valid_rmse_raw": 0.6390926778, "last20_valid_rmse_raw": 0.6365494333,
        "train_rmse_raw_at_best": 0.24267546506242257, "gpu_hours": 0.15737381213137672,
        "has_predictions": True,
    },
}
#: Previous-round per-epoch details are frozen from its report; the two new
#: rows are filled from this round's ``results/<unit>/``.
PREV_FINAL_LAST20 = {
    "L-COMMON-s0": {"final": 0.6553327185, "last20": 0.6557871707},
    "GX-COMMON-s0": {"final": 0.6390926778, "last20": 0.6365494333},
}

#: Historical native (seed 0) reference constants used by the readout-gain table.
HIST_NATIVE = {
    "L": {"best": 0.706884841, "final": 0.7334328805, "last20": 0.732574963},
    "Gx": {"best": 0.6306711243, "final": 0.6507610446, "last20": 0.650291841},
}

# ---------------------------------------------------------------------------
# decision thresholds (development scale, not a statistical equivalence test)
# ---------------------------------------------------------------------------

DECISION = {
    "readout_gain_replicated": {
        "seed": 1,
        "best_gain_min": 0.03,
        "final_gain_min": 0.02,
        "last20_gain_min": 0.02,
    },
    "gx_gap_reference": {
        "continue_independent_structure_max": 0.02,
        "clear_gap_over": 0.04,
    },
}
BOOTSTRAP = {"cluster": "bemis_murcko_scaffold", "n_resamples": 2000, "seed": 1703, "split": "valid"}

# ---------------------------------------------------------------------------
# small IO / hashing helpers (identical semantics to the previous round)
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
    print(f"[crc] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("crc_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for root, names in (
        (RC_CODE, ("cr_data.py", "cr_models.py", "cr_common.py")),
        (GR_CODE, ("gr_models.py", "gr_common.py", "gr_data.py")),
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


def random_seed_policy() -> dict[str, Any]:
    """The seed-parameterised rule: one seed drives init, batch order and streams."""
    return {
        "init": "gx_common.set_global_seeds(unit_seed) immediately before construction",
        "batch_order": "numpy.random.default_rng(unit_seed).permutation per epoch",
        "training_stream": "gx_common.set_global_seeds(unit_seed) before the first step",
        "seed0_reproduces_previous_round": True,
        "seed1_independent": True,
    }

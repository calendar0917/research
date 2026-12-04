"""Frozen identity and constants for ``end_to_end_local_response_sufficiency_v0``.

Two parts, seven new formal training units, all on the inherited physically
isolated MolLipo Train/Valid cache (Official Test is never constructed, read or
evaluated):

Part A -- frozen GX-EGO2 root states, K=4 local response
    ``SN-V``  sum + mean + size + second moment
    ``SN-Q``  sum + mean + size + learned nonlinear pooling
    Historical ``SN`` and ``SN-D`` are re-read, replayed and never retrained.

Part B -- end-to-end GX-EGO2 encoder (radius-2 ego GINE) + trainable Kx128
projection + CommonReader
    ``E128``       inherited 60+13 local input, K=128, FULL reader
    ``E4``         inherited 60+13 local input, K=4,   FULL reader
    ``E4-CLEAN``   inherited 60+13 local input, K=4,   SN-D reader
    ``RAW4``       explicit raw whitelist input, K=4,   SN-D reader
    ``RAW128``     explicit raw whitelist input, K=128, SN-D reader

The RAW whitelist keeps only (a) atom type = element x aromatic class,
(b) formal charge, (c) hydrogen count and (d) the raw physical bond class;
every other node/bond input column is set to exact zero.  The 42 whole-graph
descriptors are disabled in the reader for the RAW arms and E4-CLEAN.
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

ROUND_ID = "end_to_end_local_response_sufficiency_v0"
PROTOCOL_ID = "els-v0"
SCHEMA_RUN = "els-run-v1"
SCHEMA_CHECKS = "els-checks-v1"
SCHEMA_CHECKPOINT = "els-checkpoint-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
TESTS = ROUND / "tests"

# ---------------------------------------------------------------------------
# read-only inherited rounds
# ---------------------------------------------------------------------------

SEB = TRACK / "structural_encoder_bottleneck_v0"
SEB_CODE = SEB / "code"
SEB_RESULTS = SEB / "results"
CRC = TRACK / "common_readout_confirmation_v1"
CRC_CODE = CRC / "code"
GORD = TRACK / "gx_ego2_output_rank_diagnostic_v0"
GORD_CODE = GORD / "code"
GORD_RESULTS = GORD / "results"
GORD_ANALYSIS = GORD / "analysis"
LDR = TRACK / "low_dimensional_readout_decomposition_v0"
LDR_CODE = LDR / "code"
LDR_RESULTS = LDR / "results"
EDIT_CODE = TRACK / "lcrc_local_edit_error_diagnosis_v1" / "code"

for _path in (str(EDIT_CODE), str(LDR_CODE), str(GORD_CODE), str(SEB_CODE), str(CRC_CODE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import gord_common as G          # noqa: E402  (also prepares the inherited imports)
import ldr_common as L           # noqa: E402
import ldr_models as LM          # noqa: E402
import ldr_train as LT           # noqa: E402
import seb_common as S           # noqa: E402

S.prepare_imports()

import crc_models as CRM         # noqa: E402
import gord_cache as GC          # noqa: E402
import gord_data as GD           # noqa: E402
import gord_models as GM         # noqa: E402
import gr_common as GR           # noqa: E402
import seb_data as SD            # noqa: E402
import seb_ego as SE             # noqa: E402
import seb_models as SM          # noqa: E402
import seb_train as ST           # noqa: E402

# ---------------------------------------------------------------------------
# inherited data / model identity
# ---------------------------------------------------------------------------

DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
EXPECTED_ROOT_ATOMS = {"train": 90514, "valid": 11467}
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
Z_DIM = S.Z_DIM                  # 556

GX_CHECKPOINT = S.GX_CHECKPOINT if hasattr(S, "GX_CHECKPOINT") else G.GX_CHECKPOINT
GX_UNIT = "GX-EGO2-s0"
GX_ENCODER_INIT_SHA256 = "c95e551d18446fe989f5ed4a9debedcf46fe29119cd3158658f48b29de514e6d"
READER_INIT_SHA256 = "2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3"
GX_FULL_INIT_SHA256 = "75fec2bc9c474fd3aa331db55ba03ad4671168e40f7a2d18ac4d12fabc47e6e3"
GX_ENCODER_PARAMS = 340485
GX_READER_PARAMS = 123649

# historical reference coordinates (read-only)
GX_HISTORY = {"best": 0.5880013407576922, "final": 0.6057809881113435,
              "last20": 0.6033203543110923}
GX_STRONG_FINAL_MAX = 0.6257809881113435      # final + 0.020
GX_STRONG_LAST20_MAX = 0.6233203543110923     # last20 + 0.020
GX_BEST_COORDINATE = 0.600
A4_HISTORY = {"best": 0.6170365767373043, "final": 0.6230164719508543,
              "last20": 0.6223504518218301}

PART_A_HISTORY = {
    "SN": {"best": 0.6671755279974212, "final": 0.669414934261476,
           "last20": 0.6692065050902694},
    "SN-D": {"best": 0.627291903780157, "final": 0.6338682522045057,
             "last20": 0.6336694624482169},
}
PART_A_HISTORY_INIT = "10b07f27bc2f379cf1a269ef9d65eb78f18ed77ba1732455cc5133e356fdae7a"

# batch-order identities
BATCH_ORDER_120 = "c7c3c97313f8099aa5760cc1709b4e370561af211b6311d605d7c2dd5a9bb02f"
BATCH_ORDER_360 = "85582e73fe41b9e3c8fa24a3ce13afb4de63f570ae5e7ec4e4055d889ebc39c6"

# ---------------------------------------------------------------------------
# Part A -- frozen representation, K=4, two new arms
# ---------------------------------------------------------------------------

PART_A_K = 4
PART_A_NEW_ARMS: tuple[str, ...] = ("SN-V", "SN-Q")
PART_A_HISTORICAL_ARMS: tuple[str, ...] = ("SN", "SN-D")
PART_A_ALL_ARMS: tuple[str, ...] = ("SN", "SN-V", "SN-Q", "SN-D")
PART_A_BLOCKS: dict[str, tuple[str, ...]] = {
    "SN": ("sum", "mean", "size"),
    "SN-V": ("sum", "mean", "second_moment", "size"),
    "SN-Q": ("sum", "mean", "learned_pooling", "size"),
    "SN-D": ("sum", "mean", "second_moment", "learned_pooling", "size"),
}
BLOCKS: dict[str, tuple[int, int]] = dict(L.BLOCKS)

# Part A training recipe (inherited verbatim from the previous round)
PART_A_SEED = 0
PART_A_EPOCHS = 120
PART_A_BATCH_SIZE = 128
PART_A_EVAL_BATCH_SIZE = 256
PART_A_PEAK_LR = 3.0e-4
PART_A_MIN_LR = 1.0e-5
PART_A_WEIGHT_DECAY = 1.0e-3
PART_A_GRAD_CLIP = 5.0
PART_A_ADAM_BETAS = (0.9, 0.999)
PART_A_ADAM_EPS = 1.0e-8

# ---------------------------------------------------------------------------
# Part B -- end-to-end GX-EGO2, five units
# ---------------------------------------------------------------------------

PART_B_ARMS: tuple[str, ...] = ("E128", "E4", "E4-CLEAN", "RAW4", "RAW128")
PART_B_PRIORITY: tuple[tuple[str, ...], ...] = (("E128", "E4"), ("E4-CLEAN",), ("RAW4", "RAW128"))
PART_B_SPEC: dict[str, dict[str, Any]] = {
    "E128":      {"input": "INHERITED", "k": 128, "reader": "FULL"},
    "E4":        {"input": "INHERITED", "k": 4,   "reader": "FULL"},
    "E4-CLEAN":  {"input": "INHERITED", "k": 4,   "reader": "SN-D"},
    "RAW4":      {"input": "RAW",       "k": 4,   "reader": "SN-D"},
    "RAW128":    {"input": "RAW",       "k": 128, "reader": "SN-D"},
}
RAW_ATOM_KEEP: tuple[tuple[int, int], ...] = ((0, 16), (16, 22), (22, 28))
RAW_BOND_KEEP: tuple[tuple[int, int], ...] = ((0, 5),)
RAW_NODE_DIMS = (16, 6, 6)
RAW_EDGE_DIMS = (5,)
NODE_INPUT_DIM = 51 + 9      # actual node_proj input width (spec: 51 atom + 9 scalars)
EDGE_INPUT_DIM = 13          # actual edge_proj input width
ORTHO_SEED = 20261202

# Part B training recipe -- inherited Rf verbatim
PART_B_SEED = 0
PART_B_EPOCHS = 360
PART_B_BATCH_SIZE = 128
PART_B_EVAL_BATCH_SIZE = 256
PART_B_STEPS_PER_EPOCH = 27
PART_B_TOTAL_STEPS = PART_B_EPOCHS * PART_B_STEPS_PER_EPOCH
PART_B_PEAK_LR = 1.0e-3
PART_B_MIN_LR = 1.0e-5
PART_B_WEIGHT_DECAY = 1.0e-5
PART_B_WARMUP_EPOCHS = 5
PART_B_GRAD_CLIP = 5.0
PART_B_ADAM_BETAS = (0.9, 0.999)
PART_B_ADAM_EPS = 1.0e-8
EGO_RADIUS = 2

# ---------------------------------------------------------------------------
# analysis / budgets
# ---------------------------------------------------------------------------

TOLERANCE = 0.020
BOOTSTRAP = {"n_resamples": 2000, "seed": 1703, "split": "valid"}
BUDGET = {
    "part_a_target_gpu_hours": 0.06,
    "part_a_hard_gpu_hours": 0.10,
    "part_b_target_gpu_hours": 1.08,
    "total_target_gpu_hours": 1.25,
    "total_hard_gpu_hours": 1.65,
    "wall_clock_hard_minutes": 100.0,
    "parallel_wall_clock_target_minutes": 60.0,
    "part_b_timing_precheck_epochs": 2,
    "part_b_timing_precheck_arm": "E128",
}


def node_input_mask(input_mode: str) -> np.ndarray:
    """Boolean 60-dim node mask; False columns are exactly zeroed."""
    if input_mode == "INHERITED":
        return np.ones(NODE_INPUT_DIM, dtype=bool)
    if input_mode != "RAW":
        raise KeyError(input_mode)
    mask = np.zeros(NODE_INPUT_DIM, dtype=bool)
    for lo, hi in RAW_ATOM_KEEP:
        mask[lo:hi] = True
    return mask


def edge_input_mask(input_mode: str) -> np.ndarray:
    """Boolean 13-dim bond mask; False columns are exactly zeroed."""
    if input_mode == "INHERITED":
        return np.ones(EDGE_INPUT_DIM, dtype=bool)
    if input_mode != "RAW":
        raise KeyError(input_mode)
    mask = np.zeros(EDGE_INPUT_DIM, dtype=bool)
    for lo, hi in RAW_BOND_KEEP:
        mask[lo:hi] = True
    return mask


def reader_mask(reader_kind: str) -> np.ndarray:
    if reader_kind == "FULL":
        return L.block_mask("FULL")
    if reader_kind == "SN-D":
        return L.block_mask("SN-D")
    raise KeyError(reader_kind)


def part_a_block_mask(arm: str) -> np.ndarray:
    if arm not in PART_A_BLOCKS:
        raise KeyError(arm)
    mask = np.zeros(Z_DIM, dtype=bool)
    for name in PART_A_BLOCKS[arm]:
        lo, hi = BLOCKS[name]
        mask[lo:hi] = True
    return mask


def input_audit_rows(spec) -> list[dict[str, Any]]:
    """Explicit whitelist audit table over the actual 60+13 input layout."""
    rows: list[dict[str, Any]] = []
    node_mask = node_input_mask("RAW")
    edge_mask = edge_input_mask("RAW")
    start = 0
    for field in spec.atom_feature_fields:
        lo, hi = start, start + int(field.dim)
        rows.append({
            "tensor": "atom_feat", "field": field.name, "source": field.source,
            "offset": lo, "dim": int(field.dim),
            "inherited": True, "raw": bool(node_mask[lo:hi].all()),
            "reason": ("whitelisted raw chemical label" if node_mask[lo:hi].all()
                       else "derived / non-whitelisted -> exact zero"),
        })
        start = hi
    if start != 51:
        raise RuntimeError(f"atom_feat layout {start} != 51")
    for field in spec.atom_scalar_fields:
        lo, hi = start, start + int(field.dim)
        rows.append({
            "tensor": "atom_scalar(raw)", "field": field.name, "source": field.source,
            "offset": lo, "dim": int(field.dim),
            "inherited": True, "raw": bool(node_mask[lo:hi].all()),
            "reason": "derived scalar -> exact zero after inherited standardisation",
        })
        start = hi
    if start != NODE_INPUT_DIM:
        raise RuntimeError(f"node layout {start} != {NODE_INPUT_DIM}")
    start = 0
    for field in spec.bond_feature_fields:
        lo, hi = start, start + int(field.dim)
        rows.append({
            "tensor": "bond_feat", "field": field.name, "source": field.source,
            "offset": lo, "dim": int(field.dim),
            "inherited": True, "raw": bool(edge_mask[lo:hi].all()),
            "reason": ("raw physical bond type" if edge_mask[lo:hi].all()
                       else "non-whitelisted bond descriptor / stereo label -> exact zero"),
        })
        start = hi
    if start != EDGE_INPUT_DIM:
        raise RuntimeError(f"edge layout {start} != {EDGE_INPUT_DIM}")
    return rows


# ---------------------------------------------------------------------------
# hashing / IO (same semantics as the inherited rounds)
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
    print(f"[els] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("els_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    reused = {
        "ldr_common.py": LDR_CODE / "ldr_common.py",
        "ldr_models.py": LDR_CODE / "ldr_models.py",
        "ldr_train.py": LDR_CODE / "ldr_train.py",
        "gord_common.py": GORD_CODE / "gord_common.py",
        "gord_cache.py": GORD_CODE / "gord_cache.py",
        "gord_data.py": GORD_CODE / "gord_data.py",
        "gord_models.py": GORD_CODE / "gord_models.py",
        "crc_models.py": CRC_CODE / "crc_models.py",
        "crc_data.py": CRC_CODE / "crc_data.py",
        "crc_common.py": CRC_CODE / "crc_common.py",
        "seb_common.py": SEB_CODE / "seb_common.py",
        "seb_data.py": SEB_CODE / "seb_data.py",
        "seb_models.py": SEB_CODE / "seb_models.py",
        "seb_ego.py": SEB_CODE / "seb_ego.py",
        "seb_train.py": SEB_CODE / "seb_train.py",
    }
    for name, path in reused.items():
        if path.is_file():
            out[f"reused/{name}"] = sha256_file(path)
    return out

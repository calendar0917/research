"""Frozen identity and constants for ``local_structure_computation_scope_diagnostic_v0``.

Six planned end-to-end GX-EGO2 arms, all seed 1, K=4, no reader Global:

    CLEAN-s1         inherited 60+13 local input, radius 2, SN-D
    RAW-s1           raw whitelist 28+5,          radius 2, SN-D
    CLEAN-V-s1       inherited 60+13 local input, radius 2, SN-V (Q disabled)
    LOCAL-s1         raw whitelist + ego-local derived descriptors, radius 2, SN-D
    INHERITED-NS-s1  inherited 60+13 minus all stereo fields, radius 2, SN-D
    RAW-R3-s1        raw whitelist 28+5,          radius 3, SN-D

Every arm starts from the seed-1 untrained GX-EGO2 trunk and the seed-1
CommonReader; no supervised historical weight is loaded.  Only Train is used to
fit statistics; Official Test is never constructed, read or evaluated.

LOCAL is the only arm whose atom/bond descriptors are recomputed inside each
rooted ego.  The recomputation calls the original definition code
(``adapters.lipo_atom_features`` / ``adapters.lipo_bond_features`` /
``lcrc_data._atom_scalars``) on the induced subgraph, never the molecule-level
cached descriptor arrays.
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

ROUND_ID = "local_structure_computation_scope_diagnostic_v0"
PROTOCOL_ID = "lscd-v0"
SCHEMA_RUN = "lscd-run-v1"
SCHEMA_CHECKS = "lscd-checks-v1"
SCHEMA_CHECKPOINT = "lscd-checkpoint-v1"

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
LDR = TRACK / "low_dimensional_readout_decomposition_v0"
LDR_CODE = LDR / "code"
ELS = TRACK / "end_to_end_local_response_sufficiency_v0"
ELS_CODE = ELS / "code"
ELS_RESULTS = ELS / "results"
PREP = TRACK / "lcrc_cross_task_preparation_v1"
PREP_CODE = PREP / "code"

for _path in (str(ELS_CODE), str(LDR_CODE), str(GORD_CODE), str(SEB_CODE),
              str(CRC_CODE), str(PREP_CODE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import seb_common as S          # noqa: E402
S.prepare_imports()

import adapters                 # noqa: E402
import crc_data as CRD          # noqa: E402
import crc_models as CRM        # noqa: E402
import feature_spec             # noqa: E402
import gr_common as GR          # noqa: E402
import gord_models as GM        # noqa: E402
import lcrc_data                # noqa: E402
import ldr_common as L          # noqa: E402
import ldr_models as LM         # noqa: E402
import molecular_graph as MG    # noqa: E402
import seb_data as SD           # noqa: E402
import seb_ego as SE            # noqa: E402
import seb_train as ST          # noqa: E402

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
NODE_INPUT_DIM = 51 + 9          # audited node_proj input width
EDGE_INPUT_DIM = 13              # audited edge_proj input width
K = 4
ORTHO_SEED = 20261202

GX_ENCODER_INIT_SEED0 = "c95e551d18446fe989f5ed4a9debedcf46fe29119cd3158658f48b29de514e6d"
READER_INIT_SEED0 = "2d15bc4255f2a792ba56a8f07f15db48459fabab32a1b4ad32139a8f626068f3"
GX_ENCODER_PARAMS = 340485
GX_READER_PARAMS = 123649

# historical reference coordinates (read-only)
GX_HISTORY = {"best": 0.5880013407576922, "final": 0.6057809881113435,
              "last20": 0.6033203543110923}
STRONG_FINAL_MAX = 0.6257809881113435
STRONG_LAST20_MAX = 0.6233203543110923
BEST_COORDINATE = 0.600
SEED0_ARMS = {
    "CLEAN-s1": {"arm": "E4-CLEAN", "best": 0.551457, "final": 0.565739,
                 "last20": 0.564007, "train_final": 0.114317},
    "RAW-s1": {"arm": "RAW4", "best": 0.609289, "final": 0.641820,
               "last20": 0.639754, "train_final": 0.131159},
}

# ---------------------------------------------------------------------------
# arms and masks
# ---------------------------------------------------------------------------

ARMS: tuple[str, ...] = (
    "CLEAN-s1", "RAW-s1", "CLEAN-V-s1", "LOCAL-s1",
    "INHERITED-NS-s1", "RAW-R3-s1",
)
ARM_SPEC: dict[str, dict[str, Any]] = {
    "CLEAN-s1":        {"input": "INHERITED",    "radius": 2, "reader": "SN-D"},
    "RAW-s1":          {"input": "RAW",          "radius": 2, "reader": "SN-D"},
    "CLEAN-V-s1":      {"input": "INHERITED",    "radius": 2, "reader": "SN-V"},
    "LOCAL-s1":        {"input": "LOCAL",        "radius": 2, "reader": "SN-D"},
    "INHERITED-NS-s1": {"input": "INHERITED-NS", "radius": 2, "reader": "SN-D"},
    "RAW-R3-s1":       {"input": "RAW",          "radius": 3, "reader": "SN-D"},
}
STAGE_A = ("CLEAN-s1", "RAW-s1")
STAGE_B1 = ("CLEAN-V-s1",)
STAGE_B2 = ("LOCAL-s1",)
STAGE_C = ("INHERITED-NS-s1", "RAW-R3-s1")

RAW_NODE_KEEP: tuple[tuple[int, int], ...] = ((0, 16), (16, 22), (22, 28))
RAW_EDGE_KEEP: tuple[tuple[int, int], ...] = ((0, 5),)
# stereo block in lipo_v1 bond features
STEREO_SLICE = (8, 13)

READER_BLOCKS: dict[str, tuple[str, ...]] = {
    "SN-D": ("sum", "mean", "second_moment", "learned_pooling", "size"),
    "SN-V": ("sum", "mean", "second_moment", "size"),
    "FULL": ("sum", "mean", "second_moment", "learned_pooling", "global", "size"),
}


def node_input_mask(input_mode: str) -> np.ndarray:
    """Boolean 60-dim node mask; False columns are exactly zeroed."""
    if input_mode in ("INHERITED", "INHERITED-NS", "LOCAL"):
        return np.ones(NODE_INPUT_DIM, dtype=bool)
    if input_mode != "RAW":
        raise KeyError(input_mode)
    mask = np.zeros(NODE_INPUT_DIM, dtype=bool)
    for lo, hi in RAW_NODE_KEEP:
        mask[lo:hi] = True
    return mask


def edge_input_mask(input_mode: str) -> np.ndarray:
    """Boolean 13-dim bond mask; False columns are exactly zeroed."""
    if input_mode == "INHERITED":
        return np.ones(EDGE_INPUT_DIM, dtype=bool)
    if input_mode == "RAW":
        mask = np.zeros(EDGE_INPUT_DIM, dtype=bool)
        for lo, hi in RAW_EDGE_KEEP:
            mask[lo:hi] = True
        return mask
    if input_mode in ("INHERITED-NS", "LOCAL"):
        mask = np.ones(EDGE_INPUT_DIM, dtype=bool)
        mask[slice(*STEREO_SLICE)] = False
        return mask
    raise KeyError(input_mode)


def reader_mask(reader_kind: str) -> np.ndarray:
    if reader_kind not in READER_BLOCKS:
        raise KeyError(reader_kind)
    mask = np.zeros(L.ORDINAL_UNITS, dtype=bool)
    for name in READER_BLOCKS[reader_kind]:
        lo, hi = L.BLOCKS[name]
        mask[lo:hi] = True
    return mask


def q_slice() -> slice:
    return slice(*L.BLOCKS["learned_pooling"])


def global_slice() -> slice:
    return slice(*L.BLOCKS["global"])


# ---------------------------------------------------------------------------
# training recipe (inherited Rf, seed 1)
# ---------------------------------------------------------------------------

SEED = 1
EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
STEPS_PER_EPOCH = 27
TOTAL_STEPS = EPOCHS * STEPS_PER_EPOCH
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8

TOLERANCE = 0.020
BOOTSTRAP = {"n_resamples": 2000, "seed": 1703, "split": "valid"}

BUDGET = {
    "total_target_gpu_hours": 1.45,
    "total_hard_gpu_hours": 1.80,
    "local_prep_cpu_target_minutes": 30.0,
    "timing_precheck_epochs": 2,
    "max_formal_units": 6,
}

# ---------------------------------------------------------------------------
# input field audit
# ---------------------------------------------------------------------------


def input_audit_rows(spec) -> list[dict[str, Any]]:
    """Field table for the inherited 60+13 layout and this round's masks."""
    rows: list[dict[str, Any]] = []
    start = 0
    for field in spec.atom_feature_fields:
        lo, hi = start, start + int(field.dim)
        raw = bool(node_input_mask("RAW")[lo:hi].all())
        rows.append({
            "tensor": "atom_feat", "field": field.name, "source": field.source,
            "offset": lo, "dim": int(field.dim),
            "raw": raw,
            "local_ego_computed": field.name not in ("atom_type", "formal_charge", "n_hydrogens"),
            "local_enabled": True,
            "reason": ("whitelisted raw chemical label" if raw
                       else "derived descriptor: recomputed inside the ego for LOCAL"),
        })
        start = hi
    if start != 51:
        raise RuntimeError(f"atom_feat layout {start} != 51")
    for field in spec.atom_scalar_fields:
        lo, hi = start, start + int(field.dim)
        rows.append({
            "tensor": "atom_scalar", "field": field.name, "source": field.source,
            "offset": lo, "dim": int(field.dim),
            "raw": False, "local_ego_computed": True, "local_enabled": True,
            "reason": "derived scalar: standardised with the inherited Train scaler, recomputed inside the ego for LOCAL",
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
            "raw": bool(edge_input_mask("RAW")[lo:hi].all()),
            "local_ego_computed": field.name != "bond_class",
            "local_enabled": bool(edge_input_mask("LOCAL")[lo:hi].all()),
            "reason": ("raw physical bond class" if field.name == "bond_class"
                       else ("stereo label: disabled in LOCAL / INHERITED-NS"
                             if field.name == "stereo"
                             else "derived bond descriptor: recomputed inside the ego for LOCAL")),
        })
        start = hi
    if start != EDGE_INPUT_DIM:
        raise RuntimeError(f"bond layout {start} != {EDGE_INPUT_DIM}")
    return rows


# ---------------------------------------------------------------------------
# derived LOCAL fields (names only; values come from the original code)
# ---------------------------------------------------------------------------

LOCAL_ATOM_DERIVED_FIELDS = (
    "degree", "in_ring", "min_ring_size", "ring_bond_count_over_4",
    "ring_bond_fraction", "incident_bond_class_fraction", "is_terminal",
    "is_fused_or_spiro",
)
LOCAL_ATOM_SCALARS = (
    "log1p_n_d2", "log1p_n_paths2", "closure_ratio", "log1p_degree",
    "in_ring", "min_ring_size_over_8", "ring_bond_count_over_4",
    "is_terminal", "is_fused_or_spiro",
)
LOCAL_BOND_DERIVED_FIELDS = (
    "is_ring", "exactly_one_endpoint_in_ring", "both_endpoints_in_ring",
)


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
    return GR.rmse(pred, target)


def log(message: str) -> None:
    print(f"[lscd] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("lscd_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    reused = {
        str(PREP_CODE / "adapters.py"): "adapters.py",
        str(PREP_CODE / "feature_spec.py"): "feature_spec.py",
        str(PREP_CODE / "lcrc_data.py"): "lcrc_data.py",
        str(PREP_CODE / "molecular_graph.py"): "molecular_graph.py",
        str(SEB_CODE / "seb_common.py"): "seb_common.py",
        str(SEB_CODE / "seb_data.py"): "seb_data.py",
        str(SEB_CODE / "seb_ego.py"): "seb_ego.py",
        str(SEB_CODE / "seb_train.py"): "seb_train.py",
        str(CRC_CODE / "crc_models.py"): "crc_models.py",
        str(CRC_CODE / "crc_data.py"): "crc_data.py",
        str(GORD_CODE / "gord_models.py"): "gord_models.py",
        str(LDR_CODE / "ldr_common.py"): "ldr_common.py",
        str(LDR_CODE / "ldr_models.py"): "ldr_models.py",
    }
    for path, name in reused.items():
        p = Path(path)
        if p.is_file():
            out[f"reused/{name}"] = sha256_file(p)
    return out


def bundle():
    return SD.load_bundle(verify=True)

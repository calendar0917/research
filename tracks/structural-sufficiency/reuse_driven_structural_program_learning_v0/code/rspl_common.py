"""Frozen constants, identity and IO for reuse_driven_structural_program_learning_v0.

The round reads exactly one real input file: the physically isolated Train/Valid
cache built by ``common_readout_confirmation_v1`` (Train 3360 / Valid 420, no
Test row, no Test target).  Its SHA-256 is checked before any other use.

Official Test is never accessed.  ``SPLITS`` is ``("train", "valid")`` and
``assert_split`` raises on anything else.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROUND_ID = "reuse_driven_structural_program_learning_v0"
PROTOCOL_ID = "rspl-v0"
SCHEMA_RUN = "rspl-run-v1"
SCHEMA_CHECKPOINT = "rspl-checkpoint-v1"
SCHEMA_CHECKS = "rspl-checks-v1"
SCHEMA_FAMILIES = "rspl-families-v1"
SCHEMA_SPLIT = "rspl-split-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
DATA = ROUND / "data"

DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}

#: The only real input file (read-only; owned by the confirmation round).
ISOLATED_CACHE = TRACK / "common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz"
ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"

#: Historical performance coordinates (read-only reference, best Valid raw RMSE).
HISTORY = {
    "L-COMMON-s0": 0.6295718323,
    "L-COMMON-s1": 0.6147501060,
    "GX-EGO2-s0": 0.5880013408,
    "GX-FIXED-s0": 0.5711874563,
    "HSFE-s0": 0.63484,
    "L-WIDE-s0": 0.6704486129,
}

# ---------------------------------------------------------------------------
# model / method constants (section 2-4)
# ---------------------------------------------------------------------------

D = 64
ATOM_HIDDEN = 128
EDGE_HIDDEN = 128
W_HIDDEN = 128
B_HIDDEN = 128
NODE_IN = 4 * D + 3
NODE_HIDDEN = 192
NODE_OUT = 128
ATTN_HEADS = 2
ATTN_HEAD_DIM = 64
N_DIST_BUCKETS = 11
GRAPH_IN = 3 * NODE_OUT + 1
GRAPH_HIDDEN1 = 256
GRAPH_HIDDEN2 = 128
DROPOUT = 0.10

#: C_H (section 6.3)
C_SHARED_OUT = 8
C_INPUTS = 23
C_FLAT = C_INPUTS * C_SHARED_OUT
C_HIDDEN = 32
C_OUT = 40

CANDIDATES: tuple[str, ...] = ("K-WW", "K-WL", "K-WF")

# ---------------------------------------------------------------------------
# recipe (section 8)
# ---------------------------------------------------------------------------

SEED = 0
SOURCE_EPOCHS = 240
SYNTH_SOURCE_EPOCHS = 200
FULL_EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 128
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8

ADAPT_LR = 2.0e-3
ADAPT_WEIGHT_DECAY = 1.0e-3
ADAPT_STEPS = 150
ADAPT_GRAD_CLIP = 5.0
SUPPORT_BUDGETS = (0, 8, 32)
METHODS: tuple[str, ...] = ("REUSE", "DIRECT", "REP", "FRESH", "UNBOUND")

# ---------------------------------------------------------------------------
# structure identity constants (section 5)
# ---------------------------------------------------------------------------

P5_EDGES = ((0, 1), (1, 2), (2, 3), (3, 4))
T5_EDGES = ((0, 1), (0, 2), (0, 3), (3, 4))
TEMPLATES = {"P5": P5_EDGES, "T5": T5_EDGES}
ROLE_TEMPLATE = {"D1": "P5", "D2": "T5", "E1": "P5", "E2": "T5"}
ROLE_ORDER = ("D1", "D2", "E1", "E2")
MIN_DOC_FREQ = 80
MAX_DOC_FREQ = 450
TARGET_DOC_FREQ = 128
POOL_PER_TEMPLATE = 128
BEAM_WIDTH = 16
MIN_SOURCE_POOL = 2200
MIN_EXCLUSIVE_SCAFFOLDS = 64
MIN_SUBSTRUCTURE_SUPPORT = 20
N_SUPPORT = 32
N_QUERY = 32
SUPPORT_BUDGETS_SPEC = (0, 8, 32)

#: Phase A synthetic constants (section 10)
SYNTH_SOURCEFIT = 3000
SYNTH_SOURCEDEV = 300
SYNTH_SUPPORT = 32
SYNTH_QUERY = 128
SYNTH_MIN_N = 8
SYNTH_MAX_N = 12
SYNTH_MAX_DEGREE = 4
SYNTH_N_TYPES = 4
SYNTH_TARGETS = {
    "D1": ("P5", (0, 1, 2, 1, 0)),
    "D2": ("T5", (0, 1, 2, 3, 0)),
    "E1": ("P5", (1, 2, 3, 2, 1)),
    "E2": ("T5", (1, 0, 3, 2, 1)),
}
SYNTH_GAMMA = {"D1": 1.0, "D2": -1.0, "E1": 1.4, "E2": -1.4}
GAMMA_GRID = tuple(np.round(np.arange(-2.0, 2.0 + 1e-9, 0.01), 6).tolist())

# ---------------------------------------------------------------------------
# decision thresholds (section 10.6 / 11.1 / 12.4)
# ---------------------------------------------------------------------------

SYNTH_PROMOTION = {
    "oracle_rmse_max_frac_std": 0.02,
    "reuse_source_dev_max_frac_std": 0.35,
    "m_reuse_max_frac_m_zero": 0.90,
    "m_reuse_max_frac_best_baseline": 0.90,
}
REAL_SIGNAL = {"gain_reuse_min": 0.02, "zero_gain_min": 0.02}
PERFORMANCE_COORDINATES = {"l_common": 0.630, "worth_research": 0.600, "gx_ego2": 0.588, "gx_fixed": 0.571}
ELIGIBILITY_FRAC_STD = 0.03
BOOTSTRAP = {"n_resamples": 1000, "seed": 1703}

# ---------------------------------------------------------------------------
# identity helpers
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
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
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
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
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
        "hostname": socket.gethostname(),
        "cwd": os.getcwd(),
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        out["device"] = {
            "index": int(torch.cuda.current_device()),
            "name": props.name,
            "total_memory": int(props.total_memory),
            "uuid": str(props.uuid),
        }
    return out


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.sqrt(np.mean(d * d)))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    d = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    return float(np.mean(np.abs(d)))


def log(message: str) -> None:
    print(f"[rspl] {message}", flush=True)


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("rspl_*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    out["configs/frozen.json"] = sha256_file(CONFIGS / "frozen.json")
    return out


def assert_split(split: str) -> str:
    if split not in SPLITS:
        raise PermissionError(f"split {split!r} is outside the frozen split set {SPLITS} (Official Test is never accessed)")
    return split


def scaffold_from_smiles(smiles: str) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse a permitted SMILES: {smiles!r}")
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def canonical_smiles(smiles: str) -> str:
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse a permitted SMILES: {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True)


_SMILES_SAFE = re.compile(r"^[A-Za-z0-9@+\-\[\]\(\)=#$:/\\%\.]+$")

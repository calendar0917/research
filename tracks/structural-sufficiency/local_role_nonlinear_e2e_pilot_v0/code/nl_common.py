"""Frozen constants, paths, data identity and small IO helpers.

Round: ``local_role_nonlinear_e2e_pilot_v0``.

The round reads exactly two frozen data sources:

* the physically isolated MolLipo Train/Valid cache
  ``common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz``;
* the frozen ``SRR-v0`` role-count cache and dictionary
  (``structure_role_response_v0/data``), verified by SHA-256 before use.

Official Test, Teacher checkpoints, Teacher pseudo-labels, GNN message passing,
learned pooling and the 42 global descriptors are never read or constructed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROUND_ID = "local_role_nonlinear_e2e_pilot_v0"
PROTOCOL_ID = "nlre-v0"
DATASET = "ogbg-mollipo"

SCHEMA_RUN = "nlre-run-v1"
SCHEMA_CHECKPOINT = "nlre-checkpoint-v1"
SCHEMA_CHECKS = "nlre-checks-v1"
SCHEMA_PERM = "nlre-perm-cache-v1"
SCHEMA_TIMING = "nlre-timing-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

DATA = ROUND / "data"
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
FIGURES = ROUND / "figures"
TESTS = ROUND / "tests"

SRR = TRACK / "structure_role_response_v0"
SRR_CODE = SRR / "code"
SRR_DATA = SRR / "data"
CRC = TRACK / "common_readout_confirmation_v1"
ISOLATED_CACHE = CRC / "data" / "mollipo_train_valid_v1.npz"
SRR_CACHE = SRR_DATA / "cache_v1.npz"
SRR_DICTIONARY = SRR_DATA / "dictionary_v1.npz"
SRR_DICTIONARY_JSON = SRR_DATA / "dictionary_v1.json"
SRR_CACHE_MANIFEST = SRR_DATA / "cache_manifest.json"

EXPECTED = {
    "isolated_cache": "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4",
    "srr_cache_v1": "8178ebc1326fc02e837df2cd7454ba28b8a03fb61a77af73e0ab8893a3fba6d2",
    "srr_dictionary_npz": "0eebb62d43562d7609fdf74bbb1ef323121416e0f2ef61c867dc57b1e561b375",
    "srr_dictionary_content": "82fc1fa74ace99ff8dd9f48e7fa7c21eef7350e60734849a715366c2c4f3976a",
    "srr_dictionary_role": "e75ea37a461af28dcebe75550d029a8aaa90ac569ad441be3739dda199790e32",
}

SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}
EXPECTED_ATOMS = {"train": 90514, "valid": 11467}
N_ROLES = 1018
K_RESPONSE = 4

#: frozen target scaler, inherited unchanged from SRR-v0
SCALER_MEAN = 2.1621607144740187
SCALER_STD = 1.211539840098397

#: training recipe, copied unchanged from SRR-v0 ``DICT-V`` (Rf recipe)
SEED = 0
EPOCHS = 360
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
STEPS_PER_EPOCH = 27
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-5
WEIGHT_DECAY = 1.0e-5
WARMUP_EPOCHS = 5
GRAD_CLIP = 5.0
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1.0e-8
PRED_HIDDEN = 192
PREDICTOR_DROPOUT = 0.10
LOSS = "mse_on_train_standardised_target"
EARLY_STOPPING = False

#: deterministic de-organisation stream
PERM_SEED = 1703
PERM_CACHE = DATA / "perm_v1.npz"
PERM_MANIFEST = DATA / "perm_manifest.json"

#: budget (A100 wall-clock hours)
BUDGET = {
    "target_a100_hours": 0.08,
    "hard_a100_hours": 0.15,
    "timing_precheck_epochs": 2,
}

#: paired bootstrap
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 1703

#: fixed decision thresholds
BRANCH_A_FINAL_MAX = 0.680
BRANCH_A_PERM_MINUS_LOG_MIN = 0.030
BRANCH_B_TRAIN_MAX = 0.35
BRANCH_B_FINAL_MIN = 0.720

#: arms: name -> (hidden width r, input transform, dropout p, X variant)
ARMS: dict[str, dict[str, Any]] = {
    "NL-R16-RAW": {"r": 16, "transform": "raw", "dropout": 0.0, "variant": "orig"},
    "NL-R32-LOG": {"r": 32, "transform": "log1p", "dropout": 0.1, "variant": "orig"},
    "NL-R64-LOG": {"r": 64, "transform": "log1p", "dropout": 0.2, "variant": "orig"},
    "NL-R32-LOG-PERM": {"r": 32, "transform": "log1p", "dropout": 0.1, "variant": "perm"},
}
ARM_ORDER = ("NL-R16-RAW", "NL-R32-LOG", "NL-R64-LOG", "NL-R32-LOG-PERM")
MAIN_ARMS = ("NL-R16-RAW", "NL-R32-LOG", "NL-R64-LOG")
PERM_ARM = "NL-R32-LOG-PERM"

#: historical references (not retrained in this round)
REFERENCE = {
    "RAW-GNN-V_s0": {
        "final_valid_rmse": 0.6295152191216795,
        "last20_valid_rmse": 0.626065171380659,
        "best_valid_rmse": 0.6037466031933965,
        "params": 464646,
        "predictions": SRR / "results" / "RAW-GNN-V_s0" / "final_predictions.npz",
        "run": SRR / "results" / "RAW-GNN-V_s0" / "run.json",
    },
    "DICT-COUNT_s0": {
        "final_valid_rmse": 0.7827688222618935,
        "last20_valid_rmse": 0.782229490378404,
        "best_valid_rmse": 0.7719559048920508,
        "params": 196225,
        "predictions": SRR / "results" / "DICT-COUNT_s0" / "final_predictions.npz",
        "run": SRR / "results" / "DICT-COUNT_s0" / "run.json",
    },
    "DICT-V_s0": {
        "final_valid_rmse": 0.787535620959525,
        "last20_valid_rmse": 0.7875704748254224,
        "best_valid_rmse": 0.7605869013427448,
        "params": 7145,
        "predictions": SRR / "results" / "DICT-V_s0" / "final_predictions.npz",
        "run": SRR / "results" / "DICT-V_s0" / "run.json",
    },
}
TEACHER_PROBE_REFERENCE = {"name": "MLP(X_G) frozen Teacher probe", "valid_rmse": 0.6551}


# ---------------------------------------------------------------------------
# hashing / IO
# ---------------------------------------------------------------------------


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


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


def sha256_json(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str))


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


def code_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for path in sorted(CODE_DIR.glob("*.py")):
        out[f"code/{path.name}"] = sha256_file(path)
    for path in sorted(TESTS.glob("*.py")):
        out[f"tests/{path.name}"] = sha256_file(path)
    out["PROTOCOL.md"] = sha256_file(ROUND / "PROTOCOL.md")
    out["configs/experiment.yaml"] = sha256_file(CONFIGS / "experiment.yaml")
    return out


def log(message: str) -> None:
    print(f"[nlre] {message}", flush=True)


def rmse(pred: np.ndarray, target: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=np.float64).reshape(-1)
    target = np.asarray(target, dtype=np.float64).reshape(-1)
    if pred.shape != target.shape:
        raise RuntimeError(f"RMSE shape mismatch {pred.shape} vs {target.shape}")
    return float(np.sqrt(np.mean((pred - target) ** 2)))


def mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred, np.float64) - np.asarray(target, np.float64))))


def ensure_srr_path() -> None:
    s = str(SRR_CODE)
    if s not in sys.path:
        sys.path.insert(0, s)


class RepoOpenAudit:
    """Runtime audit of every repo-local file opened by this process.

    Installed from the CLI entry point.  It records repo-relative paths and
    flags Teacher / pseudo-label / Official-Test-looking names, so the zero
    Teacher and no-Test claims are backed by the actual run.
    """

    def __init__(self) -> None:
        self.paths: set[str] = set()
        self.installed = False
        self._root = str(REPO) + os.sep

    def install(self) -> None:
        if self.installed:
            return
        root = self._root

        def _hook(event: str, args: Any) -> None:
            if event != "open" or not args:
                return
            try:
                path = os.path.abspath(os.fspath(args[0]))
            except (TypeError, ValueError):
                return
            if path.startswith(root):
                self.paths.add(path)

        sys.addaudithook(_hook)
        self.installed = True

    def summary(self) -> dict[str, Any]:
        rel = sorted(os.path.relpath(p, str(REPO)) for p in self.paths)
        forbidden = [p for p in rel if any(
            token in p.lower() for token in ("teacher", "pseudo", "official_test"))]
        return {
            "n_repo_files_opened": len(rel),
            "files": rel,
            "forbidden": forbidden,
            "passes": not forbidden,
        }

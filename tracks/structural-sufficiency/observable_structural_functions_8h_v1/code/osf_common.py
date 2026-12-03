"""Frozen constants, identity, staged label access for ``observable_structural_functions_8h_v1``.

One real input file only:
``tracks/structural-sufficiency/common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz``
(SHA-256 ``f737da46...``, Official Train 3360 / Valid 420, no Test row).

The scientific claim of this round is *conditional* on a staged access pattern:

* ``mechanism`` stages may read labels only for SourceFit rows and the support
  rows of the D families;
* the ``discovery`` (D) stage may read D **query** labels (they are used to
  select, not to fit);
* the independent evaluation (E) stage is written twice: a *predict* command
  that is forbidden to read any E query label and a *score* command that is
  allowed to read them after the predictions are sealed;
* ``full`` training may read every Train row, but only after ``E_SEALED.json``
  exists, and never any Valid label except through the official evaluation.

Every read goes through :class:`LabelStore`, which appends to an audit log.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

ROUND_ID = "observable_structural_functions_8h_v1"
PROTOCOL_ID = "osf8h-v1"
SCHEMA_FIT = "osf8h-fit-v1"
SCHEMA_PRED = "osf8h-pred-v1"
SCHEMA_SYNTH = "osf8h-synth-v1"

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

CRC = TRACK / "common_readout_confirmation_v1"
CRC_CODE = CRC / "code"
RSPL = TRACK / "reuse_driven_structural_program_learning_v0"
RSPL_CODE = RSPL / "code"
RSPL_MANIFEST = RSPL / "analysis/split_manifest.json"
GR = TRACK / "gnn_route_clarification_8h_v1"
GR_CODE = GR / "code"

DATA = CRC / "data"
ISOLATED_CACHE = DATA / "mollipo_train_valid_v1.npz"
ISOLATED_SHA256 = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"
ISOLATED_MANIFEST = DATA / "manifest.json"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RESULTS = ROUND / "results"
SYNTH = ROUND / "synth"

DATASET = "ogbg-mollipo"
SPLITS: tuple[str, ...] = ("train", "valid")
EXPECTED_SPLIT_SIZES = {"train": 3360, "valid": 420}

#: the round's structural record species (``W`` is split by centre degree)
SPECIES: tuple[str, ...] = ("V", "E", "W0", "W1", "P5", "T5")
K_LOCAL = {"V": 24, "E": 24, "W0": 32, "W1": 32}
CHANNELS = 4
#: layout: index = channel * PER_CHANNEL + offset[species] + k
SPECIES_OFFSET = {"V": 0, "E": 24, "W0": 48, "W1": 80}
PER_CHANNEL = 112           # 24 + 24 + 32 + 32, the frozen "112 local coefficient positions"
N_COEF = CHANNELS * PER_CHANNEL  # 448 -> 896 unknowns (n and d)

#: local split basis
BASIS_SCALE = 1.0
N_FIELDS = {"V": 9, "E": 21, "W0": 33, "W1": 33}

#: context vector (graph + anchor-relative topology), section 4
CONTEXT_DIM = 10

#: the four public operations of the new binding language
N_OP = 4
OP_NAMES = ("avg", "max", "min", "prod")
P5_CALLS = ((0, 1, 2), (2, 3, 4))
T5_CALLS = ((1, 0, 2), (0, 3, 4))
#: REWIRE alternative pairings (P5 middle window against both end windows; T5
#: the two left windows against the shared right window), averaged afterwards
P5_REWIRE = (((1, 2, 3), (0, 1, 2)), ((1, 2, 3), (2, 3, 4)))
T5_REWIRE = (((1, 0, 3), (0, 3, 4)), ((2, 0, 3), (0, 3, 4)))

#: fitting
IRLS_ROUNDS = 3
RIDGE_STAGE1 = 1.0e-4
PI_RIDGE = 1.0e-3
D_BOUND = (0.25, 4.0)
N_BOUND_RATIO = 8.0
SCALE_TOL = 1e-10
K_BUDGETS = (0, 4, 8, 16, 32)
N_SUPPORT = 32
N_QUERY = 32

#: performance recipe (inherited verbatim from crc-v1 / gr Rf)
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

HISTORY = {
    "GX-FIXED-s0": {"best": 0.5711874563, "final": 0.5898375460, "last20": 0.5841787277,
                    "gpu_h": 0.1387002339},
    "GX-EGO2-s0": {"best": 0.5880013408, "final": 0.605781, "last20": 0.603320,
                   "gpu_h": 0.216},
}

#: wall-clock start recorded when the round is taken over (UTC)
WALL_START_UTC = "2026-12-03T15:38:56Z"
WALL_START_BJ = "2026-12-03T23:38:56+08:00"
BASE_SHA = "9934383b94666dbdec28acee75fc79f16764401b"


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


def sha256_json(payload: Any) -> str:
    return sha256_text(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str))


def rng_from(*parts: Any) -> np.random.Generator:
    """Deterministic PCG64 stream derived from the given stable parts."""
    text = "osf8h|" + "|".join(str(p) for p in parts)
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little")
    return np.random.Generator(np.random.PCG64(seed))


def normal_matrix(*parts: Any, shape: tuple[int, int]) -> np.ndarray:
    return rng_from(*parts).standard_normal(shape)


def atomic_write_text(path: Path | str, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(text)
    tmp.replace(path)


def write_json(path: Path | str, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=1, sort_keys=True, default=str) + "\n")


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def log(message: str) -> None:
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[osf8h {stamp}Z] {message}", flush=True)


def environment() -> dict[str, Any]:
    return {
        "round": ROUND_ID,
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "beijing": time.strftime("%Y-%m-%dT%H:%M:%S%z", time.localtime()),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cpu_count": os.cpu_count(),
        "git_head": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                   capture_output=True, text=True).stdout.strip(),
        "git_branch": subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
                                     capture_output=True, text=True).stdout.strip(),
    }


# ---------------------------------------------------------------------------
# split manifest (the frozen mechanism partition, read-only)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Family:
    role: str
    template: str
    key: tuple[int, ...]
    support_rows: tuple[int, ...]
    query_rows: tuple[int, ...]

    def as_json(self) -> dict[str, Any]:
        return {"role": self.role, "template": self.template, "key": list(self.key),
                "support_rows": list(self.support_rows), "query_rows": list(self.query_rows)}


@dataclass(frozen=True)
class SplitManifest:
    source_fit_rows: np.ndarray
    source_dev_rows: np.ndarray
    source_pool_rows: np.ndarray
    families: dict[str, Family]
    row_ids: np.ndarray
    sha256: dict[str, str]

    def rows(self, name: str) -> np.ndarray:
        if name == "source_fit":
            return self.source_fit_rows
        if name == "source_dev":
            return self.source_dev_rows
        return self.families[name].support_rows if name.endswith("_support") else self.families[name].query_rows


def load_split_manifest() -> SplitManifest:
    raw = read_json(RSPL_MANIFEST)
    payload = json.loads(json.dumps(raw, sort_keys=True))
    families = {}
    for role, fam in raw["families"].items():
        families[role] = Family(
            role=role,
            template=str(fam["template"]),
            key=tuple(int(x) for x in fam["canonical_key"]),
            support_rows=tuple(int(x) for x in fam["support_rows"]),
            query_rows=tuple(int(x) for x in fam["query_rows"]),
        )
    if tuple(sorted(families)) != ("D1", "D2", "E1", "E2"):
        raise RuntimeError(f"unexpected family set: {sorted(families)}")
    # the split manifest digest is a file-level identity (the JSON layout is stable)
    digest = sha256_file(RSPL_MANIFEST)
    manifest = SplitManifest(
        source_fit_rows=np.asarray(raw["source_fit_rows"], dtype=np.int64),
        source_dev_rows=np.asarray(raw["source_dev_rows"], dtype=np.int64),
        source_pool_rows=np.asarray(raw["source_pool_rows"], dtype=np.int64),
        families=families,
        row_ids=np.asarray(raw["row_ids"], dtype=np.int64),
        sha256={"file": digest, **{k: str(v) for k, v in raw["sha256"].items()}},
    )
    if manifest.source_fit_rows.size != 2027 or manifest.source_dev_rows.size != 226:
        raise RuntimeError("source split sizes drifted from the frozen 2027/226")
    for role, fam in families.items():
        if len(fam.support_rows) != N_SUPPORT or len(fam.query_rows) != N_QUERY:
            raise RuntimeError(f"{role}: support/query sizes drifted")
        if set(fam.support_rows) & set(fam.query_rows):
            raise RuntimeError(f"{role}: support and query overlap")
    return manifest


# ---------------------------------------------------------------------------
# staged label access
# ---------------------------------------------------------------------------


class LabelAccessError(PermissionError):
    pass


@dataclass
class LabelStore:
    """The only legal way to touch a real label vector.

    ``stage`` names the scientific stage; every read is logged.  The policy is
    deliberately conservative: a stage declares which row sets it may read, and
    an unlisted row set is a hard error (never a warning).
    """

    train: np.ndarray                  # (3360,) raw labels, cache-local order
    valid: np.ndarray                  # (420,)
    train_row_ids: np.ndarray
    valid_row_ids: np.ndarray
    manifest: SplitManifest
    log_path: Path | None = None
    stage: str = "unset"
    _allowed: dict[str, set[int]] = field(default_factory=dict)
    _reads: list[dict[str, Any]] = field(default_factory=list)

    # -- policy -----------------------------------------------------------
    def policy(self, stage: str, allowed: Mapping[str, Iterable[int]] | None = None,
               *, strict: bool = True) -> None:
        self.stage = str(stage)
        if allowed is None:
            allowed = {}
        self._allowed = {str(k): set(int(x) for x in v) for k, v in allowed.items()}
        self._strict = bool(strict)

    def allow(self, name: str, rows: Iterable[int]) -> None:
        self._allowed.setdefault(str(name), set()).update(int(x) for x in rows)

    _strict: bool = True

    def _rows_of(self, split: str, rows: Sequence[int]) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64)
        if split == "train":
            return rows
        if split == "valid":
            if not self._strict:
                return rows
            raise LabelAccessError("Valid labels are only readable through the official evaluation path")
        raise LabelAccessError(f"unknown split {split!r}")

    def labels(self, split: str, rows: Sequence[int], *, purpose: str = "") -> np.ndarray:
        rows = self._rows_of(split, rows)
        missing = [int(r) for r in rows.tolist() if int(r) not in self._allowed.get(split, set())]
        if missing and self._strict:
            raise LabelAccessError(
                f"stage {self.stage!r} may not read {len(missing)} {split} label(s) "
                f"(purpose={purpose!r}, first={missing[:5]})")
        record = {"stage": self.stage, "split": split, "n": int(rows.size), "purpose": purpose,
                  "sha256": sha256_array(np.asarray(
                      (self.train if split == "train" else self.valid)[rows]))}
        self._reads.append(record)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        return np.asarray((self.train if split == "train" else self.valid)[rows], dtype=np.float64)

    def rows(self, name: str) -> np.ndarray:
        """Named row set from the frozen manifest."""
        if name in ("source_fit", "source_dev", "source_pool"):
            return getattr(self.manifest, f"{name}_rows")
        role, _, part = name.partition("_")
        fam = self.manifest.families[role]
        return np.asarray(fam.support_rows if part == "support" else fam.query_rows, dtype=np.int64)

    def reports(self) -> list[dict[str, Any]]:
        return list(self._reads)


# ---------------------------------------------------------------------------
# E seal
# ---------------------------------------------------------------------------


def seal_path() -> Path:
    return ANALYSIS / "E_SEALED.json"


def is_sealed() -> bool:
    return seal_path().is_file()


def require_seal(context: str) -> dict[str, Any]:
    if not is_sealed():
        raise PermissionError(f"{context}: E is not sealed yet (analysis/E_SEALED.json missing)")
    return read_json(seal_path())


def write_seal(payload: Mapping[str, Any]) -> None:
    write_json(seal_path(), {**payload, "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})

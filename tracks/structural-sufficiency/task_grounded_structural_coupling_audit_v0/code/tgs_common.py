"""Shared paths, frozen constants and IO for the two-site coupling audit.

Round: ``task_grounded_structural_coupling_audit_v0``

Everything read here is frozen and read-only.  No model is trained.  No new
label is generated.  Official Test is never indexed: PCQM labels are read
through the frozen ``pcqm_labels_trainvalid.npy`` row array, and only rows that
belong to the frozen Train1M prefix or to the Official Valid cache are used.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROUND_DIR = CODE_DIR.parent
TRACK_DIR = ROUND_DIR.parent
REPO_ROOT = TRACK_DIR.parents[1]

ANALYSIS_DIR = ROUND_DIR / "analysis"
CONFIG_DIR = ROUND_DIR / "configs"
FIG_DIR = ROUND_DIR / "figures"
for _p in (ANALYSIS_DIR, CONFIG_DIR, FIG_DIR):
    _p.mkdir(parents=True, exist_ok=True)

SFEC0_DIR = TRACK_DIR / "structural_functional_equivalence_v0"
SFEC0_CODE = SFEC0_DIR / "code"
SFEC0_DATA = SFEC0_DIR / "data"
SFEC1_DIR = TRACK_DIR / "structural_functional_equivalence_followup_v1"
SFEC1_DATA = SFEC1_DIR / "data"
SSTA_DIR = TRACK_DIR / "structural_state_action_v0"
SSTA_CODE = SSTA_DIR / "code"
SED_CODE = TRACK_DIR / "structural_effect_diagnosis_v0" / "code"
LCW_DIR = TRACK_DIR / "lcrc_pcqm4mv2_efficiency_width_v1"
LCW_CODE = LCW_DIR / "code"
LCW_CHECKPOINT = LCW_DIR / "runs" / "PCQM_W3_1M" / "checkpoint_best_valid.pt"
LC_OLD_DIR = TRACK_DIR / "lcrc_pcqm4mv2_transfer_pilot_v1"
LC_OLD_CACHE = LC_OLD_DIR / "cache"
LC_OLD_ANALYSIS = LC_OLD_DIR / "analysis"

CRC_DIR = TRACK_DIR / "common_readout_confirmation_v1"
LIPO_NPZ = CRC_DIR / "data" / "mollipo_train_valid_v1.npz"
LIPO_SPLIT = TRACK_DIR / "acra_relation_generalization_pilot_v1" / "data" / "split_train_sub_dev.json"

ZINC_ROW = REPO_ROOT / "data" / "ZINC" / "subset" / "processed" / "train.pt"

for _p in (str(SFEC0_CODE), str(SFEC1_DATA), str(SSTA_CODE), str(SED_CODE), str(LCW_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

ROUND_ID = "task_grounded_structural_coupling_audit_v0"
SCHEMA = "tgs-v0"
SEED = 0

#: fixed cut-limit constants, frozen before any label read
MAX_PENDANT = 8
MIN_PENDANT = 1
MIN_CORE_ATOMS = 4
MAX_RECT_PER_CORE = 16
PCQM_TRAIN_CONTEXT_CAP = 100_000
PCQM_VALID_CONTEXT_CAP = 30_000
DIST_BINS = ("1-2", "3-4", "5-6", "7+")
RIDGE_LAMBDA = 0.01
BOOTSTRAP = 2000

#: status strings
INSUFFICIENT = "INSUFFICIENT_TWO_SITE_SUPPORT"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def key_hash(text: str) -> int:
    """Fixed, order-stable 64-bit hash used for every rank/split decision."""
    raw = hashlib.sha256(b"tgs|" + text.encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big")


def write_json(name: str, payload: Any) -> Path:
    path = ANALYSIS_DIR / name
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    return path


def read_json(name: str) -> Any:
    return json.loads((ANALYSIS_DIR / name).read_text())


def write_csv(name: str, header: list[str], rows: list[list[Any]]) -> Path:
    path = ANALYSIS_DIR / name
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(",".join(header) + "\n")
        for row in rows:
            fh.write(",".join(_csv_cell(x) for x in row) + "\n")
    return path


def _csv_cell(x: Any) -> str:
    if isinstance(x, float):
        return f"{x:.10g}"
    s = str(x)
    if any(c in s for c in ',"\n'):
        return '"' + s.replace('"', '""') + '"'
    return s


def peak_rss_gb() -> float:
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 ** 2)


def dist_bin(d: int) -> str:
    if d <= 2:
        return "1-2"
    if d <= 4:
        return "3-4"
    if d <= 6:
        return "5-6"
    return "7+"


def core_size_bin(n: int) -> str:
    if n <= 6:
        return "4-6"
    if n <= 10:
        return "7-10"
    if n <= 16:
        return "11-16"
    return "17+"


def thread_limit(n: int = 16) -> int:
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    return n

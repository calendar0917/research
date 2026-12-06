"""Shared plumbing for the structural-credit-transfer pilot (SCT v0).

The round reuses, read-only:

* ``zinc_composition_transfer_v1`` support sets (``B`` / ``D_plus`` / ``D_minus``
  / ``Q_target`` / ``Q_background`` / ``M`` on official-train rows) and its
  rooted radius-1/2 keys (``keys.npz``),
* ``zinc_local_relation_composition_v1`` carrier (LCRC-A), feature cache and
  frozen recipe helpers,
* ``zinc_arch_discovery_v1`` plumbing (hashing, JSON, environment, RNG).

Nothing here trains, evaluates or selects anything.  Row-level label access
control lives in ``sct_labels.py``; this module never returns a label.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
REPO = ROUND.parents[2]
SSUF = ROUND.parent

ZCT = SSUF / "zinc_composition_transfer_v1"
LCRC = SSUF / "zinc_local_relation_composition_v1"
ARCH = SSUF / "zinc_arch_discovery_v1" / "code"

for _p in (str(LCRC / "code"), str(ARCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ad_common as C  # noqa: E402
import lc_common as L  # noqa: E402
import lc_data as LD  # noqa: E402

CACHE = ROUND / "cache"          # git-ignored local cache of verified pointers
RUNS = ROUND / "runs"            # git-ignored run artefacts
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
FIGURES = ROUND / "figures"
PREDICTIONS = ROUND / "predictions"

ROUND_ID = "structural-credit-transfer-pilot-v0"

# ---- frozen asset pointers (verified by sct_assets.audit_identity) ---------
ZCT_KEYS = ZCT / "cache" / "keys.npz"
ZCT_KEYS_SHA = "5c5e21721e9c397cd379697bfdcbfd7b0feb128e180ae03ae7bd611408b80d9e"
ZCT_SUPPORT = ZCT / "cache" / "support_sets.npz"
ZCT_SUPPORT_SHA = "075a89fcdf047a92da9d755b3809c9a73682bd7aff01b508c16f67c11f9bffdd"
ZCT_MANIFEST = ZCT / "analysis" / "support_manifest.json"
ZCT_MANIFEST_SHA_EXPECT = "?"  # filled at audit time (recorded, not enforced)
LCRC_TRAIN = LCRC / "cache" / "lc_train.pt"
LCRC_TRAIN_SHA = "8777494f7745ff5a9a8e3d2913cae8102ad84d267e54fb65235d7eff4c3a6cb2"
LCRC_NORM = LCRC / "analysis" / "norm.json"
LCRC_NORM_FP = "8c3e88137f18ca6841758b5779b57d7362d9dd57c2c29db2067f822cafd1c89f"
LCRC_CONFIG = LCRC / "configs" / "lcrc_v1.json"

log = C.log
now = C.utcnow
sha256_file = C.sha256_file
sha256_array = C.sha256_array
write_json = C.write_json
read_json = C.read_json
environment = C.environment
state_hash = C.state_hash
cpu_state = C.cpu_state
parameter_count = C.parameter_count
atomic_save = C.atomic_torch_save
isolated_rng = C.isolated_rng


def git_commit() -> str:
    try:
        return C.git_commit()
    except Exception:
        return "unknown"


def ensure_dir(path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def track_rel(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO))
    except Exception:
        return str(path)


def sha256_json(obj) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def array_fingerprint(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays):
        a = np.ascontiguousarray(np.asarray(arrays[k]))
        h.update(k.encode())
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def require_file(path: Path, sha: str | None = None) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"missing required asset {track_rel(p)}")
    got = sha256_file(p)
    if sha is not None and got != sha:
        raise RuntimeError(f"sha256 mismatch for {track_rel(p)}: {got} != {sha}")
    return {"path": track_rel(p), "sha256": got, "size": p.stat().st_size}


def load_zct_keys() -> dict:
    require_file(ZCT_KEYS, ZCT_KEYS_SHA)
    return dict(np.load(ZCT_KEYS))


def load_support() -> dict:
    require_file(ZCT_SUPPORT, ZCT_SUPPORT_SHA)
    z = np.load(ZCT_SUPPORT)
    return {k: np.asarray(z[k]) for k in z.files}


def load_lcrc_train() -> dict:
    require_file(LCRC_TRAIN, LCRC_TRAIN_SHA)
    return LD.load_cache("train")


def load_norm() -> dict:
    norm = LD.load_norm()
    fp = LD.norm_fingerprint(norm)
    if fp != LCRC_NORM_FP:
        raise RuntimeError(f"normalisation fingerprint {fp} != frozen {LCRC_NORM_FP}")
    return norm


__all__ = [
    "CODE_DIR", "ROUND", "REPO", "SSUF", "ZCT", "LCRC", "CACHE", "RUNS",
    "ANALYSIS", "CONFIGS", "FIGURES", "PREDICTIONS", "ROUND_ID", "C", "L", "LD",
    "log", "now", "sha256_file", "sha256_array", "sha256_json", "array_fingerprint",
    "write_json", "read_json", "environment", "state_hash", "cpu_state",
    "parameter_count", "atomic_save", "isolated_rng", "git_commit", "ensure_dir",
    "track_rel", "require_file", "load_zct_keys", "load_support", "load_lcrc_train",
    "load_norm",
]

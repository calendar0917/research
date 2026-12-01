"""Round-local paths, constants and IO for the crossed structural supervision round.

Round: ``crossed_structural_supervision_transfer_v0`` (track
``structural-sufficiency``).

Historical code is imported **read-only**:

* ``zinc_composition_transfer_v1/code`` (``zct_*``) for the radius-1/radius-2
  keys, the historical support sets, the P3-Null model builder and the frozen
  ``fit_batches`` donor-slot schedule;
* ``zinc_arch_discovery_v1/code`` (``ad_*``) and ``zinc_recipe_trunk_v2/code``
  (``ad2_*``) for the frozen data cache, collate/evaluate helpers and Recipe B.

The v0 partial-environment cache is read-only input; nothing in this round
writes into a historical directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ROUND_ID = "crossed-structural-supervision-transfer-v0"
TRACK_ID = "structural-sufficiency"
SEED = 0

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = TRACK.parents[1]

V0 = TRACK / "partial_structural_supervision_transfer_v0"
ZCT = TRACK / "zinc_composition_transfer_v1"
ZAD = TRACK / "zinc_arch_discovery_v1"
ZRT = TRACK / "zinc_recipe_trunk_v2"

for _p in (str(ZCT / "code"), str(ZAD / "code"), str(ZRT / "code")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ad_common as AC  # noqa: E402  (read-only historical plumbing)

ANALYSIS = ROUND / "analysis"
CACHE = ROUND / "cache"
RUNS = ROUND / "runs"
CONFIGS = ROUND / "configs"
TESTS = ROUND / "tests"

# ---------------------------------------------------------------------------
# Reused assets (read-only)
# ---------------------------------------------------------------------------

KEYS_NPZ = ZCT / "cache" / "keys.npz"
SUPPORT_SETS_NPZ = ZCT / "cache" / "support_sets.npz"
SUPPORT_MANIFEST = ZCT / "analysis" / "support_manifest.json"
SUPPORT_MANIFEST_CACHE = ZCT / "cache" / "support_manifest.json"
V0_PARTIAL_ENVS = V0 / "cache" / "partial_envs.npz"
V0_PARTIAL_DEFINITIONS = V0 / "analysis" / "partial_definitions.json"

#: frozen identities recorded by the historical rounds
EXPECTED = {
    "keys_npz_sha256": "5c5e21721e9c397cd379697bfdcbfd7b0feb128e180ae03ae7bd611408b80d9e",
    "support_sets_sha256": "075a89fcdf047a92da9d755b3809c9a73682bd7aff01b508c16f67c11f9bffdd",
    "support_manifest_sha256": "6f0ae4073f688290b8e4e7c7e42d3747b4d8d609788938938fbe0316de6b2d82",
    "partial_envs_sha256": "6789015386662da564152a32b805c5669835aead7c18b9a3b575e7376a60923f",
    "ssl_encoder_sha256": "006fabc11efede091420fc2126ef2ef1c46cb3948ab91648a96843c0352bfa97",
    "train_labels_sha256": "f0222d20f99c63e54c182a772824f34a570665e9d774eab5cf3407824435d30e",
    "seed0_initial_state_sha256": "21963b431329532f7b2411845c06e00eece54d0ddbb64774a63719b791716a30",
    "n_key1": 489,
    "n_key2": 12583,
    "n_train": 10000,
    "n_valid": 1000,
    "n_atoms_train": 231664,
    "parameter_count": 413505,
}

#: historical set sizes
N_H_OLD = 90
N_U_OLD = 7549
N_MONITOR = 1000
N_OFFICIAL_VALID = 1000

# ---------------------------------------------------------------------------
# Frozen design constants (see PROTOCOL.md)
# ---------------------------------------------------------------------------

N_PAIRS = 451            # donor pairs (0-indexed procedure, see protocol)
MAX_PAIRS_PER_ROOT = 4
N_TARGET_PAIRS = 40      # (h_A, h_B) pairs
MAX_ATTEMPTS = 8         # attempt = 0..7
PAIR_SEED_BASE = 20261201
BACKGROUND_SEED_BASE = 20261301
Q_BACKGROUND_SIZE = 500
DONOR_POOL_SIZE = 650
MIN_DONOR_POOL = 451

KEY_DF_TRAIN_LO = 5
KEY_DF_TRAIN_HI = 25
KEY_DF_U_OLD_MIN = 5
ROOT_K1_TRAIN_MIN = 50
SUPPORT_RATIO_MAX = 2.0
Q_SIZE_LO = 150
Q_SIZE_HI = 400
Q_RATIO_MAX = 1.5
MIN_EVALUABLE_KEYS = 25
MIN_EVAL_COVERAGE = 0.80
MIN_F_TRAIN = 6000
MIN_MEDIAN_R = 1.20
MIN_FRACTION_R_GT1 = 0.70
MAX_MEDIAN_ABS_SMD = 0.10
MAX_ABS_SMD = 0.35
MAX_K2_TYPE_RELDIF_F = 0.03
MAX_K2_TYPE_RELDIF_D = 0.15
MAX_COVERAGE_MEAN_ABS_DIFF = 0.02
SEARCH_BUDGET_SECONDS = 900.0

#: decision thresholds (PROTOCOL §11)
PROMISING_D_A = -0.005
PROMISING_D_B = -0.005
PROMISING_CROSS = -0.007
BACKGROUND_IMBALANCE = 0.005
VALID_SUBGROUP_MIN = 30

BOOTSTRAP = 2000
BOOT_SEED_D_A = 0
BOOT_SEED_D_B = 13
BOOT_SEED_CROSS = 1
BOOT_SEED_BACKGROUND = 29

ARMS = ("A", "B")


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def log(msg: str) -> None:
    print(msg, flush=True)


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    """Historical row/label hash: float32 bytes only (ad_common semantics)."""
    return hashlib.sha256(np.ascontiguousarray(np.asarray(a, dtype=np.float32)).tobytes()).hexdigest()


def array_content_hashes(arrays: Mapping[str, np.ndarray]) -> dict[str, str]:
    """Typed content hash, byte-identical to the historical ``array_content_hashes``."""
    out: dict[str, str] = {}
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h = hashlib.sha256()
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
        out[name] = h.hexdigest()
    return out


def _json_default(obj: Any):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"not JSON serialisable: {type(obj)!r}")


def json_dump(path: Path | str, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=False,
                              default=_json_default, sort_keys=True) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def json_load(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_save_npz(path: Path | str, **arrays: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def repo_rel(path: Path | str) -> str:
    p = Path(path).resolve()
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def git_state() -> dict[str, Any]:
    def _run(args: list[str]) -> str:
        return subprocess.check_output(["git", "-C", str(REPO), *args],
                                       stderr=subprocess.DEVNULL).decode().strip()

    try:
        commit = _run(["rev-parse", "HEAD"])
        branch = _run(["rev-parse", "--abbrev-ref", "HEAD"])
        subject = _run(["log", "-1", "--format=%s"])
        dirty = bool(_run(["status", "--porcelain"]))
    except Exception as exc:  # pragma: no cover - git is always available here
        return {"error": repr(exc)}
    return {"git_commit": commit, "git_branch": branch,
            "git_subject": subject, "git_dirty": dirty}


def env_state() -> dict[str, Any]:
    import torch

    out = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": platform.node(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
    }
    if torch.cuda.is_available():
        out["gpu_names"] = [torch.cuda.get_device_name(i)
                            for i in range(torch.cuda.device_count())]
    return out


# ---------------------------------------------------------------------------
# Frozen data access
# ---------------------------------------------------------------------------


def load_keys() -> dict[str, Any]:
    d = dict(np.load(KEYS_NPZ))
    require(int(d["n_key1"]) == EXPECTED["n_key1"], "keys.npz n_key1 changed")
    require(int(d["n_key2"]) == EXPECTED["n_key2"], "keys.npz n_key2 changed")
    return d


def load_support() -> tuple[dict[str, Any], dict[str, Any]]:
    sup = dict(np.load(SUPPORT_SETS_NPZ))
    manifest = json_load(SUPPORT_MANIFEST)
    return sup, manifest


def load_graph_only() -> tuple[dict[str, Any], np.ndarray]:
    """Load the frozen official-train cache without its feature blocks.

    Returns ``(graph, labels)``.  ``labels`` is used **only** for hashing in the
    asset verification stage; the build never reads any label value.  The full
    cache is deleted before returning so the resident set stays ~50 MB.
    """
    import torch

    full = torch.load(ZAD / "cache" / "ad_train.pt", map_location="cpu", weights_only=False)
    graph = {
        "n_molecules": int(full["n_molecules"]),
        "atom_ptr": np.asarray(full["atom_ptr"], dtype=np.int64),
        "atom_type": np.asarray(full["atom_type"], dtype=np.int64),
        "bond_ptr": np.asarray(full["bond_ptr"], dtype=np.int64),
        "bond_index": np.asarray(full["bond_index"], dtype=np.int64),
        "bond_type": np.asarray(full["bond_type"], dtype=np.int64),
        "labels": np.asarray(full["labels"], dtype=np.float64),
    }
    labels = graph.pop("labels")
    del full
    return graph, labels


def load_train_graph_and_labels() -> tuple[dict[str, Any], np.ndarray]:
    """Only used by preflight/analysis where the label *hash* is checked."""
    return load_graph_only()


def load_train_labels() -> np.ndarray:
    import torch

    full = torch.load(ZAD / "cache" / "ad_train.pt", map_location="cpu", weights_only=False)
    y = np.asarray(full["labels"], dtype=np.float64)
    del full
    return y


def load_valid_labels() -> np.ndarray:
    import torch

    full = torch.load(ZAD / "cache" / "ad_valid.pt", map_location="cpu", weights_only=False)
    y = np.asarray(full["labels"], dtype=np.float64)
    del full
    return y


def load_model(norm: dict, seed: int, device):
    import zct_train as ZT

    return ZT.build_model(norm, seed, device)


# ---------------------------------------------------------------------------
# Small numerical helpers shared by build/evaluate
# ---------------------------------------------------------------------------


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation with average ranks (ties handled)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    ra = _average_ranks(a)
    rb = _average_ranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    den = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def _average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    sorted_x = x[order]
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and sorted_x[j] == sorted_x[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def quantiles(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return {}
    q = np.quantile(x, [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    return {"min": float(q[0]), "p10": float(q[1]), "p25": float(q[2]),
            "median": float(q[3]), "p75": float(q[4]), "p90": float(q[5]),
            "max": float(q[6]), "mean": float(x.mean()), "std": float(x.std())}


def distribution_summary(x: np.ndarray) -> dict[str, float]:
    return quantiles(x)

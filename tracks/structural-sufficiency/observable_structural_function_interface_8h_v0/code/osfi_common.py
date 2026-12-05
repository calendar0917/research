"""Shared paths, hashing, frozen-file identities and metric helpers.

Round: ``observable_structural_function_interface_8h_v0``.

This module is deliberately dependency-free apart from numpy so that the
label-free preparation stages (panel freeze, cut freeze, support audit) can run
on a CPU-only worker with mmap access to the historical caches.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

ROUND_ID = "observable_structural_function_interface_8h_v0"
_HERE = Path(__file__).resolve().parent
TASK = _HERE.parent
SSUF = TASK.parent
REPO = SSUF.parent.parent

CODE = TASK / "code"
CONFIGS = TASK / "configs"
ANALYSIS = TASK / "analysis"
DATA = TASK / "data"
RESULTS = TASK / "results"
FIGURES = TASK / "figures"
TESTS = TASK / "tests"
CACHE = DATA / "cache"

#: historical read-only assets (exact paths; each is SHA-pinned at use time).
PARTNER = SSUF
LIPO_NPZ = PARTNER / "common_readout_confirmation_v1/data/mollipo_train_valid_v1.npz"
LIPO_NPZ_SHA = "f737da46f8ca4c9b0b9b29ac00a6016a2268655fc79777ba71d29587cddd38c4"
D0_SPLIT = PARTNER / "acra_relation_generalization_pilot_v1/data/split_train_sub_dev.json"
D0_SPLIT_SHA = "675289f6f997008d44fdabb4ab65350459fe5bccc5e1e5703e31e31fd794e845"
CATALOGUE = PARTNER / "response_dictionary_task_transfer_s0_v1/analysis/structure/catalogue_pairs.csv"
CATALOGUE_SHA = "64186ac5397e7cfca635f7aa620a5fe3fd60df65e750a2bbae0ccfb14ec14bcc"
CANDIDATE_CUTS = PARTNER / "response_dictionary_task_transfer_s0_v1/analysis/structure/candidate_cuts.csv.gz"
CANDIDATE_CUTS_SHA = "13a7028c073738cb0f625465d1e1268014688e936af5bd212e6388faf10e3470"
ZINC_DATA = SSUF / "zinc_arch_discovery_v1/cache"
ZINC_TRAIN = ZINC_DATA / "ad_train.pt"
ZINC_VALID = ZINC_DATA / "ad_valid.pt"
SFEC = SSUF / "structural_functional_equivalence_v0/data/cells_pcqm_train_1m"
SFEC_LABELS = PARTNER / "structural_functional_equivalence_followup_v1/data/pcqm_labels.npy"
PCQM_CACHE = SSUF / "lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_train1m"
PCQM_GIDS = PCQM_CACHE / "gids.npy"
PCQM_SMILES = PCQM_CACHE / "smiles.jsonl"

EXPECTED_SHA = {
    "lipo_npz": LIPO_NPZ_SHA,
    "d0_split": D0_SPLIT_SHA,
    "catalogue_pairs": CATALOGUE_SHA,
    "candidate_cuts": CANDIDATE_CUTS_SHA,
}

#: The frozen cut rule (identical to SFEC v0 ``configs/sfec_v0.json``).
CUT = {
    "max_small_side_atoms": 8,
    "min_context_atoms": 6,
    "min_context_to_small_ratio": 2.0,
    "single_bond_code": 1,
    "stereo": True,
}

SALTS = {
    "cut": "osfi-v0/cut|",
    "context_split": "osfi-v0/context-split|",
    "panel_order": "osfi-v0/panel-order|",
    "cell_pick": "osfi-v0/cell-pick|",
    "pair_order": "osfi-v0/pair-order|",
    "case_pick": "osfi-v0/case-pick|",
}

N_BOOT = 2000
BOOT_SEED = 1703


# --------------------------------------------------------------------------- io
def ensure_dirs() -> None:
    for d in (CONFIGS, ANALYSIS, DATA, RESULTS, FIGURES, CACHE):
        d.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path | str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def digest_int(text: str) -> int:
    return int(sha256_text(text)[:16], 16)


def hash_mod(text: str, mod: int = 100) -> int:
    return digest_int(text) % mod


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, sort_keys=True, ensure_ascii=False)
        fh.write("\n")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns))
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    import csv

    with Path(path).open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_sha(path: Path, name: str) -> str:
    got = sha256_file(path)
    want = EXPECTED_SHA[name]
    if got != want:
        raise RuntimeError(f"{name} sha256 {got} != frozen {want}")
    return got


# ----------------------------------------------------------------------- metrics
def mae(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    return float(np.sqrt(np.mean((y - p) ** 2))) if len(y) else float("nan")


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float("nan")
    sa, sb = a.std(), b.std()
    if sa <= 1e-12 or sb <= 1e-12:
        return float("nan")
    return float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))


def boot_ci(values: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED,
            reduce: str = "mean") -> list[float] | float:
    """Percentile bootstrap CI of the mean (or of an already reduced vector)."""
    v = np.asarray(values, dtype=np.float64)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    if reduce == "mean":
        stat = v[idx].mean(1)
    elif reduce == "median":
        stat = np.median(v[idx], axis=1)
    else:  # pragma: no cover
        raise ValueError(reduce)
    return [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def boot_ci_groups(values: np.ndarray, groups: np.ndarray, n_boot: int = N_BOOT,
                   seed: int = BOOT_SEED) -> dict[str, Any]:
    """Group-equal (macro) mean with a bootstrap that resamples whole groups."""
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    per = np.full(len(uniq), np.nan)
    for i in range(len(uniq)):
        sel = inv == i
        if sel.any():
            per[i] = values[sel].mean()
    ok = np.isfinite(per)
    per = per[ok]
    if len(per) == 0:
        return {"macro": float("nan"), "ci": [float("nan")] * 2, "n_groups": 0}
    rng = np.random.default_rng(seed)
    draws = per[rng.integers(0, len(per), size=(n_boot, len(per)))].mean(1)
    return {
        "macro": float(per.mean()),
        "ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))],
        "n_groups": int(len(per)),
    }


def macro_over_groups(values: np.ndarray, groups: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if len(uniq) == 0:
        return float("nan")
    return float(np.mean([values[groups == g].mean() for g in uniq]))


def direction_accuracy(true: np.ndarray, pred: np.ndarray, floor: float = 0.0) -> dict[str, Any]:
    t = np.asarray(true, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    keep = np.abs(t) > floor
    if not keep.any():
        return {"n": 0, "acc": float("nan")}
    agree = (np.sign(t[keep]) == np.sign(p[keep]))
    return {"n": int(keep.sum()), "acc": float(agree.mean())}


def amplitude_ratio(true: np.ndarray, pred: np.ndarray) -> float:
    t = np.asarray(true, dtype=np.float64)
    p = np.asarray(pred, dtype=np.float64)
    num = np.sum(p * t)
    den = np.sum(t * t)
    if den <= 1e-12:
        return float("nan")
    return float(num / den)


# ------------------------------------------------------------------------ misc
def set_seed(seed: int) -> None:
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def env_info() -> dict[str, Any]:
    import platform
    import sys

    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "round": ROUND_ID,
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name(0)
            info["device_count"] = int(torch.cuda.device_count())
    except Exception as exc:  # pragma: no cover
        info["torch_error"] = repr(exc)
    return info


def git_sha() -> str:
    import subprocess

    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # pragma: no cover
        return "unknown"


def git_dirty() -> bool:
    import subprocess

    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True,
                             text=True, check=True).stdout
        return bool(out.strip())
    except Exception:  # pragma: no cover
        return True


def fmt(value: Any, nd: int = 4) -> str:
    if isinstance(value, float):
        if math.isnan(value):
            return "nan"
        return f"{value:.{nd}f}"
    return str(value)


def summarize_ci(entry: dict[str, Any], nd: int = 4) -> str:
    ci = entry.get("ci") or [float("nan"), float("nan")]
    return f"{fmt(entry.get('macro', float('nan')), nd)} [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"


def iter_chunks(n: int, size: int) -> Iterable[slice]:
    for s in range(0, n, size):
        yield slice(s, min(n, s + size))

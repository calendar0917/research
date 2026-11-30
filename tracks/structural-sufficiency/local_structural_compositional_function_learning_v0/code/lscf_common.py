"""LSCF-v0 shared layer.

Round: ``local-structural-compositional-function-learning-v0``.

Hard contract (inherited from SPBA-v0, read-only):
* labels exist only for official Train u Valid rows (3780);
* D_fit 2659 / D_check 701 / Official Train 3360 / Official Valid 420;
* Official Test is never read, never predicted, never scored.
* frozen structural vocabulary / splits / scaffolds / checkpoints are reused.

Nothing here re-discovers a vocabulary or touches test labels.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
DATA = ROUND / "data"
FIGURES = ANALYSIS / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
SPBA = SS / "structural_predictive_bottleneck_audit_v0"
USK = SS / "understandable_structural_knowledge_v0"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"
GWIC = SS / "graph_word_incidence_composition_pilot_v0"

for p in (SPBA / "code", USK / "code", MSDS / "code", GWIC / "code"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import spba_common as C  # noqa: E402  (frozen predecessor: splits, labels, metrics)

ROUND_ID = "local-structural-compositional-function-learning-v0"
SEED = 0
RECIPE = dict(C.RECIPE)  # unified protocol, 240 epochs

# reader recipe (protocol §4.2 / §5.1)
READER = {
    "optimizer": "AdamW", "lr": 1e-3, "weight_decay": 1e-4,
    "batch_molecules": 128, "epochs": 120, "gradient_clip": 5.0,
    "scheduler": None, "dropout": 0.1, "seed": 0,
}

# frozen checkpoint / prediction assets used read-only
FROZEN = {
    "P-GINE2": SPBA / "runs" / "P-GINE2" / "best.pt",
    "P-R2": SPBA / "runs" / "P-R2" / "best.pt",
    "P-GINE5": SPBA / "runs" / "P-GINE5" / "best.pt",
    "P-COUNT": SPBA / "runs" / "P-COUNT" / "best.pt",
}

# OGB categorical cardinalities (official schema)
ATOM_DIMS = [119, 5, 12, 12, 10, 6, 6, 2, 2]
BOND_DIMS = [5, 6, 2]
SLOTS = 4
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
DESC_DIM = SLOTS * sum(ATOM_DIMS) + SLOTS + len(PAIRS) + len(PAIRS) * sum(BOND_DIMS)


def write_json(path: Path | str, payload: Any) -> str:
    return C.write_json(path, payload)


def read_json(path: Path | str) -> Any:
    return C.read_json(path)


def write_csv(path: Path | str, rows: Sequence[Mapping[str, Any]]) -> str:
    return C.write_csv(path, rows)


def rel(path: Path | str) -> str:
    return C.rel(path)


def sha256_file(path: Path | str) -> str:
    return C.sha256_file(path)


def array_sha256(a: np.ndarray) -> str:
    return C.array_sha256(a)


def git_state() -> dict[str, Any]:
    return C.git_state()


def environment() -> dict[str, Any]:
    import torch

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "numpy": np.__version__,
        "cpu_count": _cpu_count(),
    }


def _cpu_count() -> int:
    import os

    return int(os.cpu_count() or 0)


def rows() -> dict[str, np.ndarray]:
    return C.rows()


def labels() -> np.ndarray:
    return C.labels()


def allowed_rows() -> np.ndarray:
    r = rows()
    out = np.sort(np.union1d(r["train"], r["valid"]))
    C.check_no_test(out, "allowed rows")
    return out


def fit_folds() -> np.ndarray:
    return C.fit_folds()


def scaffolds() -> np.ndarray:
    return C.scaffolds()


def target_scaler() -> tuple[float, float]:
    y = labels()
    fit = rows()["fit"]
    return float(y[fit].mean()), float(y[fit].std())


def full_vocab_size34() -> int:
    """Number of frozen FULL vocabulary types at order 3/4 (label-free)."""
    d = C.design_data()
    return int(sum(1 for i in range(len(d.keys))
                   if str(d.granularity[i]) == "FULL"
                   and str(d.family[i]) in ("size-3", "size-4")))


def seed_everything(seed: int = SEED) -> None:
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def paired_contrast(pred_base: np.ndarray, pred_cand: np.ndarray,
                    y: np.ndarray, split: str,
                    n_boot: int = 1000) -> dict[str, Any]:
    """Paired scaffold-cluster bootstrap, gain = RMSE_base - RMSE_cand."""
    r = rows()
    idx = r[split]
    C.check_no_test(idx, split)
    boot = C.bootstrap_indices(idx, n_boot=n_boot, seed=SEED)
    scaf = scaffolds()[idx]
    _, inv = np.unique(scaf, return_inverse=True)
    out = C.paired_scaffold_bootstrap(y[idx], pred_base[idx], pred_cand[idx],
                                      inv, int(inv.max()) + 1, boot)
    out["split"] = split
    out["n"] = int(idx.size)
    return out

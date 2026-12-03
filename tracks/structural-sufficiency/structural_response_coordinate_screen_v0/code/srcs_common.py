"""Shared, label-free data and IO helpers for the response-coordinate screen.

This module never reads a property value.  Label access is isolated in
``TrainLabelVault`` and is restricted to the frozen official Train 1M rows.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pyarrow.parquet as pq


CODE_DIR = Path(__file__).resolve().parent
ROUND_DIR = CODE_DIR.parent
REPO_ROOT = ROUND_DIR.parents[2]
CONFIG_PATH = ROUND_DIR / "configs" / "frozen.json"
PARENT_DATA = ROUND_DIR.parent / "structural_functional_equivalence_v0" / "data"
PARENT_PREFIX = PARENT_DATA / "cells_pcqm_train_1m"
TRAIN_GIDS_PATH = (
    REPO_ROOT
    / "tracks/structural-sufficiency/lcrc_pcqm4mv2_transfer_pilot_v1/cache/pcqm_train1m/gids.npy"
)
LABEL_CACHE_PATH = (
    ROUND_DIR.parent
    / "structural_functional_equivalence_followup_v1/data/pcqm_labels.npy"
)
MANIFEST_PATH = ROUND_DIR / "panel_manifest.csv"
METRICS_PATH = ROUND_DIR / "metrics.json"
PANEL_BUILD_PATH = ROUND_DIR / "panel_build.json"


# ---------------------------------------------------------------------------
# basic IO
# ---------------------------------------------------------------------------


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"not JSON serializable: {type(obj)}")


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        if not np.isfinite(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def write_json(path: Path | str, payload: Any) -> Path:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(
            _sanitize_json(payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=_json_default,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path | str, rows: Iterable[Mapping[str, Any]], columns=None) -> Path:
    path = Path(path)
    rows = list(rows)
    if columns is None:
        columns = list(rows[0].keys()) if rows else []
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_value(row.get(k)) for k in columns})
    tmp.replace(path)
    return path


def _csv_value(value: Any) -> Any:
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.12g}"
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if value is None:
        return ""
    return value


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:
        return "UNKNOWN"


def git_dirty() -> bool:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        return bool(out.strip())
    except Exception:
        return True


def environment_snapshot() -> dict[str, Any]:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "git_commit": git_commit(),
        "git_dirty": git_dirty(),
        "pid": os.getpid(),
        "OMP_NUM_THREADS": int(os.environ.get("OMP_NUM_THREADS", "0") or 0),
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024),
    }


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


# ---------------------------------------------------------------------------
# exact cells (structure only)
# ---------------------------------------------------------------------------


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def _parquet_columns(path: Path, columns=None) -> dict[str, np.ndarray]:
    table = pq.read_table(path, columns=columns)
    return {name: table[name].to_numpy(zero_copy_only=False) for name in table.column_names}


@dataclass
class ExactCells:
    # one row per exact (C_id, rank, bond_type)
    ctx: np.ndarray          # int64 C_id
    rank: np.ndarray         # int8 primary SFEC rank 0..63
    mol: np.ndarray          # int32 molecule id in the 1M cache
    row_id: np.ndarray       # int64 official CSV row index
    cell_key: np.ndarray     # int64 ctx*64+rank, sorted
    # context-major lists
    ctx_present: np.ndarray  # int32 present C_ids
    ctx_start: np.ndarray    # int64 offsets into ctx_rank/ctx_mol
    ctx_end: np.ndarray
    ctx_rank: np.ndarray     # int8 ranks in context-major order
    ctx_mol: np.ndarray      # int32 mol ids in context-major order
    # context metadata
    n_ctx_total: int
    C_key: list[str]
    C_q: np.ndarray
    C_n: np.ndarray
    ctx_hash64: np.ndarray   # uint64 blake2b of C_key
    # rank metadata
    S_key: list[str]         # length 64, indexed by rank
    S_id: np.ndarray         # length 64, S_id for each rank
    # molecule metadata indexed by mol id
    mol_key: list[str]
    mol_n_atoms: np.ndarray
    # bitsets [64, n_words]
    bits: np.ndarray
    # replay of filtering
    n_raw_rows: int
    n_primary_rows: int
    n_cells_including_duplicate_rows: int
    bond_types: list[int]

    def get_cell_mol(self, ctx_id: int, rank: int) -> int:
        key = int(ctx_id) * 64 + int(rank)
        pos = int(np.searchsorted(self.cell_key, key))
        if pos >= len(self.cell_key) or int(self.cell_key[pos]) != key:
            return -1
        return int(self.mol[pos])

    def get_cell_row_id(self, ctx_id: int, rank: int) -> int:
        key = int(ctx_id) * 64 + int(rank)
        pos = int(np.searchsorted(self.cell_key, key))
        if pos >= len(self.cell_key) or int(self.cell_key[pos]) != key:
            return -1
        return int(self.row_id[pos])

    def context_ranks(self, ctx_id: int) -> tuple[np.ndarray, np.ndarray]:
        pos = int(np.searchsorted(self.ctx_present, int(ctx_id)))
        if pos >= len(self.ctx_present) or int(self.ctx_present[pos]) != int(ctx_id):
            return np.zeros(0, dtype=np.int8), np.zeros(0, dtype=np.int32)
        a, b = int(self.ctx_start[pos]), int(self.ctx_end[pos])
        return self.ctx_rank[a:b], self.ctx_mol[a:b]


def build_exact_cells(cfg: dict[str, Any] | None = None) -> ExactCells:
    cfg = cfg or load_config()
    bond_type = int(cfg["data"]["bond_type"])

    cells = _load_npz(PARENT_PREFIX.with_suffix(".npz"))
    universe = _load_npz(Path(str(PARENT_PREFIX) + ".universe.npz"))
    Ctab = _parquet_columns(
        PARENT_PREFIX.with_suffix(".C.parquet"),
        columns=["C_id", "C_key", "q_id", "nC"],
    )
    Stab = _parquet_columns(PARENT_PREFIX.with_suffix(".S.parquet"))
    Mtab = _parquet_columns(
        PARENT_PREFIX.with_suffix(".M.parquet"),
        columns=["mol_id", "mol_key", "row_id", "n_atoms"],
    )

    primary = np.asarray(universe["primary"], dtype=bool)
    rank_of_sid = np.asarray(universe["rank"], dtype=np.int64)
    train_mask = np.asarray(universe["train_mask"], dtype=bool)

    n_raw = len(cells["row_id"])
    mask = train_mask & primary[cells["S_id"]] & (cells["bond_type"] == bond_type)
    n_primary = int(mask.sum())
    ctx = cells["C_id"][mask].astype(np.int64)
    rank = rank_of_sid[cells["S_id"][mask]].astype(np.int64)
    mol = cells["mol_id"][mask].astype(np.int64)
    row_id = cells["row_id"][mask].astype(np.int64)

    # strict primary rank validity and single bond type
    assert np.all(rank >= 0) and np.all(rank < 64), "primary rank out of range"
    bond_types = sorted(int(x) for x in np.unique(cells["bond_type"][mask]).tolist())
    assert bond_types == [bond_type], bond_types

    # sort by exact cell key, then molecule/row for deterministic first row
    order = np.lexsort((row_id, mol, rank, ctx))
    ctx = ctx[order]
    rank = rank[order]
    mol = mol[order]
    row_id = row_id[order]

    # one cell per (ctx, rank); verify exactly one molecule identity
    new_cell = np.r_[True, (ctx[1:] != ctx[:-1]) | (rank[1:] != rank[:-1])]
    starts = np.flatnonzero(new_cell)
    ends = np.r_[starts[1:], len(ctx)]
    cell_ctx = ctx[starts]
    cell_rank = rank[starts]
    cell_mol = mol[starts]
    cell_row = row_id[starts]
    for a, b in zip(starts.tolist(), ends.tolist()):
        if len(np.unique(mol[a:b])) != 1:
            raise RuntimeError(
                f"cell {int(ctx[a])},{int(rank[a])} contains multiple molecule identities"
            )

    # rank -> exact S_id and S_key
    S_id = np.full(64, -1, dtype=np.int64)
    S_key = [""] * 64
    for sid, r in enumerate(rank_of_sid.tolist()):
        if 0 <= r < 64:
            if S_id[r] != -1:
                raise RuntimeError(f"rank {r} occurs for multiple S_id")
            S_id[r] = int(sid)
            S_key[r] = str(Stab["S_key"][sid])
    assert np.all(S_id >= 0), "missing primary rank"

    # context present list and context-major rank/mol
    ordc = np.argsort(cell_ctx, kind="stable")
    ctx_sorted = cell_ctx[ordc]
    rank_sorted = cell_rank[ordc]
    mol_sorted = cell_mol[ordc]
    ctx_present = np.unique(ctx_sorted)
    ctx_start = np.flatnonzero(np.r_[True, ctx_sorted[1:] != ctx_sorted[:-1]])
    ctx_end = np.r_[ctx_start[1:], len(ctx_sorted)]

    n_ctx_total = int(max(int(Ctab["C_id"].max()), int(ctx_sorted.max())) + 1)
    C_key = [str(x) for x in Ctab["C_key"]]
    C_q = np.asarray(Ctab["q_id"], dtype=np.int64)
    C_n = np.asarray(Ctab["nC"], dtype=np.int64)

    # fixed context hash
    ctx_hash64 = np.empty(n_ctx_total, dtype=np.uint64)
    for cid in range(n_ctx_total):
        ctx_hash64[cid] = int.from_bytes(
            hashlib.blake2b(
                (cfg["panel"]["hash_salts"]["context"] + C_key[cid]).encode("utf-8"),
                digest_size=8,
            ).digest(),
            "little",
        )

    # molecule metadata indexed by parent mol id
    mol_key = [str(x) for x in Mtab["mol_key"]]
    mol_n_atoms = np.asarray(Mtab["n_atoms"], dtype=np.int64)

    # bitsets over contexts, one per rank
    n_words = (n_ctx_total + 63) // 64
    bits = np.zeros((64, n_words), dtype=np.uint64)
    idx = ctx_sorted // 64
    bit = (ctx_sorted % 64).astype(np.uint64)
    vals = np.left_shift(np.uint64(1), bit)
    np.bitwise_or.at(bits, (rank_sorted, idx), vals)

    return ExactCells(
        ctx=cell_ctx.astype(np.int64),
        rank=cell_rank.astype(np.int8),
        mol=cell_mol.astype(np.int32),
        row_id=cell_row.astype(np.int64),
        cell_key=(cell_ctx * 64 + cell_rank).astype(np.int64),
        ctx_present=ctx_present.astype(np.int32),
        ctx_start=ctx_start.astype(np.int64),
        ctx_end=ctx_end.astype(np.int64),
        ctx_rank=rank_sorted.astype(np.int8),
        ctx_mol=mol_sorted.astype(np.int32),
        n_ctx_total=n_ctx_total,
        C_key=C_key,
        C_q=C_q,
        C_n=C_n,
        ctx_hash64=ctx_hash64,
        S_key=S_key,
        S_id=S_id,
        mol_key=mol_key,
        mol_n_atoms=mol_n_atoms,
        bits=bits,
        n_raw_rows=n_raw,
        n_primary_rows=n_primary,
        n_cells_including_duplicate_rows=len(ctx),
        bond_types=bond_types,
    )


# ---------------------------------------------------------------------------
# Train-only label access
# ---------------------------------------------------------------------------


class TrainLabelVault:
    """Read labels only at official Train 1M row ids, via a memory map.

    The backing ``pcqm_labels.npy`` is a row-indexed vector produced by the
    parent SFEC v1 round from the official CSV.  It is never materialised in
    full here.  Every requested row id must be in the frozen Train 1M ``gids``
    array before the mmap is indexed.
    """

    def __init__(
        self,
        train_gids_path: Path | str = TRAIN_GIDS_PATH,
        label_path: Path | str = LABEL_CACHE_PATH,
    ) -> None:
        self.train_gids_path = Path(train_gids_path)
        self.label_path = Path(label_path)
        gids = np.load(self.train_gids_path)
        self.gids = np.sort(np.asarray(gids, dtype=np.int64).reshape(-1))
        self.labels = np.load(self.label_path, mmap_mode="r")
        if self.labels.ndim != 1 or len(self.labels) != 3_746_620:
            raise RuntimeError(f"unexpected label cache shape {self.labels.shape}")
        self.cache_sha256 = sha256_file(self.label_path)
        self.gids_sha256 = sha256_file(self.train_gids_path)
        self._read_count = 0

    def _is_train(self, row_ids: np.ndarray) -> np.ndarray:
        pos = np.searchsorted(self.gids, row_ids)
        pos = np.clip(pos, 0, len(self.gids) - 1)
        return self.gids[pos] == row_ids

    def read(self, row_ids: np.ndarray) -> np.ndarray:
        row_ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        if not np.all(self._is_train(row_ids)):
            bad = row_ids[~self._is_train(row_ids)][:5].tolist()
            raise RuntimeError(f"non-Train row id requested: {bad}")
        values = np.asarray(self.labels[row_ids], dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise RuntimeError("non-finite official label in selected Train rows")
        self._read_count += len(row_ids)
        return values

    @property
    def read_count(self) -> int:
        return int(self._read_count)


class LockedTargetVault:
    """Holds query-target labels until all predictions have been frozen."""

    def __init__(self, values: np.ndarray) -> None:
        self._values = np.asarray(values, dtype=np.float64).copy()
        self._locked = True
        self._reads = 0

    def unlock(self) -> None:
        self._locked = False

    @property
    def locked(self) -> bool:
        return bool(self._locked)

    def get(self) -> np.ndarray:
        if self._locked:
            raise RuntimeError("query target labels requested before prediction freeze")
        self._reads += 1
        return self._values.copy()

    @property
    def read_count(self) -> int:
        return int(self._reads)

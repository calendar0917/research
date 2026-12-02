"""Frozen definitions for the structural conditional-response screen (SCRP v0).

Round: ``structural-conditional-response-pilot-v0``

The round asks one question only: if the fixed-source one-hop computation of
DSCR ``FIXED1`` is augmented with a nonlinear *conditional response* to the
receiver's fixed ``h0`` state, does full MolPCBA prediction improve in a
12-epoch, seed-0 screen?

Read-only inheritance (never modified here):

* ``direct_structural_computation_recurrence_v0`` -- ``FIXED1`` model,
  ``ds_common``/``ds_train`` recipe, the frozen seed-0 40-epoch order plan, the
  official evaluator and the historical FIXED1 seed-0 artefacts;
* ``lcrc_pcba_backbone_scaling_v1`` -- the W2 trunk/readout and scratch recipe.

No official Test label is read anywhere in this round.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
ROUND = CODE_DIR.parent
TRACK = ROUND.parent
REPO = ROUND.parents[2]

BASELINE = TRACK / "direct_structural_computation_recurrence_v0"
BASELINE_CODE = BASELINE / "code"
for _p in (str(BASELINE_CODE), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ds_common as D  # noqa: E402  (frozen FIXED1 round definitions)
import ds_model as M  # noqa: E402  (frozen DSModel / FIXED1 arithmetic)
import ds_train as T  # noqa: E402  (frozen training step, watchdog, IO)
import lr_data as LD  # noqa: E402  (frozen cache/spec/split definitions)
from feature_spec import load_spec  # noqa: E402

# ---------------------------------------------------------------------------
# identity / paths
# ---------------------------------------------------------------------------

ROUND_ID = "structural-conditional-response-pilot-v0"
PROTOCOL_ID = "scrp-v0"
SCHEMA_RUN = "scrp-run-v1"
SCHEMA_CHECKPOINT = "scrp-checkpoint-v1"
SCHEMA_CHECKS = "scrp-checks-v1"

ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
RESULTS = ROUND / "results"

ARM = "COND"
SEED = 0
EPOCHS = 12
BATCH_SIZE = int(D.BATCH_SIZE)
STEPS_PER_EPOCH = int(D.STEPS_PER_EPOCH)
N_TASKS = int(D.N_TASKS)

#: Fixed design choice of this round; never searched.
COND_SCALE = 0.5

#: The frozen W2 seed-0 40-epoch plan, shared by every seed-0 arm.
FROZEN_PLAN_SHA256 = "06f437299fa451e449202a990d28f3b8d101e7aec709bcd72a878c8de864b6f6"

#: Historical FIXED1 seed-0 initial state (read from results/runs/FIXED1_seed0/run.json).
HIST_INITIAL_STATE_SHA256 = "3d313189bd322eb6c2b1c9075851b3b5f31b7c2e82318c5b4217319d4bd50e5c"
HIST_BASE_STATE_SHA256 = "5f7101a8f378e7c9283caaade8d61eee733c0c9f3cfb65b5584c8a1e495ef63d"
HIST_NEW_STATE_SHA256 = "f7c24ee48bc71c9c7d1d958bac6b249b583762c97b11ca07af21a62fe5441177"
HIST_PARAMETERS = 1_128_468

HIST_RUN = BASELINE / "results/runs/FIXED1_seed0/run.json"
HIST_CURVE = BASELINE / "results/runs/FIXED1_seed0/train_curve.csv"
HIST_PER_TASK = BASELINE / "results/runs/FIXED1_seed0/per_task_ap.csv"
HIST_ORDER = BASELINE / "results/runs/FIXED1_seed0/training_order.json"
NORM_BUFFERS = CONFIGS / "pcba_norm_buffers.json"

#: Promotion gates, frozen before any training.  These are single-seed screen
#: criteria, not scientific confirmation.
GATE_BEST_AP = 0.278
GATE_DELTA_ENDPOINT = 0.005
GATE_DELTA_LAST3 = 0.005
HIGH_SUPPORT_MIN_POS = 20
HIGH_SUPPORT_MIN_NEG = 20

#: Compute budget for the whole GPU stage (A100 hours).
BUDGET_TARGET_HOURS = 0.7
BUDGET_HARD_HOURS = 0.9


# ---------------------------------------------------------------------------
# small IO / provenance helpers
# ---------------------------------------------------------------------------

write_json = D.write_json
read_json = D.read_json
sha256_file = D.sha256_file
sha256_bytes = D.sha256_bytes
utcnow = D.utcnow
git_commit = D.git_commit
git_state = D.git_state
environment = D.environment
track_rel = D.track_rel
log = D.log
seed_everything = D.seed_everything
capture_rng_state = D.capture_rng_state
rng_state_hashes = D.rng_state_hashes


def read_csv(path: Path | str) -> list[dict[str, Any]]:
    with open(path, newline="", encoding="utf-8") as fh:
        return [dict(row) for row in csv.DictReader(fh)]


def _f(row: Mapping[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value is None or value == "":
        return None
    return float(value)


def norm_from_checkpoint_buffers() -> dict[str, Any]:
    """The four Train-only normaliser buffers, extracted read-only once.

    The historical checkpoint is git-ignored, so the extracted values (constant
    buffers, never trained) live in ``configs/pcba_norm_buffers.json`` with the
    source checkpoint SHA256.  Training always uses ``task.norm`` from the
    frozen loader instead; this is only for CPU checks.
    """
    payload = read_json(NORM_BUFFERS)
    out = {k: np.asarray(v, dtype=np.float32) for k, v in payload["buffers"].items()}
    out["source"] = "historical FIXED1 seed-0 checkpoint buffers"
    out["norm_fingerprint"] = "extracted-buffers"
    return out


def load_spec_only():
    return load_spec(LD.C.SPEC_PATH)


# ---------------------------------------------------------------------------
# historical FIXED1 seed-0 prefix (read-only)
# ---------------------------------------------------------------------------


def historical_reference(limit: int = EPOCHS) -> dict[str, Any]:
    """Read the historical FIXED1 seed-0 curve/per-task prefix from artefacts."""
    curve = read_csv(HIST_CURVE)
    rows = [r for r in curve if int(r["epoch"]) <= int(limit)]
    if len(rows) != int(limit):
        raise RuntimeError(f"historical curve has {len(rows)} rows <= epoch {limit}")
    valid = [float(r["valid_ap"]) for r in rows]
    train_ap = [float(r["train_ap"]) for r in rows]
    train_bce = [float(r["train_bce"]) for r in rows]
    valid_bce = [float(r["valid_bce"]) for r in rows]
    lr = [float(r["learning_rate"]) for r in rows]
    steps = [int(r["global_step"]) for r in rows]
    best_epoch = int(np.argmax(valid)) + 1
    per_task = read_csv(HIST_PER_TASK)
    ep = int(limit)
    valid_tasks = [
        r for r in per_task if r["split"] == "valid" and int(r["epoch"]) == ep
    ]
    if len(valid_tasks) != N_TASKS:
        raise RuntimeError(f"historical epoch-{ep} valid per-task rows = {len(valid_tasks)}")
    support = {
        int(r["task"]): {
            "positive": int(float(r["positive"])),
            "negative": int(float(r["negative"])),
            "observed": int(float(r["observed"])),
        }
        for r in valid_tasks
    }
    high_support = sorted(
        t
        for t, c in support.items()
        if c["positive"] >= HIGH_SUPPORT_MIN_POS and c["negative"] >= HIGH_SUPPORT_MIN_NEG
    )
    per_task_ap = {
        int(r["task"]): (None if r["ap"] == "" else float(r["ap"])) for r in valid_tasks
    }

    def _mean(tasks: Sequence[int]) -> float:
        return float(np.mean([per_task_ap[t] for t in tasks]))

    high_support_ap = _mean(high_support)
    out = {
        "source_curve": track_rel(HIST_CURVE),
        "source_curve_sha256": sha256_file(HIST_CURVE),
        "source_per_task": track_rel(HIST_PER_TASK),
        "source_per_task_sha256": sha256_file(HIST_PER_TASK),
        "source_run": track_rel(HIST_RUN),
        "source_run_sha256": sha256_file(HIST_RUN),
        "horizon": int(limit),
        "valid_ap": valid,
        "train_ap": train_ap,
        "train_bce": train_bce,
        "valid_bce": valid_bce,
        "learning_rate": lr,
        "global_step": steps,
        "best_epoch": best_epoch,
        "best_valid_ap": float(valid[best_epoch - 1]),
        "endpoint_valid_ap": float(valid[-1]),
        "last3_mean_valid_ap": float(np.mean(valid[-3:])),
        "epoch12_valid_ap": float(valid[11]),
        "epoch12_train_ap": float(train_ap[11]),
        "epoch12_train_bce": float(train_bce[11]),
        "epoch12_valid_bce": float(valid_bce[11]),
        "high_support_tasks": high_support,
        "high_support_n": len(high_support),
        "high_support_ap_epoch12": high_support_ap,
        "per_task_ap_epoch12": {str(k): v for k, v in per_task_ap.items()},
        "support": {str(k): v for k, v in support.items()},
        "n_tasks": N_TASKS,
    }
    numeric = {
        "epoch12_valid_ap": out["epoch12_valid_ap"],
        "endpoint_valid_ap": out["endpoint_valid_ap"],
        "last3_mean_valid_ap": out["last3_mean_valid_ap"],
        "high_support_ap_epoch12": out["high_support_ap_epoch12"],
    }
    out["frozen_values"] = numeric
    return out


def lr_prefix(epochs: int = EPOCHS) -> list[float]:
    """The inherited 40-epoch cosine prefix, evaluated at each epoch's last step."""
    return [float(D.scheduled_lr(e * STEPS_PER_EPOCH - 1, phase=3, kind="all")) for e in range(1, int(epochs) + 1)]


__all__ = [name for name in dir() if not name.startswith("_")]

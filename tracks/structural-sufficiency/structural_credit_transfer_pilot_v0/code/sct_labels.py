"""Row-level label access control.

The LCRC train cache physically contains all 10,000 official-train labels, so
file-level isolation is impossible.  This module is therefore an explicit
*row-level* boundary plus an append-only access log:

* ``B``  -- base training only,
* ``M``  -- checkpoint selection / monitoring,
* ``D``  -- donor intervention (D_plus == D only),
* ``Q``  -- query scoring, locked until a prediction-lock file exists whose
  sealed prediction hash is presented.

Every read is logged with role, purpose, row count and a row hash.  A read that
touches a row outside its role raises immediately.  This does not make the
isolation physical; it makes it auditable, and the audit is reported as such.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import sct_common as S

ROLE_SETS = ("B", "M", "D")


class LabelGate:
    def __init__(self, cache: dict, support: dict, *, log_path: Path | str | None = None):
        self._y = np.asarray(cache["labels"], dtype=np.float64)
        self.rows = {
            "B": np.sort(np.asarray(support["b_rows"], dtype=np.int64)),
            "M": np.sort(np.asarray(support["monitor"], dtype=np.int64)),
            "D": np.sort(np.asarray(support["d_plus"], dtype=np.int64)),
            "Q": np.sort(np.concatenate([np.asarray(support["q_target"], dtype=np.int64),
                                         np.asarray(support["q_background"], dtype=np.int64)])),
            "D_minus": np.sort(np.asarray(support["d_minus"], dtype=np.int64)),
        }
        self._mask = {r: np.zeros(self._y.size, dtype=bool) for r in self.rows}
        for r, rows in self.rows.items():
            self._mask[r][rows] = True
        self.log_path = Path(log_path) if log_path is not None else (S.ANALYSIS / "label_access_log.jsonl")
        self._query_unlocked = False
        self._events: list[dict] = []
        self.file_contains_all_official_train_labels = True

    # -- unlocking ---------------------------------------------------------
    def unlock_query(self, lock_sha256: str, *, purpose: str) -> dict:
        lock_file = S.ANALYSIS / "prediction_lock.json"
        if not lock_file.exists():
            raise RuntimeError("query labels requested before prediction_lock.json exists")
        lock = S.read_json(lock_file)
        if not lock.get("lock_complete"):
            raise RuntimeError("prediction lock is not marked complete")
        if lock.get("prediction_archive_sha256") != lock_sha256:
            raise RuntimeError("prediction-lock hash mismatch; refusing query labels")
        self._query_unlocked = True
        self._record("unlock", "Q", 0, purpose, {"lock_sha256": lock_sha256})
        return {"unlocked": True, "lock_sha256": lock_sha256}

    # -- reads -------------------------------------------------------------
    def get(self, role: str, rows, purpose: str) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.int64).reshape(-1)
        if role == "Q" and not self._query_unlocked:
            raise PermissionError("query labels are locked until the prediction lock is presented")
        if role not in self._mask:
            raise KeyError(f"unknown label role {role!r}")
        if rows.size:
            if not self._mask[role][rows].all():
                bad = rows[~self._mask[role][rows]][:8]
                raise PermissionError(f"role {role} may not read rows {bad.tolist()} (purpose={purpose})")
        self._record("read", role, int(rows.size), purpose,
                     {"rows_sha256": S.sha256_array(np.sort(rows))})
        return self._y[rows]

    def subset(self, role: str, rows, purpose: str) -> dict:
        """Label-free summary of a role's row set (for provenance)."""
        rows = np.sort(np.asarray(rows, dtype=np.int64))
        self._record("describe", role, int(rows.size), purpose, {})
        return {"role": role, "n": int(rows.size), "rows_sha256": S.sha256_array(rows)}

    # -- audit -------------------------------------------------------------
    def _record(self, kind: str, role: str, n: int, purpose: str, extra: dict) -> None:
        ev = {"kind": kind, "role": role, "n_rows": int(n), "purpose": str(purpose), **extra}
        self._events.append(ev)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(ev, sort_keys=True) + "\n")
        except OSError:
            pass

    def summary(self) -> dict:
        by_role: dict[str, dict] = {}
        for ev in self._events:
            if ev["kind"] != "read":
                continue
            d = by_role.setdefault(ev["role"], {"n_reads": 0, "n_rows": 0, "purposes": []})
            d["n_reads"] += 1
            d["n_rows"] += ev["n_rows"]
            d["purposes"].append(ev["purpose"])
        return {
            "roles": {r: int(v.size) for r, v in self.rows.items()},
            "reads_by_role": by_role,
            "query_unlocked": bool(self._query_unlocked),
            "file_contains_all_official_train_labels": True,
            "isolation_level": ("row-level, enforced in code with an append-only access log; "
                                "the checkpoint file physically holds every official-train label, "
                                "so this is not file-level isolation"),
        }


__all__ = ["LabelGate"]

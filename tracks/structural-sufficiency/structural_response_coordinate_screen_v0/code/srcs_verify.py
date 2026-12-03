"""Independent post-analysis verification of panel identity and label isolation.

Run after ``srcs_analysis.py``.  This script reads the completed manifest and
replays the exact-cell lookups from the parent cache.  It does not change any
protocol, panel, prediction, metric, or decision.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

import srcs_common as C
import srcs_controls as CTRL


def main() -> int:
    cfg = C.load_config()
    cells = C.build_exact_cells(cfg)
    rows = []
    with C.MANIFEST_PATH.open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "panel_id": int(raw["panel_id"]),
                    "role": raw["role"],
                    "rank": int(raw["rank"]),
                    "S_key": raw["S_key"],
                    "context_order": int(raw["context_order"]),
                    "C_id": int(raw["C_id"]),
                    "C_key": raw["C_key"],
                    "q_id": int(raw["q_id"]),
                    "nC": int(raw["nC"]),
                    "mol_id": int(raw["mol_id"]),
                    "row_id": int(raw["row_id"]),
                    "bond_type": int(raw["bond_type"]),
                    "access": raw["access"],
                }
            )

    failures = []
    for r in rows:
        cid, rank = r["C_id"], r["rank"]
        if r["C_key"] != cells.C_key[cid]:
            failures.append(("C_key", r["panel_id"], cid))
        if r["S_key"] != cells.S_key[rank]:
            failures.append(("S_key", r["panel_id"], rank))
        if r["q_id"] != int(cells.C_q[cid]):
            failures.append(("q_id", r["panel_id"], cid))
        if r["nC"] != int(cells.C_n[cid]):
            failures.append(("nC", r["panel_id"], cid))
        if r["mol_id"] != cells.get_cell_mol(cid, rank):
            failures.append(("mol_id", r["panel_id"], cid, rank))
        if r["row_id"] != cells.get_cell_row_id(cid, rank):
            failures.append(("row_id", r["panel_id"], cid, rank))
        if r["bond_type"] != 1:
            failures.append(("bond_type", r["panel_id"]))

    by_panel: dict[int, list[dict]] = {}
    for r in rows:
        by_panel.setdefault(r["panel_id"], []).append(r)
    panel_ok = True
    for pid, rs in by_panel.items():
        if len(rs) != 15:
            panel_ok = False
            failures.append(("panel_rows", pid, len(rs)))
        if len({x["mol_id"] for x in rs}) != 15:
            panel_ok = False
            failures.append(("panel_molecules", pid))
        if len({x["C_id"] for x in rs}) != 5:
            panel_ok = False
            failures.append(("panel_contexts", pid))
        if len({x["role"] for x in rs}) != 3:
            panel_ok = False
            failures.append(("panel_roles", pid))
        for o in range(1, 6):
            for role in ("A", "B", "X"):
                if not any(x["context_order"] == o and x["role"] == role for x in rs):
                    panel_ok = False
                    failures.append(("panel_cell", pid, o, role))

    ctx = [r["C_id"] for r in rows]
    mol = [r["mol_id"] for r in rows]
    row_ids = np.asarray([r["row_id"] for r in rows], dtype=np.int64)
    gids = np.sort(np.load(C.TRAIN_GIDS_PATH).astype(np.int64))
    pos = np.clip(np.searchsorted(gids, row_ids), 0, len(gids) - 1)
    train_ok = bool(np.all(gids[pos] == row_ids))
    panel_contexts = []
    for pid, rs in by_panel.items():
        panel_contexts.append(tuple(sorted({x["C_id"] for x in rs})))
    context_disjoint = len(set(panel_contexts)) == len(panel_contexts)
    molecule_disjoint = len(set(mol)) == len(mol)

    vault = C.TrainLabelVault()
    y = vault.read(row_ids)
    labels_finite = bool(np.all(np.isfinite(y)))
    controls = CTRL.run_controls(cfg)

    payload = {
        "manifest_rows": len(rows),
        "n_panels": len(by_panel),
        "n_unique_contexts": int(len(set(ctx))),
        "n_unique_molecules": int(len(set(mol))),
        "n_unique_row_ids": int(len(set(row_ids.tolist()))),
        "panel_structure_ok": bool(panel_ok),
        "panel_context_sets_disjoint": bool(context_disjoint),
        "molecules_globally_disjoint": bool(molecule_disjoint),
        "all_row_ids_in_official_train_1m": bool(train_ok),
        "all_selected_labels_finite": bool(labels_finite),
        "label_reads": int(vault.read_count),
        "label_cache_sha256": vault.cache_sha256,
        "train_gids_sha256": vault.gids_sha256,
        "positive_control_passes_exact_prediction": bool(
            controls["positive"]["passes_exact_prediction"]
        ),
        "negative_control_coord_has_no_unconditional_advantage": bool(
            not controls["negative"]["coord_beats_best_simple"]
        ),
        "failures": failures[:20],
        "n_failures": int(len(failures)),
    }
    print(json.dumps(payload, indent=2))
    return 0 if not failures and train_ok and labels_finite else 1


if __name__ == "__main__":
    sys.exit(main())

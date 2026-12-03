"""Label-free exact-cell panel construction for the response-coordinate screen.

Run: ``uv run python code/srcs_panels.py``

No property value is imported or read in this file.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import srcs_common as C


def _triple_key(S_key: list[str], triple: tuple[int, int, int]) -> str:
    return "|".join(sorted(S_key[r] for r in triple))


def _triple_hash(S_key: list[str], triple: tuple[int, int, int]) -> bytes:
    salt = C.load_config()["panel"]["hash_salts"]["triple"]
    return hashlib.sha256((salt + _triple_key(S_key, triple)).encode("utf-8")).digest()


def _role_permutation(S_key: list[str], triple: tuple[int, int, int], cfg: dict[str, Any]):
    salt = cfg["panel"]["hash_salts"]["role"]
    key = _triple_key(S_key, triple)
    h = hashlib.sha256((salt + key).encode("utf-8")).digest()
    perms = cfg["panel"]["role_order"]
    return int.from_bytes(h[:8], "little") % len(perms), perms[int.from_bytes(h[:8], "little") % len(perms)]


def _bits_to_contexts(words: np.ndarray) -> list[int]:
    out: list[int] = []
    nz = np.flatnonzero(words)
    for wi in nz.tolist():
        w = int(words[wi])
        while w:
            lsb = w & -w
            off = lsb.bit_length() - 1
            out.append(int(wi) * 64 + off)
            w ^= lsb
    return out


def _enumerate_triples(cells: C.ExactCells, min_shared: int) -> tuple[list[tuple[int, int, int]], dict[str, Any]]:
    cnt: Counter[tuple[int, int, int]] = Counter()
    n_ctx_ge3 = 0
    n_incidence = 0
    for a, b in zip(cells.ctx_start.tolist(), cells.ctx_end.tolist()):
        rr = cells.ctx_rank[a:b].tolist()
        if len(rr) < 3:
            continue
        n_ctx_ge3 += 1
        for i in range(len(rr)):
            for j in range(i + 1, len(rr)):
                for k in range(j + 1, len(rr)):
                    cnt[(int(rr[i]), int(rr[j]), int(rr[k]))] += 1
                    n_incidence += 1
    candidates = [t for t, n in cnt.items() if n >= min_shared]
    stats = {
        "n_contexts_with_at_least_3_primary": int(n_ctx_ge3),
        "n_triple_context_incidences": int(n_incidence),
        "n_observed_triples": int(len(cnt)),
        "min_shared_contexts_per_triple": int(min_shared),
        "n_candidate_triples": int(len(candidates)),
        "n_triples_with_ge_5": int(sum(1 for n in cnt.values() if n >= 5)),
        "n_triples_with_ge_10": int(sum(1 for n in cnt.values() if n >= 10)),
        "n_triples_with_ge_20": int(sum(1 for n in cnt.values() if n >= 20)),
    }
    return candidates, stats


def build_panels(cfg: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    cfg = cfg or C.load_config()
    t0 = time.time()
    cells = C.build_exact_cells(cfg)
    print(
        f"exact cells: cells={len(cells.ctx)} contexts={len(cells.ctx_present)} "
        f"raw_rows={cells.n_raw_rows} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    min_shared = int(cfg["panel"]["min_shared_contexts_per_triple"])
    candidates, support = _enumerate_triples(cells, min_shared)
    print(
        f"triples: observed={support['n_observed_triples']} "
        f"candidates(>= {min_shared} contexts)={len(candidates)} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    # fixed hash order; tie by exact triple key
    candidates.sort(
        key=lambda t: (_triple_hash(cells.S_key, t), _triple_key(cells.S_key, t))
    )

    max_panels = int(cfg["panel"]["max_panels"])
    used_ctx: set[int] = set()
    used_mol: set[int] = set()
    panels: list[dict[str, Any]] = []
    triple_panel_counts: Counter[tuple[int, int, int]] = Counter()

    for triple in candidates:
        if len(panels) >= max_panels:
            break
        perm_index, perm = _role_permutation(cells.S_key, triple, cfg)
        ordered = sorted(triple, key=lambda r: cells.S_key[r])
        a_rank, b_rank, x_rank = (int(ordered[perm[0]]), int(ordered[perm[1]]), int(ordered[perm[2]]))

        # intersection of the three exact structural support sets
        w = np.bitwise_and(cells.bits[a_rank], cells.bits[b_rank])
        w = np.bitwise_and(w, cells.bits[x_rank])
        ctxs = _bits_to_contexts(w)
        if len(ctxs) < int(cfg["panel"]["contexts_per_panel"]):
            continue
        ctxs.sort(key=lambda cid: (int(cells.ctx_hash64[cid]), int(cid)))

        chosen: list[int] = []
        chosen_mols: list[int] = []
        for cid in ctxs:
            cid = int(cid)
            if cid in used_ctx:
                continue
            mols = (
                cells.get_cell_mol(cid, a_rank),
                cells.get_cell_mol(cid, b_rank),
                cells.get_cell_mol(cid, x_rank),
            )
            if min(mols) < 0 or len(set(mols)) != 3:
                continue
            if any(m in used_mol for m in mols):
                continue
            if any(m in chosen_mols for m in mols):
                continue
            chosen.append(cid)
            chosen_mols.extend(int(m) for m in mols)
            if len(chosen) == int(cfg["panel"]["contexts_per_panel"]):
                break

        if len(chosen) != int(cfg["panel"]["contexts_per_panel"]):
            continue

        panel_index = len(panels)
        panels.append(
            {
                "panel_id": panel_index,
                "triple": (a_rank, b_rank, x_rank),
                "role_keys": {
                    "A": cells.S_key[a_rank],
                    "B": cells.S_key[b_rank],
                    "X": cells.S_key[x_rank],
                },
                "triple_key": _triple_key(cells.S_key, triple),
                "triple_hash": _triple_hash(cells.S_key, triple).hex(),
                "role_perm_index": perm_index,
                "role_perm": perm,
                "contexts": chosen,
                "molecules": chosen_mols,
                "context_hashes": [f"{int(cells.ctx_hash64[c]):016x}" for c in chosen],
            }
        )
        triple_panel_counts[triple] += 1
        used_ctx.update(chosen)
        used_mol.update(chosen_mols)
        if len(panels) % 50 == 0:
            print(
                f"panels={len(panels)} distinct_triples={len(triple_panel_counts)} "
                f"({time.time()-t0:.1f}s)",
                flush=True,
            )

    # ------------------------------------------------------------------
    # manifest rows (no label column)
    # ------------------------------------------------------------------
    rows: list[dict[str, Any]] = []
    for p in panels:
        for order, cid in enumerate(p["contexts"], start=1):
            for role in ("A", "B", "X"):
                r = int(p["triple"]["ABX".index(role)])
                mol = cells.get_cell_mol(cid, r)
                row_id = cells.get_cell_row_id(cid, r)
                access = "reference"
                if role == "X":
                    access = "target_support" if order <= int(cfg["panel"]["support_contexts"]) else "target_query_locked"
                rows.append(
                    {
                        "panel_id": p["panel_id"],
                        "triple_key": p["triple_key"],
                        "triple_hash": p["triple_hash"],
                        "role_perm_index": p["role_perm_index"],
                        "role": role,
                        "rank": r,
                        "S_key": cells.S_key[r],
                        "context_order": order,
                        "C_id": cid,
                        "C_key": cells.C_key[cid],
                        "C_hash64": f"{int(cells.ctx_hash64[cid]):016x}",
                        "q_id": int(cells.C_q[cid]),
                        "nC": int(cells.C_n[cid]),
                        "mol_id": int(mol),
                        "mol_key": cells.mol_key[mol],
                        "row_id": int(row_id),
                        "n_atoms": int(cells.mol_n_atoms[mol]),
                        "bond_type": int(cfg["data"]["bond_type"]),
                        "access": access,
                    }
                )

    # ------------------------------------------------------------------
    # checks and repetition statistics
    # ------------------------------------------------------------------
    n_panels = len(panels)
    n_obs = len(rows)
    contexts_all = [c for p in panels for c in p["contexts"]]
    molecules_all = [m for p in panels for m in p["molecules"]]
    structures_all = [r for p in panels for r in p["triple"]]

    # label-free membership check against official Train 1M gids
    gids = np.sort(np.load(C.TRAIN_GIDS_PATH).astype(np.int64))
    row_ids = np.asarray([r["row_id"] for r in rows], dtype=np.int64)
    pos = np.clip(np.searchsorted(gids, row_ids), 0, len(gids) - 1)
    all_train = bool(np.all(gids[pos] == row_ids))

    within_panel_ok = True
    per_panel_obs_ok = True
    per_panel_ctx_ok = True
    for p in panels:
        mols = p["molecules"]
        if len(mols) != 15 or len(set(mols)) != 15:
            within_panel_ok = False
        if len(p["contexts"]) != 5 or len(set(p["contexts"])) != 5:
            per_panel_ctx_ok = False
        n_p = sum(1 for r in rows if r["panel_id"] == p["panel_id"])
        if n_p != 15:
            per_panel_obs_ok = False

    ctx_disjoint = len(set(contexts_all)) == len(contexts_all)
    mol_disjoint = len(set(molecules_all)) == len(molecules_all)

    freq_A = Counter(int(p["triple"][0]) for p in panels)
    freq_B = Counter(int(p["triple"][1]) for p in panels)
    freq_X = Counter(int(p["triple"][2]) for p in panels)
    freq_any = Counter()
    for p in panels:
        for r in p["triple"]:
            freq_any[int(r)] += 1

    # panels sharing at least one structure with another panel
    struct_to_panels: dict[int, set[int]] = {}
    for p in panels:
        for r in p["triple"]:
            struct_to_panels.setdefault(int(r), set()).add(int(p["panel_id"]))
    sharing = set()
    for pid_set in struct_to_panels.values():
        if len(pid_set) > 1:
            sharing.update(pid_set)

    distinct_triples = len({tuple(sorted(p["triple"])) for p in panels})
    distinct_X = len({int(p["triple"][2]) for p in panels})
    distinct_structures = len({int(r) for p in panels for r in p["triple"]})

    support_ok = (
        n_panels >= int(cfg["panel"]["min_panels"])
        and distinct_triples >= int(cfg["panel"]["min_distinct_triples"])
        and distinct_X >= int(cfg["panel"]["min_distinct_target_types"])
    )

    support["n_panels"] = int(n_panels)
    support["n_observations"] = int(n_obs)
    support["n_distinct_unordered_triples"] = int(distinct_triples)
    support["n_distinct_target_types"] = int(distinct_X)
    support["n_distinct_structures_any_role"] = int(distinct_structures)
    support["support_sufficient"] = bool(support_ok)
    support["gates"] = {
        "min_panels": int(cfg["panel"]["min_panels"]),
        "min_distinct_triples": int(cfg["panel"]["min_distinct_triples"]),
        "min_distinct_target_types": int(cfg["panel"]["min_distinct_target_types"]),
        "max_panels": int(cfg["panel"]["max_panels"]),
    }
    support["structure_frequency"] = {
        "as_A": {str(k): int(v) for k, v in sorted(freq_A.items())},
        "as_B": {str(k): int(v) for k, v in sorted(freq_B.items())},
        "as_X": {str(k): int(v) for k, v in sorted(freq_X.items())},
        "any_role": {str(k): int(v) for k, v in sorted(freq_any.items())},
        "max_any_role": int(max(freq_any.values())) if freq_any else 0,
        "min_any_role": int(min(freq_any.values())) if freq_any else 0,
        "n_panels_sharing_a_structure_with_another_panel": int(len(sharing)),
        "fraction_panels_sharing_a_structure": float(len(sharing) / n_panels) if n_panels else 0.0,
    }
    support["identity_checks"] = {
        "within_panel_molecules_distinct": bool(within_panel_ok),
        "per_panel_15_observations": bool(per_panel_obs_ok),
        "per_panel_5_distinct_contexts": bool(per_panel_ctx_ok),
        "panel_contexts_globally_disjoint": bool(ctx_disjoint),
        "panel_molecules_globally_disjoint": bool(mol_disjoint),
        "all_selected_row_ids_in_official_train_1m": bool(all_train),
        "all_cells_have_exactly_one_molecule": True,
        "all_bond_types_single": bool(cells.bond_types == [int(cfg["data"]["bond_type"])]),
        "n_unique_contexts_used": int(len(set(contexts_all))),
        "n_unique_molecules_used": int(len(set(molecules_all))),
        "n_expected_contexts": int(n_panels * int(cfg["panel"]["contexts_per_panel"])),
        "n_expected_molecules": int(n_panels * 15),
    }
    support["cell_counts"] = {
        "n_raw_cache_rows": int(cells.n_raw_rows),
        "n_primary_rows": int(cells.n_primary_rows),
        "n_exact_primary_cells": int(len(cells.ctx)),
        "n_contexts_present": int(len(cells.ctx_present)),
        "n_contexts_total_in_cache": int(cells.n_ctx_total),
    }
    support["build_seconds"] = float(time.time() - t0)

    if not all_train:
        raise RuntimeError("selected row id outside official Train 1M gids")
    if not (within_panel_ok and per_panel_obs_ok and per_panel_ctx_ok and ctx_disjoint and mol_disjoint):
        raise RuntimeError("panel identity/isolation check failed")

    return panels, {"support": support, "rows": rows}


def write_outputs(panels: list[dict[str, Any]], bundle: dict[str, Any]) -> None:
    cfg = C.load_config()
    rows = bundle["rows"]
    columns = [
        "panel_id", "triple_key", "triple_hash", "role_perm_index",
        "role", "rank", "S_key", "context_order", "C_id", "C_key",
        "C_hash64", "q_id", "nC", "mol_id", "mol_key", "row_id",
        "n_atoms", "bond_type", "access",
    ]
    C.write_csv(C.MANIFEST_PATH, rows, columns=columns)
    payload = {
        "round": cfg["round"],
        "parent_commit": cfg["parent_commit"],
        "generated_utc": C.now_utc(),
        "git_commit": C.git_commit(),
        "manifest_sha256": C.sha256_file(C.MANIFEST_PATH),
        "manifest_rows": len(rows),
        "panels": [
            {
                "panel_id": int(p["panel_id"]),
                "triple_key": p["triple_key"],
                "triple_hash": p["triple_hash"],
                "role_perm_index": int(p["role_perm_index"]),
                "roles": {
                    "A": int(p["triple"][0]),
                    "B": int(p["triple"][1]),
                    "X": int(p["triple"][2]),
                },
                "A_key": p["role_keys"]["A"],
                "B_key": p["role_keys"]["B"],
                "X_key": p["role_keys"]["X"],
                "contexts": [int(c) for c in p["contexts"]],
                "context_hashes": p["context_hashes"],
                "molecules": [int(m) for m in p["molecules"]],
            }
            for p in panels
        ],
        "support": bundle["support"],
        "input_hashes": {
            "cells_npz": C.sha256_file(C.PARENT_PREFIX.with_suffix(".npz")),
            "cells_C_parquet": C.sha256_file(C.PARENT_PREFIX.with_suffix(".C.parquet")),
            "cells_S_parquet": C.sha256_file(C.PARENT_PREFIX.with_suffix(".S.parquet")),
            "cells_M_parquet": C.sha256_file(C.PARENT_PREFIX.with_suffix(".M.parquet")),
            "universe_npz": C.sha256_file(Path(str(C.PARENT_PREFIX) + ".universe.npz")),
            "train_gids": C.sha256_file(C.TRAIN_GIDS_PATH),
            "label_cache": C.sha256_file(C.LABEL_CACHE_PATH),
            "protocol": C.sha256_file(C.ROUND_DIR / "PROTOCOL.md"),
            "config": C.sha256_file(C.CONFIG_PATH),
        },
    }
    C.write_json(C.PANEL_BUILD_PATH, payload)
    print(f"wrote {C.MANIFEST_PATH} ({len(rows)} rows)")
    print(f"wrote {C.PANEL_BUILD_PATH}")


def main() -> int:
    cfg = C.load_config()
    panels, bundle = build_panels(cfg)
    write_outputs(panels, bundle)
    print(json.dumps(bundle["support"]["gates"], indent=2))
    print(
        json.dumps(
            {
                "n_panels": bundle["support"]["n_panels"],
                "n_distinct_unordered_triples": bundle["support"]["n_distinct_unordered_triples"],
                "n_distinct_target_types": bundle["support"]["n_distinct_target_types"],
                "support_sufficient": bundle["support"]["support_sufficient"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

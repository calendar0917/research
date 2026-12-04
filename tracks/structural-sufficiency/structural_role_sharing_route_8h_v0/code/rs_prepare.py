"""Build the Fit-only structural assets of one split (CORE and ALL-SEEN).

Usage::

    python -m rs_prepare --split D0
    python -m rs_prepare --split D1
    python -m rs_prepare --split TR      # full official Train, final retrain

Every asset is derived only from the Fit rows of that split.  Dev rows are
encoded against the Fit dictionary and never contribute a type, role, scale or
vocabulary entry.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np

import rs_common as C
import rs_struct as S


def rows_for(split: str, raw: dict[str, Any]) -> dict[str, Any]:
    if split == "TR":
        fit_ids = np.asarray(raw["row_ids"], np.int64)
        dev_ids = np.zeros(0, np.int64)
        scaffold: dict[int, str] = {}
        identity = str(raw.get("sha256"))
        info = {"split": "TR", "identity_sha256": identity,
                "file_sha256": C.ISOLATED_SHA256,
                "fit_rows_sha256": C.sha256_array(fit_ids),
                "dev_rows_sha256": C.sha256_array(dev_ids),
                "scaffold_by_row": scaffold}
    else:
        info = C.load_split(split)
        fit_ids = np.asarray(info["fit_rows"], np.int64)
        dev_ids = np.asarray(info["dev_rows"], np.int64)
        scaffold = info["scaffold_by_row"]
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    fit_pos = np.asarray([pos[int(r)] for r in fit_ids], np.int64)
    dev_pos = np.asarray([pos[int(r)] for r in dev_ids], np.int64)
    return {"info": info, "fit_ids": fit_ids, "dev_ids": dev_ids,
            "fit_pos": fit_pos, "dev_pos": dev_pos, "scaffold": scaffold}


def _column_rms(match: S.MatchOut, n_fit_atoms: int) -> np.ndarray:
    """Fit-only column RMS of the sparse role-count rows."""
    p = int(match.occ_freq.size)
    sq = np.zeros(p, np.float64)
    v0, v1 = int(match.x_ptr[0]), int(match.x_ptr[n_fit_atoms])
    cols = match.x_idx[v0:v1].astype(np.int64)
    vals = match.x_val[v0:v1].astype(np.float64)
    np.add.at(sq, cols, vals * vals)
    return np.sqrt(sq / max(1, n_fit_atoms))


def _role_support(out: S.MatchOut, fit_graphs: int, total_graphs: int) -> dict[str, np.ndarray]:
    """Per-role molecule DF on Fit and Dev, from the per-atom CSR value matrix."""
    p = int(out.occ_freq.size)
    fit_df = np.zeros(p, np.int64)
    dev_df = np.zeros(p, np.int64)
    for gi in range(total_graphs):
        a0, a1 = int(out.atom_ptr[gi]), int(out.atom_ptr[gi + 1])
        v0, v1 = int(out.x_ptr[a0]), int(out.x_ptr[a1])
        if v1 <= v0:
            continue
        cols = np.unique(out.x_idx[v0:v1])
        if gi < fit_graphs:
            fit_df[cols] += 1
        else:
            dev_df[cols] += 1
    return {"fit_df": fit_df, "dev_df": dev_df}


def prepare(split: str, modes: tuple[str, ...] = ("CORE", "ALL")) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = S.load_raw("train")
    sel = rows_for(split, raw)
    out_dir = C.DATA / split
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_pos, dev_pos = sel["fit_pos"], sel["dev_pos"]
    all_pos = np.concatenate([fit_pos, dev_pos]) if dev_pos.size else fit_pos.copy()
    n_fit = int(fit_pos.size)
    n_graphs = int(all_pos.size)
    C.log(f"{split}: {n_fit} Fit / {n_graphs - n_fit} Dev graphs")

    graphs = [S.graph_at(raw, int(r)) for r in all_pos]
    n_atoms = np.asarray([g.n for g in graphs], np.int32)
    y_raw = np.asarray(raw["labels"][all_pos], np.float64)
    if not np.isfinite(y_raw).all():
        raise ValueError("non-finite label in the selected rows")
    y_mean = float(y_raw[:n_fit].mean())
    y_std = float(y_raw[:n_fit].std(ddof=0))
    if not y_std > 0:
        raise ValueError("zero Fit target scale")
    y_stdz = (y_raw - y_mean) / y_std

    t = time.perf_counter()
    enums_all = [S.enumerate_graph(g) for g in graphs]
    n_inst_total = np.asarray([sum(int(e[k]["n"]) for k in C.DICT_SIZES)
                               for e in enums_all], np.int64)
    C.log(f"{split}: enumeration {time.perf_counter() - t:.1f}s "
          f"({int(n_inst_total.sum())} instances)")

    t = time.perf_counter()
    discovered = S.discover_fit(graphs[:n_fit])
    C.log(f"{split}: discovery {time.perf_counter() - t:.1f}s")

    meta: dict[str, Any] = {
        "split": sel["info"],
        "n_fit": n_fit,
        "n_dev": n_graphs - n_fit,
        "n_atoms": int(n_atoms.sum()),
        "label_mean": y_mean,
        "label_std": y_std,
        "y_std_sha256": C.sha256_array(y_stdz),
        "row_ids_sha256": C.sha256_array(np.asarray([g.row_id for g in graphs], np.int64)),
        "n_instances_total": int(n_inst_total.sum()),
        "modes": {},
        "isolated_cache_sha256": C.ISOLATED_SHA256,
        "test_accessed": False,
        "teacher_accessed": False,
    }

    # ALL-SEEN type/role keys are needed to classify CORE truncation mass.
    all_d, all_info = S.dictionary_from_discovered(discovered, "ALL")
    seen_keys = set(zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))

    for mode in modes:
        t = time.perf_counter()
        d, info = S.dictionary_from_discovered(discovered, mode)
        core_keys = (set(zip(d.node_code.tolist(), d.edge_code.tolist()))
                     if mode == "CORE" else None)
        if mode == "CORE":
            match = S.match_corpus(enums_all, n_atoms, d,
                                   seen_keys=seen_keys, core_keys=core_keys)
        else:
            match = S.match_corpus(enums_all, n_atoms, d)
        support = _role_support(match, n_fit, n_graphs)
        d.role_occ_freq = match.occ_freq.copy()
        import srr_dict as SD
        d.role_sha256 = SD.role_registry_hash(d)
        meta_mode = dict(info)
        meta_mode.update({
            "n_atoms": int(n_atoms.sum()),
            "x_nnz": int(match.x_idx.size),
            "x_density": float(match.x_idx.size / max(1, n_atoms.sum() * max(1, d.n_roles))),
            "class_counts": match.class_counts,
            "class_mass_fraction": {
                key: float(val / max(1, int(n_inst_total.sum())))
                for key, val in match.class_counts.items()},
            "n_zero_roles": int(np.sum(match.occ_freq == 0)),
            "prepare_seconds": time.perf_counter() - t,
        })
        dict_meta = S.save_dictionary(d, meta_mode, out_dir / f"{mode}_dict.npz")
        meta_mode["dict_sha256"] = dict_meta["sha256"]

        payload = {
            "graph_atom_ptr": match.atom_ptr,
            "n_atoms": n_atoms,
            "row_id": np.asarray([g.row_id for g in graphs], np.int64),
            "y_raw": y_raw.astype(np.float32),
            "y_std": y_stdz.astype(np.float32),
            "is_fit": np.arange(n_graphs) < n_fit,
            "x_ptr": match.x_ptr,
            "x_idx": match.x_idx,
            "x_val": match.x_val,
            "role_df_fit": support["fit_df"].astype(np.int32),
            "role_df_dev": support["dev_df"].astype(np.int32),
            "role_occ": match.occ_freq.astype(np.int64),
            "per_graph_class": match.per_graph_class.astype(np.int32),
            "n_instances_total": n_inst_total.astype(np.int32),
            "node_label": np.concatenate([g.node_label for g in graphs]).astype(np.int32),
            "n_atoms_graph": n_atoms,
        }
        if mode == "CORE":
            b = S.graph_counts(match, n_graphs)
            payload["b"] = b
            b_fit = b[:n_fit]
            payload["b_mean"] = b_fit.mean(axis=0).astype(np.float32)
            payload["b_std"] = np.where(b_fit.std(axis=0) > 1e-12,
                                        b_fit.std(axis=0), 1.0).astype(np.float32)
            payload["col_rms"] = _column_rms(match, int(match.atom_ptr[n_fit])).astype(np.float32)
            payload["x_row_unique"] = np.zeros(1, np.float32)
        C.atomic_write_npz(out_dir / f"{mode}_x.npz", payload)

        # descriptors / basis / permutations / slot tensors
        t = time.perf_counter()
        desc = S.build_descriptors(d)
        perm = S.stratified_null_permutation(d)
        slots = S.slot_tensors(d)
        desc_payload = {
            "basis": desc["basis"],
            "singular_values": desc["singular_values"],
            "slot_features": slots["features"],
            "slot_owner": slots["owner"],
            "slot_counts": slots["counts"],
            "null_perm": perm["perm"].astype(np.int32),
        }
        if mode == "CORE":
            for key, arr in desc["raw"].items():
                desc_payload[f"raw_{key}"] = arr
            xp = S.xpca_basis(payload["b"][:n_fit], int(desc["q"]))
            desc_payload["xpca_basis"] = xp["basis"]
            desc_payload["xpca_col_mean"] = xp["col_mean"]
        C.atomic_write_npz(out_dir / f"{mode}_desc.npz", desc_payload)
        meta_mode.update({
            "desc_sha256": C.sha256_file(out_dir / f"{mode}_desc.npz"),
            "desc_rank": int(desc["rank"]),
            "desc_q": int(desc["q"]),
            "desc_raw_dim": int(desc["raw_dim"]),
            "topo_vocab_size": int(desc["topo_vocab_size"]),
            "desc_seconds": time.perf_counter() - t,
            "null_changed_fraction": perm["changed_fraction"],
            "null_n_strata": perm["n_strata"],
            "slot_dim": int(slots["dim"]),
            "slot_variants": int(slots["features"].shape[0]),
            "x_sha256": C.sha256_file(out_dir / f"{mode}_x.npz"),
        })
        meta["modes"][mode] = meta_mode
        C.log(f"{split}/{mode}: types={d.n_types} roles={d.n_roles} "
              f"nnz={match.x_idx.size} classes={match.class_counts} "
              f"q={desc['q']} ' ({time.perf_counter() - t:.1f}s desc)")

    meta["seconds"] = time.perf_counter() - t0
    C.write_json(out_dir / "meta.json", meta)
    C.log(f"{split}: prepared in {meta['seconds']:.1f}s")
    return meta


def prepare_valid(modes: tuple[str, ...] = ("CORE", "ALL")) -> dict[str, Any]:
    """Encode the 420 official Valid molecules against the full-Train dictionaries.

    Called once, after the final queue is locked.  It adds no type, role,
    descriptor entry or learned parameter: roles absent from the Fit dictionary
    receive zero response.
    """
    t0 = time.perf_counter()
    raw = S.load_raw("valid")
    graphs = [S.graph_at(raw, i) for i in range(int(raw["row_ids"].size))]
    n_atoms = np.asarray([g.n for g in graphs], np.int32)
    enums = [S.enumerate_graph(g) for g in graphs]
    out: dict[str, Any] = {"n_graphs": len(graphs), "n_atoms": int(n_atoms.sum()),
                           "row_ids_sha256": C.sha256_array(raw["row_ids"]),
                           "label_sha256": C.sha256_array(raw["labels"]),
                           "isolated_cache_sha256": C.ISOLATED_SHA256,
                           "test_accessed": False, "modes": {}}
    for mode in modes:
        d = S.load_dictionary(C.DATA / "TR" / f"{mode}_dict.npz")
        match = S.match_corpus(enums, n_atoms, d)
        payload = {
            "graph_atom_ptr": match.atom_ptr,
            "n_atoms": n_atoms,
            "row_id": raw["row_ids"].astype(np.int64),
            "y_raw": raw["labels"].astype(np.float32),
            "x_ptr": match.x_ptr,
            "x_idx": match.x_idx,
            "x_val": match.x_val,
            "node_label": np.concatenate([g.node_label for g in graphs]).astype(np.int32),
            "n_instances_total": np.asarray(
                [sum(int(e[k]["n"]) for k in C.DICT_SIZES) for e in enums], np.int32),
        }
        C.atomic_write_npz(C.DATA / "TR" / f"valid_{mode}_x.npz", payload)
        matched_instances = int(match.x_val.sum()) if match.x_val.size else 0
        out["modes"][mode] = {
            "p_roles": int(d.n_roles),
            "x_nnz": int(match.x_idx.size),
            "atom_rows_with_any_role": int(np.sum(np.diff(match.x_ptr) > 0)),
            "atoms": int(n_atoms.sum()),
            "sha256": C.sha256_file(C.DATA / "TR" / f"valid_{mode}_x.npz"),
            "instances_total": int(sum(int(x) for x in payload["n_instances_total"])),
        }
    out["seconds"] = time.perf_counter() - t0
    C.write_json(C.ANALYSIS / "valid_encoding.json", out)
    C.log(f"valid encoding: {out['n_graphs']} molecules, {out['seconds']:.1f}s")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, choices=["D0", "D1", "TR"])
    parser.add_argument("--modes", default="CORE,ALL")
    parser.add_argument("--valid", action="store_true")
    args = parser.parse_args()
    modes = tuple(m.strip().upper() for m in args.modes.split(",") if m.strip())
    if args.valid:
        prepare_valid(modes)
    else:
        prepare(args.split, modes)


if __name__ == "__main__":
    main()

"""P0 assets: one shared ALL-Fit descriptor basis, CORE/TAIL role split,
three input transforms and the exact ``q = U D`` cache.

Rebuilds, per split, from the frozen rooted 1-5 node attributed enumeration:

* ``ALL``  = every Fit-seen structure type / response role (no DF floor, no cap);
* ``CORE`` = the frozen SRR rule (inherited, unchanged);
* ``TAIL`` = ALL \\ CORE;
* one SVD basis ``D_ALL`` over the complete ALL-Fit descriptor matrix (the six
  original descriptor blocks), the same deterministic sign rule and overall RMS
  normalisation as the previous round.  ``D_CORE = D_ALL[core_role_ids]`` and
  ``D_TAIL = D_ALL[tail_role_ids]``; no CORE-specific SVD or renormalisation.

Also stores the per-size atom-instance scale ``s_k`` (Fit-only, ALL instances),
the stratified TAIL / ALL null descriptor permutations, and the atom support
classes used in Stage A4.

Everything is Fit-only per split.  Dev rows are encoded, never selected on.
"""

from __future__ import annotations

import argparse
import time
from itertools import permutations
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp

import scg_common as C
import rs_struct as S
import srr_dict as SD
import srr_graph as G

RAW_KEYS = ("row_ids", "labels", "atom_ptr", "edge_ptr", "atom_class", "atom_charge",
            "atom_h", "edge_u", "edge_v", "edge_class")
RAW_PREFIX = {"atom_ptr": "raw_{}_atom_ptr", "edge_ptr": "raw_{}_edge_ptr",
              "atom_class": "raw_{}_atom_class", "atom_charge": "raw_{}_atom_charge",
              "atom_h": "raw_{}_atom_h", "edge_u": "raw_{}_edge_u",
              "edge_v": "raw_{}_edge_v", "edge_class": "raw_{}_edge_class"}


# ---------------------------------------------------------------------------
# isolated-cache readers (explicit key whitelist, never a Test key)
# ---------------------------------------------------------------------------


def _raw_keys(split: str, want_labels: bool) -> list[str]:
    keys = [f"row_ids_{split}", f"raw_{split}_atom_ptr", f"raw_{split}_edge_ptr",
            f"raw_{split}_atom_class", f"raw_{split}_atom_charge", f"raw_{split}_atom_h",
            f"raw_{split}_edge_u", f"raw_{split}_edge_v", f"raw_{split}_edge_class"]
    if want_labels:
        keys.append(f"labels_{split}")
    return keys


def load_raw(split: str, want_labels: bool = True) -> dict[str, Any]:
    keys = _raw_keys(split, want_labels)
    got = C.load_isolated(split, keys)
    out: dict[str, Any] = {"sha256": str(got["_sha256"])}
    out["row_ids"] = got[f"row_ids_{split}"].astype(np.int64)
    for key in RAW_KEYS:
        if key in ("row_ids", "labels"):
            continue
        out[key] = got[RAW_PREFIX[key].format(split)]
    if want_labels:
        out["labels"] = got[f"labels_{split}"].astype(np.float64)
    return out


def graph_at(raw: Mapping[str, Any], row: int) -> G.RawGraph:
    """One RAW-whitelist graph with each physical bond stored once."""
    a0, a1 = int(raw["atom_ptr"][row]), int(raw["atom_ptr"][row + 1])
    e0, e1 = int(raw["edge_ptr"][row]), int(raw["edge_ptr"][row + 1])
    node = G.encode_node_label(raw["atom_class"][a0:a1], raw["atom_charge"][a0:a1],
                               raw["atom_h"][a0:a1])
    u = np.asarray(raw["edge_u"][e0:e1], np.int64)
    v = np.asarray(raw["edge_v"][e0:e1], np.int64)
    cls = np.asarray(raw["edge_class"][e0:e1], np.uint8)
    lo = np.minimum(u, v)
    hi = np.maximum(u, v)
    order = np.lexsort((cls, hi, lo))
    lo, hi, cls = lo[order], hi[order], cls[order]
    pairs = np.stack([lo, hi], axis=1)
    uniq, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    last = first + counts - 1
    if not np.array_equal(cls[first], cls[last]):
        raise ValueError("inconsistent directed bond records")
    lo_u = uniq[:, 0].astype(np.int64)
    hi_u = uniq[:, 1].astype(np.int64)
    cls_u = cls[first]
    order = np.lexsort((hi_u, lo_u))
    return G.RawGraph(n=a1 - a0, node_label=node,
                      edge_u=lo_u[order].astype(np.int32),
                      edge_v=hi_u[order].astype(np.int32),
                      edge_label=cls_u[order], row_index=int(row),
                      row_id=int(raw["row_ids"][row]), meta={"split": "train"})


# ---------------------------------------------------------------------------
# shared ALL-Fit descriptor basis (six original blocks, one SVD, fixed signs)
# ---------------------------------------------------------------------------


def build_all_descriptors(d: SD.Dictionary) -> dict[str, Any]:
    """Descriptor blocks of every ALL role, one SVD, deterministic signs.

    Identical construction to the previous round's ``build_descriptors`` but it
    also returns the left singular vectors ``u`` (roles x rank), the singular
    values and the right singular vectors ``vt`` (rank x raw descriptor dim).
    """
    cache = S.TypeCache(d)
    topo_keys = set()
    for r in range(d.n_roles):
        t = int(d.role_type[r])
        info = cache.info(t)
        topo_keys.add(S.topology_root_key(info["labels"], info["edge"],
                                          int(d.role_min_slot[r])))
    topo_vocab = {key: i for i, key in enumerate(sorted(topo_keys))}
    p = int(d.n_roles)
    parts: dict[str, list[np.ndarray]] = {k: [] for k in S.BLOCK_ORDER}
    for r in range(p):
        b = S.descriptor_for_role(d, cache, r, topo_vocab, len(topo_vocab))
        for key in S.BLOCK_ORDER:
            parts[key].append(b[key])
    raw: dict[str, np.ndarray] = {}
    raw64: dict[str, np.ndarray] = {}
    for key in S.BLOCK_ORDER:
        arr = np.stack(parts[key], axis=0).astype(np.float64)
        arr = S._l2_rows(arr)
        if not np.any(arr):
            raise RuntimeError(f"empty descriptor block {key}")
        raw64[key] = arr
        raw[key] = arr.astype(np.float32)
    combined = np.concatenate([raw64[key] for key in S.BLOCK_ORDER], axis=1)
    u, s, vt = np.linalg.svd(combined, full_matrices=False)
    tol = max(combined.shape) * np.finfo(np.float64).eps * (s[0] if s.size else 0.0)
    rank = int(np.sum(s > tol))
    q = int(min(rank, C.Q_DIM))
    if q != C.Q_DIM:
        raise RuntimeError(f"descriptor rank below the frozen 128: rank={rank} q={q}")
    u = u[:, :q].copy()
    for col in range(q):
        idx = int(np.argmax(np.abs(u[:, col])))
        if u[idx, col] < 0:
            u[:, col] *= -1.0
    basis = u / np.sqrt(np.mean(np.sum(u ** 2, axis=1)))
    # B4 spectrum parameterisation: U * Sigma, rescaled to the same overall RMS
    score = u * s[:q]
    score /= np.sqrt(np.mean(np.sum(score ** 2, axis=1)))
    return {"basis": basis.astype(np.float32), "score": score.astype(np.float32),
            "u": u.astype(np.float32), "s": s[:q].astype(np.float64),
            "vt": vt[:q].astype(np.float32), "rank": rank, "q": q,
            "raw": raw, "raw_dim": int(combined.shape[1]),
            "topo_vocab_size": len(topo_vocab)}


# ---------------------------------------------------------------------------
# role-level bookkeeping
# ---------------------------------------------------------------------------


def core_to_all_roles(core: SD.Dictionary, all_d: SD.Dictionary) -> np.ndarray:
    """Exact (type key, orbit) -> ALL role id map for every CORE role."""
    key_to_type = {(int(a), int(b)): i for i, (a, b) in enumerate(
        zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))}
    role_of = {(int(all_d.role_type[r]), int(all_d.role_orbit[r])): r
               for r in range(all_d.n_roles)}
    core_type_keys = set(zip(core.node_code.tolist(), core.edge_code.tolist()))
    all_type_keys = set(zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))
    missing = core_type_keys - all_type_keys
    if missing:
        raise RuntimeError(f"{len(missing)} CORE types absent from ALL")
    out = np.full(core.n_roles, -1, np.int64)
    for r in range(core.n_roles):
        t = int(core.role_type[r])
        key = (int(core.node_code[t]), int(core.edge_code[t]))
        at = key_to_type[key]
        if int(all_d.k[at]) != int(core.k[t]):
            raise RuntimeError("size mismatch in role mapping")
        rid = role_of.get((at, int(core.role_orbit[r])), -1)
        if rid < 0:
            raise RuntimeError(f"CORE role {r} has no ALL counterpart")
        if int(all_d.role_k[rid]) != int(core.role_k[r]):
            raise RuntimeError("role size mismatch")
        if int(all_d.role_min_slot[rid]) != int(core.role_min_slot[r]):
            raise RuntimeError("role root slot mismatch")
        out[r] = rid
    if np.unique(out).size != out.size:
        raise RuntimeError("CORE role map is not injective")
    return out


def role_root_class(d: SD.Dictionary) -> np.ndarray:
    """Atom class (16 categories) of the root atom of every response role."""
    out = np.zeros(d.n_roles, np.int32)
    for r in range(d.n_roles):
        t = int(d.role_type[r])
        k = int(d.k[t])
        labels = S.E.decode_node_code(int(d.node_code[t]), k)
        root = int(d.role_min_slot[r])
        out[r] = int(labels[root]) // 36
    return out


def _strata_perm(d: SD.Dictionary, df: np.ndarray, members: np.ndarray, *,
                 seed: int) -> dict[str, Any]:
    """Within-size, root-class and Fit-DF-quartile permutations of ``members``.

    Merge hierarchy (never across structure size):
      L0 (size, root_class, DF quartile) -> L1 (size, root_class) ->
      L2 (size, DF quartile) -> L3 (size).  The number of roles that fall
      through each level is recorded.
    """
    rng = np.random.default_rng(int(seed))
    size = np.asarray(d.role_k, np.int64)
    cls = role_root_class(d)
    vals = np.asarray(df, np.int64)
    l0: dict[tuple, list[int]] = {}
    l1: dict[tuple, list[int]] = {}
    l2: dict[tuple, list[int]] = {}
    l3: dict[tuple, list[int]] = {}
    for k in C.DICT_SIZES:
        sel = members[size[members] == k]
        if sel.size == 0:
            continue
        v = vals[sel]
        edges = np.quantile(v, [0.25, 0.5, 0.75], method="inverted_cdf")
        bins = np.searchsorted(edges, v, side="left")
        for rid, b in zip(sel.tolist(), bins.tolist()):
            l0.setdefault((k, int(cls[rid]), int(b)), []).append(int(rid))
    kept: dict[tuple, list[int]] = {}
    moved_l1 = 0
    for key, ids in l0.items():
        if len(ids) >= 2:
            kept[key] = ids
        else:
            moved_l1 += len(ids)
            l1.setdefault((key[0], key[1]), []).extend(ids)
    moved_l2 = 0
    for key, ids in l1.items():
        if len(ids) >= 2:
            kept.setdefault(key, []).extend(ids)
        else:
            moved_l2 += len(ids)
            l2.setdefault((key[0],), []).extend(ids)
    # L2 groups are keyed by size only here because a singleton L0/L1 group has
    # no stable DF bin; the size is still never merged.
    moved_l3 = 0
    for key, ids in l2.items():
        if len(ids) >= 2:
            kept.setdefault(key, []).extend(ids)
        else:
            moved_l3 += len(ids)
            l3.setdefault((key[0],), []).extend(ids)
    for key, ids in l3.items():
        kept.setdefault(key, []).extend(ids)
    perm_of: dict[int, int] = {}
    n_fixed = 0
    for key in sorted(kept):
        ids = sorted(kept[key])
        if len(ids) < 2:
            n_fixed += len(ids)
            for rid in ids:
                perm_of[rid] = rid
            continue
        local = rng.permutation(len(ids))
        for _ in range(len(ids)):
            if np.all(local != np.arange(len(ids))):
                break
            local = np.roll(local, 1)
        for src, dst in zip(ids, [ids[i] for i in local.tolist()]):
            perm_of[src] = dst
    out = np.arange(int(d.n_roles), dtype=np.int64)
    for rid, dst in perm_of.items():
        out[rid] = dst
    member_mask = np.zeros(int(d.n_roles), bool)
    member_mask[members] = True
    changed = member_mask & (out != np.arange(int(d.n_roles)))
    return {"perm": out, "n_members": int(members.size),
            "n_changed": int(changed.sum()),
            "changed_fraction": float(changed.sum() / max(1, members.size)),
            "moved_by_root_class_fallback": int(moved_l1),
            "moved_by_df_fallback": int(moved_l2 + moved_l3),
            "n_strata": len(kept), "n_singleton_roles": int(n_fixed),
            "strata_sizes": sorted(len(v) for v in kept.values())[::-1][:12],
            "changed_mask": changed}


# ---------------------------------------------------------------------------
# preparation
# ---------------------------------------------------------------------------


def _rows_for(split: str, raw: Mapping[str, Any]) -> dict[str, Any]:
    if split == "TR":
        fit_ids = np.asarray(raw["row_ids"], np.int64)
        dev_ids = np.zeros(0, np.int64)
        scaffold: dict[int, str] = {}
        identity = C.ISOLATED_SHA256
    else:
        info = C.load_split(split)
        fit_ids = np.asarray(info["fit_rows"], np.int64)
        dev_ids = np.asarray(info["dev_rows"], np.int64)
        scaffold = info["scaffold_by_row"]
        identity = info["identity_sha256"]
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    fit_pos = np.asarray([pos[int(r)] for r in fit_ids], np.int64)
    dev_pos = np.asarray([pos[int(r)] for r in dev_ids], np.int64)
    return {"fit_ids": fit_ids, "dev_ids": dev_ids, "fit_pos": fit_pos,
            "dev_pos": dev_pos, "scaffold": scaffold, "identity": identity}


def _atom_classes(enums: Sequence[Mapping[int, Mapping[str, np.ndarray]]],
                  n_atoms: Sequence[int], all_keys: set[tuple[int, int]],
                  key_id: Mapping[tuple[int, int], int]) -> dict[str, np.ndarray]:
    """Per-atom counts of Fit-seen / Fit-unseen instances, per size and total."""
    n = int(sum(int(x) for x in n_atoms))
    seen_tot = np.zeros(n, np.int64)
    unseen_tot = np.zeros(n, np.int64)
    seen_k = np.zeros((n, len(C.DICT_SIZES)), np.int64)
    off = 0
    for enum, na in zip(enums, n_atoms):
        na = int(na)
        for j, k in enumerate(C.DICT_SIZES):
            block = enum[k]
            m = int(block["n"])
            if m == 0:
                continue
            nodes = block["nodes"]
            for i in range(m):
                t = key_id.get((int(block["node_code"][i]), int(block["edge_code"][i])), -1)
                atoms = nodes[i, :k].astype(np.int64) + off
                if t >= 0:
                    seen_tot[atoms] += 1
                    seen_k[atoms, j] += 1
                else:
                    unseen_tot[atoms] += 1
        off += na
    cls = np.full(n, 2, np.int8)          # 2 = only Fit-unseen / no seen instance
    cls[(unseen_tot == 0) & (seen_tot > 0)] = 0   # full ego seen
    cls[(unseen_tot > 0) & (seen_tot > 0)] = 1    # full ego unseen, roles seen
    return {"seen": seen_tot, "unseen": unseen_tot, "seen_k": seen_k, "class": cls}


def prepare(split: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    raw = load_raw("train")
    sel = _rows_for(split, raw)
    out_dir = C.DATA / split
    out_dir.mkdir(parents=True, exist_ok=True)
    fit_pos, dev_pos = sel["fit_pos"], sel["dev_pos"]
    all_pos = np.concatenate([fit_pos, dev_pos]) if dev_pos.size else fit_pos.copy()
    n_fit = int(fit_pos.size)
    n_graphs = int(all_pos.size)
    C.log(f"{split}: {n_fit} Fit / {n_graphs - n_fit} Dev graphs")

    graphs = [graph_at(raw, int(r)) for r in all_pos]
    n_atoms = np.asarray([g.n for g in graphs], np.int32)
    y_raw = np.asarray(raw["labels"][all_pos], np.float64)
    if not np.isfinite(y_raw).all():
        raise ValueError("non-finite label")
    y_mean = float(y_raw[:n_fit].mean())
    y_std = float(y_raw[:n_fit].std(ddof=0))
    y_stdz = ((y_raw - y_mean) / y_std).astype(np.float32)

    t = time.perf_counter()
    enums = [S.enumerate_graph(g) for g in graphs]
    C.log(f"{split}: enumeration {time.perf_counter() - t:.1f}s")
    t = time.perf_counter()
    discovered = S.discover_fit(graphs[:n_fit])
    C.log(f"{split}: discovery {time.perf_counter() - t:.1f}s")

    all_d, all_info = S.dictionary_from_discovered(discovered, "ALL")
    core_d, core_info = S.dictionary_from_discovered(discovered, "CORE")
    core_role_ids = core_to_all_roles(core_d, all_d)
    core_mask = np.zeros(all_d.n_roles, bool)
    core_mask[core_role_ids] = True
    tail_role_ids = np.flatnonzero(~core_mask)
    if int(core_role_ids.size) != core_d.n_roles:
        raise RuntimeError("CORE/ALL role count mismatch")
    if np.any(all_d.role_k[core_role_ids] != core_d.role_k):
        raise RuntimeError("CORE role sizes differ from ALL")

    meta: dict[str, Any] = {
        "split": split, "identity_sha256": sel["identity"],
        "n_fit": n_fit, "n_dev": n_graphs - n_fit, "n_atoms": int(n_atoms.sum()),
        "label_mean": y_mean, "label_std": y_std,
        "row_ids_sha256": C.sha256_array(np.asarray([g.row_id for g in graphs], np.int64)),
        "fit_rows_sha256": C.sha256_array(sel["fit_ids"]),
        "dev_rows_sha256": C.sha256_array(sel["dev_ids"]),
        "isolated_cache_sha256": C.ISOLATED_SHA256,
        "test_accessed": False, "teacher_accessed": False,
        "core": core_info, "all": all_info,
        "n_core_roles": int(core_role_ids.size),
        "n_tail_roles": int(tail_role_ids.size),
        "core_role_ids_sha256": C.sha256_array(core_role_ids),
        "all_role_sha256": all_d.role_sha256,
        "core_role_sha256": core_d.role_sha256,
    }
    S.save_dictionary(all_d, all_info, out_dir / "ALL_dict.npz")
    S.save_dictionary(core_d, core_info, out_dir / "CORE_dict.npz")
    core_d.role_sha256 = SD.role_registry_hash(core_d)
    meta["core_role_sha256"] = core_d.role_sha256

    t = time.perf_counter()
    seen_keys = set(zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))
    core_keys = set(zip(core_d.node_code.tolist(), core_d.edge_code.tolist()))
    match = S.match_corpus(enums, n_atoms, all_d, seen_keys=seen_keys,
                           core_keys=core_keys)
    all_d.role_occ_freq = match.occ_freq.copy()
    all_d.role_sha256 = SD.role_registry_hash(all_d)
    C.log(f"{split}: ALL matching {time.perf_counter() - t:.1f}s "
          f"nnz={match.x_idx.size} classes={match.class_counts}")

    key_id = {key: i for i, key in enumerate(
        zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))}
    atom_cls = _atom_classes(enums, n_atoms, seen_keys, key_id)

    # Fit role document frequency / Dev role document frequency (per graph)
    role_df_fit = np.zeros(all_d.n_roles, np.int64)
    role_df_dev = np.zeros(all_d.n_roles, np.int64)
    for gi in range(n_graphs):
        a0, a1 = int(match.atom_ptr[gi]), int(match.atom_ptr[gi + 1])
        v0, v1 = int(match.x_ptr[a0]), int(match.x_ptr[a1])
        if v1 <= v0:
            continue
        cols = np.unique(match.x_idx[v0:v1])
        if gi < n_fit:
            role_df_fit[cols] += 1
        else:
            role_df_dev[cols] += 1

    # Fit-only per-size atom instance scale from the ALL raw counts
    size_of_role = all_d.role_k.astype(np.int64)
    fit_atom_stop = int(match.atom_ptr[n_fit])
    n_vk = np.zeros((fit_atom_stop, len(C.DICT_SIZES)), np.float64)
    v0, v1 = int(match.x_ptr[0]), int(match.x_ptr[fit_atom_stop])
    cols = match.x_idx[v0:v1].astype(np.int64)
    vals = match.x_val[v0:v1].astype(np.float64)
    rows = np.repeat(np.arange(fit_atom_stop, dtype=np.int64),
                     np.diff(match.x_ptr[:fit_atom_stop + 1]))
    np.add.at(n_vk, (rows, size_of_role[cols] - 1), vals)
    scale = np.maximum(1.0, np.sqrt(np.mean(n_vk ** 2, axis=0)))
    meta["size_scale"] = scale.tolist()
    meta["size_scale_counts"] = {
        str(k): {"mean": float(n_vk[:, j].mean()), "rms": float(np.sqrt(np.mean(n_vk[:, j] ** 2))),
                 "max": float(n_vk[:, j].max())}
        for j, k in enumerate(C.DICT_SIZES)}
    meta["atom_class_counts"] = {str(i): int((atom_cls["class"] == i).sum()) for i in range(3)}

    payload = {
        "graph_atom_ptr": match.atom_ptr, "n_atoms": n_atoms,
        "row_id": np.asarray([g.row_id for g in graphs], np.int64),
        "y_raw": y_raw.astype(np.float32), "y_std": y_stdz,
        "is_fit": (np.arange(n_graphs) < n_fit),
        "x_ptr": match.x_ptr, "x_idx": match.x_idx.astype(np.int32),
        "x_val": match.x_val, "role_df_fit": role_df_fit.astype(np.int32),
        "role_df_dev": role_df_dev.astype(np.int32),
        "role_occ": match.occ_freq.astype(np.int64),
        "role_k": all_d.role_k.astype(np.int8),
        "role_type": all_d.role_type.astype(np.int32),
        "role_orbit": all_d.role_orbit.astype(np.int16),
        "role_root_class": role_root_class(all_d).astype(np.int8),
        "core_role_ids": core_role_ids.astype(np.int64),
        "tail_role_ids": tail_role_ids.astype(np.int64),
        "size_scale": scale.astype(np.float64),
        "per_graph_class": match.per_graph_class.astype(np.int32),
        "atom_seen": atom_cls["seen"].astype(np.int32),
        "atom_unseen": atom_cls["unseen"].astype(np.int32),
        "atom_class": atom_cls["class"].astype(np.int8),
        "atom_size_seen": atom_cls["seen_k"].astype(np.int32),
        "n_instances_total": np.asarray(
            [sum(int(e[k]["n"]) for k in C.DICT_SIZES) for e in enums], np.int32),
        "node_label": np.concatenate([g.node_label for g in graphs]).astype(np.int32),
    }
    C.atomic_write_npz(out_dir / "x.npz", payload)

    # descriptors / basis / null permutations
    t = time.perf_counter()
    desc = build_all_descriptors(all_d)
    C.log(f"{split}: descriptors {time.perf_counter() - t:.1f}s "
          f"raw_dim={desc['raw_dim']} rank={desc['rank']} q={desc['q']}")
    tail_perm = _strata_perm(all_d, role_df_fit, tail_role_ids, seed=C.PERM_SEED)
    all_perm = _strata_perm(all_d, role_df_fit, np.arange(all_d.n_roles), seed=C.PERM_SEED)
    desc_payload: dict[str, np.ndarray] = {
        "basis": desc["basis"], "score": desc["score"], "u": desc["u"],
        "s": desc["s"], "vt": desc["vt"],
        "tail_perm": tail_perm["perm"].astype(np.int64),
        "all_perm": all_perm["perm"].astype(np.int64),
    }
    for key, arr in desc["raw"].items():
        desc_payload[f"raw_{key}"] = arr
    C.atomic_write_npz(out_dir / "desc.npz", desc_payload)

    # REAL/NULL descriptor geometry and instance mass
    tail_rows = desc["basis"][tail_role_ids]
    tail_null_rows = desc["basis"][tail_perm["perm"][tail_role_ids]]
    cos = np.sum(tail_rows * tail_null_rows, axis=1) / np.maximum(
        1e-12, np.linalg.norm(tail_rows, axis=1) * np.linalg.norm(tail_null_rows, axis=1))
    occ_tail = match.occ_freq[tail_role_ids].astype(np.float64)
    changed = tail_perm["changed_mask"][tail_role_ids]
    meta["tail_null"] = {
        **{k: v for k, v in tail_perm.items() if k not in ("perm", "changed_mask")},
        "median_abs_descriptor_cosine": float(np.median(np.abs(cos))),
        "mean_abs_descriptor_cosine": float(np.mean(np.abs(cos))),
        "fraction_abs_cosine_lt_0p1": float(np.mean(np.abs(cos) < 0.1)),
        "instance_mass_changed_fraction": float(
            occ_tail[changed].sum() / max(1.0, occ_tail.sum())),
        "role_occ_changed_fraction": float(changed.mean()),
    }
    all_changed = all_perm["changed_mask"]
    meta["all_null"] = {
        **{k: v for k, v in all_perm.items() if k not in ("perm", "changed_mask")},
        "role_occ_changed_fraction": float(all_changed.mean()),
    }
    meta["desc_sha256"] = C.sha256_file(out_dir / "desc.npz")
    meta["x_sha256"] = C.sha256_file(out_dir / "x.npz")
    meta["seconds"] = time.perf_counter() - t0
    C.write_json(out_dir / "meta.json", meta)
    C.log(f"{split}: prepared in {meta['seconds']:.1f}s "
          f"(scale={np.round(scale, 2).tolist()})")
    return meta


# ---------------------------------------------------------------------------
# q = U D cache
# ---------------------------------------------------------------------------


_X_CACHE: dict[str, dict[str, np.ndarray]] = {}
_D_CACHE: dict[str, dict[str, np.ndarray]] = {}


def _x(split: str) -> dict[str, np.ndarray]:
    if split not in _X_CACHE:
        with np.load(C.DATA / split / "x.npz", allow_pickle=False) as handle:
            _X_CACHE[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _X_CACHE[split]


def _d(split: str) -> dict[str, np.ndarray]:
    if split not in _D_CACHE:
        with np.load(C.DATA / split / "desc.npz", allow_pickle=False) as handle:
            _D_CACHE[split] = {k: np.asarray(handle[k]) for k in handle.files}
    return _D_CACHE[split]


def size_scale_of(split: str, role_k: np.ndarray) -> np.ndarray:
    scale = _x(split)["size_scale"].astype(np.float64)
    return np.maximum(1.0, scale[np.asarray(role_k, np.int64) - 1])


def sparse_counts(split: str, transform: str,
                  valid: bool = False) -> sp.csr_matrix:
    """(n_atoms x P_ALL) role counts with the named input transform applied."""
    if valid:
        path = C.DATA / "TR" / "valid_x.npz"
        with np.load(path, allow_pickle=False) as handle:
            payload = {k: np.asarray(handle[k]) for k in handle.files}
    else:
        payload = _x(split)
    role_k = payload["role_k"].astype(np.int64)
    n_atoms = int(payload["graph_atom_ptr"][-1])
    p = int(role_k.size)
    vals = payload["x_val"].astype(np.float32)
    if transform == "LOG":
        vals = np.log1p(vals)
    elif transform == "SCALED-LOG":
        vals = np.log1p(vals) / size_scale_of("TR" if valid else split, role_k)[payload["x_idx"]]
    elif transform == "RAW-SCALED":
        vals = vals / size_scale_of("TR" if valid else split, role_k)[payload["x_idx"]]
    else:
        raise KeyError(transform)
    return sp.csr_matrix((vals.astype(np.float32), payload["x_idx"].astype(np.int64),
                          payload["x_ptr"].astype(np.int64)), shape=(n_atoms, p))


def q_matrix(split: str, transform: str, variant: str, *,
             valid: bool = False) -> dict[str, Any]:
    """Exact ``q = (U D)`` cache for one arm variant."""
    x = _x("TR") if valid else _x(split)
    d = _d("TR") if valid else _d(split)
    role_k = x["role_k"].astype(np.int64)
    core_ids = x["core_role_ids"].astype(np.int64)
    tail_ids = x["tail_role_ids"].astype(np.int64)
    all_perm = d["all_perm"].astype(np.int64)
    tail_perm = d["tail_perm"].astype(np.int64)
    basis = d["basis"] if not variant.endswith("_score") else d["score"]
    if variant in ("core", "core_score"):
        cols = core_ids
        rows = core_ids
    elif variant in ("tail", "tail_score"):
        cols = tail_ids
        rows = tail_ids
    elif variant in ("tail_null", "tail_null_score"):
        cols = tail_ids
        rows = tail_perm[tail_ids]
    elif variant in ("all", "all_score"):
        cols = np.arange(role_k.size, dtype=np.int64)
        rows = cols
    elif variant == "all_null":
        cols = np.arange(role_k.size, dtype=np.int64)
        rows = all_perm
    else:
        raise KeyError(variant)
    u = sparse_counts(split, transform, valid=valid)
    sub = u[:, cols]
    q = np.asarray(sub @ basis[rows].astype(np.float32), dtype=np.float32)
    if q.shape[1] != C.Q_DIM:
        raise RuntimeError(f"q width {q.shape[1]} != {C.Q_DIM}")
    return {"q": q, "n_atoms": int(q.shape[0]), "cols": cols, "rows": rows,
            "transform": transform, "variant": variant,
            "q_sha256": C.sha256_array(q),
            "q_rms": float(np.sqrt(np.mean(q.astype(np.float64) ** 2))),
            "q_mean_abs": float(np.mean(np.abs(q.astype(np.float64)))),
            "q_frobenius": float(np.linalg.norm(q.astype(np.float64)))}


def combined_q(split: str, transform: str, variant: str, *,
               valid: bool = False) -> dict[str, Any]:
    """q_core (+ q_tail) combinations used by the Stage B/C arms."""
    if variant.startswith("vocab_"):
        path = C.DATA / split / f"{variant}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"vocabulary q cache missing: {path}")
        with np.load(path, allow_pickle=False) as handle:
            roles = np.asarray(handle["roles"], np.int64)
            perm = np.asarray(handle["perm"], np.int64)
            q_train = np.asarray(handle["q"], np.float32)
        if valid:
            # rebuild from the Valid counts against the full-Train vocabulary
            basis = _d("TR")["basis"]
            u = sparse_counts(split, transform, valid=True)
            q = np.asarray(u[:, roles] @ basis[perm[roles]].astype(np.float32),
                           np.float32)
            if q.shape[0] == q_train.shape[0]:
                raise RuntimeError("valid vocabulary q has Train row count")
        else:
            q = q_train
        return {"q": q, "q_sha256": C.sha256_array(q),
                "q_rms": float(np.sqrt(np.mean(q.astype(np.float64) ** 2))),
                "transform": transform, "variant": variant}
    if variant == "core":
        return q_matrix(split, transform, "core", valid=valid)
    if variant == "tail_null":
        core = q_matrix(split, transform, "core", valid=valid)
        tail = q_matrix(split, transform, "tail_null", valid=valid)
        q = core["q"] + tail["q"]
        return {"q": q, "q_sha256": C.sha256_array(q), "parts": [core, tail],
                "q_rms": float(np.sqrt(np.mean(q ** 2))),
                "transform": transform, "variant": variant}
    if variant == "tail_half":
        core = q_matrix(split, transform, "core", valid=valid)
        tail = q_matrix(split, transform, "tail", valid=valid)
        q = core["q"] + 0.5 * tail["q"]
        return {"q": q, "q_sha256": C.sha256_array(q), "parts": [core, tail],
                "q_rms": float(np.sqrt(np.mean(q ** 2))),
                "transform": transform, "variant": variant}
    if variant == "tail_real":
        core = q_matrix(split, transform, "core", valid=valid)
        tail = q_matrix(split, transform, "tail", valid=valid)
        q = core["q"] + tail["q"]
        return {"q": q, "q_sha256": C.sha256_array(q), "parts": [core, tail],
                "q_rms": float(np.sqrt(np.mean(q ** 2))),
                "transform": transform, "variant": variant}
    return q_matrix(split, transform, variant, valid=valid)


# ---------------------------------------------------------------------------
# full-Train Valid encoding (features only; labels never read here)
# ---------------------------------------------------------------------------


def prepare_valid() -> dict[str, Any]:
    """Encode the 420 Official Valid molecules against the full-Train assets.

    Features only: the Valid label array is not opened.  Called after the final
    queue is locked; the evaluation step reads labels exactly once afterwards.
    """
    t0 = time.perf_counter()
    raw = load_raw("valid", want_labels=False)
    graphs = [graph_at(raw, i) for i in range(int(raw["row_ids"].size))]
    n_atoms = np.asarray([g.n for g in graphs], np.int32)
    enums = [S.enumerate_graph(g) for g in graphs]
    all_d = S.load_dictionary(C.DATA / "TR" / "ALL_dict.npz")
    match = S.match_corpus(enums, n_atoms, all_d)
    key_id = {key: i for i, key in enumerate(
        zip(all_d.node_code.tolist(), all_d.edge_code.tolist()))}
    seen_keys = set(key_id)
    atom_cls = _atom_classes(enums, n_atoms, seen_keys, key_id)
    payload = {
        "graph_atom_ptr": match.atom_ptr, "n_atoms": n_atoms,
        "row_id": raw["row_ids"].astype(np.int64),
        "x_ptr": match.x_ptr, "x_idx": match.x_idx.astype(np.int32),
        "x_val": match.x_val,
        "role_k": all_d.role_k.astype(np.int8),
        "role_type": all_d.role_type.astype(np.int32),
        "role_orbit": all_d.role_orbit.astype(np.int16),
        "role_root_class": role_root_class(all_d).astype(np.int8),
        "core_role_ids": _x("TR")["core_role_ids"].astype(np.int64),
        "tail_role_ids": _x("TR")["tail_role_ids"].astype(np.int64),
        "size_scale": _x("TR")["size_scale"].astype(np.float64),
        "n_instances_total": np.asarray(
            [sum(int(e[k]["n"]) for k in C.DICT_SIZES) for e in enums], np.int32),
        "node_label": np.concatenate([g.node_label for g in graphs]).astype(np.int32),
        "atom_seen": atom_cls["seen"].astype(np.int32),
        "atom_unseen": atom_cls["unseen"].astype(np.int32),
        "atom_class": atom_cls["class"].astype(np.int8),
    }
    C.atomic_write_npz(C.DATA / "TR" / "valid_x.npz", payload)
    out = {"n_graphs": int(raw["row_ids"].size), "n_atoms": int(n_atoms.sum()),
           "row_ids_sha256": C.sha256_array(raw["row_ids"]),
           "x_nnz": int(match.x_idx.size),
           "sha256": C.sha256_file(C.DATA / "TR" / "valid_x.npz"),
           "label_read": False, "test_accessed": False,
           "seconds": time.perf_counter() - t0}
    C.write_json(C.ANALYSIS / "valid_encoding.json", out)
    C.log(f"valid encoding: {out}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=None, choices=["D0", "D1", "TR"])
    parser.add_argument("--valid", action="store_true")
    args = parser.parse_args()
    if args.valid:
        prepare_valid()
    elif args.split:
        prepare(args.split)
    else:
        parser.error("either --split or --valid is required")


if __name__ == "__main__":
    main()

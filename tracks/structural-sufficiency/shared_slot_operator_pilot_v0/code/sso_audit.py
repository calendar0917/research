"""Short representation audit of the frozen 1,018-dim role-count matrix X.

Reported (no extra collision model is fitted):

* Train/Valid unique exact sparse integer X vectors and the atom fraction that
  lives in repeated groups (so singleton groups cannot inflate a ceiling);
* the fraction of Valid atoms whose X also occurs in Train;
* how many X groups contain more than one *complete* RAW rooted radius-2 ego,
  decided by exact isomorphism (root position, atom labels and bond labels all
  preserved); WL refinement is only a filter and is never treated as identity;
* the empirical collision error and the in-sample R^2 ceiling of X alone,
  separately for Train and Valid, plus the Train-group-mean transfer error on
  Valid as an explicitly labelled secondary diagnostic.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

import sso_common as C


# ---------------------------------------------------------------------------
# exact sparse integer X identity
# ---------------------------------------------------------------------------


def x_row_keys(srr: Mapping[str, np.ndarray], split: str) -> list[bytes]:
    ptr = np.asarray(srr[f"{split}_x_csr_ptr"], dtype=np.int64)
    col = np.asarray(srr[f"{split}_x_csr_col"], dtype=np.int16)
    val = np.asarray(srr[f"{split}_x_csr_val"], dtype=np.uint16)
    keys: list[bytes] = []
    for i in range(ptr.size - 1):
        p0, p1 = int(ptr[i]), int(ptr[i + 1])
        keys.append(col[p0:p1].tobytes() + b"|" + val[p0:p1].tobytes())
    return keys


def x_keys_all(srr: Mapping[str, np.ndarray]) -> tuple[list[bytes], np.ndarray]:
    keys = x_row_keys(srr, "train") + x_row_keys(srr, "valid")
    group_ids = np.full(len(keys), -1, dtype=np.int32)
    table: dict[bytes, int] = {}
    for i, key in enumerate(keys):
        gid = table.get(key)
        if gid is None:
            gid = len(table)
            table[key] = gid
        group_ids[i] = gid
    return keys, group_ids


# ---------------------------------------------------------------------------
# complete RAW rooted radius-2 ego: exact identity
# ---------------------------------------------------------------------------


def all_pairs_distance(adj: np.ndarray) -> np.ndarray:
    """Exact BFS distances of a small graph (Floyd-Warshall on a dense matrix)."""
    n = int(adj.shape[0])
    big = np.int64(10 ** 6)
    d = np.where(adj > 0, np.int64(1), big)
    np.fill_diagonal(d, 0)
    for m in range(n):
        d = np.minimum(d, d[:, m:m + 1] + d[m:m + 1, :])
    return d


def ego_payload(adj: np.ndarray, node_label: np.ndarray, dist: np.ndarray,
                root: int, radius: int = 2) -> dict[str, Any]:
    """Complete induced ego on the radius-``radius`` ball of ``root``."""
    ball = np.nonzero(dist[int(root)] <= radius)[0]
    root_pos = int(np.searchsorted(ball, int(root)))
    if int(ball[root_pos]) != int(root):
        raise RuntimeError("root missing from its own ego ball")
    sub = adj[np.ix_(ball, ball)].astype(np.int64)
    ii, jj = np.nonzero(np.triu(sub, 1))
    order = np.lexsort((jj, ii))
    ii, jj = ii[order], jj[order]
    labels = node_label[ball].astype(np.int64)
    return {
        "ball": ball.astype(np.int64),
        "root_pos": root_pos,
        "labels": labels,
        "edge_u": ii.astype(np.int64),
        "edge_v": jj.astype(np.int64),
        "edge_class": (sub[ii, jj] - 1).astype(np.int64),
        "n": int(ball.size),
    }


def wl_signature(payload: Mapping[str, Any], rounds: int = 3) -> tuple[int, ...]:
    """Rooted 1-WL colour multiset: an exact invariant, not an isomorphism test.

    Two egos with different signatures are guaranteed non-isomorphic; equal
    signatures are only a filter for the exact check.
    """
    labels = np.asarray(payload["labels"], dtype=np.int64)
    root_pos = int(payload["root_pos"])
    n = int(labels.size)
    eu = np.asarray(payload["edge_u"], dtype=np.int64)
    ev = np.asarray(payload["edge_v"], dtype=np.int64)
    ec = np.asarray(payload["edge_class"], dtype=np.int64)
    adj: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for a, b, c in zip(eu.tolist(), ev.tolist(), ec.tolist()):
        adj[a].append((b, c))
        adj[b].append((a, c))
    colour = [(int(labels[i]), 1 if i == root_pos else 0) for i in range(n)]
    table: dict[Any, int] = {}
    colour = [table.setdefault(v, len(table)) for v in colour]
    for _ in range(int(rounds)):
        keys = [(colour[i], tuple(sorted((c, colour[j]) for j, c in adj[i])))
                for i in range(n)]
        table = {v: k for k, v in enumerate(sorted(set(keys)))}
        colour = [table[k] for k in keys]
    return tuple(sorted(colour))


def _iso_graph(payload: Mapping[str, Any]):
    import networkx as nx

    g = nx.Graph()
    labels = payload["labels"]
    root_pos = int(payload["root_pos"])
    for i in range(int(labels.size)):
        g.add_node(i, label=int(labels[i]), root=bool(i == root_pos))
    for a, b, c in zip(payload["edge_u"].tolist(), payload["edge_v"].tolist(),
                       payload["edge_class"].tolist()):
        g.add_edge(int(a), int(b), cls=int(c))
    return g


def exact_isomorphic(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """VF2 isomorphism preserving root position, atom labels and bond labels."""
    import networkx as nx

    if int(a["n"]) != int(b["n"]) or len(a["edge_u"]) != len(b["edge_u"]):
        return False
    ga, gb = _iso_graph(a), _iso_graph(b)
    return bool(nx.is_isomorphic(
        ga, gb,
        node_match=lambda x, y: x["label"] == y["label"] and x["root"] == y["root"],
        edge_match=lambda x, y: x["cls"] == y["cls"]))


# ---------------------------------------------------------------------------
# ego classes over the whole dataset
# ---------------------------------------------------------------------------


def ego_classes(graphs_by_split: Mapping[str, Sequence[Any]],
                group_ids: np.ndarray, offsets: Mapping[str, int],
                *, log_every: int = 1000) -> dict[str, Any]:
    """Exact rooted-ego isomorphism classes inside every X group.

    Classes are computed over the union of Train and Valid atoms with one shared
    bucket table, so a class id is a global identity and cross-split statements
    ("this Valid ego never appears in Train") are exact.
    """
    t0 = time.perf_counter()
    per_atom = np.full(int(group_ids.size), -1, dtype=np.int32)
    classes: list[dict[str, Any]] = []
    # bucket -> representative class ids, bucket = (x group, WL signature)
    reps: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    n_vf2 = 0
    for split in C.SPLITS:
        graphs = graphs_by_split[split]
        atom_ptr = np.asarray(C.raw_data()["raw"][split]["atom_ptr"], dtype=np.int64)
        for row, graph in enumerate(graphs):
            adj = graph.adjacency().astype(np.int64)
            labels = graph.node_label
            dist = all_pairs_distance(adj)
            base = int(offsets[split]) + int(atom_ptr[row])
            if int(atom_ptr[row + 1]) - int(atom_ptr[row]) != graph.n:
                raise RuntimeError(f"{split} row {row}: atom pointer does not match the graph")
            for root in range(graph.n):
                atom = base + root
                payload = ego_payload(adj, labels, dist, root)
                gid = int(group_ids[atom])
                sig = wl_signature(payload)
                bucket = (gid, sig)
                candidates = reps.get(bucket)
                found = None
                if candidates is not None:
                    for cid in candidates:
                        n_vf2 += 1
                        if exact_isomorphic(classes[cid]["payload"], payload):
                            found = cid
                            break
                if found is None:
                    found = len(classes)
                    classes.append({"x_group": gid, "signature": sig,
                                    "atom": int(atom), "payload": payload})
                    reps.setdefault(bucket, []).append(found)
                per_atom[atom] = found
            if log_every and (row + 1) % log_every == 0:
                C.log(f"ego audit {split} {row + 1}/{len(graphs)} molecules; "
                      f"classes {len(classes)} VF2 {n_vf2} "
                      f"{time.perf_counter() - t0:.1f}s")
    missing = np.flatnonzero(per_atom < 0)
    if missing.size:
        raise RuntimeError(f"{missing.size} atoms have no ego class")
    return {"class_of_atom": per_atom, "classes": classes,
            "n_vf2": n_vf2, "seconds": time.perf_counter() - t0}


# ---------------------------------------------------------------------------
# collision error
# ---------------------------------------------------------------------------


def group_statistics(z: np.ndarray, group: np.ndarray) -> dict[str, Any]:
    """E_X, per-channel R^2 and duplicate-group coverage for one split."""
    z = np.asarray(z, dtype=np.float64)
    group = np.asarray(group, dtype=np.int64)
    n, k = z.shape
    uniq, inverse, counts = np.unique(group, return_inverse=True, return_counts=True)
    sums = np.zeros((uniq.size, k), dtype=np.float64)
    for c in range(k):
        sums[:, c] = np.bincount(inverse, weights=z[:, c], minlength=uniq.size)
    means = sums / counts[:, None]
    resid = z - means[inverse]
    e_total = float(np.mean(np.sum(resid * resid, axis=1)))
    e_chan = np.mean(resid * resid, axis=0)
    grand = z.mean(axis=0)
    var_chan = np.mean((z - grand) ** 2, axis=0)
    var_total = float(np.mean(np.sum((z - grand) ** 2, axis=1)))
    r2_chan = 1.0 - e_chan / var_chan
    r2_total = 1.0 - e_total / var_total
    dup_atoms = counts[inverse] >= 2
    dup_mask = dup_atoms
    e_dup = float(np.mean(np.sum(resid[dup_mask] * resid[dup_mask], axis=1))) if np.any(dup_mask) else 0.0
    var_dup = float(np.mean(np.sum((z[dup_mask] - z[dup_mask].mean(axis=0)) ** 2,
                                   axis=1))) if np.any(dup_mask) else 0.0
    return {
        "n_atoms": int(n),
        "n_unique_x": int(uniq.size),
        "duplicate_group_atom_fraction": float(np.mean(dup_atoms)),
        "duplicate_group_count": int(np.sum(counts >= 2)),
        "group_size_quantiles": {str(q): float(np.quantile(counts, q))
                                 for q in (0.5, 0.9, 0.99, 1.0)},
        "group_size_max": int(counts.max()),
        "collision_error_E_X": e_total,
        "collision_error_per_channel": e_chan.tolist(),
        "response_variance_per_channel": var_chan.tolist(),
        "r2_ceiling_per_channel": r2_chan.tolist(),
        "r2_ceiling_total": float(r2_total),
        "duplicate_only_collision_error_E_X": e_dup,
        "duplicate_only_r2_ceiling": float(1.0 - e_dup / var_dup) if var_dup > 0 else None,
        "mean_group_std_per_channel": np.sqrt(e_chan).tolist(),
        "group_size_histogram": {str(int(s)): int(np.sum(counts == s))
                                 for s in np.unique(counts)[:20].tolist()},
    }


def transfer_statistics(z_train: np.ndarray, group_train: np.ndarray,
                        z_valid: np.ndarray, group_valid: np.ndarray) -> dict[str, Any]:
    """Valid atoms scored with the Train group mean (train-only X identity)."""
    z_train = np.asarray(z_train, dtype=np.float64)
    z_valid = np.asarray(z_valid, dtype=np.float64)
    uniq, inverse = np.unique(np.asarray(group_train), return_inverse=True)
    sums = np.zeros((uniq.size, z_train.shape[1]), dtype=np.float64)
    counts = np.zeros(uniq.size, dtype=np.float64)
    for c in range(z_train.shape[1]):
        sums[:, c] = np.bincount(inverse, weights=z_train[:, c], minlength=uniq.size)
    counts = np.bincount(inverse, minlength=uniq.size).astype(np.float64)
    means = sums / counts[:, None]
    table = {int(g): i for i, g in enumerate(uniq.tolist())}
    seen = np.asarray([int(g) in table for g in np.asarray(group_valid)], dtype=bool)
    pred = np.zeros_like(z_valid)
    for gi, g in enumerate(np.asarray(group_valid).tolist()):
        idx = table.get(int(g))
        pred[gi] = means[idx] if idx is not None else 0.0
    resid = z_valid - pred
    e_seen = float(np.mean(np.sum(resid[seen] ** 2, axis=1)))
    grand = z_valid.mean(axis=0)
    var = float(np.mean(np.sum((z_valid - grand) ** 2, axis=1)))
    return {
        "valid_atoms_with_x_in_train": int(seen.sum()),
        "valid_atom_fraction_with_x_in_train": float(seen.mean()),
        "E_X_train_group_mean_on_valid_seen": e_seen,
        "r2_train_group_mean_on_valid_seen": float(1.0 - e_seen / var),
        "E_X_train_group_mean_on_valid_all": float(np.mean(np.sum(resid ** 2, axis=1))),
        "r2_train_group_mean_on_valid_all": float(
            1.0 - float(np.mean(np.sum(resid ** 2, axis=1))) / var),
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def audit(teacher: Mapping[str, np.ndarray]) -> dict[str, Any]:
    t0 = time.perf_counter()
    srr, _ = C.load_srr_cache()
    data = C.raw_data()
    _, group_all = x_keys_all(srr)
    offs = C.global_offsets(srr)
    n_train = int(np.asarray(srr["train_atom_ptr"])[-1])
    n_valid = int(np.asarray(srr["valid_atom_ptr"])[-1])
    train_groups = group_all[:n_train]
    valid_groups = group_all[n_train:n_train + n_valid]
    z_train = np.asarray(teacher["train_z"], dtype=np.float64)
    z_valid = np.asarray(teacher["valid_z"], dtype=np.float64)
    if z_train.shape[0] != n_train or z_valid.shape[0] != n_valid:
        raise RuntimeError("teacher responses are not aligned with the role counts")

    out: dict[str, Any] = {
        "schema": "sso-x-audit-v1", "round": C.ROUND_ID, "test_accessed": False,
        "created_at": C.utcnow(), "git": C.git_state(),
        "role_count_dim": C.ROLE_COUNT_DIM,
        "train": group_statistics(z_train, train_groups),
        "valid": group_statistics(z_valid, valid_groups),
        "valid_x_seen_in_train": {
            "n_atoms": int(n_valid),
            "n_with_x_in_train": int(np.isin(valid_groups, np.unique(train_groups)).sum()),
        },
        "transfer": transfer_statistics(z_train, train_groups, z_valid, valid_groups),
    }
    out["valid_x_seen_in_train"]["fraction"] = float(
        out["valid_x_seen_in_train"]["n_with_x_in_train"] / n_valid)

    # exact ego classes (union of both splits)
    graphs = {"train": C.SG.all_graphs(data, "train"),
              "valid": C.SG.all_graphs(data, "valid")}
    ego = ego_classes(graphs, group_all, offs)
    class_of_atom = ego["class_of_atom"]
    classes = ego["classes"]
    train_ego = valid_ego = ego
    if np.any(np.asarray([c["x_group"] for c in classes]) < 0):
        raise RuntimeError("invalid ego class record")

    # per split: does X group contain more than one complete ego?
    ego_report: dict[str, Any] = {}
    for split, sl in (("train", slice(0, n_train)),
                      ("valid", slice(n_train, n_train + n_valid))):
        gid = group_all[sl]
        cid = class_of_atom[sl]
        uniq, inverse = np.unique(gid, return_inverse=True)
        n_class = np.bincount(inverse, weights=np.ones_like(cid), minlength=uniq.size)
        # distinct classes per group
        pairs = np.unique(np.stack([inverse, cid], axis=1), axis=0)
        per_group_classes = np.bincount(pairs[:, 0], minlength=uniq.size)
        multi = per_group_classes[inverse] >= 2
        ego_report[split] = {
            "n_x_groups": int(uniq.size),
            "n_x_groups_with_multiple_egos": int(np.sum(per_group_classes >= 2)),
            "atom_fraction_in_multi_ego_groups": float(np.mean(multi)),
            "n_distinct_rooted_egos": int(len(np.unique(cid))),
            "ego_class_count_quantiles": {str(q): float(np.quantile(per_group_classes, q))
                                          for q in (0.5, 0.9, 0.99, 1.0)},
            "max_ego_classes_per_x_group": int(per_group_classes.max()),
        }
    # Valid atoms whose X is in Train but whose complete ego never appears in Train
    tr_pairs = set(zip(group_all[:n_train].tolist(), class_of_atom[:n_train].tolist()))
    va_gid = group_all[n_train:n_train + n_valid]
    va_cid = class_of_atom[n_train:n_train + n_valid]
    seen_pair = np.asarray([(int(g), int(c)) in tr_pairs for g, c in zip(va_gid, va_cid)])
    train_gids = set(group_all[:n_train].tolist())
    x_seen = np.asarray([int(g) in train_gids for g in va_gid])
    ego_report["valid"]["fraction_x_and_ego_seen_in_train"] = float(seen_pair.mean())
    ego_report["valid"]["fraction_x_seen_ego_unseen_in_train"] = float(
        np.mean(x_seen & ~seen_pair))
    out["ego_isomorphism"] = {
        "splits": ego_report,
        "n_ego_classes_total": int(len(classes)),
        "n_vf2_comparisons": int(ego["n_vf2"]),
        "wl_signature_rounds": 3,
        "wl_used_as_filter_only": True,
        "seconds": float(ego["seconds"]),
    }

    # collision error conditional on the exact ego (supplementary diagnostic)
    within: dict[str, Any] = {}
    for split, sl in (("train", slice(0, n_train)),
                      ("valid", slice(n_train, n_train + n_valid))):
        z = z_train if split == "train" else z_valid
        keys = np.stack([group_all[sl], class_of_atom[sl]], axis=1)
        _, inv, cnt = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        sums = np.zeros((cnt.size, z.shape[1]), dtype=np.float64)
        for c in range(z.shape[1]):
            sums[:, c] = np.bincount(inv, weights=z[:, c], minlength=cnt.size)
        means = sums / cnt[:, None]
        resid = z - means[inv]
        e = float(np.mean(np.sum(resid * resid, axis=1)))
        var = float(np.mean(np.sum((z - z.mean(axis=0)) ** 2, axis=1)))
        within[split] = {"E_conditioned_on_exact_ego": e,
                         "r2_conditioned_on_exact_ego": float(1.0 - e / var),
                         "n_ego_classes": int(cnt.size)}
    out["ego_conditioned"] = within

    # a few explicit examples: same X, different complete egos
    gid = group_all
    examples: list[dict[str, Any]] = []
    by_group: dict[int, list[int]] = {}
    for atom in range(gid.size):
        by_group.setdefault(int(gid[atom]), []).append(atom)
    for g, atoms in sorted(by_group.items(), key=lambda kv: -len(kv[1])):
        cls = {int(class_of_atom[a]) for a in atoms}
        if len(cls) < 2:
            continue
        chosen: dict[int, int] = {}
        for atom in atoms:
            chosen.setdefault(int(class_of_atom[atom]), atom)
        reps = list(chosen.values())[:3]
        if len(reps) < 2:
            continue
        rows = []
        for atom in reps:
            cid = int(class_of_atom[atom])
            payload = classes[cid]["payload"]
            rows.append({
                "atom_global": int(atom),
                "split": "train" if atom < n_train else "valid",
                "atom_label": int(payload["labels"][payload["root_pos"]]),
                "ego_n_atoms": int(payload["n"]),
                "ego_node_labels": [int(x) for x in payload["labels"]],
                "ego_root_pos": int(payload["root_pos"]),
                "ego_edges": [[int(a), int(b), int(c)] for a, b, c
                              in zip(payload["edge_u"], payload["edge_v"],
                                     payload["edge_class"])],
            })
        examples.append({"x_group": int(g), "group_size": len(atoms),
                         "n_ego_classes": len(cls), "members": rows})
        if len(examples) >= 5:
            break
    out["same_x_different_ego_examples"] = examples

    payload = {
        "schema": np.asarray("sso-x-audit-v1"),
        "group_id": group_all.astype(np.int32),
        "ego_class": class_of_atom.astype(np.int32),
        "n_vf2": np.asarray(int(ego["n_vf2"])),
    }
    path = C.DATA / "x_ego_audit_v1.npz"
    C.atomic_write_npz(path, payload)
    out["cache"] = {"path": C.relative(path),
                    "sha256": C.sha256_file(path),
                    "group_id_sha256": C.sha256_array(payload["group_id"]),
                    "ego_class_sha256": C.sha256_array(payload["ego_class"])}
    out["seconds"] = time.perf_counter() - t0
    C.write_json(C.ANALYSIS / "x_audit.json", out)
    C.log(f"X audit: train R2 ceiling {out['train']['r2_ceiling_total']:.4f}, "
          f"valid {out['valid']['r2_ceiling_total']:.4f}, "
          f"multi-ego groups train {ego_report['train']['n_x_groups_with_multiple_egos']}, "
          f"valid {ego_report['valid']['n_x_groups_with_multiple_egos']}")
    return out


def load_audit() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    path = C.DATA / "x_ego_audit_v1.npz"
    meta = C.read_json(C.ANALYSIS / "x_audit.json")
    if C.sha256_file(path) != meta["cache"]["sha256"]:
        raise RuntimeError("X/ego audit cache hash mismatch")
    with np.load(path, allow_pickle=False) as handle:
        cache = {key: np.asarray(handle[key]) for key in handle.files}
    return cache, meta

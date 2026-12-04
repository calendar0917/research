"""A4 four-dimensional local-response analysis (descriptive, no training).

Uses the previous round's A4 final checkpoint (not any checkpoint of this
round) and the shared cached root states::

    z_v = W_A4 h_v  in R^4

Outputs under ``analysis/activation/``:

* channel statistics, correlation, covariance eigenvalues, activation singular
  values / numerical rank, W singular values;
* for every channel the 10 highest and 10 lowest distinct root structures,
  drawn as real induced radius-2 subgraphs (root marked, real atom/bond types,
  ring-closure edges, aromaticity/charge labels) plus molecule id, atom id and
  a reproducible rooted structural key;
* attribute associations using only attributes directly readable from the
  existing input (element/aromatic class, degree, formal charge, hydrogens,
  ring membership/size, terminal/fused flags);
* response consistency within rooted structural classes, separating complete
  local-input equivalence (exact root-preserving labelled isomorphism over all
  60 node features and 13 bond features) from atom-type/bond-type/topology
  equivalence only.

This is exploratory description: no channel is named, no physical meaning is
assigned, extreme instances are not proof of faithful explanation, and
attribute associations are not the model's prediction mechanism.
"""

from __future__ import annotations

import time
import zlib
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np

import ldr_common as C

# the repository's exact labelled-graph isomorphism (read-only reuse)
EDIT_CODE = C.TRACK / "lcrc_local_edit_error_diagnosis_v1" / "code"
if str(EDIT_CODE) not in C.sys.path:
    C.sys.path.insert(0, str(EDIT_CODE))

OUT = C.ANALYSIS / "activation"

# frozen categorical vocabularies, read from the inherited feature-spec
# descriptions (``crc_data.Bundle.spec``), not invented here.
FORMAL_CHARGES = ("-2", "-1", "0", "+1", "+2", "UNK")
HYDROGENS = ("0", "1", "2", "3", "4", "UNK")
DEGREES = ("0", "1", "2", "3", "4", ">=5")
MIN_RING = ("acyclic", "3", "4", "5", "6", "7", ">=8")
BOND_NAMES = ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC", "UNK")
BOND_LETTER = {"SINGLE": "S", "DOUBLE": "D", "TRIPLE": "T", "AROMATIC": "A", "UNK": "?"}
ELEMENT_COLORS = {
    "C": "#4d4d4d", "N": "#3050f8", "O": "#ff0d0d", "S": "#b8a000", "P": "#ff8000",
    "F": "#5fd000", "Cl": "#1fd01f", "Br": "#a62929", "I": "#940094", "B": "#ffb5b5",
    "Si": "#f0c8a0", "UNK": "#aaaaaa",
}


# ---------------------------------------------------------------------------
# feature layout helpers
# ---------------------------------------------------------------------------


def _field_layout(spec) -> tuple[list[tuple[str, int]], list[tuple[str, int]]]:
    """Combined 60-dim node layout (51 atom features + 9 scalars) and 13-dim bond layout."""
    node = [(f.name, int(f.dim)) for f in spec.atom_feature_fields]
    node += [(f"scalar_{f.name}", int(f.dim)) for f in spec.atom_scalar_fields]
    bond = [(f.name, int(f.dim)) for f in spec.bond_feature_fields]
    return node, bond


def _atom_slices(spec) -> dict[str, slice]:
    """Offsets inside the 51-dim ``atom_feat`` matrix only."""
    return _slices([(f.name, int(f.dim)) for f in spec.atom_feature_fields])


def _slices(fields: Sequence[tuple[str, int]]) -> dict[str, slice]:
    out: dict[str, slice] = {}
    start = 0
    for name, dim in fields:
        out[name] = slice(start, start + int(dim))
        start += int(dim)
    return out


def _onehot_index(block: np.ndarray) -> np.ndarray:
    return np.argmax(block, axis=1).astype(np.int64) if block.ndim > 1 else block.astype(np.int64)


# ---------------------------------------------------------------------------
# root-state cache, A4 projection and sanity check
# ---------------------------------------------------------------------------


def load_a4_projection() -> tuple[np.ndarray, dict[str, Any]]:
    import torch

    ckpt = torch.load(str(C.A4_CHECKPOINT), map_location="cpu", weights_only=False)
    w = ckpt["model_state"]["bottleneck.weight"].detach().cpu().numpy().astype(np.float64)
    if w.shape != (C.K, C.HIDDEN):
        raise RuntimeError(f"A4 projection shape {w.shape} != {(C.K, C.HIDDEN)}")
    meta = {"checkpoint": str(C.A4_CHECKPOINT.relative_to(C.REPO)),
            "epoch": int(ckpt.get("epoch", -1)), "unit": str(ckpt.get("arm", "A4")),
            "checkpoint_sha256": C.sha256_file(C.A4_CHECKPOINT)}
    return w, meta


def project(h: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.asarray(h, dtype=np.float64) @ w.T


def verify_projection(cache, b, w: np.ndarray, device: str = "cpu") -> dict[str, Any]:
    """The numpy z must equal the A4 checkpoint's own bottleneck on a batch."""
    import torch

    model = C.GM_OLD.build_arm("A4", b)
    ckpt = torch.load(str(C.A4_CHECKPOINT), map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    sd = cache.splits["train"]
    rows = np.arange(min(256, sd.n_graphs), dtype=np.int64)
    batch = cache.batch("train", rows, device)
    with torch.no_grad():
        z_torch = model.bottleneck(batch["h"]).cpu().numpy().astype(np.float64)
    atom_idx, _ = sd.batch_indices(rows)
    z_numpy = project(cache.root("train")[atom_idx], w)
    diff = float(np.max(np.abs(z_torch - z_numpy)))
    return {"n_atoms": int(atom_idx.size), "max_abs_diff_vs_a4_bottleneck": diff,
            "absolute_tolerance": 1e-4, "passes": bool(diff <= 1e-4)}


# ---------------------------------------------------------------------------
# 9.1 channel statistics
# ---------------------------------------------------------------------------


def channel_statistics(z: np.ndarray, w: np.ndarray) -> dict[str, Any]:
    z = np.asarray(z, dtype=np.float64)
    channels = {}
    for c in range(C.K):
        x = z[:, c]
        channels[f"channel_{c + 1}"] = {
            "n": int(x.size), "mean": float(x.mean()), "std": float(x.std(ddof=0)),
            "median": float(np.median(x)),
            "q01": float(np.percentile(x, 1.0)), "q05": float(np.percentile(x, 5.0)),
            "q95": float(np.percentile(x, 95.0)), "q99": float(np.percentile(x, 99.0)),
            "min": float(x.min()), "max": float(x.max()),
        }
    corr = np.corrcoef(z, rowvar=False)
    cov = np.cov(z, rowvar=False, bias=True)
    eig = np.linalg.eigvalsh(cov)[::-1]
    singular = np.linalg.svd(z, compute_uv=False)
    w_singular = np.linalg.svd(w, compute_uv=False)
    ranks = {f"relative_tolerance_{rel:g}": int(np.sum(singular > singular.max() * rel))
             for rel in (0.0, 1e-8, 1e-6, 1e-3, 1e-1)} if singular.size else {}
    return {
        "split": "train",
        "channels": channels,
        "pearson_correlation": corr.tolist(),
        "covariance": cov.tolist(),
        "covariance_eigenvalues": eig.tolist(),
        "covariance_eigenvalue_fraction": (eig / eig.sum()).tolist() if eig.sum() > 0 else [],
        "activation_singular_values": singular.tolist(),
        "activation_matrix_rank_numpy_eps": int(np.linalg.matrix_rank(z)),
        "activation_rank_by_relative_tolerance": ranks,
        "projection_singular_values": w_singular.tolist(),
        "projection_rank_by_relative_tolerance": {
            f"relative_tolerance_{rel:g}": int(np.sum(w_singular > w_singular.max() * rel))
            for rel in (0.0, 1e-8, 1e-6, 1e-3, 1e-1)},
        "projection_condition_number": float(w_singular.max() / w_singular.min()),
        "note": "W is 4x128, so its algebraic rank is 4; the numerical rank of the "
                "actual activation matrix is a separate data-dependent quantity",
    }


# ---------------------------------------------------------------------------
# 9.3 explicit attribute association
# ---------------------------------------------------------------------------


def _group_stats(values: np.ndarray, groups: np.ndarray, names: Sequence[str],
                 min_n: int = 1) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for idx, name in enumerate(names):
        sel = groups == idx
        n = int(sel.sum())
        if n < min_n:
            continue
        block = values[sel]
        entry: dict[str, Any] = {"n": n}
        for c in range(values.shape[1]):
            x = block[:, c]
            entry[f"channel_{c + 1}"] = {
                "mean": float(x.mean()), "std": float(x.std(ddof=0)),
                "q05": float(np.percentile(x, 5.0)), "q50": float(np.median(x)),
                "q95": float(np.percentile(x, 95.0)),
            }
        out[str(name)] = entry
    eta2 = {}
    for c in range(values.shape[1]):
        ss_t = float(np.sum((values[:, c] - values[:, c].mean()) ** 2))
        ss_w = 0.0
        for idx in range(len(names)):
            sel = groups == idx
            if int(sel.sum()) < min_n:
                continue
            x = values[sel, c]
            ss_w += float(np.sum((x - x.mean()) ** 2))
        eta2[f"channel_{c + 1}"] = float(1.0 - ss_w / ss_t) if ss_t > 0 else 0.0
    return {"n_total": int(values.shape[0]), "categories": out, "eta_squared": eta2}


def attribute_association(b, z: np.ndarray, split: str = "train") -> dict[str, Any]:
    cache = b.caches[split]
    spec = b.spec
    slices = _atom_slices(spec)
    feat = np.asarray(cache["atom_feat"], dtype=np.float32)
    atom_type = np.asarray(cache["atom_type"], dtype=np.int64)
    type_names = [str(x) for x in spec.atom_type_names]
    elements = [name.replace("_aromatic", "") for name in type_names]
    element_names = sorted(set(elements))
    element_ids = np.asarray([element_names.index(e) for e in elements], dtype=np.int64)[atom_type]
    aromatic = np.asarray([1 if name.endswith("_aromatic") else 0 for name in type_names],
                          dtype=np.int64)[atom_type]
    attrs: dict[str, Any] = {}

    def categorical(name: str, groups: np.ndarray, names: Sequence[str]) -> None:
        attrs[name] = {"kind": "categorical", **_group_stats(z, groups, names),
                       "category_counts": {str(n): int((groups == i).sum())
                                           for i, n in enumerate(names)}}

    categorical("atom_type", atom_type, type_names)
    categorical("element", element_ids, element_names)
    categorical("aromatic_atom", aromatic, ("no", "yes"))
    categorical("formal_charge", _onehot_index(feat[:, slices["formal_charge"]]), FORMAL_CHARGES)
    categorical("n_hydrogens", _onehot_index(feat[:, slices["n_hydrogens"]]), HYDROGENS)
    categorical("degree", _onehot_index(feat[:, slices["degree"]]), DEGREES)
    categorical("in_ring", (feat[:, slices["in_ring"]][:, 0] > 0.5).astype(np.int64), ("no", "yes"))
    categorical("min_ring_size", _onehot_index(feat[:, slices["min_ring_size"]]), MIN_RING)
    categorical("is_terminal", (feat[:, slices["is_terminal"]][:, 0] > 0.5).astype(np.int64),
                ("no", "yes"))
    categorical("is_fused_or_spiro",
                (feat[:, slices["is_fused_or_spiro"]][:, 0] > 0.5).astype(np.int64), ("no", "yes"))
    ring_fraction = feat[:, slices["ring_bond_fraction"]][:, 0].astype(np.float64)
    attrs["ring_bond_fraction"] = {
        "kind": "continuous", "n_total": int(z.shape[0]),
        "pearson_r": {f"channel_{c + 1}": float(np.corrcoef(ring_fraction, z[:, c])[0, 1])
                      if z[:, c].std() > 0 else 0.0 for c in range(C.K)},
        "q05": float(np.percentile(ring_fraction, 5.0)),
        "median": float(np.median(ring_fraction)),
        "q95": float(np.percentile(ring_fraction, 95.0)),
    }
    return {
        "split": split, "n_atoms": int(z.shape[0]), "attributes": attrs,
        "unavailable_attributes": [
            "hybridization is not present in the frozen input feature spec",
            "no new chemical rule, label-driven channel naming or invented property is used",
        ],
    }


# ---------------------------------------------------------------------------
# rooted structure identity (WL candidate key + exact labelled isomorphism)
# ---------------------------------------------------------------------------


def _crc64(payload: bytes) -> int:
    return int(zlib.crc32(b"a" + payload)) | (int(zlib.crc32(b"b" + payload)) << 32)


def _wl_rooted_key(labels: Sequence[Any],
                   adjacency: Sequence[Sequence[tuple[int, int]]],
                   root: int, rounds: int = 4) -> int:
    """Root-preserving WL candidate key over arbitrary hashable labels.

    Only a candidate: structural identity in the analysis is confirmed with the
    repository's exact labelled-graph isomorphism (``LGraph``).
    """
    n = len(labels)
    sig = [_crc64(("R" if i == root else "N").encode() + str(labels[i]).encode()) for i in range(n)]
    for _ in range(int(rounds)):
        new = []
        for v in range(n):
            pairs = sorted((lab, sig[w]) for lab, w in adjacency[v])
            parts = [str(sig[v])] + [f"{lab}:{value}" for lab, value in pairs]
            new.append(_crc64("|".join(parts).encode()))
        if len(set(new)) == len(set(sig)):
            sig = new
            break
        sig = new
    return _crc64(";".join(str(x) for x in sorted(sig)).encode())


def _wl_feature_key(node_bytes: Sequence[bytes],
                    edges: Sequence[tuple[int, int, bytes, int]],
                    root: int, rounds: int = 3) -> int:
    """WL candidate key over full node/edge feature bytes (root flagged)."""
    n = len(node_bytes)
    adjacency: list[list[tuple[int, int]]] = [[] for _ in range(n)]
    for u, v, payload, label in edges:
        adjacency[u].append((label, v))
        adjacency[v].append((label, u))
    sig = [_crc64(b"R" + node_bytes[v] if v == root else b"N" + node_bytes[v]) for v in range(n)]
    for _ in range(int(rounds)):
        new = []
        for v in range(n):
            pairs = sorted((lab, sig[w]) for lab, w in adjacency[v])
            parts = [str(sig[v])] + [f"{lab}:{value}" for lab, value in pairs]
            new.append(_crc64("|".join(parts).encode()))
        if len(set(new)) == len(set(sig)):
            sig = new
            break
        sig = new
    return _crc64(";".join(str(x) for x in sorted(sig)).encode())


def _ego_of_atom(me, atom: int) -> dict[str, Any]:
    start, end = int(me.ego_node_ptr[atom]), int(me.ego_node_ptr[atom + 1])
    nodes = np.asarray(me.node_local[start:end], dtype=np.int64)
    root = int(me.root_pos[atom])
    e0, e1 = int(me.ego_edge_ptr[atom]), int(me.ego_edge_ptr[atom + 1])
    src = np.asarray(me.edge_pos_src[e0:e1], dtype=np.int64)
    dst = np.asarray(me.edge_pos_dst[e0:e1], dtype=np.int64)
    bond = np.asarray(me.edge_bond_local[e0:e1], dtype=np.int64)
    bonds: dict[tuple[int, int], int] = {}
    for s, d, bl in zip(src.tolist(), dst.tolist(), bond.tolist()):
        key = (min(s, d), max(s, d))
        bonds[key] = int(bl)
    return {"nodes": nodes, "root": root,
            "edges": [(u, v, bl) for (u, v), bl in sorted(bonds.items())]}


def build_ego_keys(b, split: str = "train") -> dict[str, Any]:
    """Rooted topology candidate key of every real atom (seb_ego radius-2 ego)."""
    import seb_ego

    t0 = time.perf_counter()
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    atom_type = np.asarray(cache["atom_type"], dtype=np.int64)
    bond_type = np.asarray(cache["bond_type"], dtype=np.int64)
    spec = b.spec
    slices = _atom_slices(spec)
    feat = np.asarray(cache["atom_feat"], dtype=np.float32)
    charge = _onehot_index(feat[:, slices["formal_charge"]])
    hydrogen = _onehot_index(feat[:, slices["n_hydrogens"]])
    type_names = [str(x) for x in spec.atom_type_names]
    elements = [n.replace("_aromatic", "") for n in type_names]
    aromatic_by_type = np.asarray([1 if n.endswith("_aromatic") else 0 for n in type_names],
                                  dtype=np.int64)
    n_mol = int(np.asarray(cache["n_molecules"]))
    keys = np.zeros(int(feat.shape[0]), dtype=np.uint64)
    ego_meta: list[Any] = [None] * n_mol
    for g in range(n_mol):
        a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
        b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
        idx = bond_index[b0:b1]
        me = seb_ego.build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, seb_ego.C.EGO_RADIUS)
        ego_meta[g] = me
        for atom in range(a1 - a0):
            ego = _ego_of_atom(me, atom)
            labels = []
            for local in ego["nodes"].tolist():
                gid = a0 + int(local)
                t_id = int(atom_type[gid])
                labels.append((elements[t_id], int(charge[gid]), int(hydrogen[gid]),
                               int(aromatic_by_type[t_id])))
            adjacency: list[list[tuple[int, int]]] = [[] for _ in labels]
            for u, v, bl in ego["edges"]:
                lab = int(bond_type[b0 + bl])
                adjacency[u].append((lab, v))
                adjacency[v].append((lab, u))
            keys[a0 + atom] = np.uint64(_wl_rooted_key(labels, adjacency, int(ego["root"])))
    return {"keys": keys, "ego": ego_meta, "seconds": time.perf_counter() - t0,
            "n_atoms": int(keys.size), "n_molecules": n_mol}


# ---------------------------------------------------------------------------
# exact labelled isomorphism (reuse the repository's LGraph)
# ---------------------------------------------------------------------------


def _lgraph(ego: Mapping[str, Any], node_fields: Sequence[Mapping[str, Any]],
            edge_labels: Sequence[int]):
    from edit_graph import LGraph

    labels = [(str(n["element"]), bool(n["aromatic"]), int(n["charge_index"]),
               int(n["hydrogen_index"]), bool(n["is_root"])) for n in node_fields]
    edges = [(int(u), int(v), int(lab)) for (u, v, _), lab in zip(ego["edges"], edge_labels)]
    return LGraph(labels, edges)


def _full_equivalent(graph_a, feats_a, graph_b, feats_b, cap: int = 8192) -> dict[str, Any]:
    maps, truncated = graph_a.find_isomorphisms(graph_b, cap=cap)
    node_a, bond_a = feats_a["node"], feats_a["bond"]
    node_b, bond_b = feats_b["node"], feats_b["bond"]
    for mapping in maps:
        if not all(np.array_equal(node_a[i], node_b[mapping[i]]) for i in range(len(node_a))):
            continue
        ok = True
        for (u, v, _) in graph_a.edges:
            key_b = tuple(sorted((mapping[u], mapping[v])))
            if not np.array_equal(bond_a[(u, v)], bond_b[key_b]):
                ok = False
                break
        if ok:
            return {"equivalent": True, "n_isomorphisms": len(maps), "truncated": truncated}
    return {"equivalent": False, "n_isomorphisms": len(maps), "truncated": truncated}


def _differing_fields(graph_a, feats_a, graph_b, feats_b,
                      node_fields, bond_fields) -> dict[str, Any]:
    maps, truncated = graph_a.find_isomorphisms(graph_b, cap=8192)
    if not maps:
        return {"status": "not_isomorphic", "truncated": truncated}
    mapping = maps[0]
    node_a, node_b = feats_a["node"], feats_b["node"]
    differing_nodes: list[str] = []
    start = 0
    for name, dim in node_fields:
        if any(not np.array_equal(node_a[i][start:start + dim], node_b[mapping[i]][start:start + dim])
               for i in range(len(node_a))):
            differing_nodes.append(name)
        start += dim
    bond_a, bond_b = feats_a["bond"], feats_b["bond"]
    differing_bonds: list[str] = []
    start = 0
    for name, dim in bond_fields:
        hit = False
        for (u, v, _) in graph_a.edges:
            key_b = tuple(sorted((mapping[u], mapping[v])))
            if not np.array_equal(bond_a[(u, v)][start:start + dim], bond_b[key_b][start:start + dim]):
                hit = True
                break
        if hit:
            differing_bonds.append(name)
        start += dim
    return {"status": "topology_isomorphic", "differing_node_fields": differing_nodes,
            "differing_bond_fields": differing_bonds, "truncated": truncated}


# ---------------------------------------------------------------------------
# 9.2 extreme root structures
# ---------------------------------------------------------------------------


def select_extremes(keys: np.ndarray, z: np.ndarray, per_side: int = 10) -> dict[int, dict[str, list[int]]]:
    selected: dict[int, dict[str, list[int]]] = {}
    for c in range(C.K):
        order = np.argsort(z[:, c], kind="stable")
        out = {}
        for side, indices in (("high", order[::-1]), ("low", order)):
            picked: list[int] = []
            seen: set[int] = set()
            for idx in indices.tolist():
                key = int(keys[idx])
                if key in seen:
                    continue
                seen.add(key)
                picked.append(int(idx))
                if len(picked) >= per_side:
                    break
            out[side] = picked
        selected[c] = out
    return selected


def _ego_payload(b, split: str, ego_cache, atom: int) -> dict[str, Any]:
    """Real induced radius-2 ego of one atom with display attributes."""
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    graph = int(np.searchsorted(atom_ptr, atom, side="right") - 1)
    a0 = int(atom_ptr[graph])
    me = ego_cache[graph]
    ego = _ego_of_atom(me, atom - a0)
    nodes = ego["nodes"] + a0
    spec = b.spec
    node_fields, bond_fields = _field_layout(spec)
    slices = _atom_slices(spec)
    feat = np.asarray(cache["atom_feat"], dtype=np.float32)
    scalar = np.asarray(cache["atom_scalar"], dtype=np.float32)
    bond_feat = np.asarray(cache["bond_feat"], dtype=np.float32)
    bond_type = np.asarray(cache["bond_type"], dtype=np.int64)
    atom_type = np.asarray(cache["atom_type"], dtype=np.int64)
    names = [str(x) for x in spec.atom_type_names]
    elements = [n.replace("_aromatic", "") for n in names]
    aromatic_by_type = [1 if n.endswith("_aromatic") else 0 for n in names]
    b0 = int(cache["bond_ptr"][graph])
    node_full = np.concatenate([feat[nodes], scalar[nodes]], axis=1).astype(np.float32)
    display_nodes = []
    for pos, gid in enumerate(nodes.tolist()):
        t_id = int(atom_type[gid])
        display_nodes.append({
            "pos": pos, "atom_id": int(gid - a0), "type": names[t_id],
            "element": elements[t_id], "aromatic": bool(aromatic_by_type[t_id]),
            "charge_index": int(np.argmax(feat[gid, slices["formal_charge"]])),
            "hydrogen_index": int(np.argmax(feat[gid, slices["n_hydrogens"]])),
            "formal_charge": FORMAL_CHARGES[int(np.argmax(feat[gid, slices["formal_charge"]]))],
            "n_hydrogens": HYDROGENS[int(np.argmax(feat[gid, slices["n_hydrogens"]]))],
            "degree": DEGREES[int(np.argmax(feat[gid, slices["degree"]]))],
            "min_ring_size": MIN_RING[int(np.argmax(feat[gid, slices["min_ring_size"]]))],
            "in_ring": bool(feat[gid, slices["in_ring"]][0] > 0.5),
            "is_root": pos == int(ego["root"]),
        })
    display_edges = []
    for (u, v, bl) in ego["edges"]:
        btype = int(bond_type[b0 + bl])
        bf = bond_feat[b0 + bl]
        display_edges.append({"u": int(u), "v": int(v),
                              "bond": BOND_NAMES[btype] if btype < len(BOND_NAMES) else "UNK",
                              "is_ring": bool(bf[5] > 0.5)})
    rooted_signature = ";".join(
        f"{'*' if n['is_root'] else ''}{n['element']}{'a' if n['aromatic'] else ''}"
        f"q{n['formal_charge']}h{n['n_hydrogens']}" for n in display_nodes)
    bond_map = {(u, v): np.ascontiguousarray(bond_feat[b0 + bl]) for (u, v, bl) in ego["edges"]}
    return {
        "row_id": int(b.row_ids[split][graph]),
        "molecule_row": int(graph), "atom_id": int(atom - a0),
        "smiles": str(cache["smiles"][graph]), "n_ego_atoms": int(len(nodes)),
        "nodes": display_nodes, "edges": display_edges,
        "rooted_signature": rooted_signature,
        "node_feats": node_full, "bond_feats": bond_map,
        "node_fields": node_fields, "bond_fields": bond_fields,
        "graph": graph, "a0": a0,
    }


def draw_structure(ax, payload: Mapping[str, Any], z: np.ndarray, title: str) -> None:
    import networkx as nx

    nodes = payload["nodes"]
    G = nx.Graph()
    for node in nodes:
        G.add_node(int(node["pos"]))
    for edge in payload["edges"]:
        G.add_edge(int(edge["u"]), int(edge["v"]), bond=edge["bond"], ring=edge["is_ring"])
    seed = int(zlib.crc32(f"{payload['row_id']}:{payload['atom_id']}".encode()))
    pos = nx.spring_layout(G, seed=seed, k=1.6 / max(len(nodes), 2) ** 0.5, iterations=160)
    colors = [ELEMENT_COLORS.get(n["element"], "#cccccc") for n in nodes]
    sizes = [560 if n["is_root"] else 320 for n in nodes]
    linewidths = [3.0 if n["is_root"] else (1.6 if n["aromatic"] else 0.6) for n in nodes]
    edgecolors = ["#d62728" if n["is_root"] else ("#ff7f0e" if n["aromatic"] else "black")
                  for n in nodes]
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=[2.6 if G[u][v]["bond"] == "DOUBLE" else 1.3 for u, v in G.edges()],
        style=[":" if G[u][v]["bond"] == "AROMATIC" else
               (0, (4, 2)) if G[u][v]["bond"] == "TRIPLE" else "-" for u, v in G.edges()],
        edge_color="#666666")
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colors, node_size=sizes,
                           linewidths=linewidths, edgecolors=edgecolors)
    labels = {}
    for n in nodes:
        txt = n["element"]
        if n["formal_charge"] not in ("0", "UNK"):
            txt += ("+" if n["formal_charge"].startswith("+") else "-") * abs(int(n["formal_charge"]))
        labels[int(n["pos"])] = txt
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=7,
                            font_color="white", font_weight="bold")
    for u, v in G.edges():
        x = (pos[u][0] + pos[v][0]) / 2.0
        y = (pos[u][1] + pos[v][1]) / 2.0
        ax.text(x, y, BOND_LETTER.get(G[u][v]["bond"], "?"), fontsize=5, color="#333333",
                ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.7))
    ax.set_title(title, fontsize=6.2)
    ax.axis("off")


def _graph_from_payload(payload: Mapping[str, Any]):
    from edit_graph import LGraph

    labels = [(n["element"], bool(n["aromatic"]), int(n["charge_index"]),
               int(n["hydrogen_index"]), bool(n["is_root"])) for n in payload["nodes"]]
    edges = [(int(e["u"]), int(e["v"]), BOND_NAMES.index(e["bond"])) for e in payload["edges"]]
    return LGraph(labels, edges)


def plot_extremes(b, split: str, selected: Mapping[int, Mapping[str, Sequence[int]]],
                  keys: np.ndarray, z: np.ndarray, ego_cache) -> dict[str, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    figures: dict[str, str] = {}
    distinctness: dict[str, Any] = {}
    for c in range(C.K):
        for side in ("high", "low"):
            graphs = []
            fig, axes = plt.subplots(2, 5, figsize=(15.0, 6.2))
            axes = axes.ravel()
            for slot, atom in enumerate(selected[c][side]):
                payload = _ego_payload(b, split, ego_cache, int(atom))
                title = (f"ch{c + 1} {side} #{slot + 1}  z=({z[atom, 0]:.3f},{z[atom, 1]:.3f},"
                         f"{z[atom, 2]:.3f},{z[atom, 3]:.3f})\n"
                         f"row {payload['row_id']} atom {payload['atom_id']} | "
                         f"{payload['smiles'][:44]}")
                draw_structure(axes[slot], payload, z, title)
                graphs.append(_graph_from_payload(payload))
                records.append({
                    "channel": c + 1, "direction": side, "rank": slot + 1,
                    "row_id": payload["row_id"], "atom_id": payload["atom_id"],
                    "molecule_row": payload["molecule_row"], "smiles": payload["smiles"],
                    "n_ego_atoms": payload["n_ego_atoms"],
                    "root_type": next(n["type"] for n in payload["nodes"] if n["is_root"]),
                    "structure_wl_key": f"{int(keys[atom]):016x}",
                    "rooted_signature": payload["rooted_signature"],
                    "z": [float(z[atom, k]) for k in range(C.K)],
                })
            pairs = 0
            isomorphic_pairs = []
            for i in range(len(graphs)):
                for j in range(i + 1, len(graphs)):
                    pairs += 1
                    if graphs[i].is_isomorphic(graphs[j]):
                        isomorphic_pairs.append([i + 1, j + 1])
            distinctness[f"channel_{c + 1}_{side}"] = {
                "n_instances": len(graphs), "n_pairs": pairs,
                "all_pairwise_distinct": not isomorphic_pairs,
                "isomorphic_pair_ranks": isomorphic_pairs,
                "method": "exact LGraph labelled isomorphism (element/aromatic/charge/H + bond type)",
            }
            for ax in axes[len(selected[c][side]):]:
                ax.axis("off")
            fig.suptitle(f"A4 local response — channel {c + 1} {side} activations "
                         f"(real induced radius-2 subgraphs; red ring = root)", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            path = OUT / f"channel_{c + 1}_{side}.png"
            fig.savefig(path, dpi=160)
            plt.close(fig)
            figures[f"channel_{c + 1}_{side}"] = str(path.relative_to(C.REPO))
    return {"records": records, "figures": figures, "distinctness": distinctness}


# ---------------------------------------------------------------------------
# 9.4 response consistency of identical structures
# ---------------------------------------------------------------------------


def structure_consistency(b, split: str, keys: np.ndarray, z: np.ndarray, ego_cache,
                          top_classes: int = 5, max_members_per_check: int = 24) -> dict[str, Any]:
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    spec = b.spec
    node_fields, bond_fields = _field_layout(spec)
    slices = _atom_slices(spec)
    feat = np.asarray(cache["atom_feat"], dtype=np.float32)
    scalar = np.asarray(cache["atom_scalar"], dtype=np.float32)
    bond_feat = np.asarray(cache["bond_feat"], dtype=np.float32)
    atom_type = np.asarray(cache["atom_type"], dtype=np.int64)
    bond_type = np.asarray(cache["bond_type"], dtype=np.int64)
    names = [str(x) for x in spec.atom_type_names]
    elements = [n.replace("_aromatic", "") for n in names]
    aromatic_by_type = np.asarray([1 if n.endswith("_aromatic") else 0 for n in names],
                                  dtype=np.int64)
    charge = _onehot_index(feat[:, slices["formal_charge"]])
    hydrogen = _onehot_index(feat[:, slices["n_hydrogens"]])
    node_full = np.concatenate([feat, scalar], axis=1)
    atom_graph = np.repeat(np.arange(atom_ptr.size - 1), (atom_ptr[1:] - atom_ptr[:-1]))
    atom_local = np.arange(feat.shape[0]) - atom_ptr[atom_graph]
    counts = Counter(int(k) for k in keys)
    classes = [k for k, _ in counts.most_common(top_classes)]

    def payload_for(atom: int) -> tuple[Any, Any, dict[str, Any]]:
        g = int(atom_graph[atom])
        a0, b0 = int(atom_ptr[g]), int(bond_ptr[g])
        ego = _ego_of_atom(ego_cache[g], int(atom_local[atom]))
        nodes = ego["nodes"] + a0
        labels = []
        for gid in nodes.tolist():
            t_id = int(atom_type[gid])
            labels.append({"element": elements[t_id], "aromatic": int(aromatic_by_type[t_id]),
                           "charge_index": int(charge[gid]), "hydrogen_index": int(hydrogen[gid]),
                           "is_root": False})
        for pos in range(len(labels)):
            labels[pos]["is_root"] = pos == int(ego["root"])
        edge_labels = [int(bond_type[b0 + bl]) for (_, _, bl) in ego["edges"]]
        graph = _lgraph(ego, labels, edge_labels)
        node_feats = np.concatenate([feat[nodes], scalar[nodes]], axis=1)
        bond_map = {(u, v): np.ascontiguousarray(bond_feat[b0 + bl]) for (u, v, bl) in ego["edges"]}
        return ego, graph, {"node": node_feats, "bond": bond_map}

    at = time.perf_counter()
    member_atoms = np.flatnonzero(np.isin(keys, [np.uint64(k) for k in classes]))
    full_keys = np.zeros(keys.size, dtype=np.uint64)
    for atom in member_atoms.tolist():
        g = int(atom_graph[atom])
        a0, b0 = int(atom_ptr[g]), int(bond_ptr[g])
        ego = _ego_of_atom(ego_cache[g], int(atom_local[atom]))
        nodes = ego["nodes"] + a0
        node_bytes = [np.ascontiguousarray(node_full[gid]).tobytes() for gid in nodes.tolist()]
        edges = [(int(u), int(v), np.ascontiguousarray(bond_feat[b0 + bl]).tobytes(),
                  int(bond_type[b0 + bl])) for (u, v, bl) in ego["edges"]]
        full_keys[atom] = np.uint64(_wl_feature_key(node_bytes, edges, int(ego["root"])))
    full_key_seconds = time.perf_counter() - at

    report: dict[str, Any] = {
        "split": split, "n_atoms": int(keys.size),
        "n_topology_classes": int(len(counts)),
        "largest_topology_classes": [{"wl_key": f"{k:016x}", "n_atoms": int(counts[k])}
                                     for k in classes],
        "class_analyses": [], "full_input_key_seconds": full_key_seconds,
        "method": "root-preserving WL candidate key + exact LGraph labelled isomorphism; "
                  "full-input identity uses all 60 node and 13 bond input features",
    }
    for cls in classes:
        members = np.flatnonzero(keys == np.uint64(cls))
        groups: dict[int, list[int]] = defaultdict(list)
        for atom in members.tolist():
            groups[int(full_keys[atom])].append(atom)
        ordered = sorted(groups.items(), key=lambda kv: -len(kv[1]))
        entry: dict[str, Any] = {
            "topology_wl_key": f"{int(cls):016x}",
            "n_atoms_with_candidate_key": int(members.size),
            "n_full_input_groups": int(len(groups)),
            "largest_full_input_groups": [{"full_key": f"{k:016x}", "n_atoms": int(len(v))}
                                          for k, v in ordered[:5]],
        }
        (_, atoms_a) = ordered[0]
        _, graph_a, feats_a = payload_for(atoms_a[0])
        checks_a = []
        for atom in atoms_a[:max_members_per_check]:
            _, graph_m, feats_m = payload_for(atom)
            res = _full_equivalent(graph_a, feats_a, graph_m, feats_m)
            checks_a.append({"equivalent": bool(res["equivalent"]),
                             "n_isomorphisms": int(res["n_isomorphisms"]),
                             "truncated": bool(res["truncated"])})
        za = z[np.asarray(atoms_a, dtype=np.int64)]
        entry["largest_group"] = {
            "n_atoms": int(len(atoms_a)),
            "response_mean": za.mean(axis=0).tolist(),
            "response_std": za.std(axis=0).tolist(),
            "response_range": (za.max(axis=0) - za.min(axis=0)).tolist(),
            "sampled_full_equivalence_checks": checks_a,
            "all_sampled_members_full_equivalent": bool(all(c["equivalent"] for c in checks_a)),
        }
        entry["exact_equivalence_verified"] = bool(
            entry["largest_group"]["all_sampled_members_full_equivalent"])
        if len(ordered) >= 2:
            (_, atoms_b) = ordered[1]
            _, graph_b, feats_b = payload_for(atoms_b[0])
            neq = _full_equivalent(graph_a, feats_a, graph_b, feats_b)
            diff = _differing_fields(graph_a, feats_a, graph_b, feats_b, node_fields, bond_fields)
            zb = z[np.asarray(atoms_b, dtype=np.int64)]
            entry["second_group"] = {
                "n_atoms": int(len(atoms_b)),
                "response_mean": zb.mean(axis=0).tolist(),
                "response_std": zb.std(axis=0).tolist(),
                "response_range": (zb.max(axis=0) - zb.min(axis=0)).tolist(),
                "full_input_equivalent_to_largest_representative": bool(neq["equivalent"]),
                "n_isomorphisms": int(neq["n_isomorphisms"]),
                "truncated": bool(neq["truncated"]),
                "differing_fields": diff,
            }
            entry["response_mean_abs_difference"] = np.abs(za.mean(axis=0) - zb.mean(axis=0)).tolist()
            entry["exact_equivalence_verified"] = bool(
                entry["exact_equivalence_verified"] and not neq["equivalent"])
        zm = z[members]
        entry["topology_identical_response"] = {
            "std": zm.std(axis=0).tolist(),
            "range": (zm.max(axis=0) - zm.min(axis=0)).tolist(),
        }
        entry["global_response_std"] = z.std(axis=0).tolist()
        entry["std_ratio_vs_global"] = (zm.std(axis=0) / z.std(axis=0)).tolist()
        report["class_analyses"].append(entry)
    return report


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def _write_csv(path, rows: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> None:
    lines = [",".join(keys)]
    for row in rows:
        vals = []
        for key in keys:
            val = row.get(key, "")
            if isinstance(val, (list, tuple)):
                val = " ".join(f"{x:.6g}" if isinstance(x, float) else str(x) for x in val)
            text = str(val).replace('"', "'")
            vals.append(f'"{text}"' if "," in text else text)
        lines.append(",".join(vals))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def run_activation_analysis(device: str = "cpu") -> dict[str, Any]:
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    b = C.GD.load_bundle(verify=True)
    cache = C.GC.RootCache(C.GC.load_cache())
    w, w_meta = load_a4_projection()
    verify = verify_projection(cache, b, w, device)
    if not verify["passes"]:
        raise RuntimeError(f"A4 projection sanity check failed: {verify}")
    z_all = {split: project(cache.root(split), w) for split in C.SPLITS}
    z = z_all["train"]
    stats = channel_statistics(z, w)
    stats["projection"] = w_meta
    stats["projection_verify"] = verify
    C.write_json(OUT / "channel_statistics.json", stats)
    with (OUT / "channel_correlation.csv").open("w") as handle:
        handle.write("channel," + ",".join(f"ch{j + 1}" for j in range(C.K)) + "\n")
        for i in range(C.K):
            handle.write(f"ch{i + 1}," + ",".join(f"{stats['pearson_correlation'][i][j]:.8f}"
                                                   for j in range(C.K)) + "\n")
    C.atomic_write_text(OUT / "activation_singular_values.csv",
                        "quantity,index,value\n" +
                        "\n".join(f"activation_singular,{i},{v}" for i, v in
                                  enumerate(stats["activation_singular_values"])) + "\n" +
                        "\n".join(f"covariance_eigenvalue,{i},{v}" for i, v in
                                  enumerate(stats["covariance_eigenvalues"])) + "\n" +
                        "\n".join(f"projection_singular,{i},{v}" for i, v in
                                  enumerate(stats["projection_singular_values"])) + "\n")
    attrs = attribute_association(b, z)
    C.write_json(OUT / "attribute_association.json", attrs)
    rows = []
    for name, entry in attrs["attributes"].items():
        if entry["kind"] != "categorical":
            continue
        for category, values in entry["categories"].items():
            rows.append({"attribute": name, "category": category, "n": values["n"],
                         **{f"ch{k + 1}_mean": values[f"channel_{k + 1}"]["mean"]
                            for k in range(C.K)},
                         **{f"ch{k + 1}_std": values[f"channel_{k + 1}"]["std"]
                            for k in range(C.K)}})
    _write_csv(OUT / "attribute_association.csv", rows,
               ["attribute", "category", "n"] + [f"ch{k + 1}_{s}" for k in range(C.K)
                                                 for s in ("mean", "std")])
    key_info = build_ego_keys(b, "train")
    keys = key_info["keys"]
    ego_cache = key_info["ego"]
    selected = select_extremes(keys, z)
    plots = plot_extremes(b, "train", selected, keys, z, ego_cache)
    C.write_json(OUT / "structure_extremes.json", {
        "selection": "10 highest and 10 lowest distinct rooted structures per channel "
                     "(candidate key = root-preserving WL over element/aromatic/charge/H and bond type)",
        "counts": {f"channel_{c + 1}": {side: len(v) for side, v in selected[c].items()}
                   for c in range(C.K)},
        "records": plots["records"], "figures": plots["figures"],
        "exact_distinctness": plots["distinctness"],
    })
    _write_csv(OUT / "structure_extremes.csv", plots["records"],
               ["channel", "direction", "rank", "row_id", "atom_id", "molecule_row", "root_type",
                "n_ego_atoms", "structure_wl_key", "rooted_signature", "z", "smiles"])
    consistency = structure_consistency(b, "train", keys, z, ego_cache)
    C.write_json(OUT / "structure_consistency.json", consistency)
    summary = {
        "created_at": C.utcnow(), "checkpoint": w_meta, "projection_verify": verify,
        "seconds": time.perf_counter() - t0, "ego_key_seconds": key_info["seconds"],
        "consistency_full_key_seconds": consistency["full_input_key_seconds"],
        "n_atoms": int(z.shape[0]), "n_molecules": int(key_info["n_molecules"]),
        "figures": plots["figures"],
        "exact_distinctness": plots["distinctness"],
        "outputs": sorted(str(p.relative_to(C.REPO)) for p in OUT.glob("*")),
        "test_accessed": False,
        "note": "descriptive only; channel indices are not semantic labels",
    }
    C.write_json(OUT / "summary.json", summary)
    C.log(f"activation: {z.shape[0]} atoms, {summary['seconds']:.1f}s, "
          f"{len(plots['records'])} extreme structures")
    return summary

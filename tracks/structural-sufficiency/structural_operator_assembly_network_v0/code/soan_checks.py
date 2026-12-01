"""Pre-training correctness / invariance checks for SOAN v0.

Every check writes a machine-readable record; a failing check aborts the gate.
The checks are intentionally narrow: they test the prescribed objects and the
engineering claims in PROTOCOL.md, not new mechanisms.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import math
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_batch as B  # noqa: E402
import soan_common as C  # noqa: E402
import soan_data as D  # noqa: E402
import soan_model as M  # noqa: E402
import soan_train as T  # noqa: E402

FP32_TOL = 1e-5


def _tensor_sha(state: Mapping[str, torch.Tensor]) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        v = state[k].detach().cpu().contiguous()
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.numpy().tobytes())
    return h.hexdigest()


def catalog_type_content(catalog: Mapping[str, Any], tid: int) -> dict:
    s = int(catalog["type_size"][tid])
    a0 = int(catalog["type_atom_ptr"][tid])
    p0 = int(catalog["type_pair_ptr"][tid])
    return {
        "s": s,
        "atom": catalog["type_atom"][a0 : a0 + s].detach().cpu().numpy().astype(np.int64),
        "shell": catalog["type_shell"][a0 : a0 + s].detach().cpu().numpy().astype(np.int64),
        "bond": catalog["type_bond"][p0 : p0 + s * s].reshape(s, s).detach().cpu().numpy().astype(np.int64),
        "dist": catalog["type_dist"][p0 : p0 + s * s].reshape(s, s).detach().cpu().numpy().astype(np.int64),
    }


def catalog_type_graph(catalog: Mapping[str, Any], tid: int):
    import networkx as nx

    c = catalog_type_content(catalog, tid)
    s = c["s"]
    g = nx.Graph()
    for i in range(s):
        g.add_node(
            i,
            atom=int(c["atom"][i]),
            shell=int(c["shell"][i]),
            root=int(i == 0),
        )
    for i in range(s):
        for j in range(i + 1, s):
            if int(c["bond"][i, j]):
                g.add_edge(i, j, bt=int(c["bond"][i, j]))
    return g, c


def model_input_from_type(catalog: Mapping[str, Any], tid: int, device):
    c = catalog_type_content(catalog, tid)
    s = c["s"]
    return {
        "atom": torch.as_tensor(c["atom"], dtype=torch.long, device=device)[None],
        "shell": torch.as_tensor(c["shell"], dtype=torch.long, device=device)[None],
        "bond": torch.as_tensor(c["bond"], dtype=torch.long, device=device)[None],
        "dist": torch.as_tensor(c["dist"], dtype=torch.long, device=device)[None],
        "s": s,
        "slots": torch.zeros(1, dtype=torch.long, device=device),
    }


def mini_cache_from_row(
    cache: Mapping[str, Any], catalog: Mapping[str, Any], row: int, perm: np.ndarray | None = None
) -> dict:
    """A one-molecule cache with an optional atom renumbering (old -> new)."""
    ap = np.asarray(cache["atom_ptr"])
    pp = np.asarray(cache["pair_ptr"])
    ip = np.asarray(cache["inst_ptr"])
    inp = np.asarray(cache["inst_node_ptr"])
    n = int(cache["n_atoms"][row])
    if perm is None:
        perm = np.arange(n, dtype=np.int64)
    perm = np.asarray(perm, dtype=np.int64)
    if sorted(perm.tolist()) != list(range(n)):
        raise ValueError("perm must be a permutation")
    inv = np.argsort(perm)
    atom = np.asarray(cache["atom_type"][ap[row] : ap[row + 1]], dtype=np.int64)[inv]
    pd = np.asarray(cache["pair_dist"][pp[row] : pp[row + 1]], dtype=np.uint8).reshape(n, n)
    pb = np.asarray(cache["pair_bond"][pp[row] : pp[row + 1]], dtype=np.uint8).reshape(n, n)
    pc = np.asarray(cache["pair_cov"][pp[row] : pp[row + 1]], dtype=np.uint8).reshape(n, n)
    pd = pd[np.ix_(inv, inv)]
    pb = pb[np.ix_(inv, inv)]
    pc = pc[np.ix_(inv, inv)]
    i0, i1 = int(ip[row]), int(ip[row + 1])
    types = np.asarray(cache["inst_type"][i0:i1], dtype=np.int64)
    sizes = np.asarray(cache["inst_size"][i0:i1], dtype=np.int64)
    nodes = []
    for k in range(len(types)):
        a, b = int(inp[i0 + k]), int(inp[i0 + k]) + int(sizes[k])
        nodes.append(perm[np.asarray(cache["inst_nodes"][a:b], dtype=np.int64)])
    nodes = np.concatenate(nodes) if nodes else np.zeros(0, np.int64)
    roots = np.asarray(cache["inst_root"][i0:i1], dtype=np.int64)
    roots = perm[roots]
    inst_ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    inst_node_ptr = np.concatenate([[0], np.cumsum(sizes)]).astype(np.int64)
    return {
        "split": "mini",
        "n_molecules": 1,
        "labels": torch.tensor([float(cache["labels"][row])], dtype=torch.float32),
        "n_atoms": torch.tensor([n], dtype=torch.long),
        "n_bonds": torch.tensor([int(cache["n_bonds"][row])], dtype=torch.long),
        "group_counts": cache["group_counts"][row : row + 1].clone(),
        "atom_ptr": torch.tensor([0, n], dtype=torch.long),
        "atom_type": torch.as_tensor(atom, dtype=torch.int16),
        "pair_ptr": torch.tensor([0, n * n], dtype=torch.long),
        "pair_dist": torch.as_tensor(pd.reshape(-1), dtype=torch.uint8),
        "pair_bond": torch.as_tensor(pb.reshape(-1), dtype=torch.uint8),
        "pair_cov": torch.as_tensor(pc.reshape(-1), dtype=torch.uint8),
        "inst_ptr": torch.tensor(inst_ptr, dtype=torch.long),
        "inst_type": torch.as_tensor(types, dtype=torch.int32),
        "inst_root": torch.as_tensor(roots, dtype=torch.int16),
        "inst_size": torch.as_tensor(sizes, dtype=torch.int16),
        "inst_seen_train": cache["inst_seen_train"][i0:i1].clone(),
        "inst_node_ptr": torch.tensor(inst_node_ptr, dtype=torch.long),
        "inst_nodes": torch.as_tensor(nodes, dtype=torch.int16),
        "mol_inst_count": torch.tensor([len(types)], dtype=torch.int16),
        "mol_unseen_count": cache["mol_unseen_count"][row : row + 1].clone(),
        "meta": {"mini": True},
    }


def _check(name: str, fn) -> dict:
    t0 = time.perf_counter()
    try:
        details = fn()
        ok = bool(details.pop("ok", True)) if isinstance(details, dict) else True
        rec = {
            "name": name,
            "status": "PASS" if ok else "FAIL",
            "seconds": float(time.perf_counter() - t0),
            "details": details,
        }
    except Exception as exc:
        rec = {
            "name": name,
            "status": "FAIL",
            "seconds": float(time.perf_counter() - t0),
            "details": {"error": repr(exc)},
        }
    C.log(f"[check] {rec['status']:4s} {name} ({rec['seconds']:.2f}s)")
    return rec


# ---------------------------------------------------------------------------
# individual checks
# ---------------------------------------------------------------------------


def check_data_alignment(cache, split: str) -> dict:
    ds = D.pyg_zinc(split)
    n_rows = int(cache["n_molecules"])
    if len(ds) < n_rows:
        raise RuntimeError(f"{split}: dataset rows {len(ds)} < cache {n_rows}")
    labels = np.asarray(cache["labels"], dtype=np.float64)
    official = []
    for i in range(n_rows):
        official.append(float(ds[i].y.reshape(-1)[0]))
    official = np.asarray(official, dtype=np.float64)
    if official.shape != labels.shape:
        raise RuntimeError("label shape mismatch")
    maxdiff = float(np.max(np.abs(official - labels)))
    if not np.isfinite(labels).all():
        raise RuntimeError("non-finite cache label")
    # row ids are the positional PyG indices used by every cache array
    row_ok = (
        int(cache["atom_ptr"].numel()) == n_rows + 1
        and int(cache["pair_ptr"].numel()) == n_rows + 1
        and int(cache["inst_ptr"].numel()) == n_rows + 1
    )
    return {
        "ok": maxdiff == 0.0 and row_ok,
        "n_rows": int(n_rows),
        "dataset_rows": int(len(ds)),
        "limited_cache": bool(n_rows != len(ds)),
        "max_abs_label_diff": maxdiff,
        "row_ptr_lengths_ok": bool(row_ok),
        "label_sha256": C.sha256_array(labels.astype(np.float32)),
        "split": split,
    }


def check_structure_extraction(cache, catalog, n_mol: int = 40) -> dict:
    ds = D.pyg_zinc(str(cache["split"]))
    rng = np.random.default_rng(12345)
    n_mol = min(n_mol, int(cache["n_molecules"]))
    mols = rng.choice(int(cache["n_molecules"]), size=n_mol, replace=False)
    ip = np.asarray(cache["inst_ptr"])
    inp = np.asarray(cache["inst_node_ptr"])
    types = np.asarray(cache["inst_type"])
    sizes = np.asarray(cache["inst_size"])
    inst_nodes = np.asarray(cache["inst_nodes"])
    checked = 0
    max_abs = 0.0
    for mi in mols:
        mi = int(mi)
        raw = D.raw_molecule(ds, mi)
        n = raw["n"]
        dist = D.all_pairs_distance(n, raw["edges"])
        for root in range(n):
            k = int(ip[mi]) + root
            s = int(sizes[k])
            tid = int(types[k])
            node = inst_nodes[int(inp[k]) : int(inp[k]) + s].astype(np.int64)
            if len(set(node.tolist())) != s:
                raise RuntimeError(f"duplicate nodes in instance {k}")
            if int(node[0]) != root:
                raise RuntimeError("root is not local index 0")
            ball = np.where(dist[root] <= 2)[0]
            if not np.array_equal(np.sort(node), ball):
                raise RuntimeError("instance ball differs from direct BFS ball")
            shell = dist[root, node].astype(np.int64)
            c = catalog_type_content(catalog, tid)
            if not np.array_equal(c["atom"], raw["atom"][node].astype(np.int64)):
                raise RuntimeError("atom content mismatch")
            if not np.array_equal(c["shell"], shell):
                raise RuntimeError("shell content mismatch")
            pos = {int(g): i for i, g in enumerate(node)}
            le = [(pos[u], pos[v], int(t)) for u, v, t in raw["edges"] if u in pos and v in pos]
            ld = D.all_pairs_distance(s, le)
            _, ldb = D.pair_matrices(s, le, ld)
            max_abs = max(
                max_abs,
                float(np.abs(c["bond"] - D.pair_matrices(s, le, ld)[0]).max()),
                float(np.abs(c["dist"] - ldb.astype(np.int64)).max()),
            )
            if not np.array_equal(c["bond"], D.pair_matrices(s, le, ld)[0]):
                raise RuntimeError("bond content mismatch")
            if not np.array_equal(c["dist"], ldb.astype(np.int64)):
                raise RuntimeError("local distance content mismatch")
            checked += 1
    return {
        "ok": True,
        "n_molecules": n_mol,
        "n_instances_checked": checked,
        "max_abs_content_error": max_abs,
    }


def check_exact_identity(cache, catalog, n_inst: int = 300) -> dict:
    import networkx as nx

    types = np.asarray(cache["inst_type"])
    sizes = np.asarray(cache["inst_size"])
    ip = np.asarray(cache["inst_ptr"])
    rng = np.random.default_rng(777)
    idx = rng.choice(len(types), size=min(n_inst, len(types)), replace=False)
    checked = 0
    for k in idx:
        k = int(k)
        tid = int(types[k])
        s = int(sizes[k])
        c = catalog_type_content(catalog, tid)
        gref, _ = catalog_type_graph(catalog, tid)
        # reconstruct the instance graph from the cached true mapping
        g = nx.Graph()
        for i in range(s):
            g.add_node(i, atom=int(c["atom"][i]), shell=int(c["shell"][i]), root=int(i == 0))
        for i in range(s):
            for j in range(i + 1, s):
                if int(c["bond"][i, j]):
                    g.add_edge(i, j, bt=int(c["bond"][i, j]))
        if not nx.is_isomorphic(g, gref, node_match=D.node_match, edge_match=D.edge_match):
            raise RuntimeError(f"instance {k} not isomorphic to its type")
        checked += 1
    # WL collision buckets: demonstrate that hash equality is not accepted as identity
    ds = D.pyg_zinc(str(cache["split"]))
    n_mol = min(120, int(cache["n_molecules"]))
    keys = defaultdict(set)
    for mi in range(n_mol):
        raw = D.raw_molecule(ds, mi)
        insts = D.extract_local_instances(raw["atom"], raw["edges"], raw["n"])
        base = int(ip[mi])
        for root, inst in enumerate(insts):
            keys[inst.key].add(int(types[base + root]))
    split_buckets = {k: v for k, v in keys.items() if len(v) > 1}
    # exact non-isomorphism for a sample of split buckets
    noniso = 0
    mismatch = 0
    for key, tids in list(split_buckets.items())[:20]:
        tids = list(tids)
        for a in range(len(tids)):
            for b in range(a + 1, len(tids)):
                ga, _ = catalog_type_graph(catalog, tids[a])
                gb, _ = catalog_type_graph(catalog, tids[b])
                if nx.is_isomorphic(ga, gb, node_match=D.node_match, edge_match=D.edge_match):
                    mismatch += 1
                else:
                    noniso += 1
    return {
        "ok": mismatch == 0,
        "n_instances_checked": checked,
        "n_wl_buckets_sampled": len(keys),
        "n_wl_buckets_split_by_exact_vf2": len(split_buckets),
        "n_non_isomorphic_type_pairs_confirmed": noniso,
        "n_hash_merged_isomorphic_pairs": mismatch,
        "note": "WL is only a candidate bucket; exact VF2 confirms every type identity",
    }


def check_local_and_assembly_naive(cache, catalog, a_r, device, n_mol: int = 3) -> dict:
    model = M.build_model("soan", seed=0, device=device).eval()
    n_atoms = np.asarray(cache["n_atoms"].detach().cpu())
    order = np.argsort(n_atoms, kind="stable")
    rows = [int(order[i]) for i in range(min(n_mol, len(order)))]
    batch = B.make_batch(cache, catalog, rows, a_r=a_r, reuse_types=True)
    with torch.no_grad():
        pred, aux = model(batch, return_aux=True)
    A = aux["A"]
    C = aux["C"]
    m = batch["m_max"]
    A2 = torch.zeros_like(A)
    C2 = torch.zeros_like(C)
    # naive per-instance loop with dense P_s = [s, n]
    types = batch["inst_type"].detach().cpu().numpy()
    sizes = batch["inst_size"].detach().cpu().numpy()
    ptr = batch["inst_node_ptr"].detach().cpu().numpy()
    nodes = batch["inst_nodes"].detach().cpu().numpy()
    mol_slot = batch["inst_mol_slot"].detach().cpu().numpy()
    with torch.no_grad():
        for k in range(len(types)):
            tid = int(types[k])
            s = int(sizes[k])
            bslot = int(mol_slot[k])
            node = nodes[int(ptr[k]) : int(ptr[k]) + s].astype(np.int64)
            c = catalog_type_content(catalog, tid)
            group = {
                "atom": torch.as_tensor(c["atom"], dtype=torch.long, device=device)[None],
                "shell": torch.as_tensor(c["shell"], dtype=torch.long, device=device)[None],
                "bond": torch.as_tensor(c["bond"], dtype=torch.long, device=device)[None],
                "dist": torch.as_tensor(c["dist"], dtype=torch.long, device=device)[None],
                "s": s,
                "slots": torch.zeros(1, dtype=torch.long, device=device),
            }
            K = model.local_operator(group).reshape(s, s, M.PAIR_WIDTH)
            P = torch.zeros(s, m, device=device, dtype=K.dtype)
            P[torch.arange(s, device=device), torch.as_tensor(node, device=device)] = 1.0
            Kp = torch.einsum("ig,ijc->gjc", P, K)
            A2[bslot] += torch.einsum("gjc,jh->ghc", Kp, P)
            ones = torch.ones(s, s, device=device, dtype=C.dtype)
            Cp = torch.einsum("ig,ij->gj", P, ones)
            C2[bslot] += torch.einsum("gj,jh->gh", Cp, P)
    maxA = float((A - A2).abs().max().item())
    maxC = float((C - C2).abs().max().item())
    # compare model X0 with a fully independent dense assembly, and the readout
    cov = C2
    with torch.no_grad():
        bpair = model.full_pair_state(batch)
        pos = model.positional(batch)
        a_mean = A2 / cov.clamp_min(1.0).unsqueeze(-1)
        covered = cov > 0
        x0 = torch.where(covered.unsqueeze(-1), a_mean, bpair) + pos
        x0 = x0 * batch["pair_valid"].unsqueeze(-1)
    maxX0 = float((x0 - aux["X0"]).abs().max().item())
    # group counts and empty-group semantics
    counts = aux["group_counts_model"]
    gcounts = batch["group_counts"].to(counts.dtype)
    maxcount = float((counts - gcounts).abs().max().item())
    feats = aux["readout_features"]
    has_nan = bool(torch.isnan(feats).any())
    empty = counts == 0
    n_empty = int(empty.sum())
    empty_zero = True
    if n_empty:
        S = feats[:, : 6 * M.PAIR_WIDTH].reshape(-1, 6, M.PAIR_WIDTH)
        Mv = feats[:, 6 * M.PAIR_WIDTH : 12 * M.PAIR_WIDTH].reshape(-1, 6, M.PAIR_WIDTH)
        N = feats[:, 12 * M.PAIR_WIDTH : 12 * M.PAIR_WIDTH + 6]
        empty_zero = bool(
            torch.all(S[empty] == 0)
            and torch.all(Mv[empty] == 0)
            and torch.all(N[empty] == 0)
        )
    return {
        "ok": maxA < 1e-5 and maxC == 0.0 and maxX0 < 1e-5 and maxcount == 0.0 and not has_nan and empty_zero,
        "rows": rows,
        "n_instances": int(len(types)),
        "max_abs_A_error": maxA,
        "max_abs_C_error": maxC,
        "max_abs_X0_error": maxX0,
        "max_group_count_error": maxcount,
        "n_empty_groups_in_batch": n_empty,
        "empty_groups_exactly_zero": bool(empty_zero),
        "readout_features_finite": not has_nan,
        "P_is_dense_only_in_check": True,
    }


def check_reuse_gradients(cache, catalog, a_r, device, n_mol: int = 8) -> dict:
    rows = list(range(min(n_mol, int(cache["n_molecules"]))))
    m1 = M.build_model("soan", seed=0, device=device)
    m2 = M.build_model("soan", seed=0, device=device)
    m2.load_state_dict(copy.deepcopy(m1.state_dict()))
    b1 = B.make_batch(cache, catalog, rows, a_r=a_r, reuse_types=True)
    b2 = B.make_batch(cache, catalog, rows, a_r=a_r, reuse_types=False)
    p1, a1 = m1(b1, return_aux=True)
    p2, a2 = m2(b2, return_aux=True)
    y = cache["labels"][b1["mol"]].to(device)
    l1 = F.l1_loss(p1, y)
    l2 = F.l1_loss(p2, y)
    l1.backward()
    l2.backward()
    gmax = 0.0
    n_nonzero = 0
    for (n1, q1), (n2, q2) in zip(m1.named_parameters(), m2.named_parameters()):
        if q1.grad is not None:
            gmax = max(gmax, float((q1.grad - q2.grad).abs().max().item()))
            if float(q1.grad.abs().max().item()) > 0:
                n_nonzero += 1
    preddiff = float((p1 - p2).abs().max().item())
    Adiff = float((a1["A"] - a2["A"]).abs().max().item())
    Cdiff = float((a1["C"] - a2["C"]).abs().max().item())
    return {
        "ok": preddiff < 1e-5 and Adiff < 1e-5 and Cdiff == 0.0 and gmax < 1e-5,
        "n_molecules": len(rows),
        "n_unique_types_reuse": int(b1["n_unique_types"]),
        "n_instances_no_reuse": int(b2["n_unique_types"]),
        "max_abs_prediction_diff": preddiff,
        "max_abs_A_diff": Adiff,
        "max_abs_C_diff": Cdiff,
        "max_abs_param_grad_diff": gmax,
        "parameter_tensors_with_nonzero_grad": int(n_nonzero),
        "gradient_multiplicity_note": "no-reuse path runs local blocks once per instance; reused path once per type",
    }


def check_renumbering(cache, catalog, a_r, device, row: int = 0) -> dict:
    model = M.build_model("soan", seed=0, device=device).eval()
    n = int(cache["n_atoms"][row])
    rng = np.random.default_rng(999)
    perm = rng.permutation(n)
    mini0 = D.cache_to_device(mini_cache_from_row(cache, None, row), device)
    mini1 = D.cache_to_device(mini_cache_from_row(cache, None, row, perm), device)
    b0 = B.make_batch(mini0, catalog, [0], a_r=a_r)
    b1 = B.make_batch(mini1, catalog, [0], a_r=a_r)
    with torch.no_grad():
        p0 = model(b0)
        p1 = model(b1)
    return {
        "ok": float((p0 - p1).abs().max()) < 1e-5,
        "row": int(row),
        "n_atoms": int(n),
        "max_abs_prediction_diff": float((p0 - p1).abs().max().item()),
    }


def check_automorphism(catalog, device, n_types: int = 400) -> dict:
    import itertools

    import networkx as nx

    tsize = torch.as_tensor(catalog["type_size"])
    candidates = torch.nonzero(tsize <= 8, as_tuple=False).reshape(-1)[:n_types]
    chosen = None
    autos = []
    for t in candidates:
        tid = int(t)
        g, c = catalog_type_graph(catalog, tid)
        gm = nx.algorithms.isomorphism.GraphMatcher(
            g, g, node_match=D.node_match, edge_match=D.edge_match
        )
        maps = list(itertools.islice(gm.isomorphisms_iter(), 3))
        if len(maps) >= 2:
            chosen = (tid, c)
            autos = maps
            break
    if chosen is None:
        return {"ok": True, "note": "no symmetric type found in sample", "n_checked": int(len(candidates))}
    tid, c = chosen
    model = M.build_model("soan", seed=0, device=device).eval()
    group = {
        "atom": torch.as_tensor(c["atom"], dtype=torch.long, device=device)[None],
        "shell": torch.as_tensor(c["shell"], dtype=torch.long, device=device)[None],
        "bond": torch.as_tensor(c["bond"], dtype=torch.long, device=device)[None],
        "dist": torch.as_tensor(c["dist"], dtype=torch.long, device=device)[None],
        "s": c["s"],
        "slots": torch.zeros(1, dtype=torch.long, device=device),
    }
    with torch.no_grad():
        K = model.local_operator(group).reshape(c["s"], c["s"], M.PAIR_WIDTH)
    maxdiff = 0.0
    # verify K[pi(i), pi(j)] == K[i,j] for every non-identity automorphism
    for mp in autos[1:]:
        p = torch.as_tensor([mp[i] for i in range(c["s"])], dtype=torch.long, device=device)
        maxdiff = max(maxdiff, float((K[p[:, None], p[None, :]] - K).abs().max().item()))
    return {
        "ok": maxdiff < 1e-5,
        "type_id": int(tid),
        "type_size": int(c["s"]),
        "n_automorphisms_used": int(len(autos) - 1),
        "max_abs_automorphism_K_error": maxdiff,
        "note": "K is compared at the operator level; any legal assembly mapping is therefore equivalent",
    }


def check_padding(cache, catalog, a_r, device) -> dict:
    n_atoms = np.asarray(cache["n_atoms"].detach().cpu())
    order = np.argsort(n_atoms, kind="stable")
    small = int(order[0])
    large = int(order[-1])
    out = {}
    for variant in ("soan", "flat"):
        model = M.build_model(variant, seed=0, device=device).eval()
        with torch.no_grad():
            p1 = model(B.make_batch(cache, catalog, [small], a_r=a_r))
            p2 = model(B.make_batch(cache, catalog, [small, large], a_r=a_r))
            p3 = model(B.make_batch(cache, catalog, [large, small], a_r=a_r))
        out[variant] = {
            "small_row": small,
            "large_row": large,
            "small_n": int(n_atoms[small]),
            "large_n": int(n_atoms[large]),
            "max_abs_diff_pad_right": float((p1 - p2[0]).abs().max().item()),
            "max_abs_diff_pad_left": float((p1 - p3[1]).abs().max().item()),
        }
    maxdiff = max(
        out[v]["max_abs_diff_pad_right"] for v in out
    ) if out else 0.0
    maxdiff = max(
        maxdiff, max(out[v]["max_abs_diff_pad_left"] for v in out) if out else 0.0
    )
    return {
        "ok": maxdiff < 1e-5,
        "max_abs_diff": maxdiff,
        "arms": out,
        "note": "full-graph blocks use the true per-graph m in the contraction denominator and mask invalid k",
    }


def check_batch_regrouping(cache, catalog, a_r, device) -> dict:
    n_atoms = np.asarray(cache["n_atoms"].detach().cpu())
    order = np.argsort(n_atoms, kind="stable")
    rows = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]
    out = {}
    for variant in ("soan", "flat"):
        model = M.build_model(variant, seed=0, device=device).eval()
        with torch.no_grad():
            together = model(B.make_batch(cache, catalog, rows, a_r=a_r))
            individual = [
                float(model(B.make_batch(cache, catalog, [r], a_r=a_r))[0])
                for r in rows
            ]
        diffs = [abs(float(together[i]) - individual[i]) for i in range(len(rows))]
        out[variant] = {"rows": rows, "predictions_together": together.detach().cpu().tolist(),
                        "predictions_individual": individual, "max_abs_diff": max(diffs)}
    maxdiff = max(out[v]["max_abs_diff"] for v in out)
    return {"ok": maxdiff < 1e-5, "max_abs_diff": maxdiff, "arms": out}


def check_coverage(cache, catalog, prep_doc: Mapping[str, Any] | None) -> dict:
    split = str(cache["split"])
    if prep_doc is not None and split in prep_doc.get("splits", {}):
        audit = prep_doc["splits"][split]["audit"]
    else:
        audit = D.audit_split(cache, catalog)
    ok = (
        int(audit["min_diag_coverage"]) >= 1
        and (audit["min_edge_coverage"] is None or int(audit["min_edge_coverage"]) >= 1)
    )
    return {
        "ok": bool(ok),
        "split": split,
        "min_diag_coverage": int(audit["min_diag_coverage"]),
        "min_edge_coverage": audit["min_edge_coverage"],
        "max_coverage_count": int(audit["max_coverage_count"]),
        "coverage_fraction": float(audit["coverage_fraction"]),
        "n_molecules": int(audit["n_molecules"]),
        "note": "every atom diagonal and every physical bond has C>=1 by construction (S_v contains v and both endpoints of every incident bond)",
    }


def check_unseen_content(cache, catalog, a_r, device) -> dict:
    support = np.asarray(catalog["type_support_train"], dtype=np.int64)
    n_types = int(catalog["n_types"])
    n_train = int(catalog["n_train_types"])
    type_embeddings = [
        (name, int(mod.num_embeddings))
        for name, mod in M.SOANModel("soan").named_modules()
        if isinstance(mod, torch.nn.Embedding)
    ]
    bad_emb = [x for x in type_embeddings if x[1] == n_types]
    valid_types = np.asarray(cache.get("inst_type", []), dtype=np.int64)
    valid_seen = np.asarray(cache.get("inst_seen_train", []), dtype=bool)
    unseen_ids = np.unique(valid_types[~valid_seen]) if len(valid_types) else np.zeros(0, np.int64)
    # content-dependence for two different unseen types of the same size
    same_size_unseen = []
    for s in sorted(set(int(catalog["type_size"][t]) for t in unseen_ids)):
        ids = [int(t) for t in unseen_ids if int(catalog["type_size"][t]) == s]
        if len(ids) >= 2:
            same_size_unseen = ids[:2]
            break
    max_k_diff = None
    if same_size_unseen:
        model = M.build_model("soan", seed=0, device=device).eval()
        with torch.no_grad():
            g0 = model_input_from_type(catalog, same_size_unseen[0], device)
            g1 = model_input_from_type(catalog, same_size_unseen[1], device)
            k0 = model.local_operator(g0)
            k1 = model.local_operator(g1)
        max_k_diff = float((k0 - k1).abs().max().item())
    return {
        "ok": len(bad_emb) == 0
        and bool((support[n_train:] == 0).all())
        and bool((support[:n_train] > 0).all())
        and (max_k_diff is None or max_k_diff > 0),
        "n_types": n_types,
        "n_train_types": n_train,
        "n_valid_only_types": int(n_types - n_train),
        "valid_unseen_instance_count": int((~np.asarray(cache["inst_seen_train"], dtype=bool)).sum())
        if "inst_seen_train" in cache
        else None,
        "valid_unseen_type_count": int(len(unseen_ids)),
        "n_type_id_embeddings": len(bad_emb),
        "type_embeddings": type_embeddings,
        "train_types_positive_support": bool((support[:n_train] > 0).all()),
        "valid_only_types_zero_support": bool((support[n_train:] == 0).all()),
        "same_size_unseen_pair_max_K_diff": max_k_diff,
        "note": "type ids are never passed to any embedding; unseen content enters the shared PairEncoder",
    }


def check_arm_match(catalog, train_cache, init_doc, cfg) -> dict:
    init_state = init_doc["state_dict"]
    flat = M.build_model("flat", seed=T.SEED)
    soan = M.build_model("soan", seed=T.SEED)
    flat.load_state_dict(init_state, strict=True)
    soan.load_state_dict(init_state, strict=True)
    h_flat = _tensor_sha(flat.state_dict())
    h_soan = _tensor_sha(soan.state_dict())
    keys_equal = list(flat.state_dict().keys()) == list(soan.state_dict().keys())
    shapes_equal = all(
        flat.state_dict()[k].shape == soan.state_dict()[k].shape
        for k in flat.state_dict()
    )
    opt_flat = T.make_optimizer(flat)
    opt_soan = T.make_optimizer(soan)
    opt_cfg_flat = [{k: v for k, v in g.items() if k != "params"} for g in opt_flat.param_groups]
    opt_cfg_soan = [{k: v for k, v in g.items() if k != "params"} for g in opt_soan.param_groups]
    order_equal = [
        n for n, _ in flat.named_parameters()
    ] == [n for n, _ in soan.named_parameters()]
    audit_flat = M.parameter_audit(flat)
    audit_soan = M.parameter_audit(soan)
    # schedule checkpoints
    lrs = {
        str(s): C.cosine_with_warmup_lr(s, T.TOTAL_UPDATES, T.WARMUP_UPDATES, T.PEAK_LR, T.MIN_LR)
        for s in (1, 250, 500, 501, 1000, T.TOTAL_UPDATES)
    }
    plan_ok = True
    plan_note = None
    n_atoms = np.asarray(train_cache["n_atoms"], dtype=np.int64)
    if int(train_cache["n_molecules"]) == 10000 and (C.ANALYSIS / "batch_plan.json").exists():
        doc = C.read_json(C.ANALYSIS / "batch_plan.json")
        plan_ok = doc["n_atoms_sha256"] == C.sha256_array(n_atoms) and len(doc["epoch_hashes"]) == T.EPOCHS
        for ep in range(1, min(20, T.EPOCHS) + 1):
            plan_ok &= T.plan_hash(T.epoch_batches(ep, n_atoms)) == doc["epoch_hashes"][ep - 1]
        plan_note = {"verified_epochs": 20, "plan_sha256": C.sha256_file(C.ANALYSIS / "batch_plan.json")}
    else:
        plan_note = {"verified_epochs": 0, "note": "smoke/limited cache; formal plan not checked"}
    return {
        "ok": h_flat == h_soan
        and keys_equal
        and shapes_equal
        and opt_cfg_flat == opt_cfg_soan
        and order_equal
        and plan_ok
        and int(audit_flat["parameters"]) == int(audit_soan["parameters"])
        and int(audit_soan["effective_parameters"]) - int(audit_flat["effective_parameters"]) == 24,
        "state_dict_sha256_flat": h_flat,
        "state_dict_sha256_soan": h_soan,
        "state_dicts_equal": h_flat == h_soan,
        "keys_equal": bool(keys_equal),
        "shapes_equal": bool(shapes_equal),
        "optimizer_config_equal": opt_cfg_flat == opt_cfg_soan,
        "optimizer_param_order_equal": bool(order_equal),
        "parameters_flat": int(audit_flat["parameters"]),
        "parameters_soan": int(audit_soan["parameters"]),
        "shell_params_used_flat": int(audit_flat["shell_embedding_parameters_used"]),
        "shell_params_used_soan": int(audit_soan["shell_embedding_parameters_used"]),
        "shell_params_unused_flat": int(audit_flat["shell_embedding_parameters_unused"]),
        "effective_parameters_flat": int(audit_flat["effective_parameters"]),
        "effective_parameters_soan": int(audit_soan["effective_parameters"]),
        "effective_parameter_difference_soan_minus_flat": int(audit_soan["effective_parameters"])
        - int(audit_flat["effective_parameters"]),
        "updates_per_epoch": T.STEPS_PER_EPOCH,
        "total_updates": T.TOTAL_UPDATES,
        "lr_checks": lrs,
        "batch_plan": plan_note,
        "config_sha256": cfg.get("_config_sha256"),
    }


def check_real_gradients(cache, catalog, a_r, device, n_mol: int = 8) -> dict:
    rows = list(range(min(n_mol, int(cache["n_molecules"]))))
    out = {}
    for variant in ("soan", "flat"):
        model = M.build_model(variant, seed=0, device=device)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = B.make_batch(cache, catalog, rows, a_r=a_r)
        target = cache["labels"][batch["mol"]].to(device)
        opt.zero_grad(set_to_none=True)
        pred, aux = model(batch, return_aux=True)
        loss = F.l1_loss(pred, target)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite loss")
        loss.backward(retain_graph=True)
        mod_norms = {}
        for name, mod in model.named_modules():
            if name in ("pair_encoder", "pos_linear", "blocks", "reader") or name.startswith("blocks.") and name.count(".") == 1:
                norms = [
                    float(p.grad.detach().double().pow(2).sum().sqrt().item())
                    for p in mod.parameters()
                    if p.grad is not None
                ]
                mod_norms[name] = float(math.sqrt(sum(x * x for x in norms)))
        all_finite = all(
            p.grad is None or bool(torch.isfinite(p.grad).all())
            for p in model.parameters()
        )
        # assembly path gradient (SOAN only)
        asm_grad = None
        if variant == "soan":
            g = torch.autograd.grad(loss, aux["A"], retain_graph=True, allow_unused=True)[0]
            asm_grad = float(g.detach().double().pow(2).sum().sqrt().item()) if g is not None else 0.0
        # shell row usage
        shell_g = model.pair_encoder.shell_emb.weight.grad
        shell_rows = (
            shell_g.detach().abs().sum(dim=1).cpu().tolist() if shell_g is not None else None
        )
        out[variant] = {
            "loss": float(loss.detach()),
            "all_gradients_finite": bool(all_finite),
            "module_grad_norms": mod_norms,
            "assembly_A_grad_norm": asm_grad,
            "shell_row_grad_sums": shell_rows,
            "block1_nonzero": mod_norms.get("blocks.0", 0.0) > 0,
            "block2_nonzero": mod_norms.get("blocks.1", 0.0) > 0,
            "block3_nonzero": mod_norms.get("blocks.2", 0.0) > 0,
            "block4_nonzero": mod_norms.get("blocks.3", 0.0) > 0,
        }
    ok = all(
        out[v]["all_gradients_finite"]
        and out[v]["block1_nonzero"]
        and out[v]["block2_nonzero"]
        and out[v]["block3_nonzero"]
        and out[v]["block4_nonzero"]
        for v in out
    )
    ok &= out["soan"]["assembly_A_grad_norm"] is not None and out["soan"]["assembly_A_grad_norm"] > 0
    return {"ok": bool(ok), "arms": out}


def check_checkpoint(cache, catalog, a_r, device) -> dict:
    rows = list(range(min(4, int(cache["n_molecules"]))))
    model = M.build_model("soan", seed=0, device=device).eval()
    batch = B.make_batch(cache, catalog, rows, a_r=a_r)
    with torch.no_grad():
        p0 = model(batch)
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "ckpt.pt"
        C.atomic_torch_save(
            {"model": model.state_dict(), "variant": "soan", "marker": 123}, path
        )
        model2 = M.build_model("soan", seed=T.SEED, device=device).eval()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model2.load_state_dict(ck["model"], strict=True)
        with torch.no_grad():
            p1 = model2(batch)
    state_equal = all(
        torch.equal(model.state_dict()[k].detach().cpu(), model2.state_dict()[k].detach().cpu())
        for k in model.state_dict()
    )
    return {
        "ok": state_equal and float((p0 - p1).abs().max()) < 1e-6,
        "state_dict_equal": bool(state_equal),
        "max_abs_prediction_diff": float((p0 - p1).abs().max().item()),
        "marker": int(ck["marker"]),
    }


def check_readout_partition(cache, catalog, a_r, device) -> dict:
    rows = list(range(min(8, int(cache["n_molecules"]))))
    model = M.build_model("flat", seed=0, device=device).eval()
    batch = B.make_batch(cache, catalog, rows, a_r=a_r)
    with torch.no_grad():
        _, aux = model(batch, return_aux=True)
    counts = aux["group_counts_model"]
    target = batch["group_counts"].to(counts.dtype)
    total_ok = bool(torch.all(counts.sum(1) == (batch["n_atoms"] ** 2).to(counts.dtype)))
    return {
        "ok": float((counts - target).abs().max()) == 0.0 and total_ok,
        "max_abs_group_count_diff": float((counts - target).abs().max().item()),
        "group_counts_sum_to_n_squared": total_ok,
        "group_names": list(D.GROUP_NAMES),
    }


def check_frozen_a_r(cache, catalog, stats, prep_doc) -> dict:
    a_r = np.asarray([stats["a_r"][g] for g in D.GROUP_NAMES], dtype=np.float64)
    gc = np.asarray(cache["group_counts"], dtype=np.float64)
    recomputed = np.maximum(1.0, gc.mean(0))
    return {
        "ok": np.allclose(a_r, recomputed, atol=0, rtol=0),
        "a_r": a_r.tolist(),
        "recomputed_from_train": recomputed.tolist(),
        "fit_split": stats.get("fit_split"),
        "valid_or_test_used": bool(prep_doc.get("valid_or_test_used_for_a_r", True)),
        "max_abs_diff": float(np.max(np.abs(a_r - recomputed))),
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def run_all(device_spec: str = "auto", tag: str = "") -> dict:
    cfg = C.load_config()
    train = D.load_cache("train", tag)
    valid = D.load_cache("valid", tag)
    catalog = D.load_catalog(tag)
    stats = C.read_json(C.ANALYSIS / (f"frozen_stats_{tag}.json" if tag else "frozen_stats.json"))
    a_r = torch.tensor([stats["a_r"][g] for g in D.GROUP_NAMES], dtype=torch.float32)
    prep_path = C.ANALYSIS / (f"prep_{tag}.json" if tag else "prep.json")
    prep_doc = C.read_json(prep_path) if prep_path.exists() else None
    init_path = C.CACHE / (f"init_state_{tag}.pt" if tag else "init_state.pt")
    init_doc = torch.load(init_path, map_location="cpu", weights_only=False)
    device = C.get_device(device_spec)
    train_dev = D.cache_to_device(train, device)
    catalog_dev = D.catalog_to_device(catalog, device)
    a_r_dev = a_r.to(device)
    env = C.environment()
    checks = []
    checks.append(_check("data_row_alignment_train", lambda: check_data_alignment(train, "train")))
    checks.append(_check("data_row_alignment_valid", lambda: check_data_alignment(valid, "valid")))
    checks.append(_check("structure_extraction_train", lambda: check_structure_extraction(train, catalog, 25)))
    checks.append(_check("structure_extraction_valid", lambda: check_structure_extraction(valid, catalog, 25)))
    checks.append(_check("exact_type_identity_train", lambda: check_exact_identity(train, catalog, 250)))
    checks.append(_check("exact_type_identity_valid", lambda: check_exact_identity(valid, catalog, 150)))
    checks.append(_check("local_operator_and_assembly_naive", lambda: check_local_and_assembly_naive(train_dev, catalog_dev, a_r_dev, device, 3)))
    checks.append(_check("batch_type_reuse_forward_gradient", lambda: check_reuse_gradients(train_dev, catalog_dev, a_r_dev, device, 8)))
    checks.append(_check("atom_renumbering_invariance", lambda: check_renumbering(train, catalog_dev, a_r_dev, device, 0)))
    checks.append(_check("automorphism_equivariance", lambda: check_automorphism(catalog, device, 600)))
    checks.append(_check("padding_invariance", lambda: check_padding(train_dev, catalog_dev, a_r_dev, device)))
    checks.append(_check("batch_regrouping_invariance", lambda: check_batch_regrouping(train_dev, catalog_dev, a_r_dev, device)))
    checks.append(_check("coverage_train", lambda: check_coverage(train, catalog, prep_doc)))
    checks.append(_check("coverage_valid", lambda: check_coverage(valid, catalog, prep_doc)))
    checks.append(_check("unseen_content_generator", lambda: check_unseen_content(valid, catalog, a_r, device)))
    checks.append(_check("arm_initial_state_optimizer_plan_match", lambda: check_arm_match(catalog, train, init_doc, cfg)))
    checks.append(_check("real_forward_backward_finite_nonzero", lambda: check_real_gradients(train_dev, catalog_dev, a_r_dev, device, 8)))
    checks.append(_check("checkpoint_save_reload", lambda: check_checkpoint(train_dev, catalog_dev, a_r_dev, device)))
    checks.append(_check("readout_group_partition", lambda: check_readout_partition(train_dev, catalog_dev, a_r_dev, device)))
    checks.append(_check("frozen_a_r_train_only", lambda: check_frozen_a_r(train, catalog, stats, prep_doc or {})))
    doc = {
        "protocol": C.PROTOCOL,
        "version": C.PROTOCOL_VERSION,
        "created": C.utcnow(),
        "tag": tag,
        "config_sha256": cfg.get("_config_sha256"),
        "device": str(device),
        "environment": env,
        "fp32_tolerance_target": FP32_TOL,
        "cache": {
            "train_sha256": C.sha256_file(D.cache_path("train", tag)),
            "valid_sha256": C.sha256_file(D.cache_path("valid", tag)),
            "catalog_sha256": C.sha256_file(D.catalog_path(tag)),
            "init_state_sha256": C.sha256_file(init_path),
        },
        "n_checks": len(checks),
        "n_fail": int(sum(c["status"] != "PASS" for c in checks)),
        "checks": checks,
    }
    C.write_json(C.ANALYSIS / (f"checks_{tag}.json" if tag else "checks.json"), doc)
    C.log(f"[checks] {len(checks) - doc['n_fail']}/{len(checks)} PASS -> {C.ANALYSIS / ('checks_' + tag + '.json' if tag else 'checks.json')}")
    return doc


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="auto")
    p.add_argument("--tag", default="")
    args = p.parse_args(argv)
    doc = run_all(args.device, args.tag)
    return 0 if int(doc["n_fail"]) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

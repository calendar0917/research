"""Correctness checks for the end-to-end local-response sufficiency round.

The checks are the ones required by the frozen protocol:

common
 1. data identity, no Official Test, 360-epoch batch-order hash;
 2. historical GX-EGO2 seed-0 initial state and ego geometry;
 3. physical-bond / root-row mapping;
 4. K=4 really has four local outputs and no 128-dimensional bypass;
 5. K=4 / K=128 share the nested orthonormal initialisation;
 6. all arms share the same encoder and reader initial states;
 7. disabled Global really is exact-zero and perturbing it has no effect;
 8. finite gradients and enabled paths update;
 9. root-only BatchNorm and physical-atom-shared dropout call path;
10. eval root state independent of batch companions;
11. historical GX-EGO2 readout reproduction;
12. Part A historical SN / SN-D metrics, predictions and initial states.

RAW-specific (must pass before RAW training)
 R1. actual node_proj / edge_proj input-width audit;
 R2. every non-whitelist column is exactly zero at the encoder input;
 R3. perturbing the deleted derived descriptors leaves RAW root states and
     predictions unchanged (and E4-CLEAN changes, so the test can detect it);
 R4. a controlled feature and topology change outside a root's ego leaves that
     root's eval state unchanged while an inside-ball change does move it;
 R5. an exact root-preserving labelled isomorphism (over the whitelist labels
     and topology) gives the same RAW root state;
 R6. no whole-graph descriptor bypass outside the masked reader Global block.

A failed check is an implementation error; the design is never relaxed.
"""

from __future__ import annotations

import copy
import time
import zlib
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import els_common as C
import els_part_b as PB

from edit_graph import LGraph  # noqa: E402  (repository exact labelled isomorphism)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _max_abs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 and b.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _valid_batch(b, device, n_graphs: int = 12, seed: int = 7) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(C.EXPECTED_SPLIT_SIZES["valid"], size=n_graphs, replace=False))
    return C.ST._to_device(C.SD.collate(b, "valid", rows), device)


def _array(x) -> np.ndarray:
    return x.detach().cpu().numpy()


def _block_slice(name: str) -> slice:
    lo, hi = C.BLOCKS[name]
    return slice(lo, hi)


def _write(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    C.write_json(C.ANALYSIS / name, payload)
    return payload


# ---------------------------------------------------------------------------
# 1. data identity / no Test
# ---------------------------------------------------------------------------


def check_data(b, part_a_cache) -> dict[str, Any]:
    cache_sha = C.sha256_file(C.ISOLATED_CACHE)
    with np.load(C.ISOLATED_CACHE, allow_pickle=False) as handle:
        keys = sorted(handle.files)
        split_names = [str(x) for x in np.asarray(handle["split_names"]).tolist()]
    test_keys = [k for k in keys if "test" in k.lower()]
    reasons: list[str] = []
    if cache_sha != C.EXPECTED_ISOLATED_SHA256:
        reasons.append("isolated cache sha256 mismatch")
    if tuple(split_names) != C.SPLITS:
        reasons.append(f"split names {split_names} != {C.SPLITS}")
    if test_keys:
        reasons.append(f"Test-like keys: {test_keys}")
    split_info: dict[str, Any] = {}
    for split in C.SPLITS:
        cache = b.caches[split]
        n_graphs = int(cache["n_molecules"])
        n_atoms = int(np.asarray(cache["atom_feat"]).shape[0])
        split_info[split] = {
            "n_graphs": n_graphs,
            "n_root_atoms": n_atoms,
            "row_id_sha256": C.sha256_array(np.asarray(cache["row_ids"]))
            if "row_ids" in cache else C.sha256_array(np.asarray(b.row_ids[split])),
            "atom_feat_width": int(np.asarray(cache["atom_feat"]).shape[1]),
            "atom_scalar_width": int(np.asarray(cache["atom_scalar"]).shape[1]),
            "bond_feat_width": int(np.asarray(cache["bond_feat"]).shape[1]),
            "global_width": int(np.asarray(cache["global"]).shape[1]),
        }
        if n_graphs != C.EXPECTED_SPLIT_SIZES[split]:
            reasons.append(f"{split} rows {n_graphs} != {C.EXPECTED_SPLIT_SIZES[split]}")
        if n_atoms != C.EXPECTED_ROOT_ATOMS[split]:
            reasons.append(f"{split} atoms {n_atoms} != {C.EXPECTED_ROOT_ATOMS[split]}")
    rng = np.random.default_rng(C.PART_B_SEED)
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    orders = [C.sha256_array(rng.permutation(rows)) for _ in range(C.PART_B_EPOCHS)]
    order_sha = C.sha256_json(orders)
    if order_sha != C.BATCH_ORDER_360:
        reasons.append("seed-0 360-epoch batch order does not reproduce 85582e73...")
    part_a = {}
    if part_a_cache is not None:
        for split in C.SPLITS:
            part_a[split] = {
                "n_graphs": int(part_a_cache.splits[split].n_graphs),
                "n_atoms": int(part_a_cache.splits[split].n_atoms),
                "root_sha256": C.sha256_array(part_a_cache.root(split)),
            }
            if part_a_cache.splits[split].n_graphs != C.EXPECTED_SPLIT_SIZES[split]:
                reasons.append(f"Part A cache {split} rows mismatch")
            if part_a_cache.splits[split].n_atoms != C.EXPECTED_ROOT_ATOMS[split]:
                reasons.append(f"Part A cache {split} atoms mismatch")
    return {
        "isolated_cache_sha256": cache_sha,
        "expected_isolated_sha256": C.EXPECTED_ISOLATED_SHA256,
        "split_names": split_names,
        "split_info": split_info,
        "part_a_cache": part_a,
        "part_a_cache_sha256": C.sha256_file(C.G.CACHE_PATH) if C.G.CACHE_PATH.is_file() else None,
        "test_like_keys": test_keys,
        "scaler": {"mean": b.scaler["mean"], "std": b.scaler["std"],
                   "fit_split": b.scaler.get("fit_split", "train")},
        "spec_hash": b.extra["spec_hash"],
        "norm_fingerprint": b.extra["norm_fingerprint"],
        "batch_order_360_sha256": order_sha,
        "batch_order_360_expected": C.BATCH_ORDER_360,
        "reasons": reasons,
        "test_accessed": False,
        "passes": not reasons,
    }


# ---------------------------------------------------------------------------
# 2. encoder initial state / geometry
# ---------------------------------------------------------------------------


def _bfs_ball(adj: Sequence[set[int]], root: int, radius: int) -> list[int]:
    seen = {int(root)}
    frontier = {int(root)}
    for _ in range(int(radius)):
        nxt: set[int] = set()
        for node in frontier:
            nxt |= adj[node]
        nxt -= seen
        seen |= nxt
        frontier = nxt
    return sorted(seen)


def check_encoder(b, models: Mapping[str, Any]) -> dict[str, Any]:
    model = models["E128"]
    init = PB.init_report(model)
    ckpt = torch.load(str(C.GX_CHECKPOINT), map_location="cpu", weights_only=False)
    hist = {k: tuple(v.shape) for k, v in ckpt["model_state"].items() if k.startswith("encoder.")}
    shapes = {f"encoder.{k}": tuple(v.shape) for k, v in PB.encoder_state(model).items()}
    shapes_match = shapes == hist
    # independent geometry audit on a few molecules of both splits
    geometry: dict[str, Any] = {}
    ok_geometry = True
    for split in C.SPLITS:
        items = model.ego.structures[split]
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        details = []
        for g in range(min(3, len(items))):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            idx = bond_index[b0:b1]
            adj = [set() for _ in range(a1 - a0)]
            for u, v in idx:
                adj[int(u)].add(int(v))
                adj[int(v)].add(int(u))
            me = items[g]
            balls_ok = True
            for root in range(a1 - a0):
                ball = _bfs_ball(adj, root, C.EGO_RADIUS)
                lo, hi = int(me.ego_node_ptr[root]), int(me.ego_node_ptr[root + 1])
                nodes = [int(x) for x in me.node_local[lo:hi]]
                if nodes != ball:
                    balls_ok = False
                if int(me.root_pos[root]) != ball.index(root):
                    balls_ok = False
                e0, e1 = int(me.ego_edge_ptr[root]), int(me.ego_edge_ptr[root + 1])
                bonds = sorted({int(me.edge_bond_local[i]) for i in range(e0, e1)})
                expected = sorted(int(b) for b in range(b1 - b0)
                                  if int(idx[b, 0]) in ball and int(idx[b, 1]) in ball)
                if bonds != expected:
                    balls_ok = False
            details.append({"row": g, "n_atoms": a1 - a0, "n_bonds": b1 - b0,
                            "balls_and_induced_edges_ok": balls_ok})
            ok_geometry = ok_geometry and balls_ok
        geometry[split] = details
    encoder_ok = bool(
        init["encoder_state_tensors_sha256"] == C.GX_ENCODER_INIT_SHA256
        and init["reader_state_without_mask_sha256"] == C.READER_INIT_SHA256
        and shapes_match and ok_geometry
    )
    return {
        "encoder_parameters": PB.parameter_report(model)["encoder_parameters"],
        "expected_encoder_parameters": C.GX_ENCODER_PARAMS,
        "encoder_init_state_sha256": init["encoder_state_tensors_sha256"],
        "expected_encoder_init_state_sha256": C.GX_ENCODER_INIT_SHA256,
        "reader_init_state_sha256": init["reader_state_without_mask_sha256"],
        "expected_reader_init_state_sha256": C.READER_INIT_SHA256,
        "encoder_shapes_match_checkpoint": shapes_match,
        "checkpoint_encoder_keys": len(hist),
        "geometry": geometry,
        "geometry_ok": ok_geometry,
        "node_input_width": C.NODE_INPUT_DIM,
        "edge_input_width": C.EDGE_INPUT_DIM,
        "node_proj_shape": list(PB.encoder_state(model)["node_proj.weight"].shape),
        "edge_proj_shape": list(PB.encoder_state(model)["edge_proj.weight"].shape),
        "ego_radius": C.EGO_RADIUS,
        "passes": bool(encoder_ok
                       and PB.parameter_report(model)["encoder_parameters"] == C.GX_ENCODER_PARAMS
                       and PB.encoder_state(model)["node_proj.weight"].shape[1] == C.NODE_INPUT_DIM
                       and PB.encoder_state(model)["edge_proj.weight"].shape[1] == C.EDGE_INPUT_DIM),
    }


# ---------------------------------------------------------------------------
# 3. physical-bond and root-row mapping
# ---------------------------------------------------------------------------


def check_mapping(b, model, device) -> dict[str, Any]:
    batch = _valid_batch(b, device, n_graphs=8, seed=11)
    ego = model.ego.build(batch["split_key"], batch["cache_rows"].cpu().numpy(),
                          batch["atom_feat"].device)
    n_atoms = int(ego.n_atoms)
    root_atom = _array(ego.node_atom[ego.root_rows])
    expected_atom = np.arange(n_atoms, dtype=np.int64)
    roots_ok = bool(np.array_equal(root_atom, expected_atom))
    directed = _array(C.CRM.directed_to_physical(batch))
    reference = _array(C.CRM.directed_to_physical_reference(batch))
    mapping_ok = bool(np.array_equal(directed, reference))
    in_range = bool(ego.edge_bond.numel() == 0 or (
        int(ego.edge_bond.min()) >= 0 and int(ego.edge_bond.max()) < int(batch["bond_feat"].shape[0])))
    # the induced ego edges must point at real physical bonds whose two
    # endpoints are the ego-node atoms of that message
    endpoints_ok = True
    node_atom = _array(ego.node_atom)
    edge_bond = _array(ego.edge_bond)
    src = _array(ego.edge_index[0])
    dst = _array(ego.edge_index[1])
    # per directed edge, the physical bond's cache-local endpoints equal the
    # two ego-node atoms (cache-local endpoint array is reconstructible from the
    # batch bond list).
    endpoints = _array(C.SD.collate(b, "valid", batch["cache_rows"].cpu().numpy())["bond_index"])
    bond_u = endpoints[:, 0]
    bond_v = endpoints[:, 1]
    for e in range(0, min(int(edge_bond.size), 20000)):
        b_ = int(edge_bond[e])
        a = int(node_atom[src[e]])
        c = int(node_atom[dst[e]])
        if not ((a == int(bond_u[b_]) and c == int(bond_v[b_]))
                or (a == int(bond_v[b_]) and c == int(bond_u[b_]))):
            endpoints_ok = False
            break
    return {
        "n_atoms": n_atoms,
        "n_egos": int(ego.n_egos),
        "root_rows_one_per_atom": roots_ok,
        "directed_to_physical_matches_reference": mapping_ok,
        "edge_bond_in_range": in_range,
        "edge_endpoints_match_physical_bonds": endpoints_ok,
        "passes": bool(roots_ok and mapping_ok and in_range and endpoints_ok),
    }


# ---------------------------------------------------------------------------
# 4. K=4 / K=128 bottleneck
# ---------------------------------------------------------------------------


def check_bottleneck(b, models, device) -> dict[str, Any]:
    batch = _valid_batch(b, device, n_graphs=8, seed=13)
    out: dict[str, Any] = {}
    ok = True
    for arm in ("E4", "RAW4"):
        model = models[arm]
        model.eval()
        with torch.no_grad():
            parts = model.parts(batch)
            h = parts["root_state"]
            z = parts["z"]
            rin = parts["reader_input"]
            w = model.bottleneck.weight.detach()
            expected = torch.nn.functional.linear(h, w)
            start = 0
            tail = rin[:, 4:]
            # null space: rows 4..127 of the orthonormal init matrix
            null = C.GM.null_space_basis(4).to(device)
            rng = np.random.default_rng(17)
            coef = torch.as_tensor(rng.standard_normal((null.shape[0], 1)), dtype=torch.float32, device=device)
            delta = (null.T @ coef).view(1, -1) * 10.0
            z0 = model.bottleneck(h)
            z1 = model.bottleneck(h + delta)
            # full prediction path before/after a null-space root-state move
            p0 = model.parts(batch)["pred_std"]
            h2 = h + delta
            z2 = model.bottleneck(h2)
            rin2 = C.GM.pad_to_hidden(z2)
            p2 = model.reader.parts(rin2, batch["atom_batch"], int(batch["n_graphs"]), batch)["pred_std"]
        entry = {
            "z_shape": list(z.shape),
            "k_is_4": int(z.shape[1]) == 4,
            "reader_input_width": int(rin.shape[1]),
            "leading_matches_projection": _max_abs(_array(rin[:, :4]), _array(expected)),
            "tail_is_exact_zero": bool((tail == 0).all().item()),
            "null_space_z_diff": _max_abs(_array(z1), _array(z0)),
            "null_space_pred_diff": _max_abs(_array(p2), _array(p0)),
            "w_singular_values": np.linalg.svd(_array(w), compute_uv=False).tolist(),
            "w_orthonormal_rows": _max_abs(_array(w @ w.T), np.eye(4)) <= 1e-5,
        }
        entry["passes"] = bool(entry["k_is_4"] and entry["reader_input_width"] == 128
                               and entry["leading_matches_projection"] <= 1e-6
                               and entry["tail_is_exact_zero"]
                               and entry["null_space_z_diff"] <= 1e-5
                               and entry["null_space_pred_diff"] <= 1e-4
                               and entry["w_orthonormal_rows"])
        ok = ok and entry["passes"]
        out[arm] = entry
    model = models["E128"]
    model.eval()
    with torch.no_grad():
        parts = model.parts(batch)
    w = _array(model.bottleneck.weight.detach())
    out["E128"] = {
        "z_shape": list(parts["z"].shape),
        "k_is_128": int(parts["z"].shape[1]) == 128,
        "reader_input_is_projection": bool(parts["reader_input"].data_ptr() == parts["z"].data_ptr()),
        "w_orthonormal": _max_abs(w @ w.T, np.eye(128)) <= 1e-4,
        "passes": bool(int(parts["z"].shape[1]) == 128
                       and _max_abs(w @ w.T, np.eye(128)) <= 1e-4),
    }
    ok = ok and out["E128"]["passes"]
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 5/6. nested initialisation and shared initial states
# ---------------------------------------------------------------------------


def check_initial_states(b, ego) -> dict[str, Any]:
    models = {arm: PB.build_arm(arm, b, ego) for arm in C.PART_B_ARMS}
    inits = {arm: PB.init_report(m) for arm, m in models.items()}
    params = {arm: PB.parameter_report(m) for arm, m in models.items()}
    w4 = models["E4"].bottleneck.weight.detach().cpu().numpy()
    w128 = models["E128"].bottleneck.weight.detach().cpu().numpy()
    ortho = C.GM.ortho_tensor().cpu().numpy()
    nested = bool(np.array_equal(w4, w128[:4]) and np.array_equal(w128, ortho))
    encoder_shared = all(inits[a]["encoder_state_tensors_sha256"]
                         == inits["E128"]["encoder_state_tensors_sha256"] for a in C.PART_B_ARMS)
    reader_shared = all(inits[a]["reader_named_parameters_sha256"]
                        == inits["E128"]["reader_named_parameters_sha256"] for a in C.PART_B_ARMS)
    raw_pair_equal = bool(
        np.array_equal(models["RAW4"].node_input_mask.cpu().numpy(),
                       models["RAW128"].node_input_mask.cpu().numpy())
        and np.array_equal(models["RAW4"].edge_input_mask.cpu().numpy(),
                           models["RAW128"].edge_input_mask.cpu().numpy())
        and inits["RAW4"]["encoder_state_tensors_sha256"]
        == inits["RAW128"]["encoder_state_tensors_sha256"]
        and PB.parameter_report(models["RAW4"])["reader_parameters"]
        == PB.parameter_report(models["RAW128"])["reader_parameters"])
    out = {
        "parameter_counts": {a: params[a]["n_parameters"] for a in C.PART_B_ARMS},
        "expected_parameter_counts": {
            a: C.GX_ENCODER_PARAMS + C.GX_READER_PARAMS + C.PART_B_SPEC[a]["k"] * C.HIDDEN
            for a in C.PART_B_ARMS
        },
        "encoder_init_hashes": {a: inits[a]["encoder_state_tensors_sha256"] for a in C.PART_B_ARMS},
        "reader_init_hashes": {a: inits[a]["reader_state_without_mask_sha256"] for a in C.PART_B_ARMS},
        "bottleneck_init_hashes": {a: inits[a]["bottleneck_sha256"] for a in C.PART_B_ARMS},
        "nested_orthonormal_init": nested,
        "encoder_shared": bool(encoder_shared),
        "reader_shared": bool(reader_shared),
        "raw_pair_input_and_init_equal": raw_pair_equal,
        "inputs": {a: PB.input_report(m) for a, m in models.items()},
    }
    out["passes"] = bool(
        nested and encoder_shared and reader_shared and raw_pair_equal
        and all(out["parameter_counts"][a] == out["expected_parameter_counts"][a]
                for a in C.PART_B_ARMS))
    return out


# ---------------------------------------------------------------------------
# 7. disabled Global exactness / invariance
# ---------------------------------------------------------------------------


def check_global(b, models, device) -> dict[str, Any]:
    batch = _valid_batch(b, device, n_graphs=12, seed=19)
    out: dict[str, Any] = {}
    ok = True
    for arm in C.PART_B_ARMS:
        model = models[arm]
        model.eval()
        with torch.no_grad():
            parts = model.parts(batch)
            z_reader = parts["reader_input"]  # local blocks only; global is inside reader
            reader_parts = model.reader.parts(parts["reader_input"], batch["atom_batch"],
                                              int(batch["n_graphs"]), batch)
            base = _array(model(batch))
            variants = {}
            for label, value in (("nan", None), ("zeros", 0.0), ("random", "random")):
                corrupted = dict(batch)
                if value == "random":
                    corrupted["global"] = torch.as_tensor(
                        np.random.default_rng(23).standard_normal(tuple(batch["global"].shape))
                        .astype(np.float32) * 10.0, device=device)
                elif value is None:
                    corrupted["global"] = torch.full_like(batch["global"], float("nan"))
                else:
                    corrupted["global"] = torch.zeros_like(batch["global"])
                with torch.no_grad():
                    pred = _array(model(corrupted))
                finite = bool(np.isfinite(pred).all())
                variants[label] = {"max_abs_diff": (_max_abs(pred, base) if finite else None),
                                   "finite": finite}
            global_zero = bool((reader_parts["z_reader"][:, slice(*C.BLOCKS["global"])] == 0).all().item())
            full = C.PART_B_SPEC[arm]["reader"] == "FULL"
        entry = {
            "reader": C.PART_B_SPEC[arm]["reader"],
            "global_block_exactly_zero_before_predictor": global_zero,
            "global_input_perturbation": variants,
        }
        if full:
            entry["passes"] = bool(entry["global_block_exactly_zero_before_predictor"] is False
                                   and variants["random"]["max_abs_diff"] > 1e-6)
            entry["invariance_expected"] = False
        else:
            entry["passes"] = bool(entry["global_block_exactly_zero_before_predictor"]
                                   and all(v["finite"] and v["max_abs_diff"] <= 1e-6
                                           for v in variants.values()))
            entry["invariance_expected"] = True
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 8. gradients / enabled paths
# ---------------------------------------------------------------------------


def check_gradients(b, models, device) -> dict[str, Any]:
    rows = np.arange(32, dtype=np.int64)
    batch = C.ST._to_device(C.SD.collate(b, "train", rows), device)
    target = torch.as_tensor(b.y_std["train"][rows], dtype=torch.float32, device=device)
    out: dict[str, Any] = {}
    ok = True
    for arm in C.PART_B_ARMS:
        model = models[arm]
        model.train()
        model.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters()}
        finite = all(g is None or bool(np.isfinite(_array(g)).all()) for g in grads.values())
        encoder_norms = {n: float(g.norm().item()) for n, g in grads.items()
                         if n.startswith("encoder.") and g is not None}
        reader_norms = {n: float(g.norm().item()) for n, g in grads.items()
                        if n.startswith("reader.") and g is not None}
        bottleneck_norm = float(grads["bottleneck.weight"].norm().item())
        q_norms = {n: (float(g.norm().item()) if g is not None else 0.0)
                   for n, g in grads.items() if n.startswith("reader.q.")}
        enabled_reader = list(reader_norms)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1e-2)
        changed = {n: float((p.detach() - before[n]).abs().max().item())
                   for n, p in model.named_parameters()}
        encoder_changed = [n for n in changed if n.startswith("encoder.")]
        entry = {
            "loss": float(loss.item()),
            "all_gradients_finite": bool(finite),
            "encoder_grad_norms_nonzero": bool(encoder_norms
                                               and all(v > 0 for v in encoder_norms.values())),
            "bottleneck_grad_norm": bottleneck_norm,
            "reader_enabled_grad_norms_nonzero": bool(
                enabled_reader and all(reader_norms[n] > 0 for n in enabled_reader)),
            "q_grad_norm": float(sum(q_norms.values())),
            "encoder_updated_tensor_fraction": (
                float(sum(1 for n in encoder_changed if changed[n] > 0)) / max(len(encoder_changed), 1)),
            "encoder_any_updated": any(changed[n] > 0 for n in encoder_changed),
            "bottleneck_updated": changed["bottleneck.weight"] > 0,
            "reader_enabled_updated": all(changed[n] > 0 for n in enabled_reader),
        }
        entry["passes"] = bool(
            finite and entry["encoder_grad_norms_nonzero"]
            and bottleneck_norm > 0 and entry["reader_enabled_grad_norms_nonzero"]
            and entry["encoder_any_updated"] and entry["bottleneck_updated"]
            and entry["reader_enabled_updated"])
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 9. root-only BN / shared dropout call path
# ---------------------------------------------------------------------------


def check_bn_dropout(b, models, device) -> dict[str, Any]:
    # direct test of the inherited root-row BatchNorm
    rows = np.array([0, 2, 5, 7, 11], dtype=np.int64)
    x = torch.randn((19, 128), device=device)
    bn = torch.nn.BatchNorm1d(128).to(device)
    bn.train()
    mean_before = bn.running_mean.detach().clone()
    out = C.SE.root_batch_norm(bn, x, torch.as_tensor(rows, device=device))
    sample = x.index_select(0, torch.as_tensor(rows, device=device))
    manual = (x - sample.mean(0)) * torch.rsqrt(sample.var(0, unbiased=False) + bn.eps)
    bn_direct = {
        "max_abs_diff_vs_root_row_formula": _max_abs(_array(out), _array(manual)),
        "running_mean_equals_root_mean": _max_abs(_array(bn.running_mean),
                                                   _array(0.9 * mean_before + 0.1 * sample.mean(0))),
        "uses_root_rows_only": True,
    }
    # call-path audit: record bn_rows and mask shapes during a real forward
    model = models["E128"]
    model.train()
    batch = _valid_batch(b, device, n_graphs=4, seed=29)
    records: list[dict[str, Any]] = []
    original = C.SE.gine_layer

    def recorder(trunk, layer, h, edge_index, edge_attr, *, bn_rows, mask):
        records.append({
            "layer": int(layer),
            "bn_rows_shape": None if bn_rows is None else list(bn_rows.shape),
            "mask_shape": None if mask is None else list(mask.shape),
            "rows_unique": None if bn_rows is None else int(torch.unique(bn_rows).numel()),
            "rows_count": None if bn_rows is None else int(bn_rows.numel()),
        })
        return original(trunk, layer, h, edge_index, edge_attr, bn_rows=bn_rows, mask=mask)

    C.SE.gine_layer = recorder
    try:
        with torch.no_grad():
            model(batch)
    finally:
        C.SE.gine_layer = original
    n_atoms = int(batch["atom_feat"].shape[0])
    call_path_ok = bool(
        len(records) == 5
        and all(r["bn_rows_shape"] == [n_atoms] for r in records)
        and all(r["rows_unique"] == n_atoms for r in records)
        and all(r["mask_shape"] is not None and r["mask_shape"][1] == 128 for r in records))
    # dropout: one mask per physical atom, shared by all copies
    model.train()
    masks = model.draw_masks(n_atoms, device)
    ego = model.ego.build(batch["split_key"], batch["cache_rows"].cpu().numpy(), device)
    expanded = masks[0].index_select(0, ego.node_atom)
    shared = True
    order = np.argsort(_array(ego.node_atom), kind="stable")
    atom_ids = _array(ego.node_atom)[order]
    expanded_np = _array(expanded)[order]
    start = 0
    while start < atom_ids.size:
        end = start + 1
        while end < atom_ids.size and atom_ids[end] == atom_ids[start]:
            end += 1
        if end - start > 1 and not np.array_equal(expanded_np[start:end],
                                                  np.repeat(expanded_np[start:start + 1], end - start, 0)):
            shared = False
            break
        start = end
    keep = 1.0 - float(model.encoder.drop.p)
    return {
        "root_batch_norm": bn_direct,
        "call_path": records,
        "call_path_uses_root_rows_and_expanded_masks": call_path_ok,
        "dropout_probability": float(model.encoder.drop.p),
        "dropout_inverted_scale": keep,
        "n_layers": len(records),
        "masks_shared_across_ego_copies": bool(shared),
        "passes": bool(bn_direct["max_abs_diff_vs_root_row_formula"] <= 1e-6
                       and bn_direct["running_mean_equals_root_mean"] <= 1e-6
                       and call_path_ok and abs(keep - 0.9) <= 1e-6 and shared),
    }


# ---------------------------------------------------------------------------
# 10. eval root-state independence
# ---------------------------------------------------------------------------


def check_eval_independence(b, models, device) -> dict[str, Any]:
    model = models["E128"]
    model.eval()
    base_rows = np.array([0, 1, 2], dtype=np.int64)
    other_rows = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    batch_a = C.ST._to_device(C.SD.collate(b, "valid", base_rows), device)
    batch_b = C.ST._to_device(C.SD.collate(b, "valid", np.concatenate([base_rows, other_rows])), device)
    with torch.no_grad():
        h_a = model.encode(batch_a)
        h_b = model.encode(batch_b)
        pred_a = model(batch_a)
        pred_b = model(batch_b)[:base_rows.size]
    n_base = int(batch_a["atom_feat"].shape[0])
    return {
        "root_state_max_abs_diff": _max_abs(_array(h_b[:n_base]), _array(h_a)),
        "prediction_max_abs_diff": _max_abs(_array(pred_b), _array(pred_a)),
        "batch_sizes": [int(batch_a["n_graphs"]), int(batch_b["n_graphs"])],
        "root_state_tolerance": 1e-5,
        "note": ("comparison is on the eval root state (the protocol's locality "
                 "object); the small prediction difference is float32 summation-order "
                 "reassociation of the readout over a different batch"),
        "passes": bool(_max_abs(_array(h_b[:n_base]), _array(h_a)) <= 1e-5),
    }


# ---------------------------------------------------------------------------
# 11. historical GX-EGO2 reproduction
# ---------------------------------------------------------------------------


def check_gx_history(b, ego, device) -> dict[str, Any]:
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, 0)
    reader = C.CRM.build_reader(b.norm, 0)
    arm = C.SE.GxEgo2Arm(trunk, reader, ego)
    ckpt = torch.load(str(C.GX_CHECKPOINT), map_location="cpu", weights_only=False)
    missing = set(arm.state_dict()) - set(ckpt["model_state"])
    extra = set(ckpt["model_state"]) - set(arm.state_dict())
    if missing or extra:
        raise RuntimeError(f"GX checkpoint key mismatch missing={sorted(missing)} extra={sorted(extra)}")
    arm.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()}, strict=True)
    arm.to(device).eval()
    out = C.ST.evaluate(arm, b, "valid", device)
    stored_path = C.SEB_RESULTS / "GX_EGO2_s0/final_predictions.npz"
    with np.load(stored_path, allow_pickle=False) as handle:
        stored = {k: np.asarray(handle[k]) for k in handle.files}
    max_pred_diff = _max_abs(out["pred_raw"], stored["valid_pred_raw"])
    row_ok = bool(np.array_equal(out["row_ids"], stored["valid_row_id"].astype(np.int64)))
    return {
        "checkpoint": str(C.GX_CHECKPOINT.relative_to(C.REPO)),
        "final_valid_rmse": float(out["rmse_raw"]),
        "historical_final_valid_rmse": C.GX_HISTORY["final"],
        "abs_diff_vs_history": abs(float(out["rmse_raw"]) - C.GX_HISTORY["final"]),
        "max_abs_pred_raw_diff_vs_stored": max_pred_diff,
        "row_id_identical": row_ok,
        "passes": bool(abs(float(out["rmse_raw"]) - C.GX_HISTORY["final"]) <= 1e-6
                       and max_pred_diff <= 1e-4 and row_ok),
    }


# ---------------------------------------------------------------------------
# RAW checks
# ---------------------------------------------------------------------------


def _capture_inputs(model, batch) -> dict[str, np.ndarray]:
    captured: dict[str, np.ndarray] = {}

    def hook_node(module, args):
        captured["node"] = _array(args[0])

    def hook_edge(module, args):
        captured["edge"] = _array(args[0])

    h1 = model.encoder.node_proj.register_forward_pre_hook(hook_node)
    h2 = model.encoder.edge_proj.register_forward_pre_hook(hook_edge)
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            model(batch)
    finally:
        h1.remove()
        h2.remove()
        model.train(was)
    return captured


def _corrupt_masked_descriptors(batch, *, seed: int = 31) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    out = dict(batch)
    node = C.node_input_mask("RAW")
    edge = C.edge_input_mask("RAW")
    atom_feat = batch["atom_feat"].clone()
    scalar = batch["atom_scalar"].clone()
    bond_feat = batch["bond_feat"].clone()
    af = _array(atom_feat)
    sc = _array(scalar)
    bf = _array(bond_feat)
    af[:, ~node[:51]] = rng.standard_normal((af.shape[0], int((~node[:51]).sum()))) * 50.0
    sc[:, ~node[51:]] = rng.standard_normal((sc.shape[0], int((~node[51:]).sum()))) * 50.0
    bf[:, ~edge] = rng.standard_normal((bf.shape[0], int((~edge).sum()))) * 50.0
    out["atom_feat"] = torch.as_tensor(af.astype(np.float32), device=atom_feat.device)
    out["atom_scalar"] = torch.as_tensor(sc.astype(np.float32), device=scalar.device)
    out["bond_feat"] = torch.as_tensor(bf.astype(np.float32), device=bond_feat.device)
    return out


def _state_and_pred(model, batch, ego_index=None):
    model.eval()
    with torch.no_grad():
        parts = model.parts(batch, ego_index=ego_index)
        return _array(parts["root_state"]), _array(parts["pred_std"])


def check_raw_inputs(b, models, device) -> dict[str, Any]:
    audit = {
        "feature_spec": b.spec.name,
        "spec_hash": b.extra["spec_hash"],
        "rows": C.input_audit_rows(b.spec),
    }
    batch = _valid_batch(b, device, n_graphs=8, seed=37)
    raw = models["RAW4"]
    clean = models["E4-CLEAN"]
    raw_capture = _capture_inputs(raw, batch)
    clean_capture = _capture_inputs(clean, batch)
    node_mask = C.node_input_mask("RAW")
    edge_mask = C.edge_input_mask("RAW")
    node_ok = bool(np.all(raw_capture["node"][:, ~node_mask] == 0.0))
    edge_ok = bool(np.all(raw_capture["edge"][:, ~edge_mask] == 0.0))
    enabled_node_nonzero = bool(np.any(raw_capture["node"][:, node_mask] != 0.0))
    enabled_edge_nonzero = bool(np.any(raw_capture["edge"][:, edge_mask] != 0.0))
    clean_masked_nonzero = bool(np.any(clean_capture["node"][:, ~node_mask] != 0.0)
                                and np.any(clean_capture["edge"][:, ~edge_mask] != 0.0))
    corrupted = _corrupt_masked_descriptors(batch)
    h0, p0 = _state_and_pred(raw, batch)
    h1, p1 = _state_and_pred(raw, corrupted)
    ch0, cp0 = _state_and_pred(clean, batch)
    ch1, cp1 = _state_and_pred(clean, corrupted)
    return {
        "audit": audit,
        "actual_node_proj_in_features": int(raw.encoder.node_proj.in_features),
        "actual_edge_proj_in_features": int(raw.encoder.edge_proj.in_features),
        "node_whitelist_columns": int(node_mask.sum()),
        "edge_whitelist_columns": int(edge_mask.sum()),
        "non_whitelist_node_columns_exactly_zero": node_ok,
        "non_whitelist_edge_columns_exactly_zero": edge_ok,
        "enabled_node_columns_nonzero": enabled_node_nonzero,
        "enabled_edge_columns_nonzero": enabled_edge_nonzero,
        "deleted_descriptor_randomisation": {
            "raw_root_state_max_abs_diff": _max_abs(h1, h0),
            "raw_prediction_max_abs_diff": _max_abs(p1, p0),
            "clean_root_state_max_abs_diff": _max_abs(ch1, ch0),
            "clean_prediction_max_abs_diff": _max_abs(cp1, cp0),
        },
        "clean_masked_columns_nonzero_so_test_detects": clean_masked_nonzero,
        "passes": bool(
            raw.encoder.node_proj.in_features == C.NODE_INPUT_DIM
            and raw.encoder.edge_proj.in_features == C.EDGE_INPUT_DIM
            and node_ok and edge_ok and enabled_node_nonzero and enabled_edge_nonzero
            and clean_masked_nonzero
            and _max_abs(h1, h0) <= 1e-6 and _max_abs(p1, p0) <= 1e-6
            and _max_abs(ch1, ch0) > 1e-6),
    }


def _single_molecule_case(b, row: int, root: int) -> dict[str, Any]:
    """Construct an original/modified single-molecule ego pair around ``root``."""
    cache = b.caches["valid"]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
    b0, b1 = int(bond_ptr[row]), int(bond_ptr[row + 1])
    idx = bond_index[b0:b1].copy()
    n = a1 - a0
    adj = [set() for _ in range(n)]
    for u, v in idx:
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    dist = [-1] * n
    dist[int(root)] = 0
    frontier = [int(root)]
    for d in range(1, C.EGO_RADIUS + 1):
        nxt = []
        for u in frontier:
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = d
                    nxt.append(v)
        frontier = nxt
    ball = [i for i, d in enumerate(dist) if 0 <= d <= C.EGO_RADIUS]
    outside = [i for i, d in enumerate(dist) if d < 0 or d > C.EGO_RADIUS]
    if len(outside) < 2:
        return {"status": "no_outside_pair"}
    # choose an outside pair that does not already share a bond
    pair = None
    for i in outside:
        for j in outside:
            if i < j and j not in adj[i]:
                pair = (i, j)
                break
        if pair:
            break
    if pair is None:
        return {"status": "no_nonbonded_outside_pair"}
    u, v = pair
    modified_idx = np.concatenate([idx, np.asarray([[u, v]], dtype=np.int64)], axis=0)
    me_orig = C.SE.build_molecule_ego(idx[:, 0], idx[:, 1], n, C.EGO_RADIUS)
    me_mod = C.SE.build_molecule_ego(modified_idx[:, 0], modified_idx[:, 1], n, C.EGO_RADIUS)
    return {
        "status": "ok", "row": int(row), "root": int(root), "n_atoms": n,
        "ball": ball, "outside": outside, "added_bond": [int(u), int(v)],
        "me_orig": me_orig, "me_mod": me_mod, "a0": a0, "b0": b0,
        "idx": idx, "modified_idx": modified_idx, "distance": dist,
    }


def check_raw_locality(b, model, device) -> dict[str, Any]:
    """Outside-ego feature+topology change leaves the target root unchanged."""
    cache = b.caches["valid"]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    # find a valid molecule with a usable outside pair
    case = {"status": "no_case"}
    for row in range(0, min(60, int(cache["n_molecules"]))):
        c = _single_molecule_case(b, row, 0)
        if c.get("status") == "ok":
            case = c
            break
    if case.get("status") != "ok":
        return {"status": "NO_CASE", "passes": False}
    row = case["row"]
    a0 = case["a0"]
    b0 = case["b0"]
    idx = case["idx"]
    n = case["n_atoms"]
    root = case["root"]
    # single-molecule collate: original and modified bond list
    batch = C.ST._to_device(C.SD.collate(b, "valid", np.asarray([row], dtype=np.int64)), device)
    batch = dict(batch)
    batch["n_graphs"] = 1
    # modified bond features: original rows + one plausible SINGLE bond row
    single = np.zeros((1, C.EDGE_INPUT_DIM), dtype=np.float32)
    single[0, 0] = 1.0
    bf_mod = torch.cat([batch["bond_feat"], torch.as_tensor(single, device=device)], dim=0)
    # change an outside atom's label and the outside topology
    af_mod = batch["atom_feat"].clone()
    af_np = _array(af_mod)
    outside_atom = int(case["outside"][0])
    af_np[outside_atom, :16] = 0.0
    af_np[outside_atom, 0] = 1.0  # different atom_type one-hot (B)
    af_mod = torch.as_tensor(af_np.astype(np.float32), device=device)
    batch_mod = dict(batch)
    batch_mod["atom_feat"] = af_mod
    batch_mod["bond_feat"] = bf_mod
    orig_index = C.SE.EgoIndex({"valid": [case["me_orig"]]}, row_map={row: 0})
    mod_index = C.SE.EgoIndex({"valid": [case["me_mod"]]}, row_map={row: 0})
    h0, p0 = _state_and_pred(model, batch, orig_index)
    h1, p1 = _state_and_pred(model, batch_mod, mod_index)
    # inside-ball control: change the root atom's element
    af_in = batch["atom_feat"].clone()
    af_in_np = _array(af_in)
    af_in_np[root, :16] = 0.0
    af_in_np[root, 0] = 1.0
    batch_in = dict(batch)
    batch_in["atom_feat"] = torch.as_tensor(af_in_np.astype(np.float32), device=device)
    h2, _ = _state_and_pred(model, batch_in, orig_index)
    # verify the target ego is exactly unchanged by the intervention
    same_ball = case["me_orig"].node_local[case["me_orig"].ego_node_ptr[root]:
                                            case["me_orig"].ego_node_ptr[root + 1]].tolist() == \
                case["me_mod"].node_local[case["me_mod"].ego_node_ptr[root]:
                                          case["me_mod"].ego_node_ptr[root + 1]].tolist()
    e0, e1 = int(case["me_orig"].ego_edge_ptr[root]), int(case["me_orig"].ego_edge_ptr[root + 1])
    f0, f1 = int(case["me_mod"].ego_edge_ptr[root]), int(case["me_mod"].ego_edge_ptr[root + 1])
    same_edges = sorted(case["me_orig"].edge_bond_local[e0:e1].tolist()) == \
                 sorted(case["me_mod"].edge_bond_local[f0:f1].tolist())
    return {
        "case": {"row": row, "root": root, "n_atoms": n,
                 "added_outside_bond": case["added_bond"],
                 "changed_outside_atom": outside_atom,
                 "same_ball": bool(same_ball), "same_induced_bonds": bool(same_edges)},
        "outside_change_root_state_max_abs_diff": float(np.max(np.abs(h1[root] - h0[root]))),
        "outside_change_whole_molecule_pred_diff": _max_abs(p1, p0),
        "inside_ball_root_state_max_abs_diff": float(np.max(np.abs(h2[root] - h0[root]))),
        "passes": bool(same_ball and same_edges
                       and np.max(np.abs(h1[root] - h0[root])) <= 1e-6
                       and np.max(np.abs(h2[root] - h0[root])) > 1e-6),
    }


# -- exact whitelist isomorphism --------------------------------------------


def _crc64(payload: bytes) -> int:
    return int(zlib.crc32(b"a" + payload)) | (int(zlib.crc32(b"b" + payload)) << 32)


def _wl_key(labels: Sequence[Any], adjacency: Sequence[Sequence[tuple[int, int]]],
            root: int, rounds: int = 4) -> int:
    sig = [_crc64(("R" if i == root else "N").encode() + str(labels[i]).encode())
           for i in range(len(labels))]
    for _ in range(int(rounds)):
        new = []
        for v in range(len(labels)):
            pairs = sorted((lab, sig[w]) for lab, w in adjacency[v])
            parts = [str(sig[v])] + [f"{lab}:{value}" for lab, value in pairs]
            new.append(_crc64("|".join(parts).encode()))
        if len(set(new)) == len(set(sig)):
            break
        sig = new
    return _crc64(";".join(str(x) for x in sorted(sig)).encode())


def _white_ego(cache, spec, me, atom, a0: int, b0: int) -> dict[str, Any]:
    lo, hi = int(me.ego_node_ptr[atom]), int(me.ego_node_ptr[atom + 1])
    nodes = [int(x) for x in me.node_local[lo:hi]]
    root = int(me.root_pos[atom])
    e0, e1 = int(me.ego_edge_ptr[atom]), int(me.ego_edge_ptr[atom + 1])
    bonds = {}
    for i in range(e0, e1):
        key = tuple(sorted((int(me.edge_pos_src[i]), int(me.edge_pos_dst[i]))))
        bonds[key] = int(me.edge_bond_local[i])
    labels = []
    feat = np.asarray(cache["atom_feat"])
    atom_type = np.asarray(cache["atom_type"])
    bond_type = np.asarray(cache["bond_type"])
    metadata = spec.atom_type_metadata
    for j, local in enumerate(nodes):
        gid = a0 + int(local)
        t = int(atom_type[gid])
        md = metadata[t]
        element = md.get("element")
        element = "UNK" if element is None else str(element)
        aromatic = bool(md.get("aromatic", False))
        charge = int(np.argmax(feat[gid, 16:22]))
        hydrogen = int(np.argmax(feat[gid, 22:28]))
        labels.append((element, aromatic, charge, hydrogen, j == root))
    edges = [(u, v, int(bond_type[b0 + bl])) for (u, v), bl in sorted(bonds.items())]
    adjacency: list[list[tuple[int, int]]] = [[] for _ in nodes]
    for u, v, lab in edges:
        adjacency[u].append((lab, v))
        adjacency[v].append((lab, u))
    return {"nodes": nodes, "root": root, "labels": labels, "edges": edges,
            "adjacency": adjacency, "key": _wl_key(labels, adjacency, root)}


def check_raw_isomorphism(b, model, device) -> dict[str, Any]:
    """Exact root-preserving isomorphic whitelist egos give equal RAW states."""
    cache = b.caches["train"]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    # bounded search over the first molecules of Train
    entries: list[dict[str, Any]] = []
    me_by_row: dict[int, Any] = {}
    limit = min(220, int(cache["n_molecules"]))
    for row in range(limit):
        a0, a1 = int(atom_ptr[row]), int(atom_ptr[row + 1])
        b0, b1 = int(bond_ptr[row]), int(bond_ptr[row + 1])
        idx = bond_index[b0:b1]
        me = C.SE.build_molecule_ego(idx[:, 0], idx[:, 1], a1 - a0, C.EGO_RADIUS)
        me_by_row[row] = me
        for atom in range(a1 - a0):
            w = _white_ego(cache, b.spec, me, atom, a0, b0)
            entries.append({"row": row, "atom": atom, "key": w["key"], "white": w})
    groups: dict[int, list[dict[str, Any]]] = {}
    for e in entries:
        groups.setdefault(e["key"], []).append(e)
    pair = None
    for key, group in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(group) < 2:
            continue
        for i in range(min(len(group), 8)):
            for j in range(i + 1, min(len(group), 8)):
                a = group[i]
                g = group[j]
                if a["row"] == g["row"] and a["atom"] == g["atom"]:
                    continue
                ga = LGraph(a["white"]["labels"], a["white"]["edges"])
                gb = LGraph(g["white"]["labels"], g["white"]["edges"])
                maps, truncated = ga.find_isomorphisms(gb, cap=2048)
                # root-preserving map (root flag is part of the label)
                good = [m for m in maps if int(m[a["white"]["root"]]) == int(g["white"]["root"])]
                if good:
                    candidate = {"a": a, "g": g, "n_isomorphisms": len(maps),
                                 "root_bijection": int(good[0][a["white"]["root"]]),
                                 "truncated": bool(truncated)}
                    if a["row"] != g["row"]:
                        pair = candidate
                        break
                    if pair is None:
                        pair = candidate
            if pair is not None and pair["a"]["row"] != pair["g"]["row"]:
                break
        if pair is not None and pair["a"]["row"] != pair["g"]["row"]:
            break
    if pair is None:
        return {"status": "NO_ISOMORPHIC_PAIR_FOUND", "n_molecules_scanned": limit,
                "n_atoms": len(entries), "passes": False}
    a = pair["a"]
    g = pair["g"]
    rows = sorted({a["row"], g["row"]})
    sub = C.SE.EgoIndex.subset(b, "train", rows, radius=C.EGO_RADIUS)
    batch = C.ST._to_device(C.SD.collate(b, "train", np.asarray(rows, dtype=np.int64)), device)
    batch["n_graphs"] = len(rows)
    h, _ = _state_and_pred(model, batch, sub)
    # locate the root rows of the two atoms in the two-molecule batch
    pos = {r: i for i, r in enumerate(rows)}
    atom_ptr = np.asarray(b.caches["train"]["atom_ptr"], dtype=np.int64)
    atom_off = np.cumsum([0] + [int(atom_ptr[r + 1]) - int(atom_ptr[r]) for r in rows])
    row_a = int(atom_off[pos[a["row"]]] + a["atom"])
    row_g = int(atom_off[pos[g["row"]]] + g["atom"])
    diff = float(np.max(np.abs(h[row_a] - h[row_g])))
    # repeat-call noise
    h2, _ = _state_and_pred(model, batch, sub)
    noise = float(np.max(np.abs(h2 - h)))
    tol = max(1e-6, 10.0 * noise)
    return {
        "status": "ok",
        "n_molecules_scanned": limit,
        "n_atoms": len(entries),
        "n_candidate_groups": len(groups),
        "pair": {"a": [a["row"], a["atom"]], "g": [g["row"], g["atom"]],
                 "n_candidate_isomorphisms": pair["n_isomorphisms"],
                 "root_bijection": pair["root_bijection"],
                 "truncated": pair["truncated"]},
        "root_state_max_abs_diff": diff,
        "repeat_call_noise": noise,
        "tolerance": tol,
        "passes": bool(diff <= tol),
    }


def check_raw_no_global_bypass(b, models, device) -> dict[str, Any]:
    model = models["RAW4"]
    batch = _valid_batch(b, device, n_graphs=6, seed=41)
    model.eval()
    with torch.no_grad():
        base = _array(model(batch))
        corrupted = dict(batch)
        corrupted["global"] = torch.full_like(batch["global"], float("nan"))
        nan_pred = _array(model(corrupted))
        h, _ = _state_and_pred(model, batch)
        # encoder alone must not read the global tensor
        h2 = _array(model.encode(corrupted))
    with torch.no_grad():
        parts = model.parts(batch)
        reader_input = model.reader.parts(parts["reader_input"], batch["atom_batch"],
                                          int(batch["n_graphs"]), batch)["z_reader"]
    global_cols = slice(*C.BLOCKS["global"])
    return {
        "prediction_nan_global_max_abs_diff": _max_abs(nan_pred, base),
        "encoder_root_state_nan_global_max_abs_diff": _max_abs(h2, h),
        "reader_global_block_exactly_zero": bool((reader_input[:, global_cols] == 0).all().item()),
        "other_graph_level_inputs": [],
        "note": "the encoder path reads only atom_feat/atom_scalar/bond_feat/topology; "
                "the only graph-level tensor reaches the reader Global block, which is masked",
        "passes": bool(_max_abs(nan_pred, base) <= 1e-6
                       and _max_abs(h2, h) <= 1e-6
                       and (reader_input[:, global_cols] == 0).all().item()),
    }


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def build_models(b, ego) -> dict[str, Any]:
    return {arm: PB.build_arm(arm, b, ego) for arm in C.PART_B_ARMS}


def run_checks(b, ego, device, *, models: Mapping[str, Any] | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    models = dict(models) if models is not None else build_models(b, ego)
    part_a_cache = C.GC.RootCache(C.GC.load_cache()) if C.G.CACHE_PATH.is_file() else None
    results: dict[str, Any] = {}
    results["1_data"] = check_data(b, part_a_cache)
    results["2_encoder"] = check_encoder(b, models)
    results["3_mapping"] = check_mapping(b, models["E128"], device)
    results["4_bottleneck"] = check_bottleneck(b, models, device)
    results["5_initial_states"] = check_initial_states(b, ego)
    # rebuild models after the initial-state audit so later checks use the
    # canonical arm objects again
    results["7_global"] = check_global(b, models, device)
    results["8_gradients"] = check_gradients(b, models, device)
    results["9_bn_dropout"] = check_bn_dropout(b, models, device)
    results["10_eval_independence"] = check_eval_independence(b, models, device)
    results["11_gx_history"] = check_gx_history(b, ego, device)
    import els_part_a
    results["12_part_a_reference"] = els_part_a.historical_reference(b, part_a_cache, device)
    results["raw"] = {
        "R1_R2_inputs": check_raw_inputs(b, models, device),
        "R4_locality": check_raw_locality(b, models["RAW4"], device),
        "R5_isomorphism": check_raw_isomorphism(b, models["RAW4"], device),
        "R6_no_global_bypass": check_raw_no_global_bypass(b, models, device),
    }
    group_passes = {
        "1_data": results["1_data"]["passes"],
        "2_encoder": results["2_encoder"]["passes"],
        "3_mapping": results["3_mapping"]["passes"],
        "4_bottleneck": results["4_bottleneck"]["passes"],
        "5_initial_states": results["5_initial_states"]["passes"],
        "7_global": results["7_global"]["passes"],
        "8_gradients": results["8_gradients"]["passes"],
        "9_bn_dropout": results["9_bn_dropout"]["passes"],
        "10_eval_independence": results["10_eval_independence"]["passes"],
        "11_gx_history": results["11_gx_history"]["passes"],
        "12_part_a_reference": results["12_part_a_reference"]["passes"],
    }
    for key, value in results["raw"].items():
        group_passes[f"raw_{key}"] = value["passes"]
    results["group_passes"] = group_passes
    results["passes"] = bool(all(group_passes.values()))
    results["seconds"] = time.perf_counter() - t0
    results["created_at"] = C.utcnow()
    results["test_accessed"] = False
    _write("checks_pretrain.json", results)
    C.write_json(C.ANALYSIS / "checks_summary_pretrain.json", {
        "group_passes": group_passes, "passes": results["passes"],
        "seconds": results["seconds"], "created_at": results["created_at"],
    })
    C.log(f"checks: {sum(group_passes.values())}/{len(group_passes)} groups PASS "
          f"({results['seconds']:.1f}s)")
    return results


def run_post(b, ego, device) -> dict[str, Any]:
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    results["replay"] = PB.replay_checkpoints(b, ego, device)
    raw_models = {
        "RAW4": PB.build_arm("RAW4", b, ego).to(device),
        "RAW128": PB.build_arm("RAW128", b, ego).to(device),
    }
    for arm in ("RAW4", "RAW128"):
        PB.load_checkpoint(raw_models[arm], C.RESULTS / arm / "checkpoint_final.pt")
        raw_models[arm].eval()
    raw: dict[str, Any] = {}
    for arm in ("RAW4", "RAW128"):
        batch = _valid_batch(b, device, n_graphs=8, seed=43)
        h0, p0 = _state_and_pred(raw_models[arm], batch)
        h1, p1 = _state_and_pred(raw_models[arm], _corrupt_masked_descriptors(batch))
        raw[arm] = {
            "deleted_descriptor_root_state_max_abs_diff": _max_abs(h1, h0),
            "deleted_descriptor_prediction_max_abs_diff": _max_abs(p1, p0),
            "passes": bool(_max_abs(h1, h0) <= 1e-6 and _max_abs(p1, p0) <= 1e-6),
        }
        corrupted = dict(batch)
        corrupted["global"] = torch.full_like(batch["global"], float("nan"))
        with torch.no_grad():
            pred_nan = _array(raw_models[arm](corrupted))
        raw[arm]["global_nan_prediction_max_abs_diff"] = _max_abs(pred_nan, p0)
        raw[arm]["passes"] = bool(raw[arm]["passes"]
                                 and raw[arm]["global_nan_prediction_max_abs_diff"] <= 1e-6)
    results["raw_post"] = raw
    group_passes = {
        "replay": results["replay"]["passes"],
        "raw_post": all(v["passes"] for v in raw.values()),
    }
    results["group_passes"] = group_passes
    results["passes"] = bool(all(group_passes.values()))
    results["seconds"] = time.perf_counter() - t0
    results["created_at"] = C.utcnow()
    _write("checks_post.json", results)
    C.log(f"post checks: {sum(group_passes.values())}/{len(group_passes)} groups PASS "
          f"({results['seconds']:.1f}s)")
    return results

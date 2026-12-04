"""Correctness checks for the local-computation / scope diagnostic round.

Pre-training groups (all must pass before any formal unit starts):

 1 data identity, Train/Valid isolation, no Official Test, seed-1 batch order
 2 shared seed-1 encoder / reader / projection initial states (bit-identical
   across the six arms and different from the historical seed-0 states)
 3 radius-2 and radius-3 ego geometry, root rows, physical-bond mapping
 4 K=4 exactly four local outputs, no 128-dimensional bypass
 5 actual encoder input audit: enabled columns, exact zeros, LOCAL features
   really come from the ego-local descriptor path, stereo and Global off
 6 Q disabled path for SN-V (NaN q parameters cannot change the prediction;
   q gradients are exactly zero)
 7 finite gradients on every enabled path
 8 root-only BatchNorm and physical-atom-shared dropout call path
 9 eval root state independent of batch companions
10 historical GX-EGO2 / E4-CLEAN / RAW4 checkpoint replay
11 LOCAL correctness: full-molecule definition recovery, outside-ball
   invariance, inside-ball sensitivity, atom renumbering, standalone ego
   equivalence, inherited derived-cache perturbation, different values for the
   same physical atom in different egos
12 radius-3 RAW correctness: outside-ball invariance, renumbering, sizes

POST groups replay every final checkpoint and re-run the input/mask, Q-free,
Global-free, LOCAL and radius-3 locality invariants on the trained weights.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import lscd_common as C
import lscd_ego as E
import lscd_models as M


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _max_abs(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size == 0 and b.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)))


def _array(x) -> np.ndarray:
    return x.detach().cpu().numpy()


def _batch(b, split: str = "valid", rows: Sequence[int] | None = None, device="cpu"):
    if rows is None:
        rows = np.arange(8, dtype=np.int64)
    return C.ST._to_device(C.SD.collate(b, split, np.asarray(rows, dtype=np.int64)), device)


def _graph(b, split: str, row: int):
    return C.adapters.lipo_row_to_graph(
        C.CRD.raw_row(b.raw[split], int(row), int(b.row_ids[split][int(row)])),
        int(row), b.spec)


def _state_pred(model, batch, ego_index=None):
    model.eval()
    with torch.no_grad():
        parts = model.parts(batch, ego_index=ego_index)
        return _array(parts["root_state"]), _array(parts["pred_std"]), parts


def _capture_inputs(model, batch, ego_index=None) -> dict[str, np.ndarray]:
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
            model.parts(batch, ego_index=ego_index)
    finally:
        h1.remove()
        h2.remove()
        model.train(was)
    return captured


def _write(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    C.write_json(C.ANALYSIS / name, payload)
    return payload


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
        if not frontier:
            break
    return sorted(seen)


# ---------------------------------------------------------------------------
# 1. data identity / seed-1 batch order
# ---------------------------------------------------------------------------


def check_data(b) -> dict[str, Any]:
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
    info: dict[str, Any] = {}
    for split in C.SPLITS:
        cache = b.caches[split]
        n_graphs = int(cache["n_molecules"])
        n_atoms = int(np.asarray(cache["atom_feat"]).shape[0])
        info[split] = {
            "n_graphs": n_graphs,
            "n_root_atoms": n_atoms,
            "row_id_sha256": C.sha256_array(np.asarray(b.row_ids[split])),
            "atom_feat_width": int(np.asarray(cache["atom_feat"]).shape[1]),
            "atom_scalar_width": int(np.asarray(cache["atom_scalar"]).shape[1]),
            "bond_feat_width": int(np.asarray(cache["bond_feat"]).shape[1]),
        }
        if n_graphs != C.EXPECTED_SPLIT_SIZES[split]:
            reasons.append(f"{split} rows {n_graphs} != {C.EXPECTED_SPLIT_SIZES[split]}")
        if n_atoms != C.EXPECTED_ROOT_ATOMS[split]:
            reasons.append(f"{split} atoms {n_atoms} != {C.EXPECTED_ROOT_ATOMS[split]}")
    rng = np.random.default_rng(C.SEED)
    rows = np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64)
    hashes = []
    for _ in range(C.EPOCHS):
        order = rng.permutation(rows)
        hashes.append(C.sha256_array(order))
    seed1_hash = C.sha256_json(hashes)
    seed0_rng = np.random.default_rng(0)
    seed0_hashes = [C.sha256_array(seed0_rng.permutation(rows)) for _ in range(C.EPOCHS)]
    seed0_hash = C.sha256_json(seed0_hashes)
    return {
        "isolated_cache": str(C.ISOLATED_CACHE.relative_to(C.REPO)),
        "sha256": cache_sha,
        "expected_sha256": C.EXPECTED_ISOLATED_SHA256,
        "split_names": split_names,
        "test_like_keys": test_keys,
        "test_accessed": False,
        "splits": info,
        "target_scaler": {"mean": float(b.scaler["mean"]), "std": float(b.scaler["std"])},
        "batch_order_seed1_sha256": seed1_hash,
        "batch_order_seed0_sha256": seed0_hash,
        "seed1_differs_from_seed0": seed1_hash != seed0_hash,
        "reasons": reasons,
        "passes": bool(not reasons and seed1_hash != seed0_hash),
    }


# ---------------------------------------------------------------------------
# 2. shared initial states
# ---------------------------------------------------------------------------


def check_initial_states(b, models: Mapping[str, Any]) -> dict[str, Any]:
    reports = {arm: M.init_report(model) for arm, model in models.items()}
    enc = {arm: r["encoder_state_sha256"] for arm, r in reports.items()}
    read = {arm: r["reader_state_without_mask_sha256"] for arm, r in reports.items()}
    bott = {arm: r["bottleneck_sha256"] for arm, r in reports.items()}
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, C.SEED)
    reader = C.CRM.build_reader(b.norm, C.SEED)
    trunk_ref = C.sha256_state(trunk.state_dict())
    reader_ref = C.sha256_state({k: v for k, v in reader.state_dict().items()})
    ortho = C.GM.ortho_tensor()[: C.K]
    w_ref = C.sha256_state({"bottleneck.weight": ortho})
    param_counts = {arm: int(sum(p.numel() for p in m.parameters()))
                    for arm, m in models.items()}
    named = {arm: dict(m.named_parameters()) for arm, m in models.items()}
    enc_counts = {arm: int(sum(p.numel() for n, p in named[arm].items()
                              if n.startswith("encoder."))) for arm in models}
    read_counts = {arm: int(sum(p.numel() for n, p in named[arm].items()
                                if n.startswith("reader."))) for arm in models}
    checks = {
        "encoder_identical_across_arms": len(set(enc.values())) == 1,
        "reader_identical_across_arms": len(set(read.values())) == 1,
        "projection_identical_across_arms": len(set(bott.values())) == 1,
        "encoder_equals_fresh_seed1_trunk": set(enc.values()) == {trunk_ref},
        "reader_equals_fresh_seed1_reader": set(read.values()) == {reader_ref},
        "projection_equals_orthonormal_rows": set(bott.values()) == {w_ref},
        "encoder_differs_from_seed0": all(v != C.GX_ENCODER_INIT_SEED0 for v in enc.values()),
        "reader_differs_from_seed0": all(v != C.READER_INIT_SEED0 for v in read.values()),
        "encoder_parameters_340485": all(v == C.GX_ENCODER_PARAMS for v in enc_counts.values()),
        "reader_parameters_123649": all(v == C.GX_READER_PARAMS for v in read_counts.values()),
        "total_parameters_k4_464646": all(v == 464646 for v in param_counts.values()),
    }
    return {
        "encoder_state_sha256": enc,
        "reader_state_without_mask_sha256": read,
        "bottleneck_sha256": bott,
        "reference": {"trunk": trunk_ref, "reader": reader_ref, "projection": w_ref},
        "seed0_reference": {"encoder": C.GX_ENCODER_INIT_SEED0,
                            "reader": C.READER_INIT_SEED0},
        "parameter_counts": param_counts,
        "checks": checks,
        "passes": bool(all(checks.values())),
    }


# ---------------------------------------------------------------------------
# 3. ego geometry / mapping
# ---------------------------------------------------------------------------


def _verify_geometry(cache, radius: int, n_molecules: int) -> dict[str, Any]:
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    n_bad_ball = 0
    n_bad_edges = 0
    n_bad_root = 0
    n_ego = 0
    max_ball = 0
    for g in range(int(n_molecules)):
        a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
        b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
        idx = bond_index[b0:b1]
        n = a1 - a0
        adj = [set() for _ in range(n)]
        for u, v in idx.tolist():
            adj[int(u)].add(int(v))
            adj[int(v)].add(int(u))
        geom = C.SE.build_molecule_ego(idx[:, 0], idx[:, 1], n, int(radius))
        if geom.n_egos != n:
            n_bad_root += 1
        for ego in range(geom.n_egos):
            n_ego += 1
            got = np.asarray(geom.node_local[geom.ego_node_ptr[ego]:
                                             geom.ego_node_ptr[ego + 1]], dtype=np.int64)
            want = np.asarray(_bfs_ball(adj, ego, radius), dtype=np.int64)
            max_ball = max(max_ball, int(want.size))
            if not np.array_equal(got, want):
                n_bad_ball += 1
            e0, e1 = int(geom.ego_edge_ptr[ego]), int(geom.ego_edge_ptr[ego + 1])
            src = geom.edge_pos_src[e0:e1]
            dst = geom.edge_pos_dst[e0:e1]
            bonds = geom.edge_bond_local[e0:e1]
            got_edges = {(int(got[a]), int(got[b]), int(bd))
                         for a, b, bd in zip(src, dst, bonds)}
            want_edges = set()
            for bi, (u, v) in enumerate(idx.tolist()):
                if u in got and v in got:
                    want_edges.add((int(u), int(v), int(bi)))
                    want_edges.add((int(v), int(u), int(bi)))
            if got_edges != want_edges:
                n_bad_edges += 1
            if int(geom.atom_root_row[ego]) != int(geom.ego_node_ptr[ego] + geom.root_pos[ego]):
                n_bad_root += 1
    return {
        "radius": int(radius),
        "molecules_checked": int(n_molecules),
        "egos_checked": int(n_ego),
        "bad_balls": int(n_bad_ball),
        "bad_induced_edge_sets": int(n_bad_edges),
        "bad_root_rows": int(n_bad_root),
        "max_ball_nodes": int(max_ball),
        "passes": bool(n_bad_ball == 0 and n_bad_edges == 0 and n_bad_root == 0),
    }


def check_geometry(b, egos: Mapping[int, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ok = True
    for radius, index in egos.items():
        entry: dict[str, Any] = {}
        for split in C.SPLITS:
            cache = b.caches[split]
            n = int(cache["n_molecules"]) if split == "valid" else min(600, int(cache["n_molecules"]))
            item = _verify_geometry(cache, radius, n)
            item["root_rows_one_per_real_atom"] = bool(int(cache["atom_ptr"][-1]) ==
                                                       sum(st.n_atoms for st in index.structures[split]))
            entry[split] = item
            ok = ok and item["passes"] and item["root_rows_one_per_real_atom"]
        out[f"radius_{radius}"] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 4. K=4, no bypass
# ---------------------------------------------------------------------------


def check_k_and_bypass(b, models, egos, device) -> dict[str, Any]:
    batch = _batch(b, "valid", np.arange(10, dtype=np.int64), device)
    out: dict[str, Any] = {}
    ok = True
    null = C.GM.ortho_tensor()[C.K:]
    for arm, model in models.items():
        model.eval()
        with torch.no_grad():
            parts = model.parts(batch)
            h = parts["root_state"]
            z = parts["z"]
            reader_input = parts["reader_input"]
            base_pred = parts["pred_std"]
            delta = (null[:4].to(h.device) * 10.0)
            h_pert = h + delta.sum(0, keepdim=True)
            z_pert = model.bottleneck(h_pert)
            tilde = C.GM.pad_to_hidden(z_pert)
            reader_parts = model.reader.parts(tilde, batch["atom_batch"],
                                              int(batch["n_graphs"]), batch)
            pred_pert = reader_parts["pred_std"]
        n_atoms = int(batch["atom_feat"].shape[0])
        entry = {
            "z_shape": list(z.shape),
            "reader_input_shape": list(reader_input.shape),
            "reader_input_first_k_equals_z": _max_abs(_array(reader_input[:, :C.K]), _array(z)),
            "reader_input_tail_exactly_zero": bool(
                _array(reader_input[:, C.K:]).size == 0
                or np.all(_array(reader_input[:, C.K:]) == 0.0)),
            "z_null_perturbation_max_abs_diff": _max_abs(_array(z_pert), _array(z)),
            "prediction_null_perturbation_max_abs_diff": _max_abs(_array(pred_pert), _array(base_pred)),
            "node_proj_in_features": int(model.encoder.node_proj.in_features),
            "edge_proj_in_features": int(model.encoder.edge_proj.in_features),
            "root_rows": int(h.shape[0]),
            "expected_root_rows": n_atoms,
        }
        entry["passes"] = bool(
            entry["z_shape"] == [n_atoms, 4]
            and entry["reader_input_shape"] == [n_atoms, 128]
            and entry["reader_input_first_k_equals_z"] <= 1e-7
            and entry["reader_input_tail_exactly_zero"]
            and entry["z_null_perturbation_max_abs_diff"] <= 1e-6
            and entry["prediction_null_perturbation_max_abs_diff"] <= 1e-6
            and entry["node_proj_in_features"] == C.NODE_INPUT_DIM
            and entry["edge_proj_in_features"] == C.EDGE_INPUT_DIM)
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 5. actual input audit
# ---------------------------------------------------------------------------


def check_inputs(b, models, egos, local_index, device) -> dict[str, Any]:
    rows = np.arange(8, dtype=np.int64)
    batch = _batch(b, "valid", rows, device)
    audit_rows = C.input_audit_rows(b.spec)
    out: dict[str, Any] = {"audit_rows": audit_rows}
    ok = True
    for arm, model in models.items():
        cap = _capture_inputs(model, batch)
        node_mask = model.node_input_mask.detach().cpu().numpy().astype(bool)
        edge_mask = model.edge_input_mask.detach().cpu().numpy().astype(bool)
        node = cap["node"]
        edge = cap["edge"]
        entry: dict[str, Any] = {
            "input_mode": model.input_mode,
            "radius": model.radius,
            "node_width": int(node.shape[1]),
            "edge_width": int(edge.shape[1]),
            "node_disabled_exact_zero": bool(np.all(node[:, ~node_mask] == 0.0)),
            "edge_disabled_exact_zero": bool(np.all(edge[:, ~edge_mask] == 0.0)),
            "node_enabled_nonzero": bool(np.any(node[:, node_mask] != 0.0)),
            "edge_enabled_nonzero": bool(np.any(edge[:, edge_mask] != 0.0)),
            "enabled_node_columns": int(node_mask.sum()),
            "enabled_edge_columns": int(edge_mask.sum()),
            "stereo_exactly_zero": bool(np.all(edge[:, slice(*C.STEREO_SLICE)] == 0.0)),
            "global_block_exactly_zero": bool(
                (model.reader.block_mask[slice(*C.L.BLOCKS["global"])] == 0).all().item()),
            "q_block_exactly_zero": bool(
                (model.reader.block_mask[slice(*C.L.BLOCKS["learned_pooling"])] == 0).all().item()),
        }
        if arm == "LOCAL-s1":
            ego = model.ego.build(batch["split_key"], batch["cache_rows"].cpu().numpy(), device)
            scalar = (ego.node_scalar - model.encoder.scalar_mean) / model.encoder.scalar_scale
            expected_node = torch.cat([ego.node_feat, scalar], dim=1)
            expected_edge = torch.where(model.edge_input_mask.view(1, -1),
                                        ego.edge_feat, torch.zeros_like(ego.edge_feat))
            entry["local_node_matches_ego_cache_max_abs_diff"] = _max_abs(
                node, _array(expected_node))
            entry["local_edge_matches_ego_cache_max_abs_diff"] = _max_abs(
                edge, _array(expected_edge))
            entry["local_node_rows"] = int(node.shape[0])
            entry["local_ego_node_rows"] = int(ego.n_nodes)
            # the molecule-level inherited derived arrays are not the LOCAL input
            derived = np.concatenate([np.arange(28, 51), np.arange(51, 60)])
            entry["local_input_independent_of_inherited_cache"] = "checked in local_checks"
            entry["local_stereo_and_global_zero"] = bool(
                entry["stereo_exactly_zero"] and entry["global_block_exactly_zero"])
            entry["passes"] = bool(
                entry["node_disabled_exact_zero"] and entry["edge_disabled_exact_zero"]
                and entry["node_enabled_nonzero"] and entry["edge_enabled_nonzero"]
                and entry["stereo_exactly_zero"] and entry["global_block_exactly_zero"]
                and entry["local_node_matches_ego_cache_max_abs_diff"] <= 1e-7
                and entry["local_edge_matches_ego_cache_max_abs_diff"] <= 1e-7)
        else:
            entry["passes"] = bool(
                entry["node_disabled_exact_zero"] and entry["edge_disabled_exact_zero"]
                and entry["node_enabled_nonzero"] and entry["edge_enabled_nonzero"]
                and (not entry["stereo_exactly_zero"] if arm == "CLEAN-s1"
                     else True))
        if arm == "INHERITED-NS-s1":
            clean_cap = _capture_inputs(models["CLEAN-s1"], batch)
            entry["clean_stereo_nonzero"] = bool(
                np.any(clean_cap["edge"][:, slice(*C.STEREO_SLICE)] != 0.0))
            entry["passes"] = bool(entry["passes"] and entry["clean_stereo_nonzero"])
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 6. Global and Q disabled paths
# ---------------------------------------------------------------------------


def check_global(b, models, device) -> dict[str, Any]:
    batch = _batch(b, "valid", np.arange(12, dtype=np.int64), device)
    out: dict[str, Any] = {}
    ok = True
    for arm, model in models.items():
        model.eval()
        with torch.no_grad():
            parts = model.parts(batch)
            base = _array(parts["pred_std"])
            reader = model.reader.parts(parts["reader_input"], batch["atom_batch"],
                                        int(batch["n_graphs"]), batch)
            global_zero = bool((reader["z_reader"][:, slice(*C.L.BLOCKS["global"])] == 0).all().item())
            variants = {}
            for label, value in (("nan", None), ("random", "random")):
                corrupted = dict(batch)
                if value == "random":
                    corrupted["global"] = torch.as_tensor(
                        np.random.default_rng(23).standard_normal(tuple(batch["global"].shape))
                        .astype(np.float32) * 10.0, device=device)
                else:
                    corrupted["global"] = torch.full_like(batch["global"], float("nan"))
                with torch.no_grad():
                    pred = _array(model(corrupted))
                variants[label] = {
                    "finite": bool(np.isfinite(pred).all()),
                    "max_abs_diff": (_max_abs(pred, base) if np.isfinite(pred).all() else None),
                }
        entry = {"global_block_exactly_zero": global_zero,
                 "perturbation": variants}
        entry["passes"] = bool(global_zero and all(
            v["finite"] and v["max_abs_diff"] <= 1e-6 for v in variants.values()))
        ok = ok and entry["passes"]
        out[arm] = entry
    # discriminating control: the same encoder with a FULL reader must react
    control = M.build_full_control("CLEAN-s1", b, models["CLEAN-s1"].ego).to(device)
    control.eval()
    with torch.no_grad():
        p0 = _array(control(batch))
        corrupted = dict(batch)
        corrupted["global"] = torch.as_tensor(
            np.random.default_rng(31).standard_normal(tuple(batch["global"].shape))
            .astype(np.float32) * 10.0, device=device)
        p1 = _array(control(corrupted))
    out["FULL_reader_control"] = {
        "max_abs_diff": _max_abs(p1, p0),
        "detects_global": bool(_max_abs(p1, p0) > 1e-6),
    }
    out["passes"] = bool(ok and out["FULL_reader_control"]["detects_global"])
    return out


def check_q_free(b, models, device) -> dict[str, Any]:
    batch = _batch(b, "valid", np.arange(8, dtype=np.int64), device)
    out: dict[str, Any] = {}
    ok = True
    for arm in ("CLEAN-V-s1", "CLEAN-s1"):
        model = models[arm]
        model.eval()
        q_w = model.reader.q.weight.detach().clone()
        q_b = model.reader.q.bias.detach().clone()
        with torch.no_grad():
            base = _array(model(batch))
        with torch.no_grad():
            model.reader.q.weight.fill_(float("nan"))
            model.reader.q.bias.fill_(float("nan"))
            try:
                nan_pred = _array(model(batch))
                nan_error = str(None)
            except Exception as exc:  # noqa: BLE001
                nan_pred = None
                nan_error = f"{type(exc).__name__}: {exc}"
        with torch.no_grad():
            model.reader.q.weight.copy_(q_w)
            model.reader.q.bias.copy_(q_b)
        model.train()
        model.zero_grad(set_to_none=True)
        target = torch.as_tensor(b.y_std["valid"][np.arange(8)], dtype=torch.float32, device=device)
        loss = torch.nn.functional.mse_loss(model(batch), target)
        loss.backward()
        q_grad = float(sum((p.grad.detach().abs().max().item() if p.grad is not None else 0.0)
                           for p in (model.reader.q.weight, model.reader.q.bias)))
        model.eval()
        entry = {
            "q_block_zero": bool(
                (model.reader.block_mask[slice(*C.L.BLOCKS["learned_pooling"])] == 0).all().item()),
            "nan_q_prediction_finite": bool(nan_pred is not None and np.isfinite(nan_pred).all()),
            "nan_q_max_abs_diff": (_max_abs(nan_pred, base) if nan_pred is not None else None),
            "nan_q_error": nan_error,
            "q_gradient_max_abs": q_grad,
        }
        if arm == "CLEAN-V-s1":
            entry["passes"] = bool(entry["q_block_zero"]
                                   and entry["nan_q_prediction_finite"]
                                   and entry["nan_q_max_abs_diff"] <= 1e-6
                                   and q_grad == 0.0)
        else:
            entry["passes"] = bool(not entry["q_block_zero"]
                                   and q_grad > 0.0)
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 7. gradients
# ---------------------------------------------------------------------------


def check_gradients(b, models, device) -> dict[str, Any]:
    rows = np.arange(32, dtype=np.int64)
    batch = _batch(b, "train", rows, device)
    target = torch.as_tensor(b.y_std["train"][rows], dtype=torch.float32, device=device)
    out: dict[str, Any] = {}
    ok = True
    for arm, model in models.items():
        model.train()
        model.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        grads = {n: p.grad for n, p in model.named_parameters()}
        finite = all(g is None or bool(np.isfinite(_array(g)).all()) for g in grads.values())
        encoder_norms = {n: float(g.norm().item()) for n, g in grads.items()
                         if n.startswith("encoder.") and g is not None}
        bottleneck_norm = float(grads["bottleneck.weight"].norm().item())
        q_disabled = bool((model.reader.block_mask[slice(*C.L.BLOCKS["learned_pooling"])] == 0).all().item())
        reader_norms = {n: float(g.norm().item()) for n, g in grads.items()
                        if n.startswith("reader.") and g is not None
                        and not (q_disabled and n.startswith("reader.q."))}
        q_norm = float(sum(g.norm().item() for n, g in grads.items()
                           if n.startswith("reader.q.") and g is not None))
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for n, p in model.named_parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-1e-2)
        changed = {n: float((p.detach() - before[n]).abs().max().item())
                   for n, p in model.named_parameters()}
        enc_changed = any(changed[n] > 0 for n in changed if n.startswith("encoder."))
        reader_changed = all(changed[n] > 0 for n in reader_norms)
        entry = {
            "loss": float(loss.item()),
            "all_gradients_finite": bool(finite),
            "encoder_all_grad_norms_positive": bool(
                encoder_norms and all(v > 0 for v in encoder_norms.values())),
            "encoder_any_updated": bool(enc_changed),
            "bottleneck_grad_norm": bottleneck_norm,
            "bottleneck_updated": bool(changed["bottleneck.weight"] > 0),
            "reader_all_enabled_grad_norms_positive": bool(
                reader_norms and all(v > 0 for v in reader_norms.values())),
            "reader_enabled_all_updated": bool(reader_changed),
            "q_gradient_norm": q_norm,
        }
        if arm == "LOCAL-s1":
            entry["local_encoder_path_updated"] = bool(enc_changed)
        entry["passes"] = bool(
            finite and entry["encoder_all_grad_norms_positive"] and enc_changed
            and bottleneck_norm > 0 and entry["bottleneck_updated"]
            and entry["reader_all_enabled_grad_norms_positive"] and reader_changed
            and (q_norm == 0.0 if arm == "CLEAN-V-s1" else q_norm > 0.0))
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 8. root-only BN / shared dropout
# ---------------------------------------------------------------------------


def check_bn_dropout(b, models, device) -> dict[str, Any]:
    rows = np.array([0, 2, 5, 7, 11], dtype=np.int64)
    x = torch.randn((19, 128), device=device)
    bn = torch.nn.BatchNorm1d(128).to(device)
    bn.train()
    mean_before = bn.running_mean.detach().clone()
    out = C.SE.root_batch_norm(bn, x, torch.as_tensor(rows, device=device))
    sample = x.index_select(0, torch.as_tensor(rows, device=device))
    manual = (x - sample.mean(0)) * torch.rsqrt(sample.var(0, unbiased=False) + bn.eps)
    direct = {
        "max_abs_diff_vs_root_row_formula": _max_abs(_array(out), _array(manual)),
        "running_mean_equals_root_mean": _max_abs(
            _array(bn.running_mean), _array(0.9 * mean_before + 0.1 * sample.mean(0))),
    }
    model = models["LOCAL-s1"]
    model.train()
    batch = _batch(b, "valid", np.arange(4, dtype=np.int64), device)
    records: list[dict[str, Any]] = []
    original = C.SE.gine_layer

    def recorder(trunk, layer, h, edge_index, edge_attr, *, bn_rows, mask):
        records.append({
            "layer": int(layer),
            "bn_rows_shape": None if bn_rows is None else list(bn_rows.shape),
            "mask_shape": None if mask is None else list(mask.shape),
            "rows_unique": None if bn_rows is None else int(torch.unique(bn_rows).numel()),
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
    model.train()
    masks = model.draw_masks(n_atoms, device)
    ego = model.ego.build(batch["split_key"], batch["cache_rows"].cpu().numpy(), device)
    expanded = masks[0].index_select(0, ego.node_atom)
    order = np.argsort(_array(ego.node_atom), kind="stable")
    atom_ids = _array(ego.node_atom)[order]
    expanded_np = _array(expanded)[order]
    shared = True
    start = 0
    while start < atom_ids.size:
        end = start + 1
        while end < atom_ids.size and atom_ids[end] == atom_ids[start]:
            end += 1
        if end - start > 1 and not np.array_equal(
                expanded_np[start:end], np.repeat(expanded_np[start:start + 1], end - start, 0)):
            shared = False
            break
        start = end
    keep = 1.0 - float(model.encoder.drop.p)
    return {
        "root_batch_norm": direct,
        "call_path": records,
        "call_path_uses_root_rows_and_expanded_masks": call_path_ok,
        "dropout_probability": float(model.encoder.drop.p),
        "dropout_inverted_scale": keep,
        "masks_shared_across_ego_copies": bool(shared),
        "passes": bool(direct["max_abs_diff_vs_root_row_formula"] <= 1e-6
                       and direct["running_mean_equals_root_mean"] <= 1e-6
                       and call_path_ok and abs(keep - 0.9) <= 1e-6 and shared),
    }


# ---------------------------------------------------------------------------
# 9. eval batch independence
# ---------------------------------------------------------------------------


def check_eval_independence(b, models, device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    ok = True
    base_rows = np.array([0, 1, 2], dtype=np.int64)
    other_rows = np.array([10, 11, 12, 13, 14], dtype=np.int64)
    for arm in ("CLEAN-s1", "LOCAL-s1", "RAW-R3-s1"):
        model = models[arm]
        model.eval()
        batch_a = _batch(b, "valid", base_rows, device)
        batch_b = _batch(b, "valid", np.concatenate([base_rows, other_rows]), device)
        with torch.no_grad():
            h_a = model.encode(batch_a)
            h_b = model.encode(batch_b)
        n_base = int(batch_a["atom_feat"].shape[0])
        entry = {
            "root_state_max_abs_diff": _max_abs(_array(h_b[:n_base]), _array(h_a)),
            "tolerance": 1e-5,
        }
        entry["passes"] = bool(entry["root_state_max_abs_diff"] <= 1e-5)
        ok = ok and entry["passes"]
        out[arm] = entry
    out["passes"] = bool(ok)
    return out


# ---------------------------------------------------------------------------
# 10. historical replay
# ---------------------------------------------------------------------------


def check_history(b, egos, device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # historical GX-EGO2 seed-0 final checkpoint
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, 0)
    reader = C.CRM.build_reader(b.norm, 0)
    gx = C.SE.GxEgo2Arm(trunk, reader, egos[2])
    ckpt = torch.load(str(C.SEB_RESULTS / "GX_EGO2_s0/checkpoint_final.pt"),
                      map_location="cpu", weights_only=False)
    gx.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()}, strict=True)
    gx.to(device).eval()
    pred = C.ST.evaluate(gx, b, "valid", device)
    with np.load(C.SEB_RESULTS / "GX_EGO2_s0/final_predictions.npz", allow_pickle=False) as h:
        stored = {k: np.asarray(h[k]) for k in h.files}
    out["GX_EGO2_s0"] = {
        "final_valid_rmse": float(pred["rmse_raw"]),
        "historical_final_valid_rmse": C.GX_HISTORY["final"],
        "abs_diff_vs_history": abs(float(pred["rmse_raw"]) - C.GX_HISTORY["final"]),
        "max_abs_pred_raw_diff_vs_stored": _max_abs(pred["pred_raw"], stored["valid_pred_raw"]),
        "row_id_identical": bool(np.array_equal(pred["row_ids"],
                                                stored["valid_row_id"].astype(np.int64))),
    }
    out["GX_EGO2_s0"]["passes"] = bool(
        out["GX_EGO2_s0"]["abs_diff_vs_history"] <= 1e-6
        and out["GX_EGO2_s0"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
        and out["GX_EGO2_s0"]["row_id_identical"])
    # historical end-to-end checkpoints through this round's builder
    for arm, hist_arm in (("CLEAN-s1", "E4-CLEAN"), ("RAW-s1", "RAW4")):
        radius = int(C.ARM_SPEC[arm]["radius"])
        model = M.build_arm(arm, b, egos[radius]).to(device)
        path = C.ELS_RESULTS / hist_arm / "checkpoint_final.pt"
        load = M.load_checkpoint(model, path)
        model.eval()
        p = C.ST.evaluate(model, b, "valid", device)
        with np.load(C.ELS_RESULTS / hist_arm / "final_predictions.npz", allow_pickle=False) as h:
            st = {k: np.asarray(h[k]) for k in h.files}
        run = C.read_json(C.ELS_RESULTS / hist_arm / "run.json")
        entry = {
            "checkpoint": str(path.relative_to(C.REPO)),
            "load_epoch": load["epoch"],
            "final_valid_rmse": float(p["rmse_raw"]),
            "historical_final_valid_rmse": float(run["final"]["valid_rmse_raw"]),
            "abs_diff_vs_history": abs(float(p["rmse_raw"]) - float(run["final"]["valid_rmse_raw"])),
            "max_abs_pred_raw_diff_vs_stored": _max_abs(p["pred_raw"], st["valid_pred_raw"]),
            "row_id_identical": bool(np.array_equal(p["row_ids"],
                                                    st["valid_row_id"].astype(np.int64))),
        }
        entry["passes"] = bool(entry["abs_diff_vs_history"] <= 1e-6
                               and entry["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
                               and entry["row_id_identical"])
        out[hist_arm] = entry
    out["passes"] = bool(all(v["passes"] for v in out.values() if isinstance(v, dict)))
    return out


# ---------------------------------------------------------------------------
# 11. LOCAL correctness
# ---------------------------------------------------------------------------


def _local_index_for(b, split: str, structure: E.LocalMolecule, row: int) -> E.EgoIndexLocal:
    index = E.EgoIndexLocal({split: [structure]})
    index.row_map = {int(row): 0}
    return index


def _modified_graph(b, graph, *, changed_atoms: Mapping[int, tuple[int, int, int]] | None = None,
                    extra_bonds: Sequence[tuple[int, int]] | None = None,
                    permute: np.ndarray | None = None):
    n = graph.n_atoms
    atom_type = np.asarray(graph.atom_type).copy()
    charge = np.asarray(graph.raw_atom_charge).copy()
    hydro = np.asarray(graph.raw_atom_h).copy()
    atom_feat = np.asarray(graph.atom_feat).copy()
    if permute is not None:
        # ``permute[old] = new``; atom arrays are re-indexed new -> old,
        # bond endpoints are mapped old -> new.
        permute = np.asarray(permute, dtype=np.int64)
        inverse = np.empty(n, dtype=np.int64)
        inverse[permute] = np.arange(n, dtype=np.int64)
        atom_type = atom_type[inverse]
        charge = charge[inverse]
        hydro = hydro[inverse]
        atom_feat = atom_feat[inverse]
        u = permute[np.asarray(graph.bond_u)]
        v = permute[np.asarray(graph.bond_v)]
        bond_type = np.asarray(graph.bond_type).copy()
        bond_feat = np.asarray(graph.bond_feat).copy()
        stereo = np.asarray(graph.bond_stereo).copy()
    else:
        u = np.asarray(graph.bond_u).copy()
        v = np.asarray(graph.bond_v).copy()
        bond_type = np.asarray(graph.bond_type).copy()
        bond_feat = np.asarray(graph.bond_feat).copy()
        stereo = np.asarray(graph.bond_stereo).copy()
        for atom, (t, c, hh) in (changed_atoms or {}).items():
            atom_type[int(atom)] = int(t)
            charge[int(atom)] = int(c)
            hydro[int(atom)] = int(hh)
        for (a, c) in (extra_bonds or []):
            u = np.append(u, int(a))
            v = np.append(v, int(c))
            bond_type = np.append(bond_type, 1)
            bond_feat = np.vstack([bond_feat, np.zeros((1, bond_feat.shape[1]), np.float32)])
            stereo = np.append(stereo, 0)
    return C.MG.build_molecular_graph(
        atom_type=atom_type,
        bond_index=np.stack([u, v], axis=1),
        bond_type=bond_type,
        atom_feat=atom_feat,
        bond_feat=bond_feat,
        raw_atom_charge=charge,
        raw_atom_h=hydro,
        bond_stereo=stereo,
        molecule_id=str(graph.molecule_id),
        smiles=str(graph.smiles),
    )


def _pick_outside_pair(graph, geom, root: int) -> tuple[int, int] | None:
    ball = set(int(x) for x in geom.node_local[geom.ego_node_ptr[root]:geom.ego_node_ptr[root + 1]])
    adj = [set() for _ in range(graph.n_atoms)]
    for u, v in zip(np.asarray(graph.bond_u).tolist(), np.asarray(graph.bond_v).tolist()):
        adj[int(u)].add(int(v))
        adj[int(v)].add(int(u))
    outside = [i for i in range(graph.n_atoms) if i not in ball]
    for i in outside:
        for j in outside:
            if i < j and j not in adj[i]:
                return int(i), int(j)
    return None


def check_local(b, local_index, models, device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    # L1: full molecule reproduces the inherited definitions exactly
    diffs = []
    for split in C.SPLITS:
        n = int(b.caches[split]["n_molecules"])
        limit = n if split == "valid" else 120
        for g in range(limit):
            r = E.full_molecule_check(_graph(b, split, g), b.spec)
            diffs.append(r)
    out["L1_full_molecule_recovery"] = {
        "molecules_checked": len(diffs),
        "atom_feat_max_abs_diff": max(d["atom_feat_max_abs_diff"] for d in diffs),
        "atom_scalar_max_abs_diff": max(d["atom_scalar_max_abs_diff"] for d in diffs),
        "bond_feat_max_abs_diff": max(d["bond_feat_max_abs_diff"] for d in diffs),
        "bond_feat_non_stereo_max_abs_diff": max(d["bond_feat_non_stereo_max_abs_diff"] for d in diffs),
    }
    out["L1_full_molecule_recovery"]["passes"] = bool(
        out["L1_full_molecule_recovery"]["atom_feat_max_abs_diff"] <= 1e-6
        and out["L1_full_molecule_recovery"]["atom_scalar_max_abs_diff"] <= 1e-6
        and out["L1_full_molecule_recovery"]["bond_feat_max_abs_diff"] <= 1e-6)

    # find a valid case with an outside pair
    case = None
    for g in range(int(b.caches["valid"]["n_molecules"])):
        graph = _graph(b, "valid", g)
        geom = C.SE.build_molecule_ego(graph.bond_u, graph.bond_v, graph.n_atoms, 2)
        pair = _pick_outside_pair(graph, geom, 0)
        if pair is not None:
            case = (g, graph, geom, pair)
            break
    if case is None:
        out["L2_outside_ball"] = {"status": "NO_CASE", "passes": False}
    else:
        g, graph, geom, pair = case
        u, v = pair
        changed = {int(u): (0 if int(graph.atom_type[u]) != 0 else 1,
                            int(graph.raw_atom_charge[u]),
                            int(graph.raw_atom_h[u]))}
        mod = _modified_graph(b, graph, changed_atoms=changed, extra_bonds=[pair])
        orig_local = E._local_molecule(graph, 2, b.spec)
        mod_local = E._local_molecule(mod, 2, b.spec)
        root = 0
        batch = _batch(b, "valid", np.asarray([g]), device)
        model = models["LOCAL-s1"]
        e0 = orig_local.geom
        e1 = mod_local.geom
        a0, a1 = int(e0.ego_node_ptr[root]), int(e0.ego_node_ptr[root + 1])
        c0, c1 = int(e1.ego_node_ptr[root]), int(e1.ego_node_ptr[root + 1])
        same_nodes = np.array_equal(e0.node_local[a0:a1], e1.node_local[c0:c1])
        same_bonds = E.induced_endpoint_set(graph, e0, root) == E.induced_endpoint_set(mod, e1, root)
        idx0 = _local_index_for(b, "valid", orig_local, g)
        idx1 = _local_index_for(b, "valid", mod_local, g)
        h0, p0, _ = _state_pred(model, batch, idx0)
        h1, p1, _ = _state_pred(model, batch, idx1)
        # inside-ball control: change the root label
        changed_in = {root: (0 if int(graph.atom_type[root]) != 0 else 1,
                             int(graph.raw_atom_charge[root]),
                             int(graph.raw_atom_h[root]))}
        mod_in = _modified_graph(b, graph, changed_atoms=changed_in)
        idx_in = _local_index_for(b, "valid", E._local_molecule(mod_in, 2, b.spec), g)
        h2, _, _ = _state_pred(model, batch, idx_in)
        out["L2_outside_ball"] = {
            "molecule": int(g), "root": 0, "outside_pair": [int(u), int(v)],
            "ball_and_induced_bonds_unchanged": bool(same_nodes and same_bonds),
            "root_state_outside_change_max_abs_diff": _max_abs(h1[root], h0[root]),
            "molecule_prediction_outside_change_max_abs_diff_descriptive": _max_abs(p1, p0),
            "root_state_inside_change_max_abs_diff": _max_abs(h2[root], h0[root]),
            "note": ("the molecule-level prediction may change because other roots see "
                     "the outside edit; the protocol invariant is the root response"),
        }
        out["L2_outside_ball"]["passes"] = bool(
            same_nodes and same_bonds
            and out["L2_outside_ball"]["root_state_outside_change_max_abs_diff"] <= 1e-6
            and out["L2_outside_ball"]["root_state_inside_change_max_abs_diff"] > 1e-5)

    # L3: atom renumbering leaves the mapped root response unchanged
    g = 0
    graph = _graph(b, "valid", g)
    n = graph.n_atoms
    rng = np.random.default_rng(20261205)
    perm = rng.permutation(n)          # perm[old] = new
    orig_local = E._local_molecule(graph, 2, b.spec)
    perm_graph = _modified_graph(b, graph, permute=perm)
    perm_local = E._local_molecule(perm_graph, 2, b.spec)
    batch = _batch(b, "valid", np.asarray([g]), device)
    idx0 = _local_index_for(b, "valid", orig_local, g)
    idx1 = _local_index_for(b, "valid", perm_local, g)
    h0, _, _ = _state_pred(models["LOCAL-s1"], batch, idx0)
    h1, _, _ = _state_pred(models["LOCAL-s1"], batch, idx1)
    out["L3_renumbering"] = {
        "molecule": int(g),
        "root_state_max_abs_diff": float(np.max(np.abs(h1[perm] - h0))),
        "tolerance": 1e-5,
        "note": "new-id order changes summation order only; float32 reassociation allowed",
    }
    out["L3_renumbering"]["passes"] = bool(out["L3_renumbering"]["root_state_max_abs_diff"] <= 1e-5)

    # L4: standalone rooted ego (outside atoms removed) has the same root response
    root = 0
    ball = np.asarray(orig_local.geom.node_local[
        orig_local.geom.ego_node_ptr[root]:orig_local.geom.ego_node_ptr[root + 1]], dtype=np.int64)
    induced = E.induced_bond_ids(orig_local.geom, root)
    pos = {int(a): i for i, a in enumerate(ball.tolist())}
    bu = np.asarray([pos[int(x)] for x in graph.bond_u[induced]])
    bv = np.asarray([pos[int(x)] for x in graph.bond_v[induced]])
    cut = C.MG.build_molecular_graph(
        atom_type=np.asarray(graph.atom_type)[ball],
        bond_index=np.stack([bu, bv], axis=1),
        bond_type=np.asarray(graph.bond_type)[induced],
        atom_feat=np.asarray(graph.atom_feat)[ball],
        bond_feat=np.asarray(graph.bond_feat)[induced],
        raw_atom_charge=np.asarray(graph.raw_atom_charge)[ball],
        raw_atom_h=np.asarray(graph.raw_atom_h)[ball],
        bond_stereo=np.asarray(graph.bond_stereo)[induced],
        molecule_id="cut",
    )
    cut_local = E._local_molecule(cut, 2, b.spec)
    idx_cut = _local_index_for(b, "valid", cut_local, g)
    # a one-molecule batch whose atom rows are the cut molecule's
    cut_batch = C.ST._to_device(C.SD.collate(b, "valid", np.asarray([g])), device)
    idx_cut = E.EgoIndexLocal({"valid": [cut_local]})
    idx_cut.row_map = {int(g): 0}
    # keep the original atom_batch/counts out of the comparison: use the cut graph's roots
    cut_batch["atom_batch"] = torch.zeros(cut.n_atoms, dtype=torch.long, device=device)
    cut_batch["n_graphs"] = 1
    cut_batch["global"] = torch.zeros((1, C.GLOBAL_DIM), device=device)
    h_cut, _, _ = _state_pred(models["LOCAL-s1"], cut_batch, idx_cut)
    out["L4_standalone_ego"] = {
        "molecule": int(g), "root": int(root), "ball_nodes": int(ball.size),
        "root_state_max_abs_diff": _max_abs(h_cut[0], h0[root]),
        "tolerance": 1e-5,
    }
    out["L4_standalone_ego"]["passes"] = bool(
        out["L4_standalone_ego"]["root_state_max_abs_diff"] <= 1e-5)

    # L5: perturbing the inherited molecule-level derived cache leaves LOCAL unchanged
    batch = _batch(b, "valid", np.arange(8, dtype=np.int64), device)
    rng = np.random.default_rng(41)
    corrupted = dict(batch)
    af = _array(batch["atom_feat"]).copy()
    sc = _array(batch["atom_scalar"]).copy()
    bf = _array(batch["bond_feat"]).copy()
    af[:, 28:51] = rng.standard_normal((af.shape[0], 23)) * 50.0
    sc[:] = rng.standard_normal(sc.shape) * 50.0
    bf[:, 5:13] = rng.standard_normal((bf.shape[0], 8)) * 50.0
    corrupted["atom_feat"] = torch.as_tensor(af.astype(np.float32), device=device)
    corrupted["atom_scalar"] = torch.as_tensor(sc.astype(np.float32), device=device)
    corrupted["bond_feat"] = torch.as_tensor(bf.astype(np.float32), device=device)
    h0l, p0l, _ = _state_pred(models["LOCAL-s1"], batch)
    h1l, p1l, _ = _state_pred(models["LOCAL-s1"], corrupted)
    h0c, p0c, _ = _state_pred(models["CLEAN-s1"], batch)
    h1c, p1c, _ = _state_pred(models["CLEAN-s1"], corrupted)
    out["L5_inherited_cache_perturbation"] = {
        "local_root_state_max_abs_diff": _max_abs(h1l, h0l),
        "local_prediction_max_abs_diff": _max_abs(p1l, p0l),
        "clean_root_state_max_abs_diff": _max_abs(h1c, h0c),
        "clean_prediction_max_abs_diff": _max_abs(p1c, p0c),
    }
    out["L5_inherited_cache_perturbation"]["passes"] = bool(
        _max_abs(h1l, h0l) <= 1e-6 and _max_abs(p1l, p0l) <= 1e-6
        and _max_abs(h1c, h0c) > 1e-6 and _max_abs(p1c, p0c) > 1e-6)

    # L6: the same physical atom can carry different descriptors in different egos
    example = None
    for g in range(int(b.caches["valid"]["n_molecules"])):
        graph = _graph(b, "valid", g)
        local = E._local_molecule(graph, 2, b.spec)
        geom = local.geom
        # node row -> (ego, atom)
        for ego in range(geom.n_egos):
            a0, a1 = int(geom.ego_node_ptr[ego]), int(geom.ego_node_ptr[ego + 1])
            for row in range(a0, a1):
                atom = int(geom.node_local[row])
                home = atom
                h0, h1 = int(geom.ego_node_ptr[home]), int(geom.ego_node_ptr[home + 1])
                home_row = h0 + int(np.flatnonzero(geom.node_local[h0:h1] == atom)[0])
                diff_atom = np.flatnonzero(local.node_feat[row] != local.node_feat[home_row])
                diff_scalar = np.flatnonzero(local.node_scalar[row] != local.node_scalar[home_row])
                if atom != ego and (diff_atom.size or diff_scalar.size):
                    example = {
                        "molecule": int(g),
                        "atom": int(atom),
                        "ego_a_root": int(ego),
                        "ego_b_root": int(home),
                        "differing_atom_feature_offsets": diff_atom.tolist(),
                        "differing_scalar_offsets": diff_scalar.tolist(),
                        "values_a": local.node_scalar[row].tolist(),
                        "values_b": local.node_scalar[home_row].tolist(),
                    }
                    break
            if example:
                break
        if example:
            break
    out["L6_same_atom_different_egos"] = {
        "example": example,
        "passes": bool(example is not None),
    }

    # L7: stereo and Global are exact zero in the LOCAL input path
    cap = _capture_inputs(models["LOCAL-s1"], _batch(b, "valid", np.arange(6, dtype=np.int64), device))
    out["L7_disabled_fields"] = {
        "stereo_columns_exactly_zero": bool(np.all(cap["edge"][:, slice(*C.STEREO_SLICE)] == 0.0)),
        "reader_global_block_exactly_zero": bool(
            (models["LOCAL-s1"].reader.block_mask[slice(*C.L.BLOCKS["global"])] == 0).all().item()),
        "enabled_edge_columns": int(models["LOCAL-s1"].edge_input_mask.sum()),
    }
    out["L7_disabled_fields"]["passes"] = bool(
        out["L7_disabled_fields"]["stereo_columns_exactly_zero"]
        and out["L7_disabled_fields"]["reader_global_block_exactly_zero"]
        and out["L7_disabled_fields"]["enabled_edge_columns"] == 8)

    out["passes"] = bool(all(v.get("passes", False) for k, v in out.items()
                             if isinstance(v, dict)))
    return out


# ---------------------------------------------------------------------------
# 12. radius-3 RAW correctness
# ---------------------------------------------------------------------------


def _outside_ball_case(b, radius: int, arm: str, split: str, device, models) -> dict[str, Any]:
    cache = b.caches[split]
    case = None
    for g in range(int(cache["n_molecules"])):
        graph = _graph(b, split, g)
        geom = C.SE.build_molecule_ego(graph.bond_u, graph.bond_v, graph.n_atoms, radius)
        pair = _pick_outside_pair(graph, geom, 0)
        if pair is not None:
            case = (g, graph, geom, pair)
            break
    if case is None:
        return {"status": "NO_CASE", "passes": False}
    g, graph, geom, pair = case
    u, v = pair
    mod = _modified_graph(
        b, graph,
        changed_atoms={int(u): (0 if int(graph.atom_type[u]) != 0 else 1,
                                int(graph.raw_atom_charge[u]),
                                int(graph.raw_atom_h[u]))},
        extra_bonds=[pair])
    geom_mod = C.SE.build_molecule_ego(mod.bond_u, mod.bond_v, mod.n_atoms, radius)
    batch = _batch(b, split, np.asarray([g]), device)
    model = models[arm]
    idx0 = C.SE.EgoIndex({split: [geom]})
    idx0.row_map = {int(g): 0}
    idx1 = C.SE.EgoIndex({split: [geom_mod]})
    idx1.row_map = {int(g): 0}
    h0, p0, _ = _state_pred(model, batch, idx0)
    batch_mod = dict(batch)
    if len(mod.bond_u) > len(graph.bond_u):
        extra = torch.zeros((len(mod.bond_u) - len(graph.bond_u), C.EDGE_INPUT_DIM),
                            dtype=batch["bond_feat"].dtype, device=batch["bond_feat"].device)
        extra[:, 0] = 1.0
        batch_mod["bond_feat"] = torch.cat([batch["bond_feat"], extra], dim=0)
    h1, p1, _ = _state_pred(model, batch_mod, idx1)
    a0, a1 = int(geom.ego_node_ptr[0]), int(geom.ego_node_ptr[0 + 1])
    c0, c1 = int(geom_mod.ego_node_ptr[0]), int(geom_mod.ego_node_ptr[0 + 1])
    same_nodes = np.array_equal(geom.node_local[a0:a1], geom_mod.node_local[c0:c1])
    same_edges = E.induced_endpoint_set(graph, geom, 0) == E.induced_endpoint_set(mod, geom_mod, 0)
    # inside-ball control: change the root atom's whitelisted label in the
    # actual batch tensor (RAW reads batch features, not the graph object)
    batch_in = dict(batch)
    af = _array(batch["atom_feat"]).copy()
    old_type = int(np.argmax(af[0, :16]))
    af[0, :16] = 0.0
    af[0, (old_type + 1) % 16] = 1.0
    batch_in["atom_feat"] = torch.as_tensor(af.astype(np.float32),
                                           device=batch["atom_feat"].device)
    # the inside-ball control keeps the original topology
    h2, _, _ = _state_pred(model, batch_in, idx0)
    return {
        "status": "ok", "arm": arm, "radius": radius, "molecule": int(g),
        "outside_pair": [int(u), int(v)],
        "ball_and_induced_bonds_unchanged": bool(same_nodes and same_edges),
        "root_state_outside_change_max_abs_diff": _max_abs(h1[0], h0[0]),
        "molecule_prediction_outside_change_max_abs_diff_descriptive": _max_abs(p1, p0),
        "root_state_inside_change_max_abs_diff": _max_abs(h2[0], h0[0]),
        "note": ("the molecule-level prediction may change because other roots see "
                 "the outside edit; the protocol invariant is the root response"),
        "passes": bool(same_nodes and same_edges
                       and _max_abs(h1[0], h0[0]) <= 1e-6
                       and _max_abs(h2[0], h0[0]) > 1e-5),
    }


def check_r3(b, egos, models, local_index, device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    out["outside_ball"] = _outside_ball_case(b, 3, "RAW-R3-s1", "valid", device, models)
    # sizes / geometry cost
    sizes = {}
    for split in C.SPLITS:
        idx = egos[3]
        node_counts = np.asarray([st.node_local.size for st in idx.structures[split]])
        edge_counts = np.asarray([st.edge_bond_local.size for st in idx.structures[split]])
        balls = np.concatenate([np.diff(st.ego_node_ptr) for st in idx.structures[split]])
        sizes[split] = {
            "ego_nodes_mean": float(balls.mean()),
            "ego_nodes_max": int(balls.max()),
            "ego_nodes_total": int(balls.sum()),
            "directed_edges_mean": float((edge_counts / node_counts).mean()),
            "directed_edges_total": int(edge_counts.sum()),
        }
    sizes["radius2_reference"] = {}
    for split in C.SPLITS:
        balls2 = np.concatenate([np.diff(st.geom.ego_node_ptr) for st in local_index.local[split]])
        sizes["radius2_reference"][split] = {
            "ego_nodes_mean": float(balls2.mean()),
            "ego_nodes_max": int(balls2.max()),
            "ego_nodes_total": int(balls2.sum()),
        }
    out["sizes"] = sizes
    out["passes"] = bool(out["outside_ball"]["passes"])
    return out


# ---------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------


def _models(b, egos, local_index, device):
    models = {}
    for arm in C.ARMS:
        radius = int(C.ARM_SPEC[arm]["radius"])
        ego = local_index if arm == "LOCAL-s1" else egos[radius]
        models[arm] = M.build_arm(arm, b, ego).to(device)
    return models


def run_checks(b, egos, local_index, device) -> dict[str, Any]:
    t0 = time.perf_counter()
    models = _models(b, egos, local_index, device)
    groups: dict[str, Any] = {}
    groups["1_data"] = check_data(b)
    groups["2_initial_states"] = check_initial_states(b, models)
    groups["3_geometry"] = check_geometry(b, egos)
    groups["4_k_no_bypass"] = check_k_and_bypass(b, models, egos, device)
    groups["5_inputs"] = check_inputs(b, models, egos, local_index, device)
    groups["6_disabled_paths"] = {"global": check_global(b, models, device),
                                  "q": check_q_free(b, models, device)}
    groups["6_disabled_paths"]["passes"] = bool(
        groups["6_disabled_paths"]["global"]["passes"]
        and groups["6_disabled_paths"]["q"]["passes"])
    groups["7_gradients"] = check_gradients(b, models, device)
    groups["8_bn_dropout"] = check_bn_dropout(b, models, device)
    groups["9_eval_independence"] = check_eval_independence(b, models, device)
    groups["10_history"] = check_history(b, egos, device)
    groups["11_local"] = check_local(b, local_index, models, device)
    groups["12_r3"] = check_r3(b, egos, models, local_index, device)
    passes = {name: bool(group.get("passes")) for name, group in groups.items()}
    payload = {
        "schema": C.SCHEMA_CHECKS,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "seed": C.SEED,
        "code_hashes": C.code_hashes(),
        "groups": groups,
        "group_passes": passes,
        "seconds": float(time.perf_counter() - t0),
        "test_accessed": False,
        "passes": bool(all(passes.values())),
    }
    _write("checks_pretrain.json", payload)
    C.log(f"pre-training checks: {sum(passes.values())}/{len(passes)} groups pass "
          f"({payload['seconds']:.1f}s)")
    return payload


def run_post(b, egos, local_index, device) -> dict[str, Any]:
    import lscd_train as T

    t0 = time.perf_counter()
    done = [arm for arm in C.ARMS if (C.RESULTS / arm / "run.json").is_file()]
    replay = T.replay_checkpoints(b, egos, device, arms=done)
    groups: dict[str, Any] = {"replay": replay}
    models = {}
    for arm in done:
        radius = int(C.ARM_SPEC[arm]["radius"])
        ego = local_index if arm == "LOCAL-s1" else egos[radius]
        model = M.build_arm(arm, b, ego).to(device)
        M.load_checkpoint(model, C.RESULTS / arm / "checkpoint_final.pt")
        models[arm] = model
    if models:
        groups["inputs"] = check_inputs(b, models, egos, local_index, device)
        groups["global"] = check_global(b, models, device)
        groups["q"] = check_q_free(b, models, device) if "CLEAN-V-s1" in models else {"passes": True}
        if "LOCAL-s1" in models:
            groups["local"] = check_local(b, local_index, models, device)
        if "RAW-R3-s1" in models:
            groups["r3"] = _outside_ball_case(b, 3, "RAW-R3-s1", "valid", device, models)
    passes = {k: bool(v.get("passes")) for k, v in groups.items()}
    payload = {
        "schema": C.SCHEMA_CHECKS,
        "created_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "completed_arms": done,
        "groups": groups,
        "group_passes": passes,
        "seconds": float(time.perf_counter() - t0),
        "test_accessed": False,
        "passes": bool(all(passes.values())),
    }
    _write("checks_post.json", payload)
    C.log(f"post-training checks: {sum(passes.values())}/{len(passes)} groups pass")
    return payload

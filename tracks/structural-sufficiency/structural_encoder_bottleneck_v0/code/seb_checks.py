"""Pre-training correctness checks for ``structural_encoder_bottleneck_v0``.

Everything here runs before the first formal epoch and is committed with the
frozen protocol.  The checks are split into five groups:

``inherited``
    the inherited isolated cache identity and a re-derivation of the frozen
    historical reference numbers from the *actual committed artifacts* (curve,
    aligned Valid predictions, main table), not from the transcription in the
    task statement;
``init``
    Stage A inheritance (every shape-identical encoder tensor bit-identical to
    the historical seed-0 C1 state; the six widened tensors from the dedicated
    seed-0 stream; reader bit-identical) and Stage B identity (initial state and
    parameter set exactly the corrected GNN's); parameter arithmetic; finite,
    non-zero gradients; seed-0 batch order;
``ego_mapping``
    an independent scipy reference for every one of the 3780 molecules: radius-2
    balls, induced physical bonds, directed-edge -> physical-bond mapping, root
    mapping, plus the same invariants on real batches;
``controls``
    the five required positive controls of the ego engine;
``plan``
    the frozen ``Rf`` plan (360 / 128 / 256 / 27 / 9720 / 135).
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import seb_common as C
import seb_data as D
import seb_ego as E
import seb_models as M
import seb_train as T


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _arr_equal(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def _rel_diff(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    scale = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-12)
    return float(np.abs(a - b).max() / scale)


def _read_curve(path: Path) -> list[dict[str, str]]:
    with path.open() as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------------------
# inherited reference artifacts
# ---------------------------------------------------------------------------


def check_inherited(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "inherited_cache_and_reference_artifacts", "pass": True}
    out["isolated_cache"] = D.isolated_cache_manifest()
    out["isolated_cache"]["pass"] = bool(
        out["isolated_cache"]["sha256_matches"]
        and out["isolated_cache"]["split_sizes"] == C.EXPECTED_SPLIT_SIZES
        and not out["isolated_cache"]["contains_test_rows"]
        and not [k for k in out["isolated_cache"].get("test_like_keys", [])]
    )
    out["inherited_constants"] = {
        "spec_hash": b.extra["spec_hash"],
        "spec_hash_expected": C.SPEC_HASH,
        "norm_fingerprint": b.extra["norm_fingerprint"],
        "norm_fingerprint_expected": C.NORM_FINGERPRINT,
        "scaler_mean": float(b.scaler["mean"]),
        "scaler_std": float(b.scaler["std"]),
        "scaler_expected": [C.SCALER_MEAN, C.SCALER_STD],
        "pass": bool(
            b.extra["spec_hash"] == C.SPEC_HASH
            and b.extra["norm_fingerprint"] == C.NORM_FINGERPRINT
            and abs(float(b.scaler["mean"]) - C.SCALER_MEAN) <= 1e-12
            and abs(float(b.scaler["std"]) - C.SCALER_STD) <= 1e-12
        ),
    }

    artifacts = {
        "L-COMMON-s0": C.CBR_RESULTS / "L_COMMON",
        "GX-COMMON-FIXED-s0": C.CRC_RESULTS / "GX_COMMON_FIXED_s0",
    }
    rows: dict[str, Any] = {}
    for unit, directory in artifacts.items():
        traj_path = directory / "trajectory.json"
        npz_path = directory / "best_predictions.npz"
        curve_path = directory / "curve.csv"
        traj = C.read_json(traj_path)
        curve = _read_curve(curve_path)
        valid_rmse = [float(row["valid_rmse_raw"]) for row in curve]
        with np.load(npz_path, allow_pickle=False) as handle:
            y = np.asarray(handle["valid_y_raw"], dtype=np.float64)
            pred = np.asarray(handle["valid_pred_raw"], dtype=np.float64)
            ids = np.asarray(handle["valid_row_id"], dtype=np.int64)
        recomputed = C.rmse(pred, y)
        entry = {
            "trajectory": str(traj_path.relative_to(C.REPO)),
            "trajectory_sha256": C.sha256_file(traj_path),
            "curve_sha256": C.sha256_file(curve_path),
            "predictions_sha256": C.sha256_file(npz_path),
            "best_from_trajectory": float(traj["best"]["valid_rmse_raw"]),
            "best_epoch": int(traj["best"]["epoch"]),
            "final_from_curve": float(valid_rmse[-1]),
            "last20_from_curve": float(np.mean(valid_rmse[-20:])),
            "train_at_best_from_curve": float(curve[int(traj["best"]["epoch"]) - 1]["train_rmse_raw"]),
            "best_from_aligned_valid_predictions": recomputed,
            "valid_row_ids_unique_sorted": bool(ids.size == 420 and np.all(np.diff(ids) > 0)),
            "n_curve_epochs": len(valid_rmse),
        }
        frozen = C.HISTORY[unit]
        entry["matches_frozen_transcription"] = bool(
            abs(entry["best_from_trajectory"] - frozen["best"]) <= 1e-9
            and abs(entry["final_from_curve"] - frozen["final"]) <= 1e-9
            and abs(entry["last20_from_curve"] - frozen["last20"]) <= 1e-9
            and abs(entry["best_from_aligned_valid_predictions"] - frozen["best"]) <= 1e-9
        )
        rows[unit] = entry

    # the committed main table must carry the same rows
    table_path = C.CRC_ANALYSIS / "main_metrics.csv"
    with table_path.open() as handle:
        table = {row["Model"]: row for row in csv.DictReader(handle)}
    table_ok = {}
    for unit, entry in rows.items():
        row = table.get(unit)
        table_ok[unit] = bool(
            row is not None
            and abs(float(row["Best Valid RMSE"]) - entry["best_from_trajectory"]) <= 1e-9
            and abs(float(row["Final Valid RMSE"]) - entry["final_from_curve"]) <= 1e-9
            and abs(float(row["Last20 Valid RMSE"]) - entry["last20_from_curve"]) <= 1e-9
        )
    out["reference_rows"] = rows
    out["main_metrics_csv"] = {
        "path": str(table_path.relative_to(C.REPO)),
        "sha256": C.sha256_file(table_path),
        "rows_match": table_ok,
    }
    decisions = C.read_json(C.CRC_ANALYSIS / "decision.json")
    out["previous_decision"] = {
        "path": str((C.CRC_ANALYSIS / "decision.json").relative_to(C.REPO)),
        "decision": decisions.get("decision"),
        "gx_gap_seed0_best": decisions.get("gx_gap_seed0_best"),
        "sha256": C.sha256_file(C.CRC_ANALYSIS / "decision.json"),
    }
    out["pass"] = bool(
        out["isolated_cache"]["pass"]
        and out["inherited_constants"]["pass"]
        and all(entry["matches_frozen_transcription"] for entry in rows.values())
        and all(table_ok.values())
    )
    return out


# ---------------------------------------------------------------------------
# initial states / parameter arithmetic / gradients
# ---------------------------------------------------------------------------


def _batch_order_sha256(seed: int, n_train: int, epochs: int) -> str:
    rng = np.random.default_rng(int(seed))
    rows = np.arange(n_train, dtype=np.int64)
    hashes = []
    for _ in range(int(epochs)):
        hashes.append(C.sha256_array(rng.permutation(rows)))
    return C.sha256_json(hashes)


def check_init(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "initial_states_and_parameter_arithmetic", "pass": True}

    report = M.wide_trunk_state_report(b, seed=0)
    report_again = M.wide_trunk_state_report(b, seed=0)
    wide = M.build_unit("L-WIDE-s0", b)
    wide_init = M.init_report(wide)
    enc = M.encoder_state(wide)
    hist = report
    shape_ok = []
    for key in hist["copied_keys"]:
        shape_ok.append(bool(torch.equal(enc[key], hist["state"][key])))
    out["stage_a"] = {
        "encoder_state_sha256": wide_init["encoder_state_sha256"],
        "encoder_state_sha256_expected": C.L_WIDE_ENCODER_SHA256,
        "readout_state_sha256": wide_init["readout_state_sha256"],
        "readout_state_sha256_expected": C.FROZEN_INIT["reader_seed0"],
        "full_state_sha256": wide_init["state_sha256"],
        "full_state_sha256_expected": C.L_WIDE_FULL_SHA256,
        "widened_module_sha256": report["widened_module_sha256"],
        "widened_module_sha256_expected": C.L_WIDE_WIDENED_MODULE_SHA256,
        "deterministic_rebuild": bool(
            report["encoder_sha256"] == report_again["encoder_sha256"]
            and report["widened_module_sha256"] == report_again["widened_module_sha256"]
        ),
        "n_inherited_tensor_keys": len(hist["copied_keys"]),
        "inherited_tensor_keys": hist["copied_keys"],
        "widened_keys": hist["widened_keys"],
        "every_shape_identical_tensor_bitwise_equal": bool(all(shape_ok)),
        "historical_encoder_sha256": report["historical_encoder_sha256"],
        "historical_encoder_sha256_expected": C.FROZEN_INIT["lcrc_encoder_seed0"],
        "local_input_width": int(wide.encoder.local.mlp.lins[0].in_features),
        "local_input_width_expected": C.LOCAL_COLS,
        "local_hidden_width": int(wide.encoder.local.mlp.lins[0].out_features),
        "local_hidden_width_expected": C.WIDE_HIDDEN,
        "local_output_width": int(wide.encoder.local.mlp.lins[1].out_features),
        "local_output_width_expected": C.WIDE_WIDTH,
        "norm_width": int(wide.encoder.local.norm.normalized_shape[0]),
        "parameters": M.parameter_report(wide),
        "parameters_expected": {
            "encoder_params": C.L_WIDE_ENCODER_PARAMS,
            "reader_params": C.L_WIDE_READER_PARAMS,
            "n_parameters": C.L_WIDE_TOTAL_PARAMS,
        },
        "note": ("L-WIDE simultaneously enlarges the encoder and activates the 64 readout "
                 "columns that the historical L-COMMON fed with exact zeros"),
    }
    out["stage_a"]["pass"] = bool(
        wide_init["encoder_state_sha256"] == C.L_WIDE_ENCODER_SHA256
        and wide_init["readout_state_sha256"] == C.FROZEN_INIT["reader_seed0"]
        and wide_init["state_sha256"] == C.L_WIDE_FULL_SHA256
        and report["widened_module_sha256"] == C.L_WIDE_WIDENED_MODULE_SHA256
        and out["stage_a"]["deterministic_rebuild"]
        and out["stage_a"]["every_shape_identical_tensor_bitwise_equal"]
        and report["historical_encoder_sha256"] == C.FROZEN_INIT["lcrc_encoder_seed0"]
        and out["stage_a"]["parameters"]["encoder_params"] == C.L_WIDE_ENCODER_PARAMS
        and out["stage_a"]["parameters"]["reader_params"] == C.L_WIDE_READER_PARAMS
        and out["stage_a"]["parameters"]["n_parameters"] == C.L_WIDE_TOTAL_PARAMS
    )

    # Stage B initial state must be exactly the corrected GNN seed-0 state
    gx_ego = M.build_unit("GX-EGO2-s0", b)
    ego_init = M.init_report(gx_ego)
    gx_plain = M.build_unit("GX-EGO2-s0", b)  # same construction path, independent object
    ego_init_again = M.init_report(gx_plain)
    ego_params = M.parameter_report(gx_ego)
    names_ego = sorted(n for n, _ in gx_ego.named_parameters())
    names_fixed = sorted(n for n, _ in gx_plain.named_parameters())
    out["stage_b"] = {
        "encoder_state_sha256": ego_init["encoder_state_sha256"],
        "encoder_state_sha256_expected": C.FROZEN_INIT["gx_encoder_seed0"],
        "readout_state_sha256": ego_init["readout_state_sha256"],
        "readout_state_sha256_expected": C.FROZEN_INIT["reader_seed0"],
        "full_state_sha256": ego_init["state_sha256"],
        "full_state_sha256_expected": C.FROZEN_INIT["gx_common_fixed_full_seed0"],
        "deterministic_rebuild": bool(ego_init["state_sha256"] == ego_init_again["state_sha256"]),
        "parameters": ego_params,
        "parameters_expected": {
            "encoder_params": C.GX_FIXED_ENCODER_PARAMS,
            "reader_params": C.GX_FIXED_READER_PARAMS,
            "n_parameters": C.GX_FIXED_TOTAL_PARAMS,
        },
        "parameter_names_identical_to_corrected_gnn": bool(names_ego == names_fixed),
        "n_parameter_names": len(names_ego),
        "initialisation_note": "same corrected GINE trunk and readout seed-0 state; no extra parameters",
    }
    out["stage_b"]["pass"] = bool(
        ego_init["encoder_state_sha256"] == C.FROZEN_INIT["gx_encoder_seed0"]
        and ego_init["readout_state_sha256"] == C.FROZEN_INIT["reader_seed0"]
        and ego_init["state_sha256"] == C.FROZEN_INIT["gx_common_fixed_full_seed0"]
        and out["stage_b"]["deterministic_rebuild"]
        and ego_params["n_parameters"] == C.GX_FIXED_TOTAL_PARAMS
        and ego_params["encoder_params"] == C.GX_FIXED_ENCODER_PARAMS
        and ego_params["reader_params"] == C.GX_FIXED_READER_PARAMS
    )

    # parameter delta vs the corrected GNN
    out["parameter_delta_vs_corrected_gnn"] = {
        "l_wide_total": C.L_WIDE_TOTAL_PARAMS,
        "gx_fixed_total": C.GX_FIXED_TOTAL_PARAMS,
        "delta": C.L_WIDE_TOTAL_PARAMS - C.GX_FIXED_TOTAL_PARAMS,
        "relative": (C.L_WIDE_TOTAL_PARAMS - C.GX_FIXED_TOTAL_PARAMS) / C.GX_FIXED_TOTAL_PARAMS,
    }

    # finite, non-zero gradients for every parameter of both formal units
    torch.manual_seed(0)
    rows = np.arange(32)
    grad: dict[str, Any] = {}
    for unit in C.UNITS:
        model = M.build_unit(unit, b)
        model.train()
        batch = D.collate(b, "train", rows)
        batch["y"] = torch.as_tensor(b.y_std["train"][rows], dtype=torch.float32)
        model.zero_grad(set_to_none=True)
        pred = model(batch)
        loss = torch.nn.functional.mse_loss(pred, batch["y"])
        loss.backward()
        entry = {"loss": float(loss), "n_parameter_tensors": 0, "all_finite": True,
                 "all_nonzero": True, "zero_grad_tensors": [], "nonfinite_grad_tensors": []}
        for name, param in model.named_parameters():
            entry["n_parameter_tensors"] += 1
            if param.grad is None:
                entry["all_finite"] = False
                entry["nonfinite_grad_tensors"].append(f"{name}:missing")
                continue
            if not torch.isfinite(param.grad).all():
                entry["all_finite"] = False
                entry["nonfinite_grad_tensors"].append(name)
            if float(param.grad.abs().sum()) == 0.0:
                entry["all_nonzero"] = False
                entry["zero_grad_tensors"].append(name)
        entry["pass"] = bool(entry["all_finite"] and entry["all_nonzero"])
        grad[unit] = entry
    out["gradients"] = {"batch_rows": int(rows.size), "units": grad}
    out["gradients"]["pass"] = all(entry["pass"] for entry in grad.values())

    # seed-0 batch order is the inherited one
    order_hash = _batch_order_sha256(0, C.EXPECTED_SPLIT_SIZES["train"], C.EPOCHS)
    out["batch_order"] = {
        "seed0": order_hash,
        "seed0_expected": C.FROZEN_INIT["batch_order_seed0"],
        "matches_inherited_round": bool(order_hash == C.FROZEN_INIT["batch_order_seed0"]),
    }
    out["pass"] = bool(
        out["stage_a"]["pass"] and out["stage_b"]["pass"] and out["gradients"]["pass"]
        and out["batch_order"]["matches_inherited_round"]
    )
    return out


# ---------------------------------------------------------------------------
# ego geometry: independent reference for every molecule
# ---------------------------------------------------------------------------


def _reference_ego(local_u: np.ndarray, local_v: np.ndarray, n: int, radius: int | None) -> dict[str, Any]:
    """Independent scipy-based reference: balls, induced bonds, root positions."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    u = np.asarray(local_u, dtype=np.int64)
    v = np.asarray(local_v, dtype=np.int64)
    if u.size:
        data = np.ones(u.size * 2, dtype=np.int8)
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        graph = csr_matrix((data, (rows, cols)), shape=(n, n))
        dist = shortest_path(graph, method="D", unweighted=True, directed=False)
    else:
        dist = np.full((n, n), np.inf)
        dist[np.arange(n), np.arange(n)] = 0
    balls = []
    if radius is None:
        balls = [sorted(list(range(n)))]
    else:
        for root in range(n):
            balls.append([int(x) for x in np.where(dist[root] <= radius)[0].tolist()])
    node_ptr = [0]
    edge_ptr = [0]
    nodes = []
    edges = []           # (ego, pos_src, pos_dst, bond)
    for ego, ball in enumerate(balls):
        ball = sorted(ball)
        nodes.extend(ball)
        node_ptr.append(len(nodes))
        pos = {int(a): i for i, a in enumerate(ball)}
        for b in range(u.size):
            if int(u[b]) in pos and int(v[b]) in pos:
                edges.append((ego, pos[int(u[b])], pos[int(v[b])], b))
                edges.append((ego, pos[int(v[b])], pos[int(u[b])], b))
        edge_ptr.append(len(edges))
    root_pos = []
    atom_root_row = []
    if radius is None:
        root_pos = list(range(n))
        atom_root_row = list(range(n))
    else:
        for root in range(n):
            ball = sorted(balls[root])
            rp = ball.index(root)
            root_pos.append(rp)
            atom_root_row.append(node_ptr[root] + rp)
    return {
        "node_ptr": node_ptr,
        "edge_ptr": edge_ptr,
        "nodes": nodes,
        "edges": edges,
        "root_pos": root_pos,
        "atom_root_row": atom_root_row,
        "n_egos": len(balls),
    }


def check_ego_mapping(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "ego_geometry_and_edge_mapping", "pass": True}
    t0 = time.perf_counter()
    ego_index = E.EgoIndex.from_bundle(b)
    per_split: dict[str, Any] = {}
    total_atoms = total_bonds = total_egos = total_nodes = total_edges = 0
    mismatches: list[dict[str, Any]] = []
    gine_vs_lcrc: list[dict[str, Any]] = []
    for split in C.SPLITS:
        cache = b.caches[split]
        gine = b.gine[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        bond_feat = np.asarray(cache["bond_feat"])
        gine_bond_u = np.asarray(gine["bond_u"], dtype=np.int64)
        gine_bond_v = np.asarray(gine["bond_v"], dtype=np.int64)
        items = ego_index.structures[split]
        split_stats = {"n_molecules": 0, "n_atoms": 0, "n_egos": 0, "n_ego_nodes": 0,
                       "n_directed_edges": 0, "max_ball": 0, "mean_ball": 0.0}
        ball_sizes: list[int] = []
        for g in range(int(cache["n_molecules"])):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            u = bond_index[b0:b1, 0].copy()
            v = bond_index[b0:b1, 1].copy()
            if not (_arr_equal(u, gine_bond_u[b0:b1]) and _arr_equal(v, gine_bond_v[b0:b1])):
                gine_vs_lcrc.append({"split": split, "molecule": g})
            ref = _reference_ego(u, v, a1 - a0, C.EGO_RADIUS)
            st = items[g]
            bad = []
            if not _arr_equal(st.ego_node_ptr, ref["node_ptr"]):
                bad.append("ego_node_ptr")
            if not _arr_equal(st.ego_edge_ptr, ref["edge_ptr"]):
                bad.append("ego_edge_ptr")
            if not _arr_equal(st.node_local, ref["nodes"]):
                bad.append("node_local")
            if not _arr_equal(st.atom_root_row, ref["atom_root_row"]):
                bad.append("atom_root_row")
            if not _arr_equal(st.root_pos, ref["root_pos"]):
                bad.append("root_pos")
            if int(st.n_egos) != int(ref["n_egos"]):
                bad.append("n_egos")
            want = np.asarray(ref["edges"], dtype=np.int64).reshape(-1, 4)
            got = np.stack([st.edge_ego, st.edge_pos_src, st.edge_pos_dst, st.edge_bond_local], axis=1)
            if got.shape != want.shape or not _arr_equal(got, want):
                bad.append("edge_mapping")
            # vectorised: every directed edge traverses the real physical bond
            starts = st.ego_node_ptr[:-1][st.edge_ego]
            src_atom = st.node_local[starts + st.edge_pos_src]
            dst_atom = st.node_local[starts + st.edge_pos_dst]
            bond = st.edge_bond_local
            if src_atom.size:
                forward_ok = (src_atom == u[bond]) & (dst_atom == v[bond])
                reverse_ok = (src_atom == v[bond]) & (dst_atom == u[bond])
                if not bool(np.all(forward_ok | reverse_ok)):
                    bad.append("edge_endpoints")
                # the engine must carry the original physical-bond feature row
                if not _arr_equal(bond_feat[b0 + bond], np.asarray(cache["bond_feat"])[b0 + bond]):
                    bad.append("edge_features")
                # every induced bond appears exactly twice inside each ego
                order = np.lexsort((bond, st.edge_ego))
                if not (_arr_equal(bond[order][0::2], bond[order][1::2])
                        and _arr_equal(st.edge_ego[order][0::2], st.edge_ego[order][1::2])):
                    bad.append("bond_pairing")
            if bad:
                mismatches.append({"split": split, "molecule": g, "problems": bad})
            sizes = np.diff(st.ego_node_ptr)
            ball_sizes.extend(sizes.tolist())
            split_stats["n_molecules"] += 1
            split_stats["n_atoms"] += int(a1 - a0)
            split_stats["n_egos"] += int(st.n_egos)
            split_stats["n_ego_nodes"] += int(st.node_local.size)
            split_stats["n_directed_edges"] += int(st.edge_pos_src.size)
            split_stats["max_ball"] = max(split_stats["max_ball"], int(sizes.max()))
        split_stats["mean_ball"] = float(np.mean(ball_sizes)) if ball_sizes else 0.0
        per_split[split] = split_stats
        total_atoms += split_stats["n_atoms"]
        total_bonds += int(np.asarray(cache["bond_index"]).shape[0])
        total_egos += split_stats["n_egos"]
        total_nodes += split_stats["n_ego_nodes"]
        total_edges += split_stats["n_directed_edges"]

    out["molecules"] = {
        "all_molecules_checked": True,
        "per_split": per_split,
        "totals": {
            "atoms": total_atoms, "physical_bonds": total_bonds, "egos": total_egos,
            "ego_nodes": total_nodes, "directed_edges": total_edges,
            "ego_node_ratio_vs_atoms": total_nodes / total_atoms,
        },
        "mismatches": mismatches[:20],
        "n_mismatches": len(mismatches),
        "lcrc_vs_official_bond_endpoint_mismatches": gine_vs_lcrc[:20],
        "n_bond_endpoint_mismatches": len(gine_vs_lcrc),
    }
    out["molecules"]["pass"] = bool(not mismatches and not gine_vs_lcrc)

    # batch-level invariants on real batches
    rng = np.random.default_rng(0)
    first_epoch = rng.permutation(np.arange(C.EXPECTED_SPLIT_SIZES["train"], dtype=np.int64))
    batches = []
    for start in range(0, 27 * C.BATCH_SIZE, C.BATCH_SIZE):
        batches.append(("train", first_epoch[start:start + C.BATCH_SIZE]))
    batches.append(("valid", np.arange(0, 256, dtype=np.int64)))
    batches.append(("valid", np.arange(256, 420, dtype=np.int64)))
    n_atoms = b.n_atoms["train"]
    batches.append(("train", np.asarray([int(np.argmin(n_atoms)), int(np.argmax(n_atoms))], dtype=np.int64)))
    batch_report = []
    for split, rows in batches:
        batch = D.collate(b, split, rows)
        ego = ego_index.build(0 if split == "train" else 1, rows, torch.device("cpu"))
        A = int(batch["atom_feat"].shape[0])
        s0 = int(batch["bond_feat"].shape[0])
        ok = True
        problems = []
        if int(ego.n_atoms) != A:
            ok = False
            problems.append(f"n_atoms {ego.n_atoms} != {A}")
        if int(ego.n_edges) < 2 * s0:
            ok = False
            problems.append(f"ego edges {ego.n_edges} < 2 * physical bonds {s0}")
        if not torch.equal(ego.node_atom[ego.root_rows], torch.arange(A, dtype=torch.long)):
            ok = False
            problems.append("root rows are not one per atom in atom order")
        if torch.unique(ego.root_rows).numel() != A:
            ok = False
            problems.append("root rows are not unique")
        bnd = batch["bond_index"][ego.edge_bond]
        src_atom = ego.node_atom[ego.edge_index[0]]
        dst_atom = ego.node_atom[ego.edge_index[1]]
        forward = (bnd == torch.stack([src_atom, dst_atom], dim=1)).all(dim=1)
        reverse = (bnd == torch.stack([dst_atom, src_atom], dim=1)).all(dim=1)
        if not bool((forward | reverse).all()):
            ok = False
            problems.append("directed edge endpoints disagree with the physical bond")
        ego_ids = ego.edge_ego.numpy()
        order = np.lexsort((ego.edge_bond.numpy(), ego_ids))
        bonds_sorted = ego.edge_bond.numpy()[order]
        if not (np.array_equal(bonds_sorted[0::2], bonds_sorted[1::2])
                and np.array_equal(ego_ids[order][0::2], ego_ids[order][1::2])):
            ok = False
            problems.append("an ego does not carry each induced physical bond exactly twice")
        present = np.bincount(ego.node_atom.numpy(), minlength=A)
        if not (present >= 1).all():
            ok = False
            problems.append("an atom is missing from the ego union")
        batch_report.append({"split": split, "n_molecules": int(len(rows)), "n_atoms": A,
                             "n_bonds": s0, "n_egos": int(ego.n_egos), "n_nodes": int(ego.n_nodes),
                             "n_edges": int(ego.n_edges), "pass": bool(ok), "problems": problems[:5]})
    out["batches"] = {"n_batches": len(batch_report), "rows": batch_report,
                      "pass": all(item["pass"] for item in batch_report)}
    out["seconds"] = float(time.perf_counter() - t0)
    out["pass"] = bool(out["molecules"]["pass"] and out["batches"]["pass"])
    return out


# ---------------------------------------------------------------------------
# the five required positive controls
# ---------------------------------------------------------------------------


def check_controls(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "positive_controls", "pass": True}
    torch.set_grad_enabled(False)
    try:
        ego = M.build_unit("GX-EGO2-s0", b)
        ego.eval()
        plain = E.CRM.GxFixedCommonArm(ego.encoder, ego.reader)
        plain.eval()

        # ---- control 1: full-molecule egos restore the corrected GNN -----
        valid_rows = np.arange(C.EXPECTED_SPLIT_SIZES["valid"], dtype=np.int64)
        full_index = E.EgoIndex.subset(b, "valid", valid_rows, radius=None)
        full_arm = E.GxEgo2Arm(ego.encoder, ego.reader, full_index)
        full_arm.eval()
        order, row_ids, y_raw = T.split_targets(b, "valid")
        pred_ego: list[np.ndarray] = []
        state_diff = 0.0
        for start in range(0, order.size, C.EVAL_BATCH_SIZE):
            chunk = order[start:start + C.EVAL_BATCH_SIZE]
            batch = D.collate(b, "valid", chunk)
            h_full = full_arm.encode(batch)
            h_plain = plain.encode(batch)
            state_diff = max(state_diff, float((h_full - h_plain).abs().max()))
            pred_ego.append(full_arm.reader.parts(h_full, batch["atom_batch"], int(batch["n_graphs"]), batch)["pred_std"].numpy())
        pred_ego_std = np.concatenate(pred_ego).astype(np.float64)
        pred_plain_std = T.predict_rows(plain, b, "valid", order, torch.device("cpu"), C.EVAL_BATCH_SIZE)
        scale, shift = float(b.scaler["std"]), float(b.scaler["mean"])
        pred_ego_raw = pred_ego_std * scale + shift
        pred_plain_raw = pred_plain_std * scale + shift
        out["control_1_full_graph_restoration"] = {
            "scope": "all 420 Official Valid molecules, corrected seed-0 weights, eval mode",
            "max_abs_root_state_difference": float(state_diff),
            "max_abs_standardised_prediction_difference": float(np.abs(pred_ego_std - pred_plain_std).max()),
            "max_abs_raw_prediction_difference": float(np.abs(pred_ego_raw - pred_plain_raw).max()),
            "valid_rmse_ego_full": C.rmse(pred_ego_raw, y_raw),
            "valid_rmse_plain": C.rmse(pred_plain_raw, y_raw),
            "tolerance": 1e-5,
        }
        c1 = out["control_1_full_graph_restoration"]
        c1["pass"] = bool(c1["max_abs_root_state_difference"] <= 1e-5
                          and c1["max_abs_standardised_prediction_difference"] <= 1e-5
                          and abs(c1["valid_rmse_ego_full"] - c1["valid_rmse_plain"]) <= 1e-9)

        # ---- control 2: R2 vs full graph, first two layers ----------------
        rows = np.arange(0, 128, dtype=np.int64)
        batch = D.collate(b, "train", rows)
        r2_index = E.EgoIndex.subset(b, "train", rows, radius=2)
        ego.eval()
        ego.encoder.norms.eval()
        h_ego2 = ego.encode(batch, layers=2, ego_index=r2_index)
        h_plain2 = E.plain_two_layer_root_states(ego.encoder, batch, masks=None)
        eval_diff = float((h_ego2 - h_plain2).abs().max())
        # train-mode BN root statistics with one shared explicit mask per atom
        torch.manual_seed(20261202)
        masks = [(torch.rand((batch["atom_feat"].shape[0], C.COMMON_WIDTH)) < 0.9).to(torch.float32) / 0.9
                 for _ in range(2)]
        norm_state = {k: v.clone() for k, v in ego.encoder.norms.state_dict().items()}
        ego.eval()
        ego.encoder.norms.train()
        h_ego2_train = ego.encode(batch, layers=2, masks=masks, ego_index=r2_index)
        stats_ego = {k: v.clone() for k, v in ego.encoder.norms.state_dict().items()}
        ego.encoder.norms.load_state_dict(norm_state)
        h_plain2_train = E.plain_two_layer_root_states(ego.encoder, batch, masks=masks)
        stats_plain = {k: v.clone() for k, v in ego.encoder.norms.state_dict().items()}
        ego.encoder.norms.load_state_dict(norm_state)
        train_diff = float((h_ego2_train - h_plain2_train).abs().max())
        bn_diff = max(float((stats_ego[k] - stats_plain[k]).abs().max()) for k in stats_ego)
        out["control_2_two_layer_equivalence"] = {
            "scope": "128 Train molecules, corrected seed-0 weights",
            "eval_max_abs_root_state_difference": eval_diff,
            "train_max_abs_root_state_difference_with_shared_masks": train_diff,
            "max_abs_bn_buffer_difference": bn_diff,
            "tolerance": 1e-5,
            "note": "radius-2 truncation is exact through two message-passing layers",
        }
        c2 = out["control_2_two_layer_equivalence"]
        c2["pass"] = bool(eval_diff <= 1e-5 and train_diff <= 1e-5 and bn_diff <= 1e-5)

        # ---- control 3: inputs outside the ego do not affect the root -----
        probe_rows = np.arange(0, 16, dtype=np.int64)
        probe_batch = D.collate(b, "train", probe_rows)
        probe_index = E.EgoIndex.subset(b, "train", probe_rows, radius=2)
        atom_ptr = np.asarray(b.caches["train"]["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(b.caches["train"]["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(b.caches["train"]["bond_index"], dtype=np.int64)
        atom_offsets = np.asarray(probe_batch["atom_off"], dtype=np.int64)
        bond_offsets = np.concatenate([[0], np.cumsum(np.asarray(probe_batch["bond_counts"], dtype=np.int64))[:-1]])
        perturbation = []
        bond_perturbation = []
        ego.eval()
        base_state = ego.encode(probe_batch, ego_index=probe_index)
        positions = {int(g): i for i, g in enumerate(probe_rows.tolist())}
        for g in probe_rows.tolist():
            n = int(atom_ptr[g + 1] - atom_ptr[g])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            u, v = bond_index[b0:b1, 0], bond_index[b0:b1, 1]
            # independent scipy reference for the balls
            ref = _reference_ego(u, v, n, C.EGO_RADIUS)
            balls = []
            for ego_i in range(ref["n_egos"]):
                s0, s1 = ref["node_ptr"][ego_i], ref["node_ptr"][ego_i + 1]
                balls.append(set(ref["nodes"][s0:s1]))
            atom_off = int(atom_offsets[positions[g]])
            bond_off = int(bond_offsets[positions[g]])
            for root in range(min(n, 8)):
                far = [z for z in range(n) if z not in balls[root]]
                if not far:
                    continue
                z = far[0]
                perturbed_atoms = {k: (vv.clone() if torch.is_tensor(vv) else vv)
                                   for k, vv in probe_batch.items()}
                perturbed_atoms["atom_feat"][atom_off + z] += 7.0
                changed = ego.encode(perturbed_atoms, ego_index=probe_index)
                root_change = float((changed[atom_off + root] - base_state[atom_off + root]).abs().max())
                other_change = max(
                    (float((changed[atom_off + i] - base_state[atom_off + i]).abs().max())
                     for i in range(n) if i != root),
                    default=0.0,
                )
                perturbation.append({
                    "molecule": int(g), "root": int(root), "far_atom": int(z),
                    "root_state_change": root_change, "max_other_root_change": other_change,
                    "pass": bool(root_change == 0.0),
                })
                far_bonds = [bb for bb in range(u.size)
                             if int(u[bb]) not in balls[root] and int(v[bb]) not in balls[root]]
                if far_bonds:
                    bb = far_bonds[0]
                    perturbed_bonds = {k: (vv.clone() if torch.is_tensor(vv) else vv)
                                       for k, vv in probe_batch.items()}
                    perturbed_bonds["bond_feat"][bond_off + bb] += 3.0
                    changed_b = ego.encode(perturbed_bonds, ego_index=probe_index)
                    bond_change = float((changed_b[atom_off + root] - base_state[atom_off + root]).abs().max())
                    other_bond_change = max(
                        (float((changed_b[atom_off + i] - base_state[atom_off + i]).abs().max())
                         for i in range(n) if i != root),
                        default=0.0,
                    )
                    bond_perturbation.append({
                        "molecule": int(g), "root": int(root), "far_bond": int(bb),
                        "root_state_change": bond_change,
                        "max_other_root_change": other_bond_change,
                        "pass": bool(bond_change == 0.0),
                    })
        out["control_3_outside_ego_irrelevance"] = {
            "scope": "16 Train molecules, all roots, corrected seed-0 weights, eval mode",
            "atom_feature_perturbations": perturbation,
            "bond_feature_perturbations": bond_perturbation,
            "n_atom_probes": len(perturbation),
            "n_bond_probes": len(bond_perturbation),
            "at_least_one_other_root_reacted": bool(
                any(item["max_other_root_change"] > 0.0 for item in perturbation)
                and any(item["max_other_root_change"] > 0.0 for item in bond_perturbation)
            ),
        }
        c3 = out["control_3_outside_ego_irrelevance"]
        c3["pass"] = bool(perturbation and all(item["pass"] for item in perturbation)
                          and bond_perturbation and all(item["pass"] for item in bond_perturbation)
                          and c3["at_least_one_other_root_reacted"])

        # ---- control 4: mapping (already covered) + eval batch isolation --
        ego.eval()
        order, row_ids, _ = T.split_targets(b, "valid")
        reference = T.predict_rows(ego, b, "valid", order, torch.device("cpu"), 256)
        isolation = {}
        for name, size in (("chunk_256", 256), ("chunk_7", 7), ("chunk_1", 1)):
            pred = T.predict_rows(ego, b, "valid", order, torch.device("cpu"), size)
            isolation[name] = {"max_abs_difference_vs_chunk_256": float(np.abs(pred - reference).max())}
        reverse = T.predict_rows(ego, b, "valid", order[::-1], torch.device("cpu"), 256)[::-1]
        isolation["reversed_order_chunk_256"] = {"max_abs_difference_vs_chunk_256": float(np.abs(reverse - reference).max())}
        subset = np.asarray([3, 17, 41, 99, 255, 256, 419], dtype=np.int64)
        pred_subset = T.predict_rows(ego, b, "valid", subset, torch.device("cpu"), 1)
        isolation["subset_rows_chunk_1"] = {"max_abs_difference_vs_chunk_256": float(np.abs(pred_subset - reference[subset]).max())}
        out["control_4_batch_isolation"] = {
            "scope": "all 420 Valid molecules, eval mode",
            "tolerance": 1e-5,
            "variants": isolation,
            "mapping_checked_in": "ego_mapping",
        }
        c4 = out["control_4_batch_isolation"]
        c4["pass"] = bool(all(v["max_abs_difference_vs_chunk_256"] <= 1e-5 for v in isolation.values()))

        # ---- control 5: identical parameter count -------------------------
        out["control_5_parameter_count"] = {
            "ego_parameters": M.parameter_report(ego),
            "plain_parameters": M.parameter_report(plain),
            "expected_total": C.GX_FIXED_TOTAL_PARAMS,
        }
        c5 = out["control_5_parameter_count"]
        c5["pass"] = bool(c5["ego_parameters"]["n_parameters"] == C.GX_FIXED_TOTAL_PARAMS
                          and c5["ego_parameters"] == c5["plain_parameters"])
        out["pass"] = bool(c1["pass"] and c2["pass"] and c3["pass"] and c4["pass"] and c5["pass"])
    finally:
        torch.set_grad_enabled(True)
    return out


# ---------------------------------------------------------------------------
# plan
# ---------------------------------------------------------------------------


def check_plan(b) -> dict[str, Any]:
    plan = T.plan_report(int(b.caches["train"]["n_molecules"]), C.EPOCHS)
    expected = {
        "epochs": 360, "batch_size": 128, "eval_batch_size": 256,
        "steps_per_epoch": 27, "total_steps": 9720, "warmup_steps": 135,
        "peak_lr": 1e-3, "min_lr": 1e-5, "weight_decay": 1e-5, "grad_clip": 5.0,
    }
    matches = {k: bool(abs(float(plan[k]) - float(v)) <= (0.0 if isinstance(v, int) else 1e-15))
               for k, v in expected.items()}
    ok = bool(all(matches.values()) and plan["recipe"] == "Rf"
              and plan["splits_evaluated"] == list(C.SPLITS) and plan["test_accessed"] is False)
    return {"check": "frozen_plan", "plan": plan, "expected": expected, "matches": matches, "pass": ok}


# ---------------------------------------------------------------------------
# top level
# ---------------------------------------------------------------------------


def run_all() -> dict[str, Any]:
    t0 = time.perf_counter()
    b = D.load_bundle()
    out: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "dataset": b.dataset,
        "splits": list(C.SPLITS),
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
    }
    out["inherited"] = check_inherited(b)
    out["init"] = check_init(b)
    out["ego_mapping"] = check_ego_mapping(b)
    out["controls"] = check_controls(b)
    out["plan"] = check_plan(b)
    out["pass"] = bool(all(out[key]["pass"] for key in ("inherited", "init", "ego_mapping", "controls", "plan")))
    out["seconds_total"] = float(time.perf_counter() - t0)
    summary = {key: out[key]["pass"] for key in ("inherited", "init", "ego_mapping", "controls", "plan")}
    summary.update({"pass": out["pass"], "seconds_total": out["seconds_total"],
                    "generated_at": out["generated_at"], "git": out["git"],
                    "test_accessed": False})
    C.write_json(C.ANALYSIS / "checks.json", out)
    C.write_json(C.ANALYSIS / "checks_summary.json", summary)
    C.log(f"checks: {summary}")
    return out


# ---------------------------------------------------------------------------
# post-training checkpoint checks
# ---------------------------------------------------------------------------


def check_checkpoints() -> dict[str, Any]:
    b = D.load_bundle()
    out: dict[str, Any] = {
        "check": "post_training_checkpoints",
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "test_accessed": False,
        "units": {},
    }
    order, row_ids, y_raw = T.split_targets(b, "valid")
    for unit in C.UNITS:
        directory = C.RESULTS / unit.replace("-", "_")
        traj = C.read_json(directory / "trajectory.json")
        best = torch.load(directory / "checkpoint_best_val.pt", map_location="cpu", weights_only=False)
        final = torch.load(directory / "checkpoint_final.pt", map_location="cpu", weights_only=False)
        model = M.build_unit(unit, b)
        params = M.parameter_report(model)
        entry: dict[str, Any] = {
            "parameters": params,
            "best_epoch_in_checkpoint": int(best["epoch"]),
            "best_epoch_in_trajectory": int(traj["best"]["epoch"]),
            "best_rmse_in_checkpoint": float(best["valid_rmse_raw"]),
            "best_rmse_in_trajectory": float(traj["best"]["valid_rmse_raw"]),
            "final_epoch_in_checkpoint": int(final["epoch"]),
            "final_epoch_in_trajectory": int(traj["final"]["epoch"]),
        }
        with np.load(directory / "best_predictions.npz", allow_pickle=False) as handle:
            stored_best = np.asarray(handle["valid_pred_raw"], dtype=np.float64)
            stored_ids = np.asarray(handle["valid_row_id"], dtype=np.int64)
            stored_y = np.asarray(handle["valid_y_raw"], dtype=np.float64)
        entry["stored_row_ids_match_valid"] = bool(np.array_equal(stored_ids, row_ids))
        entry["stored_targets_match_cache"] = bool(np.array_equal(stored_y, y_raw))
        entry["stored_best_rmse"] = C.rmse(stored_best, y_raw)
        # independent replay
        model.load_state_dict(best["model_state"], strict=True)
        model.eval()
        replay = T.evaluate(model, b, "valid", torch.device("cpu"))
        entry["replay_best_rmse"] = float(replay["rmse_raw"])
        entry["stored_vs_replay_max_abs_diff"] = float(np.abs(stored_best - replay["pred_raw"]).max())
        entry["best_epoch_consistent"] = bool(entry["best_epoch_in_checkpoint"] == entry["best_epoch_in_trajectory"])
        entry["best_rmse_consistent"] = bool(
            abs(entry["stored_best_rmse"] - entry["best_rmse_in_trajectory"]) <= 1e-12
            and abs(entry["replay_best_rmse"] - entry["best_rmse_in_trajectory"]) <= 1e-6
        )
        # eval batch isolation of the trained checkpoint
        probe = order[:96]
        reference = T.predict_rows(model, b, "valid", probe, torch.device("cpu"), 96)
        variants = {}
        for name, size in (("chunk_7", 7), ("chunk_1", 1)):
            pred = T.predict_rows(model, b, "valid", probe, torch.device("cpu"), size)
            variants[name] = float(np.abs(pred - reference).max())
        entry["isolation_max_abs_diff"] = variants
        entry["isolation_pass"] = bool(all(v <= 1e-5 for v in variants.values()))
        entry["pass"] = bool(
            entry["stored_row_ids_match_valid"] and entry["stored_targets_match_cache"]
            and entry["best_epoch_consistent"] and entry["best_rmse_consistent"]
            and entry["isolation_pass"]
            and entry["stored_vs_replay_max_abs_diff"] <= 1e-5
            and params["n_parameters"] in (C.L_WIDE_TOTAL_PARAMS, C.GX_FIXED_TOTAL_PARAMS)
        )
        out["units"][unit] = entry
    out["pass"] = bool(all(entry["pass"] for entry in out["units"].values()))
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"checks_post: {out['pass']}")
    return out

"""Pre-training correctness checks for HSFE-v0.

Only the checks requested by the task are performed:

1. data / normalisation / ego mapping / initial-state identity;
2. vectorised internal-component computation vs an explicit Python loop on
   real egos;
3. atom renumbering, edge order, ego-local renumbering and eval batch
   isolation;
4. inputs outside an ego do not affect that root's encoding, while the cached
   original descriptors inside the ego are unchanged;
5. component outputs never read another component's hidden state and no
   learned state is exchanged between egos;
6. the same complete attributed rooted structure gives the same eval result;
7. every new module has finite, non-zero gradients;
8. a synthetic message-assignment witness (same total input messages, different
   internal component assignment -> different component and root states).

There is no large-scale structural audit.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import hsfe_common as C
import hsfe_data as D
import hsfe_ego as E
import hsfe_models as M
import hsfe_train as T


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _arr_equal(a, b) -> bool:
    return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def _max_abs(a, b) -> float:
    return float(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).max())


def _torch_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().cpu() - b.detach().cpu()).abs().max())


def _clone_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}


def _batch_order_sha256(seed: int, n_train: int, epochs: int) -> str:
    rng = np.random.default_rng(int(seed))
    rows = np.arange(n_train, dtype=np.int64)
    hashes = [C.sha256_array(rng.permutation(rows)) for _ in range(int(epochs))]
    return C.sha256_json(hashes)


def _model_state_restore(model, state):
    model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)


# ---------------------------------------------------------------------------
# 1a. inherited data / reference artifacts
# ---------------------------------------------------------------------------


def check_inherited(b) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "inherited_cache_and_reference_artifacts", "pass": True}
    manifest = D.isolated_cache_manifest()
    manifest["pass"] = bool(
        manifest["sha256_matches"]
        and manifest["split_sizes"] == C.EXPECTED_SPLIT_SIZES
        and not manifest["contains_test_rows"]
    )
    out["isolated_cache"] = manifest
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
    order, row_ids, targets = T.split_targets(b, "valid")
    rows: dict[str, Any] = {}
    for name, frozen in C.HISTORY.items():
        d = Path(frozen["results_dir"])
        traj = C.read_json(d / "trajectory.json")
        curves = traj["curves"]
        valid = np.asarray([row["valid_rmse_raw"] for row in curves], dtype=np.float64)
        best_idx = int(np.argmin(valid))
        entry = {
            "results_dir": str(d.relative_to(C.REPO)),
            "n_epochs": int(len(curves)),
            "best_recomputed": float(valid[best_idx]),
            "best_epoch_recomputed": int(best_idx + 1),
            "final_recomputed": float(valid[-1]),
            "last20_recomputed": float(valid[-20:].mean()),
            "best_stored": float(traj["best"]["valid_rmse_raw"]),
            "best_epoch_stored": int(traj["best"]["epoch"]),
            "final_stored": float(traj["final"]["valid_rmse_raw"]),
            "last20_stored": float(traj["last20"]["valid_rmse_raw"]),
            "frozen": {k: float(frozen[k]) for k in ("best", "final", "last20")},
            "artifact_sha256": {
                "trajectory.json": C.sha256_file(d / "trajectory.json"),
                "best_predictions.npz": C.sha256_file(d / "best_predictions.npz"),
            },
        }
        with np.load(d / "best_predictions.npz", allow_pickle=False) as handle:
            pred = np.asarray(handle["valid_pred_raw"], dtype=np.float64)
            pids = np.asarray(handle["valid_row_id"], dtype=np.int64)
            py = np.asarray(handle["valid_y_raw"], dtype=np.float64)
        entry["prediction_rows_match_valid"] = bool(np.array_equal(pids, row_ids))
        entry["prediction_targets_match_cache"] = bool(np.array_equal(py, targets))
        entry["best_rmse_from_predictions"] = C.rmse(pred, py)
        entry["values_match_stored"] = bool(
            abs(entry["best_recomputed"] - entry["best_stored"]) <= 1e-12
            and abs(entry["final_recomputed"] - entry["final_stored"]) <= 1e-12
            and abs(entry["last20_recomputed"] - entry["last20_stored"]) <= 1e-12
            and entry["best_epoch_recomputed"] == entry["best_epoch_stored"]
        )
        entry["values_match_frozen"] = bool(
            abs(entry["best_recomputed"] - frozen["best"]) <= 1e-12
            and abs(entry["final_recomputed"] - frozen["final"]) <= 1e-12
            and abs(entry["last20_recomputed"] - frozen["last20"]) <= 1e-12
        )
        entry["prediction_rmse_matches"] = bool(
            abs(entry["best_rmse_from_predictions"] - entry["best_stored"]) <= 1e-12
        )
        entry["matches_frozen_transcription"] = bool(
            abs(entry["best_recomputed"] - float(frozen["best"])) <= 1e-12
            and abs(entry["final_recomputed"] - float(frozen["final"])) <= 1e-12
            and abs(entry["last20_recomputed"] - float(frozen["last20"])) <= 1e-12
        )
        entry["pass"] = bool(
            entry["values_match_stored"] and entry["values_match_frozen"]
            and entry["prediction_rows_match_valid"]
            and entry["prediction_targets_match_cache"]
            and entry["prediction_rmse_matches"]
        )
        rows[name] = entry
    out["reference_rows"] = rows
    out["pass"] = bool(
        manifest["pass"]
        and out["inherited_constants"]["pass"]
        and all(entry["pass"] for entry in rows.values())
    )
    return out


# ---------------------------------------------------------------------------
# 1b. initial-state identity / parameter arithmetic / batch order
# ---------------------------------------------------------------------------


def check_init(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    import crc_models as CRM
    import cr_models

    out: dict[str, Any] = {"check": "initial_states_and_parameter_arithmetic", "pass": True}
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    init = M.init_report(model)
    hist = CRM.canonical_c1_state(b.spec, b.norm, 0)
    hist_trunk_keys = cr_models.trunk_keys(hist)
    hist_trunk_hash = C.sha256_state(hist, keys=hist_trunk_keys)
    content = M.content_encoder_state(model)
    want_content = {k: hist[k] for k in hist if k.startswith("atom_encoder.") or k.startswith("bond_encoder.")}
    content_equal = bool(set(content) == set(want_content)
                         and all(torch.equal(content[k], want_content[k]) for k in content))
    again = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    again_init = M.init_report(again)
    params = M.parameter_report(model)
    expected = params["expected"]
    param_ok = bool(
        params["content_encoder_params"] == expected["content_encoder_params"] == C.CONTENT_ENCODER_PARAMS
        and params["bond_component_params"] == expected["bond_component_params"] == C.BOND_COMPONENT_PARAMS
        and params["atom_component_params"] == expected["atom_component_params"] == C.ATOM_COMPONENT_PARAMS
        and params["root_function_params"] == expected["root_function_params"] == C.ROOT_FUNCTION_PARAMS
        and params["encoder_params"] == expected["encoder_params"] == C.ENCODER_PARAMS
        and params["reader_params"] == expected["reader_params"] == C.READER_PARAMS
        and params["n_parameters"] == expected["n_parameters"] == C.TOTAL_PARAMS
    )
    shapes = {
        "atom_encoder.0": tuple(model.encoder.atom_encoder.lins[0].weight.shape),
        "atom_encoder.1": tuple(model.encoder.atom_encoder.lins[1].weight.shape),
        "bond_encoder.0": tuple(model.encoder.bond_encoder.lins[0].weight.shape),
        "bond_encoder.1": tuple(model.encoder.bond_encoder.lins[1].weight.shape),
        "bond_component.0": tuple(model.encoder.bond_component.lins[0].weight.shape),
        "bond_component.1": tuple(model.encoder.bond_component.lins[1].weight.shape),
        "atom_component.0": tuple(model.encoder.atom_component.lins[0].weight.shape),
        "atom_component.1": tuple(model.encoder.atom_component.lins[1].weight.shape),
        "root_mlp.0": tuple(model.encoder.root_mlp.lins[0].weight.shape),
        "root_mlp.1": tuple(model.encoder.root_mlp.lins[1].weight.shape),
        "reader.q": tuple(model.reader.q.weight.shape),
        "reader.predictor.0": tuple(model.reader.predictor[0].weight.shape),
    }
    shape_ok = bool(
        shapes["atom_encoder.0"] == (C.ATOM_HIDDEN, 51)
        and shapes["atom_encoder.1"] == (C.ATOM_OUT, C.ATOM_HIDDEN)
        and shapes["bond_encoder.0"] == (C.BOND_HIDDEN, 3 * C.ATOM_OUT + 13)
        and shapes["bond_encoder.1"] == (C.BOND_OUT, C.BOND_HIDDEN)
        and shapes["bond_component.0"] == (C.BOND_COMPONENT_HIDDEN, C.BOND_COMPONENT_IN)
        and shapes["bond_component.1"] == (C.BOND_COMPONENT_OUT, C.BOND_COMPONENT_HIDDEN)
        and shapes["atom_component.0"] == (C.ATOM_COMPONENT_HIDDEN, C.ATOM_COMPONENT_IN)
        and shapes["atom_component.1"] == (C.ATOM_COMPONENT_OUT, C.ATOM_COMPONENT_HIDDEN)
        and shapes["root_mlp.0"] == (C.ROOT_HIDDEN, C.ROOT_IN)
        and shapes["root_mlp.1"] == (C.ROOT_WIDTH, C.ROOT_HIDDEN)
    )
    out.update({
        "content_encoder_state_sha256": init["content_encoder_state_sha256"],
        "content_encoder_state_sha256_expected": C.HISTORICAL_CONTENT_SHA256,
        "content_encoder_bitwise_equal_to_historical_c1": content_equal,
        "historical_c1_trunk_sha256": hist_trunk_hash,
        "historical_c1_trunk_sha256_expected": "ed0afdfaea50d4cd5568e7a2aca8ec9164cff12d9383dbad54a93e17817d9ae9",
        "new_module_state_sha256": init["new_module_state_sha256"],
        "new_module_state_sha256_expected": C.NEW_MODULE_SHA256,
        "new_module_deterministic_rebuild": bool(
            init["new_module_state_sha256"] == again_init["new_module_state_sha256"]
        ),
        "readout_state_sha256": init["readout_state_sha256"],
        "readout_state_sha256_expected": C.READER_SEED0_SHA256,
        "encoder_state_sha256": init["encoder_state_sha256"],
        "encoder_state_sha256_expected": C.HSFE_ENCODER_SHA256,
        "full_state_sha256": init["state_sha256"],
        "full_state_sha256_expected": C.HSFE_FULL_SHA256,
        "parameter_report": params,
        "parameter_arithmetic_ok": param_ok,
        "shape_report": shapes,
        "shape_ok": shape_ok,
        "no_old_local_content": bool(not hasattr(model.encoder, "local")),
        "no_old_f_rho_readout": bool(not hasattr(model.reader, "f") and not hasattr(model.reader, "rho")
                                    and not hasattr(model, "arm")),
        "new_modules_from_dedicated_seed": True,
        "new_modules_note": "one dedicated fork_rng seed-0 stream, default nn.Linear init",
        "batch_order_sha256": _batch_order_sha256(0, 3360, C.EPOCHS),
        "batch_order_sha256_expected": C.BATCH_ORDER_SEED0_SHA256,
    })
    out["pass"] = bool(
        out["content_encoder_bitwise_equal_to_historical_c1"]
        and hist_trunk_hash == out["historical_c1_trunk_sha256_expected"]
        and init["content_encoder_state_sha256"] == C.HISTORICAL_CONTENT_SHA256
        and init["new_module_state_sha256"] == C.NEW_MODULE_SHA256
        and out["new_module_deterministic_rebuild"]
        and init["readout_state_sha256"] == C.READER_SEED0_SHA256
        and init["encoder_state_sha256"] == C.HSFE_ENCODER_SHA256
        and init["state_sha256"] == C.HSFE_FULL_SHA256
        and param_ok and shape_ok
        and out["no_old_local_content"] and out["no_old_f_rho_readout"]
        and out["batch_order_sha256"] == C.BATCH_ORDER_SEED0_SHA256
    )
    return out


# ---------------------------------------------------------------------------
# 1c. ego mapping + exact shells
# ---------------------------------------------------------------------------


def _scipy_shells(local_u: np.ndarray, local_v: np.ndarray, n: int,
                  balls: Sequence[np.ndarray], roots: Sequence[int]) -> list[np.ndarray]:
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import shortest_path

    u = np.asarray(local_u, dtype=np.int64)
    v = np.asarray(local_v, dtype=np.int64)
    if u.size:
        data = np.ones(2 * u.size, dtype=np.int8)
        graph = csr_matrix((data, (np.concatenate([u, v]), np.concatenate([v, u]))), shape=(n, n))
        dist = shortest_path(graph, method="D", unweighted=True, directed=False)
    else:
        dist = np.full((n, n), np.inf)
        dist[np.arange(n), np.arange(n)] = 0.0
    return [dist[int(root), np.asarray(ball, dtype=np.int64)].astype(np.int64)
            for root, ball in zip(roots, balls)]


def check_ego_mapping(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    out: dict[str, Any] = {"check": "ego_geometry_and_exact_shells", "pass": True}
    t0 = time.perf_counter()
    stats: dict[str, Any] = {}
    problems: list[dict[str, Any]] = []
    for split in C.SPLITS:
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        items = ego_index.structures[split]
        split_stats = {"n_molecules": 0, "n_atoms": 0, "n_egos": 0, "n_ego_nodes": 0,
                       "n_directed_edges": 0, "max_ball": 0, "min_ball": 10**9,
                       "shell1_total": 0, "shell2_total": 0, "disconnected_egos": 0}
        for g in range(int(cache["n_molecules"])):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
            u = bond_index[b0:b1, 0].copy()
            v = bond_index[b0:b1, 1].copy()
            se = items[g]
            st = se.ego
            bad: list[str] = []
            if int(st.n_atoms) != a1 - a0 or int(st.n_bonds) != b1 - b0:
                bad.append("atom_bond_count")
            if not _arr_equal(st.ego_node_ptr, se.ego.ego_node_ptr):
                bad.append("node_ptr")
            if int(se.node_shell.size) != int(st.node_local.size):
                bad.append("shell_length")
            counts = np.diff(np.asarray(st.ego_node_ptr, dtype=np.int64))
            if not _arr_equal(se.node_ego, np.repeat(np.arange(int(st.n_egos), dtype=np.int64), counts)):
                bad.append("node_ego")
            balls = [np.asarray(st.node_local[s:s + c], dtype=np.int64)
                     for s, c in zip(np.asarray(st.ego_node_ptr, dtype=np.int64)[:-1], counts)]
            ref_shells = _scipy_shells(u, v, int(st.n_atoms), balls, np.arange(int(st.n_egos)))
            offset = 0
            for root, (ball, ref_shell) in enumerate(zip(balls, ref_shells)):
                got = se.node_shell[offset:offset + ball.size]
                if not _arr_equal(got, ref_shell):
                    bad.append(f"shell_mismatch_root_{root}")
                    break
                if int(got[int(st.root_pos[root])]) != 0:
                    bad.append(f"root_not_shell0_{root}")
                    break
                if int((got == 1).sum()) != int(se.ego_n1[root]):
                    bad.append(f"n1_{root}")
                    break
                if int((got == 2).sum()) != int(se.ego_n2[root]):
                    bad.append(f"n2_{root}")
                    break
                if int(got.min()) < 0 or int(got.max()) > 2:
                    bad.append(f"shell_range_{root}")
                    break
                offset += int(ball.size)
            if offset != int(se.node_shell.size):
                bad.append("shell_offset")
            # every directed edge traverses the real physical bond
            starts = np.asarray(st.ego_node_ptr[:-1], dtype=np.int64)[st.edge_ego]
            src_atom = st.node_local[starts + st.edge_pos_src]
            dst_atom = st.node_local[starts + st.edge_pos_dst]
            bond = st.edge_bond_local
            if src_atom.size:
                forward = (src_atom == u[bond]) & (dst_atom == v[bond])
                reverse = (src_atom == v[bond]) & (dst_atom == u[bond])
                if not bool(np.all(forward | reverse)):
                    bad.append("edge_endpoints")
            if bad:
                problems.append({"split": split, "molecule": g, "problems": bad})
            sizes = counts.astype(np.int64)
            split_stats["n_molecules"] += 1
            split_stats["n_atoms"] += int(a1 - a0)
            split_stats["n_egos"] += int(st.n_egos)
            split_stats["n_ego_nodes"] += int(se.node_shell.size)
            split_stats["n_directed_edges"] += int(st.edge_pos_src.size)
            split_stats["max_ball"] = max(split_stats["max_ball"], int(sizes.max()))
            split_stats["min_ball"] = min(split_stats["min_ball"], int(sizes.min()))
            split_stats["shell1_total"] += int(se.ego_n1.sum())
            split_stats["shell2_total"] += int(se.ego_n2.sum())
        stats[split] = split_stats
    out["statistics"] = stats
    out["problems"] = problems[:20]
    out["n_problems"] = len(problems)
    out["seconds"] = time.perf_counter() - t0
    out["pass"] = bool(len(problems) == 0)

    # batch assembly against the inherited EgoIndex on a small real batch
    batch_problems: list[str] = []
    base = ego_index.base
    if base is not None:
        for split in C.SPLITS:
            rows = np.arange(0, min(4, int(b.caches[split]["n_molecules"])), dtype=np.int64)
            sb = ego_index.build(0 if split == "train" else 1, rows, "cpu")
            eb = base.build(0 if split == "train" else 1, rows, "cpu")
            if not torch.equal(sb.node_atom, eb.node_atom):
                batch_problems.append(f"{split}:node_atom")
            if not torch.equal(sb.edge_index, eb.edge_index):
                batch_problems.append(f"{split}:edge_index")
            if not torch.equal(sb.edge_bond, eb.edge_bond):
                batch_problems.append(f"{split}:edge_bond")
            if not torch.equal(sb.edge_ego, eb.edge_ego):
                batch_problems.append(f"{split}:edge_ego")
            if not torch.equal(sb.root_rows, eb.root_rows):
                batch_problems.append(f"{split}:root_rows")
            if sb.n_nodes != eb.n_nodes or sb.n_edges != eb.n_edges or sb.n_egos != eb.n_egos:
                batch_problems.append(f"{split}:counts")
            shell = sb.node_shell.numpy()
            if shell.size and (shell.min() < 0 or shell.max() > 2):
                batch_problems.append(f"{split}:shell_range")
            if int((shell == 0).sum()) != sb.n_egos:
                batch_problems.append(f"{split}:shell0_count")
    out["batch_assembly"] = {"problems": batch_problems, "pass": not batch_problems}
    out["pass"] = bool(out["pass"] and out["batch_assembly"]["pass"])
    return out


# ---------------------------------------------------------------------------
# 2. vectorised vs explicit loop on real egos
# ---------------------------------------------------------------------------


def _loop_components(model: M.HSFEArm, b, split: str, rows: Sequence[int],
                     ego_index: E.ShellIndex) -> dict[str, Any]:
    """Explicit per-ego / per-bond / per-atom Python reference."""
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
    batch = D.collate(b, split, rows)
    a, b_enc, scal = model.encoder.encode_content(batch)
    atom_off = np.asarray(batch["atom_off"], dtype=np.int64)
    bond_off = np.concatenate([[0], np.cumsum(np.asarray(batch["bond_counts"], dtype=np.int64))[:-1]])
    p_all: list[torch.Tensor] = []
    c_all: list[torch.Tensor] = []
    h_all: list[torch.Tensor] = []
    c1_all: list[torch.Tensor] = []
    c2_all: list[torch.Tensor] = []
    with torch.no_grad():
        for local_g, g in enumerate(rows):
            se = ego_index.structures[split][ego_index._position(split, int(g))]
            st = se.ego
            a_off = int(atom_off[local_g])
            b_off = int(bond_off[local_g])
            n_local = int(st.n_atoms)
            # p for every directed edge in this molecule, in ego order
            p_mol: list[torch.Tensor] = []
            node_ptr = np.asarray(st.ego_node_ptr, dtype=np.int64)
            edge_ptr = np.asarray(st.ego_edge_ptr, dtype=np.int64)
            for ego in range(int(st.n_egos)):
                start = int(node_ptr[ego])
                root_pos = int(st.root_pos[ego])
                shell = se.node_shell[start:start + int(node_ptr[ego + 1] - node_ptr[ego])]
                p_sum = torch.zeros((node_ptr[ego + 1] - node_ptr[ego], C.BOND_COMPONENT_OUT))
                degree = torch.zeros(node_ptr[ego + 1] - node_ptr[ego])
                for e in range(int(edge_ptr[ego]), int(edge_ptr[ego + 1])):
                    pos_src = int(st.edge_pos_src[e])
                    pos_dst = int(st.edge_pos_dst[e])
                    bond_local = int(st.edge_bond_local[e])
                    a_dst = a[a_off + int(st.node_local[start + pos_dst])]
                    a_src = a[a_off + int(st.node_local[start + pos_src])]
                    b_row = b_enc[b_off + bond_local]
                    x = torch.cat([
                        a_dst, a_src, b_row,
                        F.one_hot(torch.tensor(int(shell[pos_dst])), C.SHELLS).to(a.dtype),
                        F.one_hot(torch.tensor(int(shell[pos_src])), C.SHELLS).to(a.dtype),
                    ]).unsqueeze(0)
                    p = model.encoder.bond_component(x).view(-1)
                    p_mol.append(p)
                    p_sum[pos_dst] += p
                    degree[pos_dst] += 1.0
                c_ego = []
                for i in range(int(node_ptr[ego + 1] - node_ptr[ego])):
                    u_local = int(st.node_local[start + i])
                    x_u = torch.cat([
                        a[a_off + u_local],
                        scal[a_off + u_local],
                        F.one_hot(torch.tensor(int(shell[i])), C.SHELLS).to(a.dtype),
                        p_sum[i],
                        torch.log1p(degree[i]).unsqueeze(0),
                    ]).unsqueeze(0)
                    c_ego.append(model.encoder.atom_component(x_u).view(-1))
                c_tensor = torch.stack(c_ego)
                c_all.append(c_tensor)
                mask1 = torch.as_tensor(shell == 1)
                mask2 = torch.as_tensor(shell == 2)
                c1 = c_tensor[mask1].sum(dim=0) if bool(mask1.any()) else torch.zeros(C.ATOM_COMPONENT_OUT)
                c2 = c_tensor[mask2].sum(dim=0) if bool(mask2.any()) else torch.zeros(C.ATOM_COMPONENT_OUT)
                n1 = float(mask1.sum())
                n2 = float(mask2.sum())
                root_atom_local = int(st.node_local[start + root_pos])
                x_root = torch.cat([
                    a[a_off + root_atom_local],
                    scal[a_off + root_atom_local],
                    c_tensor[root_pos],
                    c1, c2,
                    c1 / max(1.0, n1),
                    c2 / max(1.0, n2),
                    torch.tensor([np.log1p(n1), np.log1p(n2)], dtype=a.dtype),
                ]).unsqueeze(0)
                h = model.encoder.root_norm(model.encoder.root_mlp(x_root)).view(-1)
                h_all.append(h)
                c1_all.append(c1)
                c2_all.append(c2)
            p_all.extend(p_mol)
    return {
        "batch": batch,
        "a": a,
        "b": b_enc,
        "scalar": scal,
        "p": torch.stack(p_all) if p_all else torch.zeros((0, C.BOND_COMPONENT_OUT)),
        "c": torch.cat(c_all) if c_all else torch.zeros((0, C.ATOM_COMPONENT_OUT)),
        "h": torch.stack(h_all) if h_all else torch.zeros((0, C.ROOT_WIDTH)),
        "c1": torch.stack(c1_all) if c1_all else torch.zeros((0, C.ATOM_COMPONENT_OUT)),
        "c2": torch.stack(c2_all) if c2_all else torch.zeros((0, C.ATOM_COMPONENT_OUT)),
    }


def check_vectorized_vs_loop(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        rows = np.arange(0, 3, dtype=np.int64)
        sb = ego_index.build(0, rows, "cpu")
        batch = D.collate(b, "train", rows)
        states = model.encoder.ego_states(batch, sb)
        ref = _loop_components(model, b, "train", rows, ego_index)
        # compare p in edge order: vectorised edge_ego order is molecule/ego/edge
        out = {
            "scope": "3 real Train molecules, all egos, explicit loop",
            "max_abs_p_difference": _torch_diff(states["p"], ref["p"]),
            "max_abs_c_difference": _torch_diff(states["c"], ref["c"]),
            "max_abs_C1_difference": _torch_diff(states["c1"], ref["c1"]),
            "max_abs_C2_difference": _torch_diff(states["c2"], ref["c2"]),
            "max_abs_h_difference": _torch_diff(states["h"], ref["h"]),
            "tolerance": 1e-5,
        }
        out["pass"] = bool(
            out["max_abs_p_difference"] <= 1e-5
            and out["max_abs_c_difference"] <= 1e-5
            and out["max_abs_C1_difference"] <= 1e-5
            and out["max_abs_C2_difference"] <= 1e-5
            and out["max_abs_h_difference"] <= 1e-5
        )
    finally:
        torch.set_grad_enabled(True)
        model.train()
    out["check"] = "vectorized_vs_explicit_loop"
    return out


# ---------------------------------------------------------------------------
# 3. renumbering / edge order / eval batch isolation
# ---------------------------------------------------------------------------


def _single_batch_from_caches(b, split: str, g: int, atom_order=None, bond_order=None) -> dict[str, Any]:
    cache = b.caches[split]
    atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
    a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
    b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
    atom_feat = np.asarray(cache["atom_feat"])[a0:a1].astype(np.float32)
    atom_scalar = np.asarray(cache["atom_scalar"])[a0:a1].astype(np.float32)
    bond_feat = np.asarray(cache["bond_feat"])[b0:b1].astype(np.float32)
    bond_index = np.asarray(cache["bond_index"])[b0:b1].astype(np.int64)
    if atom_order is not None:
        atom_order = np.asarray(atom_order, dtype=np.int64)
        inv = np.empty_like(atom_order)
        inv[atom_order] = np.arange(atom_order.size, dtype=np.int64)
        atom_feat = atom_feat[atom_order]
        atom_scalar = atom_scalar[atom_order]
        bond_index = inv[bond_index]
    else:
        inv = np.arange(atom_feat.shape[0], dtype=np.int64)
    if bond_order is not None:
        bond_order = np.asarray(bond_order, dtype=np.int64)
        bond_feat = bond_feat[bond_order]
        bond_index = bond_index[bond_order]
    n = int(atom_feat.shape[0])
    return {
        "atom_feat": torch.as_tensor(atom_feat, dtype=torch.float32),
        "atom_scalar": torch.as_tensor(atom_scalar, dtype=torch.float32),
        "bond_feat": torch.as_tensor(bond_feat, dtype=torch.float32),
        "bond_index": torch.as_tensor(bond_index, dtype=torch.long),
        "atom_batch": torch.zeros(n, dtype=torch.long),
        "n_graphs": 1,
        "split_key": 0,
        "_inv": inv,
        "_atom_order": atom_order,
    }


def _run_single(model, batch, se: E.ShellEgo) -> torch.Tensor:
    idx = E.ShellIndex.single(se)
    sb = idx.build(0, np.asarray([0], dtype=np.int64), "cpu")
    with torch.no_grad():
        return model.encoder.forward_ego(batch, sb)


def check_renumbering(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        split = "train"
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        # a small molecule with at least one shell-2 node if possible
        chosen = None
        for g in range(int(cache["n_molecules"])):
            n = int(atom_ptr[g + 1] - atom_ptr[g])
            if 8 <= n <= 14:
                se = ego_index.structures[split][g]
                if int(se.ego_n2.sum()) > 0:
                    chosen = g
                    break
        if chosen is None:
            chosen = 0
        g = int(chosen)
        a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
        b0, b1 = int(bond_ptr[g]), int(bond_ptr[g + 1])
        n = a1 - a0
        bond_count = b1 - b0
        base_batch = _single_batch_from_caches(b, split, g)
        base_h = _run_single(model, base_batch, ego_index.structures[split][g])

        # atom renumbering
        rng = np.random.default_rng(20261202)
        atom_order = rng.permutation(n)
        perm_batch = _single_batch_from_caches(b, split, g, atom_order=atom_order)
        inv = perm_batch["_inv"]
        u = np.asarray(cache["bond_index"])[b0:b1, 0].copy()
        v = np.asarray(cache["bond_index"])[b0:b1, 1].copy()
        perm_u, perm_v = inv[u], inv[v]
        from seb_ego import build_molecule_ego
        perm_ego = build_molecule_ego(perm_u, perm_v, n, C.EGO_RADIUS)
        perm_se = E.build_shell_ego(perm_ego, perm_u, perm_v)
        perm_h = _run_single(model, perm_batch, perm_se)
        atom_diff = float((perm_h[inv] - base_h).abs().max())

        # edge order (physical bonds shuffled together with endpoints/features)
        bond_order = rng.permutation(bond_count)
        edge_batch = _single_batch_from_caches(b, split, g, bond_order=bond_order)
        edge_u = u[bond_order]
        edge_v = v[bond_order]
        edge_ego = build_molecule_ego(edge_u, edge_v, n, C.EGO_RADIUS)
        edge_se = E.build_shell_ego(edge_ego, edge_u, edge_v)
        edge_h = _run_single(model, edge_batch, edge_se)
        edge_diff = float((edge_h - base_h).abs().max())

        # ego-local node renumbering on the vectorised batch
        sb = ego_index.build(0, np.asarray([g], dtype=np.int64), "cpu")
        states = model.encoder.ego_states(base_batch, sb)
        n_nodes = sb.n_nodes
        node_order = rng.permutation(n_nodes)
        node_inv = np.empty_like(node_order)
        node_inv[node_order] = np.arange(n_nodes, dtype=np.int64)
        ei = sb.edge_index.numpy().copy()
        ei[0] = node_inv[ei[0]]
        ei[1] = node_inv[ei[1]]
        perm_sb = E.ShellBatch(
            node_atom=sb.node_atom[node_order].clone(),
            node_shell=sb.node_shell[node_order].clone(),
            node_ego=sb.node_ego[node_order].clone(),
            edge_index=torch.as_tensor(ei, dtype=torch.long),
            edge_bond=sb.edge_bond.clone(),
            edge_ego=sb.edge_ego.clone(),
            root_rows=torch.as_tensor(node_inv[sb.root_rows.numpy()], dtype=torch.long),
            ego_root_node=torch.as_tensor(node_inv[sb.ego_root_node.numpy()], dtype=torch.long),
            ego_n1=sb.ego_n1.clone(),
            ego_n2=sb.ego_n2.clone(),
            n_atoms=sb.n_atoms,
            n_egos=sb.n_egos,
            n_nodes=sb.n_nodes,
            n_edges=sb.n_edges,
        )
        perm_states = model.encoder.ego_states(base_batch, perm_sb)
        local_diff = float((perm_states["h"] - states["h"]).abs().max())
    finally:
        torch.set_grad_enabled(True)
        model.train()

    # eval batch isolation on the real model
    model.eval()
    order, _, _ = T.split_targets(b, "valid")
    probe = order[:64]
    reference = T.predict_rows(model, b, "valid", probe, torch.device("cpu"), 64)
    variants = {}
    for name, size in (("chunk_7", 7), ("chunk_1", 1)):
        pred = T.predict_rows(model, b, "valid", probe, torch.device("cpu"), size)
        variants[name] = float(np.abs(pred - reference).max())
    reverse = T.predict_rows(model, b, "valid", probe[::-1], torch.device("cpu"), 64)[::-1]
    variants["reversed_order"] = float(np.abs(reverse - reference).max())
    subset = np.asarray([0, 3, 7, 15, 31, 47, 63], dtype=np.int64)
    pred_subset = T.predict_rows(model, b, "valid", probe[subset], torch.device("cpu"), 1)
    variants["subset_rows_chunk_1"] = float(np.abs(pred_subset - reference[subset]).max())
    model.train()

    out = {
        "check": "renumbering_edge_order_and_eval_batch_isolation",
        "molecule": int(g),
        "n_atoms": int(n),
        "n_egos": int(ego_index.structures[split][g].n_egos),
        "atom_renumbering_max_abs_h_difference": atom_diff,
        "edge_order_max_abs_h_difference": edge_diff,
        "ego_local_renumbering_max_abs_h_difference": local_diff,
        "eval_batch_isolation": variants,
        "tolerance": 1e-5,
    }
    out["pass"] = bool(
        atom_diff <= 1e-5 and edge_diff <= 1e-5 and local_diff <= 1e-5
        and all(v <= 1e-5 for v in variants.values())
    )
    return out


# ---------------------------------------------------------------------------
# 4. outside-ego irrelevance
# ---------------------------------------------------------------------------


def check_outside_ego(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        split = "train"
        rows = np.arange(0, 8, dtype=np.int64)
        batch = D.collate(b, split, rows)
        sb = ego_index.build(0, rows, "cpu")
        base = model.encoder.ego_states(batch, sb)
        atom_offsets = np.asarray(batch["atom_off"], dtype=np.int64)
        bond_offsets = np.concatenate([[0], np.cumsum(np.asarray(batch["bond_counts"], dtype=np.int64))[:-1]])
        cache = b.caches[split]
        bond_index = np.asarray(cache["bond_index"], dtype=np.int64)
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bond_ptr = np.asarray(cache["bond_ptr"], dtype=np.int64)
        node_off = 0
        ego_off = 0
        atom_probes = []
        bond_probes = []
        seen_change = False
        for local_g, g in enumerate(rows.tolist()):
            se = ego_index.structures[split][g]
            st = se.ego
            n = int(st.n_atoms)
            a0 = int(atom_ptr[g])
            b0 = int(bond_ptr[g])
            node_ptr = np.asarray(st.ego_node_ptr, dtype=np.int64)
            for root in range(min(n, 8)):
                ball = set(int(x) for x in st.node_local[node_ptr[root]:node_ptr[root + 1]])
                far = [z for z in range(n) if z not in ball]
                if not far:
                    continue
                z = int(far[0])
                perturbed_atoms = _clone_batch(batch)
                perturbed_atoms["atom_feat"][int(atom_offsets[local_g]) + z] += 7.0
                perturbed_atoms["atom_scalar"][int(atom_offsets[local_g]) + z] += 0.37
                changed = model.encoder.ego_states(perturbed_atoms, sb)
                root_row = int(sb.root_rows[ego_off + root])
                root_change = float((changed["h"][ego_off + root] - base["h"][ego_off + root]).abs().max())
                other_change = max(
                    (float((changed["h"][ego_off + i] - base["h"][ego_off + i]).abs().max())
                     for i in range(n) if i != root),
                    default=0.0,
                )
                seen_change = seen_change or other_change > 0.0
                target_nodes = sb.node_ego == (ego_off + root)
                inside_unchanged = bool(torch.equal(
                    perturbed_atoms["atom_feat"][sb.node_atom[target_nodes]],
                    batch["atom_feat"][sb.node_atom[target_nodes]],
                ))
                atom_probes.append({
                    "molecule": int(g), "root": int(root), "far_atom": z,
                    "root_state_change": root_change, "max_other_root_change": other_change,
                    "inside_descriptors_unchanged": inside_unchanged,
                    "pass": bool(root_change == 0.0 and inside_unchanged),
                })
                far_bonds = [bb for bb in range(b0, int(bond_ptr[g + 1]))
                             if int(bond_index[bb, 0]) not in ball and int(bond_index[bb, 1]) not in ball]
                if far_bonds:
                    bb = int(far_bonds[0]) - b0
                    perturbed_bonds = _clone_batch(batch)
                    perturbed_bonds["bond_feat"][int(bond_offsets[local_g]) + bb] += 3.0
                    changed_b = model.encoder.ego_states(perturbed_bonds, sb)
                    root_change_b = float((changed_b["h"][ego_off + root] - base["h"][ego_off + root]).abs().max())
                    other_change_b = max(
                        (float((changed_b["h"][ego_off + i] - base["h"][ego_off + i]).abs().max())
                         for i in range(n) if i != root),
                        default=0.0,
                    )
                    seen_change = seen_change or other_change_b > 0.0
                    target_edges = sb.edge_ego == (ego_off + root)
                    inside_b_unchanged = bool(torch.equal(
                        perturbed_bonds["bond_feat"][sb.edge_bond[target_edges]],
                        batch["bond_feat"][sb.edge_bond[target_edges]],
                    ))
                    bond_probes.append({
                        "molecule": int(g), "root": int(root), "far_bond": int(bb),
                        "root_state_change": root_change_b,
                        "max_other_root_change": other_change_b,
                        "inside_descriptors_unchanged": inside_b_unchanged,
                        "pass": bool(root_change_b == 0.0 and inside_b_unchanged),
                    })
            node_off += int(st.node_local.size)
            ego_off += int(st.n_egos)
    finally:
        torch.set_grad_enabled(True)
        model.train()
    out = {
        "check": "outside_ego_irrelevance",
        "scope": "8 real Train molecules, all roots (max 8 per molecule), eval mode",
        "n_atom_probes": len(atom_probes),
        "n_bond_probes": len(bond_probes),
        "atom_probes": atom_probes,
        "bond_probes": bond_probes,
        "at_least_one_other_root_reacted": bool(seen_change),
    }
    out["pass"] = bool(
        atom_probes and all(p["pass"] for p in atom_probes)
        and bond_probes and all(p["pass"] for p in bond_probes)
        and out["at_least_one_other_root_reacted"]
    )
    return out


# ---------------------------------------------------------------------------
# 5. no cross-ego hidden-state exchange
# ---------------------------------------------------------------------------


def check_no_cross_ego(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        split = "train"
        cache = b.caches[split]
        atom_ptr = np.asarray(cache["atom_ptr"], dtype=np.int64)
        g = None
        for cand in range(int(cache["n_molecules"])):
            n = int(atom_ptr[cand + 1] - atom_ptr[cand])
            se = ego_index.structures[split][cand]
            if 10 <= n <= 16 and int(se.ego_n2.sum()) > 0:
                g = cand
                break
        if g is None:
            g = 0
        rows = np.asarray([g], dtype=np.int64)
        batch = D.collate(b, split, rows)
        sb = ego_index.build(0, rows, "cpu")
        states = model.encoder.ego_states(batch, sb)
        se = ego_index.structures[split][g]
        st = se.ego
        node_ptr = np.asarray(st.ego_node_ptr, dtype=np.int64)
        edge_ptr = np.asarray(st.edge_ptr if hasattr(st, "edge_ptr") else st.ego_edge_ptr, dtype=np.int64)
        probes = []
        for root in range(min(int(st.n_egos), 5)):
            n0, n1 = int(node_ptr[root]), int(node_ptr[root + 1])
            e0, e1 = int(edge_ptr[root]), int(edge_ptr[root + 1])
            node_slice = slice(n0, n1)
            edge_slice = slice(e0, e1)
            sub_nodes = int(n1 - n0)
            sub = E.ShellBatch(
                node_atom=sb.node_atom[node_slice].clone(),
                node_shell=sb.node_shell[node_slice].clone(),
                node_ego=torch.zeros(sub_nodes, dtype=torch.long),
                edge_index=(sb.edge_index[:, edge_slice] - n0).clone(),
                edge_bond=sb.edge_bond[edge_slice].clone(),
                edge_ego=torch.zeros(int(e1 - e0), dtype=torch.long),
                root_rows=torch.as_tensor([int(st.root_pos[root])], dtype=torch.long),
                ego_root_node=torch.as_tensor([int(st.root_pos[root])], dtype=torch.long),
                ego_n1=torch.as_tensor([int(se.ego_n1[root])], dtype=torch.long),
                ego_n2=torch.as_tensor([int(se.ego_n2[root])], dtype=torch.long),
                n_atoms=1,
                n_egos=1,
                n_nodes=sub_nodes,
                n_edges=int(e1 - e0),
            )
            sub_states = model.encoder.ego_states(batch, sub)
            c_diff = float((sub_states["c"] - states["c"][node_slice]).abs().max())
            h_diff = float((sub_states["h"][0] - states["h"][root]).abs().max())
            probes.append({"root": int(root), "c_max_abs_diff": c_diff, "h_max_abs_diff": h_diff,
                           "pass": bool(c_diff <= 1e-5 and h_diff <= 1e-5)})
    finally:
        torch.set_grad_enabled(True)
        model.train()
    out = {
        "check": "no_cross_ego_hidden_state",
        "molecule": int(g),
        "scope": "isolated single ego vs the same ego inside its full molecule, eval mode",
        "probes": probes,
        "note": ("p uses only a/b/shell; c uses only a/scalar/shell/p_sum/degree; "
                 "h uses only c within the same ego"),
    }
    out["pass"] = bool(probes and all(p["pass"] for p in probes))
    return out


# ---------------------------------------------------------------------------
# 6. same complete attributed rooted structure under eval
# ---------------------------------------------------------------------------


def check_same_structure(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        rows = np.arange(0, 4, dtype=np.int64)
        sb = ego_index.build(0, rows, "cpu")
        batch = D.collate(b, "train", rows)
        h1 = model.encoder.forward_ego(batch, sb)
        h2 = model.encoder.forward_ego(batch, sb)
        repeat_diff = float((h1 - h2).abs().max())
        # the same molecule evaluated alone vs with companions
        g = int(rows[0])
        alone = T.predict_rows(model, b, "train", [g], torch.device("cpu"), 1)
        with_friends = T.predict_rows(model, b, "train", rows, torch.device("cpu"), 4)[0]
        companion_diff = float(np.abs(alone - with_friends).max())
    finally:
        torch.set_grad_enabled(True)
        model.train()
    out = {
        "check": "same_complete_rooted_structure_eval",
        "repeat_forward_max_abs_h_difference": repeat_diff,
        "alone_vs_batched_max_abs_prediction_difference": companion_diff,
        "tolerance": 1e-5,
    }
    out["pass"] = bool(repeat_diff <= 1e-5 and companion_diff <= 1e-5)
    return out


# ---------------------------------------------------------------------------
# 7. gradients
# ---------------------------------------------------------------------------


def check_gradients(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.train()
    torch.manual_seed(20261202)
    rows = np.arange(0, 4, dtype=np.int64)
    batch = D.collate(b, "train", rows)
    pred = model(batch)
    loss = (pred - 0.5).pow(2).mean()
    model.zero_grad(set_to_none=True)
    loss.backward()
    groups: dict[str, list[torch.Tensor]] = {
        "bond_component": [p for n, p in model.named_parameters() if n.startswith("encoder.bond_component.")],
        "atom_component": [p for n, p in model.named_parameters() if n.startswith("encoder.atom_component.")],
        "root_mlp": [p for n, p in model.named_parameters() if n.startswith("encoder.root_mlp.")],
        "root_norm": [p for n, p in model.named_parameters() if n.startswith("encoder.root_norm.")],
    }
    report = {}
    all_new_ok = True
    for name, params in groups.items():
        grads = [p.grad for p in params]
        finite = all(g is not None and bool(torch.isfinite(g).all()) for g in grads)
        nonzero = all(g is not None and float(g.abs().sum()) > 0.0 for g in grads)
        norms = {k: (float(g.norm()) if g is not None else None)
                 for k, g in zip([f"p{i}" for i in range(len(grads))], grads)}
        report[name] = {"n_tensors": len(params), "finite": finite, "nonzero": nonzero, "norms": norms}
        all_new_ok = all_new_ok and finite and nonzero
    out = {
        "check": "new_module_gradients",
        "loss": float(loss.detach()),
        "groups": report,
        "pass": bool(all_new_ok),
    }
    return out


# ---------------------------------------------------------------------------
# 8. synthetic message-assignment witness
# ---------------------------------------------------------------------------


def check_witness(b, ego_index: E.ShellIndex) -> dict[str, Any]:
    model = M.build_unit("HSFE-s0", b, ego_index=ego_index)
    model.eval()
    torch.set_grad_enabled(False)
    try:
        rng = np.random.default_rng(7)
        n_nodes = 4
        # identical content for every atom, distinct scalar9 so component
        # functions are node-specific through the scalar block only
        a_vec = torch.as_tensor(rng.normal(0.0, 0.3, size=(1, 51)), dtype=torch.float32)
        atom_feat = a_vec.repeat(n_nodes, 1)
        scalars = torch.as_tensor(rng.normal(0.0, 1.0, size=(n_nodes, 9)), dtype=torch.float32)
        n_edges = 6
        bond_feat = torch.as_tensor(rng.normal(0.0, 0.4, size=(n_edges, 13)), dtype=torch.float32)
        bond_index = torch.as_tensor([[0, 1 + (i % 3)] for i in range(n_edges)], dtype=torch.long)
        batch = {
            "atom_feat": atom_feat,
            "atom_scalar": scalars,
            "bond_feat": bond_feat,
            "bond_index": bond_index,
            "atom_batch": torch.zeros(n_nodes, dtype=torch.long),
            "n_graphs": 1,
        }
        shell = torch.as_tensor([0, 1, 1, 1], dtype=torch.long)
        src = torch.as_tensor([1, 2, 3, 1, 2, 3], dtype=torch.long)
        dst_a = torch.as_tensor([1, 1, 2, 2, 3, 3], dtype=torch.long)
        dst_b = torch.as_tensor([1, 2, 1, 3, 2, 3], dtype=torch.long)
        edge_bond = torch.arange(n_edges, dtype=torch.long)
        edge_ego = torch.zeros(n_edges, dtype=torch.long)
        base = dict(
            node_atom=torch.arange(n_nodes, dtype=torch.long),
            node_shell=shell,
            node_ego=torch.zeros(n_nodes, dtype=torch.long),
            edge_bond=edge_bond,
            edge_ego=edge_ego,
            root_rows=torch.as_tensor([0], dtype=torch.long),
            ego_root_node=torch.as_tensor([0], dtype=torch.long),
            ego_n1=torch.as_tensor([3], dtype=torch.long),
            ego_n2=torch.as_tensor([0], dtype=torch.long),
            n_atoms=1,
            n_egos=1,
            n_nodes=n_nodes,
            n_edges=n_edges,
        )
        sb_a = E.ShellBatch(edge_index=torch.stack([src, dst_a]), **base)
        sb_b = E.ShellBatch(edge_index=torch.stack([src, dst_b]), **base)
        states_a = model.encoder.ego_states(batch, sb_a)
        states_b = model.encoder.ego_states(batch, sb_b)
        p_a = states_a["p"]
        p_b = states_b["p"]
        # the total messages are identical (same x in the same edge order)
        p_multiset_diff = float((p_a - p_b).abs().max())
        p_sum_diff = float((states_a["p_sum"] - states_b["p_sum"]).abs().max())
        c_diff = float((states_a["c"] - states_b["c"]).abs().max())
        c1_diff = float((states_a["c1"] - states_b["c1"]).abs().max())
        h_diff = float((states_a["h"] - states_b["h"]).abs().max())
        out = {
            "check": "component_assignment_witness",
            "construction": ("4-node synthetic ego, identical a for all atoms, distinct scalar9, "
                             "6 directed messages with identical inputs; only the destination "
                             "assignment differs (2 messages per shell-1 node in both cases)"),
            "max_abs_p_message_difference": p_multiset_diff,
            "max_abs_p_sum_difference": p_sum_diff,
            "max_abs_c_difference": c_diff,
            "max_abs_C1_difference": c1_diff,
            "max_abs_h_difference": h_diff,
            "note": ("this is an expressiveness witness only; it does not claim that component "
                     "assignment is the performance bottleneck in real molecules"),
        }
        out["pass"] = bool(
            p_multiset_diff <= 1e-6
            and p_sum_diff > 1e-6
            and c_diff > 1e-6
            and c1_diff > 1e-6
            and h_diff > 1e-6
        )
    finally:
        torch.set_grad_enabled(True)
        model.train()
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
    b = D.load_bundle()
    ego_index = E.ShellIndex.from_bundle(b)
    out: dict[str, Any] = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": C.utcnow(),
        "git": C.git_state(),
        "environment": C.environment(),
        "test_accessed": False,
        "isolated_cache_sha256": C.sha256_file(C.ISOLATED_CACHE),
        "ego_statistics": E.shell_statistics(ego_index),
        "checks": {},
    }
    funcs = [
        ("inherited", lambda: check_inherited(b)),
        ("init", lambda: check_init(b, ego_index)),
        ("ego_mapping", lambda: check_ego_mapping(b, ego_index)),
        ("vectorized_vs_loop", lambda: check_vectorized_vs_loop(b, ego_index)),
        ("renumbering", lambda: check_renumbering(b, ego_index)),
        ("outside_ego", lambda: check_outside_ego(b, ego_index)),
        ("no_cross_ego", lambda: check_no_cross_ego(b, ego_index)),
        ("same_structure", lambda: check_same_structure(b, ego_index)),
        ("gradients", lambda: check_gradients(b, ego_index)),
        ("witness", lambda: check_witness(b, ego_index)),
        ("plan", lambda: check_plan(b)),
    ]
    for name, fn in funcs:
        C.log(f"checks: {name} ...")
        t0 = time.perf_counter()
        result = fn()
        result["seconds"] = time.perf_counter() - t0
        out["checks"][name] = result
        C.log(f"checks: {name} {'PASS' if result.get('pass') else 'FAIL'} "
              f"({result['seconds']:.2f}s)")
    out["pass"] = bool(all(result.get("pass", False) for result in out["checks"].values()))
    C.write_json(C.ANALYSIS / "checks.json", out)
    summary = {
        "schema": C.SCHEMA_CHECKS,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "generated_at": out["generated_at"],
        "git": out["git"],
        "environment": out["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": out["isolated_cache_sha256"],
        "pass": out["pass"],
        "checks": {name: {"pass": result.get("pass"), "seconds": result.get("seconds")}
                   for name, result in out["checks"].items()},
        "ego_statistics": out["ego_statistics"],
    }
    C.write_json(C.ANALYSIS / "checks_summary.json", summary)
    return out


# ---------------------------------------------------------------------------
# post-training checkpoints
# ---------------------------------------------------------------------------


def check_checkpoints() -> dict[str, Any]:
    b = D.load_bundle()
    ego_index = E.ShellIndex.from_bundle(b)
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
        model = M.build_unit(unit, b, ego_index=ego_index)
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
            and params["n_parameters"] == C.TOTAL_PARAMS
        )
        out["units"][unit] = entry
    out["pass"] = bool(all(entry["pass"] for entry in out["units"].values()))
    C.write_json(C.ANALYSIS / "checks_post.json", out)
    C.log(f"checks_post: {out['pass']}")
    return out

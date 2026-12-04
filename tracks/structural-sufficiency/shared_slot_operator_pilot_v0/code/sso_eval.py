"""Local-response metrics, whole-graph fidelity/task evaluation and failure cases.

The whole-graph path always goes through the *frozen* teacher SN-V reader: the
probe's four-dim responses are restored to teacher coordinates and fed to the
original 14-column predictor.  Nothing in the reader is retrained or tuned.
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np

import sso_common as C


def frozen_reader(device="cpu"):
    """The teacher's frozen SN-V compact predictor (14 selected columns)."""
    import torch
    import srr_models as MD

    MD._ensure_paths()
    import crc_models as CRM
    if not C.TEACHER_CHECKPOINT.is_file():
        raise FileNotFoundError(C.TEACHER_CHECKPOINT)
    ckpt = torch.load(C.TEACHER_CHECKPOINT, map_location="cpu", weights_only=False)
    reader = CRM.CommonReader(MD._dummy_norm())
    target_names = set(reader.state_dict())
    state = {k[len("reader."):]: v.clone() for k, v in ckpt["model_state"].items()
             if k.startswith("reader.") and k[len("reader."):] in target_names}
    reader.load_state_dict(state, strict=True)
    reader.eval()
    predictor, columns = C.build_compact_predictor_from_reader(reader)
    return predictor.to(device).eval(), columns


def standardise(z: np.ndarray, stats: Mapping[str, np.ndarray]) -> np.ndarray:
    return ((np.asarray(z, dtype=np.float64) - np.asarray(stats["mean"], dtype=np.float64))
            / np.asarray(stats["std"], dtype=np.float64)).astype(np.float32)


def restore(z_std: np.ndarray, stats: Mapping[str, np.ndarray]) -> np.ndarray:
    return (np.asarray(z_std, dtype=np.float64)
            * np.asarray(stats["std"], dtype=np.float64)
            + np.asarray(stats["mean"], dtype=np.float64))


def response_metrics(z_hat_std: np.ndarray, z_true: np.ndarray,
                     stats: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Raw MSE, per-channel R^2 and pooled standardised R^2 on one split."""
    z_hat_std = np.asarray(z_hat_std, dtype=np.float64)
    z_true = np.asarray(z_true, dtype=np.float64)
    z_hat = restore(z_hat_std, stats)
    resid = z_hat - z_true
    mse_raw = float(np.mean(resid * resid))
    mse_per_channel = np.mean(resid * resid, axis=0)
    var_per_channel = np.mean((z_true - z_true.mean(axis=0)) ** 2, axis=0)
    r2_per_channel = 1.0 - mse_per_channel / var_per_channel
    z_true_std = standardise(z_true, stats)
    baseline_std = z_true_std - z_true_std.mean(axis=0)
    sse = float(np.mean(np.sum((z_hat_std - z_true_std) ** 2, axis=1)))
    sst = float(np.mean(np.sum(baseline_std ** 2, axis=1)))
    return {
        "n_atoms": int(z_true.shape[0]),
        "response_mse_raw": mse_raw,
        "response_rmse_raw": float(np.sqrt(mse_raw)),
        "response_mse_per_channel_raw": mse_per_channel.tolist(),
        "response_r2_per_channel": r2_per_channel.tolist(),
        "response_mse_std": sse / C.K_RESPONSE,
        "response_r2_std_total": float(1.0 - sse / sst),
        "response_sst_std_total": sst,
    }


def whole_graph(z_raw: np.ndarray, split: str, teacher: Mapping[str, np.ndarray],
                predictor, data: Mapping[str, Any], device="cpu") -> dict[str, Any]:
    """Frozen-reader whole-graph prediction from restored four-dim responses."""
    graph_of_atom = np.asarray(teacher[f"{split}_graph_of_atom"], dtype=np.int64)
    counts = np.asarray(teacher[f"{split}_n_atoms"], dtype=np.int64)
    pred = C.predict_from_z(z_raw, graph_of_atom, counts, predictor, device)
    teacher_pred = np.asarray(teacher[f"{split}_pred_raw"], dtype=np.float64)
    y_raw = np.asarray(data["targets_raw"][split], dtype=np.float64)
    return {
        "pred_raw": pred["pred_raw"],
        "pred_std": pred["pred_std"],
        "fidelity_rmse": C.rmse(pred["pred_raw"], teacher_pred),
        "task_rmse": C.rmse(pred["pred_raw"], y_raw),
        "teacher_task_rmse": C.rmse(teacher_pred, y_raw),
        "n_graphs": int(counts.size),
    }


def evaluate_arm(name: str, preds_std: Mapping[str, np.ndarray],
                 teacher: Mapping[str, np.ndarray], stats: Mapping[str, np.ndarray],
                 predictor, data: Mapping[str, Any], device="cpu") -> dict[str, Any]:
    """Full local + whole-graph evaluation of one probe on Train and Valid."""
    metrics: dict[str, Any] = {"arm": name, "splits": {}, "interactions": {}}
    preds_raw: dict[str, np.ndarray] = {}
    for split in C.SPLITS:
        z_true = np.asarray(teacher[f"{split}_z"], dtype=np.float64)
        local = response_metrics(preds_std[split], z_true, stats)
        z_raw = restore(preds_std[split], stats)
        graph = whole_graph(z_raw, split, teacher, predictor, data, device)
        metrics["splits"][split] = {
            **local,
            "fidelity_rmse": graph["fidelity_rmse"],
            "task_rmse": graph["task_rmse"],
            "teacher_task_rmse": graph["teacher_task_rmse"],
            "n_graphs": graph["n_graphs"],
        }
        preds_raw[split] = graph["pred_raw"]
    metrics["train_valid_gap_r2_std"] = float(
        metrics["splits"]["train"]["response_r2_std_total"]
        - metrics["splits"]["valid"]["response_r2_std_total"])
    metrics["train_valid_gap_response_mse_raw"] = float(
        metrics["splits"]["valid"]["response_mse_raw"]
        - metrics["splits"]["train"]["response_mse_raw"])
    metrics["interactions"] = local_interactions(preds_std, teacher, stats,
                                                 predictor, data, device)
    return {"metrics": metrics, "preds_raw": preds_raw}


def local_interactions(preds_std: Mapping[str, np.ndarray],
                       teacher: Mapping[str, np.ndarray],
                       stats: Mapping[str, np.ndarray], predictor,
                       data: Mapping[str, Any], device="cpu") -> dict[str, Any]:
    """Descriptive single-root swap of the probe response for the teacher one."""
    out: dict[str, Any] = {}
    for split in C.SPLITS:
        z_hat = restore(preds_std[split], stats)
        z_true = np.asarray(teacher[f"{split}_z"], dtype=np.float64)
        resid = np.sum((preds_std[split] - standardise(z_true, stats)) ** 2, axis=1)
        order = np.argsort(-resid)
        graph_of_atom = np.asarray(teacher[f"{split}_graph_of_atom"], dtype=np.int64)
        counts = np.asarray(teacher[f"{split}_n_atoms"], dtype=np.int64)
        base = C.predict_from_z(z_hat, graph_of_atom, counts, predictor, device)["pred_raw"]
        y_raw = np.asarray(data["targets_raw"][split], dtype=np.float64)
        teacher_pred = np.asarray(teacher[f"{split}_pred_raw"], dtype=np.float64)
        entry = {"base_fidelity_rmse": C.rmse(base, teacher_pred),
                 "base_task_rmse": C.rmse(base, y_raw),
                 "wrongest_root": int(order[0]),
                 "wrongest_root_residual": float(resid[order[0]])}
        swap = z_hat.copy()
        swap[order[0]] = z_true[order[0]]
        new = C.predict_from_z(swap, graph_of_atom, counts, predictor, device)["pred_raw"]
        entry["single_root_swap_graph_row"] = int(graph_of_atom[order[0]])
        entry["single_root_swap_pred_change"] = float(
            abs(new[graph_of_atom[order[0]]] - base[graph_of_atom[order[0]]]))
        entry["single_root_swap_fidelity_rmse"] = C.rmse(new, teacher_pred)
        entry["single_root_swap_task_rmse"] = C.rmse(new, y_raw)
        out[split] = entry
    return out


# ---------------------------------------------------------------------------
# failure cases
# ---------------------------------------------------------------------------


def _ego(graph, root: int, radius: int = 2) -> dict[str, Any]:
    nbr = graph.neighbour_lists()
    dist = C.SG.graph_distance(nbr, root)
    ball = np.nonzero(dist <= radius)[0]
    pos = {int(a): i for i, a in enumerate(ball)}
    labels = graph.node_label[ball].astype(np.int64)
    edges = []
    for (u, v), c in graph.edge_map().items():
        if u in pos and v in pos:
            i, j = pos[u], pos[v]
            if i > j:
                i, j = j, i
            edges.append((int(i), int(j), int(c)))
    edges.sort()
    return {"ball": ball, "root_pos": int(pos[int(root)]), "labels": labels,
            "edges": edges, "n": int(ball.size)}


def _node_text(label: int) -> str:
    return f"c{label // 36:02d}/q{(label // 6) % 6}/h{label % 6}"


def failure_cases(*, preds_std: Mapping[str, Mapping[str, np.ndarray]],
                  teacher: Mapping[str, np.ndarray],
                  stats: Mapping[str, np.ndarray],
                  audit: Mapping[str, np.ndarray],
                  shared_cache: Mapping[str, np.ndarray],
                  srr: Mapping[str, np.ndarray],
                  predictor, data: Mapping[str, Any], device="cpu",
                  n_worst: int = 10, n_control: int = 5) -> dict[str, Any]:
    """Worst Valid rooted egos of SHARED-ALL plus comparable well-fit controls."""
    split = "valid"
    z_true = np.asarray(teacher[f"{split}_z"], dtype=np.float64)
    resid_std = np.sum((preds_std["SHARED-ALL"][split]
                        - standardise(z_true, stats)) ** 2, axis=1)
    ego_class = np.asarray(audit["ego_class"], dtype=np.int64)
    group_id = np.asarray(audit["group_id"], dtype=np.int64)
    n_train_atoms = int(np.asarray(srr["train_atom_ptr"])[-1])
    atom_ptr = np.asarray(teacher[f"{split}_atom_ptr"], dtype=np.int64)
    row_ids = np.asarray(teacher[f"{split}_row_id"], dtype=np.int64)
    graphs = C.SG.all_graphs(C.raw_data(), split)
    root_counts = np.asarray(shared_cache[f"{split}_root_counts"], dtype=np.int64)
    tpl = np.asarray(shared_cache[f"{split}_inst_tpl"], dtype=np.int64)
    x_ptr = np.asarray(srr[f"{split}_x_csr_ptr"], dtype=np.int64)
    x_col = np.asarray(srr[f"{split}_x_csr_col"], dtype=np.int64)
    x_val = np.asarray(srr[f"{split}_x_csr_val"], dtype=np.int64)
    role_k = None
    try:
        import srr_dict as SD

        dictionary, _ = SD.load()
        role_k = np.asarray(dictionary.role_k, dtype=np.int64)
    except Exception:  # pragma: no cover - dictionary is committed
        pass
    del tpl
    graph_of_atom = np.asarray(teacher[f"{split}_graph_of_atom"], dtype=np.int64)
    y_raw = np.asarray(data["targets_raw"][split], dtype=np.float64)
    teacher_pred = np.asarray(teacher[f"{split}_pred_raw"], dtype=np.float64)
    arms = [name for name in ("LINEAR", "MLP", "SHARED-ALL") if name in preds_std]
    z_hat_raw = {name: restore(preds_std[name][split], stats) for name in arms}
    base_pred = C.predict_from_z(z_hat_raw["SHARED-ALL"], graph_of_atom,
                                 np.asarray(teacher[f"{split}_n_atoms"]),
                                 predictor, device)["pred_raw"]

    def build(atom: int) -> dict[str, Any]:
        global_atom = int(n_train_atoms) + int(atom)
        row = int(np.searchsorted(atom_ptr, atom, side="right") - 1)
        local = int(atom - atom_ptr[row])
        graph = graphs[row]
        ego = _ego(graph, local)
        start = int(x_ptr[atom])
        stop = int(x_ptr[atom + 1])
        cols = x_col[start:stop]
        old_per_k = {str(int(k)): 0 for k in C.K_SIZES}
        if role_k is not None:
            for c in cols.tolist():
                old_per_k[str(int(role_k[c]))] += 1
        case = {
            "atom_global": int(atom),
            "split": split,
            "row_id": int(row_ids[row]),
            "atom_local": local,
            "ego_n_atoms": int(ego["n"]),
            "ego_root_pos": int(ego["root_pos"]),
            "ego_node_labels": [int(x) for x in ego["labels"]],
            "ego_node_text": [_node_text(int(x)) for x in ego["labels"]],
            "ego_edges": [[int(i), int(j), int(c)] for i, j, c in ego["edges"]],
            "x_nonzero_roles": int(stop - start),
            "x_row_sum": int(x_val[start:stop].sum()),
            "old_dictionary_instances_per_k": old_per_k,
            "shared_all_instances_per_k": {
                str(int(k)): int(root_counts[atom, j])
                for j, k in enumerate(C.K_SIZES)},
            "shared_all_instances_total": int(root_counts[atom].sum()),
            "x_group_id": int(group_id[global_atom]),
            "x_group_size_valid": int(np.sum(
                group_id[n_train_atoms:] == group_id[global_atom])),
            "x_group_size_train": int(np.sum(
                group_id[:n_train_atoms] == group_id[global_atom])),
            "ego_class": int(ego_class[global_atom]),
            "x_collides_across_egos": bool(
                np.sum((group_id == group_id[global_atom])
                       & (ego_class == ego_class[global_atom]))
                < np.sum(group_id == group_id[global_atom])),
            "teacher_response": z_true[atom].tolist(),
            "shared_all_residual_std": float(resid_std[atom]),
            "teacher_graph_pred_raw": float(teacher_pred[row]),
            "label_raw": float(y_raw[row]),
        }
        for name in arms:
            case[f"{name}_response"] = z_hat_raw[name][atom].tolist()
            case[f"{name}_error_l2"] = float(np.linalg.norm(
                z_hat_raw[name][atom] - z_true[atom]))
        case["shared_all_graph_pred_raw"] = float(base_pred[row])
        swap = z_hat_raw["SHARED-ALL"].copy()
        swap[atom] = z_true[atom]
        new = C.predict_from_z(swap, graph_of_atom,
                               np.asarray(teacher[f"{split}_n_atoms"]),
                               predictor, device)["pred_raw"]
        case["teacher_response_swap_graph_pred_raw"] = float(new[row])
        case["teacher_response_swap_pred_change"] = float(abs(new[row] - base_pred[row]))
        case["teacher_response_swap_fidelity_rmse"] = C.rmse(new, teacher_pred)
        case["teacher_response_swap_task_rmse"] = C.rmse(new, y_raw)
        return case

    order = np.argsort(-resid_std)
    chosen: list[int] = []
    seen: set[int] = set()
    for atom in order.tolist():
        cid = int(ego_class[int(n_train_atoms) + int(atom)])
        if cid in seen:
            continue
        seen.add(cid)
        chosen.append(int(atom))
        if len(chosen) >= int(n_worst):
            break
    worst = [build(a) for a in chosen]
    sizes = np.asarray([c["ego_n_atoms"] for c in worst])
    # controls: similar ego size, among the best-fit 30% of atoms
    threshold = float(np.quantile(resid_std, 0.3))
    pool = [a for a in np.argsort(resid_std).tolist() if resid_std[a] <= threshold]
    controls: list[int] = []
    used = set(chosen)
    used_class = {int(ego_class[int(n_train_atoms) + a]) for a in chosen}
    for atom in pool:
        if atom in used:
            continue
        cid = int(ego_class[int(n_train_atoms) + int(atom)])
        if cid in used_class:
            continue
        row = int(np.searchsorted(atom_ptr, atom, side="right") - 1)
        size = _ego(graphs[row], int(atom - atom_ptr[row]))["n"]
        if int(np.min(np.abs(sizes - size))) <= 2:
            controls.append(int(atom))
            used.add(int(atom))
            used_class.add(cid)
        if len(controls) >= int(n_control):
            break
    control_cases = [build(a) for a in controls]
    # aggregate intervention: swap the selected roots only
    swap = z_hat_raw["SHARED-ALL"].copy()
    sel = np.asarray(chosen + controls, dtype=np.int64)
    swap[sel] = z_true[sel]
    new = C.predict_from_z(swap, graph_of_atom,
                           np.asarray(teacher[f"{split}_n_atoms"]), predictor, device)
    summary = {
        "n_worst": len(worst),
        "n_worst_ego_size_at_least_6": int(sum(c["ego_n_atoms"] >= 6 for c in worst)),
        "n_worst_x_group_singleton_in_valid": int(
            sum(c["x_group_size_valid"] == 1 for c in worst)),
        "n_worst_x_group_singleton_in_train": int(
            sum(c["x_group_size_train"] == 1 for c in worst)),
        "n_worst_x_collides_across_egos": int(
            sum(bool(c["x_collides_across_egos"]) for c in worst)),
        "n_worst_old_dictionary_roles_le_2": int(
            sum(c["x_row_sum"] <= 2 for c in worst)),
        "n_worst_shared_instances_ge_20": int(
            sum(c["shared_all_instances_total"] >= 20 for c in worst)),
        "n_distinct_worst_ego_classes": len({c["ego_class"] for c in worst}),
        "n_controls": len(control_cases),
        "n_distinct_control_ego_classes": len({c["ego_class"] for c in control_cases}),
    }
    out = {
        "split": split,
        "summary": summary,
        "selection": "largest standardised SHARED-ALL Valid response residual, "
                     "one per exact rooted-ego class; controls = best-fit 30% with "
                     "ego size within +-2 of a selected case",
        "worst": worst,
        "controls": control_cases,
        "n_distinct_ego_classes_searched": int(len(seen)),
        "aggregate_swap": {
            "n_roots_swapped": int(sel.size),
            "fidelity_rmse": float(C.rmse(new["pred_raw"], teacher_pred)),
            "task_rmse": float(C.rmse(new["pred_raw"], y_raw)),
            "base_fidelity_rmse": float(C.rmse(base_pred, teacher_pred)),
            "base_task_rmse": float(C.rmse(base_pred, y_raw)),
        },
        "created_at": C.utcnow(),
    }
    return out

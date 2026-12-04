"""Post-training analysis for SRR-v0.

Main table, three-seed summaries, the five pre-registered comparisons with
paired Valid-row bootstrap, fixed decision flags, DICT-V response/mechanism
analysis, a real-instance trace, the fixed-weight organisation intervention and
the resource ledger.  No new model or next-round design is produced here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import srr_common as C
import srr_dict as D
import srr_graph as G


def _runs() -> dict[str, dict[str, Any]]:
    out = {}
    for arm in C.ARMS:
        for seed in C.SEEDS:
            path = C.RESULTS / f"{arm}_s{seed}" / "run.json"
            if path.is_file():
                run = C.read_json(path)
                if run.get("status") == "completed" and int(run.get("epochs_run", -1)) == C.EPOCHS:
                    out[f"{arm}_s{seed}"] = run
    return out


def _trajectory(key: str) -> dict[str, Any]:
    path = C.RESULTS / key / "trajectory.json"
    return C.read_json(path) if path.is_file() else {}


def _predictions(arm: str, seed: int, which: str = "final") -> dict[str, np.ndarray]:
    path = C.RESULTS / f"{arm}_s{seed}" / f"{which}_predictions.npz"
    with np.load(path, allow_pickle=False) as handle:
        return {key: np.asarray(handle[key]) for key in handle.files}


def _align(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> tuple[np.ndarray, ...]:
    """Align two prediction records on official Valid row_id."""
    ra = np.asarray(a["valid_row_id"], dtype=np.int64)
    rb = np.asarray(b["valid_row_id"], dtype=np.int64)
    if not np.array_equal(ra, rb):
        order_a = np.argsort(ra)
        order_b = np.argsort(rb)
        ra, rb = ra[order_a], rb[order_b]
        ya = np.asarray(a["valid_y_raw"])[order_a]
        yb = np.asarray(b["valid_y_raw"])[order_b]
        pa = np.asarray(a["valid_pred_raw"])[order_a]
        pb = np.asarray(b["valid_pred_raw"])[order_b]
    else:
        ya = np.asarray(a["valid_y_raw"])
        yb = np.asarray(b["valid_y_raw"])
        pa = np.asarray(a["valid_pred_raw"])
        pb = np.asarray(b["valid_pred_raw"])
    if not np.array_equal(ra, rb) or not np.allclose(ya, yb):
        raise RuntimeError("prediction rows are not aligned")
    return ra, ya, pa, pb


def _paired_bootstrap(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray],
                      n_resamples: int = C.BOOTSTRAP_RESAMPLES,
                      seed: int = C.BOOTSTRAP_SEED) -> dict[str, Any]:
    row_id, y, pa, pb = _align(a, b)
    rng = np.random.default_rng(int(seed))
    n = int(y.size)
    base_a = C.rmse(pa, y)
    base_b = C.rmse(pb, y)
    deltas = np.empty(int(n_resamples), dtype=np.float64)
    for i in range(int(n_resamples)):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        aa = np.sqrt(np.mean((pa[idx] - yy) ** 2))
        bb = np.sqrt(np.mean((pb[idx] - yy) ** 2))
        deltas[i] = aa - bb
    return {
        "n_rows": n,
        "rmse_a": float(base_a),
        "rmse_b": float(base_b),
        "delta_a_minus_b": float(base_a - base_b),
        "ci95_low": float(np.quantile(deltas, 0.025)),
        "ci95_high": float(np.quantile(deltas, 0.975)),
        "p_delta_gt_0": float(np.mean(deltas > 0)),
        "n_resamples": int(n_resamples),
        "bootstrap_seed": int(seed),
        "row_id_sha256": C.sha256_array(row_id),
    }


def _summary(values: Sequence[float]) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def _main_table(runs: Mapping[str, Mapping[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    for key, run in runs.items():
        params = run["parameters"]
        rows.append({
            "arm": run["arm"], "seed": int(run["seed"]),
            "params_total": int(params["n_parameters"]),
            "params_encoder": int(params.get("encoder_parameters", 0)),
            "params_response": int(params.get("response_parameters",
                                              params.get("bottleneck_parameters", 0))),
            "params_predictor": int(params.get("predictor_parameters", 0)
                                    + params.get("head_parameters", 0)),
            "train_final": float(run["final"]["train_rmse_raw"]),
            "best_valid": float(run["best"]["valid_rmse_raw"]),
            "best_epoch": int(run["best"]["epoch"]),
            "final_valid": float(run["final"]["valid_rmse_raw"]),
            "last20_valid": float(run["last20"]["valid_rmse_raw"]),
            "gpu_hours": float(run["gpu_hours"]),
            "strong_final": bool(run["final"]["valid_rmse_raw"] <= C.STRONG_FINAL_MAX),
            "strong_last20": bool(run["last20"]["valid_rmse_raw"] <= C.STRONG_LAST20_MAX),
        })
    rows.sort(key=lambda r: (C.ARMS.index(r["arm"]), r["seed"]))
    summary = []
    for arm in C.ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            continue
        entry = {"arm": arm, "seeds": [r["seed"] for r in arm_rows],
                 "params_total": arm_rows[0]["params_total"],
                 "params_encoder": arm_rows[0]["params_encoder"],
                 "params_response": arm_rows[0]["params_response"],
                 "params_predictor": arm_rows[0]["params_predictor"]}
        for metric in ("final_valid", "last20_valid", "best_valid", "train_final"):
            entry[metric] = _summary([r[metric] for r in arm_rows])
        entry["gpu_hours_total"] = float(sum(r["gpu_hours"] for r in arm_rows))
        summary.append(entry)
    return rows, summary


def _write_main_csv(rows: Sequence[Mapping[str, Any]]) -> None:
    keys = ["arm", "seed", "params_total", "params_encoder", "params_response",
            "params_predictor", "train_final", "best_valid", "best_epoch",
            "final_valid", "last20_valid", "gpu_hours", "strong_final", "strong_last20"]
    lines = [",".join(keys)]
    for row in rows:
        lines.append(",".join(str(row.get(k, "")) for k in keys))
    C.atomic_write_text(C.ANALYSIS / "main_metrics.csv", "\n".join(lines) + "\n")


def _comparisons(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    # delta is always R_left - R_right.  The pre-registered definitions are
    #   explicit_vs_gnn   = R_DICT-V        - R_RAW-GNN-V
    #   moment_gain      = R_DICT-S        - R_DICT-V
    #   organisation_gain= R_DICT-V-NULL   - R_DICT-V
    #   lowdim_vs_count  = R_DICT-V        - R_DICT-COUNT
    #   dict_s_vs_count  = R_DICT-S        - R_DICT-COUNT
    pairs = [
        ("DICT-V", "RAW-GNN-V", "explicit_vs_gnn"),
        ("DICT-S", "DICT-V", "moment_gain"),
        ("DICT-V-NULL", "DICT-V", "organisation_gain"),
        ("DICT-V", "DICT-COUNT", "lowdim_vs_count"),
        ("DICT-S", "DICT-COUNT", "dict_s_vs_count"),
    ]
    out: dict[str, Any] = {"pairs": {}, "bootstrap": {}}
    for left, right, name in pairs:
        entry = {"left": left, "right": right, "per_seed": {}, "available": True}
        for seed in C.SEEDS:
            kl, kr = f"{left}_s{seed}", f"{right}_s{seed}"
            if kl not in runs or kr not in runs:
                entry["per_seed"][seed] = {"available": False}
                continue
            rl, rr = runs[kl], runs[kr]
            d = {
                "final": float(rl["final"]["valid_rmse_raw"] - rr["final"]["valid_rmse_raw"]),
                "last20": float(rl["last20"]["valid_rmse_raw"] - rr["last20"]["valid_rmse_raw"]),
                "best": float(rl["best"]["valid_rmse_raw"] - rr["best"]["valid_rmse_raw"]),
                "train_final": float(rl["final"]["train_rmse_raw"] - rr["final"]["train_rmse_raw"]),
            }
            entry["per_seed"][seed] = {"available": True, "delta": d}
            try:
                a = _predictions(left, seed)
                b = _predictions(right, seed)
                boot = _paired_bootstrap(a, b)
                boot["delta_final"] = d["final"]
                boots = out["bootstrap"].setdefault(name, {})
                boots[str(seed)] = boot
            except Exception as exc:  # pragma: no cover
                out["bootstrap"].setdefault(name, {})[str(seed)] = {
                    "error": f"{type(exc).__name__}: {exc}"}
        available = [s for s in C.SEEDS if entry["per_seed"].get(s, {}).get("available")]
        if not available:
            entry["available"] = False
        else:
            entry["means"] = {
                metric: float(np.mean([entry["per_seed"][s]["delta"][metric]
                                       for s in available]))
                for metric in ("final", "last20", "best", "train_final")}
            entry["directions_positive"] = {
                metric: [bool(entry["per_seed"][s]["delta"][metric] > 0) for s in available]
                for metric in ("final", "last20", "best")}
            entry["n_seeds"] = len(available)
        out["pairs"][name] = entry
    return out


def _flags(runs: Mapping[str, Mapping[str, Any]], comps: Mapping[str, Any],
           null_gate: Mapping[str, Any]) -> dict[str, Any]:
    flags: dict[str, Any] = {}
    gnn = comps["pairs"]["explicit_vs_gnn"]
    competitive = False
    if gnn.get("available") and gnn.get("n_seeds") == 3:
        competitive = bool(gnn["means"]["final"] <= C.COMPETITIVE_MARGIN
                           and gnn["means"]["last20"] <= C.COMPETITIVE_MARGIN)
    flags["EXPLICIT_RESPONSE_COMPETITIVE_SIGNAL"] = competitive
    flags["competitive_rule"] = {
        "margin": C.COMPETITIVE_MARGIN,
        "mean_final_gap": gnn.get("means", {}).get("final"),
        "mean_last20_gap": gnn.get("means", {}).get("last20"),
        "per_seed_final": {s: gnn["per_seed"][s].get("delta", {}).get("final")
                           for s in C.SEEDS if gnn["per_seed"].get(s, {}).get("available")},
        "gnn_reference_limit": ("relative competitiveness on a fair RAW-GNN reference; "
                                "not a claim of reaching the historical strong model"),
    }
    moment = comps["pairs"]["moment_gain"]
    moment_ok = False
    if moment.get("available") and moment.get("n_seeds") == 3:
        dirs = moment["directions_positive"]["final"]
        moment_ok = bool(all(dirs) and moment["means"]["final"] >= C.MOMENT_GAIN_FINAL_MIN
                         and moment["means"]["last20"] > 0)
    flags["MOMENT_COMPUTATION_REPEATED_SIGNAL"] = moment_ok
    flags["moment_rule"] = moment.get("means")
    org = comps["pairs"]["organisation_gain"]
    org_ok = False
    if org.get("available") and org.get("n_seeds") == 3 and null_gate.get("passed"):
        dirs = org["directions_positive"]["final"]
        org_ok = bool(all(dirs) and org["means"]["final"] >= C.ORGANISATION_GAIN_FINAL_MIN
                      and org["means"]["last20"] > 0)
    flags["TRUE_ROLE_COOCURRENCE_REPEATED_SIGNAL"] = org_ok
    flags["organisation_rule"] = {
        "null_gate_passed": bool(null_gate.get("passed")),
        "means": org.get("means"),
        "available": bool(org.get("available")),
    }
    # overall cases A-E
    count_gap = comps["pairs"]["lowdim_vs_count"].get("means", {}).get("final")
    dict_v_better_count = bool(count_gap is not None and count_gap < 0)
    if competitive and org_ok and dict_v_better_count:
        case = "A"
    elif competitive and (not org_ok or not dict_v_better_count):
        case = "B"
    elif moment_ok and not org_ok:
        case = "C"
    elif (not competitive) and org_ok:
        case = "D"
    else:
        case = "E"
    flags["overall_case"] = case
    flags["dict_v_vs_count_better"] = dict_v_better_count
    flags["interpretation_boundary"] = (
        "fixed protocol only; no claim of method novelty, cross-task generality, "
        "four-dimensional minimal sufficiency or full interpretability")
    return flags


# ---------------------------------------------------------------------------
# response / mechanism analysis
# ---------------------------------------------------------------------------


def _load_dict_and_cache():
    import srr_train as T
    dictionary, _ = D.load()
    cache, manifest = T.load_cache()
    return dictionary, cache, manifest


def _x_row(cache: Mapping[str, np.ndarray], split: str, graph: int,
           dictionary: D.Dictionary) -> np.ndarray:
    atom_ptr = np.asarray(cache[f"{split}_atom_ptr"], dtype=np.int64)
    ptr = np.asarray(cache[f"{split}_x_csr_ptr"], dtype=np.int64)
    col = np.asarray(cache[f"{split}_x_csr_col"], dtype=np.int64)
    val = np.asarray(cache[f"{split}_x_csr_val"], dtype=np.float64)
    a0, a1 = int(atom_ptr[graph]), int(atom_ptr[graph + 1])
    p0, p1 = int(ptr[a0]), int(ptr[a1])
    row = np.zeros(dictionary.n_roles, dtype=np.float64)
    if p1 > p0:
        np.add.at(row, col[p0:p1], val[p0:p1])
    return row


def response_analysis(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    dictionary, cache, _ = _load_dict_and_cache()
    out: dict[str, Any] = {"seeds": {}, "roles": {}}
    for seed in C.SEEDS:
        key = f"DICT-V_s{seed}"
        if key not in runs:
            continue
        ckpt = C.RESULTS / key / "checkpoint_final.pt"
        import torch
        state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state"]
        a = state["a"].numpy().astype(np.float64)
        sv = np.linalg.svd(a, compute_uv=False)
        z_rows = []
        _split = "valid"
        ptr = np.asarray(cache[f"{_split}_x_csr_ptr"], dtype=np.int64)
        col = np.asarray(cache[f"{_split}_x_csr_col"], dtype=np.int64)
        val = np.asarray(cache[f"{_split}_x_csr_val"], dtype=np.float64)
        # sparse atom rows -> Z
        for a0 in range(0, int(cache[f"{_split}_n_atoms"].sum())):
            p0, p1 = int(ptr[a0]), int(ptr[a0 + 1])
            row = np.zeros(dictionary.n_roles)
            if p1 > p0:
                np.add.at(row, col[p0:p1], val[p0:p1])
            z_rows.append(row @ a)
        z = np.asarray(z_rows)
        cov = np.cov(z, rowvar=False)
        eig = np.linalg.eigvalsh(cov)
        corr = np.corrcoef(z, rowvar=False)
        out["seeds"][seed] = {
            "a_min": float(a.min()), "a_max": float(a.max()),
            "a_abs_mean": float(np.abs(a).mean()),
            "a_singular_values": sv.tolist(),
            "channel_std_z": z.std(axis=0).tolist(),
            "channel_corr": corr.tolist(),
            "activation_cov_eigenvalues": eig.tolist(),
            "numerical_rank_z": int(np.linalg.matrix_rank(z)),
            "numerical_rank_a": int(np.linalg.matrix_rank(a)),
            "n_atoms": int(z.shape[0]),
        }
    # role occurrence / response registry
    occ = np.asarray(dictionary.role_occ_freq, dtype=np.int64)
    orbit_size = np.zeros(dictionary.n_roles, dtype=np.int64)
    for r in range(dictionary.n_roles):
        t = int(dictionary.role_type[r])
        orbit_size[r] = int(np.sum(dictionary.slot_orbit[t] == dictionary.role_orbit[r]))
    out["roles"] = {
        "n_roles": dictionary.n_roles,
        "slot_occurrences_total": int(occ.sum()),
        "instance_occurrences_total": int(np.sum(occ / np.maximum(orbit_size, 1))),
        "occ_quantiles": {str(q): float(np.quantile(occ, q)) for q in
                          (0.0, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)},
        "n_zero_train_roles": int(np.sum(occ == 0)),
    }
    # top response roles at seed 0 (if available)
    if 0 in out["seeds"]:
        import torch
        state = torch.load(C.RESULTS / "DICT-V_s0" / "checkpoint_final.pt",
                           map_location="cpu", weights_only=False)["model_state"]
        a = state["a"].numpy().astype(np.float64)
        norms = np.linalg.norm(a, axis=1)
        order = np.argsort(-norms)[:10]
        top = []
        for r in order.tolist():
            info = dictionary.role_info(int(r))
            info["response_norm"] = float(norms[r])
            info["instance_occ_train"] = float(occ[r] / max(orbit_size[r], 1))
            type_info = dictionary.type_info(info["type_id"])
            top.append({"role": info, "type": type_info})
        out["top_response_roles_seed0"] = top
    return out


def _trace(runs: Mapping[str, Mapping[str, Any]], n_graphs: int = 5) -> dict[str, Any]:
    import torch
    dictionary, cache, _ = _load_dict_and_cache()
    if "DICT-V_s0" not in runs:
        return {"available": False}
    state = torch.load(C.RESULTS / "DICT-V_s0" / "checkpoint_final.pt",
                       map_location="cpu", weights_only=False)["model_state"]
    a = state["a"].numpy().astype(np.float64)
    data = C.raw_cached()
    train = G.all_graphs(data, "train")
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    rows = np.arange(len(train))
    # pick graphs with a rich root row, deterministic
    chosen = []
    for g in rows:
        if len(chosen) >= n_graphs:
            break
        xrow = _x_row(cache, "train", int(g), dictionary)
        if xrow.sum() > 0:
            atom = int(np.argmax([_x_row(cache, "train", int(g), dictionary)[v].sum()
                                  for v in range(train[int(g)].n)]))
            chosen.append((int(g), atom))
    # if the argmax list is slow, keep the first distinct graphs (already deterministic)
    trace_rows = []
    atom_ptr = np.asarray(cache["train_atom_ptr"], dtype=np.int64)
    for g, atom in chosen[:n_graphs]:
        graph = train[g]
        n = int(graph.n)
        # recover the specific atom row from the cache CSR
        a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
        ptr = np.asarray(cache["train_x_csr_ptr"], dtype=np.int64)
        col = np.asarray(cache["train_x_csr_col"], dtype=np.int64)
        val = np.asarray(cache["train_x_csr_val"], dtype=np.float64)
        p0, p1 = int(ptr[a0 + atom]), int(ptr[a0 + atom + 1])
        row = np.zeros(dictionary.n_roles)
        if p1 > p0:
            np.add.at(row, col[p0:p1], val[p0:p1])
        z_atom = row @ a
        entries = []
        for p in np.flatnonzero(row > 0).tolist():
            info = dictionary.role_info(int(p))
            type_info = dictionary.type_info(info["type_id"])
            entries.append({
                "role": info,
                "type": type_info,
                "count": float(row[p]),
                "response": a[p].tolist(),
                "contribution": (row[p] * a[p]).tolist(),
            })
        entries.sort(key=lambda e: -np.linalg.norm(e["contribution"]))
        z_check = np.sum([np.asarray(e["contribution"]) for e in entries], axis=0) \
            if entries else np.zeros(4)
        ok = bool(np.max(np.abs(z_check - z_atom)) <= 1e-10)
        ball = _local_ball(graph, atom, 2)
        trace_rows.append({
            "graph_index": g,
            "row_id": int(graph.row_id),
            "atom": atom,
            "atom_category": D.node_label_text(int(graph.node_label[atom])),
            "n_atoms": n,
            "n_bonds": int(graph.n_edges),
            "local_radius2_nodes": [{"atom": v,
                                     "category": D.node_label_text(int(graph.node_label[v]))}
                                    for v in ball["nodes"]],
            "local_radius2_bonds": ball["bonds"],
            "entries": entries,
            "z": z_atom.tolist(),
            "second_moment_term": (z_atom * z_atom / max(n, 1)).tolist(),
            "recompute_passes": ok,
        })
    return {"available": True, "seed": 0, "molecules": trace_rows}


def _local_ball(graph: G.RawGraph, root: int, radius: int) -> dict[str, Any]:
    nbr = graph.neighbour_lists()
    dist = G.graph_distance(nbr, root)
    nodes = [int(v) for v in range(graph.n) if 0 <= int(dist[v]) <= radius]
    s = set(nodes)
    bonds = []
    for u, v, c in zip(graph.edge_u.tolist(), graph.edge_v.tolist(),
                       graph.edge_label.tolist()):
        if u in s and v in s:
            bonds.append({"u": int(u), "v": int(v), "bond_class": int(c)})
    return {"nodes": nodes, "bonds": bonds}


def _fixed_weight_intervention(runs: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    import torch
    import srr_models as MD
    import srr_train as T
    dictionary, cache, _ = _load_dict_and_cache()
    out: dict[str, Any] = {"seeds": {}}
    for seed in C.SEEDS:
        key = f"DICT-V_s{seed}"
        if key not in runs:
            continue
        state = torch.load(C.RESULTS / key / "checkpoint_final.pt",
                           map_location="cpu", weights_only=False)["model_state"]
        a = state["a"].numpy().astype(np.float64)
        predictor = MD.build_compact_predictor(seed)
        # predictor state is in the checkpoint under predictor.*
        predictor.load_state_dict({k[len("predictor."):]: torch.as_tensor(v)
                                   for k, v in state.items() if k.startswith("predictor.")})
        predictor.eval()
        valid = T.SplitData(cache, "valid")
        a_t = torch.as_tensor(a, dtype=torch.float32)
        ptr = np.asarray(cache["valid_x_csr_ptr"], dtype=np.int64)
        col = np.asarray(cache["valid_x_csr_col"], dtype=np.int64)
        val = np.asarray(cache["valid_x_csr_val"], dtype=np.float64)
        atom_ptr = np.asarray(cache["valid_atom_ptr"], dtype=np.int64)
        cat_ptr = np.asarray(cache["valid_cat_ptr"], dtype=np.int64)
        cat_b = np.asarray(cache["valid_cat_b"], dtype=np.float64)
        cat_d = np.asarray(cache["valid_cat_d"], dtype=np.float64)
        cat_n = np.asarray(cache["valid_cat_n"], dtype=np.float64)
        pred_real = []
        pred_null = []
        v_rms = []
        vn_rms = []
        for g in range(valid.n_graphs):
            a0, a1 = int(atom_ptr[g]), int(atom_ptr[g + 1])
            n = a1 - a0
            p0, p1 = int(ptr[a0]), int(ptr[a1])
            rows = np.repeat(np.arange(n), np.diff(ptr[a0:a1 + 1]))
            z = np.zeros((n, 4), dtype=np.float64)
            if p1 > p0:
                np.add.at(z, rows, a[col[p0:p1]] * val[p0:p1, None])
            s = z.sum(axis=0)
            m = s / max(n, 1)
            v = (z * z).mean(axis=0)
            c0, c1 = int(cat_ptr[g]), int(cat_ptr[g + 1])
            vn = _v_null_g(cat_b[c0:c1], cat_d[c0:c1], cat_n[c0:c1], a, n)
            t = np.asarray([n, np.log1p(n)])
            inp = np.concatenate([s, m, v, t]).astype(np.float32)
            inp_null = np.concatenate([s, m, vn, t]).astype(np.float32)
            with torch.no_grad():
                pr = float(predictor(torch.as_tensor(inp).unsqueeze(0)).item())
                pn = float(predictor(torch.as_tensor(inp_null).unsqueeze(0)).item())
            pred_real.append(pr)
            pred_null.append(pn)
            v_rms.append(float(np.sqrt(np.mean(v * v))))
            vn_rms.append(float(np.sqrt(np.mean(vn * vn))))
        pred_real = np.asarray(pred_real)
        pred_null = np.asarray(pred_null)
        y = valid.y_raw
        raw_real = pred_real * C.SCALER_STD + C.SCALER_MEAN
        raw_null = pred_null * C.SCALER_STD + C.SCALER_MEAN
        out["seeds"][seed] = {
            "prediction_rms_change": float(np.sqrt(np.mean((pred_real - pred_null) ** 2))),
            "prediction_raw_rms_change": float(np.sqrt(np.mean((raw_real - raw_null) ** 2))),
            "rmse_real": C.rmse(raw_real, y),
            "rmse_null": C.rmse(raw_null, y),
            "rmse_change": float(C.rmse(raw_null, y) - C.rmse(raw_real, y)),
            "second_moment_rms_real": float(np.mean(v_rms)),
            "second_moment_rms_null": float(np.mean(vn_rms)),
            "n_graphs": int(valid.n_graphs),
            "note": ("fixed-weight descriptive intervention; not the retrained "
                     "DICT-V-NULL comparison"),
        }
    return out


def _v_null_g(cat_b: np.ndarray, cat_d: np.ndarray, cat_n: np.ndarray,
              a: np.ndarray, n: int) -> np.ndarray:
    aa = a * a
    out = np.zeros(a.shape[1], dtype=np.float64)
    for c in range(cat_b.shape[0]):
        nc = float(cat_n[c])
        if nc <= 0:
            continue
        b = cat_b[c]
        out += (b @ a) ** 2 / nc
        out += (cat_d[c] - b * b / nc) @ aa
    return out / max(n, 1)


def _resource_ledger(runs: Mapping[str, Mapping[str, Any]],
                     stage: Mapping[str, Any]) -> dict[str, Any]:
    formal = float(sum(r.get("gpu_hours", 0.0) for r in runs.values()))
    timing = {}
    timing_actual = 0.0
    for arm in C.ARMS:
        d = C.read_json(C.ANALYSIS / f"timing_{arm.replace('-', '_')}_s0.json")
        timing[arm] = {
            "actual_gpu_hours": d["actual_gpu_hours"],
            "extrapolated_training_gpu_hours": d["extrapolated_training_gpu_hours"],
            "per_epoch_seconds": d["per_epoch_seconds"],
            "verdict": d["verdict"],
        }
        timing_actual += float(d["actual_gpu_hours"])
    total = formal + timing_actual
    by_arm = {}
    for arm in C.ARMS:
        rs = [r for r in runs.values() if r["arm"] == arm]
        by_arm[arm] = {
            "n_seeds": len(rs),
            "parameters": sorted({int(r["parameters"]["n_parameters"]) for r in rs}),
            "formal_gpu_hours": float(sum(r["gpu_hours"] for r in rs)),
        }
    target = C.BUDGET["gpu_target_a100_hours"]
    hard = C.BUDGET["gpu_hard_a100_hours"]
    out = {
        "schema": "srr-resource-ledger-v1",
        "cpu_prepare_seconds": float(stage["total_seconds"]),
        "cpu_prepare_target_seconds": C.BUDGET["cpu_prepare_target_minutes"] * 60.0,
        "cpu_prepare_hard_seconds": C.BUDGET["cpu_prepare_hard_minutes"] * 60.0,
        "cpu_prepare_within_target": bool(stage["budget"]["within_target"]),
        "cpu_prepare_within_hard": bool(stage["budget"]["within_hard"]),
        "gpu_timing_actual_hours": timing_actual,
        "gpu_timing_units": timing,
        "gpu_formal_training_hours": formal,
        "gpu_total_training_hours": total,
        "gpu_target_hours": target,
        "gpu_hard_hours": hard,
        "gpu_within_target": bool(total <= target),
        "gpu_within_hard": bool(total <= hard),
        "units": len(runs),
        "by_arm": by_arm,
        "counted_work": "five timing prechecks + fifteen formal 360-epoch runs",
        "excluded_work": ("post-hoc checkpoint replay checks (41 s wall on one A100; "
                          "not part of the training ledger)"),
        "peak_gpu_memory": ("not instrumented; all arms fit on one A100-40GB "
                            "with batch 128"),
    }
    C.write_json(C.ANALYSIS / "resource_ledger.json", out)
    return out


def _efficiency(runs: Mapping[str, Mapping[str, Any]], stage: Mapping[str, Any],
                coverage: Mapping[str, Any]) -> dict[str, Any]:
    cache_path = C.DATA / "cache_v1.npz"
    dictionary, cache, manifest = _load_dict_and_cache()
    nnz = int(np.asarray(cache["train_x_csr_val"]).size
              + np.asarray(cache["valid_x_csr_val"]).size)
    atoms = int(np.asarray(cache["train_atom_ptr"])[-1]
                + np.asarray(cache["valid_atom_ptr"])[-1])
    timings = stage.get("timings_seconds", {})
    per_epoch = {}
    for key, run in runs.items():
        curve = run.get("curve", []) or _trajectory(key).get("curve", [])
        if curve:
            per_epoch[key] = float(np.mean([r["epoch_seconds"] for r in curve]))
    return {
        "prepare_timings_seconds": timings,
        "prepare_total_seconds": float(stage.get("total_seconds", 0.0)),
        "dictionary_npz_bytes": int((C.DATA / "dictionary_v1.npz").stat().st_size),
        "dictionary_json_bytes": int(stage["dictionary_bytes"]["json_bytes"]),
        "dictionary_amortised_json_bytes": float(
            stage["dictionary_bytes"]["amortised_over_train_molecules"]),
        "cache_bytes": int(cache_path.stat().st_size),
        "instance_cache_bytes": int((C.DATA / "instances_v1.npz").stat().st_size),
        "codes_bytes": int((C.DATA / "codes_v1.npz").stat().st_size),
        "x_nnz": nnz,
        "x_nnz_per_atom": nnz / max(atoms, 1),
        "x_dense_size_note": f"{atoms} atoms x {dictionary.n_roles} roles",
        "mean_epoch_seconds": per_epoch,
        "coverage": {s: coverage["splits"][s] for s in ("train", "valid")},
        "gpu_hours_total": float(sum(r.get("gpu_hours", 0.0) for r in runs.values())),
        "note": ("token/byte reductions and structural preprocessing are reported "
                 "separately; no compute-speedup claim is made from compression"),
    }


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def analyze() -> dict[str, Any]:
    runs = _runs()
    if not runs:
        raise SystemExit("no completed formal runs found")
    main_rows, seed_summary = _main_table(runs)
    _write_main_csv(main_rows)
    comps = _comparisons(runs)
    gate = C.read_json(C.ANALYSIS / "null_gate.json") if (
        C.ANALYSIS / "null_gate.json").is_file() else {"passed": False}
    flags = _flags(runs, comps, gate)
    stage = C.read_json(C.ANALYSIS / "stage0.json")
    ledger = _resource_ledger(runs, stage)
    coverage = C.read_json(C.ANALYSIS / "coverage.json")
    response = response_analysis(runs)
    trace = _trace(runs)
    intervention = _fixed_weight_intervention(runs)
    efficiency = _efficiency(runs, stage, coverage)
    results = {
        "schema": "srr-results-v1",
        "round": C.ROUND_ID,
        "main_rows": main_rows,
        "seed_summary": seed_summary,
        "comparisons": comps,
        "flags": flags,
        "response_analysis": response,
        "trace": trace,
        "intervention": intervention,
        "efficiency": efficiency,
        "resource_ledger": ledger,
        "null_gate": gate,
        "completed_runs": sorted(runs),
        "created_at": C.utcnow(),
        "git": C.git_state(),
    }
    C.write_json(C.ANALYSIS / "results.json", results)
    C.write_json(C.ANALYSIS / "comparisons.json", comps)
    C.write_json(C.ANALYSIS / "seed_summary.json", seed_summary)
    C.write_json(C.ANALYSIS / "flags.json", flags)
    C.write_json(C.ANALYSIS / "response_analysis.json", response)
    C.write_json(C.ANALYSIS / "trace.json", trace)
    C.write_json(C.ANALYSIS / "intervention.json", intervention)
    C.write_json(C.ANALYSIS / "efficiency.json", efficiency)
    _write_comparison_csv(comps)
    _plot_curves(runs)
    return {"flags": flags, "summary": {
        "arms": [s["arm"] for s in seed_summary],
        "n_runs": len(runs),
        "overall_case": flags["overall_case"],
    }}


def _write_comparison_csv(comps: Mapping[str, Any]) -> None:
    lines = ["comparison,seed,delta_final,delta_last20,delta_best,"
             "boot_delta_final,ci95_low,ci95_high,p_delta_gt_0"]
    for name, entry in comps["pairs"].items():
        for seed in C.SEEDS:
            rec = entry["per_seed"].get(seed, {})
            if not rec.get("available"):
                continue
            d = rec["delta"]
            boot = comps["bootstrap"].get(name, {}).get(str(seed), {})
            lines.append(",".join(str(x) for x in [
                name, seed, d["final"], d["last20"], d["best"],
                boot.get("delta_a_minus_b", ""), boot.get("ci95_low", ""),
                boot.get("ci95_high", ""), boot.get("p_delta_gt_0", "")]))
    C.atomic_write_text(C.ANALYSIS / "comparisons.csv", "\n".join(lines) + "\n")


def _plot_curves(runs: Mapping[str, Mapping[str, Any]]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for arm in C.ARMS:
        arm_runs = [run for run in runs.values() if run["arm"] == arm]
        if not arm_runs:
            continue
        for seed_run in arm_runs:
            curve = seed_run.get("curve", []) or _trajectory(
                f"{arm}_s{seed_run['seed']}").get("curve", [])
            if not curve:
                continue
            epochs = [r["epoch"] for r in curve]
            axes[0].plot(epochs, [r["train_rmse_raw"] for r in curve], lw=0.8,
                         alpha=0.5)
            axes[1].plot(epochs, [r["valid_rmse_raw"] for r in curve], lw=0.8,
                         alpha=0.5, label=arm)
    axes[0].set_title("Train raw RMSE")
    axes[1].set_title("Valid raw RMSE")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.2)
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        seen = {}
        for h, l in zip(handles, labels):
            seen.setdefault(l, h)
        axes[1].legend(seen.values(), seen.keys(), fontsize=7)
    fig.tight_layout()
    fig.savefig(C.ANALYSIS / "training_curves.png", dpi=180)
    plt.close(fig)

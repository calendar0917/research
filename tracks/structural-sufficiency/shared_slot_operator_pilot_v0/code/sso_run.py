"""CLI for the shared-slot-operator pilot.

    python code/sso_run.py prep   --device cuda:0
    python code/sso_run.py timing --device cuda:0
    python code/sso_run.py train  --device cuda:0

``prep`` caches the frozen teacher response, the X/ego audit and the SHARED-ALL
instance cache.  ``timing`` is the short precheck that confirms the full
30-epoch schedule fits the GPU budget.  ``train`` runs the three probes and the
full local + whole-graph evaluation.  No stage reads Official Test.
"""

from __future__ import annotations

import csv
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sso_common as C


def _device(name: str):
    import torch

    if name.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"requested device {name} but CUDA is unavailable")
    return torch.device(name)


def _write_curve(path: Path, curve: Sequence[Mapping[str, Any]]) -> None:
    keys = sorted({key for row in curve for key in row})
    preferred = ["epoch", "train_mse_std", "valid_mse_std", "grad_norm_max",
                 "finite", "epoch_seconds"]
    fields = [k for k in preferred if k in keys] + [k for k in keys if k not in preferred]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in curve:
            writer.writerow({key: row.get(key, "") for key in fields})
    tmp.replace(path)


def _ledger() -> dict[str, Any]:
    path = C.ANALYSIS / "stage_ledger.json"
    return C.read_json(path) if path.is_file() else {"stages": []}


def _ledger_add(stage: str, **payload: Any) -> None:
    ledger = _ledger()
    ledger["stages"].append({"stage": stage, "at": C.utcnow(), **payload})
    ledger["total_gpu_hours"] = float(sum(s.get("gpu_seconds", 0.0)
                                          for s in ledger["stages"]) / 3600.0)
    ledger["total_cpu_hours"] = float(sum(s.get("cpu_seconds", 0.0)
                                          for s in ledger["stages"]) / 3600.0)
    C.write_json(C.ANALYSIS / "stage_ledger.json", ledger)


# ---------------------------------------------------------------------------
# prep
# ---------------------------------------------------------------------------


def cmd_prep(args) -> dict[str, Any]:
    import sso_teacher as T
    import sso_audit as A
    import sso_shared as S

    device = _device(args.device)
    t0 = time.perf_counter()
    teacher = T.prepare(device)
    gpu_seconds = float(teacher.get("replay", {}).get("train", {})
                        .get("forward_seconds", 0.0)
                        + teacher.get("replay", {}).get("valid", {})
                        .get("forward_seconds", 0.0))
    cache, _ = T.load_cache()
    t_cpu = time.perf_counter()
    audit = A.audit(cache)
    shared = S.prepare(cache)
    cpu_seconds = float(time.perf_counter() - t_cpu)
    total = time.perf_counter() - t0
    _ledger_add("prep", gpu_seconds=gpu_seconds, cpu_seconds=cpu_seconds,
                wall_seconds=total, teacher_passes=teacher["passes"],
                audit_seconds=audit["seconds"], shared_seconds=shared["seconds"],
                within_cpu_target=bool(cpu_seconds <= 60 * C.BUDGET["cpu_prepare_target_minutes"]),
                within_cpu_hard=bool(cpu_seconds <= 60 * C.BUDGET["cpu_prepare_hard_minutes"]))
    return {"status": "completed", "teacher_passes": teacher["passes"],
            "valid_rmse": teacher["valid_rmse_reproduced"],
            "x_audit_r2_train": audit["train"]["r2_ceiling_total"],
            "x_audit_r2_valid": audit["valid"]["r2_ceiling_total"],
            "shared_templates": shared["n_templates"],
            "shared_parameters": shared["n_parameters"],
            "shared_checks": shared["checks"]["passes"],
            "cpu_seconds": cpu_seconds, "wall_seconds": total}


# ---------------------------------------------------------------------------
# timing precheck
# ---------------------------------------------------------------------------


def _z_std(cache: Mapping[str, np.ndarray], stats: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    import sso_eval as EV

    return {split: EV.standardise(np.asarray(cache[f"{split}_z"]), stats)
            for split in C.SPLITS}


def cmd_timing(args) -> dict[str, Any]:
    import torch
    import sso_teacher as T
    import sso_shared as S
    import sso_xprobe as XP

    device = _device(args.device)
    teacher, _ = T.load_cache()
    stats = T.z_stats(teacher)
    z_std = _z_std(teacher, stats)
    shared_cache, _ = S.load_cache()
    template = S.template_from_cache(shared_cache)
    srr, _ = C.load_srr_cache()
    t0 = time.perf_counter()
    mlp = XP.train_mlp(srr, z_std, device,
                       epochs=int(C.BUDGET["timing_precheck_epochs"]),
                       save_state=False, log_every=1)
    shared = S.train_shared(template, shared_cache, z_std, device,
                            epochs=int(C.BUDGET["timing_precheck_epochs"]),
                            log_every=1)
    seconds = time.perf_counter() - t0
    mlp_epoch = float(mlp["seconds"]) / int(C.BUDGET["timing_precheck_epochs"])
    shared_epoch = float(shared["seconds"]) / int(C.BUDGET["timing_precheck_epochs"])
    predicted = (mlp_epoch + shared_epoch) * C.EPOCHS
    teacher_seconds = float(C.read_json(C.ANALYSIS / "teacher_replay.json")
                            ["replay"]["train"]["forward_seconds"]
                            + C.read_json(C.ANALYSIS / "teacher_replay.json")
                            ["replay"]["valid"]["forward_seconds"])
    predicted_total = predicted + teacher_seconds
    report = {
        "schema": "sso-timing-v1", "created_at": C.utcnow(), "git": C.git_state(),
        "epochs_precheck": int(C.BUDGET["timing_precheck_epochs"]),
        "mlp_seconds_per_epoch": mlp_epoch,
        "shared_all_seconds_per_epoch": shared_epoch,
        "teacher_forward_seconds": teacher_seconds,
        "extrapolated_30_epoch_seconds": predicted,
        "extrapolated_total_gpu_hours": predicted_total / 3600.0,
        "budget_target_a100_hours": C.BUDGET["gpu_target_a100_hours"],
        "budget_hard_a100_hours": C.BUDGET["gpu_hard_a100_hours"],
        "actual_precheck_seconds": seconds,
        "verdict": "PASS" if predicted_total / 3600.0 <= C.BUDGET["gpu_hard_a100_hours"]
        else "COMPUTE_BLOCKED",
    }
    C.write_json(C.ANALYSIS / "timing.json", report)
    _ledger_add("timing", gpu_seconds=seconds, cpu_seconds=0.0,
                extrapolated_gpu_hours=predicted_total / 3600.0,
                verdict=report["verdict"])
    C.log(f"timing: {predicted_total / 3600.0:.4f} A100-h extrapolated -> "
          f"{report['verdict']}")
    if report["verdict"] != "PASS":
        raise RuntimeError("SHARED-ALL cannot fit the GPU budget")
    return report


# ---------------------------------------------------------------------------
# renumbering / leakage checks
# ---------------------------------------------------------------------------


def _empty_rec() -> dict[str, np.ndarray]:
    return {"k": np.zeros(0, dtype=np.int8), "code": np.zeros(0, dtype=np.int64),
            "root": np.zeros(0, dtype=np.int64), "nodes": np.zeros((0, 5), np.int16),
            "bonds": np.zeros((0, 10), np.int8),
            "atom_ptr": np.asarray([0], dtype=np.int64)}


def renumbering_check(device, *, n_graphs: int = 12) -> dict[str, Any]:
    """Per-atom SHARED-ALL response is invariant under atom relabeling."""
    import torch
    import sso_shared as S

    shared_cache, _ = S.load_cache()
    template = S.template_from_cache(shared_cache)
    lookup = {(int(k), int(c)): t for t, (k, c) in
              enumerate(np.asarray(shared_cache["template_unique_keys"]).tolist())}
    scale = np.asarray(shared_cache["scale"], dtype=np.float64)
    inv_scale = (1.0 / scale).astype(np.float32)
    init = S.init_parameters(template, seed=C.SEED)
    model = S.build_model(template, init, device).eval()
    data = C.raw_data()
    graphs = C.SG.all_graphs(data, "train")[:n_graphs]
    rng = np.random.default_rng(1234)
    worst = 0.0
    n_templates = int(template["k"].size)
    for graph in graphs:
        perm = rng.permutation(graph.n).astype(np.int64)
        permuted = graph.permuted(perm)
        labels_a = C.SG.encode_node_label(
            data["raw"]["train"]["atom_class"],
            data["raw"]["train"]["atom_charge"],
            data["raw"]["train"]["atom_h"])
        # cache-local labels of this graph are taken from the graph itself
        labels_a = graph.node_label.astype(np.int64)
        labels_b = labels_a[perm]
        out = []
        for g, lab in ((graph, labels_a), (permuted, labels_b)):
            rec = S.enumerate_split([g], log_every=0)
            payload, _ = S.build_cache(template, rec, _empty_rec(),
                                       {"train": lab, "valid": lab}, lookup)
            store = S.InstanceStore(payload, "train")
            with torch.no_grad():
                out.append(S.predict_atoms(model, store, n_templates, inv_scale, device))
        diff = float(np.max(np.abs(out[0][perm] - out[1])))
        worst = max(worst, diff)
        if diff > 1e-5:
            raise RuntimeError(f"response changed under atom relabeling: {diff}")
    return {"n_graphs": int(n_graphs), "max_abs_response_diff": worst,
            "tolerance": 1e-5, "passes": bool(worst <= 1e-5)}


def input_leakage_check(shared_cache: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Only RAW atom/bond one-hot identities can reach the operator."""
    arrays = set(shared_cache.keys())
    allowed_suffixes = ("inst_tpl", "inst_root", "inst_nodes", "inst_bonds",
                        "root_counts", "atom_ptr", "atom_label", "inst_k",
                        "template_k", "template_code", "template_n_edge",
                        "template_n_aut", "template_edge_pair", "template_adj",
                        "template_aut_node", "template_aut_edge", "template_aut_pair",
                        "template_train_count", "template_unique_keys", "scale",
                        "schema")
    bad = [name for name in arrays
           if not any(name.endswith(s) for s in allowed_suffixes)]
    forbidden_keys = [name for name in arrays
                      if any(token in name for token in
                             ("global", "degree", "ring", "path", "descriptor",
                              "stereo", "mol_id", "graph_id"))]
    return {"cache_arrays": sorted(arrays), "unexpected_arrays": bad,
            "forbidden_named_arrays": forbidden_keys,
            "operator_inputs": ["atom_label one-hot (16+6+6)", "bond class one-hot (5)",
                                "root-fixed topology template", "instance count scale"],
            "passes": bool(not bad and not forbidden_keys)}


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------



def plot_curves(mlp_curve, shared_curve, evaluations, teacher_task_valid) -> str:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for ax, (name, curve) in zip(axes[:2], (("MLP", mlp_curve),
                                                ("SHARED-ALL", shared_curve))):
            ep = [r["epoch"] for r in curve]
            ax.plot(ep, [r["train_mse_std"] for r in curve], label="train")
            ax.plot(ep, [r["valid_mse_std"] for r in curve], label="valid")
            ax.set_title(f"{name} standardised response MSE")
            ax.set_xlabel("epoch")
            ax.legend()
        arms = ["LINEAR", "MLP", "SHARED-ALL"]
        r2 = [evaluations[a]["splits"]["valid"]["response_r2_std_total"] for a in arms]
        fid = [evaluations[a]["splits"]["valid"]["fidelity_rmse"] for a in arms]
        task = [evaluations[a]["splits"]["valid"]["task_rmse"] for a in arms]
        x = np.arange(len(arms))
        axes[2].bar(x - 0.25, r2, width=0.25, label="Valid response R2")
        axes[2].bar(x, fid, width=0.25, label="whole-graph fidelity RMSE")
        axes[2].bar(x + 0.25, task, width=0.25, label="Valid task RMSE")
        axes[2].axhline(float(teacher_task_valid), color="k", linestyle="--",
                        linewidth=1, label="teacher task RMSE")
        axes[2].set_xticks(x, arms)
        axes[2].legend(fontsize=7)
        fig.tight_layout()
        C.FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(C.FIGURES / "training_curves.png", dpi=150)
        plt.close(fig)
        return "figures/training_curves.png"
    except Exception as exc:  # pragma: no cover - figure is optional
        return f"figure_error: {type(exc).__name__}: {exc}"


def _read_curve(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            parsed: dict[str, Any] = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except (TypeError, ValueError):
                    parsed[key] = value
            rows.append(parsed)
    return rows


def cmd_post(args) -> dict[str, Any]:
    """Rebuild the descriptive failure-case artefact from saved predictions."""
    import sso_teacher as T
    import sso_audit as A
    import sso_shared as S
    import sso_eval as EV

    device = _device(args.device)
    teacher, _ = T.load_cache()
    stats = T.z_stats(teacher)
    audit_cache, _ = A.load_audit()
    shared_cache, _ = S.load_cache()
    srr, _ = C.load_srr_cache()
    data = C.raw_data()
    predictor, columns = EV.frozen_reader(device)
    preds: dict[str, dict[str, np.ndarray]] = {}
    for arm in ("LINEAR", "MLP", "SHARED-ALL"):
        with np.load(C.RESULTS / f"{arm}_s0" / "predictions.npz",
                     allow_pickle=False) as handle:
            preds[arm] = {split: np.asarray(handle[f"{split}_pred_std"])
                          for split in C.SPLITS}
    failure = EV.failure_cases(preds_std=preds, teacher=teacher, stats=stats,
                               audit=audit_cache, shared_cache=shared_cache,
                               srr=srr, predictor=predictor, data=data,
                               device=device)
    C.write_json(C.ANALYSIS / "failure_cases.json", failure)
    results = C.read_json(C.ANALYSIS / "results.json")
    evaluations = {arm: results["arms"][arm]["metrics"]
                   for arm in ("LINEAR", "MLP", "SHARED-ALL")}
    figure = plot_curves(_read_curve(C.RESULTS / "MLP_s0" / "curve.csv"),
                         _read_curve(C.RESULTS / "SHARED-ALL_s0" / "curve.csv"),
                         evaluations, results["teacher_reference"]["valid_task_rmse"])
    _ledger_add("post", gpu_seconds=0.0, cpu_seconds=0.0,
                failure_cases=True, figure=figure)
    return {"status": "completed", "figure": figure,
            "aggregate_swap": failure["aggregate_swap"],
            "worst": [{"row_id": c["row_id"], "atom_local": c["atom_local"],
                       "ego_n_atoms": c["ego_n_atoms"],
                       "residual": c["shared_all_residual_std"]}
                      for c in failure["worst"]]}


def cmd_train(args) -> dict[str, Any]:
    import torch
    import sso_teacher as T
    import sso_audit as A
    import sso_shared as S
    import sso_xprobe as XP
    import sso_eval as EV

    device = _device(args.device)
    teacher, teacher_meta = T.load_cache()
    stats = T.z_stats(teacher)
    z_std = _z_std(teacher, stats)
    srr, _ = C.load_srr_cache()
    audit_cache, audit_meta = A.load_audit()
    shared_cache, shared_meta = S.load_cache()
    template = S.template_from_cache(shared_cache)
    data = C.raw_data()
    predictor, columns = EV.frozen_reader(device)

    ledger = _ledger()
    prior = float(sum(s.get("gpu_seconds", 0.0) for s in ledger["stages"]) / 3600.0)
    t_start = time.perf_counter()
    results: dict[str, Any] = {"schema": "sso-results-v1", "round": C.ROUND_ID,
                               "created_at": C.utcnow(), "git": C.git_state(),
                               "test_accessed": False, "teacher": teacher_meta["path"],
                               "target_standardisation": {
                                   "mean": stats["mean"].tolist(),
                                   "std": stats["std"].tolist(),
                                   "source": "Train teacher responses only"},
                               "reader_columns": columns.tolist()}

    # ---------------- LINEAR ----------------
    t0 = time.perf_counter()
    linear = XP.linear_solve(srr, z_std["train"])
    linear_pred = {"train": XP.predict_linear(srr, linear, "train"),
                   "valid": XP.predict_linear(srr, linear, "valid")}
    linear_seconds = time.perf_counter() - t0
    linear_params = int(linear["A"].size + linear["b"].size)

    # ---------------- MLP ----------------
    t0 = time.perf_counter()
    mlp = XP.train_mlp(srr, z_std, device, epochs=C.EPOCHS, log_every=5)
    mlp_seconds = time.perf_counter() - t0
    mlp_pred = {"train": mlp["pred_train_std"], "valid": mlp["pred_valid_std"]}

    # ---------------- SHARED-ALL ----------------
    t0 = time.perf_counter()
    shared = S.train_shared(template, shared_cache, z_std, device,
                            epochs=C.EPOCHS, log_every=5)
    shared_seconds = time.perf_counter() - t0
    shared_pred = {"train": shared["pred_train_std"],
                   "valid": shared["pred_valid_std"]}

    # ---------------- evaluation ----------------
    arms = {
        "LINEAR": {"preds": linear_pred, "params": linear_params,
                   "cost_seconds": linear_seconds},
        "MLP": {"preds": mlp_pred, "params": int(mlp["n_parameters"]),
                "cost_seconds": mlp_seconds},
        "SHARED-ALL": {"preds": shared_pred, "params": int(shared["n_parameters"]),
                       "cost_seconds": shared_seconds},
    }
    evaluations: dict[str, Any] = {}
    preds_raw: dict[str, Any] = {}
    for name, arm in arms.items():
        ev = EV.evaluate_arm(name, arm["preds"], teacher, stats, predictor, data, device)
        evaluations[name] = ev["metrics"]
        preds_raw[name] = ev["preds_raw"]
    teacher_pred = {split: np.asarray(teacher[f"{split}_pred_raw"], dtype=np.float64)
                    for split in C.SPLITS}
    teacher_task = {split: C.rmse(teacher_pred[split],
                                  np.asarray(data["targets_raw"][split], dtype=np.float64))
                    for split in C.SPLITS}

    # ---------------- table ----------------
    table = []
    table.append({
        "Arm": "TEACHER", "Params": 464646,
        "Train R2": 1.0, "Valid R2": 1.0,
        "Valid response MSE": 0.0,
        "Whole-graph Fidelity RMSE": 0.0,
        "Valid Task RMSE": teacher_task["valid"],
        "Cost": "0.2047 A100-h (inherited run)",
        "Cost seconds": 736.75,
    })
    for name, arm in arms.items():
        m = evaluations[name]["splits"]
        table.append({
            "Arm": name, "Params": int(arm["params"]),
            "Train R2": m["train"]["response_r2_std_total"],
            "Valid R2": m["valid"]["response_r2_std_total"],
            "Valid response MSE": m["valid"]["response_mse_raw"],
            "Whole-graph Fidelity RMSE": m["valid"]["fidelity_rmse"],
            "Valid Task RMSE": m["valid"]["task_rmse"],
            "Cost": f"{arm['cost_seconds'] / 3600.0:.4f} A100-h",
            "Cost seconds": float(arm["cost_seconds"]),
        })
    results["table"] = table
    results["arms"] = {name: {"metrics": evaluations[name],
                              "params": int(arm["params"]),
                              "cost_seconds": float(arm["cost_seconds"])}
                       for name, arm in arms.items()}
    results["teacher_reference"] = {
        "params": 464646, "valid_task_rmse": teacher_task["valid"],
        "train_task_rmse": teacher_task["train"],
        "checkpoint": teacher_meta["path"],
        "checkpoint_sha256": teacher_meta["checkpoint_sha256"]}
    for name, curve in (("MLP", mlp["curve"]), ("SHARED-ALL", shared["curve"])):
        results.setdefault("optimisation", {})[name] = {
            "epochs": len(curve),
            "final_train_mse_std": curve[-1]["train_mse_std"],
            "final_valid_mse_std": curve[-1]["valid_mse_std"],
            "last5_train_improvement": float(curve[-6]["train_mse_std"]
                                             - curve[-1]["train_mse_std"]),
            "last5_valid_improvement": float(curve[-6]["valid_mse_std"]
                                             - curve[-1]["valid_mse_std"]),
            "still_decreasing": bool(curve[-1]["train_mse_std"]
                                     < curve[-6]["train_mse_std"]),
            "grad_norm_max": float(max(r["grad_norm_max"] for r in curve)),
            "parameter_state_changed": bool(
                (mlp if name == "MLP" else shared).get("parameters_changed", True)),
        }
    results["probe_details"] = {
        "LINEAR": {k: v for k, v in linear.items() if k not in ("A", "b")},
        "MLP": {k: (v if k != "state" else "saved in results/MLP_s0/state.npz")
                for k, v in mlp.items()
                if k not in ("pred_train_std", "pred_valid_std", "scale")},
        "SHARED-ALL": {k: v for k, v in shared.items()
                       if k not in ("pred_train_std", "pred_valid_std", "state")},
    }

    # ---------------- artefact directories ----------------
    for name, arm in arms.items():
        out_dir = C.RESULTS / f"{name}_s{C.SEED}"
        out_dir.mkdir(parents=True, exist_ok=True)
        curve = linear if name == "LINEAR" else (mlp if name == "MLP" else shared)
        if name != "LINEAR":
            _write_curve(out_dir / "curve.csv", curve["curve"])
        state = {"LINEAR_A": linear["A"].astype(np.float32),
                 "LINEAR_b": linear["b"].astype(np.float32)}
        if name == "MLP":
            for key, value in mlp["state"].items():
                state[f"mlp_{key.replace('.', '_')}"] = np.asarray(value, dtype=np.float32)
            state["input_scale"] = np.asarray(mlp["scale"], dtype=np.float64)
        if name == "SHARED-ALL":
            for key, value in shared["state"].items():
                state[f"shared_{key.replace('.', '_')}"] = np.asarray(value, dtype=np.float32)
        C.atomic_write_npz(out_dir / "parameters.npz", state)
        C.atomic_write_npz(out_dir / "predictions.npz", {
            f"{split}_pred_std": arm["preds"][split].astype(np.float32)
            for split in C.SPLITS})
        run = {"schema": "sso-run-v1", "round": C.ROUND_ID, "arm": name,
               "seed": C.SEED, "params": int(arm["params"]),
               "cost_seconds": float(arm["cost_seconds"]),
               "metrics": evaluations[name],
               "details": results["probe_details"][name],
               "test_accessed": False, "git": C.git_state(),
               "created_at": C.utcnow()}
        C.write_json(out_dir / "run.json", run)
    teacher_dir = C.RESULTS / "TEACHER_reference"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    C.write_json(teacher_dir / "run.json", results["teacher_reference"])

    # ---------------- checks ----------------
    ren = renumbering_check(device, n_graphs=12)
    leak = input_leakage_check(shared_cache)
    checks = {
        "teacher_replay": bool(teacher_meta["passes"]),
        "teacher_valid_rmse": teacher_meta["valid_rmse_reproduced"],
        "alignment": teacher_meta["alignment"],
        "shared_all_instances": shared_meta["checks"],
        "renumbering": ren,
        "input_leakage": leak,
        "mlp_finite": bool(mlp["finite"]),
        "shared_all_finite": bool(shared["finite"]),
        "shared_all_parameters_changed": bool(shared["parameters_changed"]),
        "mlp_grad_norm_max": float(mlp["grad_norm_max"]),
        "shared_all_grad_norm_max": float(shared["grad_norm_max"]),
        "test_accessed": False,
    }
    checks["passes"] = bool(
        checks["teacher_replay"] and ren["passes"] and leak["passes"]
        and checks["mlp_finite"] and checks["shared_all_finite"]
        and checks["shared_all_parameters_changed"]
        and shared_meta["checks"]["passes"]
        and np.isfinite([checks["mlp_grad_norm_max"],
                         checks["shared_all_grad_norm_max"]]).all())
    results["checks"] = checks
    C.write_json(C.ANALYSIS / "checks_train.json", checks)

    # ---------------- curves figure ----------------
    results["figure"] = plot_curves(mlp["curve"], shared["curve"], evaluations,
                                    teacher_task["valid"])

    # ---------------- failure cases ----------------
    failure = EV.failure_cases(
        preds_std={"LINEAR": linear_pred, "MLP": mlp_pred,
                   "SHARED-ALL": shared_pred},
        teacher=teacher, stats=stats, audit=audit_cache,
        shared_cache=shared_cache, srr=srr, predictor=predictor, data=data,
        device=device)
    C.write_json(C.ANALYSIS / "failure_cases.json", failure)

    # ---------------- write results ----------------
    results["cost"] = {
        "linear_seconds": float(linear_seconds),
        "mlp_seconds": float(mlp_seconds),
        "shared_all_seconds": float(shared_seconds),
        "train_stage_wall_seconds": float(time.perf_counter() - t_start),
        "prior_gpu_hours": prior,
        "train_stage_gpu_hours_estimate": float(
            (mlp_seconds + shared_seconds + max(0.0, time.perf_counter() - t_start
                                                - mlp_seconds - shared_seconds
                                                - linear_seconds)) / 3600.0),
    }
    C.write_json(C.ANALYSIS / "results.json", results)
    table_path = C.ANALYSIS / "main_table.csv"
    fields = ["Arm", "Params", "Train R2", "Valid R2", "Valid response MSE",
              "Whole-graph Fidelity RMSE", "Valid Task RMSE", "Cost", "Cost seconds"]
    tmp = table_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in table:
            writer.writerow(row)
    tmp.replace(table_path)
    gpu_seconds = float(mlp_seconds + shared_seconds)
    _ledger_add("train", gpu_seconds=gpu_seconds,
                cpu_seconds=float(linear_seconds + ren.get("seconds", 0.0)),
                wall_seconds=results["cost"]["train_stage_wall_seconds"],
                mlp_seconds=float(mlp_seconds),
                shared_all_seconds=float(shared_seconds),
                linear_seconds=float(linear_seconds),
                checks_pass=checks["passes"])
    C.log(f"main table written; SHARED-ALL Valid R2 "
          f"{evaluations['SHARED-ALL']['splits']['valid']['response_r2_std_total']:.4f}, "
          f"fidelity {evaluations['SHARED-ALL']['splits']['valid']['fidelity_rmse']:.4f}, "
          f"task {evaluations['SHARED-ALL']['splits']['valid']['task_rmse']:.4f}")
    return {"status": "completed", "checks": checks["passes"],
            "table": table}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prep", "timing", "train", "post"):
        p = sub.add_parser(name)
        p.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    handler = {"prep": cmd_prep, "timing": cmd_timing, "train": cmd_train,
               "post": cmd_post}[args.command]
    result = handler(args)
    print(json.dumps(result, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

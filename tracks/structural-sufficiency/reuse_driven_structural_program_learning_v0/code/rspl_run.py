"""RSPL-v0 entry point: staged, resumable execution with strict label freezing.

    python rspl_run.py prepare
    python rspl_run.py checks
    python rspl_run.py synthetic
    python rspl_run.py timing
    python rspl_run.py phase_a_source --candidate K-WL
    python rspl_run.py phase_a_discovery --candidate K-WL
    python rspl_run.py phase_a_select
    python rspl_run.py phase_a_eval --role E1
    python rspl_run.py phase_a_freeze
    python rspl_run.py phase_a_finalize
    python rspl_run.py phase_b_source --candidate K-WL
    python rspl_run.py phase_b_discovery --candidate K-WL
    python rspl_run.py phase_b_select
    python rspl_run.py phase_b_eval --role E1
    python rspl_run.py phase_b_freeze
    python rspl_run.py phase_b_finalize
    python rspl_run.py phase_c --arm full_reuse
    python rspl_run.py analyze
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
os.environ.setdefault("OMP_NUM_THREADS", "8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import rspl_adapt as A  # noqa: E402
import rspl_common as C  # noqa: E402
import rspl_data as D  # noqa: E402
import rspl_model as M  # noqa: E402
import rspl_prepare as PR  # noqa: E402
import rspl_programs as P  # noqa: E402
import rspl_synthetic as S  # noqa: E402
import rspl_train as T  # noqa: E402


# ---------------------------------------------------------------------------
# artifact helpers
# ---------------------------------------------------------------------------


def _device(name: str | None) -> str:
    if name:
        return name
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _atomic_json(path: Path, payload: Any) -> None:
    C.write_json(path, payload)


def append_run(entry: Mapping[str, Any]) -> None:
    """Append one run record under an exclusive lock (parallel GPU jobs)."""
    import fcntl

    path = C.ANALYSIS / "run_manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_suffix(".lock")
    with lock_path.open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        payload = {"round": C.ROUND_ID, "runs": [], "artifacts": {}}
        if path.is_file():
            payload = C.read_json(path)
        entry = dict(entry)
        entry.setdefault("finished_at", C.utcnow())
        entry.setdefault("git", C.git_state())
        entry.setdefault("environment", C.environment())
        payload["runs"].append(entry)
        C.write_json(path, payload)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def hash_file(path: Path) -> str:
    return C.sha256_file(path)


def _save_npz_pred(path: Path, rows: np.ndarray, pred_std: np.ndarray) -> str:
    C.atomic_write_npz(path, {"row_id": np.asarray(rows, dtype=np.int64),
                              "pred_std": np.asarray(pred_std, dtype=np.float64)})
    return hash_file(path)


def _load_npz_pred(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as handle:
        return {k: np.asarray(handle[k]) for k in handle.files}


# ---------------------------------------------------------------------------
# world: frozen real tables
# ---------------------------------------------------------------------------


class World:
    def __init__(self) -> None:
        # Remote training does not need RDKit: scaffold identities live only in
        # the frozen local preparation artifacts.
        self.data = D.load_real(with_scaffolds=False)
        self.split = PR.load_split()
        self.families = PR.load_families()
        self.train = self.data.graphs["train"]
        self.n = len(self.train)
        self.source_fit_rows = np.asarray(self.split["source_fit_rows"], dtype=np.int64)
        self.source_dev_rows = np.asarray(self.split["source_dev_rows"], dtype=np.int64)
        self.source_fit = T.Table(
            "source_fit", [self.train[i] for i in self.source_fit_rows],
            np.asarray(self.data.labels["train"])[self.source_fit_rows],
            self.data.atom_dims, self.data.bond_dims,
            row_ids=np.asarray(self.data.row_ids["train"])[self.source_fit_rows],
        )
        self.source_dev = T.Table(
            "source_dev", [self.train[i] for i in self.source_dev_rows],
            np.asarray(self.data.labels["train"])[self.source_dev_rows],
            self.data.atom_dims, self.data.bond_dims,
            row_ids=np.asarray(self.data.row_ids["train"])[self.source_dev_rows],
        )
        self.roles: dict[str, dict[str, Any]] = {}
        for role, row in self.split["families"].items():
            support_global = np.asarray(row["support_rows"], dtype=np.int64)
            query_global = np.asarray(row["query_rows"], dtype=np.int64)
            self.roles[role] = {
                "template": row["template"],
                "key": tuple(row["canonical_key"]),
                "support_rows": np.arange(support_global.size, dtype=np.int64),
                "query_rows": np.arange(query_global.size, dtype=np.int64),
                "support_global_rows": support_global,
                "query_global_rows": query_global,
                "support": T.Table(
                    f"{role}_support", [self.train[i] for i in support_global],
                    np.asarray(self.data.labels["train"])[support_global],
                    self.data.atom_dims, self.data.bond_dims,
                    row_ids=np.asarray(self.data.row_ids["train"])[support_global]),
                "query": T.Table(
                    f"{role}_query", [self.train[i] for i in query_global],
                    np.asarray(self.data.labels["train"])[query_global],
                    self.data.atom_dims, self.data.bond_dims,
                    row_ids=np.asarray(self.data.row_ids["train"])[query_global]),
            }

    def atom_dim(self) -> int:
        return int(sum(self.data.atom_dims))

    def bond_dim(self) -> int:
        return int(sum(self.data.bond_dims))


# ---------------------------------------------------------------------------
# synthetic tables
# ---------------------------------------------------------------------------


def synthetic_path() -> Path:
    return C.DATA / "synthetic_v1.npz"


def load_synthetic() -> tuple[S.SyntheticBundle, Any, Any, dict[str, Any]]:
    if not synthetic_path().is_file():
        raise SystemExit(f"synthetic dataset missing: {synthetic_path()} (run rspl_run.py synthetic)")
    bundle = S.load(synthetic_path())
    fit, dev, fams = S.tables(bundle)
    return bundle, fit, dev, fams


def synthetic_roles(fams: Mapping[str, Any], bundle: S.SyntheticBundle) -> dict[str, dict[str, Any]]:
    roles = {}
    for role, (template, support, query) in fams.items():
        roles[role] = {"template": template, "key": tuple(bundle.manifest["targets"][role]["key"]),
                       "support": support, "query": query,
                       "support_rows": np.arange(len(support.graphs), dtype=np.int64),
                       "query_rows": np.arange(len(query.graphs), dtype=np.int64)}
    return roles


# ---------------------------------------------------------------------------
# selection logic
# ---------------------------------------------------------------------------


def select_candidate(source_rows: Mapping[str, Any], discovery: Mapping[str, Any],
                     source_std: float) -> dict[str, Any]:
    dev = {c: float(source_rows[c]["best"]["dev_rmse_raw"]) for c in C.CANDIDATES}
    k_pred = min(C.CANDIDATES, key=lambda c: (dev[c], C.CANDIDATES.index(c)))
    eligible = [c for c in C.CANDIDATES if dev[c] <= dev[k_pred] + C.ELIGIBILITY_FRAC_STD * float(source_std)]
    scores = {}
    for c in eligible:
        d = discovery[c]
        values = [d["roles"][role][str(k)]["rmse_raw"] for role in ("D1", "D2") for k in (8, 32)]
        scores[c] = float(np.mean(values))
    k_reuse = min(eligible, key=lambda c: (scores[c], dev[c], C.CANDIDATES.index(c)))
    return {
        "source_dev_rmse": dev,
        "source_fit_std": float(source_std),
        "k_pred": k_pred,
        "eligibility_margin": C.ELIGIBILITY_FRAC_STD * float(source_std),
        "eligible": eligible,
        "reuse_score": scores,
        "k_reuse": k_reuse,
        "selection_rule": "reuse_score over D1/D2 REUSE k=8,32; eligible within 0.03*source_std of K_PRED",
    }


def update_selection(phase: str, payload: Mapping[str, Any]) -> None:
    path = C.ANALYSIS / "selection.json"
    data = C.read_json(path) if path.is_file() else {"schema": "rspl-selection-v1", "round": C.ROUND_ID}
    data[phase] = dict(payload)
    data["updated_at"] = C.utcnow()
    C.write_json(path, data)


def selection_of(phase: str) -> dict[str, Any]:
    path = C.ANALYSIS / "selection.json"
    if not path.is_file():
        raise SystemExit("selection.json missing (run the *select stage first)")
    payload = C.read_json(path)
    if phase not in payload:
        raise SystemExit(f"selection.json has no {phase} entry")
    return payload[phase]


# ---------------------------------------------------------------------------
# stages: data / checks / synthetic / timing
# ---------------------------------------------------------------------------


def stage_prepare() -> None:
    out = PR.prepare()
    append_run({"stage": "prepare", "families": [f["role"] for f in out["families"]["families"]],
                "source_pool": out["families"]["source_pool"], "hours": out["families"]["hours"]})


def stage_checks() -> None:
    import rspl_verify as V
    result = V.run_all()
    _atomic_json(C.ANALYSIS / "checks.json", result)
    append_run({"stage": "checks", "all_passed": result["all_passed"]})
    if not result["all_passed"]:
        raise SystemExit("correctness checks failed")


def stage_synthetic() -> None:
    bundle = S.generate(verbose=True)
    S.save(synthetic_path(), bundle)
    digest = hash_file(synthetic_path())
    manifest = dict(bundle.manifest)
    manifest["sha256"] = digest
    manifest["n_graphs"] = int(sum(len(rec["graphs"]) for rec in bundle.mechanism.values()
                                   if isinstance(rec, dict)))
    _atomic_json(C.ANALYSIS / "synthetic_manifest.json", manifest)
    append_run({"stage": "synthetic", "sha256": digest})


def stage_timing(device_name: str | None = None) -> None:
    device = _device(device_name)
    world = World()
    bundle, sfit, sdev, sfams = load_synthetic()
    results: dict[str, Any] = {"schema": "rspl-timing-v1", "round": C.ROUND_ID, "device": str(device),
                               "measured_at": C.utcnow()}

    def peak_mb() -> float | None:
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024.0 ** 2))
        return None

    def epoch_time(table: T.Table, candidate: str, epochs_for_schedule: int, steps_limit: int) -> float:
        model = M.build_model(T.atom_input_dim(table), T.bond_input_dim(table), candidate).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=C.PEAK_LR, weight_decay=C.WEIGHT_DECAY)
        rows = np.arange(len(table.graphs), dtype=np.int64)
        start = time.perf_counter()
        model.train()
        for i, s in enumerate(range(0, rows.size, C.BATCH_SIZE)):
            if i >= steps_limit:
                break
            chunk = rows[s:s + C.BATCH_SIZE]
            batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in table.batch(candidate, chunk).items()}
            y = torch.as_tensor((np.asarray(table.labels)[chunk] - np.asarray(table.labels).mean()) /
                                np.asarray(table.labels).std(), dtype=torch.float32, device=device)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(batch), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            opt.step()
        return (time.perf_counter() - start) / max(1, min(steps_limit, math.ceil(rows.size / C.BATCH_SIZE)))

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_syn = epoch_time(sfit, "K-WL", C.SYNTH_SOURCE_EPOCHS, 6)
    mem_syn = peak_mb()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_real = epoch_time(world.source_fit, "K-WL", C.SOURCE_EPOCHS, 6)
    mem_real = peak_mb()
    full_table = T.Table("full", world.train, world.data.labels["train"], world.data.atom_dims, world.data.bond_dims)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t_full = epoch_time(full_table, "K-WL", C.FULL_EPOCHS, 6)
    mem_full = peak_mb()
    # one full batch per candidate: binding-count / memory cost of the three libraries
    memory_by_candidate = {}
    rows_batch = np.arange(min(C.BATCH_SIZE, len(world.source_fit.graphs)), dtype=np.int64)
    for candidate in C.CANDIDATES:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model = M.build_model(world.atom_dim(), world.bond_dim(), candidate).to(device)
        model.train()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        batch = {k: (v.to(device) if hasattr(v, "to") else v)
                 for k, v in world.source_fit.batch(candidate, rows_batch).items()}
        y = torch.zeros(rows_batch.size, device=device)
        loss = torch.nn.functional.mse_loss(model(batch), y)
        loss.backward()
        memory_by_candidate[candidate] = peak_mb()
        del model, batch, loss

    # adaptation timing: one full 150-step run on k=32
    model = M.build_model(world.atom_dim(), world.bond_dim(), "K-WL").to(device)
    role = world.roles["D1"]
    scaler = T.target_scaler(world.source_fit.labels)
    t0 = time.perf_counter()
    T.run_adaptation(model=model, candidate="K-WL", template=role["template"], key=role["key"],
                     support=role["support"], support_rows=role["support_rows"], query=role["query"],
                     query_rows=role["query_rows"], method="REUSE", k=32, scaler=scaler,
                     device=device, steps=C.ADAPT_STEPS, collect=False)
    t_adapt = time.perf_counter() - t0

    binding_counts = {}
    for candidate in C.CANDIDATES:
        bindings = world.source_fit.bindings(candidate)
        binding_counts[candidate] = {
            "W_calls": int(sum(b.w_nodes.shape[0] for b in bindings)),
            "B_calls": int(sum(b.b_nodes.shape[0] for b in bindings)),
            "directed_edges": int(sum(2 * g.m for g in world.source_fit.graphs)),
        }
    n_spe_real = math.ceil(len(world.source_fit.graphs) / C.BATCH_SIZE)
    n_spe_full = math.ceil(len(world.train) / C.BATCH_SIZE)
    n_spe_syn = math.ceil(len(sfit.graphs) / C.BATCH_SIZE)
    estimates = {
        "phase_a_source": 3 * C.SYNTH_SOURCE_EPOCHS * t_syn,
        "phase_a_discovery": 3 * 4 * t_adapt,
        "phase_a_eval": 2 * (5 * 2 + 2) * t_adapt,
        "phase_b_source": 3 * C.SOURCE_EPOCHS * t_real,
        "phase_b_discovery": 3 * 4 * t_adapt,
        "phase_b_eval": 2 * (5 * 2 + 2) * t_adapt,
        "phase_c": 2 * C.FULL_EPOCHS * t_full,
    }
    total = float(sum(estimates.values()))
    results.update({
        "epoch_seconds": {"synthetic_source": t_syn, "real_source": t_real, "full_train": t_full},
        "peak_memory_mb": {"synthetic_source": mem_syn, "real_source": mem_real, "full_train": mem_full,
                           "one_train_batch_by_candidate": memory_by_candidate},
        "steps_per_epoch": {"synthetic": n_spe_syn, "real_source": n_spe_real, "full": n_spe_full},
        "adaptation_seconds_k32_150": t_adapt,
        "binding_counts_source_fit": binding_counts,
        "estimated_seconds": estimates,
        "estimated_gpu_hours": total / 3600.0,
        "budget_gpu_hours": 4.0,
        "budget_feasible": bool(total / 3600.0 <= 4.0),
        "note": "wall-clock estimates assume independent runs; two GPUs run candidates in parallel",
    })
    _atomic_json(C.ANALYSIS / "timing.json", results)
    append_run({"stage": "timing", "gpu_hours": total / 3600.0, "feasible": results["budget_feasible"]})
    C.log(f"timing: estimated {total / 3600.0:.3f} GPU hours "
          f"(source real {estimates['phase_b_source'] / 60:.1f} min, phase C {estimates['phase_c'] / 60:.1f} min)")
    if not results["budget_feasible"]:
        raise SystemExit("BUDGET_INFEASIBLE")


# ---------------------------------------------------------------------------
# source training / discovery / evaluation (shared by both phases)
# ---------------------------------------------------------------------------


def _source_paths(phase: str, candidate: str) -> Path:
    return C.RESULTS / phase / "source" / candidate.replace("-", "_")


def train_phase_source(phase: str, candidate: str, device_name: str | None) -> None:
    device = _device(device_name)
    if phase == "phase_a":
        _, fit, dev, _ = load_synthetic()
        epochs = C.SYNTH_SOURCE_EPOCHS
    else:
        world = World()
        fit, dev = world.source_fit, world.source_dev
        epochs = C.SOURCE_EPOCHS
    out_dir = _source_paths(phase, candidate)
    summary = T.train_source(table_fit=fit, table_dev=dev, candidate=candidate, device=device,
                             epochs=epochs, out_dir=out_dir)
    append_run({"stage": f"{phase}_source", "candidate": candidate, "device": str(device),
                "best_dev": summary["best"], "gpu_hours": summary["gpu_hours"],
                "checkpoint": str(out_dir / "checkpoint_best_dev.pt")})


def load_source(phase: str, candidate: str, table: T.Table, device: str) -> tuple[M.ProgramModel, dict[str, Any]]:
    path = _source_paths(phase, candidate) / "checkpoint_best_dev.pt"
    if not path.is_file():
        raise SystemExit(f"source checkpoint missing: {path}")
    ckpt = T.load_checkpoint(path, map_location=device)
    model = M.build_model(T.atom_input_dim(table), T.bond_input_dim(table), candidate).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


def _role_from_world(world: World, role: str) -> dict[str, Any]:
    return world.roles[role]


def run_discovery(phase: str, candidate: str, device_name: str | None, roles: Mapping[str, Any],
                  source_fit: T.Table, out_dir: Path) -> dict[str, Any]:
    device = _device(device_name)
    model, ckpt = load_source(phase, candidate, source_fit, device)
    scaler = T.target_scaler(source_fit.labels)
    payload = {"candidate": candidate, "source_dev_rmse": float(ckpt.get("dev_rmse_raw", float("nan"))),
               "source_fit_std": float(scaler["std"]), "roles": {}, "runs": []}
    for role in ("D1", "D2"):
        r = roles[role]
        payload["roles"][role] = {}
        for k in (8, 32):
            res = T.run_adaptation(model=model, candidate=candidate, template=r["template"], key=r["key"],
                                   support=r["support"], support_rows=r["support_rows"],
                                   query=r["query"], query_rows=r["query_rows"], method="REUSE",
                                   k=k, scaler=scaler, device=device)
            # discovery labels are permitted for D1/D2 only
            y = np.asarray(r["query"].labels, dtype=np.float64)
            metrics = T.adaptation_metrics(res["query_pred_std"], y, scaler)
            pred_path = out_dir / "predictions" / f"{role}_REUSE_k{k}.npz"
            sha = _save_npz_pred(pred_path, _query_ids(phase, r), res["query_pred_std"])
            payload["roles"][role][str(k)] = {
                "rmse_raw": metrics["rmse_raw"], "mae_raw": metrics["mae_raw"],
                "prediction_sha256": sha, "trainable_parameters": res["trainable_parameters"],
                "seconds": res["seconds"], "frozen_unchanged": res["frozen_before"] == res["frozen_after"],
            }
            payload["runs"].append({"role": role, "k": k, "seconds": res["seconds"]})
            torch.save(res["adapter_state"], out_dir / f"adapter_{role}_k{k}.pt")
            C.log(f"{phase}/{candidate} discovery {role} k={k}: RMSE {metrics['rmse_raw']:.6f}")
    scores = [payload["roles"][role][str(k)]["rmse_raw"] for role in ("D1", "D2") for k in (8, 32)]
    payload["reuse_score"] = float(np.mean(scores))
    _atomic_json(out_dir / "discovery.json", payload)
    append_run({"stage": f"{phase}_discovery", "candidate": candidate, "reuse_score": payload["reuse_score"],
                "gpu_hours": sum(r["seconds"] for r in payload["runs"]) / 3600.0})
    return payload


def _query_ids(phase: str, role: Mapping[str, Any]) -> np.ndarray:
    if role["query"].row_ids is not None:
        return np.asarray(role["query"].row_ids, dtype=np.int64)
    return np.arange(len(role["query"].graphs), dtype=np.int64)


def stage_select(phase: str, device_name: str | None = None) -> None:
    source_rows = {}
    discovery = {}
    for candidate in C.CANDIDATES:
        traj = _source_paths(phase, candidate) / "trajectory.json"
        disc = _source_paths(phase, candidate) / "discovery.json"
        if not traj.is_file() or not disc.is_file():
            raise SystemExit(f"{phase}: missing source/discovery artifacts for {candidate}")
        source_rows[candidate] = C.read_json(traj)
        discovery[candidate] = C.read_json(disc)
    std = float(discovery[C.CANDIDATES[0]]["source_fit_std"])
    selection = select_candidate(source_rows, discovery, std)
    update_selection(phase, selection)
    frozen = {c: {"source_checkpoint_sha256": hash_file(_source_paths(phase, c) / "checkpoint_best_dev.pt"),
                  "discovery_sha256": hash_file(_source_paths(phase, c) / "discovery.json")} for c in C.CANDIDATES}
    update_selection(phase, {**selection, "artifacts": frozen})
    append_run({"stage": f"{phase}_select", "k_pred": selection["k_pred"], "k_reuse": selection["k_reuse"]})
    C.log(f"{phase} selection: K_PRED={selection['k_pred']} K_REUSE={selection['k_reuse']} "
          f"scores={selection['reuse_score']}")


def _eval_dir(phase: str, role: str) -> Path:
    return C.RESULTS / phase / "eval" / role


def stage_eval(phase: str, role_name: str, device_name: str | None = None) -> None:
    device = _device(device_name)
    selection = selection_of(phase)
    k_reuse, k_pred = selection["k_reuse"], selection["k_pred"]
    if phase == "phase_a":
        bundle, source_fit, _, sfams = load_synthetic()
        roles = synthetic_roles(sfams, bundle)
    else:
        world = World()
        roles = world.roles
        source_fit = world.source_fit
    role = roles[role_name]
    scaler = T.target_scaler(source_fit.labels)
    model, ckpt = load_source(phase, k_reuse, source_fit, device)
    out_dir = _eval_dir(phase, role_name) / k_reuse
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = _query_ids(phase, role)
    meta: dict[str, Any] = {"phase": phase, "role": role_name, "template": role["template"],
                            "key": list(role["key"]), "k_reuse": k_reuse, "k_pred": k_pred,
                            "source_checkpoint_sha256": hash_file(_source_paths(phase, k_reuse) / "checkpoint_best_dev.pt"),
                            "methods": {}, "query_labels_read": False}

    # k = 0: one shared source prediction for every method
    zero = T.run_adaptation(model=model, candidate=k_reuse, template=role["template"], key=role["key"],
                            support=role["support"], support_rows=role["support_rows"],
                            query=role["query"], query_rows=role["query_rows"], method="REUSE",
                            k=0, scaler=scaler, device=device)
    zero_sha = _save_npz_pred(out_dir / "ZERO_k0.npz", ids, zero["query_pred_std"])
    meta["zero"] = {"prediction_sha256": zero_sha, "row_id_sha256": C.sha256_array(ids)}
    for method in C.METHODS:
        meta["methods"][method] = {"0": {"prediction_sha256": zero_sha, "file": "ZERO_k0.npz"}}
    for k in (8, 32):
        for method in C.METHODS:
            res = T.run_adaptation(model=model, candidate=k_reuse, template=role["template"], key=role["key"],
                                   support=role["support"], support_rows=role["support_rows"],
                                   query=role["query"], query_rows=role["query_rows"], method=method,
                                   k=k, scaler=scaler, device=device)
            name = f"{method}_k{k}.npz"
            sha = _save_npz_pred(out_dir / name, ids, res["query_pred_std"])
            torch.save(res["adapter_state"], out_dir / f"{method}_k{k}_adapter.pt")
            if res["fresh_state"] is not None:
                torch.save(res["fresh_state"], out_dir / f"{method}_k{k}_fresh.pt")
            meta["methods"][method][str(k)] = {
                "prediction_sha256": sha, "file": name,
                "trainable_parameters": res["trainable_parameters"],
                "seconds": res["seconds"],
                "frozen_unchanged": res["frozen_before"] == res["frozen_after"],
                "adapter_state_sha256": res["adapter_state_sha256"],
                "fresh_state_sha256": res["fresh_state_sha256"],
                "support_rows": [int(x) for x in role["support_rows"][:k]],
                "support_row_ids": [int(x) for x in role["support"].row_ids[:k]] if role["support"].row_ids is not None else [],
                "loss_curve": res["loss_curve"],
            }
            C.log(f"{phase} eval {role_name}/{method} k={k}: pred sha {sha[:10]}")
        # the prediction-oriented candidate is only compared on REUSE, and only if different
        if phase == "phase_a":
            rec_support = bundle.mechanism[f"{role_name}_support"]
            rec_query = bundle.mechanism[f"{role_name}_query"]
            for k_oracle in (8, 32):
                fit = S.oracle_fit_gamma(rec_support["z"], rec_support["q"], rec_support["labels"], k_oracle)
                pred = S.oracle_predict(rec_query["z"], rec_query["q"], fit["gamma"])
                name = f"ORACLE_k{k_oracle}.npz"
                sha = _save_npz_pred(out_dir / name, ids, pred)
                meta.setdefault("oracle", {})[str(k_oracle)] = {
                    "prediction_sha256": sha, "file": name, "gamma": fit["gamma"],
                    "support_mse": fit["support_mse"],
                }
        if k_reuse != k_pred:
            pred_model, _ = load_source(phase, k_pred, source_fit, device)
            res = T.run_adaptation(model=pred_model, candidate=k_pred, template=role["template"], key=role["key"],
                                   support=role["support"], support_rows=role["support_rows"],
                                   query=role["query"], query_rows=role["query_rows"], method="REUSE",
                                   k=k, scaler=scaler, device=device)
            name = f"KPRED_REUSE_k{k}.npz"
            sha = _save_npz_pred(out_dir / name, ids, res["query_pred_std"])
            meta.setdefault("k_pred_reuse", {})[str(k)] = {"prediction_sha256": sha, "file": name,
                                                           "trainable_parameters": res["trainable_parameters"]}
    _atomic_json(out_dir / "meta.json", meta)
    append_run({"stage": f"{phase}_eval", "role": role_name, "k_reuse": k_reuse,
                "gpu_hours": 0.0, "frozen_predictions": True})


def stage_freeze(phase: str) -> None:
    selection = selection_of(phase)
    k_reuse, k_pred = selection["k_reuse"], selection["k_pred"]
    required = {}
    for role in ("E1", "E2"):
        out_dir = _eval_dir(phase, role) / k_reuse
        meta_path = out_dir / "meta.json"
        if not meta_path.is_file():
            raise SystemExit(f"missing frozen evaluation meta: {meta_path}")
        meta = C.read_json(meta_path)
        for method in C.METHODS:
            for k in ("8", "32"):
                row = meta["methods"][method][k]
                path = out_dir / row["file"]
                actual = hash_file(path)
                if actual != row["prediction_sha256"]:
                    raise SystemExit(f"prediction hash mismatch before freeze: {path}")
                required[str(path.relative_to(C.ROUND))] = actual
        zero_path = out_dir / "ZERO_k0.npz"
        if hash_file(zero_path) != meta["zero"]["prediction_sha256"]:
            raise SystemExit(f"frozen zero-shot prediction changed: {zero_path}")
        required[str(zero_path.relative_to(C.ROUND))] = meta["zero"]["prediction_sha256"]
        if phase == "phase_a":
            for k_oracle in ("8", "32"):
                row = meta["oracle"][k_oracle]
                path = out_dir / row["file"]
                if hash_file(path) != row["prediction_sha256"]:
                    raise SystemExit(f"frozen oracle prediction changed: {path}")
                required[str(path.relative_to(C.ROUND))] = row["prediction_sha256"]
        if k_reuse != k_pred and "k_pred_reuse" in meta:
            for k in ("8", "32"):
                row = meta["k_pred_reuse"][k]
                path = out_dir / row["file"]
                required[str(path.relative_to(C.ROUND))] = hash_file(path)
    payload = {
        "schema": "rspl-freeze-v1", "round": C.ROUND_ID, "phase": phase,
        "k_reuse": k_reuse, "k_pred": k_pred,
        "frozen_at": C.utcnow(), "prediction_sha256": required,
        "n_files": len(required),
        "official_valid_used": False,
        "independent_query_labels_read": False,
        "statement": "All E1/E2 query predictions above are fixed before any E1/E2 query label is read.",
    }
    _atomic_json(C.ANALYSIS / f"freeze_{phase}.json", payload)
    append_run({"stage": f"{phase}_freeze", "n_files": len(required)})


def verify_freeze(phase: str) -> dict[str, Any]:
    path = C.ANALYSIS / f"freeze_{phase}.json"
    if not path.is_file():
        raise SystemExit(f"freeze manifest missing: {path}")
    payload = C.read_json(path)
    selection = selection_of(phase)
    if payload["k_reuse"] != selection["k_reuse"] or payload["k_pred"] != selection["k_pred"]:
        raise SystemExit("freeze manifest does not match the frozen selection")
    for rel, expected in payload["prediction_sha256"].items():
        path = C.ROUND / rel
        if not path.is_file():
            raise SystemExit(f"frozen prediction file missing: {path}")
        if hash_file(path) != expected:
            raise SystemExit(f"frozen prediction changed after freeze: {path}")
    return payload


# ---------------------------------------------------------------------------
# finalisation: metrics (only place that reads independent query labels)
# ---------------------------------------------------------------------------


def _query_labels(phase: str, role: Mapping[str, Any]) -> np.ndarray:
    return np.asarray(role["query"].labels, dtype=np.float64)


def _pred_file(phase: str, role: str, k_reuse: str, method: str, k: int) -> Path:
    return _eval_dir(phase, role) / k_reuse / f"{method}_k{k}.npz"


def _metrics_from_pred(phase: str, roles: Mapping[str, Any], k_reuse: str, role: str, method: str,
                       k: int, scaler: Mapping[str, float]) -> dict[str, Any]:
    if int(k) == 0:
        path = _eval_dir(phase, role) / k_reuse / "ZERO_k0.npz"
    else:
        path = _pred_file(phase, role, k_reuse, method, k)
    pred = _load_npz_pred(path)
    y = np.asarray(roles[role]["query"].labels, dtype=np.float64)
    pred_raw = pred["pred_std"] * float(scaler["std"]) + float(scaler["mean"])
    return {"rmse_raw": C.rmse(pred_raw, y), "mae_raw": C.mae(pred_raw, y),
            "pred_raw": pred_raw, "y_raw": y, "row_id": pred["row_id"]}


def paired_bootstrap(per_method: Mapping[str, Mapping[str, np.ndarray]], baseline_methods: Sequence[str],
                     target: str, n_resamples: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(next(iter(per_method.values()))["y_raw"])
    deltas = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        y = None
        rmses = {}
        for method, payload in per_method.items():
            y = payload["y_raw"]
            d = payload["pred_raw"][idx] - y[idx]
            rmses[method] = float(np.sqrt(np.mean(d * d)))
        baselines = [rmses[m] for m in baseline_methods if m in rmses]
        deltas.append(min(baselines) - rmses[target])
    deltas = np.asarray(deltas)
    return {"mean": float(np.mean(deltas)), "ci95": [float(np.quantile(deltas, 0.025)),
                                                     float(np.quantile(deltas, 0.975))]}


def _finalize_phase(phase: str) -> dict[str, Any]:
    freeze = verify_freeze(phase)
    selection = selection_of(phase)
    k_reuse, k_pred = selection["k_reuse"], selection["k_pred"]
    if phase == "phase_a":
        bundle, source_fit, _, sfams = load_synthetic()
        roles = synthetic_roles(sfams, bundle)
    else:
        world = World()
        roles = world.roles
        source_fit = world.source_fit
    scaler = T.target_scaler(source_fit.labels)
    metrics: dict[str, Any] = {
        "schema": "rspl-metrics-v1", "round": C.ROUND_ID, "phase": phase,
        "selection": selection, "freeze_manifest": freeze["prediction_sha256"],
        "query_labels_read_at": C.utcnow(), "roles": {}, "bootstrap": {},
    }
    for role_name in ("E1", "E2"):
        out = {}
        for method in C.METHODS:
            out[method] = {}
            for k in (0, 8, 32):
                out[method][str(k)] = _metrics_from_pred(phase, roles, k_reuse, role_name, method, k, scaler)
        if k_reuse != k_pred:
            out["KPRED_REUSE"] = {}
            for k in (0, 8, 32):
                if k == 0:
                    out["KPRED_REUSE"]["0"] = out["REUSE"]["0"]
                    continue
                path = _eval_dir(phase, role_name) / k_reuse / f"KPRED_REUSE_k{k}.npz"
                pred = _load_npz_pred(path)
                y = np.asarray(roles[role_name]["query"].labels, dtype=np.float64)
                pred_raw = pred["pred_std"] * float(scaler["std"]) + float(scaler["mean"])
                out["KPRED_REUSE"][str(k)] = {"rmse_raw": C.rmse(pred_raw, y), "mae_raw": C.mae(pred_raw, y),
                                              "pred_raw": pred_raw, "y_raw": y, "row_id": pred["row_id"]}
        metrics["roles"][role_name] = {
            method: {k: {"rmse_raw": v["rmse_raw"], "mae_raw": v["mae_raw"]} for k, v in rows.items()}
            for method, rows in out.items()
        }
        # paired bootstrap of (best baseline - REUSE) on this family's query molecules
        baselines = ["DIRECT", "REP", "FRESH"]
        boot = {}
        for k in (8, 32):
            per = {m: out[m][str(k)] for m in C.METHODS if m != "UNBOUND"}
            boot[str(k)] = paired_bootstrap(per, baselines, "REUSE", C.BOOTSTRAP["n_resamples"], C.BOOTSTRAP["seed"])
        metrics["bootstrap"][role_name] = boot

    def arm_mean(method: str) -> float:
        vals = [metrics["roles"][r][method][str(k)]["rmse_raw"] for r in ("E1", "E2") for k in (8, 32)]
        return float(np.mean(vals))

    def zero_mean() -> float:
        return float(np.mean([metrics["roles"][r]["REUSE"]["0"]["rmse_raw"] for r in ("E1", "E2")]))

    m = {method: arm_mean(method) for method in C.METHODS}
    m_zero = zero_mean()
    metrics["arm"] = {"M_ZERO": m_zero, **{f"M_{k}": v for k, v in m.items()},
                      "gain_reuse": float(min(m["DIRECT"], m["REP"], m["FRESH"]) - m["REUSE"]),
                      "gain_binding": float(m["UNBOUND"] - m["REUSE"])}
    per_family = {}
    for role_name in ("E1", "E2"):
        rows = metrics["roles"][role_name]
        means = {method: float(np.mean([rows[method][str(k)]["rmse_raw"] for k in (8, 32)])) for method in C.METHODS}
        best_baseline = min(means["DIRECT"], means["REP"], means["FRESH"])
        per_family[role_name] = {"means": means, "best_baseline": best_baseline,
                                 "reuse_minus_best_baseline": means["REUSE"] - best_baseline}
    metrics["family_means"] = per_family
    _atomic_json(C.ANALYSIS / f"metrics_{phase}.json", metrics)
    return metrics


def stage_finalize(phase: str) -> dict[str, Any]:
    metrics = _finalize_phase(phase)
    append_run({"stage": f"{phase}_finalize", "M_REUSE": metrics["arm"]["M_REUSE"],
                "gain_reuse": metrics["arm"]["gain_reuse"], "gain_binding": metrics["arm"]["gain_binding"]})
    return metrics


# ---------------------------------------------------------------------------
# Phase A promotion
# ---------------------------------------------------------------------------


def stage_promotion() -> None:
    metrics = C.read_json(C.ANALYSIS / "metrics_phase_a.json")
    selection = selection_of("phase_a")
    source_std = float(selection["source_fit_std"])
    bundle = S.load(synthetic_path())
    oracle = {"roles": {}}
    for role in ("E1", "E2"):
        rec_query = bundle.mechanism[f"{role}_query"]
        meta = C.read_json(_eval_dir("phase_a", role) / selection["k_reuse"] / "meta.json")
        role_rows = {}
        for k in (8, 32):
            pred = _load_npz_pred(C.ROUND / "results/phase_a/eval" / role / selection["k_reuse"] / f"ORACLE_k{k}.npz")
            role_rows[str(k)] = {"gamma": meta["oracle"][str(k)]["gamma"],
                                 "support_mse": meta["oracle"][str(k)]["support_mse"],
                                 "query_rmse": C.rmse(pred["pred_std"], rec_query["labels"])}
        oracle["roles"][role] = role_rows
    oracle_rmse = float(np.mean([oracle["roles"][r][str(k)]["query_rmse"] for r in ("E1", "E2") for k in (8, 32)]))
    oracle["mean_query_rmse"] = oracle_rmse
    oracle["threshold"] = C.SYNTH_PROMOTION["oracle_rmse_max_frac_std"] * source_std
    oracle["passed"] = bool(oracle_rmse <= oracle["threshold"])

    arm = metrics["arm"]
    k_reuse = selection["k_reuse"]
    dev = float(selection["source_dev_rmse"][k_reuse])
    conditions = {
        "oracle_query_rmse": oracle["passed"],
        "reuse_source_dev": bool(dev <= C.SYNTH_PROMOTION["reuse_source_dev_max_frac_std"] * source_std),
        "m_reuse_vs_zero": bool(arm["M_REUSE"] <= C.SYNTH_PROMOTION["m_reuse_max_frac_m_zero"] * arm["M_ZERO"]),
        "m_reuse_vs_baselines": bool(arm["M_REUSE"] <= C.SYNTH_PROMOTION["m_reuse_max_frac_best_baseline"] *
                                     min(arm["M_DIRECT"], arm["M_REP"], arm["M_FRESH"])),
        "per_family_reuse": all(metrics["family_means"][r]["reuse_minus_best_baseline"] <= 0.0 for r in ("E1", "E2")),
    }
    passed = all(conditions.values())
    payload = {
        "schema": "rspl-promotion-v1", "phase": "phase_a",
        "source_fit_std": source_std, "k_reuse": k_reuse,
        "oracle": oracle, "arm": arm, "family_means": metrics["family_means"],
        "conditions": conditions, "promoted": bool(passed),
        "label": None if passed else "SYNTHETIC_REUSE_NOT_ESTABLISHED",
    }
    if not passed:
        failed = [k for k, v in conditions.items() if not v]
        payload["diagnosis"] = _synthetic_diagnosis(metrics, failures=failed)
    _atomic_json(C.ANALYSIS / "promotion_phase_a.json", payload)
    append_run({"stage": "phase_a_promotion", "promoted": bool(passed)})
    if not passed:
        raise SystemExit("SYNTHETIC_REUSE_NOT_ESTABLISHED")
    C.log("Phase A promotion passed")


def _synthetic_diagnosis(metrics: Mapping[str, Any], failures: Sequence[str]) -> str:
    if "reuse_source_dev" in failures:
        return "the correct program did not reach sufficient source prediction ability"
    if "m_reuse_vs_zero" in failures or "per_family_reuse" in failures:
        return "the correct program has source ability but few-label adaptation did not establish a gain"
    if "m_reuse_vs_baselines" in failures:
        return "reuse did not exceed ordinary frozen representation transfer"
    if "oracle_query_rmse" in failures:
        return "the generator oracle itself did not confirm that support labels constrain the new computation"
    return "unspecified"


# ---------------------------------------------------------------------------
# Phase C
# ---------------------------------------------------------------------------


def stage_phase_c(arm: str, device_name: str | None = None) -> None:
    device = _device(device_name)
    if arm not in ("full_reuse", "full_flat"):
        raise SystemExit(f"unknown arm {arm!r}")
    if not (C.ANALYSIS / "promotion_phase_b.json").is_file():
        raise SystemExit("Phase B promotion artifact missing; Phase C is gated on the real reuse signal")
    promotion = C.read_json(C.ANALYSIS / "promotion_phase_b.json")
    if not promotion.get("main_signal", {}).get("passed"):
        raise SystemExit("Phase B main reuse signal did not pass; Phase C must not run")
    selection = selection_of("phase_b")
    candidate = selection["k_reuse"]
    world = World()
    full = T.Table("official_train", world.train, np.asarray(world.data.labels["train"]),
                   world.data.atom_dims, world.data.bond_dims,
                   row_ids=np.asarray(world.data.row_ids["train"]))
    valid = T.Table("official_valid", world.data.graphs["valid"], np.asarray(world.data.labels["valid"]),
                    world.data.atom_dims, world.data.bond_dims,
                    row_ids=np.asarray(world.data.row_ids["valid"]))
    out_dir = C.RESULTS / "phase_c" / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = T.train_source(table_fit=full, table_dev=valid, candidate=candidate, device=device,
                             epochs=C.FULL_EPOCHS, out_dir=out_dir, flat=(arm == "full_flat"),
                             eval_train=True)
    summary["arm"] = arm
    summary["second_level"] = "flat" if arm == "full_flat" else "reuse"
    summary["candidate"] = candidate
    summary["valid_best_rmse_raw"] = summary["best"]["dev_rmse_raw"]
    C.write_json(out_dir / "trajectory.json", summary)
    append_run({"stage": f"phase_c_{arm}", "candidate": candidate, "best_valid": summary["best"],
                "gpu_hours": summary["gpu_hours"]})


def stage_phase_c_finalize() -> None:
    out = {}
    for arm in ("full_reuse", "full_flat"):
        path = C.RESULTS / "phase_c" / arm / "trajectory.json"
        if not path.is_file():
            raise SystemExit(f"Phase C arm missing: {path}")
        row = C.read_json(path)
        out[arm] = {"candidate": row["candidate"], "best_valid_rmse_raw": row["best"]["dev_rmse_raw"],
                    "best_epoch": row["best"]["epoch"],
                    "final_valid_rmse_raw": row["final"]["dev_rmse_raw"],
                    "last20_valid_rmse_raw": row["last20_dev_rmse_raw"],
                    "parameters": row["parameters"]["total"],
                    "gpu_hours": row["gpu_hours"],
                    "seconds": row["train_seconds"]}
    payload = {"schema": "rspl-phase-c-v1", "arms": out,
               "reuse_better_than_flat": bool(out["full_reuse"]["best_valid_rmse_raw"] <
                                              out["full_flat"]["best_valid_rmse_raw"]),
               "coordinates": C.PERFORMANCE_COORDINATES}
    _atomic_json(C.ANALYSIS / "metrics_phase_c.json", payload)
    append_run({"stage": "phase_c_finalize",
                "full_reuse_best": out["full_reuse"]["best_valid_rmse_raw"],
                "full_flat_best": out["full_flat"]["best_valid_rmse_raw"]})


# ---------------------------------------------------------------------------
# Phase B gating decision
# ---------------------------------------------------------------------------


def stage_real_promotion() -> None:
    metrics = C.read_json(C.ANALYSIS / "metrics_phase_b.json")
    selection = selection_of("phase_b")
    arm = metrics["arm"]
    conditions = {
        "gain_reuse": bool(arm["gain_reuse"] >= C.REAL_SIGNAL["gain_reuse_min"]),
        "zero_gain": bool(arm["M_ZERO"] - arm["M_REUSE"] >= C.REAL_SIGNAL["zero_gain_min"]),
        "per_family_reuse": all(metrics["family_means"][r]["reuse_minus_best_baseline"] <= 0.0 for r in ("E1", "E2")),
    }
    # real advanced calls happened and every source checkpoint stayed frozen
    frozen_ok = True
    for role in ("E1", "E2"):
        meta = C.read_json(_eval_dir("phase_b", role) / selection["k_reuse"] / "meta.json")
        for method in C.METHODS:
            for k in ("8", "32"):
                frozen_ok &= bool(meta["methods"][method][k]["frozen_unchanged"])
    conditions["frozen_source_and_real_calls"] = bool(frozen_ok)
    passed = all(conditions.values())
    label = None
    if not passed:
        label = "REAL_REUSE_NOT_ESTABLISHED"
    payload = {"schema": "rspl-promotion-v1", "phase": "phase_b",
               "main_signal": {"conditions": conditions, "passed": bool(passed)},
               "gain_reuse": arm["gain_reuse"], "gain_binding": arm["gain_binding"],
               "label_if_failed": label}
    _atomic_json(C.ANALYSIS / "promotion_phase_b.json", payload)
    append_run({"stage": "phase_b_promotion", "passed": bool(passed)})
    C.log(f"Phase B main signal: {'PASS' if passed else 'FAIL'}")


# ---------------------------------------------------------------------------
# program AST / intervention showcase
# ---------------------------------------------------------------------------


def stage_ast(phase: str = "phase_b", device_name: str | None = None) -> None:
    selection = selection_of(phase)
    candidate = selection["k_reuse"]
    device = _device(device_name)
    if phase == "phase_a":
        bundle, source_fit, _, sfams = load_synthetic()
        roles = synthetic_roles(sfams, bundle)
    else:
        world = World()
        source_fit = world.source_fit
        roles = world.roles
    model, _ = load_source(phase, candidate, source_fit, device)
    payload = {"schema": "rspl-ast-v1", "round": C.ROUND_ID, "candidate": candidate,
               "phase": phase, "ast": P.program_ast(candidate), "roles": {}}
    for role_name in ("E1", "E2"):
        role = roles[role_name]
        template, key = role["template"], role["key"]
        support_rows = np.asarray(role["support_rows"][:8], dtype=np.int64)
        adapter = A.StructuralAdapter()
        adapter.load_state_dict(torch.load(_eval_dir(phase, role_name) / candidate / "REUSE_k8_adapter.pt",
                                           map_location="cpu", weights_only=True))
        adapter.eval()
        # rebuild the view of the first support graph and collect three occurrences
        view = role["support"].view(candidate, template, support_rows, device, key=key)
        view.source_state(model)
        occ_examples = []
        for gi, g in enumerate(view.graphs):
            occs = view.occurrences[gi]
            for oi, occ in enumerate(occs[:3]):
                mapping = occ.mappings[0]
                nodes = [int(x) for x in mapping]
                atom_types = [int(g.atom_type()[v]) for v in nodes]
                bond_types = {}
                for a, b in C.TEMPLATES[template]:
                    e = int(g.edge_index[mapping[a], mapping[b]])
                    bond_types[f"{a}-{b}"] = {"atom_pair": [int(g.atom_type()[mapping[a]]),
                                                             int(g.atom_type()[mapping[b]])],
                                               "bond_type": int(g.bond_type()[int(g.edge_bond[e])])}
                calls = view.calls
                w_calls = []
                for r, (i, j, k) in enumerate(calls._w_triples()):
                    w_calls.append({"W_call": f"W({i},{j},{k})", "real_nodes": [nodes[i], nodes[j], nodes[k]],
                                    "anchor": nodes[j],
                                    "P_inputs": [[nodes[i], nodes[j]], [nodes[j], nodes[k]]]})
                b_calls = []
                for r, (i, j, k, ell) in enumerate(calls._b_quads()):
                    entry = {"B_call": f"B({i},{j},{k},{ell})" if ell >= 0 else f"B({i},{j},{k})",
                             "real_nodes": [nodes[i], nodes[j], nodes[k]] + ([nodes[ell]] if ell >= 0 else []),
                             "anchor": nodes[j], "calls_W": f"W({i},{j},{k})",
                             "extra_P": list(calls.base_edges[int(calls.b_extra[r])]) if r < len(calls.b_extra) else None}
                    b_calls.append(entry)
                occ_examples.append({
                    "graph_row_id": None if view.row_ids is None else int(view.row_ids[gi]),
                    "occurrence_nodes_sorted": [int(v) for v in occ.nodes],
                    "canonical_mapping": nodes,
                    "other_legal_mappings": [list(m) for m in occ.mappings[1:]],
                    "atom_types_at_positions": atom_types,
                    "template_bonds": bond_types,
                    "called_W": w_calls,
                    "called_B": b_calls,
                    "C_H_outputs_scattered_to_nodes": nodes,
                })
                if len(occ_examples) >= 3:
                    break
            if len(occ_examples) >= 3:
                break
        # intervention: remove / replace the advanced programs in the adapter input
        view_q = role["query"].view(candidate, template, role["query_rows"], device, key=key)
        state_q = view_q.source_state(model)
        slots = A.build_slots(view_q, state_q, "REUSE", model=model)
        with torch.no_grad():
            base = model.head(view_q.batch, state_q, A.adapter_delta(view_q, adapter, slots))
            removed_slots = slots.clone()
            removed_slots[:, 13:, :] = 0.0
            removed = model.head(view_q.batch, state_q, A.adapter_delta(view_q, adapter, removed_slots))
            fresh = M.FreshProgram(seed=C.SEED).to(device)
            replaced_slots = A.build_slots(view_q, state_q, "REUSE", w_module=fresh.w, b_module=fresh.b, model=model)
            replaced = model.head(view_q.batch, state_q, A.adapter_delta(view_q, adapter, replaced_slots))
        delta_remove = (removed - base).detach().cpu().numpy()
        delta_replace = (replaced - base).detach().cpu().numpy()
        zero_base = model(view_q.batch)
        payload["roles"][role_name] = {
            "key": list(key), "template": template,
            "occurrence_examples": occ_examples,
            "n_query_occurrences": int(view_q.n_occurrences()),
            "intervention": {
                "unit": "standardized prediction",
                "remove_advanced_slots_mean_abs_change": float(np.mean(np.abs(delta_remove))),
                "replace_W_B_with_fresh_mean_abs_change": float(np.mean(np.abs(delta_replace))),
                "adapted_vs_source_mean_abs_change": float(np.mean(np.abs((base - zero_base).detach().cpu().numpy()))),
                "note": "internal computational changes, not property contributions",
            },
        }
    _atomic_json(C.ANALYSIS / "program_asts.json", payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=[
        "prepare", "checks", "synthetic", "timing",
        "phase_a_source", "phase_a_discovery", "phase_a_select", "phase_a_eval",
        "phase_a_freeze", "phase_a_finalize", "phase_a_promotion",
        "phase_b_source", "phase_b_discovery", "phase_b_select", "phase_b_eval",
        "phase_b_freeze", "phase_b_finalize", "phase_b_promotion",
        "phase_c", "phase_c_finalize", "ast",
    ])
    parser.add_argument("--candidate", choices=list(C.CANDIDATES))
    parser.add_argument("--role", choices=["E1", "E2"])
    parser.add_argument("--arm", choices=["full_reuse", "full_flat"])
    parser.add_argument("--device")
    parser.add_argument("--phase", choices=["phase_a", "phase_b"], default="phase_b")
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    if args.stage == "prepare":
        stage_prepare()
    elif args.stage == "checks":
        stage_checks()
    elif args.stage == "synthetic":
        stage_synthetic()
    elif args.stage == "timing":
        stage_timing(args.device)
    elif args.stage.startswith("phase_a_"):
        sub = args.stage[len("phase_a_"):]
        if sub == "source":
            train_phase_source("phase_a", args.candidate, args.device)
        elif sub == "discovery":
            bundle, fit, dev, sfams = load_synthetic()
            roles = synthetic_roles(sfams, bundle)
            out_dir = _source_paths("phase_a", args.candidate)
            run_discovery("phase_a", args.candidate, args.device, roles, fit, out_dir)
        elif sub == "select":
            stage_select("phase_a")
        elif sub == "eval":
            stage_eval("phase_a", args.role, args.device)
        elif sub == "freeze":
            stage_freeze("phase_a")
        elif sub == "finalize":
            stage_finalize("phase_a")
        elif sub == "promotion":
            stage_promotion()
        else:
            raise SystemExit(f"unknown stage {args.stage}")
    elif args.stage.startswith("phase_b_"):
        sub = args.stage[len("phase_b_"):]
        if sub == "source":
            train_phase_source("phase_b", args.candidate, args.device)
        elif sub == "discovery":
            world = World()
            out_dir = _source_paths("phase_b", args.candidate)
            run_discovery("phase_b", args.candidate, args.device, world.roles, world.source_fit, out_dir)
        elif sub == "select":
            stage_select("phase_b")
        elif sub == "eval":
            stage_eval("phase_b", args.role, args.device)
        elif sub == "freeze":
            stage_freeze("phase_b")
        elif sub == "finalize":
            stage_finalize("phase_b")
        elif sub == "promotion":
            stage_real_promotion()
        else:
            raise SystemExit(f"unknown stage {args.stage}")
    elif args.stage == "phase_c":
        stage_phase_c(args.arm, args.device)
    elif args.stage == "phase_c_finalize":
        stage_phase_c_finalize()
    elif args.stage == "ast":
        stage_ast(args.phase, args.device)
    C.log(f"{args.stage} finished in {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

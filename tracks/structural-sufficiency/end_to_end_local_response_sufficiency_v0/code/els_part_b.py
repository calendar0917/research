"""Part B: end-to-end GX-EGO2 with a trainable Kx128 local projection.

All five arms share exactly the same initial encoder (historical seed-0
GX-EGO2 trunk) and the same initial reader (historical seed-0 CommonReader).
Only the local-input whitelist, the projection width K and the reader
Global-block mask differ:

    E128       inherited 60+13 input, K=128, FULL reader
    E4         inherited 60+13 input, K=4,   FULL reader
    E4-CLEAN   inherited 60+13 input, K=4,   SN-D reader
    RAW4       explicit raw whitelist, K=4,   SN-D reader
    RAW128     explicit raw whitelist, K=128, SN-D reader

The encoder is the original five-layer radius-2-ego GINE with root-only
BatchNorm, physical-atom-shared dropout and one root state per real atom.  The
projection is unbiased and initialised from rows ``[:K]`` of the previous
round's deterministic orthonormal 128x128 matrix.  K=4 is zero-padded to 128
before the CommonReader; K=128 is projected (not passed through).
"""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import els_common as C

_TORCH = torch


class ProjectedEgoArm(C.SE.GxEgo2Arm):
    """GX-EGO2 root states -> trainable Kx128 projection -> masked reader."""

    def __init__(self, trunk, reader, ego, k: int, input_mode: str) -> None:
        super().__init__(trunk, reader, ego)
        if int(k) not in (4, 128):
            raise ValueError(f"K={k} outside the frozen set {{4, 128}}")
        self.name = "GX-EGO2-e2e"
        self.k = int(k)
        self.input_mode = str(input_mode)
        self.bottleneck = C.GM.Bottleneck(self.k)
        node_mask = C.node_input_mask(self.input_mode)
        edge_mask = C.edge_input_mask(self.input_mode)
        self.register_buffer("node_input_mask", torch.as_tensor(node_mask, dtype=torch.bool))
        self.register_buffer("edge_input_mask", torch.as_tensor(edge_mask, dtype=torch.bool))

    # -- masked inherited input encoders ----------------------------------
    def encode_nodes(self, batch: Mapping[str, torch.Tensor], ego) -> torch.Tensor:
        trunk = self.encoder
        scalar = (batch["atom_scalar"] - trunk.scalar_mean) / trunk.scalar_scale
        x = torch.cat([batch["atom_feat"], scalar], dim=1)
        if x.shape[1] != C.NODE_INPUT_DIM:
            raise RuntimeError(f"node input width {x.shape[1]} != {C.NODE_INPUT_DIM}")
        x = torch.where(self.node_input_mask.view(1, -1), x, torch.zeros_like(x))
        return F.silu(trunk.node_proj(x.index_select(0, ego.node_atom)))

    def encode_edges(self, batch: Mapping[str, torch.Tensor], ego) -> torch.Tensor:
        bf = batch["bond_feat"]
        if bf.shape[1] != C.EDGE_INPUT_DIM:
            raise RuntimeError(f"bond input width {bf.shape[1]} != {C.EDGE_INPUT_DIM}")
        bf = torch.where(self.edge_input_mask.view(1, -1), bf, torch.zeros_like(bf))
        return self.encoder.edge_proj(bf.index_select(0, ego.edge_bond))

    # -- readout -----------------------------------------------------------
    def parts(self, batch: Mapping[str, torch.Tensor], *, ego_index=None) -> dict[str, Any]:
        h = self.encode(batch, ego_index=ego_index)
        z = self.bottleneck(h)
        if z.shape[1] != self.k:
            raise RuntimeError(f"{self.name}: local output width {z.shape[1]} != {self.k}")
        tilde = C.GM.pad_to_hidden(z)
        parts = self.reader.parts(tilde, batch["atom_batch"], int(batch["n_graphs"]), batch)
        parts["z"] = z
        parts["root_state"] = h
        parts["reader_input"] = tilde
        return parts

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        return self.parts(batch)["pred_std"]


# ---------------------------------------------------------------------------
# construction
# ---------------------------------------------------------------------------


def build_arm(arm: str, b, ego: C.SE.EgoIndex) -> ProjectedEgoArm:
    if arm not in C.PART_B_SPEC:
        raise KeyError(arm)
    spec = C.PART_B_SPEC[arm]
    # the historical seed-0 trunk construction (deterministic, no supervised
    # weights loaded)
    trunk = C.CRM.build_fixed_gx_trunk(b.spec, b.norm, C.PART_B_SEED)
    # the historical seed-0 CommonReader stream (one seed call, as in
    # ``crc_models.build_reader``), with the protocol's block mask
    C.GR.set_global_seeds(C.PART_B_SEED)
    reader = C.LM.MaskedCommonReader(b.norm, C.reader_mask(spec["reader"]))
    model = ProjectedEgoArm(trunk, reader, ego, int(spec["k"]), spec["input"])
    model.arm = arm
    return model


def build_ego_index(b) -> C.SE.EgoIndex:
    return C.SE.EgoIndex.from_bundle(b)


# ---------------------------------------------------------------------------
# bookkeeping
# ---------------------------------------------------------------------------


def encoder_state(model: ProjectedEgoArm) -> dict[str, torch.Tensor]:
    return {k[len("encoder."):]: v for k, v in model.state_dict().items()
            if k.startswith("encoder.")}


def reader_state(model: ProjectedEgoArm) -> dict[str, torch.Tensor]:
    return {k[len("reader."):]: v for k, v in model.state_dict().items()
            if k.startswith("reader.")}


def init_report(model: ProjectedEgoArm) -> dict[str, Any]:
    named = dict(model.named_parameters())
    state = model.state_dict()
    params = {k: v.detach().clone() for k, v in state.items() if k in named}
    enc = {k: v.detach().clone() for k, v in encoder_state(model).items() if k in named or True}
    reader = {k: v.detach().clone() for k, v in reader_state(model).items()}
    enc_named = {k: v.detach().clone() for k, v in encoder_state(model).items()
                 if f"encoder.{k}" in named}
    reader_named = {k: v.detach().clone() for k, v in reader_state(model).items()
                    if f"reader.{k}" in named}
    reader_without_mask = {k: v for k, v in reader.items() if k != "block_mask"}
    return {
        "parameter_state_sha256": C.sha256_state(params),
        "encoder_named_parameters_sha256": C.sha256_state(enc_named),
        "reader_named_parameters_sha256": C.sha256_state(reader_named),
        "encoder_state_tensors_sha256": C.sha256_state(enc),
        "reader_state_tensors_sha256": C.sha256_state(reader),
        "reader_state_without_mask_sha256": C.sha256_state(reader_without_mask),
        "bottleneck_sha256": C.sha256_state({"bottleneck.weight": state["bottleneck.weight"]}),
        "parameter_names": sorted(params),
        "n_parameter_tensors": len(params),
    }


def parameter_report(model: ProjectedEgoArm) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    encoder = int(sum(p.numel() for n, p in named if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in named if n.startswith("reader.")))
    bottleneck = int(sum(p.numel() for n, p in named if n.startswith("bottleneck.")))
    return {
        "n_parameters": total,
        "encoder_parameters": encoder,
        "reader_parameters": reader,
        "bottleneck_parameters": bottleneck,
        "n_parameter_tensors": len(named),
        "parameter_names": [n for n, _ in named],
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "k": int(model.k),
        "reader_kind": C.PART_B_SPEC[model.arm]["reader"],
    }


def input_report(model: ProjectedEgoArm) -> dict[str, Any]:
    node = model.node_input_mask.detach().cpu().numpy().astype(bool)
    edge = model.edge_input_mask.detach().cpu().numpy().astype(bool)
    reader = model.reader.block_mask.detach().cpu().numpy().astype(bool)
    return {
        "input_mode": model.input_mode,
        "node_input_width": int(node.size),
        "node_enabled_columns": int(node.sum()),
        "edge_input_width": int(edge.size),
        "edge_enabled_columns": int(edge.sum()),
        "enabled_input_dims_total": int(node.sum() + edge.sum()),
        "node_mask_sha256": C.sha256_array(node.astype(np.uint8)),
        "edge_mask_sha256": C.sha256_array(edge.astype(np.uint8)),
        "reader_enabled_blocks": [name for name in C.BLOCKS if reader[slice(*C.BLOCKS[name])].all()],
        "reader_disabled_blocks": [name for name in C.BLOCKS if not reader[slice(*C.BLOCKS[name])].all()],
        "reader_mask_sha256": C.sha256_array(reader.astype(np.uint8)),
    }


def mask_report(model: ProjectedEgoArm) -> dict[str, Any]:
    node = model.node_input_mask.detach().cpu().numpy().astype(bool)
    edge = model.edge_input_mask.detach().cpu().numpy().astype(bool)
    reader = model.reader.block_mask.detach().cpu().numpy().astype(bool)
    return {
        "node_mask_sha256": C.sha256_array(node.astype(np.uint8)),
        "edge_mask_sha256": C.sha256_array(edge.astype(np.uint8)),
        "reader_mask_sha256": C.sha256_array(reader.astype(np.uint8)),
    }


def load_checkpoint(model: ProjectedEgoArm, path) -> dict[str, Any]:
    ckpt = _TORCH.load(str(path), map_location="cpu", weights_only=False)
    state = ckpt["model_state"]
    model.load_state_dict({k: v.clone() for k, v in state.items()}, strict=True)
    return {"epoch": int(ckpt.get("epoch", -1)), "arm": ckpt.get("arm"),
            "valid_rmse_raw": ckpt.get("valid_rmse_raw")}


# ---------------------------------------------------------------------------
# evaluation helpers
# ---------------------------------------------------------------------------


def predict(model: ProjectedEgoArm, b, split: str, device, *, batch_size: int | None = None,
            rows: Sequence[int] | None = None) -> dict[str, Any]:
    C.SD.assert_split(split)
    order = (C.SD.eval_order(b, split)[0] if rows is None
             else np.asarray(rows, dtype=np.int64))
    size = int(batch_size if batch_size is not None else C.PART_B_EVAL_BATCH_SIZE)
    was_training = model.training
    model.eval()
    preds: list[np.ndarray] = []
    with _TORCH.no_grad():
        for start in range(0, int(order.size), size):
            chunk = np.asarray(order[start:start + size], dtype=np.int64)
            batch = C.ST._to_device(C.SD.collate(b, split, chunk), device)
            preds.append(model(batch).detach().cpu().numpy().astype(np.float64).reshape(-1))
    if was_training:
        model.train()
    pred_std = np.concatenate(preds) if preds else np.zeros(0, dtype=np.float64)
    y_raw = b.targets_raw[split][order]
    pred_raw = pred_std * float(b.scaler["std"]) + float(b.scaler["mean"])
    return {
        "split": split, "rows": order, "row_ids": b.row_ids[split][order],
        "y_raw": np.asarray(y_raw, dtype=np.float64), "pred_std": pred_std,
        "pred_raw": pred_raw, "rmse_raw": C.rmse(pred_raw, y_raw),
        "n_rows": int(order.size),
    }


_PRED_KEYS = ("row_id", "y_raw", "pred_raw", "pred_std")


def _pred_payload(out: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {
        "row_id": np.asarray(out["row_ids"], dtype=np.int64),
        "y_raw": np.asarray(out["y_raw"], dtype=np.float64),
        "pred_raw": np.asarray(out["pred_raw"], dtype=np.float64),
        "pred_std": np.asarray(out["pred_std"], dtype=np.float64),
    }


def _write_curve_csv(path, curves) -> None:
    keys = ["epoch", "global_step", "lr", "train_rmse_raw", "valid_rmse_raw",
            "train_mae_raw", "valid_mae_raw", "train_seconds", "eval_seconds",
            "epoch_seconds", "grad_norm_max", "finite"]
    lines = [",".join(keys)]
    for row in curves:
        lines.append(",".join(str(row.get(key, "")) for key in keys))
    C.atomic_write_text(path, "\n".join(lines) + "\n")


def _save_checkpoint(path, model, payload: Mapping[str, Any]) -> None:
    _TORCH.save({"schema": C.SCHEMA_CHECKPOINT, "model_state": model.state_dict(), **payload}, path)


# ---------------------------------------------------------------------------
# training -- inherited Rf recipe
# ---------------------------------------------------------------------------


def train_arm(*, arm: str, b, ego, device, out_dir, epochs: int = C.PART_B_EPOCHS,
              stop_after_epochs: int | None = None, save: bool = True,
              log_every: int = 20) -> dict[str, Any]:
    t = _TORCH
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_arm(arm, b, ego)
    init = init_report(model)
    params = parameter_report(model)
    inputs = input_report(model)
    model = model.to(device)
    n_train = int(b.caches["train"]["n_molecules"])
    if n_train != C.EXPECTED_SPLIT_SIZES["train"]:
        raise RuntimeError(f"Train rows {n_train} != {C.EXPECTED_SPLIT_SIZES['train']}")
    spe = int(C.GR.steps_per_epoch(n_train))
    total_steps = int(epochs) * spe
    plan = C.ST.plan_report(n_train, C.PART_B_EPOCHS)
    optimizer = t.optim.AdamW(model.parameters(), lr=C.PART_B_PEAK_LR,
                              betas=tuple(C.PART_B_ADAM_BETAS), eps=C.PART_B_ADAM_EPS,
                              weight_decay=C.PART_B_WEIGHT_DECAY)
    C.GR.set_global_seeds(C.PART_B_SEED)
    rng = np.random.default_rng(C.PART_B_SEED)
    train_rows = np.arange(n_train, dtype=np.int64)
    y_std = b.y_std["train"]
    model.train()
    state: dict[str, Any] = {
        "global_step": 0, "curves": [], "batch_order_hashes": [],
        "best": {"valid_rmse_raw": float("inf"), "epoch": None},
        "train_seconds": 0.0, "eval_seconds": 0.0, "started_at": C.utcnow(),
    }
    stop = int(stop_after_epochs) if stop_after_epochs is not None else int(epochs)
    t0 = time.perf_counter()
    for epoch in range(1, int(epochs) + 1):
        if epoch > stop:
            break
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(train_rows)
        state["batch_order_hashes"].append(C.sha256_array(order))
        t_train = time.perf_counter()
        grad_max = 0.0
        finite = True
        for start in range(0, order.size, C.PART_B_BATCH_SIZE):
            chunk = order[start:start + C.PART_B_BATCH_SIZE]
            batch = C.ST._to_device(C.SD.collate(b, "train", chunk), device)
            C.ST._attach_target(batch, chunk, y_std, device)
            lr = float(C.GR.lr_at("Rf", state["global_step"], n_train, C.PART_B_EPOCHS))
            optimizer.param_groups[0]["lr"] = lr
            state["global_step"] += 1
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch)
            loss = t.nn.functional.mse_loss(pred, batch["y"].view(-1))
            loss.backward()
            gn = float(t.nn.utils.clip_grad_norm_(model.parameters(), C.PART_B_GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not t.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        state["train_seconds"] += time.perf_counter() - t_train
        metrics: dict[str, Any] = {"epoch": epoch, "global_step": state["global_step"]}
        t_eval = time.perf_counter()
        preds_epoch: dict[str, Any] = {}
        for split in C.SPLITS:
            out = C.ST.evaluate(model, b, split, device)
            metrics[f"{split}_rmse_raw"] = out["rmse_raw"]
            metrics[f"{split}_mae_raw"] = out["mae_raw"]
            preds_epoch[split] = out
        state["eval_seconds"] += time.perf_counter() - t_eval
        metrics["lr"] = float(optimizer.param_groups[0]["lr"])
        metrics["grad_norm_max"] = float(grad_max)
        metrics["finite"] = bool(finite and np.isfinite(
            [metrics["train_rmse_raw"], metrics["valid_rmse_raw"],
             metrics["train_mae_raw"], metrics["valid_mae_raw"]]).all())
        metrics["epoch_seconds"] = time.perf_counter() - t_epoch
        metrics["cumulative_seconds"] = time.perf_counter() - t0
        state["curves"].append(metrics)
        if not metrics["finite"]:
            raise RuntimeError(f"{arm}: non-finite value at epoch {epoch}")
        if metrics["valid_rmse_raw"] < state["best"]["valid_rmse_raw"]:
            state["best"] = {"valid_rmse_raw": metrics["valid_rmse_raw"], "epoch": epoch}
            if save:
                _save_checkpoint(out_dir / "checkpoint_best_val.pt", model,
                                 {"arm": arm, "seed": C.PART_B_SEED, "epoch": epoch,
                                  "valid_rmse_raw": metrics["valid_rmse_raw"],
                                  "k": int(model.k), "input": model.input_mode,
                                  "reader": C.PART_B_SPEC[arm]["reader"]})
                C.atomic_write_npz(out_dir / "best_predictions.npz",
                                   {f"{s}_{k}": v for s, o in preds_epoch.items()
                                    for k, v in _pred_payload(o).items()})
        if save:
            C.atomic_write_npz(out_dir / "final_predictions.npz",
                               {f"{s}_{k}": v for s, o in preds_epoch.items()
                                for k, v in _pred_payload(o).items()})
            if epoch % 5 == 0 or epoch == stop:
                _save_checkpoint(out_dir / "checkpoint_final.pt", model,
                                 {"arm": arm, "seed": C.PART_B_SEED, "epoch": epoch,
                                  "k": int(model.k), "input": model.input_mode,
                                  "reader": C.PART_B_SPEC[arm]["reader"]})
                _write_curve_csv(out_dir / "curve.csv", state["curves"])
        if log_every and epoch % log_every == 0:
            C.log(f"{arm}: epoch {epoch} train {metrics['train_rmse_raw']:.6f} "
                  f"valid {metrics['valid_rmse_raw']:.6f} lr {metrics['lr']:.3e} "
                  f"{metrics['epoch_seconds']:.2f}s")
    elapsed = time.perf_counter() - t0
    curves = state["curves"]
    best_epoch = int(state["best"]["epoch"])
    best_row = curves[best_epoch - 1]
    last = curves[-1]
    last20 = {f"{split}_rmse_raw": float(np.mean([row[f"{split}_rmse_raw"] for row in curves[-20:]]))
              for split in C.SPLITS}
    summary = {
        "arm": arm,
        "k": int(params["k"]),
        "input": C.PART_B_SPEC[arm]["input"],
        "reader": C.PART_B_SPEC[arm]["reader"],
        "seed": C.PART_B_SEED,
        "dataset": b.dataset,
        "epochs_requested": int(epochs),
        "epochs_run": len(curves),
        "stopped_early": bool(len(curves) < int(epochs)),
        "plan": plan,
        "parameters": params,
        "inputs": inputs,
        "init": init,
        "mask": mask_report(model),
        "curves": curves,
        "batch_order_sha256": C.sha256_json(state["batch_order_hashes"]),
        "best": {"epoch": best_epoch, "valid_rmse_raw": float(best_row["valid_rmse_raw"]),
                 "valid_mae_raw": float(best_row["valid_mae_raw"]),
                 "train_rmse_raw": float(best_row["train_rmse_raw"])},
        "final": {"epoch": int(last["epoch"]), "valid_rmse_raw": float(last["valid_rmse_raw"]),
                  "train_rmse_raw": float(last["train_rmse_raw"]),
                  "valid_mae_raw": float(last["valid_mae_raw"]),
                  "train_mae_raw": float(last["train_mae_raw"])},
        "last20": last20,
        "train_seconds": float(state["train_seconds"]),
        "eval_seconds": float(state["eval_seconds"]),
        "seconds_total": elapsed,
        "gpu_hours": elapsed / 3600.0,
        "device": str(device),
        "environment": C.environment(),
        "git": C.git_state(),
        "started_at": state["started_at"],
        "finished_at": C.utcnow(),
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    }
    C.write_json(out_dir / "trajectory.json", summary)
    C.write_json(out_dir / "run.json", {
        "schema": C.SCHEMA_RUN, "arm": arm, "k": int(params["k"]),
        "input": summary["input"], "reader": summary["reader"],
        "seed": C.PART_B_SEED, "status": "completed", "epochs_run": len(curves),
        "best": summary["best"], "final": summary["final"], "last20": last20,
        "parameters": params, "inputs": inputs, "init": init, "mask": summary["mask"],
        "batch_order_sha256": summary["batch_order_sha256"],
        "seconds_total": elapsed, "gpu_hours": summary["gpu_hours"],
        "git": summary["git"], "environment": summary["environment"],
        "test_accessed": False,
        "isolated_cache_sha256": b.extra["isolated_cache_sha256"],
    })
    _write_curve_csv(out_dir / "curve.csv", curves)
    return summary


# ---------------------------------------------------------------------------
# timing / orchestration
# ---------------------------------------------------------------------------


def timing_precheck(b, ego, device, epochs: int = 2) -> dict[str, Any]:
    out_dir = C.ANALYSIS / "timing_part_b"
    summary = train_arm(arm="E128", b=b, ego=ego, device=device, out_dir=out_dir,
                        epochs=epochs, save=False, log_every=1)
    per_epoch = summary["seconds_total"] / max(summary["epochs_run"], 1)
    predicted = per_epoch * len(C.PART_B_ARMS) * C.PART_B_EPOCHS
    report = {
        "arm": "E128",
        "epochs": int(epochs),
        "per_epoch_seconds": per_epoch,
        "arms": len(C.PART_B_ARMS),
        "epochs_per_arm": C.PART_B_EPOCHS,
        "extrapolated_training_seconds": predicted,
        "extrapolated_training_gpu_hours": predicted / 3600.0,
        "extrapolated_parallel_wall_clock_minutes": (
            predicted / 2.0 / 60.0 + 2.0),
        "budget": {
            "part_b_target_gpu_hours": C.BUDGET["part_b_target_gpu_hours"],
            "total_hard_gpu_hours": C.BUDGET["total_hard_gpu_hours"],
            "wall_clock_hard_minutes": C.BUDGET["wall_clock_hard_minutes"],
        },
        "created_at": C.utcnow(),
    }
    report["verdict"] = ("PASS" if report["extrapolated_training_gpu_hours"]
                         <= C.BUDGET["total_hard_gpu_hours"] else "COMPUTE_BLOCKED")
    C.write_json(C.ANALYSIS / "timing_part_b.json", report)
    C.log(f"part-b timing: {report['extrapolated_training_gpu_hours']:.4f} A100-h, "
          f"~{report['extrapolated_parallel_wall_clock_minutes']:.1f} min on 2 GPUs "
          f"-> {report['verdict']}")
    return report


def _arm_done(arm: str) -> bool:
    path = C.RESULTS / arm / "run.json"
    if not path.is_file():
        return False
    try:
        run = C.read_json(path)
        return (run.get("status") == "completed"
                and int(run.get("epochs_run", -1)) == C.PART_B_EPOCHS)
    except Exception:
        return False


def train_arms(b, ego, device, arms: Sequence[str] | None = None) -> dict[str, Any]:
    checks = C.read_json(C.ANALYSIS / "checks_pretrain.json")
    if not checks.get("passes"):
        raise RuntimeError("Part B pre-training checks did not pass: refusing to train")
    timing = C.read_json(C.ANALYSIS / "timing_part_b.json")
    if timing.get("verdict") != "PASS":
        raise RuntimeError(f"Part B timing verdict {timing.get('verdict')}: refusing to train")
    order = list(arms) if arms else list(C.PART_B_ARMS)
    for arm in order:
        if arm not in C.PART_B_ARMS:
            raise SystemExit(f"unknown Part B arm {arm}")
    progress_path = C.ANALYSIS / "progress_part_b.json"
    progress = C.read_json(progress_path) if progress_path.is_file() else {"runs": {}}
    t0 = time.perf_counter()
    for arm in order:
        if _arm_done(arm):
            C.log(f"{arm}: already completed, skipping")
            progress["runs"][arm] = {"status": "completed", "skipped": True}
            continue
        C.log(f"{arm}: training {C.PART_B_EPOCHS} epochs "
              f"(input={C.PART_B_SPEC[arm]['input']}, K={C.PART_B_SPEC[arm]['k']}, "
              f"reader={C.PART_B_SPEC[arm]['reader']})")
        summary = train_arm(arm=arm, b=b, ego=ego, device=device, out_dir=C.RESULTS / arm)
        progress["runs"][arm] = {
            "status": "completed", "gpu_hours": summary["gpu_hours"],
            "best": summary["best"], "final": summary["final"], "last20": summary["last20"],
            "input": summary["input"], "k": summary["k"], "reader": summary["reader"],
        }
        progress["updated_at"] = C.utcnow()
        C.write_json(progress_path, progress)
        C.log(f"{arm}: done best {summary['best']['valid_rmse_raw']:.6f} "
              f"final {summary['final']['valid_rmse_raw']:.6f} "
              f"last20 {summary['last20']['valid_rmse_raw']:.6f}")
    progress["total_seconds"] = time.perf_counter() - t0
    progress["updated_at"] = C.utcnow()
    C.write_json(progress_path, progress)
    return progress


def replay_checkpoints(b, ego, device) -> dict[str, Any]:
    out: dict[str, Any] = {"arms": {}}
    ok = True
    for arm in C.PART_B_ARMS:
        if not _arm_done(arm):
            out["arms"][arm] = {"status": "missing"}
            ok = False
            continue
        run = C.read_json(C.RESULTS / arm / "run.json")
        with np.load(C.RESULTS / arm / "final_predictions.npz", allow_pickle=False) as handle:
            stored = {key: np.asarray(handle[key]) for key in handle.files}
        model = build_arm(arm, b, ego).to(device)
        load = load_checkpoint(model, C.RESULTS / arm / "checkpoint_final.pt")
        model.eval()
        entry: dict[str, Any] = {"load": load, "splits": {}}
        for split in C.SPLITS:
            pred = predict(model, b, split, device)
            entry["splits"][split] = {
                "rmse_raw": pred["rmse_raw"],
                "delta_vs_run_final": abs(pred["rmse_raw"] - float(
                    run["final"]["valid_rmse_raw"] if split == "valid"
                    else run["final"]["train_rmse_raw"])),
                "max_abs_pred_raw_diff_vs_stored": float(np.max(np.abs(
                    pred["pred_raw"] - stored[f"{split}_pred_raw"]))),
                "row_id_identical": bool(np.array_equal(
                    pred["row_ids"], stored[f"{split}_row_id"].astype(np.int64))),
            }
        entry["passes"] = bool(
            entry["splits"]["valid"]["row_id_identical"]
            and entry["splits"]["valid"]["max_abs_pred_raw_diff_vs_stored"] <= 1e-4
            and entry["splits"]["valid"]["delta_vs_run_final"] <= 1e-5)
        ok = ok and entry["passes"]
        out["arms"][arm] = entry
    out["passes"] = bool(ok)
    return out

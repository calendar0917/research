"""Prefix / branch trainer for ``structural_function_differentiation_v0``.

The supervised loop is the R0 recipe from ``zinc_performance_search_v1`` B-R0
(``ad_train.train`` recipe B) with one structural difference: the run is split
at epoch 60.  The prefix saves the complete model, AdamW state, the explicit
600-epoch batch plan, RNG states and the per-step LR position.  Every later
unit resumes from that prefix without resetting any original optimizer state.

Only the batch plan is used for shuffling; it is generated once from the same
generator seed (``seed + 101``) and the same ``torch.randperm`` sequence as the
historical trainer, so epoch e uses exactly the same molecular order.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import sfd_common as C
import sfd_data as D
import sfd_model as M
import ad_common as AC
import ad_data as AD
import ad_train as T
import dcc_models as DM

TOTAL_UPDATES = C.STEPS_PER_EPOCH * C.RECIPE["epochs"]


# ---------------------------------------------------------------------------
# batch plan
# ---------------------------------------------------------------------------


def build_batch_plan(n: int = C.N_TRAIN, epochs: int = C.RECIPE["epochs"],
                     seed: int = C.BATCH_PLAN_SEED) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(int(seed))
    init_state = gen.get_state().clone()
    plan = np.empty((int(epochs), int(n)), dtype=np.int16)
    hashes: list[str] = []
    for e in range(int(epochs)):
        perm = torch.randperm(int(n), generator=gen)
        plan[e] = perm.numpy().astype(np.int16)
        hashes.append(C.sha256_bytes(plan[e].tobytes()))
    final_state = gen.get_state().clone()
    return {
        "plan": plan,
        "seed": int(seed),
        "n": int(n),
        "epochs": int(epochs),
        "init_state": init_state,
        "final_state": final_state,
        "epoch_sha256": hashes,
        "plan_sha256": C.sha256_bytes(plan.tobytes()),
    }


def verify_batch_plan(plan_info: Mapping[str, Any]) -> dict[str, Any]:
    rebuilt = build_batch_plan(int(plan_info["n"]), int(plan_info["epochs"]),
                               int(plan_info["seed"]))
    return {
        "plan_sha256_matches": rebuilt["plan_sha256"] == plan_info["plan_sha256"],
        "epoch_hashes_match": rebuilt["epoch_sha256"] == list(plan_info["epoch_sha256"]),
    }


# ---------------------------------------------------------------------------
# collate
# ---------------------------------------------------------------------------


def make_collate(t_per_bond: np.ndarray | None):
    def collate(cache, rows, candidate, *, valid: bool = False, walk_cols=None):
        batch = T.collate(cache, rows, "P3N", valid=valid, walk_cols=walk_cols)
        if t_per_bond is not None:
            bond_idx, _, _, _ = T._ranges(np.asarray(cache["bond_ptr"]), np.asarray(rows))
            batch["t_bond"] = torch.from_numpy(np.asarray(t_per_bond)[bond_idx].astype(np.float32))
        return batch

    return collate


# ---------------------------------------------------------------------------
# optimiser state inheritance
# ---------------------------------------------------------------------------


def build_optimizer(model: torch.nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(
        model.parameters(),
        lr=float(C.RECIPE["lr"]),
        weight_decay=float(C.RECIPE["weight_decay"]),
    )


def transplant_optimizer(optimizer: torch.optim.Optimizer, saved: Mapping[str, Any],
                         prefix_param_names: Sequence[str],
                         model: torch.nn.Module) -> dict[str, Any]:
    """Copy the prefix AdamW state onto the shared parameters by name."""
    current = {n: i for i, (n, _) in enumerate(model.named_parameters())}
    flat_names = list(prefix_param_names)
    state = {}
    for old_idx, st in saved["state"].items():
        name = flat_names[int(old_idx)]
        if name not in current:
            raise RuntimeError(f"prefix parameter {name!r} missing in resumed model")
        state[current[name]] = {k: v.clone() if torch.is_tensor(v) else v
                                for k, v in st.items()}
    if len(saved["param_groups"]) != 1 or len(optimizer.param_groups) != 1:
        raise RuntimeError("optimizer transplant expects one parameter group")
    groups = []
    for group in saved["param_groups"]:
        ng = {k: v for k, v in group.items() if k != "params"}
        # load_state_dict zips saved ids with the current group's params by
        # position; the fresh optimizer was built from model.parameters().
        ng["params"] = list(range(len(current)))
        groups.append(ng)
    optimizer.load_state_dict({"state": state, "param_groups": groups})
    return {
        "prefix_parameters": int(len(flat_names)),
        "resumed_parameters": int(len(current)),
        "inherited_state_entries": int(len(state)),
        "inherited_all_shared": bool(len(state) == len(flat_names)),
    }


def optimizer_state_equal(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    sa, sb = a["state"], b["state"]
    keys_a, keys_b = sorted(sa), sorted(sb)
    if keys_a != keys_b:
        return {"equal": False, "reason": "state keys differ", "n_a": len(keys_a), "n_b": len(keys_b)}
    worst = 0.0
    for k in keys_a:
        for f in sa[k]:
            if torch.is_tensor(sa[k][f]):
                worst = max(worst, float((sa[k][f].float() - sb[k][f].float()).abs().max().item()))
    return {"equal": bool(worst == 0.0), "max_abs_diff": float(worst)}


# ---------------------------------------------------------------------------
# training loop primitives
# ---------------------------------------------------------------------------


def _rows_ranges(ptr: np.ndarray, rows: np.ndarray):
    return T._ranges(np.asarray(ptr), np.asarray(rows))


def _rng_state() -> dict[str, Any]:
    state = {"torch_cpu": torch.get_rng_state().clone()}
    if torch.cuda.is_available():
        state["cuda"] = [s.clone() for s in torch.cuda.get_rng_state_all()]
    return state


def _restore_rng(state: Mapping[str, Any]) -> None:
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def _load_data() -> dict[str, Any]:
    train = AD.load_cache("train")
    valid = AD.load_cache("valid")
    norm = AD.load_norm()
    if int(train["n_molecules"]) != C.N_TRAIN or int(valid["n_molecules"]) != C.N_VALID:
        raise RuntimeError("unexpected cache split sizes")
    y_train = np.asarray(train["labels"], dtype=np.float64)
    y_valid = np.asarray(valid["labels"], dtype=np.float64)
    if C.sha256_array(y_train) != C.HISTORY["train_label_sha256"]:
        raise RuntimeError("train label identity mismatch")
    if C.sha256_array(y_valid) != C.HISTORY["valid_label_sha256"]:
        raise RuntimeError("valid label identity mismatch")
    return {
        "train": train, "valid": valid, "norm": norm,
        "y_train": y_train, "y_valid": y_valid,
        "rows_train": np.arange(len(y_train), dtype=np.int64),
        "rows_valid": np.arange(len(y_valid), dtype=np.int64),
    }


def _checkpoint_payload(model, optimizer, *, epoch, global_step, curve, best,
                        plan_info, param_names, extra) -> dict[str, Any]:
    return {
        "schema": C.SCHEMA_PREFIX,
        "state_dict": AC.cpu_state(model),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "param_names": list(param_names),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "last_lr": float(C.cosine_with_warmup_lr(
            global_step, TOTAL_UPDATES, int(C.RECIPE["warmup_steps"]),
            float(C.RECIPE["lr"]), float(C.RECIPE["min_lr"]))),
        "curve": [dict(e) for e in curve],
        "best": dict(best),
        "batch_plan": {
            "seed": int(plan_info["seed"]),
            "n": int(plan_info["n"]),
            "epochs": int(plan_info["epochs"]),
            "plan_sha256": plan_info["plan_sha256"],
            "epoch_sha256": list(plan_info["epoch_sha256"]),
            "init_state": plan_info["init_state"],
            "final_state": plan_info["final_state"],
        },
        "rng": _rng_state(),
        "recipe": dict(C.RECIPE),
        "total_updates": int(TOTAL_UPDATES),
        **extra,
    }


def _evaluate(model, valid_cache, rows_valid, collate_fn, device, batch_size=256):
    return T.evaluate(model, valid_cache, rows_valid, candidate="P3N", device=device,
                      batch_size=int(batch_size), collate_fn=collate_fn)


# ---------------------------------------------------------------------------
# prefix
# ---------------------------------------------------------------------------


def train_prefix(device, *, out_dir: Path | None = None, force: bool = False,
                 epochs: int = C.PREFIX_EPOCH, verbose: bool = True) -> dict[str, Any]:
    """Train the native DCC-L common prefix from scratch (60 epochs by default)."""
    data = _load_data()
    out = C.RUNS / "prefix_ep60" if out_dir is None else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "prefix.pt").exists() and not force:
        C.log(f"[prefix] already complete at {out}; use --force to rerun")
        return C.read_json(out / "prefix.json")

    plan_info = build_batch_plan()
    model, info = DM.build_model("DCC_L", data["norm"], C.SEED, device, organized_local=True)
    if int(info["parameters"]) != C.HISTORY["parameters"]:
        raise RuntimeError(f"parameter count {info['parameters']} != 494193")
    if info["initial_state_sha256"] != C.HISTORY["initial_state_sha256"]:
        raise RuntimeError("initial state identity mismatch")
    collate_fn = make_collate(None)
    optimizer = build_optimizer(model)
    audit = {
        "parameters": AC.parameter_count(model),
        "optimizer_parameters": AC.optimizer_parameter_count(optimizer),
        "parameters_in_optimizer": AC.parameter_count(model) == AC.optimizer_parameter_count(optimizer),
    }
    if not audit["parameters_in_optimizer"]:
        raise RuntimeError("optimizer does not cover all parameters")

    rows_train = data["rows_train"]
    y_train = data["y_train"]
    batch_size = int(C.RECIPE["batch_size"])
    warmup = int(C.RECIPE["warmup_steps"])
    curve: list[dict] = []
    best = {"valid_mae": float("inf"), "epoch": -1}
    global_step = 0
    started = time.perf_counter()
    last_lr = float(C.RECIPE["lr"])
    n_epochs = int(epochs)
    per_step_seconds: list[float] = []

    for epoch in range(1, n_epochs + 1):
        model.train()
        order = plan_info["plan"][epoch - 1].astype(np.int64)
        total_err, n_mol = 0.0, 0
        n_steps = 0
        t_ep = time.perf_counter()
        for start in range(0, len(order), batch_size):
            rows = rows_train[order[start:start + batch_size]]
            batch = T._to_device(collate_fn(data["train"], rows, "P3N", valid=False), device)
            target = torch.as_tensor(y_train[rows], dtype=torch.float32, device=device)
            t0 = time.perf_counter()
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(C.RECIPE["grad_clip"]))
            if not math.isfinite(float(gn)):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            global_step += 1
            last_lr = C.cosine_with_warmup_lr(
                global_step, TOTAL_UPDATES, warmup, float(C.RECIPE["lr"]), float(C.RECIPE["min_lr"])
            )
            for group in optimizer.param_groups:
                group["lr"] = last_lr
            optimizer.step()
            per_step_seconds.append(time.perf_counter() - t0)
            n_steps += 1
            total_err += float((pred.detach().view(-1) - target).abs().sum())
            n_mol += len(rows)
        online = total_err / max(n_mol, 1)
        pred_valid, valid_mae = _evaluate(model, data["valid"], data["rows_valid"],
                                          collate_fn, device)
        sec = time.perf_counter() - t_ep
        entry = {
            "epoch": int(epoch),
            "online_train_mae": float(online),
            "valid_mae": float(valid_mae),
            "lr": float(last_lr),
            "seconds": float(sec),
            "steps": int(n_steps),
            "epoch_order_sha256": plan_info["epoch_sha256"][epoch - 1],
        }
        curve.append(entry)
        if valid_mae < best["valid_mae"]:
            best = {"valid_mae": float(valid_mae), "epoch": int(epoch)}
        if verbose:
            C.log(f"[prefix] ep={epoch:03d} valid={valid_mae:.6f} online={online:.6f} "
                  f"lr={last_lr:.3e} best={best['valid_mae']:.6f}@{best['epoch']} {sec:.2f}s")

    model.eval()
    pred_valid, valid_mae = _evaluate(model, data["valid"], data["rows_valid"], collate_fn, device)
    pred_dir = out / "predictions"
    pred_dir.mkdir(exist_ok=True)
    np.savez(pred_dir / "valid_prefix.npz", row=data["rows_valid"], pred=pred_valid)
    wall = time.perf_counter() - started
    payload = _checkpoint_payload(
        model, optimizer, epoch=int(curve[-1]["epoch"] if curve else 0),
        global_step=global_step, curve=curve, best=best, plan_info=plan_info,
        param_names=[n for n, _ in model.named_parameters()],
        extra={
            "kind": "prefix",
            "model_info": info,
            "data_identity": _data_identity(data),
            "valid_prefix_mae": float(valid_mae),
            "valid_prefix_predictions_sha256": C.sha256_bytes(
                np.ascontiguousarray(pred_valid, dtype=np.float32).tobytes()),
        },
    )
    C.atomic_save(payload, out / "prefix.pt")
    meta = {
        "schema": C.SCHEMA_PREFIX,
        "kind": "prefix",
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "git": C.git_state(),
        "environment": C.environment(),
        "unit": "prefix_ep60",
        "model_info": info,
        "recipe": {**dict(C.RECIPE),
                   "clip_scope": "all model parameters (native DCC-L has no D)"},
        "parameter_audit": audit,
        "epochs": int(payload["epoch"]),
        "global_step": int(global_step),
        "total_updates": int(TOTAL_UPDATES),
        "last_lr": float(last_lr),
        "batch_plan": {k: v for k, v in payload["batch_plan"].items()
                       if k not in ("init_state", "final_state")},
        "curve": curve,
        "best_prefix": best,
        "valid_prefix_mae": float(valid_mae),
        "wall_seconds": float(wall),
        "gpu_hours_run_level": float(wall) / 3600.0 if not str(device).startswith("cpu") else None,
        "mean_step_seconds": float(np.mean(per_step_seconds)) if per_step_seconds else None,
        "data_identity": _data_identity(data),
        "test_access": C.check_no_test_access("prefix trainer reads only ad_train.pt/ad_valid.pt"),
        "sha256": {
            "prefix_pt": C.sha256_file(out / "prefix.pt"),
            "valid_prefix_npz": C.sha256_file(pred_dir / "valid_prefix.npz"),
        },
    }
    C.write_json(out / "prefix.json", meta)
    C.write_json(out / "curve.json", {"curve": curve})
    C.log(f"[prefix] done ep={payload['epoch']} valid={valid_mae:.6f} wall={wall:.1f}s")
    return meta


# ---------------------------------------------------------------------------
# branch / resume
# ---------------------------------------------------------------------------


def load_frozen_ruleset(path: Path) -> dict[str, Any]:
    doc = C.read_json(path)
    ref = C.sha256_json({k: v for k, v in doc.items() if k != "sha256"})
    if ref != doc.get("sha256"):
        raise RuntimeError(f"frozen ruleset hash mismatch: {path}")
    lib = doc["library"]
    lib_ref = C.sha256_json({k: v for k, v in lib.items() if k != "sha256"})
    if lib_ref != lib.get("sha256"):
        raise RuntimeError("embedded library hash mismatch")
    return doc


def load_prefix(path: Path) -> dict[str, Any]:
    if not Path(path).exists():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    rebuilt = build_batch_plan(int(payload["batch_plan"]["n"]),
                               int(payload["batch_plan"]["epochs"]),
                               int(payload["batch_plan"]["seed"]))
    if rebuilt["plan_sha256"] != payload["batch_plan"]["plan_sha256"]:
        raise RuntimeError("batch plan hash mismatch")
    return payload


def train_unit(unit: str, device, *, prefix_path: Path | None = None,
               rules_path: Path | None = None, out_dir: Path | None = None,
               force: bool = False, epochs: int = C.RECIPE["epochs"],
               verbose: bool = True) -> dict[str, Any]:
    """Resume one unit from the common epoch-60 prefix to the 600-epoch horizon.

    unit = BASE : native DCC-L, no structural differentiation.
    unit = SFD  : learned q*, D zero-initialised at the prefix.
    unit = CTRL : matched real predicate q_ctrl, identical structure to SFD.
    """
    unit = str(unit).upper()
    if unit not in ("BASE", "SFD", "CTRL"):
        raise ValueError(unit)
    data = _load_data()
    prefix_path = (C.RUNS / "prefix_ep60" / "prefix.pt") if prefix_path is None else Path(prefix_path)
    prefix = load_prefix(prefix_path)
    if int(prefix["epoch"]) != C.PREFIX_EPOCH:
        raise RuntimeError(f"prefix epoch {prefix['epoch']} != {C.PREFIX_EPOCH}")
    if int(prefix["global_step"]) != C.PREFIX_EPOCH * C.STEPS_PER_EPOCH:
        raise RuntimeError("prefix global step mismatch")
    out = C.RUNS / unit.lower() if out_dir is None else Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.json").exists() and not force:
        C.log(f"[{unit}] already complete at {out}; use --force to rerun")
        return C.read_json(out / "train.json")

    plan_info = build_batch_plan()
    rule = None
    p = None
    if unit in ("SFD", "CTRL"):
        if rules_path is None:
            rules_path = C.ANALYSIS / "ruleset_frozen.json"
        frozen = load_frozen_ruleset(Path(rules_path))
        lib = frozen["library"]
        desc = D.bond_descriptors(data["train"])
        # The prefix cannot know the rule: discovery happens after epoch 60.
        block = frozen["selected"] if unit == "SFD" else frozen["control"]
        qkey = block["key"]
        rule = next(r for r in lib["rules"] if r["key"] == qkey)
        p = float(block["p"])
        norm_t = math.sqrt(p * (1.0 - p))
        t_train = D.rule_t(desc, rule, p, norm_t)
        desc_valid = D.bond_descriptors(data["valid"])
        t_valid = D.rule_t(desc_valid, rule, p, norm_t)
        collate_fn = make_collate(t_train)
        collate_valid = make_collate(t_valid)
    else:
        collate_fn = make_collate(None)
        collate_valid = collate_fn

    if unit == "BASE":
        model, info = DM.build_model("DCC_L", data["norm"], C.SEED, device, organized_local=True)
        loaded = model.load_state_dict({k: v.to(device) for k, v in prefix["state_dict"].items()})
        if loaded.unexpected_keys:
            raise RuntimeError(loaded.unexpected_keys)
        initial_d_norm = None
    else:
        model, info = M.build_initial_sfd(data["norm"], C.SEED)
        model.to(device)
        loaded = M.load_base_state(model, prefix["state_dict"], device)
        if list(loaded["missing"]) != ["D"]:
            raise RuntimeError(loaded)
        with torch.no_grad():
            model.D.zero_()
        initial_d_norm = float(model.d_norm())
        if initial_d_norm != 0.0:
            raise RuntimeError("D is not exactly zero at branch start")

    param_names = [n for n, _ in model.named_parameters()]
    optimizer = build_optimizer(model)
    inherit = transplant_optimizer(optimizer, prefix["optimizer"], prefix["param_names"], model)
    if unit != "BASE" and not inherit["inherited_all_shared"]:
        raise RuntimeError("SFD/CTRL did not inherit every prefix optimizer state")
    # The resumed optimizer must start at the prefix's last LR; per-step cosine
    # writes the exact schedule value before every step.
    for group in optimizer.param_groups:
        group["lr"] = float(prefix["last_lr"])
    _restore_rng(prefix["rng"])

    global_step = int(prefix["global_step"])
    warmup = int(C.RECIPE["warmup_steps"])
    batch_size = int(C.RECIPE["batch_size"])
    rows_train = data["rows_train"]
    y_train = data["y_train"]
    curve: list[dict] = list(prefix["curve"])
    best = {"valid_mae": float("inf"), "epoch": -1}
    best_state = None

    started = time.perf_counter()
    last_lr = float(prefix["last_lr"])
    n_epochs = int(epochs)
    prev_epoch = int(prefix["epoch"])
    branch_curve: list[dict] = []

    for epoch in range(prev_epoch + 1, n_epochs + 1):
        model.train()
        order = plan_info["plan"][epoch - 1].astype(np.int64)
        total_err, n_mol = 0.0, 0
        t_ep = time.perf_counter()
        for start in range(0, len(order), batch_size):
            rows = rows_train[order[start:start + batch_size]]
            batch = T._to_device(collate_fn(data["train"], rows, "P3N", valid=False), device)
            target = torch.as_tensor(y_train[rows], dtype=torch.float32, device=device)
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(C.RECIPE["grad_clip"]))
            if not math.isfinite(float(gn)):
                raise RuntimeError(f"non-finite gradient at epoch {epoch}")
            global_step += 1
            last_lr = C.cosine_with_warmup_lr(
                global_step, TOTAL_UPDATES, warmup, float(C.RECIPE["lr"]), float(C.RECIPE["min_lr"])
            )
            for group in optimizer.param_groups:
                group["lr"] = last_lr
            optimizer.step()
            total_err += float((pred.detach().view(-1) - target).abs().sum())
            n_mol += len(rows)
        online = total_err / max(n_mol, 1)
        pred_valid, valid_mae = T.evaluate(
            model, data["valid"], data["rows_valid"], candidate="P3N", device=device,
            batch_size=int(C.RECIPE["valid_batch_size"]), collate_fn=collate_valid,
        )
        sec = time.perf_counter() - t_ep
        entry = {
            "epoch": int(epoch),
            "online_train_mae": float(online),
            "valid_mae": float(valid_mae),
            "lr": float(last_lr),
            "seconds": float(sec),
            "epoch_order_sha256": plan_info["epoch_sha256"][epoch - 1],
            "d_norm": float(model.d_norm()) if unit != "BASE" else None,
        }
        curve.append(entry)
        branch_curve.append(entry)
        if valid_mae < best["valid_mae"]:
            best = {"valid_mae": float(valid_mae), "epoch": int(epoch)}
            best_state = AC.cpu_state(model)
            C.atomic_save(
                {"state_dict": best_state, "epoch": int(epoch),
                 "valid_mae": float(valid_mae), "unit": unit, "seed": C.SEED},
                out / "best.pt",
            )
        if verbose:
            C.log(f"[{unit}] ep={epoch:03d} valid={valid_mae:.6f} online={online:.6f} "
                  f"lr={last_lr:.3e} best={best['valid_mae']:.6f}@{best['epoch']} {sec:.2f}s")
        if epoch % 25 == 0:
            C.write_curve_csv(out / "curve.csv", curve)

    wall = time.perf_counter() - started
    C.write_curve_csv(out / "curve.csv", curve)

    # Fixed-object evaluation.
    best_model, _ = (DM.build_model("DCC_L", data["norm"], C.SEED, device, organized_local=True)
                     if unit == "BASE" else _build_unit_model(unit, data["norm"], device))
    AC.load_state(best_model, best_state, device)
    best_eval_pred, best_valid = T.evaluate(
        best_model, data["valid"], data["rows_valid"], candidate="P3N", device=device,
        batch_size=int(C.RECIPE["valid_batch_size"]), collate_fn=collate_valid,
    )
    _, best_train = T.evaluate(
        best_model, data["train"], rows_train, candidate="P3N", device=device,
        batch_size=256, collate_fn=collate_fn,
    )
    final_eval_pred, final_valid = T.evaluate(
        model, data["valid"], data["rows_valid"], candidate="P3N", device=device,
        batch_size=int(C.RECIPE["valid_batch_size"]), collate_fn=collate_valid,
    )
    _, final_train = T.evaluate(
        model, data["train"], rows_train, candidate="P3N", device=device,
        batch_size=256, collate_fn=collate_fn,
    )
    pred_dir = out / "predictions"
    pred_dir.mkdir(exist_ok=True)
    np.savez(pred_dir / "valid_best.npz", row=data["rows_valid"], pred=best_eval_pred)
    np.savez(pred_dir / "valid_final.npz", row=data["rows_valid"], pred=final_eval_pred)
    last20 = float(np.mean([e["valid_mae"] for e in curve[-20:]]))

    # Save final checkpoint (model + optimizer + curve; the batch plan lives in
    # the prefix and is verified by hash on every resume).
    final_payload = {
        "schema": C.SCHEMA_UNIT,
        "unit": unit,
        "state_dict": AC.cpu_state(model),
        "optimizer": copy.deepcopy(optimizer.state_dict()),
        "param_names": param_names,
        "epoch": int(n_epochs),
        "global_step": int(global_step),
        "last_lr": float(last_lr),
        "curve": curve,
        "best": best,
        "batch_plan": {k: v for k, v in plan_info.items()
                       if k in ("seed", "n", "epochs", "plan_sha256", "epoch_sha256")},
        "rng": _rng_state(),
        "recipe": dict(C.RECIPE),
        "prefix": {
            "path": C.rel(prefix_path),
            "sha256": C.sha256_file(prefix_path),
            "epoch": int(prefix["epoch"]),
            "global_step": int(prefix["global_step"]),
        },
        "rule": None if rule is None else {"key": rule["key"], "family": rule["family"],
                                           "params": rule["params"], "p": float(p)},
    }
    C.atomic_save(final_payload, out / "final.pt")

    d_info = None
    if unit != "BASE":
        t_pos = (1.0 - p) / math.sqrt(p * (1.0 - p))
        t_neg = -p / math.sqrt(p * (1.0 - p))
        m_pos, m_neg = model.effective_local_matrices(t_pos, t_neg)
        d_info = {
            "initial_d_norm": float(initial_d_norm),
            "final_d_norm": float(model.d_norm()),
            "d_frobenius_positive_step": float(torch.linalg.vector_norm(m_pos - m_neg).item()),
            "branches_use_different_parameters": bool(
                float(torch.linalg.vector_norm(m_pos - m_neg).item()) > 0.0),
            "t_pos": float(t_pos),
            "t_neg": float(t_neg),
            "p": float(p),
            "rule_key": rule["key"],
        }
    info_out = {
        "schema": C.SCHEMA_UNIT,
        "round_id": C.ROUND_ID,
        "protocol_id": C.PROTOCOL_ID,
        "unit": unit,
        "seed": int(C.SEED),
        "git": C.git_state(),
        "environment": C.environment(),
        "model_info": info,
        "parameter_count": int(AC.parameter_count(model)),
        "parameter_audit": {
            "parameters": int(AC.parameter_count(model)),
            "optimizer_parameters": int(AC.optimizer_parameter_count(optimizer)),
            "parameters_in_optimizer": bool(
                AC.parameter_count(model) == AC.optimizer_parameter_count(optimizer)),
        },
        "recipe": {**dict(C.RECIPE), "steps_per_epoch": C.STEPS_PER_EPOCH,
                   "updates": int(TOTAL_UPDATES), "warmup_steps": int(warmup),
                   "clip_scope": "all model parameters, including D (inherited clip 5.0)"},
        "prefix": final_payload["prefix"],
        "resume": {
            **inherit,
            "start_epoch": int(prev_epoch),
            "start_global_step": int(prefix["global_step"]),
            "last_lr_at_resume": float(prefix["last_lr"]),
            "batch_plan_sha256": plan_info["plan_sha256"],
            "batch_plan_epoch_sha256_matches": list(plan_info["epoch_sha256"]) ==
                                                list(prefix["batch_plan"]["epoch_sha256"]),
        },
        "differentiation": d_info,
        "best_valid": best,
        "best_valid_eval_mode": float(best_valid),
        "fixed_objects": {
            "best": {"valid_mae": float(best_valid), "train_mae_eval_mode": float(best_train),
                     "epoch": int(best["epoch"])},
            "final": {"valid_mae": float(final_valid), "train_mae_eval_mode": float(final_train),
                      "epoch": int(n_epochs)},
            "last20_valid_mae": last20,
        },
        "curve": curve,
        "branch_curve": branch_curve,
        "wall_seconds": float(wall),
        "gpu_hours_run_level": None if str(device).startswith("cpu") else float(wall) / 3600.0,
        "data_identity": _data_identity(data),
        "test_access": C.check_no_test_access("branch trainer reads only ad_train.pt/ad_valid.pt"),
        "sha256": {
            "best_pt": C.sha256_file(out / "best.pt"),
            "final_pt": C.sha256_file(out / "final.pt"),
            "valid_best_npz": C.sha256_file(pred_dir / "valid_best.npz"),
            "valid_final_npz": C.sha256_file(pred_dir / "valid_final.npz"),
            "prefix_pt": C.sha256_file(prefix_path),
        },
    }
    C.write_json(out / "train.json", info_out)
    C.log(f"[{unit}] done best={best_valid:.6f}@{best['epoch']} final={final_valid:.6f} "
          f"wall={wall:.1f}s")
    return info_out


def _build_unit_model(unit: str, norm, device):
    model, info = M.build_initial_sfd(norm, C.SEED)
    model.to(device)
    return model, info


def _data_identity(data: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "source": "official PyG ZINC subset=True train/valid caches (ad-v1)",
        "n_train": int(data["train"]["n_molecules"]),
        "n_valid": int(data["valid"]["n_molecules"]),
        "train_label_sha256": C.HISTORY["train_label_sha256"],
        "valid_label_sha256": C.HISTORY["valid_label_sha256"],
        "train_cache_meta": data["train"]["meta"],
        "valid_cache_meta": data["valid"]["meta"],
        "official_test_loaded": False,
    }


# ---------------------------------------------------------------------------
# timing precheck
# ---------------------------------------------------------------------------


def timing(device, *, max_steps: int = 200, out: Path | None = None) -> dict[str, Any]:
    """Bounded timing precheck (explicit optimizer-step cap)."""
    data = _load_data()
    max_steps = int(max_steps)
    if max_steps < 1:
        raise ValueError("max_steps must be >= 1")
    prefix_start = time.perf_counter()
    model, info = DM.build_model("DCC_L", data["norm"], C.SEED, device,
                                 organized_local=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    startup = time.perf_counter() - prefix_start
    optimizer = build_optimizer(model)
    collate_fn = make_collate(None)
    plan_info = build_batch_plan()
    rows_train = data["rows_train"]
    y_train = data["y_train"]
    batch_size = int(C.RECIPE["batch_size"])
    warmup = int(C.RECIPE["warmup_steps"])
    global_step = 0
    step_seconds: list[float] = []
    data_seconds: list[float] = []
    model.train()

    def run_steps(n_steps: int, epoch: int = 1) -> int:
        nonlocal global_step
        done = 0
        order = plan_info["plan"][epoch - 1].astype(np.int64)
        start = 0
        while done < n_steps:
            if start >= len(order):
                start = 0
            rows = rows_train[order[start:start + batch_size]]
            t0 = time.perf_counter()
            batch = T._to_device(collate_fn(data["train"], rows, "P3N", valid=False), device)
            target = torch.as_tensor(y_train[rows], dtype=torch.float32, device=device)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(C.RECIPE["grad_clip"]))
            global_step += 1
            lr = C.cosine_with_warmup_lr(global_step, TOTAL_UPDATES, warmup,
                                         float(C.RECIPE["lr"]), float(C.RECIPE["min_lr"]))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            data_seconds.append(t1 - t0)
            step_seconds.append(t2 - t1)
            done += 1
            start += batch_size
        return done

    run_steps(5, epoch=1)
    step_seconds.clear()
    data_seconds.clear()
    actual = run_steps(max_steps, epoch=2)
    if actual > max_steps:
        raise RuntimeError("timing exceeded the declared optimizer-step cap")
    t_eval0 = time.perf_counter()
    _, valid_mae = _evaluate(model, data["valid"], data["rows_valid"], collate_fn, device)
    eval_seconds = time.perf_counter() - t_eval0
    mean_step = float(np.mean(step_seconds))
    mean_data = float(np.mean(data_seconds))
    projected_steps = C.STEPS_PER_EPOCH * C.RECIPE["epochs"]
    projected_train = projected_steps * (mean_step + mean_data)
    projected_total = 1.15 * projected_train + startup + eval_seconds + 30.0
    res = {
        "schema": "sfd/timing/v1",
        "round_id": C.ROUND_ID,
        "max_optimizer_steps": int(max_steps),
        "actual_optimizer_steps": int(actual),
        "cap_respected": bool(actual <= max_steps),
        "steps_per_epoch": int(C.STEPS_PER_EPOCH),
        "mean_step_seconds_including_data": float(mean_step + mean_data),
        "mean_optimizer_step_seconds": mean_step,
        "mean_collate_h2d_seconds": mean_data,
        "startup_seconds": float(startup),
        "valid_eval_seconds": float(eval_seconds),
        "projected_600ep_train_seconds": float(projected_train),
        "projected_600ep_total_seconds_with_15pct": float(projected_total),
        "projected_600ep_gpu_hours": float(projected_total) / 3600.0,
        "projected_prefix60_gpu_hours": float(projected_total * 60.0 / 600.0) / 3600.0,
        "projected_sfd_plus_base_gpu_hours": float(2.0 * projected_total) / 3600.0,
        "parameters": int(AC.parameter_count(model)),
        "parameter_audit": {
            "parameters": int(AC.parameter_count(model)),
            "optimizer_parameters": int(AC.optimizer_parameter_count(optimizer)),
        },
        "environment": C.environment(),
        "test_access": C.check_no_test_access("timing reads only ad_train.pt/ad_valid.pt"),
    }
    out = C.ANALYSIS / "timing.json" if out is None else Path(out)
    C.write_json(out, res)
    C.log(str(res))
    return res

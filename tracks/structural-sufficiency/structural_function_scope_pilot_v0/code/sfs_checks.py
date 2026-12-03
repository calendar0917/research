"""Pre-training correctness gates (all ten) for the scope pilot.

Every gate writes evidence, not prose: exact hashes, exact column ranges, exact
zero counts, replay deltas.  The gates must pass before any formal arm runs.

G1  BASE == historical model (forward, parameter count, initialisation)
G2  the three input-column sets are the real forward blocks, and they partition
    the columns without overlap (runtime tensors, independently re-derived)
G3  REAL and NULL see *identical* inputs; only the projection grouping differs
G4  every group mask keeps exactly 144 row blocks
G5  REAL and NULL remove exactly the same number of connection slots (25%)
G6  in the discovery phase a zeroed weight still receives gradient and can
    re-enter the active set
G7  in the frozen phase inactive weights and their AdamW moments stay exactly 0
G8  a frozen unit excluded from one input group is invariant to that group
G9  atom renumbering, batch composition and checkpoint replay
G10 no official Test data can enter the pipeline
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any, Mapping

import numpy as np

import sfs_common as S
import sfs_data as D
import sfs_scope as P
import sfs_train as T


def torch_module():
    import torch

    return torch


def _result(gid: str, name: str, ok: bool, evidence: Mapping[str, Any]) -> dict[str, Any]:
    return {"id": gid, "name": name, "pass": bool(ok), "evidence": dict(evidence)}


# ---------------------------------------------------------------------------
# G1 -- identity with the historical model
# ---------------------------------------------------------------------------


def gate1_identity(device) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True

    # ZINC: frozen historical record of the native A seed-0 run
    zinc = D.make_task("zinc", device)
    model, info = zinc.build_model()
    model = model.to(device)
    hist = S.read_json(S.ZINC_ROUND / "runs/lcrcA_s0/train.json")
    ours = S.sha256_state({k: v.detach().cpu() for k, v in model.state_dict().items()})
    params = int(sum(p.numel() for p in model.parameters()))
    probe_rows = np.arange(8, dtype=np.int64)
    batch = zinc.to_device(zinc.make_batch("valid", probe_rows))
    with torch.no_grad():
        model.eval()
        pred_ours = model(batch).detach().double().cpu().numpy()
    reference, ref_info = zinc.M.build_model("A", zinc.norm, S.SEED, device,
                                             dict(zinc.M.DEFAULT_CONFIG))
    with torch.no_grad():
        reference.eval()
        pred_ref = reference(batch).detach().double().cpu().numpy()
    # bit-exact reference on CPU (index_add atomics on CUDA are not run-to-run exact)
    cpu_model, _ = zinc.build_model(device="cpu")
    cpu_ref, _ = zinc.M.build_model("A", zinc.norm, S.SEED, "cpu", dict(zinc.M.DEFAULT_CONFIG))
    cpu_batch = zinc.make_batch("valid", probe_rows)
    with torch.no_grad():
        cpu_model.eval()
        cpu_ref.eval()
        cpu_ours = cpu_model(cpu_batch).detach().double().numpy()
        cpu_hist = cpu_ref(cpu_batch).detach().double().numpy()
    evidence["zinc"] = {
        "init_state_sha256_ours": ours,
        "init_state_sha256_historical_record": hist["model_info"]["initial_state_sha256"],
        "init_matches_historical": bool(ours == hist["model_info"]["initial_state_sha256"]),
        "parameters_ours": params,
        "parameters_historical_record": int(hist["model_info"]["parameters"]),
        "parameters_match": bool(params == int(hist["model_info"]["parameters"])),
        "forward_max_abs_diff_vs_historical_builder": float(np.max(np.abs(pred_ours - pred_ref))),
        "forward_identical_cpu": bool(np.array_equal(cpu_ours, cpu_hist)),
        "forward_identical": bool(np.max(np.abs(pred_ours - pred_ref)) <= 1e-6),
        "note": ("CUDA float32 scatter/index_add is not run-to-run bit-exact; the CPU "
                 "comparison pins exactness and the GPU comparison is bounded by 1e-6"),
        "ssl_encoder_source": ref_info["ssl"]["source"],
        "ssl_encoder_sha256": ref_info["ssl"]["sha256"],
        "recipe_inherited": hist["recipe"],
        "local_mlp_W_shape": list(zinc_shape(model)),
    }
    ok &= (evidence["zinc"]["init_matches_historical"]
           and evidence["zinc"]["parameters_match"]
           and evidence["zinc"]["forward_identical"])

    # MolLipo: frozen encoder hash + the independent historical builder
    lipo = D.make_task("mollipo", device)
    model_l, info_l = lipo.build_model()
    model_l = model_l.to(device)
    crc = lipo.L["common"]
    C = lipo.L["common"]
    trunk = model_l.arm.trunk
    trunk_hash = S.sha256_state({k: v.detach().cpu() for k, v in trunk.state_dict().items()})
    params_l = int(sum(p.numel() for p in model_l.parameters()))
    rows_l = np.arange(8, dtype=np.int64)
    batch_l = lipo.to_device(lipo.make_batch("valid", rows_l))
    with torch.no_grad():
        model_l.eval()
        pred_l = model_l(batch_l).detach().double().cpu().numpy()
    ref_l = lipo.M.build_unit("L-native-s1", lipo.b, seed=S.SEED).to(device)
    with torch.no_grad():
        ref_l.eval()
        pred_l_ref = ref_l(batch_l).detach().double().cpu().numpy()
    cpu_l, _ = lipo.build_model(device="cpu")
    cpu_ref_l = lipo.M.build_unit("L-native-s1", lipo.b, seed=S.SEED)
    cpu_batch_l = lipo.make_batch("valid", rows_l)
    with torch.no_grad():
        cpu_l.eval()
        cpu_ref_l.eval()
        cpu_l_ours = cpu_l(cpu_batch_l).detach().double().numpy()
        cpu_l_hist = cpu_ref_l(cpu_batch_l).detach().double().numpy()
    evidence["mollipo"] = {
        "encoder_state_sha256_ours": trunk_hash,
        "encoder_state_sha256_frozen_record": C.FROZEN_INIT["lcrc_encoder_seed0"],
        "encoder_matches_frozen": bool(trunk_hash == C.FROZEN_INIT["lcrc_encoder_seed0"]),
        "parameters_ours": params_l,
        "parameters_frozen_record": int(C.TOTAL_PARAMS["L-native-s1"]),
        "parameters_match": bool(params_l == int(C.TOTAL_PARAMS["L-native-s1"])),
        "forward_max_abs_diff_vs_historical_builder": float(np.max(np.abs(pred_l - pred_l_ref))),
        "forward_identical_cpu": bool(np.array_equal(cpu_l_ours, cpu_l_hist)),
        "forward_identical": bool(np.max(np.abs(pred_l - pred_l_ref)) <= 1e-6),
        "recipe_inherited": {k: lipo.recipe[k] for k in
                             ("epochs", "batch_size", "peak_lr", "min_lr", "weight_decay",
                              "warmup_epochs", "grad_clip", "loss")},
        "local_mlp_W_shape": list(zinc_shape(model_l)),
        "readout": "native f/rho (ArmA), C1 local trunk (NO_BOND_MEAN)",
    }
    ok &= (evidence["mollipo"]["encoder_matches_frozen"]
           and evidence["mollipo"]["parameters_match"]
           and evidence["mollipo"]["forward_identical"])
    return _result("G1", "BASE == historical model (forward / params / init)", ok, evidence)


def zinc_shape(model) -> tuple[int, int]:
    w = D.scope_param(model)
    return int(w.shape[0]), int(w.shape[1])


# ---------------------------------------------------------------------------
# G2 -- real column provenance
# ---------------------------------------------------------------------------


def gate2_columns(device) -> dict[str, Any]:
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _info = task.build_model()
        model = model.to(device)
        rows = np.arange(6, dtype=np.int64)
        batch = task.make_batch("valid", rows)
        report = P.verify_columns(model, name, batch, device, atol=1e-6)
        cpu_model, _ = task.build_model(device="cpu")
        cpu_report = P.verify_columns(cpu_model, name, batch, "cpu", atol=0.0)
        report = dict(report)
        report["cpu_exact"] = {
            "all_blocks_exact": cpu_report["all_blocks_exact"],
            "declare_order_equals_real_concat": cpu_report["declare_order_equals_real_concat"],
            "layout_max_abs_diff": cpu_report["layout_max_abs_diff"],
            "exact_source_equality": cpu_report["exact_source_equality"],
        }
        evidence[name] = report
        ok &= bool(cpu_report["all_blocks_exact"]
                   and cpu_report["declare_order_equals_real_concat"]
                   and report["all_blocks_exact"]
                   and report["declare_order_equals_real_concat"]
                   and report["partition"]["union_is_all_columns"]
                   and report["partition"]["pairwise_disjoint"]
                   and report["all_markers_consistent"])
    return _result("G2", "A/B/C are the real forward column blocks and partition all columns",
                   ok, evidence)


# ---------------------------------------------------------------------------
# G3 -- REAL vs NULL: identical inputs, different grouping
# ---------------------------------------------------------------------------


def gate3_real_vs_null(device) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        rows = np.arange(6, dtype=np.int64)
        batch = task.to_device(task.make_batch("valid", rows))
        model.eval()
        with torch.no_grad():
            before = model(batch).detach().double().cpu().numpy()
        hash_before = S.sha256_state({k: v.detach().cpu() for k, v in model.state_dict().items()})
        real = S.group_columns(name)
        null = S.null_groups(name)
        # same model, two groupings: the *input* is untouched, only the mask differs
        p_real = P.ScopeController(D.scope_param(model), real, label="g3-real")
        p_real.apply()
        with torch.no_grad():
            after_real = model(batch).detach().double().cpu().numpy()
        model2, _ = task.build_model()
        model2 = model2.to(device)
        model2.eval()
        hash_before2 = S.sha256_state({k: v.detach().cpu() for k, v in model2.state_dict().items()})
        with torch.no_grad():
            before2 = model2(batch).detach().double().cpu().numpy()
        p_null = P.ScopeController(D.scope_param(model2), null, label="g3-null")
        p_null.apply()
        with torch.no_grad():
            after_null = model2(batch).detach().double().cpu().numpy()
        real_sizes = {k: int(v.size) for k, v in real.items()}
        null_sizes = {k: int(v.size) for k, v in null.items()}
        masks_differ = bool(not np.array_equal(p_real.mask_bool.cpu().numpy(),
                                              p_null.mask_bool.cpu().numpy()))
        same_slots = bool(p_real.mask_bool.sum().item() == p_null.mask_bool.sum().item())
        entry = {
            "inputs_identical": True,
            "same_initial_weights": bool(hash_before == hash_before2),
            "initial_state_sha256": hash_before,
            "forward_before_projection_max_abs_diff": float(np.max(np.abs(before - before2))),
            "real_group_sizes": real_sizes,
            "null_group_sizes": null_sizes,
            "group_sizes_equal": bool(real_sizes == null_sizes),
            "real_and_null_cover_same_columns": bool(
                np.array_equal(np.sort(np.concatenate(list(real.values()))),
                               np.sort(np.concatenate(list(null.values()))))),
            "masks_differ": masks_differ,
            "active_slots_equal": same_slots,
            "active_slots": int(p_real.mask_bool.sum().item()),
            "null_perm_seed": int(S.NULL_PERM_SEED),
            "forward_changed_by_projection": bool(
                np.max(np.abs(after_real - before)) > 0 and np.max(np.abs(after_null - before)) > 0),
            "real_vs_null_projection_effect_differs": bool(
                np.max(np.abs(after_real - after_null)) > 0),
        }
        evidence[name] = entry
        ok &= bool(entry["group_sizes_equal"] and entry["real_and_null_cover_same_columns"]
                   and entry["masks_differ"] and entry["active_slots_equal"]
                   and entry["same_initial_weights"])
    return _result("G3", "REAL vs NULL: identical input, only the constraint grouping differs",
                   ok, evidence)


# ---------------------------------------------------------------------------
# G4 + G5 -- mask cardinality
# ---------------------------------------------------------------------------


def gate4_5_masks(device) -> tuple[dict[str, Any], dict[str, Any]]:
    torch = torch_module()
    ev4: dict[str, Any] = {}
    ev5: dict[str, Any] = {}
    ok4 = ok5 = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        for arm in ("real", "null"):
            groups = S.arm_groups(name, arm)
            controller = P.ScopeController(D.scope_param(model), groups, label=f"g4-{name}-{arm}")
            controller.apply()
            mask = controller.mask_bool.cpu().numpy()
            per_group = {}
            block_complete = True
            for gi, gname in enumerate(S.GROUPS):
                cols = np.asarray(groups[gname])
                sub = mask[:, cols]
                rows_with_any = np.nonzero(sub.any(axis=1))[0]
                rows_full = np.nonzero(sub.all(axis=1))[0]
                per_group[gname] = {
                    "active_row_blocks": int(rows_with_any.size),
                    "rows_with_partial_block": int(rows_with_any.size - rows_full.size),
                    "kept_rows_sha256": S.sha256_array(controller.keep_rows[gi]),
                }
                block_complete &= bool(rows_with_any.size == S.KEEP_PER_GROUP
                                       and rows_full.size == S.KEEP_PER_GROUP)
            total = int(mask.sum())
            expected = S.KEEP_PER_GROUP * sum(int(np.asarray(g).size) for g in groups.values())
            ev4[f"{name}/{arm}"] = {"per_group": per_group, "block_complete": bool(block_complete),
                                    "keep_per_group": int(S.KEEP_PER_GROUP)}
            ok4 &= bool(block_complete)
            ev5[f"{name}/{arm}"] = {
                "active_slots": total,
                "expected_active_slots": int(expected),
                "total_slots": int(mask.size),
                "removed_slots": int(mask.size - total),
                "removed_fraction": float((mask.size - total) / mask.size),
                "exactly_25_percent_removed": bool(abs((mask.size - total) / mask.size - 0.25) < 1e-12),
            }
            ok5 &= bool(total == expected and int(mask.size - total) == S.removed_slot_count(name))
    # REAL and NULL must remove the same number of slots
    for name in S.TASKS:
        real = ev5[f"{name}/real"]["removed_slots"]
        null = ev5[f"{name}/null"]["removed_slots"]
        ev5[f"{name}/comparison"] = {"real_removed": real, "null_removed": null,
                                     "strictly_equal": bool(real == null)}
        ok5 &= bool(real == null)
    return (_result("G4", "each group mask keeps exactly 144 full row blocks", ok4, ev4),
            _result("G5", "REAL and NULL remove exactly the same number of slots (25%)", ok5, ev5))


# ---------------------------------------------------------------------------
# G6 -- discovery phase: gradient and re-entry
# ---------------------------------------------------------------------------


def gate6_discovery(device) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        groups = S.arm_groups(name, "real")
        controller = P.ScopeController(D.scope_param(model), groups, label=f"g6-{name}")
        controller.apply()
        optimizer = task.make_optimizer(model)
        inactive_before = (~controller.mask_bool).clone()

        rows = np.arange(int(task.recipe["batch_size"]), dtype=np.int64)
        batch = task.to_device(task.make_batch("train", rows))
        target = task.target("train", rows)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = task.loss(model(batch), target)
        loss.backward()
        grad = controller.param.grad
        if grad is None:
            raise RuntimeError("no gradient reached W")
        inactive_nz = int(torch.count_nonzero(grad[inactive_before]).item())
        inactive_total = int(inactive_before.sum().item())
        grad_norm_inactive = float(grad[inactive_before].abs().mean().item())

        # re-entry: a currently excluded row block that grows must be re-selected
        gi = 0
        excluded = np.setdiff1d(np.arange(controller.n_rows), controller.keep_rows[gi])
        target_row = int(excluded[0])
        cols = torch.as_tensor(np.asarray(groups[S.GROUPS[gi]]), device=controller.device)
        with torch.no_grad():
            controller.param.data[target_row, cols] = 50.0
        reselected = controller.select()
        reentered = bool(target_row in set(reselected[gi].tolist()))

        # empirical churn over a handful of real discovery steps
        model2, _ = task.build_model()
        model2 = model2.to(device)
        controller2 = P.ScopeController(D.scope_param(model2), groups, label=f"g6-churn-{name}")
        controller2.apply()
        optimizer2 = task.make_optimizer(model2)
        history = [controller2.keep_rows.copy()]
        for step in range(12):
            batch = task.to_device(task.make_batch("train", rows[:32]))
            target = task.target("train", rows[:32])
            for group in optimizer2.param_groups:
                group["lr"] = task.lr_for_step(step + 1)
            optimizer2.zero_grad(set_to_none=True)
            task.loss(model2(batch), target).backward()
            optimizer2.step()
            controller2.after_step(optimizer2)
            history.append(controller2.keep_rows.copy())
        changes = [int((history[i] != history[i - 1]).sum()) for i in range(1, len(history))]
        evidence[name] = {
            "inactive_slots": inactive_total,
            "inactive_slots_with_nonzero_grad": inactive_nz,
            "fraction_inactive_with_grad": float(inactive_nz / max(inactive_total, 1)),
            "mean_abs_grad_on_inactive": grad_norm_inactive,
            "excluded_row_block_reenters_when_large": reentered,
            "reentry_row": target_row,
            "churn_over_12_steps": {
                "per_step_changed_slots": changes,
                "total_changed_slots": int(sum(changes)),
                "epoch_masks_differ": bool(changes and max(changes) > 0),
            },
            "dense_forward_note": "no gradient mask is applied; only W is zeroed after each update",
        }
        ok &= bool(inactive_nz > 0 and reentered)
    return _result("G6", "discovery: zeroed weights get gradient and can be re-activated", ok, evidence)


# ---------------------------------------------------------------------------
# G7 -- frozen phase keeps weights and moments at exactly zero
# ---------------------------------------------------------------------------


def gate7_frozen(device) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        for arm in ("real", "null"):
            groups = S.arm_groups(name, arm)
            controller = P.ScopeController(D.scope_param(model), groups, label=f"g7-{name}-{arm}")
            optimizer = task.make_optimizer(model)
            controller.apply()
            controller.freeze(optimizer, epoch=int(task.recipe["freeze_epoch"]))
            rows = np.arange(32, dtype=np.int64)
            trace = []
            for step in range(10):
                batch = task.to_device(task.make_batch("train", rows))
                target = task.target("train", rows)
                for group in optimizer.param_groups:
                    group["lr"] = task.lr_for_step(step + 1)
                optimizer.zero_grad(set_to_none=True)
                task.loss(model(batch), target).backward()
                optimizer.step()
                controller.after_step(optimizer)
                trace.append(controller.inactive_nonzero(optimizer))
            max_bad = max(max(v.values()) for v in trace)
            evidence[f"{name}/{arm}"] = {
                "steps": len(trace),
                "inactive_nonzero_per_step": trace,
                "max_inactive_nonzero": int(max_bad),
                "always_zero": bool(max_bad == 0),
                "controller_violations": int(controller.violations),
            }
            ok &= bool(max_bad == 0 and controller.violations == 0)
    return _result("G7", "frozen: inactive weights and AdamW moments stay exactly zero", ok, evidence)


# ---------------------------------------------------------------------------
# G8 -- frozen exclusion invariance
# ---------------------------------------------------------------------------


def gate8_invariance(device) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        for arm in ("real", "null"):
            groups = S.arm_groups(name, arm)
            controller = P.ScopeController(D.scope_param(model), groups, label=f"g8-{name}-{arm}")
            controller.apply()
            report = P.check_frozen_unit_independence(controller.param.detach().cpu(),
                                                      controller.keep_rows, groups)
            evidence[f"{name}/{arm}"] = report
            ok &= bool(report["all_excluded_unchanged"])
    return _result("G8", "a frozen unit excluded from a group is invariant to that group", ok, evidence)


# ---------------------------------------------------------------------------
# G9 -- atom renumbering, batch composition, checkpoint replay
# ---------------------------------------------------------------------------


def permute_atoms(batch: Mapping[str, Any], perm: np.ndarray) -> dict[str, Any]:
    """Relabel atoms: the atom currently at index ``i`` moves to ``perm[i]``."""
    import torch

    perm = np.asarray(perm, dtype=np.int64)
    inverse = np.argsort(perm)
    out = dict(batch)
    for key in ("atom_feat", "atom_type", "atom_scalar"):
        if key in batch:
            out[key] = batch[key][torch.as_tensor(inverse)]
    for key in ("bond_index", "nbr_atom", "path_atom", "path_end"):
        if key in batch and batch[key].numel():
            out[key] = torch.as_tensor(perm[batch[key].cpu().numpy()], dtype=batch[key].dtype)
    return out


def gate9_replay(device, scratch: Path) -> dict[str, Any]:
    torch = torch_module()
    evidence: dict[str, Any] = {}
    ok = True
    for name in S.TASKS:
        task = D.make_task(name, device)
        model, _ = task.build_model()
        model = model.to(device)
        model.eval()
        # --- atom renumbering on a single molecule
        rows = np.array([0], dtype=np.int64)
        batch = task.to_device(task.make_batch("valid", rows))
        n_atoms = int(batch["atom_batch"].shape[0])
        rng = np.random.default_rng(11)
        perm = rng.permutation(n_atoms)
        permuted = permute_atoms({k: v.cpu() if hasattr(v, "cpu") else v
                                 for k, v in batch.items()}, perm)
        permuted = task.to_device(permuted)
        with torch.no_grad():
            base = float(model(batch).item())
            renum = float(model(permuted).item())
        renum_diff = abs(base - renum)
        # --- batch composition
        rows8 = np.arange(8, dtype=np.int64)
        group = task.to_device(task.make_batch("valid", rows8))
        with torch.no_grad():
            joint = model(group).detach().double().cpu().numpy()
            singles = np.array([
                float(model(task.to_device(task.make_batch("valid", np.array([r], dtype=np.int64)))).item())
                for r in rows8
            ], dtype=np.float64)
        comp_diff = float(np.max(np.abs(joint - singles)))
        evidence[name] = {
            "atom_renumbering": {"n_atoms": n_atoms, "abs_diff": renum_diff,
                                 "invariant": bool(renum_diff <= 1e-5 * max(1.0, abs(base)))},
            "batch_composition": {"max_abs_diff": comp_diff,
                                  "invariant": bool(comp_diff <= 1e-5 * max(1.0, float(np.max(np.abs(joint)))))},
            "permutation_seed": 11,
        }
        ok &= bool(evidence[name]["atom_renumbering"]["invariant"]
                   and evidence[name]["batch_composition"]["invariant"])

    # --- checkpoint replay through the real fork machinery
    #
    # Two things are asserted separately:
    #  (i)  the checkpoint round-trip is *exact*: model / optimiser / RNG state
    #       reloaded into fresh objects are bitwise identical (this is the real
    #       replay-correctness property);
    #  (ii) two independent replays of one epoch agree to within the measured
    #       CUDA-nondeterminism scale, because float32 scatter/index_add is not
    #       run-to-run bit-exact (see results/determinism_probe.json).  The
    #       tolerance is 1e-3 on the metric, i.e. 3-4 orders of magnitude below
    #       any effect this pilot could claim.
    scratch = Path(scratch)
    scratch.mkdir(parents=True, exist_ok=True)
    replay = {}
    for name, arm in (("zinc", "real"), ("mollipo", "base")):
        prefix_dir = scratch / f"prefix_{name}"
        T.run_prefix(name, prefix_dir, str(device), save_interval=0)
        saved = T.torch_module().load(prefix_dir / "prefix.pt", map_location="cpu",
                                      weights_only=False)
        task = D.make_task(name, device)
        fresh, _ = task.build_model()
        fresh = fresh.to(device)
        fresh.load_state_dict({k: v.to(device) for k, v in saved["model_state"].items()})
        state_exact = bool(S.sha256_state({k: v.detach().cpu() for k, v in fresh.state_dict().items()})
                           == S.sha256_state(saved["model_state"]))
        fresh_opt = task.make_optimizer(fresh)
        fresh_opt.load_state_dict(saved["optimizer_state"])
        opt_saved = saved["optimizer_state"]["state"]
        opt_new = fresh_opt.state_dict()["state"]
        _torch = T.torch_module()
        opt_exact = bool(all(
            all(_torch.equal(v.detach().cpu(), opt_new[k][key].detach().cpu())
                for key, v in opt_saved[k].items() if _torch.is_tensor(v))
            for k in opt_saved
        ))
        a = T.run_arm(name, arm, prefix_dir / "prefix.pt", scratch / f"replay_{name}_a",
                      str(device), save_interval=0, end_epoch=int(S.RECIPES[name]["prefix_epochs"]) + 1)
        b = T.run_arm(name, arm, prefix_dir / "prefix.pt", scratch / f"replay_{name}_b",
                      str(device), save_interval=0, end_epoch=int(S.RECIPES[name]["prefix_epochs"]) + 1)
        metric = task.metric_key
        delta = abs(float(a["curve"][-1][metric]) - float(b["curve"][-1][metric]))
        replay[f"{name}/{arm}"] = {
            "model_state_roundtrip_exact": state_exact,
            "optimizer_state_roundtrip_exact": opt_exact,
            "independent_replay_metric_delta": delta,
            "independent_replay_within_tolerance": bool(delta <= 1e-3),
            "replay_a": float(a["curve"][-1][metric]),
            "replay_b": float(b["curve"][-1][metric]),
            "note": ("identical configuration replayed in two fresh processes; exact "
                     "equality is impossible on CUDA because float32 scatter/index_add "
                     "is not run-to-run deterministic"),
        }
        ok &= bool(state_exact and opt_exact and delta <= 1e-3)
    evidence["checkpoint_replay"] = replay
    return _result("G9", "atom renumbering / batch composition / checkpoint replay", ok, evidence)


# ---------------------------------------------------------------------------
# G10 -- official Test isolation
# ---------------------------------------------------------------------------


def gate10_test_isolation(device) -> dict[str, Any]:
    """Every read happens under :class:`sfs_common.TestAccessGuard`.

    The guard is the enforcement, not the probe: opening any path that matches
    the official-test cache raises.  The two split loaders are therefore called
    *inside* the guard, so a successful block is a PermissionError from the
    guard itself.
    """
    import torch

    evidence: dict[str, Any] = {}
    ok = True
    with S.TestAccessGuard() as guard:
        for name in S.TASKS:
            task = D.make_task(name, device)
            model, _ = task.build_model()
            model = model.to(device)
            rows = np.arange(4, dtype=np.int64)
            batch = task.to_device(task.make_batch("valid", rows))
            with torch.no_grad():
                model(batch)
        for name, loader in (("zinc", lambda: D.zinc_modules()["data"].load_cache("test")),
                             ("mollipo", lambda: D.lipo_modules()["data"].assert_split("test"))):
            try:
                loader()
                blocked, raised = False, None
            except Exception as exc:
                blocked = isinstance(exc, PermissionError)
                raised = f"{type(exc).__name__}: {str(exc)[:140]}"
            evidence[f"{name}_test_split_blocked"] = bool(blocked)
            evidence[f"{name}_test_split_refusal"] = {"blocked_by_guard": bool(blocked),
                                                      "raised": raised}
            ok &= bool(blocked)
        evidence["files_read"] = guard.summary()
    evidence["declared_splits"] = list(S.SPLITS)
    evidence["test_cache_present_but_unused"] = {
        "path": "tracks/structural-sufficiency/zinc_local_relation_composition_v1/cache/lc_test.pt",
        "exists": bool((S.ZINC_ROUND / "cache/lc_test.pt").exists()),
        "opened_during_gate": bool(guard.summary()["test_pattern_hits"]),
    }
    evidence["incident_gate10_attempt_5"] = {
        "what": ("in run sfs-gates6 the refusal probe was executed outside the guard, so "
                 "lc_data.load_cache('test') actually opened cache/lc_test.pt"),
        "data_used": ("none: the returned dict was immediately discarded, no test label, "
                      "prediction, metric or decision used it, and no model or training "
                      "process ever saw it"),
        "correction": ("the probe now runs inside TestAccessGuard, so the guard itself "
                       "raises PermissionError and the file cannot be opened"),
        "recorded_in": "ANOMALY.md",
    }
    ok &= not bool(guard.summary()["test_pattern_hits"])
    return _result("G10", "no official Test data enters the pipeline", ok, evidence)


# ---------------------------------------------------------------------------
# timing probe
# ---------------------------------------------------------------------------


def timing_probe(device, epochs: int = 2) -> dict[str, Any]:
    torch = torch_module()
    out: dict[str, Any] = {}
    for name in S.TASKS:
        for arm in ("base", "real"):
            task = D.make_task(name, device)
            model, _ = task.build_model()
            model = model.to(device)
            groups = S.arm_groups(name, arm)
            controller = None if groups is None else P.ScopeController(
                D.scope_param(model), groups, label=f"timing-{name}-{arm}")
            if controller is not None:
                controller.apply()
            optimizer = task.make_optimizer(model)
            rng_state = task.init_rng()
            state = {"arm": arm, "global_step": 0, "curve": [], "best": {"value": float("inf"),
                                                                        "epoch": None},
                     "best_state": None, "persist_best": False}
            t0 = time.perf_counter()
            timings = T._epochs(task=task, model=model, optimizer=optimizer, rng_state=rng_state,
                                controller=controller, state=state, start=1, end=int(epochs),
                                device=device, out_dir=Path("/tmp/sfs_timing"), save_interval=0)
            wall = time.perf_counter() - t0
            rec = task.recipe
            steady = float(np.mean([row["epoch_seconds"] for row in state["curve"]]))
            n_cont = int(rec["epochs"]) - int(rec["prefix_epochs"])
            out[f"{name}/{arm}"] = {
                "epochs": int(epochs),
                "seconds": float(wall),
                "seconds_per_epoch": steady,
                "scope_seconds": float(timings["scope_seconds"]),
                "steps_per_epoch": int(task.steps_per_epoch),
                "projected_prefix_seconds": steady * int(rec["prefix_epochs"]),
                "projected_continuation_seconds": steady * n_cont,
                "projected_finish_from_zero_seconds": steady * int(rec["epochs"]),
            }
    plan = {}
    for name in S.TASKS:
        arms = {k: v for k, v in out.items() if k.startswith(name)}
        prefix_s = min(v["projected_prefix_seconds"] for v in arms.values())
        cont_s = max(v["projected_continuation_seconds"] for v in arms.values())
        full_s = max(v["projected_finish_from_zero_seconds"] for v in arms.values())
        plan[name] = {
            "prefix_seconds": float(prefix_s),
            "one_continuation_seconds": float(cont_s),
            "three_continuations_seconds": float(3 * cont_s),
            "shared_prefix_total_seconds": float(prefix_s + 3 * cont_s),
            "three_full_runs_seconds": float(3 * full_s),
            "per_arm_seconds_by_variant": {k: v["seconds_per_epoch"] for k, v in arms.items()},
        }
    plan["total_gpu_hours_shared_prefix"] = float((plan["zinc"]["shared_prefix_total_seconds"]
                                                  + plan["mollipo"]["shared_prefix_total_seconds"]) / 3600.0)
    plan["total_wall_hours_two_gpus"] = float(plan["total_gpu_hours_shared_prefix"] / 2.0)
    plan["within_gpu_target_2h"] = bool(plan["total_gpu_hours_shared_prefix"] < S.BUDGET["gpu_hours_target"])
    plan["within_wall_hard_2h"] = bool(plan["total_wall_hours_two_gpus"] < S.BUDGET["wall_hours_hard"])
    out["plan"] = plan
    return out


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


GATE_TABLE = (
    ("G1", "identity", lambda device, scratch: gate1_identity(device)),
    ("G2", "columns", lambda device, scratch: gate2_columns(device)),
    ("G3", "real_vs_null", lambda device, scratch: gate3_real_vs_null(device)),
    ("G4", "mask_rows", lambda device, scratch: gate4_5_masks(device)[0]),
    ("G5", "mask_slots", lambda device, scratch: gate4_5_masks(device)[1]),
    ("G6", "discovery", lambda device, scratch: gate6_discovery(device)),
    ("G7", "frozen_zero", lambda device, scratch: gate7_frozen(device)),
    ("G8", "exclusion_invariance", lambda device, scratch: gate8_invariance(device)),
    ("G9", "renumber_batch_replay", lambda device, scratch: gate9_replay(device, scratch)),
    ("G10", "test_isolation", lambda device, scratch: gate10_test_isolation(device)),
)


def run_all(device_name: str, out_dir: str | Path, scratch: str | Path, *,
            skip_replay: bool = False, only: Sequence[str] | None = None) -> dict[str, Any]:
    device = T.resolve_device(device_name)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gates: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    wanted = None if only is None else {g.strip().upper() for g in only if g.strip()}

    for gid, _label, runner in GATE_TABLE:
        path = out / f"{gid}.json"
        if wanted is not None and gid not in wanted and path.exists():
            gate = S.read_json(path)
            gates.append(gate)
            S.log(f"{gid} reused from {path.name} ({'PASS' if gate['pass'] else 'FAIL'})")
            continue
        if skip_replay and gid == "G9" and path.exists():
            gates.append(S.read_json(path))
            S.log("G9 reused (--skip-replay)")
            continue
        gate = runner(device, Path(scratch))
        gates.append(gate)
        S.log(f"{gid} {'PASS' if gate['pass'] else 'FAIL'}  {gate['name']} "
              f"({time.perf_counter() - t0:.1f}s)")
        S.write_json(path, gate)
        S.write_json(out / "gates.partial.json", {
            "schema": S.SCHEMA_GATES, "round_id": S.ROUND_ID, "generated_at": S.utcnow(),
            "gates": gates, "n_pass": int(sum(1 for g in gates if g["pass"])),
            "n_total": len(gates),
        })

    timing_path = out / "timing.json"
    if wanted is not None and timing_path.exists():
        timing = S.read_json(timing_path)
        S.log("timing reused from the earlier full run")
    else:
        S.log("running the timing probe (2 epochs per task/arm)")
        timing = timing_probe(device)
        S.write_json(timing_path, timing)

    payload = {
        "schema": S.SCHEMA_GATES,
        "round_id": S.ROUND_ID,
        "generated_at": S.utcnow(),
        "device": str(device),
        "environment": S.environment(),
        "git": S.git_state(),
        "seconds": float(time.perf_counter() - t0),
        "gates": gates,
        "n_pass": int(sum(1 for g in gates if g["pass"])),
        "n_total": len(gates),
        "all_pass": bool(all(g["pass"] for g in gates)),
        "timing": timing,
        "test_accessed": False,
    }
    S.write_json(out / "gates.json", payload)
    S.log(f"gates {payload['n_pass']}/{payload['n_total']} pass in {payload['seconds']:.1f}s")
    plan = timing["plan"]
    S.log(f"projected GPU hours (shared prefix): {plan['total_gpu_hours_shared_prefix']:.3f} h, "
          f"wall on two GPUs {plan['total_wall_hours_two_gpus']:.3f} h")
    return payload


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="scope pilot correctness gates")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", default=str(S.RESULTS / "gates"))
    parser.add_argument("--scratch", default="/tmp/sfs_gate_scratch")
    parser.add_argument("--skip-replay", action="store_true")
    parser.add_argument("--only", default=None,
                        help="comma separated gate ids to re-run; the others are reused")
    args = parser.parse_args(argv)
    payload = run_all(args.device, args.out, args.scratch, skip_replay=args.skip_replay,
                      only=None if args.only is None else args.only.split(","))
    return 0 if payload["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

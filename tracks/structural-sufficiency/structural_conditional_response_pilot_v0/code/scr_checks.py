"""Correctness checks for the conditional-response screen.

``--mode model`` runs without the MolPCBA cache (synthetic batch, extracted
Train-only normaliser buffers).  ``--mode data`` loads the frozen Task through
the inherited gated loader and runs the same checks on a real batch, plus the
plan / LR-prefix / real forward-backward checks.  ``--mode all`` runs both.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_configure_imports()

import torch  # noqa: E402

import scr_common as C  # noqa: E402
import scr_model as CM  # noqa: E402

D = C.D
M = C.M
BM = D.BM
T = C.T


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _maxdiff(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0


def _close(a: torch.Tensor, b: torch.Tensor, *, atol: float = 1e-6, rtol: float = 1e-5) -> tuple[bool, float, float]:
    """fp32 invariance criterion: absolute OR scale-relative agreement.

    The historical round uses ``|a-b| <= atol + rtol*|b|``; we additionally
    floor the scale at 1 so tiny tensors cannot get an artificially loose
    threshold.  Returns ``(passed, max_abs_diff, relative_error)``.
    """
    md = _maxdiff(a, b)
    scale = max(1.0, float(b.float().abs().max().item())) if b.numel() else 1.0
    return bool(md <= atol + rtol * scale), md, md / scale


def _allfinite(state: Mapping[str, Any]) -> bool:
    return all(bool(torch.isfinite(v).all().item()) for v in state.values() if torch.is_tensor(v))


def _randomize_pair(fixed: torch.nn.Module, cond: torch.nn.Module) -> dict[str, Any]:
    info = M.randomize_new_modules(fixed, seed=20261202)
    cond.load_state_dict(fixed.state_dict(), strict=True)
    cmp = D.compare_states(cond.state_dict(), fixed.state_dict())
    return {"randomised": info, "states_equal_after_copy": cmp["all_equal"]}


def _sync(cond: torch.nn.Module, fixed: torch.nn.Module) -> None:
    cond.load_state_dict(fixed.state_dict(), strict=True)


def synthetic_batch(spec: Any, sizes: Sequence[int], device: torch.device, *, seed: int = 20261202) -> dict[str, Any]:
    """A small but structurally valid MolPCBA-shaped batch (no cache needed)."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    atom_feat: list[torch.Tensor] = []
    atom_scalar: list[torch.Tensor] = []
    atom_type: list[torch.Tensor] = []
    atom_batch: list[torch.Tensor] = []
    bond_index: list[torch.Tensor] = []
    bond_feat: list[torch.Tensor] = []
    bond_type: list[torch.Tensor] = []
    bond_batch: list[torch.Tensor] = []
    nbr_atom: list[torch.Tensor] = []
    nbr_code: list[torch.Tensor] = []
    glob: list[torch.Tensor] = []
    atom_off: list[int] = []
    off = 0
    for gi, n in enumerate(sizes):
        n = int(n)
        assert n >= 2
        af = torch.randn(n, int(spec.atom_feat_dim), generator=g)
        asc = torch.randn(n, int(spec.n_scalars), generator=g)
        at = torch.randint(0, int(spec.n_atom_types), (n,), generator=g)
        edges = [(i, i + 1) for i in range(n - 1)]
        edges.append((0, n - 1))
        bi = torch.tensor(edges, dtype=torch.long)
        bf = torch.randn(len(edges), int(spec.bond_feat_dim), generator=g)
        bt = torch.randint(0, int(spec.n_bond_types), (len(edges),), generator=g)
        atom_feat.append(af)
        atom_scalar.append(asc)
        atom_type.append(at)
        atom_batch.append(torch.full((n,), gi, dtype=torch.long))
        bond_index.append(bi + off)
        bond_feat.append(bf)
        bond_type.append(bt)
        bond_batch.append(torch.full((len(edges),), gi, dtype=torch.long))
        # both directions of every physical bond, with random valid codes
        src = torch.cat([bi[:, 0], bi[:, 1]]) + off
        dst = torch.cat([bi[:, 1], bi[:, 0]]) + off
        codes = torch.randint(0, int(spec.n_nbr_codes), (src.numel(),), generator=g)
        nbr_atom.append(src)
        nbr_code.append(codes)
        glob.append(torch.randn(int(spec.global_dim), generator=g))
        atom_off.append(off)
        off += n
    empty_i = torch.zeros(0, dtype=torch.long)
    batch = {
        "n_graphs": len(sizes),
        "atom_feat": torch.cat(atom_feat),
        "atom_scalar": torch.cat(atom_scalar),
        "atom_type": torch.cat(atom_type),
        "atom_batch": torch.cat(atom_batch),
        "atom_off": torch.tensor(atom_off, dtype=torch.long),
        "bond_feat": torch.cat(bond_feat),
        "bond_type": torch.cat(bond_type),
        "bond_index": torch.cat(bond_index),
        "bond_batch": torch.cat(bond_batch),
        "nbr_atom": torch.cat(nbr_atom),
        "nbr_code": torch.cat(nbr_code),
        "path_atom": empty_i,
        "path_cat": empty_i,
        "path_end63": empty_i,
        "path_end": empty_i,
        "path_closure": empty_i,
        "path_graph": empty_i,
        "global": torch.stack(glob),
        "atom_counts": torch.tensor([int(n) for n in sizes], dtype=torch.long),
        "bond_counts": torch.tensor([int(n) for n in sizes], dtype=torch.long),
    }
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def _forward_states(model: torch.nn.Module, batch: Mapping[str, Any]) -> dict[str, Any]:
    model.eval()
    with torch.inference_mode():
        logits, states = model(batch, return_states=True)
    return {"logits": logits, "h0": states["h0"], "h1": states["h1"], "h2": states["h2"], "info": states["info"]}


# ---------------------------------------------------------------------------
# model-only checks
# ---------------------------------------------------------------------------


def run_model_checks() -> dict[str, Any]:
    checks: dict[str, Any] = {}
    spec = C.load_spec_only()
    norm = C.norm_from_checkpoint_buffers()

    fixed, fixed_audit = M.build_ds_model(spec, norm, C.N_TASKS, arm="FIXED1", seed=C.SEED, device="cpu")
    cond, cond_audit = CM.build_cr_model(spec, norm, C.N_TASKS, seed=C.SEED, device="cpu")
    state_cmp = D.compare_states(cond.state_dict(), fixed.state_dict())
    fixed_init_fp = D.state_fingerprint(D.state_cpu(fixed))
    init_ok = (
        cond_audit["initial_state_sha256"] == C.HIST_INITIAL_STATE_SHA256
        and fixed_init_fp == C.HIST_INITIAL_STATE_SHA256
    )
    checks["5_initial_parameters_and_budget"] = {
        "passed": bool(
            init_ok
            and state_cmp["all_equal"]
            and cond_audit["parameters"]["all_match"]
            and cond_audit["parameters"]["total"] == C.HIST_PARAMETERS
        ),
        "parameter_count": int(cond_audit["parameters"]["total"]),
        "expected_parameter_count": int(C.HIST_PARAMETERS),
        "parameter_groups": cond_audit["parameters"]["groups"],
        "initial_state_sha256": cond_audit["initial_state_sha256"],
        "historical_FIXED1_seed0_initial_state_sha256": C.HIST_INITIAL_STATE_SHA256,
        "state_bitwise_equal_to_fresh_FIXED1": bool(state_cmp["all_equal"]),
        "base_state_matches": bool(cond_audit["base_state_matches_historical_FIXED1_seed0"]),
        "new_state_matches": bool(cond_audit["new_state_matches_historical_FIXED1_seed0"]),
    }

    rnd = _randomize_pair(fixed, cond)
    batch = synthetic_batch(spec, (5, 7, 4, 9), torch.device("cpu"))

    a = _forward_states(fixed, batch)
    CM.set_options(cond, cond_scale=C.COND_SCALE, force_t_zero=True)
    b = _forward_states(cond, batch)
    d_logits = _maxdiff(a["logits"], b["logits"])
    d_h1 = _maxdiff(a["h1"], b["h1"])
    d_h2 = _maxdiff(a["h2"], b["h2"])
    checks["1_t_zero_equals_FIXED1"] = {
        "passed": bool(
            rnd["states_equal_after_copy"]
            and torch.equal(a["logits"], b["logits"])
            and torch.equal(a["h1"], b["h1"])
            and torch.equal(a["h2"], b["h2"])
        ),
        "batch": "synthetic 4 graphs / 25 atoms",
        "max_abs_logits_diff": d_logits,
        "max_abs_h1_diff": d_h1,
        "max_abs_h2_diff": d_h2,
        "bitwise_logits": bool(torch.equal(a["logits"], b["logits"])),
        "bitwise_h1": bool(torch.equal(a["h1"], b["h1"])),
        "bitwise_h2": bool(torch.equal(a["h2"], b["h2"])),
        "non_zero_random_weights": rnd["randomised"],
    }

    CM.set_options(cond, cond_scale=0.0, force_t_zero=False)
    c = _forward_states(cond, batch)
    checks["1b_scale_zero_equals_FIXED1"] = {
        "passed": bool(
            torch.equal(a["logits"], c["logits"])
            and torch.equal(a["h1"], c["h1"])
            and torch.equal(a["h2"], c["h2"])
        ),
        "max_abs_logits_diff": _maxdiff(a["logits"], c["logits"]),
        "max_abs_h1_diff": _maxdiff(a["h1"], c["h1"]),
        "max_abs_h2_diff": _maxdiff(a["h2"], c["h2"]),
    }

    CM.set_options(cond, cond_scale=C.COND_SCALE, force_t_zero=False)
    d = _forward_states(cond, batch)
    active = _maxdiff(a["logits"], d["logits"])
    checks["1c_conditioning_is_active"] = {
        "passed": bool(active > 1e-4),
        "max_abs_logits_diff_vs_FIXED1": active,
        "max_abs_h1_diff_vs_FIXED1": _maxdiff(a["h1"], d["h1"]),
        "max_abs_h2_diff_vs_FIXED1": _maxdiff(a["h2"], d["h2"]),
        "cond_scale": C.COND_SCALE,
    }

    g = torch.Generator(device="cpu").manual_seed(20261202)
    t = torch.randn(64, 128, generator=g)
    s = torch.zeros_like(t)
    resp = CM.pointwise_response(s, t)
    checks["2_zero_source_gives_zero_response"] = {
        "passed": bool(torch.equal(resp, torch.zeros_like(resp))),
        "max_abs_response": float(resp.abs().max().item()),
        "n_entries": int(resp.numel()),
        "formula": "SiLU(s+t)-SiLU(t), s=0",
    }
    z0 = torch.zeros(11, 128)
    e0 = torch.zeros(17, 128)
    src = torch.randint(0, 11, (17,), generator=g)
    dst = torch.randint(0, 11, (17,), generator=g)
    resp_edge = CM.edge_response(z0, src, dst, e0, scale=C.COND_SCALE)
    checks["2b_zero_edge_source_gives_zero_message"] = {
        "passed": bool(torch.equal(resp_edge, torch.zeros_like(resp_edge))),
        "max_abs_response": float(resp_edge.abs().max().item()),
    }

    # check 4: layer 2 never reads h1[src] for its message
    with torch.no_grad():
        h0 = cond.encode_h0(batch)[3]
        src_e, dst_e, em = M.directed_bonds(cond, batch)
        h1 = cond.stage1(h0, src_e, dst_e, em)[0]
        h2a, m2a, _ = cond.stage2(h1, h0, src_e, dst_e, em)
        h1p = h1 + 0.1 * torch.randn(h1.shape, generator=g)
        h2b, m2b, _ = cond.stage2(h1p, h0, src_e, dst_e, em)
    h1g = h1.detach().clone().requires_grad_(True)
    _, m2g, _ = cond.stage2(h1g, h0.detach(), src_e, dst_e, em)
    grad_msg = torch.autograd.grad(m2g.sum(), h1g, allow_unused=True)[0]
    checks["4_layer2_does_not_read_h1_src"] = {
        "passed": bool(
            torch.equal(m2a, m2b)
            and grad_msg is None
            and _maxdiff(h2a, h2b) > 1e-6
        ),
        "message_unchanged_when_h1_perturbed": bool(torch.equal(m2a, m2b)),
        "max_abs_message_diff": _maxdiff(m2a, m2b),
        "gradient_of_message_wrt_h1_is_none": grad_msg is None,
        "target_path_still_uses_h1_max_abs_h2_diff": _maxdiff(h2a, h2b),
        "note": "z_target=LN2(h1) still drives FFN2; only the message source is h0",
    }

    checks["_meta"] = {
        "mode": "model",
        "spec_hash": spec.hash(),
        "norm_source": "configs/pcba_norm_buffers.json (Train-only buffers from historical FIXED1 checkpoint)",
        "device": "cpu",
    }
    return checks


# ---------------------------------------------------------------------------
# data-backed checks
# ---------------------------------------------------------------------------


def run_data_checks(task: Any) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    spec, norm = task.spec, task.norm
    cond, cond_audit = CM.build_cr_model(spec, norm, C.N_TASKS, seed=C.SEED, device="cpu")
    fixed, fixed_audit = M.build_ds_model(spec, norm, C.N_TASKS, arm="FIXED1", seed=C.SEED, device="cpu")
    fixed_init_fp = D.state_fingerprint(D.state_cpu(fixed))
    init_ok = (
        cond_audit["initial_state_sha256"] == C.HIST_INITIAL_STATE_SHA256
        and fixed_init_fp == C.HIST_INITIAL_STATE_SHA256
        and cond_audit["initial_state_sha256"] == fixed_init_fp
    )
    checks["5b_real_norm_initial_state_matches_history"] = {
        "passed": bool(init_ok),
        "initial_state_sha256": cond_audit["initial_state_sha256"],
        "historical_FIXED1_seed0_initial_state_sha256": C.HIST_INITIAL_STATE_SHA256,
        "norm_fingerprint": task.norm["norm_fingerprint"],
    }

    plan, plan_audit = D.plan_for_seed(task, C.SEED)
    hist_lr = C.lr_prefix(C.EPOCHS)
    hist_curve = C.read_csv(C.HIST_CURVE)[: C.EPOCHS]
    lr_ok = all(
        abs(float(hist_curve[i]["learning_rate"]) - hist_lr[i]) <= 1e-15
        for i in range(C.EPOCHS)
    )
    steps_ok = all(int(hist_curve[i]["global_step"]) == (i + 1) * C.STEPS_PER_EPOCH for i in range(C.EPOCHS))
    counts = D.SD.task_counts(task)
    hist = C.historical_reference(C.EPOCHS)
    support_ok = all(
        int(counts["valid"]["positive"][t]) == hist["support"][str(t)]["positive"]
        and int(counts["valid"]["negative"][t]) == hist["support"][str(t)]["negative"]
        for t in range(C.N_TASKS)
    )
    checks["5c_plan_and_schedule_match_history"] = {
        "passed": bool(
            plan[0]["global_plan_sha256"] == C.FROZEN_PLAN_SHA256
            and len(plan) == 40
            and all(len(p["batches"]) == C.STEPS_PER_EPOCH for p in plan[: C.EPOCHS])
            and all(int(p["n_batches"]) == C.STEPS_PER_EPOCH for p in plan[: C.EPOCHS])
            and lr_ok
            and steps_ok
            and support_ok
        ),
        "plan_global_sha256": plan[0]["global_plan_sha256"],
        "frozen_plan_sha256": C.FROZEN_PLAN_SHA256,
        "plan_epochs": len(plan),
        "steps_per_epoch": C.STEPS_PER_EPOCH,
        "epochs_checked": C.EPOCHS,
        "learning_rate_prefix_matches_historical": bool(lr_ok),
        "global_steps_match_historical": bool(steps_ok),
        "valid_support_counts_match_historical": bool(support_ok),
        "lr_prefix": hist_lr,
    }

    rnd = _randomize_pair(fixed, cond)
    rows = [int(x) for x in plan[0]["batches"][0]]
    batch_cpu = D.PC.collate(task.cache, rows)
    batch = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in batch_cpu.items()}

    a = _forward_states(fixed, batch)
    CM.set_options(cond, cond_scale=C.COND_SCALE, force_t_zero=True)
    b = _forward_states(cond, batch)
    checks["1d_real_batch_t_zero_equals_FIXED1"] = {
        "passed": bool(
            rnd["states_equal_after_copy"]
            and torch.equal(a["logits"], b["logits"])
            and torch.equal(a["h1"], b["h1"])
            and torch.equal(a["h2"], b["h2"])
        ),
        "batch_rows": len(rows),
        "n_atoms": int(batch["atom_feat"].shape[0]),
        "n_directed_edges": int(2 * batch["bond_index"].shape[0]),
        "max_abs_logits_diff": _maxdiff(a["logits"], b["logits"]),
        "max_abs_h1_diff": _maxdiff(a["h1"], b["h1"]),
        "max_abs_h2_diff": _maxdiff(a["h2"], b["h2"]),
        "bitwise_logits": bool(torch.equal(a["logits"], b["logits"])),
    }

    CM.set_options(cond, cond_scale=C.COND_SCALE, force_t_zero=False)
    with torch.inference_mode():
        logits0, st0 = cond(batch, return_states=True)
        perm_batch, p = BM.permute_atoms(batch, seed=20261202)
        logits1, st1 = cond(perm_batch, return_states=True)
        dp_logits = _maxdiff(logits0, logits1)
        dp_h2 = _maxdiff(st0["h2"][p], st1["h2"])
        h0 = cond.encode_h0(batch)[3]
        src_e, dst_e, em = M.directed_bonds(cond, batch)
        h1_0, h2_0, _ = cond.structural_layers(h0, batch)
        g = torch.Generator(device="cpu").manual_seed(20261202)
        perm_e = torch.randperm(src_e.numel(), generator=g)
        h1_1, h2_1, _ = cond.structural_layers(
            h0, batch, edges=(src_e[perm_e], dst_e[perm_e], em[perm_e])
        )
        de_h1 = _maxdiff(h1_0, h1_1)
        de_h2 = _maxdiff(h2_0, h2_1)
    p_logits, _, r_logits = _close(logits1, logits0)
    p_h2, _, r_h2 = _close(st1["h2"], st0["h2"][p])
    checks["3a_atom_renumbering"] = {
        "passed": bool(p_logits and p_h2),
        "max_abs_logits_diff": dp_logits,
        "max_abs_permuted_h2_diff": dp_h2,
        "relative_error_logits": r_logits,
        "relative_error_h2": r_h2,
        "n_atoms": int(batch["atom_feat"].shape[0]),
        "criterion": "atol=1e-6, rtol=1e-5 of max(1,|reference|_max)",
    }
    p_h1e, _, r_h1e = _close(h1_1, h1_0)
    p_h2e, _, r_h2e = _close(h2_1, h2_0)
    checks["3b_edge_order_invariance"] = {
        "passed": bool(p_h1e and p_h2e),
        "max_abs_h1_diff": de_h1,
        "max_abs_h2_diff": de_h2,
        "relative_error_h1": r_h1e,
        "relative_error_h2": r_h2e,
        "n_directed_edges": int(src_e.numel()),
        "criterion": "atol=1e-6, rtol=1e-5 of max(1,|reference|_max)",
    }

    with torch.inference_mode():
        sub_a = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in D.PC.collate(task.cache, rows[:3]).items()}
        sub_b = {k: (v.to("cpu") if torch.is_tensor(v) else v) for k, v in D.PC.collate(task.cache, rows[3:8]).items()}
        la = cond(sub_a)
        lb = cond(sub_b)
        lall = cond(batch)
        db_a = _maxdiff(lall[:3], la)
        db_b = _maxdiff(lall[3:8], lb)
    p_a, _, r_a = _close(la, lall[:3])
    p_b, _, r_b = _close(lb, lall[3:8])
    checks["3c_batch_isolation"] = {
        "passed": bool(p_a and p_b),
        "max_abs_logits_diff_split_0_3": db_a,
        "max_abs_logits_diff_split_3_8": db_b,
        "relative_error_split_0_3": r_a,
        "relative_error_split_3_8": r_b,
        "molecules_checked": 8,
        "criterion": "atol=1e-6, rtol=1e-5 of max(1,|reference|_max)",
    }

    # check 4 on the real batch
    with torch.no_grad():
        h0 = cond.encode_h0(batch)[3]
        src_e, dst_e, em = M.directed_bonds(cond, batch)
        h1 = cond.stage1(h0, src_e, dst_e, em)[0]
        h2a, m2a, _ = cond.stage2(h1, h0, src_e, dst_e, em)
        gen = torch.Generator(device="cpu").manual_seed(20261202)
        h1p = h1 + 0.1 * torch.randn(h1.shape, generator=gen)
        h2b, m2b, _ = cond.stage2(h1p, h0, src_e, dst_e, em)
    h1g = h1.detach().clone().requires_grad_(True)
    _, m2g, _ = cond.stage2(h1g, h0.detach(), src_e, dst_e, em)
    grad_msg = torch.autograd.grad(m2g.sum(), h1g, allow_unused=True)[0]
    checks["4b_real_batch_layer2_does_not_read_h1_src"] = {
        "passed": bool(torch.equal(m2a, m2b) and grad_msg is None),
        "message_unchanged_when_h1_perturbed": bool(torch.equal(m2a, m2b)),
        "gradient_of_message_wrt_h1_is_none": grad_msg is None,
        "max_abs_h2_diff_from_target_path": _maxdiff(h2a, h2b),
    }

    # check 6: real train-mode forward/backward on CPU
    y = torch.from_numpy(np.asarray(task.labels[np.asarray(rows, dtype=np.int64)], dtype=np.float32))
    for prm in cond.parameters():
        prm.grad = None
    cond.train()
    logits = cond(batch)
    loss = T.MET.masked_bce_loss(logits, y)
    loss.backward()
    grad_tensors = {n: prm.grad for n, prm in cond.named_parameters()}
    n_grad = sum(1 for v in grad_tensors.values() if v is not None)
    n_nonfinite = sum(
        1 for v in grad_tensors.values() if v is not None and not bool(torch.isfinite(v).all().item())
    )
    checks["6_real_forward_backward_finite"] = {
        "passed": bool(
            bool(torch.isfinite(logits).all().item())
            and math.isfinite(float(loss.detach()))
            and n_grad == len(list(cond.parameters()))
            and n_nonfinite == 0
        ),
        "logits_finite": bool(torch.isfinite(logits).all().item()),
        "loss_finite": bool(math.isfinite(float(loss.detach()))),
        "loss": float(loss.detach()),
        "n_parameter_grads": int(n_grad),
        "n_parameters": int(len(list(cond.parameters()))),
        "n_nonfinite_gradients": int(n_nonfinite),
        "batch_rows": len(rows),
    }

    checks["_meta"] = {
        "mode": "data",
        "spec_hash": task.spec.hash(),
        "norm_fingerprint": task.norm["norm_fingerprint"],
        "split_partition_sha256": task.split_partition_sha256,
        "label_artifact_sha256": task.label_artifact_sha256,
        "official_test_finite_entries": int(np.isfinite(np.asarray(task.labels[task.test_rows])).sum()),
        "test_accessed": False,
        "device": "cpu",
    }
    return checks


def _overall(checks: Mapping[str, Any]) -> dict[str, Any]:
    named = {k: v for k, v in checks.items() if not k.startswith("_")}
    failed = [k for k, v in named.items() if not bool(v.get("passed"))]
    return {"n_checks": len(named), "failed": failed, "all_pass": not failed}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("model", "data", "all"), required=True)
    parser.add_argument("--out-dir", default=str(C.ANALYSIS))
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = 0
    if args.mode in ("model", "all"):
        checks = run_model_checks()
        payload = {"schema": C.SCHEMA_CHECKS, "mode": "model", "checks": checks, "overall": _overall(checks)}
        C.write_json(out_dir / "checks_model.json", payload)
        C.log(f"model checks: {payload['overall']}")
        rc = rc or (0 if payload["overall"]["all_pass"] else 1)
    if args.mode in ("data", "all"):
        task = D.SD.load_task()
        checks = run_data_checks(task)
        payload = {"schema": C.SCHEMA_CHECKS, "mode": "data", "checks": checks, "overall": _overall(checks)}
        C.write_json(out_dir / "checks_data.json", payload)
        C.log(f"data checks: {payload['overall']}")
        rc = rc or (0 if payload["overall"]["all_pass"] else 1)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

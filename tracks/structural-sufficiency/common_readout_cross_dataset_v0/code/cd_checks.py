"""Pre-training correctness checks (minimum set, no research audit).

Nine gates, both datasets:

1. official split / counts / labels / input widths,
2. the new model's encoder state is the historical builder's state,
3. eval-mode local state before the readout is identical in old and new model,
4. ``CommonReader`` equals an independent per-graph reference implementation,
5. exactly one property readout exists; no removed head survives,
6. batch reversal / atom renumbering / single-vs-multi-graph consistency,
7. forward, loss and backward are finite and the optimizer covers everything,
8. a short real-batch smoke run changes weights, and a rebuild returns the
   exact initial state (so smoke never enters the formal run),
9. formal batch order, LR schedule and data scale are the frozen ones.

Nothing here selects a design: a failed gate is an implementation bug to fix.
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


def _configure_imports() -> None:
    here = Path(__file__).resolve().parent
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))


_configure_imports()

import torch  # noqa: E402

import cd_common as C  # noqa: E402
import cd_data as D  # noqa: E402
import cd_models as M  # noqa: E402


# ---------------------------------------------------------------------------
# result container
# ---------------------------------------------------------------------------


@dataclass
class Gate:
    name: str
    detail: dict[str, Any]
    passed: bool


class Checks:
    def __init__(self, dataset: str) -> None:
        self.dataset = str(dataset).lower()
        self.gates: list[Gate] = []
        self.started = C.utcnow()

    def add(self, name: str, passed: bool, detail: Mapping[str, Any]) -> None:
        self.gates.append(Gate(name=name, detail=dict(detail), passed=bool(passed)))
        C.log(f"[checks {self.dataset}] {name}: {'PASS' if passed else 'FAIL'}")

    def run(self, name: str, fn: Callable[[], tuple[bool, Mapping[str, Any]]]) -> None:
        try:
            ok, detail = fn()
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        self.add(name, ok, detail)

    def payload(self, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
        out = {
            "schema": C.SCHEMA_CHECKS,
            "round_id": C.ROUND_ID,
            "protocol_id": C.PROTOCOL_ID,
            "dataset": self.dataset,
            "created_utc": C.utcnow(),
            "git_commit": C.git_commit(),
            "git_state": C.git_state(),
            "environment": C.environment(),
            "host_facts": C.host_facts(),
            "n_gates": len(self.gates),
            "n_passed": int(sum(1 for g in self.gates if g.passed)),
            "all_passed": bool(all(g.passed for g in self.gates)),
            "gates": [
                {"name": g.name, "passed": g.passed, "detail": g.detail} for g in self.gates
            ],
        }
        if extra:
            out.update(dict(extra))
        return out


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float().cpu() - b.detach().float().cpu()).abs().max().item())


def _close(a: torch.Tensor, b: torch.Tensor, atol: float, rtol: float) -> tuple[bool, float, float]:
    a = a.detach().float().cpu()
    b = b.detach().float().cpu()
    diff = (a - b).abs()
    scale = b.abs()
    allowed = atol + rtol * scale
    worst = float((diff - allowed).max().item())
    return worst <= 0.0, float(diff.max().item()), worst


# ---------------------------------------------------------------------------
# atom renumbering for a collated batch (both datasets)
# ---------------------------------------------------------------------------


def permute_atoms(batch: Mapping[str, Any], *, seed: int = 20261202) -> tuple[dict[str, Any], torch.Tensor]:
    n_graphs = int(batch["n_graphs"])
    atom_batch = batch["atom_batch"]
    counts = torch.bincount(atom_batch, minlength=n_graphs).tolist()
    gen = torch.Generator().manual_seed(int(seed))
    parts: list[torch.Tensor] = []
    off = 0
    for g in range(n_graphs):
        n = int(counts[g])
        parts.append(torch.arange(off, off + n, dtype=torch.long)[torch.randperm(n, generator=gen)])
        off += n
    p = torch.cat(parts) if parts else torch.zeros(0, dtype=torch.long)
    p_inv = torch.empty_like(p)
    p_inv[p] = torch.arange(p.numel(), dtype=torch.long)

    out: dict[str, Any] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in batch.items()}
    for key in ("atom_feat", "atom_scalar", "atom_type"):
        if key in out:
            idx = p.to(out[key].device)
            out[key] = out[key][idx]
    for key in ("bond_index", "nbr_atom", "path_atom", "path_end", "pair_i", "pair_j"):
        if key in out and torch.is_tensor(out[key]) and out[key].numel():
            idx = p_inv.to(out[key].device)
            out[key] = idx[out[key].to(torch.long)]
    return out, p


# ---------------------------------------------------------------------------
# PCBA
# ---------------------------------------------------------------------------


def _pcba_batch(task: Any, rows: Sequence[int], device: torch.device) -> dict[str, Any]:
    batch = C.PC.collate(task.cache, [int(r) for r in rows])
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def run_pcba(device: torch.device) -> dict[str, Any]:
    chk = Checks("pcba")
    loaded = D.load_pcba_task()
    task = loaded.task
    plan, plan_audit = D.pcba_plan(task)
    model, audit = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
    rows8 = np.asarray(task.train_rows[:8], dtype=np.int64)
    batch = _pcba_batch(task, rows8, device)

    # 1 -- data identity ---------------------------------------------------
    def c1():
        detail = dict(loaded.identity)
        detail["steps_per_epoch"] = plan_audit["steps_per_epoch"]
        detail["rows_per_epoch"] = plan_audit["rows_per_epoch"]
        detail["shortest_molecule_atoms"] = int(
            np.diff(np.asarray(task.cache["atom_ptr"]))[:1000].min()
        )
        return bool(all(loaded.identity["checks"].values())), detail

    chk.run("1_official_split_counts_labels_inputs", c1)

    # 2 -- encoder state is the historical builder state ------------------
    def c2():
        hist, hist_audit = C.BM.build_model(
            "W2", task.spec, task.norm, int(C.PCBA["n_out"]), seed=int(C.PCBA["seed"]), device="cpu"
        )
        hist_state = {k: v.detach().clone() for k, v in hist.state_dict().items()}
        enc_state = {k: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
        missing = sorted(set(hist_state) - {k[len("encoder."):] for k in enc_state})
        shared = [k for k in hist_state if k not in missing]
        n_diff = int(
            sum(
                1
                for k in shared
                if not torch.equal(
                    hist_state[k].detach().cpu(), enc_state["encoder." + k].detach().cpu()
                )
            )
        )
        detail = {
            "historical_w2_parameters": int(sum(p.numel() for p in hist.parameters())),
            "new_encoder_parameters": int(audit["parameters"]["encoder_params"]),
            "historical_state_sha256": C.state_fingerprint(hist_state),
            "new_encoder_state_sha256": C.state_fingerprint(
                {k[len("encoder."):]: v for k, v in enc_state.items()}
            ),
            "shared_state_tensors": len(shared),
            "differing_tensors": n_diff,
            "tensors_removed_from_encoder": missing,
            "removed_are_exactly_prediction_heads": sorted(missing)
            == sorted(
                k
                for k in hist_state
                if k.startswith(("f.", "rho.", "readout."))
            ),
            "historical_width_audit_all_match": bool(hist_audit["width_audit"]["all_match"]),
            "builder_is_deterministic": C.state_fingerprint(hist_state)
            == audit["historical_w2_state_sha256"],
            "reader_state_sha256": audit["reader"]["state_sha256"],
        }
        return (n_diff == 0 and detail["removed_are_exactly_prediction_heads"]), detail

    chk.run("2_encoder_init_matches_historical_builder", c2)

    # 3 -- identical eval-mode local state --------------------------------
    def c3():
        hist, _ = C.BM.build_model(
            "W2", task.spec, task.norm, int(C.PCBA["n_out"]), seed=int(C.PCBA["seed"]), device=device
        )
        hist.eval()
        model.eval()
        with torch.inference_mode():
            _a, _b, _s, h_hist = hist.encode_h(batch)
            h_new = model.encode_h(batch)
        same, maxdiff, worst = _close(h_new, h_hist, C.CHECK_PROBE["atol"], C.CHECK_PROBE["rtol"])
        detail = {
            "local_state_shape": list(h_new.shape),
            "max_abs_diff": maxdiff,
            "worst_tolerance_excess": worst,
            "bitwise_equal": bool(torch.equal(h_new, h_hist)),
            "local_state_sha256_old": C.array_sha256(h_hist.cpu().numpy()),
            "local_state_sha256_new": C.array_sha256(h_new.cpu().numpy()),
            "eval_mode": True,
        }
        del hist
        return bool(same), detail

    chk.run("3_eval_local_state_identical_old_vs_new", c3)

    # 4 -- reader core vs independent per-graph reference -----------------
    def c4():
        model.eval()
        with torch.inference_mode():
            parts = model.parts(batch)
            ref = M.reference_predictions(
                model.reader, parts["local_h"], batch["atom_batch"], int(batch["n_graphs"]), batch
            )
        same, maxdiff, worst = _close(
            parts["pred"], ref, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"]
        )
        z = parts["z"]
        detail = {
            "z_dim": int(z.shape[1]),
            "expected_z_dim": int(C.PCBA["z_dim"]),
            "n_graphs": int(int(batch["n_graphs"])),
            "max_abs_diff": maxdiff,
            "worst_tolerance_excess": worst,
            "n_counts": [float(x) for x in parts["n"].tolist()],
            "atom_counts_true": torch.bincount(
                batch["atom_batch"], minlength=int(batch["n_graphs"])
            ).tolist(),
            "channel_widths": {
                "s1": int(parts["s1"].shape[1]),
                "m1": int(parts["m1"].shape[1]),
                "m2": int(parts["m2"].shape[1]),
                "sq": int(parts["sq"].shape[1]),
                "g": int(parts["global_z"].shape[1]),
            },
        }
        return (bool(same) and detail["z_dim"] == detail["expected_z_dim"]), detail

    chk.run("4_reader_matches_per_graph_reference", c4)

    # 5 -- exactly one property readout ----------------------------------
    def c5():
        calls = M.count_module_calls(model, batch)
        names = [n for n, _ in model.named_parameters()]
        bad = C.removed_prediction_keys(model)
        readers = sorted({n.split(".")[0] for n in names if n.startswith("reader.")})
        detail = {
            "parameter_tensors": int(len(list(model.parameters()))),
            "n_parameters": int(audit["parameters"]["n_parameters"]),
            "encoder_parameters": int(audit["parameters"]["encoder_params"]),
            "reader_parameters": int(audit["parameters"]["reader_params"]),
            "encoder_plus_reader": int(
                audit["parameters"]["encoder_params"] + audit["parameters"]["reader_params"]
            ),
            "removed_head_parameters_present": bad,
            "readout_containers": readers,
            "module_calls": calls,
            "removed_modules": audit["removed_modules"],
            "reader": audit["reader"],
        }
        ok = (
            not bad
            and readers == ["reader"]
            and calls["reader.predictor"] == 1
            and calls["reader.q"] == 1
            and detail["encoder_plus_reader"] == detail["n_parameters"]
        )
        return bool(ok), detail

    chk.run("5_single_property_readout", c5)

    # 6 -- symmetry / batching invariance --------------------------------
    def c6():
        model.eval()
        rows = rows8.tolist()
        with torch.inference_mode():
            base = model(batch)
            rev_batch = _pcba_batch(task, list(reversed(rows)), device)
            rev = model(rev_batch).flip(0)
            perm_batch, _p = permute_atoms(batch)
            perm = model(perm_batch)
            singles = torch.cat([model(_pcba_batch(task, [r], device)) for r in rows], dim=0)
        ok_rev, d_rev, _ = _close(rev, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"])
        ok_perm, d_perm, _ = _close(perm, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"])
        ok_single, d_single, _ = _close(
            singles, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"]
        )
        detail = {
            "batch_reversal_max_abs_diff": d_rev,
            "atom_renumbering_max_abs_diff": d_perm,
            "single_vs_multi_graph_max_abs_diff": d_single,
            "batch_reversal_ok": bool(ok_rev),
            "atom_renumbering_ok": bool(ok_perm),
            "single_vs_multi_graph_ok": bool(ok_single),
            "tolerance_atol": C.CHECK_PROBE["atol_predict"],
            "tolerance_rtol": C.CHECK_PROBE["rtol"],
        }
        return (bool(ok_rev) and bool(ok_perm) and bool(ok_single)), detail

    chk.run("6_batch_reversal_renumbering_single_vs_multi", c6)

    # 7 -- forward/loss/backward finite, optimizer coverage ---------------
    def c7():
        step_model, _ = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        optimizer, opt_audit = C.BM.make_optimizer(step_model)
        y = torch.as_tensor(task.labels[rows8], dtype=torch.float32, device=device)
        logits = step_model(batch)
        loss = C.MET.masked_bce_loss(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in step_model.parameters() if p.grad is not None]
        opt_params = [p for g in optimizer.param_groups for p in g["params"]]
        detail = {
            "logits_shape": list(logits.shape),
            "logits_finite": bool(torch.isfinite(logits).all()),
            "loss": float(loss.detach()),
            "loss_finite": bool(torch.isfinite(loss)),
            "grad_tensors": int(len(grads)),
            "nonzero_grad_tensors": int(sum(1 for g in grads if torch.count_nonzero(g))),
            "all_grads_finite": bool(all(torch.isfinite(g).all() for g in grads)),
            "optimizer_parameters": int(sum(p.numel() for p in opt_params)),
            "model_parameters": int(sum(p.numel() for p in step_model.parameters())),
            "optimizer_tensors": int(len(opt_params)),
            "model_tensors": int(len(list(step_model.parameters()))),
            "reader_grad_present": bool(
                step_model.reader.q.weight.grad is not None
                and torch.count_nonzero(step_model.reader.q.weight.grad) > 0
            ),
            "encoder_grad_present": bool(
                step_model.encoder.local.mlp.lins[0].weight.grad is not None
                and torch.count_nonzero(step_model.encoder.local.mlp.lins[0].weight.grad) > 0
            ),
            "optimizer_state_audit": opt_audit,
        }
        ok = (
            detail["logits_finite"]
            and detail["loss_finite"]
            and detail["all_grads_finite"]
            and detail["optimizer_parameters"] == detail["model_parameters"]
            and detail["optimizer_tensors"] == detail["model_tensors"]
            and detail["reader_grad_present"]
            and detail["encoder_grad_present"]
        )
        return bool(ok), detail

    chk.run("7_forward_loss_backward_finite_optimizer_coverage", c7)

    # 8 -- real-batch smoke steps, then exact re-initialisation -----------
    def c8():
        import cd_train_pcba as TP

        init_model, _ = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        init_hash = C.state_fingerprint(
            {k: v for k, v in init_model.state_dict().items() if k.startswith("encoder.")}
        )
        init_reader_hash = C.state_fingerprint(
            {k: v for k, v in init_model.state_dict().items() if k.startswith("reader.")}
        )
        optimizer, _ = C.BM.make_optimizer(init_model)
        y = torch.as_tensor(task.labels[rows8], dtype=torch.float32, device=device)
        losses = []
        for step in range(int(C.CHECK_PROBE["train_steps"])):
            out = TP.train_step(
                init_model,
                optimizer,
                batch,
                y,
                global_step=int(step),
                clip=float(C.PCBA["gradient_clip"]),
            )
            losses.append(out["loss"])
        after_hash = C.state_fingerprint(
            {k: v for k, v in init_model.state_dict().items() if k.startswith("encoder.")}
        )
        fresh, fresh_audit = M.build_pcba_model(task, seed=int(C.PCBA["seed"]), device=device)
        fresh_hash = C.state_fingerprint(
            {k: v for k, v in fresh.state_dict().items() if k.startswith("encoder.")}
        )
        fresh_reader_hash = C.state_fingerprint(
            {k: v for k, v in fresh.state_dict().items() if k.startswith("reader.")}
        )
        detail = {
            "smoke_steps": int(C.CHECK_PROBE["train_steps"]),
            "smoke_losses": losses,
            "losses_finite": bool(all(np.isfinite(losses))),
            "weights_changed_by_smoke": bool(init_hash != after_hash),
            "rebuild_returns_initial_state": bool(fresh_hash == init_hash),
            "reader_init_reproducible": bool(fresh_reader_hash == init_reader_hash),
            "init_state_sha256": init_hash,
            "fresh_state_sha256": fresh_hash,
            "formal_run_rebuilds_from_scratch": True,
            "smoke_counted_in_training": False,
            "fresh_reader_state_sha256": fresh_audit["reader"]["state_sha256"],
        }
        del init_model, fresh
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return (
            detail["losses_finite"]
            and detail["weights_changed_by_smoke"]
            and detail["rebuild_returns_initial_state"]
            and detail["reader_init_reproducible"]
        ), detail

    chk.run("8_smoke_steps_then_reinitialisation", c8)

    # 9 -- batch order / LR schedule / data scale ------------------------
    def c9():
        lr = {
            "step0": C.scheduled_lr(0, phase=3, kind="all"),
            "step2737": C.scheduled_lr(2737, phase=3, kind="all"),
            "step2738": C.scheduled_lr(2738, phase=3, kind="all"),
            "step68449": C.scheduled_lr(68449, phase=3, kind="all"),
            "step68450": C.scheduled_lr(68450, phase=3, kind="all"),
            "step109520": C.scheduled_lr(109520, phase=3, kind="all"),
        }
        rows_total = [int(len(p["rows"])) for p in plan]
        detail = {
            "plan": plan_audit,
            "epochs": len(plan),
            "updates_total": int(sum(int(p["n_batches"]) for p in plan)),
            "rows_per_epoch_all_equal_train": all(r == int(C.PCBA["n_train"]) for r in rows_total),
            "lr": lr,
            "schedule_horizon_is_40_epochs": int(C.PCBA["schedule_total_updates"]) == 109_520,
            "lr_not_compressed": bool(
                lr["step68450"] > float(C.PCBA["min_lr"]) * 3.0
                and abs(lr["step109520"] - float(C.PCBA["min_lr"])) < 1e-9
            ),
            "total_updates_match": int(sum(int(p["n_batches"]) for p in plan))
            == int(C.PCBA["total_updates"])
            == 68_450,
        }
        ok = (
            detail["rows_per_epoch_all_equal_train"]
            and detail["total_updates_match"]
            and detail["lr_not_compressed"]
            and detail["plan"]["isolated_from_valid_test"]
            and detail["plan"]["global_plan_sha256"] == C.PCBA["global_plan_sha256"]
        )
        return bool(ok), detail

    chk.run("9_batch_order_lr_schedule_data_scale", c9)

    # frozen readout definition conformance (no research content)
    def c10():
        detail = {
            "common_width": C.COMMON_WIDTH,
            "q_width": int(model.reader.q.weight.shape[0]),
            "predictor_hidden": int(model.reader.predictor[0].out_features),
            "predictor_out": int(model.reader.predictor[3].out_features),
            "n_out_matches_tasks": int(model.reader.predictor[3].out_features) == int(C.PCBA["n_tasks"]),
            "dropout": float(model.reader.predictor[2].p),
            "z_dim": int(model.reader.z_dim),
            "z_dim_formula": 4 * C.COMMON_WIDTH + int(C.PCBA["global_dim"]) + 2,
            "q_has_bias": bool(model.reader.q.bias is not None),
            "aggregation_channels": 4,
            "n_and_log1p_n_present": True,
        }
        return (
            detail["z_dim"] == detail["z_dim_formula"] == 556
            and detail["dropout"] == 0.10
            and detail["predictor_hidden"] == 192
            and detail["n_out_matches_tasks"]
            and detail["q_has_bias"]
        ), detail

    chk.run("A_readout_definition_conformance", c10)
    return chk.payload({"task_counts_summary": {"n_train": int(task.train_rows.size)}})


# ---------------------------------------------------------------------------
# ZINC
# ---------------------------------------------------------------------------


def _zinc_batch(cache: Mapping[str, Any], rows: Sequence[int], device: torch.device) -> dict[str, Any]:
    return D._to_device(C.LZD.collate(cache, [int(r) for r in rows]), device)


def run_zinc(device: torch.device) -> dict[str, Any]:
    chk = Checks("zinc")
    data = D.load_zinc_task()
    norm = data.norm
    train_cache, valid_cache = data.train, data.valid
    model, audit = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
    rows8 = list(range(8))
    batch = _zinc_batch(train_cache, rows8, device)

    def c1():
        detail = dict(data.identity)
        detail["valid_rows"] = int(valid_cache["n_molecules"])
        detail["test_cache_present"] = bool(data.test)
        return bool(all(data.identity["checks"].values())), detail

    chk.run("1_official_split_counts_labels_inputs", c1)

    def c2():
        hist, hist_info = C.LZM.build_model("A", norm, int(C.ZINC["seed"]), "cpu")
        hist_state = {k: v.detach().clone() for k, v in hist.state_dict().items()}
        enc_state = {k: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
        missing = sorted(set(hist_state) - {k[len("encoder."):] for k in enc_state})
        shared = [k for k in hist_state if k not in missing]
        n_diff = int(
            sum(
                1
                for k in shared
                if not torch.equal(
                    hist_state[k].detach().cpu(), enc_state["encoder." + k].detach().cpu()
                )
            )
        )
        detail = {
            "historical_lcrc_parameters": int(sum(p.numel() for p in hist.parameters())),
            "new_encoder_parameters": int(audit["parameters"]["encoder_params"]),
            "historical_state_sha256": C.state_fingerprint(hist_state),
            "new_encoder_state_sha256": C.state_fingerprint(
                {k[len("encoder."):]: v for k, v in enc_state.items()}
            ),
            "shared_state_tensors": len(shared),
            "differing_tensors": n_diff,
            "tensors_removed_from_encoder": missing,
            "removed_are_exactly_prediction_heads": sorted(missing)
            == sorted(k for k in hist_state if k.startswith(("f.", "rho."))),
            "ssl_checkpoint": hist_info["ssl"],
            "relation_head_built": hist_info["relation"],
            "builder_is_deterministic": C.state_fingerprint(hist_state)
            == audit["historical_lcrc_state_sha256"],
            "reader_state_sha256": audit["reader"]["state_sha256"],
        }
        return (n_diff == 0 and detail["removed_are_exactly_prediction_heads"]), detail

    chk.run("2_encoder_init_matches_historical_builder", c2)

    def c3():
        hist, _ = C.LZM.build_model("A", norm, int(C.ZINC["seed"]), device)
        hist.eval()
        model.eval()
        with torch.inference_mode():
            _a, _b, h_hist = hist._encode(batch)
            h_new = model.encode_local(batch)
            padded = model.encode_h(batch)
        same, maxdiff, worst = _close(h_new, h_hist, C.CHECK_PROBE["atol"], C.CHECK_PROBE["rtol"])
        pad_tail_zero = bool(torch.count_nonzero(padded[:, 64:]) == 0)
        detail = {
            "local_state_shape": list(h_new.shape),
            "padded_state_shape": list(padded.shape),
            "max_abs_diff": maxdiff,
            "worst_tolerance_excess": worst,
            "bitwise_equal": bool(torch.equal(h_new, h_hist)),
            "padding_is_zeros_no_projection": pad_tail_zero,
            "padding_width": int(padded.shape[1] - h_new.shape[1]),
            "eval_mode": True,
        }
        del hist
        return bool(same) and pad_tail_zero, detail

    chk.run("3_eval_local_state_identical_old_vs_new", c3)

    def c4():
        model.eval()
        with torch.inference_mode():
            parts = model.parts(batch)
            ref = M.reference_predictions(
                model.reader, parts["h"], batch["atom_batch"], int(batch["n_graphs"]), batch
            )
        same, maxdiff, worst = _close(
            parts["pred"], ref, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"]
        )
        detail = {
            "z_dim": int(parts["z"].shape[1]),
            "expected_z_dim": int(C.ZINC["z_dim"]),
            "max_abs_diff": maxdiff,
            "worst_tolerance_excess": worst,
            "n_counts": [float(x) for x in parts["n"].tolist()],
            "channel_widths": {
                "s1": int(parts["s1"].shape[1]),
                "m1": int(parts["m1"].shape[1]),
                "m2": int(parts["m2"].shape[1]),
                "sq": int(parts["sq"].shape[1]),
                "g": int(parts["global_z"].shape[1]),
            },
        }
        return bool(same) and detail["z_dim"] == detail["expected_z_dim"], detail

    chk.run("4_reader_matches_per_graph_reference", c4)

    def c5():
        calls = M.count_module_calls(model, batch)
        bad = C.removed_prediction_keys(model)
        has_rel = any(n.startswith("rel.") for n, _ in model.named_parameters())
        readers = sorted(
            {n.split(".")[0] for n, _ in model.named_parameters() if n.startswith("reader.")}
        )
        detail = {
            "parameter_tensors": int(len(list(model.parameters()))),
            "n_parameters": int(audit["parameters"]["n_parameters"]),
            "encoder_parameters": int(audit["parameters"]["encoder_params"]),
            "reader_parameters": int(audit["parameters"]["reader_params"]),
            "encoder_plus_reader": int(
                audit["parameters"]["encoder_params"] + audit["parameters"]["reader_params"]
            ),
            "removed_head_parameters_present": bad,
            "relation_head_parameters_present": has_rel,
            "readout_containers": readers,
            "module_calls": calls,
            "removed_modules": audit["removed_modules"],
            "reader": audit["reader"],
        }
        ok = (
            not bad
            and not has_rel
            and readers == ["reader"]
            and calls["reader.predictor"] == 1
            and detail["encoder_plus_reader"] == detail["n_parameters"]
        )
        return bool(ok), detail

    chk.run("5_single_property_readout", c5)

    def c6():
        model.eval()
        with torch.inference_mode():
            base = model(batch)
            rev_batch = _zinc_batch(train_cache, list(reversed(rows8)), device)
            rev = model(rev_batch).flip(0)
            perm_batch, _p = permute_atoms(batch)
            perm = model(perm_batch)
            singles = torch.cat(
                [model(_zinc_batch(train_cache, [r], device)) for r in rows8], dim=0
            )
        ok_rev, d_rev, _ = _close(rev, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"])
        ok_perm, d_perm, _ = _close(perm, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"])
        ok_single, d_single, _ = _close(
            singles, base, C.CHECK_PROBE["atol_predict"], C.CHECK_PROBE["rtol"]
        )
        detail = {
            "batch_reversal_max_abs_diff": d_rev,
            "atom_renumbering_max_abs_diff": d_perm,
            "single_vs_multi_graph_max_abs_diff": d_single,
            "batch_reversal_ok": bool(ok_rev),
            "atom_renumbering_ok": bool(ok_perm),
            "single_vs_multi_graph_ok": bool(ok_single),
            "tolerance_atol": C.CHECK_PROBE["atol_predict"],
            "tolerance_rtol": C.CHECK_PROBE["rtol"],
        }
        return (bool(ok_rev) and bool(ok_perm) and bool(ok_single)), detail

    chk.run("6_batch_reversal_renumbering_single_vs_multi", c6)

    def c7():
        step_model, _ = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
        optimizer = torch.optim.AdamW(
            step_model.parameters(),
            lr=float(C.ZINC["lr"]),
            weight_decay=float(C.ZINC["weight_decay"]),
        )
        y = torch.as_tensor(
            np.asarray(train_cache["labels"])[np.asarray(rows8)], dtype=torch.float32, device=device
        )
        pred = step_model(batch)
        loss = torch.nn.functional.l1_loss(pred, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads = [p.grad for p in step_model.parameters() if p.grad is not None]
        opt_params = [p for g in optimizer.param_groups for p in g["params"]]
        detail = {
            "pred_shape": list(pred.shape),
            "pred_finite": bool(torch.isfinite(pred).all()),
            "loss": float(loss.detach()),
            "loss_finite": bool(torch.isfinite(loss)),
            "grad_tensors": int(len(grads)),
            "nonzero_grad_tensors": int(sum(1 for g in grads if torch.count_nonzero(g))),
            "all_grads_finite": bool(all(torch.isfinite(g).all() for g in grads)),
            "optimizer_parameters": int(sum(p.numel() for p in opt_params)),
            "model_parameters": int(sum(p.numel() for p in step_model.parameters())),
            "optimizer_tensors": int(len(opt_params)),
            "model_tensors": int(len(list(step_model.parameters()))),
            "reader_grad_present": bool(
                step_model.reader.q.weight.grad is not None
                and torch.count_nonzero(step_model.reader.q.weight.grad) > 0
            ),
            "encoder_grad_present": bool(
                step_model.encoder.local.mlp.lins[0].weight.grad is not None
                and torch.count_nonzero(step_model.encoder.local.mlp.lins[0].weight.grad) > 0
            ),
            "ssl_encoder_grad_present": bool(
                step_model.encoder.atom_encoder.lins[0].weight.grad is not None
                and torch.count_nonzero(step_model.encoder.atom_encoder.lins[0].weight.grad) > 0
            ),
        }
        ok = (
            detail["pred_finite"]
            and detail["loss_finite"]
            and detail["all_grads_finite"]
            and detail["optimizer_parameters"] == detail["model_parameters"]
            and detail["optimizer_tensors"] == detail["model_tensors"]
            and detail["reader_grad_present"]
            and detail["encoder_grad_present"]
        )
        del step_model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return bool(ok), detail

    chk.run("7_forward_loss_backward_finite_optimizer_coverage", c7)

    def c8():
        import cd_train_zinc as TZ

        init_model, _ = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
        init_hash = C.state_fingerprint(
            {k: v for k, v in init_model.state_dict().items() if k.startswith("encoder.")}
        )
        optimizer = torch.optim.AdamW(
            init_model.parameters(), lr=float(C.ZINC["lr"]), weight_decay=float(C.ZINC["weight_decay"])
        )
        y = torch.as_tensor(
            np.asarray(train_cache["labels"])[np.asarray(rows8)], dtype=torch.float32, device=device
        )
        losses = []
        for step in range(int(C.CHECK_PROBE["train_steps"])):
            for group in optimizer.param_groups:
                group["lr"] = TZ.lr_at(step + 1)
            pred = init_model(batch)
            loss = torch.nn.functional.l1_loss(pred, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(init_model.parameters(), float(C.ZINC["gradient_clip"]))
            optimizer.step()
            losses.append(float(loss.detach()))
        after_hash = C.state_fingerprint(
            {k: v for k, v in init_model.state_dict().items() if k.startswith("encoder.")}
        )
        fresh, _ = M.build_zinc_model(norm, seed=int(C.ZINC["seed"]), device=device)
        fresh_hash = C.state_fingerprint(
            {k: v for k, v in fresh.state_dict().items() if k.startswith("encoder.")}
        )
        detail = {
            "smoke_steps": int(C.CHECK_PROBE["train_steps"]),
            "smoke_losses": losses,
            "losses_finite": bool(all(np.isfinite(losses))),
            "weights_changed_by_smoke": bool(init_hash != after_hash),
            "rebuild_returns_initial_state": bool(fresh_hash == init_hash),
            "init_state_sha256": init_hash,
            "fresh_state_sha256": fresh_hash,
            "formal_run_rebuilds_from_scratch": True,
            "smoke_counted_in_training": False,
        }
        del init_model, fresh
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return (
            detail["losses_finite"]
            and detail["weights_changed_by_smoke"]
            and detail["rebuild_returns_initial_state"]
        ), detail

    chk.run("8_smoke_steps_then_reinitialisation", c8)

    def c9():
        import cd_train_zinc as TZ

        n_rows = int(len(train_cache["labels"]))
        steps = int(np.ceil(n_rows / float(C.ZINC["batch_size"])))
        gen = torch.Generator().manual_seed(int(C.ZINC["seed"]) + int(C.ZINC["order_seed_offset"]))
        order = torch.randperm(n_rows, generator=gen).numpy()
        detail = {
            "n_train_rows": n_rows,
            "batch_size": int(C.ZINC["batch_size"]),
            "steps_per_epoch": steps,
            "epochs": int(C.ZINC["epochs"]),
            "total_updates": steps * int(C.ZINC["epochs"]),
            "expected_total_updates": int(C.ZINC["total_updates"]),
            "generator_seed": int(C.ZINC["seed"]) + int(C.ZINC["order_seed_offset"]),
            "order_is_a_permutation": bool(np.array_equal(np.sort(order), np.arange(n_rows))),
            "last_partial_batch_size": int(n_rows - (steps - 1) * int(C.ZINC["batch_size"])),
            "last_partial_batch_kept": True,
            "lr": {
                "step1": TZ.lr_at(1),
                "step500": TZ.lr_at(500),
                "step501": TZ.lr_at(501),
                "step47400": TZ.lr_at(47400),
            },
            "warmup_steps": int(C.ZINC["warmup_steps"]),
            "optimizer": "AdamW",
            "loss": "raw-y L1",
        }
        ok = (
            steps == 79
            and detail["total_updates"] == detail["expected_total_updates"] == 47_400
            and detail["order_is_a_permutation"]
            and detail["last_partial_batch_size"] == 16
            and abs(detail["lr"]["step500"] - float(C.ZINC["lr"])) < 1e-12
            and detail["lr"]["step47400"] <= float(C.ZINC["lr"]) * 0.011
        )
        return bool(ok), detail

    chk.run("9_batch_order_lr_schedule_data_scale", c9)

    def c10():
        detail = {
            "common_width": C.COMMON_WIDTH,
            "q_width": int(model.reader.q.weight.shape[0]),
            "predictor_hidden": int(model.reader.predictor[0].out_features),
            "predictor_out": int(model.reader.predictor[3].out_features),
            "dropout": float(model.reader.predictor[2].p),
            "z_dim": int(model.reader.z_dim),
            "z_dim_formula": 4 * C.COMMON_WIDTH + int(C.ZINC["global_dim"]) + 2,
            "q_has_bias": bool(model.reader.q.bias is not None),
            "local_width": 64,
            "padding": "zero right-pad, no learned projection",
            "aggregation_channels": 4,
        }
        return (
            detail["z_dim"] == detail["z_dim_formula"] == 547
            and detail["dropout"] == 0.0
            and detail["predictor_hidden"] == 192
            and detail["q_has_bias"]
        ), detail

    chk.run("A_readout_definition_conformance", c10)
    return chk.payload()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["pcba", "zinc"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", default="")
    args = parser.parse_args(argv)
    device = torch.device(args.device)
    C.requires_cuda(device)
    t0 = time.perf_counter()
    if args.dataset == "pcba":
        payload = run_pcba(device)
    else:
        payload = run_zinc(device)
    payload["seconds"] = float(time.perf_counter() - t0)
    out = Path(args.out) if args.out else C.ANALYSIS / f"checks_{args.dataset}.json"
    C.write_json(out, payload)
    C.log(
        f"[checks {args.dataset}] {payload['n_passed']}/{payload['n_gates']} gates passed "
        f"({payload['seconds']:.1f}s) -> {C.track_rel(out)}"
    )
    return 0 if payload["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

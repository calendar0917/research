"""Real-batch timing preflight and horizon freeze (protocol sections 10.2 / 10.3).

Measures, on the actual A100 with the real recipe:

* outer step time for BASE / ERM / INFER (I-G, I-R, I-RC),
* the full-Train four-step state solve, the full Valid evaluation,
* checkpoint write/read,
* peak GPU memory and occupancy (atoms/s, molecules/s).

It then picks the largest ``H in {100,150,200,300,400,600}`` that satisfies the
frozen budget inequality and writes ``configs/execution_plan.json``.  ``H`` is a
function of measured cost only, never of performance.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import skf_common as S
import skf_data as D
import skf_models as M
import skf_solver as SOL
import skf_train as T

HORIZONS = (100, 150, 200, 300, 400, 600)
BUDGET_CAP = 10.5
SAFETY = 1.20
CORE_DEADLINE_HOURS = 5.6


def _setup(arm):
    norm = D.load_norm()
    tr = D.load_split("train")
    va = D.load_split("valid")
    group_train, group_valid, _ = T.group_arrays(arm)
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    spec = T.ARMS[arm]
    if spec["kind"] == "base":
        model = native
    else:
        model, _ = M.build(norm, n_groups=T.arm_groups(arm),
                           persistent_w=(spec["kind"] == "erm"),
                           coupling=bool(spec["coupling"]),
                           init_state=state, seed=S.SEED)
    return model, tr, va, group_train, group_valid, spec


def _opt(model):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=1e-4, weight_decay=S.ZINC_WD), params


def time_outer(arm: str, device: str, updates: int = 15, warmup: int = 5) -> dict:
    model, tr, va, group_train, group_valid, spec = _setup(arm)
    model.to(device)
    model.train()
    opt, params = _opt(model)
    y = np.asarray(tr["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    n = int(tr["n_molecules"])
    order = np.random.default_rng(0).permutation(n)
    plan = T.support_plan(1, order)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    atoms = 0
    times = []
    for step in range(warmup + updates):
        rows = order[(step % 78) * S.ZINC_BATCH:(step % 78 + 1) * S.ZINC_BATCH]
        torch.cuda.synchronize()
        t_build = time.perf_counter()
        batch = D.to_device(D.collate(tr, rows, group_train), device)
        build_seconds = time.perf_counter() - t_build
        y_q = torch.as_tensor(y[rows].astype(np.float32), dtype=torch.float32, device=device)
        atoms += int(batch["atom_feat"].shape[0])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if spec["kind"] == "infer":
            sup = plan[step % 79]
            batch_sup = D.to_device(D.collate(tr, sup, group_train), device)
            y_sup = torch.as_tensor(y[sup].astype(np.float32), dtype=torch.float32, device=device)
            x_sup = model.encode_x(batch_sup)
            u, _info = SOL.episode_solve(model, x_sup, batch_sup, y_sup, s_y)
            pred, _aux = model.forward_full(batch, model.effective_w(u))
            loss = F.l1_loss(pred.view(-1), y_q.view(-1))
        elif spec["kind"] == "base":
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), y_q.view(-1))
        else:
            pred, _aux = model.forward_full(batch, model.w)
            loss = F.l1_loss(pred.view(-1), y_q.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, S.ZINC_CLIP)
        opt.step()
        torch.cuda.synchronize()
        if step >= warmup:
            times.append(time.perf_counter() - t0 + build_seconds)
    peak = torch.cuda.max_memory_allocated() / 2**30
    return {
        "arm": arm, "kind": spec["kind"],
        "seconds_per_outer_update": float(np.median(times)),
        "seconds_per_outer_update_mean": float(np.mean(times)),
        "updates": int(updates), "warmup": int(warmup),
        "atoms_per_update": int(atoms / (warmup + updates)),
        "peak_memory_gib": float(peak),
        "gpu_hours_per_epoch": float(np.median(times) * S.ZINC_STEPS_PER_EPOCH / 3600.0),
        "gpu_hours_full_600": float(np.median(times) * S.ZINC_TOTAL_UPDATES / 3600.0),
    }


def time_deploy(arm: str, device: str) -> dict:
    model, tr, va, group_train, group_valid, spec = _setup(arm)
    model.to(device)
    y = np.asarray(tr["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    dep = T.deploy_eval(model, arm, cache_train=tr, cache_valid=va,
                        group_train=group_train, group_valid=group_valid,
                        s_y=s_y, device=device)
    torch.cuda.synchronize()
    total = time.perf_counter() - t0
    out = {"arm": arm, "seconds": float(total),
           "seconds_valid_only": float(dep["seconds"]),
           "valid_mae": float(dep["valid_mae"]),
           "peak_memory_gib": float(torch.cuda.max_memory_allocated() / 2**30)}
    if "solve" in dep:
        out["solve_seconds_included"] = True
        out["solve_betas"] = dep["solve"]["betas"]
    return out


def time_io(device: str) -> dict:
    path = Path("/tmp/skf_ckpt_probe.pt")
    payload = {"blob": torch.zeros(237519 + 64, dtype=torch.float32)}
    t0 = time.perf_counter()
    S.atomic_save(payload, path)
    write = time.perf_counter() - t0
    t0 = time.perf_counter()
    torch.load(path, map_location="cpu", weights_only=False)
    read = time.perf_counter() - t0
    size = path.stat().st_size
    path.unlink()
    return {"write_seconds": float(write), "read_seconds": float(read),
            "bytes": int(size)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--updates", type=int, default=15)
    ap.add_argument("--consumed", type=float, default=0.0,
                    help="GPU-hours already spent before this measurement")
    ap.add_argument("--decide-only", action="store_true",
                    help="recompute the horizon choice from the frozen timing.json")
    ap.add_argument("--remaining-wall-hours", type=float, default=None)
    args = ap.parse_args(argv)
    if args.decide_only:
        frozen = S.read_json(S.CONFIGS / "timing.json")
        return _write_decision(frozen, args.consumed)
    torch.cuda.init()
    props = torch.cuda.get_device_properties(torch.device(args.device))
    S.log(f"[timing] {props.name} {props.total_memory/2**30:.1f} GiB sm{props.major}{props.minor}")

    out: dict = {
        "device": args.device,
        "gpu": props.name, "gpu_memory_gib": props.total_memory / 2**30,
        "environment": S.env_summary(),
        "outer": {},
        "deploy": {},
    }
    for arm in ("BASE", "E-G", "E-R", "I-G", "I-R", "I-RC"):
        out["outer"][arm] = time_outer(arm, args.device, updates=args.updates)
        S.log(f"[timing] {arm}: {out['outer'][arm]['seconds_per_outer_update']:.4f}s/update "
              f"peak {out['outer'][arm]['peak_memory_gib']:.2f} GiB")
    out["deploy"]["E-R"] = time_deploy("E-R", args.device)
    out["deploy"]["I-R"] = time_deploy("I-R", args.device)
    out["io"] = time_io(args.device)
    out["seconds_per_outer_update"] = {
        "erm": float(np.mean([out["outer"][a]["seconds_per_outer_update"]
                              for a in ("E-G", "E-R")])),
        "base": out["outer"]["BASE"]["seconds_per_outer_update"],
        "infer": float(np.mean([out["outer"][a]["seconds_per_outer_update"]
                                for a in ("I-G", "I-R", "I-RC")])),
    }
    return _write_decision(out, args.consumed)


def _write_decision(out: dict, consumed: float) -> int:
    erm = float(out["seconds_per_outer_update"]["erm"])
    infer = float(out["seconds_per_outer_update"]["infer"])
    eval_infer = float(out["deploy"]["I-R"]["seconds"])

    def cost_erm_full() -> float:
        return 4.0 * erm * S.ZINC_TOTAL_UPDATES / 3600.0

    def cost_infer(h: int) -> float:
        train_h = 5.0 * infer * S.ZINC_STEPS_PER_EPOCH * h / 3600.0
        evals = 5.0 * math.ceil(h / S.EVAL_EVERY) * eval_infer / 3600.0
        return train_h + evals

    table = []
    choice = None
    for h in HORIZONS:
        plan_cost = cost_erm_full() + cost_infer(h)
        total = SAFETY * plan_cost + consumed
        feasible = total <= BUDGET_CAP
        wall = plan_cost / 2.0
        entry = {"H": h, "erm_full_gpu_hours": cost_erm_full(),
                 "infer_five_arms_gpu_hours": cost_infer(h),
                 "projected_total_with_safety": total,
                 "projected_wall_hours_2gpu": wall,
                 "within_gpu_cap": bool(feasible),
                 "within_core_deadline": bool(wall <= CORE_DEADLINE_HOURS - 0.5)}
        table.append(entry)
        if feasible and entry["within_core_deadline"]:
            choice = h
    if choice is None:
        out["decision"] = "INFERENCE_COST_LIMITED_AT_H100"
    out["horizon_table"] = table
    out["chosen_H"] = choice
    out["budget_cap_gpu_hours"] = BUDGET_CAP
    out["safety_factor"] = SAFETY
    out["consumed_before_timing"] = consumed
    S.write_json(S.CONFIGS / "timing.json", out)
    S.write_json(S.ANALYSIS / "timing.json", out)
    print(json.dumps({k: out[k] for k in ("seconds_per_outer_update", "chosen_H",
                                         "horizon_table", "decision")}
                     if choice is None else
                     {k: out[k] for k in ("seconds_per_outer_update", "chosen_H")},
                     indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

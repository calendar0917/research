"""Mechanism diagnostics for the ZINC arms (protocol sections 11.1 / 11.3).

Two independent products, both diagnostics only:

``state_inference_summary.json``
    For 64 frozen Train support/query episodes (never used for selection):
    ``J_A(0)``, ``J_A(u_final)``, relative support-objective reduction,
    ``RMS(u)``, ``RMS(w)``, gain distribution, ``RMS(pred_Q(w) - pred_Q(0))``,
    Query MAE with ``w_A`` and with ``w = 0``, per-step beta acceptance, the
    fraction of episodes with no accepted step, inner/outer gradient norms and
    the fraction of saturated gains.

``state_interventions.csv``
    The same checkpoint under FULL / PRIOR / HALF / QUARTER / LONG_SOLVE /
    PERMUTED_STATE deployment states, scored on every Valid molecule.  These are
    interventions on one model, never candidate deployments.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

import skf_common as S
import skf_data as D
import skf_models as M
import skf_solver as SOL
import skf_train as T

DIAG_SEED = 900001
N_EPISODES = 64


def _ckpt_path(run_dir: Path) -> Path:
    for name in ("best.pt", "final.pt", "resumable.pt"):
        p = run_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no checkpoint in {run_dir}")


def load_model(arm: str, run_dir: Path, device: str):
    norm = D.load_norm()
    spec = T.ARMS[arm]
    if spec["kind"] == "base":
        model, _ = M.native_base(norm, S.SEED)
        state = torch.load(_ckpt_path(run_dir), map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state)
    else:
        base, _ = M.native_base(norm, S.SEED)
        init = {k: v.detach().clone() for k, v in base.state_dict().items()}
        model, _ = M.build(norm, n_groups=T.arm_groups(arm),
                           persistent_w=(spec["kind"] == "erm"),
                           coupling=bool(spec["coupling"]),
                           init_state=init, seed=S.SEED)
        state = torch.load(_ckpt_path(run_dir), map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(state)
    model.to(device).eval()
    return model


def frozen_episodes(n_rows: int = 10000) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(DIAG_SEED)
    all_rows = rng.permutation(n_rows)
    queries = all_rows[: N_EPISODES * S.QUERY_SIZE].reshape(N_EPISODES, S.QUERY_SIZE)
    supports = np.empty((N_EPISODES, S.SUPPORT_SIZE), dtype=np.int64)
    for e in range(N_EPISODES):
        blocked = np.zeros(n_rows, dtype=bool)
        blocked[queries[e]] = True
        pool = np.nonzero(~blocked)[0]
        supports[e] = rng.choice(pool, S.SUPPORT_SIZE, replace=False)
    return {"query": queries, "support": supports}


def episode_diagnostics(model, arm: str, cache, group, s_y: float, device: str) -> dict:
    eps = frozen_episodes(int(cache["n_molecules"]))
    rows = []
    for e in range(N_EPISODES):
        sup = eps["support"][e]
        qry = eps["query"][e]
        batch_sup = D.to_device(D.collate(cache, sup, group), device)
        batch_q = D.to_device(D.collate(cache, qry, group), device)
        y_sup = torch.as_tensor(np.asarray(cache["labels"], dtype=np.float64)[sup],
                                dtype=torch.float32, device=device)
        y_q = np.asarray(cache["labels"], dtype=np.float64)[qry]
        if T.ARMS[arm]["kind"] == "infer":
            with torch.no_grad():
                x_sup = model.encode_x(batch_sup)
            u, info = SOL.episode_solve(model, x_sup, batch_sup, y_sup, s_y)
            w = model.effective_w(u)
            with torch.no_grad():
                pred = model.forward_cached(x_sup, batch_sup, w)[0]
                j0 = info["objective"][0]
                jf = info["final_objective"]
                u_np = u.detach().cpu().numpy()
                w_np = w.detach().cpu().numpy()
                pq, _ = model.forward_full(batch_q, w)
                p0, _ = model.forward_full(batch_q, torch.zeros_like(w))
            pq = pq.detach().cpu().numpy().astype(np.float64)
            p0 = p0.detach().cpu().numpy().astype(np.float64)
            gain = 1 + 0.5 * np.tanh(w_np)
            rows.append({
                "episode": e,
                "J0": float(j0), "Jfinal": float(jf),
                "relative_reduction": float((j0 - jf) / max(abs(j0), 1e-12)),
                "rms_u": float(np.sqrt(np.mean(u_np ** 2))),
                "rms_w": float(np.sqrt(np.mean(w_np ** 2))),
                "gain_min": float(gain.min()), "gain_max": float(gain.max()),
                "gain_saturation_fraction": float(np.mean(np.abs(np.tanh(w_np)) > 0.95)),
                "rms_pred_change": float(np.sqrt(np.mean((pq - p0) ** 2))),
                "query_mae_solved": float(np.mean(np.abs(pq - y_q))),
                "query_mae_zero": float(np.mean(np.abs(p0 - y_q))),
                "betas": info["betas"],
                "accepted_steps": int(info["accepted"]),
                "inner_grad_norm": info["inner_grad_norm"],
            })
        else:
            w = None if T.ARMS[arm]["kind"] == "base" else model.w.detach()
            with torch.no_grad():
                pq, _ = model.forward_full(batch_q, torch.zeros(
                    T.arm_groups(arm), S.N_FUNCTION_BLOCKS, device=device))
                if w is None:
                    p_learned = pq
                else:
                    p_learned, _ = model.forward_full(batch_q, w)
                p0 = pq
                pw = model.forward_full(batch_sup, w if w is not None else
                                        torch.zeros(T.arm_groups(arm),
                                                   S.N_FUNCTION_BLOCKS, device=device))[0]
                e_sup = (pw - y_sup.float()) / s_y
                jf = float(SOL.smooth_rho(e_sup).mean())
            pl = p_learned.detach().cpu().numpy().astype(np.float64)
            p0n = p0.detach().cpu().numpy().astype(np.float64)
            wn = (w.cpu().numpy() if w is not None else np.zeros((T.arm_groups(arm), 8)))
            rows.append({
                "episode": e, "J0": jf, "Jfinal": jf, "relative_reduction": 0.0,
                "rms_u": None, "rms_w": float(np.sqrt(np.mean(wn ** 2))),
                "gain_min": float((1 + 0.5 * np.tanh(wn)).min()),
                "gain_max": float((1 + 0.5 * np.tanh(wn)).max()),
                "gain_saturation_fraction": float(np.mean(np.abs(np.tanh(wn)) > 0.95)),
                "rms_pred_change": float(np.sqrt(np.mean((pl - p0n) ** 2))),
                "query_mae_solved": float(np.mean(np.abs(pl - y_q))),
                "query_mae_zero": float(np.mean(np.abs(p0n - y_q))),
                "betas": [], "accepted_steps": 0, "inner_grad_norm": [],
            })

    def med(key):
        vals = [r[key] for r in rows if r[key] is not None]
        return float(np.median(vals)) if vals else None

    summary = {
        "arm": arm,
        "n_episodes": N_EPISODES,
        "episode_seed": DIAG_SEED,
        "support_size": S.SUPPORT_SIZE,
        "query_size": S.QUERY_SIZE,
        "median_J0": med("J0"),
        "median_Jfinal": med("Jfinal"),
        "median_relative_reduction": med("relative_reduction"),
        "median_rms_u": med("rms_u"),
        "median_rms_w": med("rms_w"),
        "median_rms_pred_change": med("rms_pred_change"),
        "median_query_mae_solved": med("query_mae_solved"),
        "median_query_mae_zero": med("query_mae_zero"),
        "mean_query_mae_solved": float(np.mean([r["query_mae_solved"] for r in rows])),
        "mean_query_mae_zero": float(np.mean([r["query_mae_zero"] for r in rows])),
        "gain_min": float(min(r["gain_min"] for r in rows)),
        "gain_max": float(max(r["gain_max"] for r in rows)),
        "median_gain_saturation_fraction": med("gain_saturation_fraction"),
        "beta_acceptance_rate": {
            f"{b:g}": float(np.mean([r["betas"].count(b) / max(len(r["betas"]), 1)
                                     for r in rows if r["betas"]])) for b in S.INNER_BETAS
        },
        "no_accepted_step_fraction": float(np.mean([r["accepted_steps"] == 0 for r in rows])),
        "median_inner_grad_norm": (
            float(np.median([np.mean(r["inner_grad_norm"]) for r in rows
                             if r["inner_grad_norm"]]))
            if any(r["inner_grad_norm"] for r in rows) else None),
        "episodes": rows,
    }
    if T.ARMS[arm]["kind"] == "infer":
        summary["ACTIVE_STATE_INFERENCE"] = bool(
            summary["median_relative_reduction"] is not None
            and summary["median_relative_reduction"] >= 0.01
            and summary["median_rms_pred_change"] is not None
            and summary["median_rms_pred_change"] >= 0.005)
        summary["activity_label"] = ("ACTIVE_STATE_INFERENCE"
                                     if summary["ACTIVE_STATE_INFERENCE"]
                                     else "WEAK_OR_INACTIVE_STATE")
    return summary


def _chunks(model, cache, group, rows, device, chunk_rows=1024):
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), chunk_rows):
            piece = rows[start:start + chunk_rows]
            batch = D.to_device(D.collate(cache, piece, group), device)
            y = torch.as_tensor(np.asarray(cache["labels"], dtype=np.float32)[piece],
                                dtype=torch.float32, device=device)
            out.append((model.encode_x(batch), batch, y))
    return out


def interventions(model, arm: str, cache_train, cache_valid, group_train, group_valid,
                  s_y: float, device: str, out_dir: Path) -> dict[str, Any]:
    n = int(cache_train["n_molecules"])
    rng = np.random.default_rng(DIAG_SEED + 1)
    perm = rng.permutation(n)
    half = np.sort(perm[: n // 2])
    quarter = np.sort(perm[: n // 4])
    rows_valid = np.arange(int(cache_valid["n_molecules"]), dtype=np.int64)
    y_valid = np.asarray(cache_valid["labels"], dtype=np.float64)
    states: dict[str, np.ndarray] = {}
    info: dict[str, Any] = {"arm": arm, "n_train": n, "states": {}}

    def solve(rows, alphas, label):
        chunks = _chunks(model, cache_train, group_train, rows, device)
        u, sinfo = SOL.solve_full_train(model, chunks, s_y, alphas=alphas,
                                        n_total=len(rows), device=device)
        w = SOL.deploy_w(model, u)
        del chunks
        pred = T.predict_batches(model, cache_valid, rows_valid, group_valid, w, device)
        states[label] = pred
        info["states"][label] = {
            "support_rows": int(len(rows)),
            "betas": sinfo["betas"],
            "objective": sinfo["objective"],
            "rms_u": float(np.sqrt(np.mean(u.cpu().numpy() ** 2))),
            "rms_w": float(np.sqrt(np.mean(w.cpu().numpy() ** 2))),
            "valid_mae": T.mae(pred, y_valid),
            "u": u.cpu().numpy().tolist(),
            "w": w.cpu().numpy().tolist(),
        }
        return u, w

    full_u, full_w = solve(np.arange(n), list(S.INNER_ALPHAS), "FULL")
    solve(np.arange(n), list(S.INNER_ALPHAS) + list(S.LONG_SOLVE_EXTRA_ALPHAS), "LONG_SOLVE")
    solve(half, list(S.INNER_ALPHAS), "HALF")
    solve(quarter, list(S.INNER_ALPHAS), "QUARTER")

    # PRIOR: w = 0 everywhere
    with torch.no_grad():
        w0 = torch.zeros_like(full_w)
        states["PRIOR"] = T.predict_batches(model, cache_valid, rows_valid, group_valid,
                                            w0, device)
    info["states"]["PRIOR"] = {"support_rows": 0,
                               "valid_mae": T.mae(states["PRIOR"], y_valid)}

    # PERMUTED_STATE: cyclic shift of the group state vectors
    if model.n_groups > 1:
        u_perm = torch.roll(full_u, shifts=1, dims=0)
        with torch.no_grad():
            w_perm = model.effective_w(u_perm)
            states["PERMUTED_STATE"] = T.predict_batches(
                model, cache_valid, rows_valid, group_valid, w_perm, device)
        info["states"]["PERMUTED_STATE"] = {
            "support_rows": int(n),
            "valid_mae": T.mae(states["PERMUTED_STATE"], y_valid),
            "shift": 1,
        }

    np.savez_compressed(out_dir / f"interventions_{arm.lower()}.npz",
                        row_id=rows_valid, y=y_valid,
                        **{k: v.astype(np.float32) for k, v in states.items()})
    info["valid_mae"] = {k: T.mae(v, y_valid) for k, v in states.items()}
    info["pairwise_pred_rms_vs_full"] = {
        k: float(np.sqrt(np.mean((v - states["FULL"]) ** 2)))
        for k, v in states.items()}
    return info


def save_predictions(arms, device: str) -> dict:
    """Deployment-state predictions for every arm's best checkpoint."""
    cache_valid = D.load_split("valid")
    cache_train = D.load_split("train")
    y = np.asarray(cache_train["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    rows = np.arange(int(cache_valid["n_molecules"]), dtype=np.int64)
    y_valid = np.asarray(cache_valid["labels"], dtype=np.float64)
    out = {}
    for arm in arms:
        run_dir = S.RUNS / f"{arm.lower().replace('-', '_')}_s0"
        _gt, group_valid, _ = T.group_arrays(arm)
        model = load_model(arm, run_dir, device)
        spec = T.ARMS[arm]
        if spec["kind"] == "infer":
            group_train, _gv, _d = T.group_arrays(arm)
            n_train = int(cache_train["n_molecules"])
            chunks = _chunks(model, cache_train, group_train,
                             np.arange(n_train, dtype=np.int64), device)
            u, _info = SOL.solve_full_train(model, chunks, s_y, n_total=n_train, device=device)
            w = SOL.deploy_w(model, u)
            del chunks
        elif spec["kind"] == "base":
            w = None
        else:
            w = model.w.detach()
        pred = T.predict_batches(model, cache_valid, rows, group_valid, w, device,
                                native=(spec["kind"] == "base"))
        np.savez_compressed(run_dir / "valid_pred.npz", row_id=rows,
                            y=y_valid.astype(np.float32), pred=pred.astype(np.float32),
                            state="FULL" if spec["kind"] != "base" else "native")
        out[arm] = {"valid_mae": T.mae(pred, y_valid), "run_dir": S.track_rel(run_dir)}
        S.log(f"[pred] {arm}: valid MAE {out[arm]['valid_mae']:.6f}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-only", action="store_true")
    ap.add_argument("--arms", nargs="*", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--run-roots", nargs="*", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    if args.predict_only:
        preds = save_predictions(args.arms, args.device)
        _od = Path(args.out).parent if args.out else S.ANALYSIS
        S.ensure_dir(_od)
        S.write_json(_od / "predictions.json", preds)
        return 0
    norm = D.load_norm()
    cache_train = D.load_split("train")
    cache_valid = D.load_split("valid")
    y = np.asarray(cache_train["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    result = {"arms": {}, "episode_seed": DIAG_SEED}
    out_dir = Path(args.out).parent if args.out else S.ANALYSIS
    S.ensure_dir(out_dir)
    int_path = (Path(args.out) if args.out else (out_dir / "state_interventions.json"))
    for arm in args.arms:
        run_dir = S.RUNS / f"{arm.lower().replace('-', '_')}_s0"
        group_train, group_valid, _ = T.group_arrays(arm)
        model = load_model(arm, run_dir, args.device)
        entry = {"run_dir": S.track_rel(run_dir), "checkpoint": _ckpt_path(run_dir).name}
        kind = T.ARMS[arm]["kind"]
        if kind == "base":
            entry["episode_diagnostics"] = {
                "arm": arm, "note": "native LCRC-A has no function state; no episode solve",
                "median_relative_reduction": None, "median_rms_pred_change": None,
                "activity_label": "NO_STATE",
            }
        else:
            try:
                entry["episode_diagnostics"] = episode_diagnostics(
                    model, arm, cache_train, group_train, s_y, args.device)
            except Exception as exc:  # pragma: no cover - diagnostic only
                entry["episode_diagnostics"] = {"arm": arm, "error": repr(exc)}
        if kind == "infer":
            try:
                entry["interventions"] = interventions(
                    model, arm, cache_train, cache_valid, group_train, group_valid,
                    s_y, args.device, run_dir)
            except Exception as exc:  # pragma: no cover - diagnostic only
                entry["interventions"] = {"error": repr(exc)}
        result["arms"][arm] = entry
        diag = entry["episode_diagnostics"]
        S.log(f"[diag] {arm}: {diag.get('activity_label', 'n/a')} "
              f"reduction {diag.get('median_relative_reduction')} "
              f"predchange {diag.get('median_rms_pred_change')}")
    S.write_json(int_path, result)
    lines = ["arm,state,valid_mae,rms_u,rms_w"]
    for arm, entry in result["arms"].items():
        for state, s in entry.get("interventions", {}).get("states", {}).items():
            lines.append(f"{arm},{state},{s.get('valid_mae')},{s.get('rms_u')},{s.get('rms_w')}")
        for state, v in entry.get("interventions", {}).get("valid_mae", {}).items():
            if state not in entry["interventions"].get("states", {}):
                lines.append(f"{arm},{state},{v},,")
    (out_dir / "state_interventions.csv").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

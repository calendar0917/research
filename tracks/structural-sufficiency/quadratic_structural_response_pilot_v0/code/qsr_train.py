"""Formal training entry point: one arm, one GPU, frozen 240-epoch horizon.

The loop, schedule, optimiser settings and evaluation conventions are the GWIC
v0 / R2 ones (``r2_train.lr_at`` is re-used verbatim through ``qsr_common``).
No early stopping: both arms run all 240 epochs and are compared at the best,
final and last-20-epoch readings.

After training the same process produces

* per-molecule Dev/Fit predictions and the Dev state matrix (QUAD),
* the exact float64 structural accounting on every Dev molecule (QUAD),
* the frozen real-edit response evaluation (both arms),
* ``manifest.json`` with data identities, provenance and GPU·h.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import socket
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import qsr_common as C
import qsr_data as D
import qsr_identity as ID
import qsr_model as M

CODE_FILES = ("qsr_common.py", "qsr_data.py", "qsr_identity.py", "qsr_model.py",
              "qsr_train.py")


def _rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(C.REPO_ROOT))
    except ValueError:
        return str(path)


def _gpu_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"


def _driver() -> str:
    try:
        out = __import__("subprocess").check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True).strip().splitlines()
        return out[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def _predict(model: M.QsrModel, rows: Sequence[int], structs, raw,
             device, batch_size: int, scaler: Mapping[str, float]
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    model.eval()
    rows = np.asarray(rows, np.int64)
    pred_std = np.zeros(rows.size, np.float64)
    u_out = np.zeros((rows.size, C.STATE_DIM), np.float64)
    with torch.no_grad():
        for start in range(0, rows.size, int(batch_size)):
            part = rows[start:start + int(batch_size)]
            batch = D.collate(part.tolist(), structs, raw, device)
            out = model(batch, drop=False)
            pred_std[start:start + part.size] = out["yhat_std"].double().cpu().numpy()
            u_out[start:start + part.size] = out["U"].double().cpu().numpy()
    pred_raw = pred_std * float(scaler["std"]) + float(scaler["mean"])
    return pred_raw, pred_std, u_out


def _hash_case_keys(items: Sequence[str], seed: int, tag: str, k: int) -> list[str]:
    def key(x: str) -> str:
        return hashlib.sha256(f"{seed}|{tag}|{x}".encode()).hexdigest()
    return sorted(items, key=key)[: int(k)]


def response_evaluation(model: M.QsrModel, pairs: Mapping[str, Any], structs, raw,
                        device, scaler: Mapping[str, float], labels: np.ndarray,
                        batch_size: int = 64) -> dict[str, Any]:
    """Frozen real-edit response metrics for one arm."""
    rows = pairs["rows"]
    endpoint_rows = sorted({r["row_a"] for r in rows} | {r["row_b"] for r in rows})
    pred_raw, pred_std, u_all = _predict(model, endpoint_rows, structs, raw, device,
                                         batch_size, scaler)
    index = {int(r): i for i, r in enumerate(endpoint_rows)}
    y_a = np.asarray([labels[r["row_a"]] for r in rows], np.float64)
    y_b = np.asarray([labels[r["row_b"]] for r in rows], np.float64)
    p_a = np.asarray([pred_raw[index[r["row_a"]]] for r in rows], np.float64)
    p_b = np.asarray([pred_raw[index[r["row_b"]]] for r in rows], np.float64)
    delta_true = y_b - y_a
    delta_pred = p_b - p_a
    err = np.abs(delta_pred - delta_true)
    component = np.asarray([r["component_id"] for r in rows], np.int64)
    ce_mae, n_comp = C.component_equal(err, component)
    direction = np.sign(delta_pred) == np.sign(delta_true)
    n_zero_true = int((delta_true == 0).sum())
    result: dict[str, Any] = {
        "n_pairs": int(len(rows)),
        "n_components": int(n_comp),
        "n_endpoint_molecules": int(len(endpoint_rows)),
        "component_equal_delta_mae": float(ce_mae),
        "delta_mae": float(err.mean()),
        "delta_rmse": float(np.sqrt(np.mean((delta_pred - delta_true) ** 2))),
        "direction_accuracy": float(direction.mean()),
        "n_pairs_zero_true_delta": n_zero_true,
        "delta_true_std": float(delta_true.std()),
        "delta_pred_std": float(delta_pred.std()),
        "corr_delta": float(np.corrcoef(delta_true, delta_pred)[0, 1]),
        "mean_abs_delta_true": float(np.abs(delta_true).mean()),
        "mean_abs_delta_pred": float(np.abs(delta_pred).mean()),
        "bootstrap_quad_vs_mlp": None,
        "per_pair": {
            "pair_id": [r["pair_id"] for r in rows],
            "component_id": component.tolist(),
            "row_a": [int(r["row_a"]) for r in rows],
            "row_b": [int(r["row_b"]) for r in rows],
            "y_a": y_a.tolist(), "y_b": y_b.tolist(),
            "pred_a": p_a.tolist(), "pred_b": p_b.tolist(),
            "delta_true": delta_true.tolist(), "delta_pred": delta_pred.tolist(),
            "abs_error": err.tolist(),
        },
        "insufficient_support": bool(len(rows) < 100 or n_comp < 30),
    }
    if model.arm == "QUAD":
        ua = np.asarray([u_all[index[r["row_a"]]] for r in rows], np.float64)
        ub = np.asarray([u_all[index[r["row_b"]]] for r in rows], np.float64)
        dec = M.delta_decomposition(model, ua, ub)
        fwd_std = (p_b - p_a) / float(scaler["std"])
        n_all = np.diff(np.asarray(raw["node_ptr"], np.int64))
        m_all = np.diff(np.asarray(raw["bond_ptr"], np.int64))
        n_a = np.asarray([int(n_all[r["row_a"]]) for r in rows], np.int64)
        n_b = np.asarray([int(n_all[r["row_b"]]) for r in rows], np.int64)
        m_a = np.asarray([int(m_all[r["row_a"]]) for r in rows], np.int64)
        m_b = np.asarray([int(m_all[r["row_b"]]) for r in rows], np.int64)
        block_delta = np.stack([
            np.linalg.norm(dec["delta"][:, s:e], axis=1)
            for s, e in C.BLOCK_SLICES], axis=1)
        result["decomposition"] = {
            "first_order_std_mean_abs": float(np.abs(dec["first"]).mean()),
            "quadratic_delta_std_mean_abs": float(np.abs(dec["quad_delta"]).mean()),
            "cross_term_std_mean_abs": float(np.abs(dec["cross"]).mean()),
            "max_abs_diff_vs_forward_std": float(np.max(np.abs(dec["total"] - fwd_std))),
            "mean_delta_norm_std": float(dec["delta_norm"].mean()),
            "block_delta_norm_mean": block_delta.mean(axis=0).tolist(),
            "block_first_mean": dec["block_first"].mean(axis=0).tolist(),
            "block_quad_mean": dec["block_quad"].mean(axis=0).tolist(),
            "block_cross_mean": dec["block_cross"].mean(axis=0).tolist(),
            "n_a_mean": float(n_a.mean()), "n_b_mean": float(n_b.mean()),
            "m_a_mean": float(m_a.mean()), "m_b_mean": float(m_b.mean()),
            "mean_abs_n_change": float(np.abs(n_b - n_a).mean()),
            "mean_abs_m_change": float(np.abs(m_b - m_a).mean()),
            "frac_pairs_n_changed": float((n_a != n_b).mean()),
            "frac_pairs_m_changed": float((m_a != m_b).mean()),
            "block_names": list(C.BLOCK_NAMES),
        }
        result["arrays"] = {
            "U_a": ua, "U_b": ub, "delta": dec["delta"],
            "first": dec["first"], "quad_delta": dec["quad_delta"],
            "cross": dec["cross"], "total_std": dec["total"],
            "forward_std": fwd_std, "block_delta_norm": block_delta,
            "block_first": dec["block_first"], "block_quad": dec["block_quad"],
            "block_cross": dec["block_cross"],
            "n_a": n_a, "n_b": n_b, "m_a": m_a, "m_b": m_b,
        }
    return result


def readout_ablation(model: M.QsrModel, rows: Sequence[int], structs, raw, device,
                     scaler: Mapping[str, float], labels: np.ndarray,
                     batch_size: int = 128) -> dict[str, Any]:
    """Frozen-model readout ablations (QUAD only): linear / quadratic / full."""
    if model.arm != "QUAD":
        return {}
    _, pred_std, u = _predict(model, rows, structs, raw, device, batch_size, scaler)
    beta, w, q = model.head.effective()
    y = (np.asarray(labels)[np.asarray(rows, np.int64)] - float(scaler["mean"])) / float(scaler["std"])
    lin = beta + u @ w
    quad = beta + np.einsum("bi,ij,bj->b", u, q, u)
    full = pred_std
    interaction = full - lin
    return {
        "rmse_full": C.rmse(full * scaler["std"] + scaler["mean"], labels[np.asarray(rows, np.int64)]),
        "rmse_linear_only": C.rmse(lin * scaler["std"] + scaler["mean"],
                                   labels[np.asarray(rows, np.int64)]),
        "rmse_quadratic_only": C.rmse(quad * scaler["std"] + scaler["mean"],
                                      labels[np.asarray(rows, np.int64)]),
        "rmse_without_quadratic": C.rmse(lin * scaler["std"] + scaler["mean"],
                                         labels[np.asarray(rows, np.int64)]),
        "corr_full_vs_linear": float(np.corrcoef(full, lin)[0, 1]),
        "mean_abs_interaction_std": float(np.abs(interaction).mean()),
        "std_interaction_std": float(interaction.std()),
        "std_linear_std": float(lin.std()),
        "mean_abs_quadratic_std": float(np.abs(quad - beta).mean()),
        "std_quadratic_std": float(quad.std()),
        "y_std": y,
    }


def train(args: argparse.Namespace) -> dict[str, Any]:
    t_process = time.time()
    cfg = C.load_config()
    gcfg = C.gwic_config()
    arm = str(args.arm)
    if arm not in C.ARMS:
        raise KeyError(arm)
    C.seed_everything(int(args.seed))
    out_dir = Path(args.out) if args.out else (C.RESULTS_DIR / f"{args.split}_{arm}_S{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_handle = (out_dir / "train.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    data = D.load_bundle()
    bundle, raw = data["bundle"], data["raw"]
    fit_rows = np.asarray(bundle.fit_rows, np.int64)
    dev_rows = np.asarray(bundle.eval_rows, np.int64)
    scaler = bundle.scaler
    y_std = np.asarray((bundle.labels - scaler["mean"]) / scaler["std"], np.float64)
    mean_fit_atom_count = float(data["mean_fit_atom_count"])
    if abs(mean_fit_atom_count - cfg["data"]["mean_fit_atom_count"]) > 1e-12:
        raise RuntimeError("mean_fit_atom_count changed")
    pairs = ID.build_pair_index(bundle, raw)
    if not pairs["meta"]["endpoint_identity"]["all_ok"]:
        raise RuntimeError("real-edit endpoint identity verification failed")
    if pairs["meta"]["n_dev_dev_pairs"] != cfg["pins"]["response_reference_dev_dev_pairs"]:
        raise RuntimeError("Dev-Dev pair count differs from the frozen reference")

    log(f"arm={arm} split={args.split} seed={args.seed} device={args.device} "
        f"host={socket.gethostname()} gpu={_gpu_name()}")
    log(f"data raw={C.RAW_CACHE_SHA256[:12]} labels={C.TRAIN_LABELS_SHA256[:12]} "
        f"d0={C.D0_IDENTITY[:12]} fit={fit_rows.size} dev={dev_rows.size} "
        f"scaler={scaler} mean_fit_atom_count={mean_fit_atom_count}")
    log(f"pairs dev-dev={pairs['meta']['n_dev_dev_pairs']} "
        f"components={pairs['meta']['n_dev_dev_components']} "
        f"endpoints={pairs['meta']['n_dev_dev_molecules']} identity_ok="
        f"{pairs['meta']['endpoint_identity']['all_ok']}")

    t_prep = time.time()
    structs = C.GS.build_all(raw, np.union1d(fit_rows, dev_rows))
    prep_seconds = time.time() - t_prep
    atom_dims, bond_dims = C.RD.GD.atom_bond_dims()
    atom_ok, bond_ok = C.RD.GD.category_support(raw, fit_rows, atom_dims, bond_dims)
    unseen_dev = C.RD.GD.unseen_category_counts(raw, dev_rows, atom_ok, bond_ok)
    model = M.QsrModel(arm, atom_dims, bond_dims, int(args.seed), D.normalisers(bundle),
                       {**gcfg, "mean_fit_atom_count": mean_fit_atom_count},
                       dropout=float(cfg["arms"]["MLP"]["dropout"]["p"]))
    zeroed = model.encoder.zero_unseen(atom_ok, bond_ok, atom_dims, bond_dims)
    ledger = model.ledger()
    expected = {"encoder": C.ENCODER_PARAMS,
                "readout": (C.MLP_READOUT_PARAMS if arm == "MLP" else C.QUAD_READOUT_PARAMS)}
    if ledger["encoder"] != expected["encoder"] or ledger["readout"] != expected["readout"]:
        raise RuntimeError(f"parameter ledger changed: {ledger} vs {expected}")
    model = model.to(args.device)
    init_hashes = model.encoder_hashes()
    plan_hash = hashlib.sha256()
    plan_rng = np.random.default_rng(int(args.seed) + 101)
    for _ in range(int(args.epochs)):
        order = plan_rng.permutation(int(fit_rows.size))
        for start in range(0, int(fit_rows.size), int(cfg["recipe"]["batch_molecules"])):
            plan_hash.update(np.ascontiguousarray(
                order[start:start + int(cfg["recipe"]["batch_molecules"])], np.int64).tobytes())
    log(f"prepared {len(structs)} molecules in {prep_seconds:.1f}s params={ledger} "
        f"zeroed={zeroed} unseen_dev={unseen_dev}")
    log(f"init_hash={C.sha256_json(init_hashes)} batch_plan={plan_hash.hexdigest()}")

    epochs = int(args.epochs)
    batch_mol = int(cfg["recipe"]["batch_molecules"])
    n_fit = int(fit_rows.size)
    steps_per_epoch = int(math.ceil(n_fit / batch_mol))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(cfg["recipe"]["warmup_epochs"]) * steps_per_epoch
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["recipe"]["peak_lr"]),
                            weight_decay=float(cfg["recipe"]["weight_decay"]))
    rng = np.random.default_rng(int(args.seed) + 101)
    eval_batch = int(cfg["recipe"]["eval_batch_molecules"])

    curves: list[dict[str, Any]] = []
    best = {"dev_rmse": float("inf"), "epoch": -1}
    step = 0
    peak_vram = 0
    t_train = time.time()
    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        model.train()
        order = rng.permutation(n_fit)
        losses: list[float] = []
        gnorm: list[float] = []
        for start in range(0, n_fit, batch_mol):
            rows = fit_rows[order[start:start + batch_mol]]
            batch = D.collate(rows.tolist(), structs, raw, args.device)
            lr = C.lr_at(step, warmup_steps, total_steps,
                         float(cfg["recipe"]["peak_lr"]), float(cfg["recipe"]["min_lr"]))
            for group in opt.param_groups:
                group["lr"] = lr
            out = model(batch, drop=True)
            target = torch.as_tensor(y_std[rows], device=args.device, dtype=torch.float32)
            loss = torch.mean((out["yhat_std"] - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                float(cfg["recipe"]["gradient_clip"]))
            opt.step()
            losses.append(float(loss.detach()))
            gnorm.append(float(gn))
            step += 1
            if torch.cuda.is_available() and str(args.device) != "cpu":
                peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated()))
        t_eval = time.time()
        p_fit, _, _ = _predict(model, fit_rows, structs, raw, args.device, eval_batch, scaler)
        p_dev, _, _ = _predict(model, dev_rows, structs, raw, args.device, eval_batch, scaler)
        eval_seconds = time.time() - t_eval
        row = {
            "run_id": out_dir.name, "arm": arm, "split": args.split, "seed": int(args.seed),
            "epoch": int(epoch), "step": int(step),
            "lr": C.lr_at(step - 1, warmup_steps, total_steps,
                          float(cfg["recipe"]["peak_lr"]), float(cfg["recipe"]["min_lr"])),
            "epoch_seconds": float(time.time() - t_epoch),
            "eval_seconds": float(eval_seconds),
            "train_loss": float(np.mean(losses)),
            "train_grad_norm": float(np.mean(gnorm)),
            "fit_rmse": C.rmse(p_fit, bundle.labels[fit_rows]),
            "fit_mae": C.mae(p_fit, bundle.labels[fit_rows]),
            "dev_rmse": C.rmse(p_dev, bundle.labels[dev_rows]),
            "dev_mae": C.mae(p_dev, bundle.labels[dev_rows]),
        }
        row["generalization_gap_rmse"] = row["dev_rmse"] - row["fit_rmse"]
        curves.append(row)
        C.write_csv(out_dir / "curves.csv", curves)
        if row["dev_rmse"] < float(best["dev_rmse"]) - 1e-12:
            best = {"dev_rmse": row["dev_rmse"], "dev_mae": row["dev_mae"], "epoch": int(epoch),
                    "fit_rmse": row["fit_rmse"]}
            torch.save({"state": model.state_dict(), "epoch": int(epoch), "row": row,
                        "scaler": scaler, "ledger": ledger, "arm": arm,
                        "config_sha256": C.sha256_file(C.CONFIG_PATH),
                        "init_hash": C.sha256_json(init_hashes),
                        "batch_plan": plan_hash.hexdigest(),
                        "data_hashes": data["hashes"]}, out_dir / "state_best.pt")
        if epoch % 10 == 0 or epoch == epochs:
            log(f"epoch {epoch:3d}/{epochs} lr={row['lr']:.2e} fit={row['fit_rmse']:.4f} "
                f"dev={row['dev_rmse']:.4f} loss={row['train_loss']:.4f} "
                f"grad={row['train_grad_norm']:.2f} {row['epoch_seconds']:.1f}s")
    train_seconds = time.time() - t_train
    torch.save({"state": model.state_dict(), "epoch": int(curves[-1]["epoch"]),
                "row": curves[-1], "scaler": scaler, "ledger": ledger, "arm": arm,
                "config_sha256": C.sha256_file(C.CONFIG_PATH),
                "init_hash": C.sha256_json(init_hashes),
                "batch_plan": plan_hash.hexdigest(),
                "data_hashes": data["hashes"]}, out_dir / "state_final.pt")

    # -- best / final / last20 readings ----------------------------------
    last20 = curves[-20:]
    best_state = torch.load(out_dir / "state_best.pt", map_location=args.device,
                            weights_only=False)
    model.load_state_dict(best_state["state"])
    p_fit, p_fit_std, _ = _predict(model, fit_rows, structs, raw, args.device, eval_batch, scaler)
    p_dev, p_dev_std, u_dev = _predict(model, dev_rows, structs, raw, args.device,
                                       eval_batch, scaler)
    pred_records = []
    for tag, rows, pred, pred_std in (("fit", fit_rows, p_fit, p_fit_std),
                                      ("dev", dev_rows, p_dev, p_dev_std)):
        records = []
        for i, r in enumerate(rows.tolist()):
            st = structs[int(r)]
            records.append({
                "row_id": int(r),
                "smiles": str(np.asarray(raw["smiles"])[int(r)]),
                "label_raw": float(bundle.labels[int(r)]),
                "pred_raw": float(pred[i]), "pred_std": float(pred_std[i]),
                "abs_error": float(abs(pred[i] - bundle.labels[int(r)])),
                "sq_error": float((pred[i] - bundle.labels[int(r)]) ** 2),
                "n_atoms": int(st.n_atoms), "n_bonds": int(st.n_bonds),
            })
        C.write_csv(out_dir / f"predictions_best_{tag}.csv", records)
        np.savez(out_dir / f"predictions_best_{tag}.npz",
                 row_id=np.asarray([x["row_id"] for x in records], np.int64),
                 pred=np.asarray([x["pred_raw"] for x in records], np.float64),
                 pred_std=np.asarray([x["pred_std"] for x in records], np.float64),
                 label=np.asarray([x["label_raw"] for x in records], np.float64))
        pred_records.append((tag, records))
    np.savez(out_dir / "dev_state.npz", row_id=dev_rows,
             U=u_dev.astype(np.float32), pred_std=p_dev_std)

    # -- exact structural accounting (QUAD) ------------------------------
    accounting_rows: list[dict[str, Any]] = []
    detail_payload: dict[str, Any] = {}
    if arm == "QUAD":
        t_acc = time.time()
        detail_rows = [int(x) for x in _hash_case_keys(
            [str(int(r)) for r in dev_rows.tolist()], int(args.seed), "dev", 5)]
        pred_std_map = {int(r): float(p_dev_std[i]) for i, r in enumerate(dev_rows.tolist())}
        for start in range(0, dev_rows.size, 32):
            part = dev_rows[start:start + 32]
            batch = D.collate(part.tolist(), structs, raw, args.device)
            y_part = [pred_std_map[int(r)] for r in part.tolist()]
            entries, details = M.molecule_accounting(
                model, batch, y_part, scaler, structs=structs,
                detail_rows=[r for r in detail_rows if int(r) in set(part.tolist())],
                top_k=5)
            accounting_rows.extend(entries)
            detail_payload.update({str(k): v for k, v in details.items()})
        flat = []
        for entry in accounting_rows:
            row = {k: v for k, v in entry.items()
                   if k not in ("Ci_by_kind_std", "Cij_by_category_std", "top_Cij",
                                "block_norms")}
            for k, v in entry["Ci_by_kind_std"].items():
                row[f"Ci_{k}_std"] = v
            for k, v in entry["Cij_by_category_std"].items():
                row[f"Cij_{k}_std"] = v
            for k, v in entry["block_norms"].items():
                row[f"norm_{k}"] = v
            row["top_Cij"] = json.dumps(entry["top_Cij"])
            flat.append(row)
        C.write_csv(out_dir / "accounting_dev.csv", flat)
        C.write_json(out_dir / "accounting_details.json", detail_payload)
        log(f"accounting done in {time.time() - t_acc:.1f}s "
            f"max|res64|={max(abs(r['residual_std_float64_state']) for r in accounting_rows):.2e} "
            f"max|res32|={max(abs(r['residual_std_fp32_forward']) for r in accounting_rows):.2e}")

    # -- real-edit response (both arms) ---------------------------------
    t_resp = time.time()
    response = response_evaluation(model, pairs, structs, raw, args.device, scaler,
                                   np.asarray(bundle.labels, np.float64))
    arrays = response.pop("arrays", None)
    np.savez(out_dir / "response_pairs.npz",
             pair_id=np.asarray(response["per_pair"]["pair_id"]),
             component_id=np.asarray(response["per_pair"]["component_id"], np.int64),
             row_a=np.asarray(response["per_pair"]["row_a"], np.int64),
             row_b=np.asarray(response["per_pair"]["row_b"], np.int64),
             y_a=np.asarray(response["per_pair"]["y_a"]),
             y_b=np.asarray(response["per_pair"]["y_b"]),
             pred_a=np.asarray(response["per_pair"]["pred_a"]),
             pred_b=np.asarray(response["per_pair"]["pred_b"]),
             delta_true=np.asarray(response["per_pair"]["delta_true"]),
             delta_pred=np.asarray(response["per_pair"]["delta_pred"]),
             abs_error=np.asarray(response["per_pair"]["abs_error"]))
    if arrays is not None:
        np.savez(out_dir / "response_decomposition.npz", **arrays)
    response["elapsed_seconds"] = float(time.time() - t_resp)
    C.write_json(out_dir / "response.json", response)
    log(f"response done in {time.time() - t_resp:.1f}s "
        f"ce_mae={response['component_equal_delta_mae']:.4f}")

    ablation = readout_ablation(model, dev_rows, structs, raw, args.device, scaler,
                                np.asarray(bundle.labels, np.float64))
    if ablation:
        ablation.pop("y_std", None)
        C.write_json(out_dir / "readout_ablation.json", ablation)

    wall_seconds = time.time() - t_process
    manifest = {
        "run_id": out_dir.name, "arm": arm, "split": args.split, "seed": int(args.seed),
        "smoke": False,
        "started_utc": C.now_utc(),
        "host": socket.gethostname(), "gpu": _gpu_name(), "driver": _driver(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "python": platform.python_version(), "device": str(args.device),
        "commit": C.git_commit(), "dirty": C.git_dirty(),
        "config_sha256": C.sha256_file(C.CONFIG_PATH),
        "code_sha256": C.code_sha(CODE_FILES),
        "frozen_gwic_code_sha256": C.GWIC_CODE_SHA256,
        "frozen_gwic_config_sha256": C.GWIC_CONFIG_SHA256,
        "data_hashes": data["hashes"],
        "split_spec": {k: v for k, v in bundle.split.items()
                       if k not in ("scaffold_by_row",)},
        "scaffolds": data["scaffolds"],
        "normalization": data["normalization"],
        "mean_fit_atom_count": mean_fit_atom_count,
        "scaler": scaler,
        "n_fit": int(fit_rows.size), "n_dev": int(dev_rows.size),
        "params": ledger, "expected_params": expected,
        "init_hash": C.sha256_json(init_hashes), "batch_plan": plan_hash.hexdigest(),
        "zeroed_categories": zeroed, "unseen_dev_positions": unseen_dev,
        "recipe": cfg["recipe"], "epochs": epochs, "steps_per_epoch": steps_per_epoch,
        "early_stop": False,
        "best": best,
        "best_dev_rmse": float(best["dev_rmse"]), "best_epoch": int(best["epoch"]),
        "train_rmse_at_best": float(C.rmse(p_fit, bundle.labels[fit_rows])),
        "train_mae_at_best": float(C.mae(p_fit, bundle.labels[fit_rows])),
        "final_epoch": int(curves[-1]["epoch"]),
        "final_dev_rmse": float(curves[-1]["dev_rmse"]),
        "final_fit_rmse": float(curves[-1]["fit_rmse"]),
        "last20_dev_rmse": float(np.mean([r["dev_rmse"] for r in last20])),
        "last20_dev_mae": float(np.mean([r["dev_mae"] for r in last20])),
        "last20_fit_rmse": float(np.mean([r["fit_rmse"] for r in last20])),
        "last20_epochs": [int(last20[0]["epoch"]), int(last20[-1]["epoch"])],
        "response": {k: v for k, v in response.items() if k != "per_pair"},
        "readout_ablation": ablation,
        "prep_seconds": float(prep_seconds), "train_seconds": float(train_seconds),
        "wall_seconds": float(wall_seconds),
        "gpu_hours": float(wall_seconds / 3600.0),
        "peak_vram_bytes": int(peak_vram),
        "pairs": pairs["meta"],
        "checkpoint": _rel(out_dir / "state_best.pt"),
        "curves": _rel(out_dir / "curves.csv"),
    }
    C.write_json(out_dir / "manifest.json", manifest)
    C.ledger_append({"kind": "train", "arm": arm, "run_id": out_dir.name,
                     "utc": C.now_utc(), "gpu_hours": float(wall_seconds / 3600.0),
                     "wall_seconds": float(wall_seconds), "host": socket.gethostname()})
    log(f"done best={best['dev_rmse']:.4f} final={curves[-1]['dev_rmse']:.4f} "
        f"last20={manifest['last20_dev_rmse']:.4f} train_seconds={train_seconds:.1f} "
        f"wall={wall_seconds:.1f}")
    log_handle.close()
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=list(C.ARMS))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--split", default="D0", choices=["D0"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    cfg = C.load_config()
    args.seed = int(cfg["seed"] if args.seed is None else args.seed)
    args.epochs = int(cfg["recipe"]["epochs"] if args.epochs is None else args.epochs)
    manifest = train(args)
    print(json.dumps(C.jsonable({k: manifest[k] for k in
                                 ("run_id", "arm", "best_dev_rmse", "final_dev_rmse",
                                  "last20_dev_rmse", "gpu_hours", "params")}), indent=1))


if __name__ == "__main__":
    main()

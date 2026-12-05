"""Formal training entry point: one dataset, one GPU, one seed.

The encoder, the 440-dim moment state and the MLP readout are the frozen QSR/R2
ones (``r2m_model``); only the data adapter, the target/loss and the LR schedule
follow the dataset's historical recipe:

* ZINC   — PyG ``ZINC(subset=True)`` train/valid, raw-y L1, ZINC R0 schedule
           (AdamW, lr 1e-3 -> 1e-5, wd 1e-5, 500-step warm-up, clip 5, batch 128,
           dropout 0, 600 epochs).
* PCBA   — official scaffold split, masked BCE, W2/FIXED1 from-scratch schedule
           (AdamW, lr 3e-5 -> 3e-4 in one epoch then per-step cosine to 1e-5 over
           40 epochs, wd 1e-3, clip 5, batch 128, dropout 0.10, horizon = a prefix
           of the frozen 40-epoch schedule).

No early stopping, no test read, no test inference.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import r2m_common as C
import r2m_data as D
import r2m_cache as CA
import r2m_model as M

CODE_FILES = ("r2m_common.py", "r2m_sources.py", "r2m_struct.py", "r2m_cache.py",
              "r2m_data.py", "r2m_model.py", "r2m_train.py")


def code_sha() -> str:
    import hashlib

    digest = hashlib.sha256()
    for name in sorted(CODE_FILES):
        path = C.CODE_DIR / name
        digest.update(name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _predict(model: M.R2MModel, cache: D.Cache, rows: np.ndarray, device: Any,
             batch_molecules: int) -> np.ndarray:
    model.eval()
    rows = np.asarray(rows, np.int64)
    out = np.zeros((rows.size, model.out_dim), np.float64)
    with torch.no_grad():
        for start in range(0, rows.size, int(batch_molecules)):
            part = rows[start:start + int(batch_molecules)]
            batch = D.collate(cache, part, device)
            logits = model(batch, drop=False)["yhat"]
            out[start:start + part.size] = logits.double().cpu().numpy().reshape(part.size, -1)
    return out


def _metric(name: str, logits: np.ndarray, labels: np.ndarray) -> float:
    import pc_metrics as MET

    if name == "zinc":
        pred = logits[:, 0]
        return float(np.mean(np.abs(pred - labels)))
    return float(MET.official_ap(labels, logits)["value"])


def train(args: argparse.Namespace) -> dict[str, Any]:
    import pc_metrics as MET

    started = time.time()
    frozen = C.assert_frozen_sources()
    cfg = C.read_json(C.CONFIG_PATH)
    name = str(args.dataset)
    ds_cfg = cfg["datasets"][name]
    recipe = dict(ds_cfg["recipe"])
    epochs = int(args.epochs if args.epochs is not None else recipe["epochs"])
    seed = int(args.seed)
    out_dir = Path(args.out) if args.out else (C.RUNS_DIR / name / f"s{seed}")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_handle = (out_dir / "train.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_handle.write(line + "\n")
        log_handle.flush()

    data_name = str(ds_cfg.get("cache", name))
    verify = CA.verify(data_name)
    if not (verify["members_ok"] and verify["labels_ok"]):
        raise RuntimeError(f"cache verification failed: {verify}")
    payload = CA.load(data_name)
    cache = D.Cache(payload)
    fit_rows, eval_rows = cache.fit_rows, cache.eval_rows
    labels = np.asarray(cache.labels)
    if name == "zinc":
        if labels.shape[1] != 1:
            raise RuntimeError(f"ZINC labels {labels.shape}")
        target = labels[:, 0].astype(np.float64)
        if not np.isfinite(target).all():
            raise RuntimeError("ZINC target has non-finite values")
    else:
        if labels.shape[1] != 128:
            raise RuntimeError(f"PCBA labels {labels.shape}")
        if not np.isfinite(labels[fit_rows]).any():
            raise RuntimeError("PCBA fit rows carry no labels")
        target = labels.astype(np.float64)
    if np.intersect1d(fit_rows, eval_rows).size:
        raise RuntimeError("fit/eval overlap")
    if int(fit_rows.size + eval_rows.size) != int(cache.n_rows):
        raise RuntimeError("cache rows are not exactly fit + eval")

    C.seed_everything(seed)
    norm = cache.normalisers(fit_rows)
    mean_atoms = float(np.mean(np.asarray(cache.arrays["n_atoms"][fit_rows], np.float64)))
    model, info = M.build(cache.atom_dims, cache.bond_dims, seed, norm, mean_atoms,
                          dropout=float(recipe["dropout"]), out_dim=int(ds_cfg["out_dim"]))
    atom_ok, bond_ok = M.category_support(cache, fit_rows)
    zeroed = M.zero_unseen(model, atom_ok, bond_ok)
    ledger = model.ledger()
    if ledger["total"] != int(ds_cfg["expected_params"]):
        raise RuntimeError(f"parameter ledger {ledger} != {ds_cfg['expected_params']}")
    model = model.to(args.device)
    init_hash = C.sha256_json(model.encoder_hashes())
    recursion = M.no_recursive_state(model)
    if recursion["recurrent_modules"]:
        raise RuntimeError(f"recurrent module present: {recursion['recurrent_modules']}")
    log(f"dataset={name} seed={seed} device={args.device} host={C.environment()['hostname']} "
        f"gpu={C.environment()['device_name']}")
    log(f"cache rows={cache.n_rows} fit={fit_rows.size} eval={eval_rows.size} "
        f"mean_fit_atom_count={mean_atoms:.6f} atom_dims={cache.atom_dims} "
        f"bond_dims={cache.bond_dims}")
    log(f"params={ledger} expected={ds_cfg['expected_params']} zeroed={zeroed}")
    log(f"init_hash={init_hash} cache_labels={payload['meta']['labels_sha256'][:12]}")

    batch_mol = int(recipe["batch_molecules"])
    eval_batch = int(recipe.get("eval_batch_molecules", 512))
    n_fit = int(fit_rows.size)
    steps_per_epoch = int(math.ceil(n_fit / batch_mol))
    total_steps = int(recipe.get("schedule_total_steps") or epochs * steps_per_epoch)
    opt = torch.optim.AdamW(model.parameters(), lr=float(recipe["peak_lr"]),
                            weight_decay=float(recipe["weight_decay"]),
                            betas=tuple(recipe.get("betas", (0.9, 0.999))),
                            eps=float(recipe.get("eps", 1e-8)))
    rng = np.random.default_rng(seed + 101)

    def lr_at(step: int) -> float:
        if name == "zinc":
            return C.zinc_lr_at(step, warmup_steps=int(recipe["warmup_steps"]),
                                total_steps=total_steps, peak=float(recipe["peak_lr"]),
                                minimum=float(recipe["min_lr"]))
        return C.pcba_lr_at(step, steps_per_epoch=steps_per_epoch,
                            total_steps_40=int(recipe["schedule_total_steps"]),
                            warmup_start=float(recipe["warmup_start_lr"]),
                            peak=float(recipe["peak_lr"]),
                            minimum=float(recipe["min_lr"]))

    eval_rows_used = eval_rows
    if args.eval_limit is not None:
        eval_rows_used = eval_rows[: int(args.eval_limit)]
    curves: list[dict[str, Any]] = []
    best = {"value": -np.inf if name == "pcba" else np.inf, "epoch": -1, "row": None}
    peak_vram = 0
    step = 0
    t_train = time.time()
    for epoch in range(1, epochs + 1):
        t_epoch = time.perf_counter()
        model.train()
        order = rng.permutation(n_fit)
        losses: list[float] = []
        gnorms: list[float] = []
        t_data = 0.0
        for start in range(0, n_fit, batch_mol):
            t_collate = time.perf_counter()
            batch = D.collate(cache, fit_rows[order[start:start + batch_mol]], args.device)
            t_data += time.perf_counter() - t_collate
            lr = lr_at(step)
            for group in opt.param_groups:
                group["lr"] = lr
            out = model(batch, drop=True)
            y = torch.as_tensor(
                target[batch["rows"].cpu().numpy() if torch.is_tensor(batch["rows"])
                       else np.asarray(batch["rows"], np.int64)],
                device=args.device, dtype=torch.float32)
            if name == "zinc":
                loss = torch.nn.functional.l1_loss(out["yhat"].view(-1), y.view(-1))
            else:
                loss = MET.masked_bce_loss(out["yhat"], y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                               float(recipe["gradient_clip"]))
            opt.step()
            losses.append(float(loss.detach()))
            gnorms.append(float(gn))
            step += 1
            if torch.cuda.is_available() and str(args.device) != "cpu":
                peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated()))
        t_eval = time.perf_counter()
        logits = _predict(model, cache, eval_rows_used, args.device, eval_batch)
        eval_seconds = time.perf_counter() - t_eval
        valid = _metric(name, logits, target[eval_rows_used])
        row = {
            "epoch": int(epoch), "step": int(step), "lr": float(lr),
            "train_loss": float(np.mean(losses)),
            "grad_norm_mean": float(np.mean(gnorms)),
            "grad_norm_max": float(np.max(gnorms)),
            "valid_metric": float(valid),
            "valid_mae" if name == "zinc" else "valid_ap": float(valid),
            "epoch_seconds": float(time.perf_counter() - t_epoch),
            "train_loop_seconds": float(time.perf_counter() - t_epoch - eval_seconds),
            "collate_seconds": float(t_data),
            "eval_seconds": float(eval_seconds),
            "peak_vram_bytes": int(peak_vram),
        }
        curves.append(row)
        C.write_csv(out_dir / "curves.csv", curves)
        better = (valid > best["value"] + 1e-12) if name == "pcba" else (valid < best["value"] - 1e-12)
        if better:
            best = {"value": float(valid), "epoch": int(epoch), "row": row}
            torch.save({"state": model.state_dict(), "epoch": int(epoch), "row": row,
                        "scalers": {k: np.asarray(v) for k, v in norm.items()},
                        "ledger": ledger, "dataset": name, "seed": seed,
                        "config_sha256": C.sha256_file(C.CONFIG_PATH),
                        "init_hash": init_hash, "cache_meta": payload["meta"]},
                       out_dir / "state_best.pt")
        if epoch % int(args.log_every) == 0 or epoch == 1 or epoch == epochs:
            log(f"epoch {epoch:4d}/{epochs} lr={lr:.2e} loss={row['train_loss']:.5f} "
                f"valid={valid:.6f} best={best['value']:.6f}@{best['epoch']} "
                f"{row['epoch_seconds']:.2f}s ({row['collate_seconds']:.2f}s collate)")
    train_seconds = time.time() - t_train
    torch.save({"state": model.state_dict(), "epoch": int(curves[-1]["epoch"]),
                "row": curves[-1], "scalers": {k: np.asarray(v) for k, v in norm.items()},
                "ledger": ledger, "dataset": name, "seed": seed,
                "config_sha256": C.sha256_file(C.CONFIG_PATH),
                "init_hash": init_hash, "cache_meta": payload["meta"]},
               out_dir / "state_final.pt")

    # -- best checkpoint re-computation ---------------------------------
    best_state = torch.load(out_dir / "state_best.pt", map_location=args.device,
                            weights_only=False)
    model.load_state_dict(best_state["state"])
    logits_best = _predict(model, cache, eval_rows, args.device, eval_batch)
    valid_best_recomputed = _metric(name, logits_best, target[eval_rows])
    np.savez(out_dir / "pred_valid_best.npz",
             rows=eval_rows,
             pred=logits_best.astype(np.float32),
             label=np.asarray(target[eval_rows], np.float32))
    final_state = torch.load(out_dir / "state_final.pt", map_location=args.device,
                             weights_only=False)
    model.load_state_dict(final_state["state"])
    logits_final = _predict(model, cache, eval_rows, args.device, eval_batch)
    valid_final_recomputed = _metric(name, logits_final, target[eval_rows])

    tail = curves[-int(recipe.get("tail_epochs", 20)):]
    wall = time.time() - started
    manifest = {
        "run_id": out_dir.name, "dataset": name, "seed": seed,
        "started_utc": C.now_utc(), "environment": C.environment(),
        "config_sha256": C.sha256_file(C.CONFIG_PATH),
        "code_sha256": code_sha(),
        "frozen_sources": {k: v["sha256"] for k, v in frozen.items()},
        "cache": {k: payload["meta"][k] for k in
                  ("dataset", "rows", "fit_rows", "eval_rows", "atom_dims", "bond_dims",
                   "source", "atoms", "bonds", "paths", "r2_bond_entries", "labels_sha256")},
        "cache_members": payload["meta"]["members"],
        "cache_verify": verify,
        "n_fit": n_fit, "n_eval": int(eval_rows.size),
        "n_eval_used_per_epoch": int(eval_rows_used.size),
        "mean_fit_atom_count": mean_atoms,
        "scalers": {k: np.asarray(v).tolist() for k, v in norm.items()},
        "params": ledger, "expected_params": int(ds_cfg["expected_params"]),
        "zeroed_categories": zeroed, "init_hash": init_hash,
        "no_recursive_state": recursion,
        "recipe": recipe, "epochs": epochs, "steps_per_epoch": steps_per_epoch,
        "total_steps_run": int(step),
        "schedule_total_steps": int(total_steps),
        "horizon": ("full" if epochs == int(recipe["epochs"]) else "HORIZON_LIMITED"),
        "early_stop": False,
        "best": {"epoch": int(best["epoch"]), "value": float(best["value"]),
                 "metric": "valid_ap" if name == "pcba" else "valid_mae"},
        "best_valid_recomputed": float(valid_best_recomputed),
        "best_recompute_abs_delta": float(abs(valid_best_recomputed - best["value"])),
        "final_epoch": int(curves[-1]["epoch"]),
        "final_valid": float(curves[-1]["valid_metric"]),
        "final_valid_recomputed": float(valid_final_recomputed),
        "tail": {"epochs": [int(tail[0]["epoch"]), int(tail[-1]["epoch"])],
                 "valid_mean": float(np.mean([r["valid_metric"] for r in tail])),
                 "train_loss_mean": float(np.mean([r["train_loss"] for r in tail]))},
        "train_seconds": float(train_seconds), "wall_seconds": float(wall),
        "gpu_hours": float(wall / 3600.0),
        "epoch_seconds_mean": float(np.mean([r["epoch_seconds"] for r in curves])),
        "epoch_seconds_steady": float(np.mean([r["epoch_seconds"] for r in curves[1:]])),
        "collate_seconds_mean": float(np.mean([r["collate_seconds"] for r in curves])),
        "peak_vram_bytes": int(peak_vram),
        "checkpoint_best": str(out_dir / "state_best.pt"),
        "checkpoint_final": str(out_dir / "state_final.pt"),
        "arrows": {"test_read": False, "test_inference": False},
    }
    C.write_json(out_dir / "manifest.json", manifest)
    log(f"done best={best['value']:.6f}@{best['epoch']} final={curves[-1]['valid_metric']:.6f} "
        f"tail={manifest['tail']['valid_mean']:.6f} train={train_seconds:.1f}s "
        f"wall={wall:.1f}s gpu_h={wall / 3600.0:.3f}")
    log_handle.close()
    return manifest


def main() -> None:
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["zinc", "pcba"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    manifest = train(args)
    print(json.dumps({k: manifest[k] for k in
                      ("dataset", "best", "final_valid", "tail", "params",
                       "wall_seconds", "gpu_hours", "peak_vram_bytes", "horizon")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()

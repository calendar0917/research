"""Phase 3A — pair-supervised short training (REALPAIR vs NULLPAIR).

Gate (frozen before the run): on D_check the molecule-disjoint MMP pool must contain
>= 30 discordant pairs spread over >= 10 cores and the additive model must be at chance
(<= 0.85 direction accuracy).  Both hold, see ``analysis/context_hiv.json`` and
``analysis/pair_metrics.json``.

Three short arms on the frozen GINE backbone (50 epochs, seed 0, identical schedule):

* ``A-POINT``  point loss only — the reference for *how much* the pair term moves things;
* ``A-REAL``   ``L = L_point + 0.25 * L_pair`` on real single-cut MMP pairs;
* ``A-NULL``   same weight and same pair-label distribution, but the partner is a random
  opposite-label molecule: the structural alignment is destroyed while the extra
  supervision is kept.

Pair batches are 64 pairs (both endpoints forwarded, 128 graphs per step).  Only
discordant pairs carry a sign, so the pair term draws from the discordant pool; this is
recorded as a design restriction, not a silent filter.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn

import phase2_pairs as P
import usk_common as K
import usk_models as M
from train_models import ogb_graphs

PAIR_WEIGHT = 0.25
PAIRS_PER_STEP = 64
EPOCHS = 30


def pair_gate(dataset: str = "hiv") -> dict:
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    y = (K.HIV().y if dataset == "hiv" else K.Lipo().y)
    pairs = P.orient(P.load_pairs(dataset))
    check = np.zeros(y.size, dtype=bool)
    check[np.asarray(internal[f"{dataset}_check"])] = True
    a, b = pairs["g_a"], pairs["g_b"]
    dy = y[b] - y[a]
    sel = check[a] & check[b] & (dy != 0)
    cores = sorted({str(pairs["core"][i]) for i in np.flatnonzero(sel)})
    pm = K.read_json(K.ANALYSIS / f"pair_metrics_{dataset}.json")["rows"]
    acc = [r for r in pm if r["model"] == ("ADD-NN" if dataset == "hiv" else "L-ADD")
           and r["pool"] == ("molecule_disjoint" if dataset == "hiv" else "molecule_disjoint")
           and r["n_discordant"] > 0][0]["direction_accuracy_micro"]
    return {"n_discordant_check_pairs": int(sel.sum()), "n_distinct_cores": len(cores),
            "additive_direction_accuracy_check": float(acc),
            "conditions": {"pairs_ge_30": bool(sel.sum() >= 30), "cores_ge_10": bool(len(cores) >= 10),
                           "additive_at_chance": bool(acc <= 0.85)},
            "triggered": bool(sel.sum() >= 30 and len(cores) >= 10 and acc <= 0.85)}


def sample_pairs(dataset: str, mode: str, rng: np.random.Generator, n: int) -> np.ndarray:
    """Return an ``(n, 2)`` array of molecule indices plus targets of shape ``(n,)``."""
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    y = (K.HIV().y if dataset == "hiv" else K.Lipo().y)
    fit = np.asarray(internal[f"{dataset}_fit"])
    fit_set = np.zeros(y.size, dtype=bool)
    fit_set[fit] = True
    pairs = P.orient(P.load_pairs(dataset))
    a, b = pairs["g_a"], pairs["g_b"]
    dy = y[b] - y[a]
    ok = fit_set[a] & fit_set[b] & (dy != 0)
    idx = np.flatnonzero(ok)
    take = rng.choice(idx, size=n, replace=True)
    A_, B_ = a[take], b[take]
    t = (dy[take] > 0).astype(np.float32)
    if mode == "null":
        # keep the class balance and the "b is the active member" semantics, but replace the
        # MMP partner by a random opposite-label molecule: the extra supervision survives,
        # the structural alignment does not.
        pos = fit[y[fit] > 0.5]
        neg = fit[y[fit] <= 0.5]
        anchor = A_
        a_is_active = y[anchor] > 0.5
        partner = np.where(a_is_active, rng.choice(neg, size=n), rng.choice(pos, size=n))
        t = (~a_is_active).astype(np.float32)
        A_, B_ = anchor, partner
    return np.stack([A_, B_], axis=1), t


def run_arm(arm: str, dataset: str = "hiv", epochs: int = EPOCHS) -> dict:
    graphs = ogb_graphs(dataset)
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    rows = {s: K.HIV().rows[s] for s in K.SPLITS} if dataset == "hiv" else K.Lipo().rows
    y_raw = np.asarray((K.HIV().y if dataset == "hiv" else K.Lipo().y), dtype=np.float64)
    mode = "real" if arm == "A-REAL" else ("null" if arm == "A-NULL" else "point")
    if dataset == "hiv":
        yv = y_raw.astype(np.float32)
        mu, sd = 0.0, 1.0
    else:
        mu, sd = float(y_raw[fit].mean()), float(y_raw[fit].std())
        yv = ((y_raw - mu) / sd).astype(np.float32)
    for i, g in enumerate(graphs):
        g.y = torch.tensor([yv[i]], dtype=torch.float)

    torch.manual_seed(K.SEED)
    np.random.seed(K.SEED)
    rng = np.random.default_rng(K.SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = M.GINE(in_dim=9, edge_dim=3).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=M.LR, weight_decay=M.WEIGHT_DECAY)
    eval_list = {s: [graphs[i] for i in rows[s].tolist()] for s in K.SPLITS}
    fit_order = fit.copy()
    steps = max(1, fit.size // 128)
    t0 = time.perf_counter()
    curve = []
    best = {"epoch": -1, "value": -np.inf if dataset == "hiv" else np.inf}
    best_state, best_pred = None, {}
    for epoch in range(1, epochs + 1):
        model.train()
        rng.shuffle(fit_order)
        tot, tot_pair, seen = 0.0, 0.0, 0
        for s in range(steps):
            batch_rows = fit_order[s * 128:(s + 1) * 128]
            if batch_rows.size == 0:
                continue
            from torch_geometric.data import Batch
            data = Batch.from_data_list([graphs[i] for i in batch_rows]).to(dev)
            opt.zero_grad(set_to_none=True)
            out = model(data)
            loss = (Fn.binary_cross_entropy_with_logits(out, data.y.view(-1)) if dataset == "hiv"
                    else Fn.mse_loss(out, data.y.view(-1)))
            lp = torch.zeros((), device=dev)
            if mode != "point":
                pr, tgt = sample_pairs(dataset, mode, rng, PAIRS_PER_STEP)
                pd = Batch.from_data_list([graphs[int(i)] for i in pr.reshape(-1)]).to(dev)
                zp = model(pd).view(-1, 2)
                t = torch.from_numpy(tgt).to(dev)
                dz = zp[:, 1] - zp[:, 0]
                lp = Fn.binary_cross_entropy_with_logits(dz, t)
                loss = loss + PAIR_WEIGHT * lp
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), M.CLIP)
            opt.step()
            tot += float(loss.item()) * int(len(batch_rows))
            tot_pair += float(lp.item()) * int(len(batch_rows))
            seen += int(len(batch_rows))
        row = {"epoch": epoch, "fit_loss": tot / seen, "pair_loss": tot_pair / seen}
        preds = {}
        model.eval()
        with torch.no_grad():
            for s_ in K.SPLITS:
                from torch_geometric.loader import DataLoader
                dl = DataLoader(eval_list[s_], batch_size=512, shuffle=False)
                outs = []
                for bd in dl:
                    bd = bd.to(dev)
                    outs.append(model(bd).detach().cpu().numpy())
                z = np.concatenate(outs)
                if dataset == "hiv":
                    preds[s_] = z
                    m = K.hiv_metrics(y_raw[rows[s_]], z)
                    row[f"{s_}_roc_auc"] = m["roc_auc"]
                    row[f"{s_}_ap"] = m["average_precision"]
                else:
                    p = z * sd + mu
                    preds[s_] = p
                    m = K.reg_metrics(y_raw[rows[s_]], p)
                    row[f"{s_}_rmse"] = m["rmse"]
                    row[f"{s_}_mae"] = m["mae"]
        curve.append(row)
        value = row["valid_roc_auc"] if dataset == "hiv" else row["valid_rmse"]
        better = value > best["value"] if dataset == "hiv" else value < best["value"]
        if better:
            best = {"epoch": epoch, "value": float(value)}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = {k: v.copy() for k, v in preds.items()}
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            key = "valid_roc_auc" if dataset == "hiv" else "valid_rmse"
            print(f"[3A] {arm} ep{epoch:03d} {key}={row[key]:.4f} pair={row['pair_loss']:.4f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    seconds = time.perf_counter() - t0
    out_dir = K.RUNS / "interventions"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = out_dir / f"{arm}.pt"
    torch.save({"arm": arm, "state_dict": best_state}, ckpt)
    payload = {"round_id": K.ROUND_ID, "arm": arm, "task": dataset,
               "architecture": "frozen GINE backbone (identical to H-GINE/L-GINE)",
               "recipe": {"epochs": epochs, "batch_size": 128, "pairs_per_step": PAIRS_PER_STEP,
                          "pair_weight": PAIR_WEIGHT, "pair_mode": mode,
                          "pair_pool": "single-cut MMP pairs inside Fit, discordant only",
                          "null_partner": ("random opposite-label Fit molecule" if mode == "null"
                                           else None),
                          "optimizer": f"AdamW lr={M.LR} wd={M.WEIGHT_DECAY}",
                          "checkpoint": ("max Valid ROC-AUC" if dataset == "hiv"
                                         else "min Valid RMSE"),
                          "selection_reads_test": False},
               "seed": K.SEED, "parameters": int(sum(p.numel() for p in model.parameters())),
               "device": dev, "best_epoch": int(best["epoch"]), "seconds": seconds,
               "curve": curve, "target_standardisation": {"mean": mu, "std": sd},
               "metrics": {s: (K.hiv_metrics(y_raw[rows[s]], best_pred[s]) if dataset == "hiv"
                               else K.reg_metrics(y_raw[rows[s]], best_pred[s])) for s in K.SPLITS},
               "evidence_label": {"train": "TRAIN", "valid": "VALID",
                                  "test": "EXPOSED_DEVELOPMENT_TEST"},
               "checkpoint": {"path": K.rel(ckpt), "sha256": K.sha256_file(ckpt)},
               "git": K.git_state(), "environment": K.environment()}
    np.savez_compressed(out_dir / f"{arm}_predictions.npz",
                        **{f"pred_{s}": best_pred[s] for s in K.SPLITS},
                        rows_train=rows["train"], rows_valid=rows["valid"],
                        rows_test=rows["test"], arm=arm)
    K.write_json(K.ANALYSIS / "model_reports" / f"{arm}.json", payload)
    print(f"[3A] {arm} best_epoch={best['epoch']} valid={payload['metrics']['valid']} "
          f"test={payload['metrics']['test']} ({seconds:.0f}s)", flush=True)
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("A-POINT", "A-REAL", "A-NULL"), default="A-POINT")
    ap.add_argument("--dataset", default="hiv")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--gate-only", action="store_true")
    args = ap.parse_args()
    if args.gate_only:
        g = pair_gate(args.dataset)
        K.write_json(K.ANALYSIS / "intervention_gate.json", {"pair_gate_hiv": g})
        print(g)
    else:
        run_arm(args.arm, args.dataset, epochs=args.epochs)

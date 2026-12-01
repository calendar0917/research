"""Analysis for SOAN v0: main metrics, bootstrap, Valid groups, traceability.

Runs after both formal checkpoints exist.  It reads only Train/Valid caches,
the frozen checkpoints and the Valid predictions; it never touches Test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import soan_batch as B  # noqa: E402
import soan_checks as K  # noqa: E402
import soan_common as C  # noqa: E402
import soan_data as D  # noqa: E402
import soan_model as M  # noqa: E402
import soan_train as T  # noqa: E402

ARMS = {"SOAN": "SOAN_s0", "FLAT": "FLAT_s0"}
N_BOOT = 2000
BOOT_SEED = 0


def _run_path(arm: str, tag: str = "") -> Path:
    return C.RUNS / (ARMS[arm] + (f"_{tag}" if tag else ""))


def load_run(arm: str, tag: str = "") -> dict:
    run = _run_path(arm, tag)
    out = {"dir": str(run), "arm": arm}
    for name in ("train.json", "score.json"):
        p = run / name
        if not p.exists():
            raise FileNotFoundError(p)
        out[name.replace(".json", "")] = C.read_json(p)
    for name in ("best.pt", "final.pt", "curve.csv"):
        p = run / name
        if not p.exists():
            raise FileNotFoundError(p)
        out[name] = str(p)
        out[name + "_sha256"] = C.sha256_file(p)
    for name in ("valid_best.npz", "valid_final.npz", "train_best.npz"):
        p = run / "predictions" / name
        if p.exists():
            out[name] = str(p)
            out[name + "_sha256"] = C.sha256_file(p)
    return out


def _load_npz(path: str) -> dict:
    z = np.load(path)
    return {k: z[k] for k in z.files}


def bootstrap_paired(
    y: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> dict:
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    a = np.asarray(pred_a, dtype=np.float64).reshape(-1)
    b = np.asarray(pred_b, dtype=np.float64).reshape(-1)
    if not (len(y) == len(a) == len(b)):
        raise ValueError("bootstrap shapes")
    ea = np.abs(a - y)
    eb = np.abs(b - y)
    rng = np.random.default_rng(int(seed))
    n = len(y)
    diffs = np.empty(int(n_boot), dtype=np.float64)
    maes_a = np.empty(int(n_boot), dtype=np.float64)
    maes_b = np.empty(int(n_boot), dtype=np.float64)
    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        maes_a[i] = ea[idx].mean()
        maes_b[i] = eb[idx].mean()
        diffs[i] = maes_a[i] - maes_b[i]
    return {
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_molecules": int(n),
        "observed_mae_a": float(ea.mean()),
        "observed_mae_b": float(eb.mean()),
        "observed_diff_a_minus_b": float(ea.mean() - eb.mean()),
        "diff_mean": float(diffs.mean()),
        "diff_median": float(np.median(diffs)),
        "diff_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
        "diff_ci95_onesided_low": float(np.percentile(diffs, 5.0)),
        "fraction_a_better": float((diffs < 0).mean()),
        "mae_a_ci95": [float(np.percentile(maes_a, 2.5)), float(np.percentile(maes_a, 97.5))],
        "mae_b_ci95": [float(np.percentile(maes_b, 2.5)), float(np.percentile(maes_b, 97.5))],
        "paired_molecule_resampling": True,
    }


def _group_mae(y, pred, mask) -> dict:
    mask = np.asarray(mask, dtype=bool)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mae": None, "sum_ae": 0.0, "share_total_ae": None}
    ae = np.abs(np.asarray(pred, dtype=np.float64)[mask] - np.asarray(y, dtype=np.float64)[mask])
    total = float(np.abs(np.asarray(pred, dtype=np.float64) - np.asarray(y, dtype=np.float64)).sum())
    return {
        "n": n,
        "mae": float(ae.mean()),
        "sum_ae": float(ae.sum()),
        "share_total_ae": float(ae.sum() / total) if total > 0 else None,
    }


def build_group_table(
    y: np.ndarray,
    preds: Mapping[str, np.ndarray],
    exact_unseen: np.ndarray,
    k2_unseen: np.ndarray,
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    groups = {
        "exact_all_seen": ~exact_unseen,
        "exact_has_unseen": exact_unseen,
        "k2_all_seen": ~k2_unseen,
        "k2_has_unseen": k2_unseen,
        "all_valid": np.ones(len(y), dtype=bool),
        "exact_unseen_and_k2_unseen": exact_unseen & k2_unseen,
        "exact_unseen_k2_seen": exact_unseen & ~k2_unseen,
        "exact_seen_k2_unseen": ~exact_unseen & k2_unseen,
    }
    for gname, mask in groups.items():
        for model, pred in preds.items():
            rec = {"group": gname, "model": model, "n": int(np.asarray(mask).sum())}
            rec.update(_group_mae(y, pred, mask))
            rows.append(rec)
    crosstab = {
        "exact_unseen": int(exact_unseen.sum()),
        "k2_unseen": int(k2_unseen.sum()),
        "both": int((exact_unseen & k2_unseen).sum()),
        "exact_only": int((exact_unseen & ~k2_unseen).sum()),
        "k2_only": int((~exact_unseen & k2_unseen).sum()),
        "neither": int((~exact_unseen & ~k2_unseen).sum()),
        "n": int(len(y)),
    }
    return rows, crosstab


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def traceability(
    valid_cache: Mapping[str, Any],
    train_cache: Mapping[str, Any],
    catalog: Mapping[str, Any],
    a_r: torch.Tensor,
    run: Mapping[str, Any],
    *,
    device,
    n_rows: int = 3,
) -> dict:
    n_valid = int(valid_cache["n_molecules"])
    ranked = sorted(range(n_valid), key=lambda r: _sha256_text(f"soan-v0-trace-{r}"))
    rows = ranked[: int(n_rows)]
    init_path = C.CACHE / ("init_state.pt")
    init_doc = torch.load(init_path, map_location="cpu", weights_only=False)
    model = M.build_model("soan", seed=T.SEED, device=device, init_state=init_doc["state_dict"])
    ck = torch.load(run["best.pt"], map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    out_rows = []
    for row in rows:
        mini = K.mini_cache_from_row(valid_cache, catalog, int(row))
        mini_dev = D.cache_to_device(mini, device)
        batch = B.make_batch(mini_dev, catalog, [0], a_r=a_r)
        with torch.no_grad():
            pred, aux = model(batch, return_aux=True)
        # naive independent assembly from each real instance's content
        m = batch["m_max"]
        A = torch.zeros(m, m, M.PAIR_WIDTH, device=device)
        Cc = torch.zeros(m, m, device=device)
        types = batch["inst_type"].detach().cpu().numpy()
        sizes = batch["inst_size"].detach().cpu().numpy()
        ptr = batch["inst_node_ptr"].detach().cpu().numpy()
        nodes = batch["inst_nodes"].detach().cpu().numpy()
        pair_contrib: dict[tuple[int, int], list[dict]] = {}
        instances = []
        for k in range(len(types)):
            tid = int(types[k])
            s = int(sizes[k])
            node = nodes[int(ptr[k]) : int(ptr[k]) + s].astype(np.int64)
            st = int(catalog["type_atom_ptr"][tid])
            at = catalog["type_atom"][st : st + s].long()
            sh = catalog["type_shell"][st : st + s].long()
            pp = int(catalog["type_pair_ptr"][tid])
            bo = catalog["type_bond"][pp : pp + s * s].reshape(s, s).long()
            di = catalog["type_dist"][pp : pp + s * s].reshape(s, s).long()
            group = {
                "atom": at[None].to(device),
                "shell": sh[None].to(device),
                "bond": bo[None].to(device),
                "dist": di[None].to(device),
                "s": s,
                "slots": torch.zeros(1, dtype=torch.long, device=device),
            }
            with torch.no_grad():
                Kk = model.local_operator(group).reshape(s, s, M.PAIR_WIDTH)
            A[node[:, None], node[None, :]] += Kk
            Cc[node[:, None], node[None, :]] += 1
            support = int(catalog["type_support_train"][tid])
            seen = bool(catalog["type_seen_train"][tid])
            instances.append(
                {
                    "root": int(batch["inst_root"][k]),
                    "type_id": tid,
                    "size": s,
                    "train_support": support,
                    "seen_in_train": seen,
                    "global_nodes": node.tolist(),
                    "n_ordered_pairs_covered": int(s * s),
                }
            )
            for li in range(s):
                for lj in range(s):
                    pair_contrib.setdefault((int(node[li]), int(node[lj])), []).append(
                        {
                            "instance_index": k,
                            "type_id": tid,
                            "local_i": li,
                            "local_j": lj,
                            "contribution_mean": float(Kk[li, lj].mean().item()),
                            "contribution_norm": float(Kk[li, lj].norm().item()),
                        }
                    )
        cov = Cc
        A_mean = A / cov.clamp_min(1.0).unsqueeze(-1)
        with torch.no_grad():
            bpair = model.full_pair_state(batch)
            pos = model.positional(batch)
            X0 = torch.where((cov > 0).unsqueeze(-1), A_mean, bpair) + pos
            X0 = X0 * batch["pair_valid"].unsqueeze(-1)
        max_x0 = float((X0 - aux["X0"]).abs().max().item())
        # examples where multiple real local structures reach the same global pair
        multi = []
        for (i, j), contribs in sorted(pair_contrib.items()):
            if i == j or len(contribs) < 2:
                continue
            multi.append(
                {
                    "global_pair": [int(i), int(j)],
                    "coverage_C": int(len(contribs)),
                    "contributions": contribs,
                    "assembled_mean_norm": float(A_mean[i, j].norm().item()),
                }
            )
            if len(multi) >= 4:
                break
        out_rows.append(
            {
                "row": int(row),
                "row_trace_hash": _sha256_text(f"soan-v0-trace-{row}"),
                "n_atoms": int(batch["n_atoms"][0]),
                "n_bonds": int(batch["n_bonds"][0]),
                "prediction": float(pred[0]),
                "n_instances": int(len(types)),
                "n_unseen_instances": int((~batch["inst_seen_train"]).sum().item()),
                "instances": instances,
                "multi_structure_pairs": multi,
                "independent_recompute_max_abs_X0_error": max_x0,
                "C_matrix": Cc.detach().int().cpu().tolist(),
            }
        )
    # same seen type in two different molecules: identical operator content/numerics
    def rows_with_type(cache, tid, max_rows=100000):
        found = []
        ip = np.asarray(cache["inst_ptr"])
        it = np.asarray(cache["inst_type"])
        for r in range(min(int(cache["n_molecules"]), max_rows)):
            a0, a1 = int(ip[r]), int(ip[r + 1])
            if int(tid) in it[a0:a1].tolist():
                found.append(r)
            if len(found) >= 2:
                break
        return found

    same_type = None
    if out_rows:
        candidate_tids = []
        for out in out_rows:
            for inst in out["instances"]:
                tid = int(inst["type_id"])
                if bool(catalog["type_seen_train"][tid]) and tid not in candidate_tids:
                    candidate_tids.append(tid)
        for tid in candidate_tids:
            found = rows_with_type(valid_cache, tid)
            if len(found) >= 2:
                same_type = ("valid", tid, found[:2])
                break
        if same_type is None:
            for tid in candidate_tids:
                found = rows_with_type(train_cache, tid)
                if len(found) >= 2:
                    same_type = ("train", tid, found[:2])
                    break
    same_type_doc = None
    if same_type is not None:
        dataset, tid, two_rows = same_type
        src_cache = valid_cache if dataset == "valid" else train_cache
        vals = []
        for r in two_rows:
            mini = D.cache_to_device(K.mini_cache_from_row(src_cache, catalog, int(r)), device)
            batch = B.make_batch(mini, catalog, [0], a_r=a_r)
            with torch.no_grad():
                _, aux = model(batch, return_aux=True)
            slots = (batch["unique_type"] == int(tid)).nonzero(as_tuple=False).reshape(-1)
            if len(slots) != 1:
                continue
            slot = int(slots[0])
            base = int(batch["type_base"][slot])
            stride = int(batch["type_stride"][slot])
            kk = aux["Kcat"][base : base + stride * stride].reshape(stride, stride, M.PAIR_WIDTH)
            vals.append({"row": int(r), "K": kk.detach().cpu()})
        if len(vals) == 2:
            same_type_doc = {
                "dataset": dataset,
                "type_id": int(tid),
                "rows": [v["row"] for v in vals],
                "train_support": int(catalog["type_support_train"][tid]),
                "seen_in_train": bool(catalog["type_seen_train"][tid]),
                "max_abs_K_diff_between_molecules": float((vals[0]["K"] - vals[1]["K"]).abs().max()),
                "note": "the same exact type is computed once per batch from identical content, so its operator is numerically identical",
            }
    return {
        "selection": "three Valid rows with the smallest sha256('soan-v0-trace-' + row)",
        "rows": out_rows,
        "same_seen_type_across_molecules": same_type_doc,
        "max_abs_independent_X0_error": max(
            [r["independent_recompute_max_abs_X0_error"] for r in out_rows], default=None
        ),
        "interpretation_limit": "latent channels are not interpreted as physical properties or causal contributions",
    }


def write_predictions_csv(
    path: Path,
    y: np.ndarray,
    preds_best: Mapping[str, np.ndarray],
    preds_final: Mapping[str, np.ndarray],
    valid_cache: Mapping[str, Any],
    k2: Mapping[str, Any],
) -> None:
    n_atoms = np.asarray(valid_cache["n_atoms"])
    n_bonds = np.asarray(valid_cache["n_bonds"])
    mol_unseen = np.asarray(valid_cache["mol_unseen_count"])
    mol_inst = np.asarray(valid_cache["mol_inst_count"])
    exact_frac = mol_unseen / np.maximum(mol_inst, 1)
    k2_flag = np.asarray(k2["valid_k2_unseen_flag"], dtype=int)
    k2_frac = np.asarray(k2["valid_k2_unseen_frac"], dtype=float)
    fields = [
        "row",
        "y",
        "pred_soan_best",
        "pred_flat_best",
        "pred_soan_final",
        "pred_flat_final",
        "exact_unseen",
        "exact_unseen_instance_fraction",
        "exact_unseen_instance_count",
        "exact_instance_count",
        "k2_unseen",
        "k2_unseen_atom_fraction",
        "n_atoms",
        "n_bonds",
    ]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for i in range(len(y)):
            w.writerow(
                {
                    "row": i,
                    "y": float(y[i]),
                    "pred_soan_best": float(preds_best["SOAN"][i]),
                    "pred_flat_best": float(preds_best["FLAT"][i]),
                    "pred_soan_final": float(preds_final["SOAN"][i]),
                    "pred_flat_final": float(preds_final["FLAT"][i]),
                    "exact_unseen": int(mol_unseen[i] > 0),
                    "exact_unseen_instance_fraction": float(exact_frac[i]),
                    "exact_unseen_instance_count": int(mol_unseen[i]),
                    "exact_instance_count": int(mol_inst[i]),
                    "k2_unseen": int(k2_flag[i]),
                    "k2_unseen_atom_fraction": float(k2_frac[i]),
                    "n_atoms": int(n_atoms[i]),
                    "n_bonds": int(n_bonds[i]),
                }
            )


def write_curves_plot(path: Path, curves: Mapping[str, list[dict]], best: Mapping[str, dict]) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig, ax = plt.subplots(1, 1, figsize=(7.2, 4.0))
    for model, curve in curves.items():
        ep = [int(r["epoch"]) for r in curve]
        val = [float(r["valid_mae"]) for r in curve]
        ax.plot(ep, val, label=f"{model} best={best[model]['valid_mae']:.6f}", linewidth=1.4)
    ax.set_xlabel("epoch")
    ax.set_ylabel("Valid raw-y MAE")
    ax.set_title("SOAN v0 — full Official Valid MAE")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto")
    args = p.parse_args(argv)
    tag = args.tag or ""
    device = C.get_device(args.device)
    cfg = C.load_config()
    train = D.load_cache("train", tag)
    valid = D.load_cache("valid", tag)
    catalog = D.load_catalog(tag)
    catalog_dev = D.catalog_to_device(catalog, device)
    stats = C.read_json(C.ANALYSIS / (f"frozen_stats_{tag}.json" if tag else "frozen_stats.json"))
    a_r = torch.tensor([stats["a_r"][g] for g in D.GROUP_NAMES], dtype=torch.float32)
    runs = {arm: load_run(arm, tag) for arm in ARMS}
    y = np.asarray(valid["labels"], dtype=np.float64)
    best_preds = {}
    final_preds = {}
    for arm, run in runs.items():
        vb = _load_npz(run["valid_best.npz"])
        vf = _load_npz(run["valid_final.npz"])
        rows = np.asarray(vb["row"])
        if not np.array_equal(rows, np.arange(len(y))):
            raise RuntimeError(f"{arm}: valid row order mismatch")
        if not np.allclose(np.asarray(vb["y"]), y, atol=0, rtol=0):
            raise RuntimeError(f"{arm}: valid y mismatch")
        if not np.allclose(np.asarray(vf["y"]), y, atol=0, rtol=0):
            raise RuntimeError(f"{arm}: final y mismatch")
        best_preds[arm] = np.asarray(vb["pred"], dtype=np.float64)
        final_preds[arm] = np.asarray(vf["pred"], dtype=np.float64)
    # main metric table
    main_rows = []
    for arm, run in runs.items():
        tr = run["train"]
        sc = run["score"]
        audit = tr["parameter_audit"]
        main_rows.append(
            {
                "model": arm,
                "params": int(audit["parameters"]),
                "effective_params": int(audit["effective_parameters"]),
                "best_valid_mae": float(tr["best"]["valid_mae"]),
                "best_epoch": int(tr["best"]["epoch"]),
                "final_valid_mae": float(sc["final"]["valid_mae"]),
                "train_mae_best_eval_mode": float(sc["best"]["train_mae_eval_mode"]),
                "train_mae_final_eval_mode": float(sc["final"]["train_mae_eval_mode"]),
                "gpu_hours": float(tr.get("gpu_hours", 0.0)),
                "wall_seconds": float(tr.get("wall_seconds_runner", tr.get("total_seconds", 0.0))),
                "updates": int(tr["updates"]),
                "epochs": int(tr["epochs"]),
                "inference_ms_per_molecule_valid_best": float(sc["best"]["valid_cost"]["ms_per_molecule"]),
                "peak_memory_mib": float(tr.get("peak_memory_mib", 0.0)),
                "type_reuse_fraction_mean": float(tr.get("type_reuse_fraction_mean", float("nan")))
                if arm == "SOAN"
                else "",
                "local_type_reuse_used": bool(arm == "SOAN"),
                "best_checkpoint_sha256": sc["best"]["sha256"],
                "final_checkpoint_sha256": sc["final"]["sha256"],
            }
        )
    main_csv = C.ANALYSIS / "main_metrics.csv"
    with open(main_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(main_rows[0].keys()))
        w.writeheader()
        for r in main_rows:
            w.writerow(r)
    # bootstrap
    boot_best = bootstrap_paired(y, best_preds["SOAN"], best_preds["FLAT"])
    boot_final = bootstrap_paired(y, final_preds["SOAN"], final_preds["FLAT"])
    # groups
    exact_unseen = np.asarray(valid["mol_unseen_count"]) > 0
    k2 = D.historical_k2_unseen(train, valid)
    k2_unseen = np.asarray(k2["valid_k2_unseen_flag"], dtype=bool)
    group_rows, crosstab = build_group_table(
        y,
        {"SOAN_best": best_preds["SOAN"], "FLAT_best": best_preds["FLAT"],
         "SOAN_final": final_preds["SOAN"], "FLAT_final": final_preds["FLAT"]},
        exact_unseen,
        k2_unseen,
    )
    group_csv = C.ANALYSIS / "valid_group_metrics.csv"
    with open(group_csv, "w", newline="", encoding="utf-8") as fh:
        fields = ["group", "model", "n", "mae", "sum_ae", "share_total_ae"]
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in group_rows:
            w.writerow({k: r.get(k) for k in fields})
    # predictions csv
    write_predictions_csv(
        C.ANALYSIS / "predictions_valid_best.csv",
        y,
        best_preds,
        final_preds,
        valid,
        k2,
    )
    # curves
    curves = {}
    for arm, run in runs.items():
        with open(run["curve.csv"], newline="", encoding="utf-8") as fh:
            curves[arm] = list(csv.DictReader(fh))
    plot_ok = write_curves_plot(
        C.ANALYSIS / "curves.png", curves, {arm: runs[arm]["train"]["best"] for arm in ARMS}
    )
    # traceability
    trace = traceability(valid, train, catalog_dev, a_r, runs["SOAN"], device=device, n_rows=3)
    C.write_json(C.ANALYSIS / "traceability.json", trace)
    # summary
    best = {arm: runs[arm]["train"]["best"] for arm in ARMS}
    final = {arm: runs[arm]["score"]["final"] for arm in ARMS}
    soan_flat_best = float(best["SOAN"]["valid_mae"] - best["FLAT"]["valid_mae"])
    soan_flat_final = float(final["SOAN"]["valid_mae"] - final["FLAT"]["valid_mae"])
    checks = C.read_json(C.ANALYSIS / (f"checks_{tag}.json" if tag else "checks.json"))
    summary = {
        "protocol": C.PROTOCOL,
        "created": C.utcnow(),
        "main_table": main_rows,
        "soan_minus_flat_best": soan_flat_best,
        "soan_minus_flat_final": soan_flat_final,
        "best_direction_consistent": bool(soan_flat_best < 0 and soan_flat_final < 0),
        "bootstrap_best": boot_best,
        "bootstrap_final": boot_final,
        "groups": {"crosstab": crosstab, "rows": group_rows},
        "historical_k2": {
            "n_valid_unseen_molecules": int(k2["n_valid_unseen_molecules"]),
            "n_valid_unseen_atoms": int(k2["n_valid_unseen_atoms"]),
            "n_valid_atoms": int(k2["n_valid_atoms"]),
            "reference_cross_check": k2["reference_cross_check"],
            "definition": k2["definition"],
        },
        "traceability": {
            "path": str(C.ANALYSIS / "traceability.json"),
            "max_abs_independent_X0_error": trace["max_abs_independent_X0_error"],
            "same_seen_type_across_molecules": trace["same_seen_type_across_molecules"],
            "rows": [r["row"] for r in trace["rows"]],
        },
        "checks": {
            "n_checks": int(checks["n_checks"]),
            "n_fail": int(checks["n_fail"]),
            "path": str(C.ANALYSIS / (f"checks_{tag}.json" if tag else "checks.json")),
        },
        "curves_plot": str(C.ANALYSIS / "curves.png") if plot_ok else None,
        "compute": {
            "gpu_hours_formal_sum": float(sum(r["gpu_hours"] for r in main_rows)),
            "wall_seconds_formal_sum": float(sum(r["wall_seconds"] for r in main_rows)),
            "gpu_budget_hours": 4.0,
            "gpu_phase_hard_cap_minutes": 120,
        },
        "test_accessed": False,
    }
    C.write_json(C.ANALYSIS / "summary.json", summary)
    boot_doc = {
        "protocol": C.PROTOCOL,
        "best": boot_best,
        "final": boot_final,
        "definition": "paired molecule bootstrap over the 1,000 Official Valid rows; MAE differences are SOAN-FLAT (negative favours SOAN)",
    }
    C.write_json(C.ANALYSIS / "bootstrap.json", boot_doc)
    # jobs / timing / anomaly provenance
    jobs_path = C.ANALYSIS / "rr_jobs.json"
    jobs = C.read_json(jobs_path)["jobs"] if jobs_path.exists() else []
    formal_jobs = [j for j in jobs if j.get("experiment") in ("soan0-soan", "soan0-flat")]
    check_jobs = [j for j in jobs if j.get("experiment", "").startswith("soan0-checks")]
    formal_start = min(
        (j["created_at"] for j in formal_jobs if j.get("created_at")), default=None
    )
    formal_end = max(
        (j["completed_at"] for j in formal_jobs if j.get("completed_at")), default=None
    )
    formal_phase_seconds = None
    if formal_start and formal_end:
        from datetime import datetime

        formal_phase_seconds = (
            datetime.fromisoformat(formal_end) - datetime.fromisoformat(formal_start)
        ).total_seconds()
    timing_docs = {}
    for arm in ("soan", "flat"):
        tp = C.ANALYSIS / f"timing_{arm}.json"
        if tp.exists():
            td = C.read_json(tp)
            timing_docs[arm] = {
                "path": str(tp),
                "sha256": C.sha256_file(tp),
                "epochs": int(td.get("epochs", 0)),
                "best_valid_mae": float(td["best"]["valid_mae"]) if td.get("best") else None,
                "train_epoch_seconds_mean": float(td.get("train_epoch_seconds_mean", float("nan"))),
                "valid_seconds_mean": float(td.get("valid_seconds_mean", float("nan"))),
                "wall_seconds_runner": float(td.get("wall_seconds_runner", float("nan"))),
                "gpu_hours": float(td.get("gpu_hours", 0.0)),
                "timing_only": bool(td.get("timing_only", True)),
            }
    train_instances = int(catalog["meta"].get("n_train_instances", train["meta"]["n_instances"]))
    n_train_types = int(catalog["n_train_types"])
    # run manifest
    env = runs["SOAN"]["train"].get("environment", {})
    cache_files = {
        "train": D.cache_path("train", tag),
        "valid": D.cache_path("valid", tag),
        "catalog": D.catalog_path(tag),
    }
    manifest = {
        "protocol": C.PROTOCOL,
        "version": C.PROTOCOL_VERSION,
        "created": C.utcnow(),
        "git_commit": env.get("git_commit", C.git_commit()),
        "git_status_short": env.get("git_status_short", C.git_status_short()),
        "environment": env,
        "config": {
            "path": str(C.CONFIG_PATH),
            "sha256": C.sha256_file(C.CONFIG_PATH),
        },
        "data": {
            "source": "official PyG ZINC subset=True",
            "train_rows": int(train["n_molecules"]),
            "valid_rows": int(valid["n_molecules"]),
            "test_rows_accessed": 0,
            "train_label_sha256": C.sha256_array(np.asarray(train["labels"], dtype=np.float32)),
            "valid_label_sha256": C.sha256_array(np.asarray(valid["labels"], dtype=np.float32)),
            "train_cache_sha256": C.sha256_file(cache_files["train"]),
            "valid_cache_sha256": C.sha256_file(cache_files["valid"]),
            "catalog_sha256": C.sha256_file(cache_files["catalog"]),
            "n_train_types": int(catalog["n_train_types"]),
            "n_total_types": int(catalog["n_types"]),
            "n_valid_only_types": int(catalog["n_types"] - catalog["n_train_types"]),
            "frozen_a_r": stats["a_r"],
        },
        "initial_state": {
            "path": str(C.CACHE / (f"init_state_{tag}.pt" if tag else "init_state.pt")),
            "sha256": runs["SOAN"]["train"].get("init_state_sha256"),
            "shared_state_dict": True,
        },
        "batch_plan": runs["SOAN"]["train"].get("batch_plan"),
        "checks": {
            "path": str(C.ANALYSIS / (f"checks_{tag}.json" if tag else "checks.json")),
            "sha256": C.sha256_file(C.ANALYSIS / (f"checks_{tag}.json" if tag else "checks.json")),
            "n_fail": int(checks["n_fail"]),
            "n_checks": int(checks["n_checks"]),
        },
        "runs": {
            arm: {
                "run_dir": run["dir"],
                "checkpoints": {
                    "best_sha256": run["score"]["best"]["sha256"],
                    "final_sha256": run["score"]["final"]["sha256"],
                    "best_epoch": int(run["score"]["best"]["epoch"]),
                    "final_epoch": int(run["score"]["final"]["epoch"]),
                },
                "predictions": {
                    "valid_best_sha256": run.get("valid_best.npz_sha256"),
                    "valid_final_sha256": run.get("valid_final.npz_sha256"),
                    "train_best_sha256": run.get("train_best.npz_sha256"),
                },
                "best_valid_mae": float(run["train"]["best"]["valid_mae"]),
                "final_valid_mae": float(run["score"]["final"]["valid_mae"]),
                "train_mae_best_eval_mode": float(run["score"]["best"]["train_mae_eval_mode"]),
                "gpu_hours": float(run["train"].get("gpu_hours", 0.0)),
                "wall_seconds": float(run["train"].get("wall_seconds_runner", 0.0)),
                "peak_memory_mib": float(run["train"].get("peak_memory_mib", 0.0)),
                "inference_ms_per_molecule_valid_best": float(
                    run["score"]["best"]["valid_cost"]["ms_per_molecule"]
                ),
                "type_reuse_fraction_mean": float(
                    run["train"].get("type_reuse_fraction_mean", float("nan"))
                )
                if arm == "SOAN"
                else None,
                "local_type_reuse_used": bool(arm == "SOAN"),
                "parameter_audit": run["train"]["parameter_audit"],
            }
            for arm, run in runs.items()
        },
        "compute": {
            "host": "res",
            "gpus": "2 x NVIDIA A100-SXM4-40GB",
            "formal_runs": 2,
            "formal_gpu_hours_sum": float(sum(r["gpu_hours"] for r in main_rows)),
            "formal_wall_seconds_sum": float(sum(r["wall_seconds"] for r in main_rows)),
            "formal_phase_wall_seconds": formal_phase_seconds,
            "formal_phase_wall_minutes": (formal_phase_seconds / 60.0)
            if formal_phase_seconds is not None
            else None,
            "budget_gpu_hours": 4.0,
            "gpu_phase_hard_cap_minutes": 120,
            "timing_pretest_allowed": True,
            "timing_pretest": timing_docs,
            "training_data_reduced": False,
        },
        "local_type_reuse": {
            "train_instances": train_instances,
            "train_types": n_train_types,
            "dataset_instance_to_type_ratio": float(
                train_instances / max(n_train_types, 1)
            ),
            "within_batch_reuse_fraction_soan_mean": float(
                runs["SOAN"]["train"].get("type_reuse_fraction_mean", float("nan"))
            ),
            "within_batch_unique_types_mean_soan": float(
                np.mean([float(r.get("unique_types_mean", 0.0)) for r in runs["SOAN"]["train"].get("curve", [])])
            )
            if runs["SOAN"]["train"].get("curve")
            else None,
            "reuse_scope": "within-batch only; no cross-step cache",
            "note": "FLAT does not execute local operators; its collator statistic is not a computation-reuse ratio and is reported as N/A in the main table",
        },
        "jobs": jobs,
        "checks_history": check_jobs,
        "engineering_anomalies": [
            {
                "job": "soan0-checks / soan0-checks-2",
                "issue": "check caches stayed on CPU while the check model was on CUDA; numpy conversion of CUDA tensors also failed",
                "effect": "check-only; model, data and formal recipe unchanged",
                "fix": "move check caches/catalog to the selected device; use .detach().cpu() for numpy conversion",
            },
            {
                "job": "soan0-timing-soan / soan0-timing-flat",
                "issue": "scoring crashed on CUDA label -> numpy conversion; while diagnosing it, run_training was found to evaluate the Train cache as the per-epoch validation split",
                "effect": "the failed 2-epoch timing 'valid' numbers were train metrics and are not used; formal runs started only after the validation split was fixed to Official Valid",
                "fix": "explicit valid_cache argument + assertion that the validation cache split is 'valid'; score_checkpoints reloads best.pt and verifies the stored Valid MAE",
            },
            {
                "job": "soan0-analysis",
                "issue": "the one-molecule traceability mini-cache stored cumulative node sizes in inst_ptr instead of the instance count; only a subset of roots was shown",
                "effect": "traceability only; formal training/checkpoints/predictions unaffected; analysis re-run as soan0-analysis-2",
                "fix": "inst_ptr=[0,n_instances], inst_node_ptr=cumsum(sizes); re-run checks and analysis",
            },
        ],
        "checks_gate": {
            "pre_formal_job": "soan0-checks-4",
            "pre_formal_commit": "374926dac8b0d507123c0da34ae09c852cfc8103",
            "pre_formal_n_fail": 0,
            "post_fix_job": "soan0-checks-5",
            "post_fix_commit": "459378fde1eaec506b82c50dcf9f1e3e75a13da9",
            "post_fix_n_fail": 0,
            "note": "soan0-checks-3 predates the validation-split fix and is not the formal gate; checks-4 is the pre-formal gate on the run commit, checks-5 is the post-run recheck",
        },
        "analysis_artifacts": {
            "main_metrics_csv": str(main_csv),
            "valid_group_metrics_csv": str(group_csv),
            "predictions_valid_best_csv": str(C.ANALYSIS / "predictions_valid_best.csv"),
            "bootstrap_json": str(C.ANALYSIS / "bootstrap.json"),
            "summary_json": str(C.ANALYSIS / "summary.json"),
            "traceability_json": str(C.ANALYSIS / "traceability.json"),
            "curves_png": str(C.ANALYSIS / "curves.png") if plot_ok else None,
        },
        "scientific_deviations": [
            "graph-size bucketing (identical for both arms; sample count and supervision weight unchanged)",
            "exact-size local grouping (no padding inside local blocks)",
            "representative local node order with VF2 mapping; automorphism equivariance checked",
            "FLAT has 24 unused shell-row parameters, reported as ineffective",
        ],
        "analysis_provenance": {
            "numerical_analysis_job": "soan0-analysis-2",
            "numerical_analysis_commit": "459378fde1eaec506b82c50dcf9f1e3e75a13da9",
            "metadata_rerun_job": os.environ.get(
                "RR_RUN_ID", "see analysis/rr_jobs.json"
            ),
            "metadata_rerun_commit": env.get("git_commit", C.git_commit()),
            "manifest_regenerated": "GPU metadata rerun; numeric analysis fields are from soan0-analysis-2 and are unchanged",
            "official_test_accessed": False,
        },
        "test_policy": "terminal; Official Test not accessed in this round",
        "historical_references": cfg.get("historical_references", {}),
    }
    C.write_json(C.ANALYSIS / "run_manifest.json", manifest)
    C.log(
        f"[analysis] main best SOAN={best['SOAN']['valid_mae']:.6f} "
        f"FLAT={best['FLAT']['valid_mae']:.6f} diff={soan_flat_best:+.6f}; "
        f"bootstrap CI {boot_best['diff_ci95']}"
    )
    C.log(f"[analysis] wrote {C.ANALYSIS}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

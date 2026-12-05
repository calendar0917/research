"""Correctness checks for the cross-dataset pilot (deliberately minimal).

Twelve checks, each answering a specific failure mode:

1.  ``split_isolation``          official split membership, no Fit/Valid overlap
2.  ``label_isolation``          PCBA cache carries no official-Test row/label;
                                 ZINC labels finite; no NaN inside Fit
3.  ``structure_builder_parity`` my fast R2 builder == frozen GWIC-v0 builder
4.  ``collate_parity``           vectorised batch assembly == explicit assembly
5.  ``graph_scalar_audit``       cached 8 graph descriptors == recomputation
6.  ``pcba_feature_parity``      adapter features == official OGB processed tensors
7.  ``atom_renumbering``         the 440-dim state is invariant to atom relabelling
8.  ``batch_isolation``          a molecule's state/prediction does not depend on
                                 which other molecules share its batch
9.  ``missing_labels``           masked BCE ignores NaN entries exactly
10. ``parameters_and_gradients`` parameter ledger pin, finite loss/gradients
11. ``no_recursive_state``       no recurrent module; ``encode_h`` never reads ``h``
12. ``lipo_forward_parity``      the migrated model reproduces the frozen QSR
                                 checkpoint's Dev predictions on Lipo exactly

Run locally (CPU) before the formal runs; the JSON is committed as evidence.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import r2m_common as C
import r2m_cache as CA
import r2m_data as D
import r2m_model as M
import r2m_sources as S
import r2m_struct as ST


def _sample(rows: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    if rows.size <= k:
        return np.asarray(rows, np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=int(k), replace=False)).astype(np.int64)


def _views(name: str, rows: Sequence[int]) -> list[dict[str, Any]]:
    """Rebuild source views for cache-row ids."""
    if name == "zinc":
        src = S.zinc_source(C.REPO_ROOT / "data" / "ZINC")
        graphs = src["graphs"]["train"] + src["graphs"]["valid"]
        return [S.view_from_zinc(graphs[int(r)], int(r)) for r in rows]
    src = S.pcba_source(C.REPO_ROOT / "data" / "ogb" / "ogbg_molpcba")
    order = np.concatenate([src["split"]["train"], src["split"]["valid"]])
    return [S.view_from_smiles(int(r), src["smiles"][int(order[int(r)])]) for r in rows]


def _model_for(cache: D.Cache, out_dim: int, dropout: float) -> M.R2MModel:
    norm = cache.normalisers(cache.fit_rows[:2000])
    mean_atoms = float(np.mean(np.asarray(cache.arrays["n_atoms"][cache.fit_rows[:2000]],
                                         np.float64)))
    model, _ = M.build(cache.atom_dims, cache.bond_dims, 0, norm, mean_atoms, dropout, out_dim)
    return model.eval()


def check_split_isolation(cache: D.Cache) -> dict[str, Any]:
    meta = cache.meta
    ok = (int(meta["fit_rows"]) + int(meta["eval_rows"]) == int(meta["rows"])
          and np.intersect1d(cache.fit_rows, cache.eval_rows).size == 0)
    return {
        "rows": int(meta["rows"]), "fit_rows": int(meta["fit_rows"]),
        "eval_rows": int(meta["eval_rows"]),
        "official_fit": int(meta["n_fit_official"] or -1),
        "official_eval": int(meta["n_eval_official"] or -1),
        "uses_full_official_train": int(meta["fit_rows"]) == int(meta["n_fit_official"] or -1),
        "overlap": int(np.intersect1d(cache.fit_rows, cache.eval_rows).size),
        "passed": bool(ok),
    }


def check_label_isolation(name: str, cache: D.Cache) -> dict[str, Any]:
    labels = np.asarray(cache.labels)
    if name == "zinc":
        passed = bool(np.isfinite(labels).all())
        return {"finite_labels": float(np.isfinite(labels).mean()),
                "n_nan": int((~np.isfinite(labels)).sum()), "passed": passed}
    src = S.pcba_source(C.REPO_ROOT / "data" / "ogb" / "ogbg_molpcba")
    spec = CA.dataset_spec("pcba")
    fit_orig = spec["rows"]["fit"]
    eval_orig = spec["rows"]["eval"]
    test_orig = np.asarray(src["split"]["test"], np.int64)
    leaked = int(np.intersect1d(np.concatenate([fit_orig, eval_orig]), test_orig).size)
    nan_frac = float((~np.isfinite(labels)).mean())
    return {
        "test_rows_in_cache": leaked,
        "n_test_rows_in_official_split": int(test_orig.size),
        "n_rows": int(labels.shape[0]), "n_tasks": int(labels.shape[1]),
        "nan_fraction": nan_frac,
        "fit_rows_all_have_a_label": bool(np.isfinite(labels[cache.fit_rows]).any(axis=1).all()),
        "test_rows_loaded": False,
        "passed": bool(leaked == 0 and labels.shape[1] == 128),
    }


def check_structure_builder_parity(name: str, k: int) -> dict[str, Any]:
    import gwic_structure as GS

    if name == "zinc":
        rows = _sample(np.arange(1200), k)
    else:
        rows = _sample(np.arange(40000), k)
    views = _views(name, rows)
    fields = ("dist1_atoms", "dist1_ptr", "dist2_atoms", "dist2_ptr", "path_cat",
              "path_end_type", "path_closure", "path_end_atom", "path_ptr",
              "r2_bond", "r2_bond_bucket", "r2_bond_ptr")
    bad: list[str] = []
    for view in views:
        mine = ST.build_fast(view)
        padded = dict(view)
        # the frozen builder indexes atom_feat[:,7]; pad non-OGB inputs with zeros
        feat = np.asarray(view["atom_feat"], np.int64)
        if feat.shape[1] < 9:
            pad = np.zeros((feat.shape[0], 9 - feat.shape[1]), np.int64)
            padded["atom_feat"] = np.concatenate([feat, pad], axis=1)
        bfeat = np.asarray(view["bond_feat"], np.int64)
        if bfeat.shape[1] < 3:
            padded["bond_feat"] = np.concatenate(
                [bfeat, np.zeros((bfeat.shape[0], 3 - bfeat.shape[1]), np.int64)], axis=1)
        padded["graph_cycle_rank"] = int(round(float(view["graph_scalars"][2])))
        padded["graph_n_components"] = int(round(float(view["graph_scalars"][3])))
        ref = GS.build_molecule_struct(padded)
        for field in fields:
            if not np.array_equal(np.asarray(mine[field]), np.asarray(getattr(ref, field))):
                bad.append(f"row {int(view['row'])} {field}")
                break
    return {"dataset": name, "molecules": int(len(views)), "mismatches": bad[:5],
            "n_mismatch": int(len(bad)), "fields": list(fields), "passed": not bad}


def check_collate_parity(name: str, cache: D.Cache, k: int = 6) -> dict[str, Any]:
    rows = _sample(cache.fit_rows, k, seed=3)
    batch = D.collate(cache, rows)
    structs = [ST.build_fast(v) for v in _views(name, rows)]
    ref = D.collate_structs(structs, graph_scalars=cache.graph_scalars(rows))
    keys = ("atom_feat", "atom_scalars", "bond_feat", "bond_index", "atom_mol", "bond_mol",
            "graph_scalars", "dist1_atoms", "dist1_seg", "dist2_atoms", "dist2_seg",
            "path_cat", "path_end_type", "path_closure", "path_end_atom", "path_seg",
            "r2_bond", "r2_seg", "r2_bucket_seg")
    bad = []
    for key in keys:
        a = batch[key]
        b = ref[key]
        if a.shape != b.shape or not torch.equal(a, b):
            bad.append(key)
    return {"dataset": name, "rows": rows.tolist(), "keys": list(keys),
            "mismatches": bad, "passed": not bad}


def check_graph_scalar_audit(name: str, cache: D.Cache, k: int = 200) -> dict[str, Any]:
    rows = _sample(cache.fit_rows, k, seed=5)
    cached = cache.graph_scalars(rows)
    recomputed = cache.graph_scalars_recomputed(rows)
    delta = float(np.max(np.abs(cached - recomputed)))
    return {"dataset": name, "molecules": int(rows.size), "max_abs_delta": delta,
            "passed": bool(delta < 1e-6)}


def check_pcba_feature_parity(k: int = 48) -> dict[str, Any]:
    from ogb.graphproppred import GraphPropPredDataset

    src = S.pcba_source(C.REPO_ROOT / "data" / "ogb" / "ogbg_molpcba")
    spec = CA.dataset_spec("pcba")
    dataset = GraphPropPredDataset(name="ogbg-molpcba",
                                   root=str(C.REPO_ROOT / "data" / "ogb"))
    picks = [(0, int(spec["rows"]["fit"][i])) for i in range(0, 20000, 20000 // (k // 2))]
    picks += [(1, int(spec["rows"]["eval"][i])) for i in range(0, 5000, 5000 // (k // 2))]
    bad = []
    for part, orig in picks:
        view = S.view_from_smiles(0, src["smiles"][orig])
        graph, _labels = dataset[orig]
        node = np.asarray(graph["node_feat"], np.int64)
        edge_index = np.asarray(graph["edge_index"], np.int64)
        edge_feat = np.asarray(graph["edge_feat"], np.int64)
        # bond direction is immaterial to the encoder (symmetric inputs), so the
        # audit compares the multiset of unordered endpoint pairs with features
        mine = sorted((min(int(u), int(v)), max(int(u), int(v)),
                       tuple(int(x) for x in feat))
                      for u, v, feat in zip(view["bond_u"], view["bond_v"],
                                            view["bond_feat"]))
        seen: dict[tuple[int, int], tuple[int, ...]] = {}
        for i in range(edge_index.shape[1]):
            key = (min(int(edge_index[0, i]), int(edge_index[1, i])),
                   max(int(edge_index[0, i]), int(edge_index[1, i])))
            if key not in seen:      # OGB stores each bond in both directions
                seen[key] = tuple(int(x) for x in edge_feat[i])
        ref = sorted((a, b, f) for (a, b), f in seen.items())
        ok = (np.array_equal(view["atom_feat"], node) and mine == ref
              and view["n_atoms"] == node.shape[0])
        if not ok:
            bad.append(int(orig))
    return {"molecules": len(picks), "mismatches": bad, "passed": not bad,
            "source": "official ogbg-molpcba processed tensors"}


def check_atom_renumbering(name: str, cache: D.Cache, k: int = 5) -> dict[str, Any]:
    out_dim = 1 if name == "zinc" else 128
    model = _model_for(cache, out_dim, 0.0)
    rows = _sample(cache.fit_rows, k, seed=7)
    views = _views(name, rows)
    worst_u, worst_y = 0.0, 0.0
    for i, view in enumerate(views):
        perm = np.random.default_rng(100 + i).permutation(int(view["n_atoms"]))
        inv = np.empty_like(perm)
        inv[perm] = np.arange(perm.size)
        pv = dict(view)
        pv["atom_feat"] = np.asarray(view["atom_feat"])[perm]
        pv["atom_scalars"] = np.asarray(view["atom_scalars"])[perm]
        pv["degree"] = np.asarray(view["degree"])[perm]
        pv["min_ring"] = np.asarray(view["min_ring"])[perm]
        pv["in_cycle"] = np.asarray(view["in_cycle"])[perm]
        pv["bond_u"] = inv[np.asarray(view["bond_u"])]
        pv["bond_v"] = inv[np.asarray(view["bond_v"])]
        a = D.collate_structs([ST.build_fast(view)],
                              graph_scalars=[np.asarray(view["graph_scalars"], np.float32)])
        b = D.collate_structs([ST.build_fast(pv)],
                              graph_scalars=[np.asarray(view["graph_scalars"], np.float32)])
        with torch.no_grad():
            ua = model(a, drop=False)["U"].double().numpy()
            ub = model(b, drop=False)["U"].double().numpy()
        worst_u = max(worst_u, float(np.max(np.abs(ua - ub))))
    return {"dataset": name, "molecules": int(len(views)),
            "max_abs_state_delta": worst_u, "passed": bool(worst_u < 1e-5)}


def check_batch_isolation(name: str, cache: D.Cache, k: int = 6) -> dict[str, Any]:
    out_dim = 1 if name == "zinc" else 128
    model = _model_for(cache, out_dim, 0.0)
    rows = _sample(cache.fit_rows, k, seed=11)
    with torch.no_grad():
        single_u = []
        single_y = []
        for r in rows:
            out = model(D.collate(cache, [int(r)]), drop=False)
            single_u.append(out["U"].double().numpy()[0])
            single_y.append(out["yhat"].double().numpy().reshape(-1))
        joint = model(D.collate(cache, rows), drop=False)
        joint_u = joint["U"].double().numpy()
        joint_y = joint["yhat"].double().numpy().reshape(k, -1)
    du = float(np.max(np.abs(np.stack(single_u) - joint_u)))
    dy = float(np.max(np.abs(np.stack(single_y) - joint_y)))
    return {"dataset": name, "rows": rows.tolist(), "max_abs_state_delta": du,
            "max_abs_pred_delta": dy, "passed": bool(du < 1e-5 and dy < 1e-5)}


def check_missing_labels(cache: D.Cache, k: int = 8) -> dict[str, Any]:
    import pc_metrics as MET

    rows = _sample(cache.fit_rows, k, seed=13)
    labels = np.asarray(cache.labels)[rows]
    batch = D.collate(cache, rows)
    logits = torch.linspace(-1.0, 1.0, batch["n_molecules"] * 128).reshape(
        batch["n_molecules"], 128)
    y = torch.as_tensor(labels, dtype=torch.float32)
    full = MET.masked_bce_loss(logits, y)
    mask = torch.isfinite(y)
    manual = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask])
    # dropping one molecule from the target must equal dropping its entries
    drop = 0
    keep = torch.ones(batch["n_molecules"], dtype=torch.bool)
    keep[drop] = False
    y2 = y.clone()
    y2[drop] = float("nan")
    dropped = MET.masked_bce_loss(logits, y2)
    manual_dropped = torch.nn.functional.binary_cross_entropy_with_logits(
        logits[keep][mask[keep]], y[keep][mask[keep]])
    n_observed = int(mask.sum())
    return {"observed_entries": n_observed,
            "observed_fraction": float(mask.float().mean()),
            "loss_matches_manual": bool(torch.allclose(full, manual, atol=1e-6)),
            "dropped_row_loss_matches_manual": bool(
                torch.allclose(dropped, manual_dropped, atol=1e-6)),
            "nan_in_logits": bool(torch.isnan(full)),
            "passed": bool(torch.allclose(full, manual, atol=1e-6)
                           and torch.allclose(dropped, manual_dropped, atol=1e-6)
                           and not bool(torch.isnan(full)))}


def check_parameters_and_gradients(name: str, cache: D.Cache) -> dict[str, Any]:
    cfg = C.read_json(C.CONFIG_PATH)
    ds_cfg = cfg["datasets"][name]
    model = _model_for(cache, int(ds_cfg["out_dim"]), float(ds_cfg["recipe"]["dropout"]))
    model.train()
    rows = _sample(cache.fit_rows, 4, seed=17)
    batch = D.collate(cache, rows)
    out = model(batch, drop=True)
    y = torch.as_tensor(np.asarray(cache.labels)[rows], dtype=torch.float32)
    if name == "zinc":
        loss = torch.nn.functional.l1_loss(out["yhat"].view(-1), y.view(-1))
    else:
        import pc_metrics as MET

        loss = MET.masked_bce_loss(out["yhat"], y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    finite = bool(np.isfinite(float(loss)) and all(bool(torch.isfinite(g).all()) for g in grads))
    total = sum(float(g.abs().sum()) for g in grads)
    ledger = model.ledger()
    return {"dataset": name, "params": ledger,
            "expected": int(ds_cfg["expected_params"]),
            "loss": float(loss), "grad_sum_abs": total,
            "n_trainable_tensors": len(grads), "finite": finite,
            "passed": bool(ledger["total"] == int(ds_cfg["expected_params"]) and finite
                           and total > 0)}


def check_no_recursive_state(name: str, cache: D.Cache) -> dict[str, Any]:
    model = _model_for(cache, 1 if name == "zinc" else 128, 0.0)
    info = M.no_recursive_state(model)
    info["passed"] = bool(not info["recurrent_modules"]
                          and not info["encode_h_mentions_h_as_input"]
                          and not info["encode_h_reads_own_h"])
    info["dataset"] = name
    return info


def check_lipo_forward_parity(k: int = 96) -> dict[str, Any]:
    """Load the frozen QSR MLP checkpoint into this round's model and compare."""
    import qsr_data as QD
    import qsr_model as QM
    import qsr_common as QC

    checkpoint = C.QSR_ROUND / "results" / "mlp" / "state_best.pt"
    if not checkpoint.is_file():
        return {"skipped": f"missing {checkpoint}", "passed": None}
    lipo_raw = C.REPO_ROOT / "tracks" / "structural-query-learning" / "data" / \
        "ogbg_mollipo_sq-pilot-cache-v1.npz"
    if not lipo_raw.is_file():
        return {"skipped": f"missing {lipo_raw}", "passed": None}
    data = QD.load_bundle()
    bundle, raw = data["bundle"], data["raw"]
    dev_rows = np.asarray(bundle.eval_rows, np.int64)[:k]
    structs = QC.GS.build_all(raw, dev_rows)
    atom_dims, bond_dims = QC.RD.GD.atom_bond_dims()
    norm = QD.normalisers(bundle)
    mean_atoms = float(data["mean_fit_atom_count"])
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)

    mine, _ = M.build(atom_dims, bond_dims, int(payload.get("epoch") and 0), norm,
                      mean_atoms, 0.1, 1)
    mine.load_state_dict(payload["state"], strict=True)
    mine.eval()
    ref = QM.QsrModel("MLP", atom_dims, bond_dims, 0, norm,
                      {**C.gwic_dims(), "mean_fit_atom_count": mean_atoms}, dropout=0.1)
    ref.load_state_dict(payload["state"], strict=True)
    ref.eval()

    batch = QD.collate(dev_rows.tolist(), structs, raw)
    with torch.no_grad():
        out_mine = mine(batch, drop=False)
        out_ref = ref(batch, drop=False)
    du = float(torch.max(torch.abs(out_mine["U"] - out_ref["U"])).double())
    dy = float(torch.max(torch.abs(out_mine["yhat"] - out_ref["yhat_std"])).double())
    predictions = C.QSR_ROUND / "results" / "mlp" / "predictions_best_dev.csv"
    csv_max = None
    if predictions.is_file():
        import csv

        stored = {}
        with predictions.open() as handle:
            for row in csv.DictReader(handle):
                stored[int(row["row_id"])] = float(row["pred_raw"])
        pred_std = out_mine["yhat"].double().cpu().numpy()
        pred_raw = pred_std * float(bundle.scaler["std"]) + float(bundle.scaler["mean"])
        csv_max = float(max(abs(pred_raw[i] - stored[int(r)])
                            for i, r in enumerate(dev_rows.tolist()) if int(r) in stored))
    return {"molecules": int(dev_rows.size), "max_abs_state_delta": du,
            "max_abs_pred_delta": dy,
            "max_abs_delta_vs_stored_dev_predictions": csv_max,
            "checkpoint": str(checkpoint.relative_to(C.REPO_ROOT)),
            "passed": bool(du < 1e-6 and dy < 1e-6 and (csv_max is None or csv_max < 1e-5))}


def run(which: Sequence[str], quick: bool) -> dict[str, Any]:
    cfg = C.read_json(C.CONFIG_PATH)
    k = int(cfg["checks"]["builder_parity_molecules"])
    out: dict[str, Any] = {"frozen_sources": C.assert_frozen_sources(),
                           "environment": C.environment(), "utc": C.now_utc()}
    caches = {}
    dataset_checks = set(which) & {"split_isolation", "label_isolation",
                                   "structure_builder_parity", "collate_parity",
                                   "graph_scalar_audit", "atom_renumbering",
                                   "batch_isolation", "parameters_and_gradients",
                                   "no_recursive_state", "missing_labels"}
    if dataset_checks:
        for name in ("zinc", "pcba"):
            caches[name] = D.Cache(CA.load(name))
            out.setdefault("cache_verify", {})[name] = CA.verify(name)
    if "pcba_feature_parity" in which and "pcba" not in caches:
        caches["pcba"] = D.Cache(CA.load("pcba"))
    if "split_isolation" in which:
        out["split_isolation"] = {n: check_split_isolation(c) for n, c in caches.items()}
    if "label_isolation" in which:
        out["label_isolation"] = {n: check_label_isolation(n, c) for n, c in caches.items()}
    if "structure_builder_parity" in which:
        out["structure_builder_parity"] = {
            n: check_structure_builder_parity(n, 24 if quick else k) for n in caches}
    if "collate_parity" in which:
        out["collate_parity"] = {n: check_collate_parity(n, c) for n, c in caches.items()}
    if "graph_scalar_audit" in which:
        out["graph_scalar_audit"] = {n: check_graph_scalar_audit(n, c) for n, c in caches.items()}
    if "pcba_feature_parity" in which and "pcba" in caches:
        out["pcba_feature_parity"] = check_pcba_feature_parity(24 if quick else 48)
    if "atom_renumbering" in which:
        out["atom_renumbering"] = {n: check_atom_renumbering(n, c) for n, c in caches.items()}
    if "batch_isolation" in which:
        out["batch_isolation"] = {n: check_batch_isolation(n, c) for n, c in caches.items()}
    if "missing_labels" in which and "pcba" in caches:
        out["missing_labels"] = check_missing_labels(caches["pcba"])
    if "parameters_and_gradients" in which:
        torch.set_num_threads(4)
        out["parameters_and_gradients"] = {
            n: check_parameters_and_gradients(n, c) for n, c in caches.items()}
    if "no_recursive_state" in which:
        out["no_recursive_state"] = {n: check_no_recursive_state(n, c) for n, c in caches.items()}
    if "lipo_forward_parity" in which:
        out["lipo_forward_parity"] = check_lipo_forward_parity(32 if quick else 96)
    passed = []
    for key, value in out.items():
        if not isinstance(value, dict):
            continue
        for sub, entry in value.items():
            if isinstance(entry, dict) and "passed" in entry:
                passed.append(bool(entry["passed"]))
    out["summary"] = {"n_checks": len(passed), "n_passed": int(sum(passed)),
                      "all_passed": bool(all(passed)) if passed else False}
    return out


ALL_CHECKS = ("split_isolation", "label_isolation", "structure_builder_parity",
              "collate_parity", "graph_scalar_audit", "pcba_feature_parity",
              "atom_renumbering", "batch_isolation", "missing_labels",
              "parameters_and_gradients", "no_recursive_state", "lipo_forward_parity")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    which = tuple(args.only) if args.only else ALL_CHECKS
    out = run(which, bool(args.quick))
    path = C.ANALYSIS_DIR / "checks.json" if args.out is None else \
        C.ANALYSIS_DIR / args.out
    C.write_json(path, out)
    print(json.dumps(out.get("summary"), indent=1))
    print(json.dumps({k: v for k, v in out.items()
                      if isinstance(v, dict) and k in which}, indent=1, default=str)[:4000])


if __name__ == "__main__":
    main()

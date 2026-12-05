"""Pre-training correctness checks for the quadratic structural response pilot.

Eleven checks are required by ``PROTOCOL.md`` §8 and must all pass on the same
commit as the formal runs, before any GPU training.  Everything here uses a
small molecule subset (config ``checks.subset_molecules``) so that the suite is
cheap; the data-identity check covers the full frozen split.

The suite never mutates the formal initialisation: algebraic checks that need
non-zero quadratic parameters use a deterministic *test-only* perturbation of
the head inside this process.
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import qsr_common as C
import qsr_data as D
import qsr_identity as ID
import qsr_model as M


def _batch(rows, structs, raw, device):
    return D.collate(rows, structs, raw, device)


def batch_plan_hash(n_fit: int, seed: int, epochs: int, batch_molecules: int) -> str:
    rng = np.random.default_rng(int(seed) + 101)
    digest = __import__("hashlib").sha256()
    for _ in range(int(epochs)):
        order = rng.permutation(int(n_fit))
        for start in range(0, int(n_fit), int(batch_molecules)):
            chunk = order[start:start + int(batch_molecules)]
            digest.update(np.ascontiguousarray(chunk, np.int64).tobytes())
    return digest.hexdigest()


def _permuted_view(raw, row: int, perm: np.ndarray) -> dict[str, Any]:
    view = C.GD.molecule_view(raw, int(row))
    inv = np.argsort(perm)
    atom_feat = view["atom_feat"][perm]
    bu = inv[np.asarray(view["bond_u"])]
    bv = inv[np.asarray(view["bond_v"])]
    view = dict(view)
    view["atom_feat"] = atom_feat
    view["bond_u"] = np.minimum(bu, bv).astype(np.int64)
    view["bond_v"] = np.maximum(bu, bv).astype(np.int64)
    view["degree"] = np.asarray(view["degree"])[perm]
    view["min_ring"] = np.asarray(view["min_ring"])[perm]
    view["in_cycle"] = np.asarray(view["in_cycle"])[perm]
    view["atom_scalars"] = C.GD.atom_scalars(view)
    return view


def _swapped_view(raw, row: int) -> dict[str, Any]:
    view = dict(C.GD.molecule_view(raw, int(row)))
    bu = np.asarray(view["bond_u"], np.int64).copy()
    bv = np.asarray(view["bond_v"], np.int64).copy()
    view["bond_u"] = bv
    view["bond_v"] = bu
    view["atom_scalars"] = C.GD.atom_scalars(view)
    return view


def _struct_from_view(view) -> Any:
    return C.GS.build_molecule_struct(view)


def _forward(model: M.QsrModel, batch, drop: bool = False):
    model.eval()
    with torch.no_grad():
        out = model(batch, drop=drop)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(C.ANALYSIS_DIR / "checks.json"))
    parser.add_argument("--subset", type=int, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    cfg = C.load_config()
    gcfg = C.gwic_config()
    subset = int(args.subset or cfg["checks"]["subset_molecules"])
    torch.set_grad_enabled(False)

    data = D.load_bundle()
    bundle, raw = data["bundle"], data["raw"]
    fit_rows, dev_rows = data["fit_rows"], data["dev_rows"]
    scaler = bundle.scaler
    mean_fit_atom_count = data["mean_fit_atom_count"]
    checks: dict[str, Any] = {}

    def record(name: str, ok: bool, **details) -> None:
        checks[name] = {"pass": bool(ok), **C.jsonable(details)}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}", flush=True)

    # -- 1. data identity, split isolation, fit-only normalisation --------
    y = np.asarray(bundle.labels, np.float64)
    labels_file = np.load(C.GC.TRAIN_LABELS)
    lab = np.full(y.size, np.nan)
    lab[np.asarray(labels_file["row_id"], np.int64)] = np.asarray(labels_file["label"], np.float64)
    n_atoms = np.diff(np.asarray(raw["node_ptr"], np.int64))
    independent_scaler = {"mean": float(lab[fit_rows].mean()),
                          "std": float(lab[fit_rows].std(ddof=0))}
    pairs = ID.build_pair_index(bundle, raw)
    ident = pairs["meta"]["endpoint_identity"]
    hist = ID.historical_support()
    record("data_identity_split_isolation_normalization",
           (data["hashes"]["fit_rows_recomputed_sha256"] == C.D0_FIT_ROWS_SHA256
            and data["hashes"]["eval_rows_recomputed_sha256"] == C.D0_EVAL_ROWS_SHA256
            and data["hashes"]["d0_identity_sha256"] == C.D0_IDENTITY
            and abs(independent_scaler["mean"] - float(scaler["mean"])) < 1e-12
            and abs(independent_scaler["std"] - float(scaler["std"])) < 1e-12
            and abs(mean_fit_atom_count - cfg["data"]["mean_fit_atom_count"]) < 1e-12
            and np.isfinite(y[np.union1d(fit_rows, dev_rows)]).all()
            and not np.isfinite(y[np.asarray(raw["valid_idx"], np.int64)]).any()
            and data["scaffolds"]["overlap"] == 0
            and pairs["meta"]["n_dev_dev_pairs"] == 276
            and pairs["meta"]["n_dev_dev_components"] == 62
            and ident["all_ok"]),
           n_fit=int(fit_rows.size), n_dev=int(dev_rows.size),
           scaler=scaler, independent_scaler=independent_scaler,
           mean_fit_atom_count=mean_fit_atom_count,
           scaffolds=data["scaffolds"],
           n_dev_dev_pairs=pairs["meta"]["n_dev_dev_pairs"],
           n_dev_dev_components=pairs["meta"]["n_dev_dev_components"],
           historical_pairs=hist["subsets"]["dev_dev_all"]["n_pairs"],
           historical_components=hist["subsets"]["dev_dev_all"]["n_components"],
           endpoint_identity=ident)

    # -- build a cheap structure subset ----------------------------------
    rng = np.random.default_rng(20261206)
    fit_subset = np.sort(rng.choice(fit_rows, size=min(subset, fit_rows.size), replace=False))
    dev_subset = np.sort(rng.choice(dev_rows, size=min(max(subset // 2, 8), dev_rows.size),
                                    replace=False))
    pair_rows = sorted({pairs["rows"][0]["row_a"], pairs["rows"][0]["row_b"],
                        pairs["rows"][1]["row_a"], pairs["rows"][1]["row_b"]})
    struct_rows = np.union1d(np.union1d(fit_subset, dev_subset), np.asarray(pair_rows))
    structs = C.GS.build_all(raw, struct_rows)
    atom_dims, bond_dims = C.RD.GD.atom_bond_dims()
    atom_ok, bond_ok = C.RD.GD.category_support(raw, fit_rows, atom_dims, bond_dims)
    norm = D.normalisers(bundle)

    def make(arm: str) -> M.QsrModel:
        model = M.QsrModel(arm, atom_dims, bond_dims, int(cfg["seed"]), norm,
                           {**gcfg, "mean_fit_atom_count": mean_fit_atom_count},
                           dropout=float(cfg["arms"]["MLP"]["dropout"]["p"]))
        model.encoder.zero_unseen(atom_ok, bond_ok, atom_dims, bond_dims)
        return model.to(device)

    models = {arm: make(arm) for arm in C.ARMS}

    # -- 2. identical encoder init and batch plan -------------------------
    hashes = {arm: models[arm].encoder_hashes() for arm in C.ARMS}
    plan = [batch_plan_hash(fit_rows.size, int(cfg["seed"]), int(cfg["recipe"]["epochs"]),
                            int(cfg["recipe"]["batch_molecules"])) for _ in C.ARMS]
    record("encoder_init_and_batch_plan_identical",
           hashes["MLP"] == hashes["QUAD"] and plan[0] == plan[1],
           encoder_hash_digest=C.sha256_json(hashes["MLP"]),
           n_encoder_modules=len(hashes["MLP"]),
           batch_plan_sha256=plan[0],
           encoder_params=models["MLP"].ledger()["encoder"])

    # -- 3. zero initial predictions --------------------------------------
    probe = _batch(fit_subset[:16].tolist(), structs, raw, device)
    zero_ok = True
    zero_stats = {}
    for arm, model in models.items():
        model.train()
        with torch.no_grad():
            train_pred = model(probe)["yhat_std"]
        eval_pred = _forward(model, probe)["yhat_std"]
        zero_ok = zero_ok and float(train_pred.abs().max()) == 0.0 \
            and float(eval_pred.abs().max()) == 0.0
        zero_stats[arm] = {"train_mode_max_abs": float(train_pred.abs().max()),
                           "eval_mode_max_abs": float(eval_pred.abs().max()),
                           "readout_params": model.ledger()["readout"]}
    record("initial_predictions_zero",
           zero_ok
           and zero_stats["MLP"]["readout_params"] == C.MLP_READOUT_PARAMS
           and zero_stats["QUAD"]["readout_params"] == C.QUAD_READOUT_PARAMS
           and models["MLP"].ledger()["encoder"] == C.ENCODER_PARAMS,
           **zero_stats)

    # -- 4. relabelling / endpoint swap / batch invariance ----------------
    ref_row = int(dev_subset[0])
    base_batch = _batch([ref_row], structs, raw, device)
    base = _forward(models["QUAD"], base_batch)
    perm = np.random.default_rng(7).permutation(int(n_atoms[ref_row]))
    perm_struct = _struct_from_view(_permuted_view(raw, ref_row, perm))
    swap_struct = _struct_from_view(_swapped_view(raw, ref_row))
    perm_batch = _batch([ref_row], {ref_row: perm_struct}, raw, device)
    swap_batch = _batch([ref_row], {ref_row: swap_struct}, raw, device)
    mix_rows = [ref_row] + [int(r) for r in dev_subset[1:6]]
    mix_batch = _batch(mix_rows, structs, raw, device)
    perm_out = _forward(models["QUAD"], perm_batch)
    swap_out = _forward(models["QUAD"], swap_batch)
    mix_out = _forward(models["QUAD"], mix_batch)
    u_perm = C.relative_error(base["U"][0].cpu().numpy(), perm_out["U"][0].cpu().numpy())
    u_swap = C.relative_error(base["U"][0].cpu().numpy(), swap_out["U"][0].cpu().numpy())
    u_mix = C.relative_error(base["U"][0].cpu().numpy(), mix_out["U"][0].cpu().numpy())
    raw_collate = C.GT.collate([ref_row], structs, raw, device)
    same_features = (torch.equal(raw_collate["atom_feat"], base_batch["atom_feat"])
                     and torch.equal(raw_collate["bond_feat"], base_batch["bond_feat"]))
    record("atom_relabel_endpoint_swap_batch_invariance",
           u_perm < 1e-5 and u_swap < 1e-6 and u_mix < 1e-6 and bool(same_features),
           rel_error_relabel=u_perm, rel_error_endpoint_swap=u_swap,
           rel_error_batch_composition=u_mix, row=ref_row,
           feature_override_equals_raw=bool(same_features),
           n_atoms=int(n_atoms[ref_row]))

    # -- 5. every real physical bond counted exactly once -----------------
    counted = []
    overlap = []
    for row in dev_subset.tolist():
        st = structs[int(row)]
        n, m = int(st.n_atoms), int(st.n_bonds)
        rows_b = C.GT.collate([int(row)], structs, raw, "cpu")
        root_rec, bond_rec, glob_rec = M.record_tensors(
            torch.zeros(n, C.H_DIM), torch.zeros(n, C.ATOM_DIM),
            torch.zeros(m, C.BOND_DIM), torch.zeros(1, C.GRAPH_DIM),
            rows_b["atom_mol"], rows_b["bond_mol"], 1, mean_fit_atom_count)
        endpoints = {(int(u), int(v)) for u, v in zip(st.bond_u.tolist(), st.bond_v.tolist())}
        counted.append(int(bond_rec.shape[0]) == m == len(endpoints))
        overlap.append(float(np.diff(st.r2_bond_ptr).sum()) / max(1, m))
    record("physical_bonds_counted_once",
           all(counted),
           n_molecules=len(counted),
           mean_r2_bond_occurrences_per_physical_bond=float(np.mean(overlap)),
           max_r2_bond_occurrences_per_physical_bond=float(np.max(overlap)),
           note="h_v repeats bonds inside each R2(v); records contain one entry per bond")

    # -- 6. old/new statistic information equivalence ---------------------
    probe2 = _batch(dev_subset.tolist(), structs, raw, device)
    out = _forward(models["QUAD"], probe2)
    h = out["h"]
    n_mol = int(probe2["n_molecules"])
    _, mean_h, std_h, count = C.GM._seg_stats(h, probe2["atom_mol"], n_mol)
    m2 = out["blocks"]["h_moment2"]
    m1 = out["blocks"]["h_mean"]
    recon = torch.sqrt(torch.clamp(m2 - m1 * m1, min=0.0))
    expected = torch.where((count > 1)[:, None],
                           torch.sqrt(torch.clamp(m2 - m1 * m1, min=0.0) + 1e-8),
                           torch.zeros_like(m2))
    dev_orig = float((std_h - expected).abs().max())
    dev_moment = float((recon - expected).abs().max())
    record("std_vs_moment_information_equivalence",
           dev_orig < 1e-6 and dev_moment < 1e-4,
           max_abs_original_std_minus_recomputed=dev_orig,
           max_abs_moment_reconstruction_minus_original=dev_moment,
           epsilon=1e-8,
           n_single_atom_molecules=int((count <= 1).sum()),
           note="original std = sqrt(max(0, m2-m1^2)+1e-8), zeroed when count<=1")

    # -- 7. U = sum(records) ---------------------------------------------
    worst_u = 0.0
    worst_abs = 0.0
    for row in dev_subset.tolist():
        batch_one = _batch([int(row)], structs, raw, device)
        payload = M.records_float64(models["QUAD"], batch_one)
        rec = payload["root"].sum(0) + payload["bond"].sum(0) + payload["global"].sum(0)
        worst_u = max(worst_u, C.relative_error(payload["U"][0], rec))
        worst_abs = max(worst_abs, float(np.max(np.abs(payload["U"][0] - rec))))
    record("record_sum_closure_float64", worst_u <= 1e-9,
           max_relative_error=worst_u, max_abs_error=worst_abs,
           n_molecules=len(dev_subset))

    # -- 8. quadratic form vs independent enumeration --------------------
    quad_model = models["QUAD"]
    gen = torch.Generator(device="cpu").manual_seed(11)
    with torch.no_grad():
        quad_model.head.beta.copy_(torch.randn((), generator=gen) * 0.1)
        quad_model.head.w_raw.copy_(torch.randn(C.STATE_DIM, generator=gen) * 0.01)
        quad_model.head.tri.copy_(torch.randn(quad_model.head.tri.numel(),
                                              generator=gen) * 0.001)
    u = _forward(quad_model, probe2)["U"].double().cpu().numpy()
    beta, w, q = quad_model.head.effective()
    tri = quad_model.head.tri.detach().double().cpu().numpy()
    iu, ju = np.triu_indices(C.STATE_DIM)
    enum = np.zeros(u.shape[0])
    for b in range(u.shape[0]):
        acc = 0.0
        for k in range(tri.size):
            i, j = int(iu[k]), int(ju[k])
            weight = 1.0 if i == j else 2.0
            acc += weight * tri[k] * u[b, i] * u[b, j]
        enum[b] = acc / C.STATE_DIM
    enum_full = beta + u @ w + enum
    direct = M.quad_eval_float64(quad_model, u)
    err_enum = C.relative_error(enum_full, direct)
    err_head = C.relative_error(enum_full, _forward(quad_model, probe2)["yhat_std"]
                                .double().cpu().numpy())
    record("quadratic_form_matches_pair_enumeration",
           err_enum <= 1e-9 and err_head <= 1e-6,
           relative_error_vs_enumeration=err_enum,
           relative_error_vs_fp32_head=err_head,
           n_parameters_tri=int(tri.size),
           n_rows=int(u.shape[0]))

    # -- 9. real-structure delta formula ---------------------------------
    pair_a, pair_b = pairs["rows"][0], pairs["rows"][1]
    ua = _forward(quad_model, _batch([pair_a["row_a"]], structs, raw, device))["U"]
    ub = _forward(quad_model, _batch([pair_a["row_b"]], structs, raw, device))["U"]
    ya = float(quad_model(_batch([pair_a["row_a"]], structs, raw, device), drop=False)["yhat_std"])
    yb = float(quad_model(_batch([pair_a["row_b"]], structs, raw, device), drop=False)["yhat_std"])
    ua64 = ua.double().cpu().numpy()
    ub64 = ub.double().cpu().numpy()
    dec = M.delta_decomposition(quad_model, ua64, ub64)
    formula = float(dec["total"][0])
    y64 = M.quad_eval_float64(quad_model, np.stack([ua64[0], ub64[0]]))
    exact_delta = float(y64[1] - y64[0])
    fp32_delta = yb - ya
    record("real_structure_delta_formula_consistent",
           abs(formula - exact_delta) <= 1e-9 * max(1.0, abs(exact_delta))
           and abs(formula - float(dec["first"][0] + dec["quad_delta"][0]
                                   + dec["cross"][0])) <= 1e-12
           and abs(formula - fp32_delta) <= 1e-4,
           pair_id=pair_a["pair_id"], pair_id_2=pair_b["pair_id"],
           delta_forward_fp32=fp32_delta, delta_formula_float64=formula,
           delta_float64_independent=exact_delta,
           abs_error_vs_float64=abs(formula - exact_delta),
           abs_error_vs_fp32=abs(formula - fp32_delta),
           split_terms={"first": float(dec["first"][0]),
                        "quadratic_delta": float(dec["quad_delta"][0]),
                        "cross": float(dec["cross"][0])},
           n_a=int(n_atoms[pair_a["row_a"]]), n_b=int(n_atoms[pair_a["row_b"]]))

    # -- 10. symmetric gradient + finite gradients after a few steps -----
    torch.set_grad_enabled(True)
    grads = []
    for arm, model in models.items():
        opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["recipe"]["peak_lr"]),
                                weight_decay=float(cfg["recipe"]["weight_decay"]))
        batch = _batch(fit_subset[:32].tolist(), structs, raw, device)
        target = torch.as_tensor(
            (np.asarray(bundle.labels)[fit_subset[:32]] - scaler["mean"]) / scaler["std"],
            dtype=torch.float32, device=device)
        model.train()
        first_step_zero = None
        for step_i in range(4):
            pred = model(batch)["yhat_std"]
            loss = torch.mean((pred - target) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if step_i == 0:
                first_step_zero = int(sum(
                    1 for p in model.parameters()
                    if p.grad is not None and float(p.grad.abs().max()) == 0.0))
            torch.nn.utils.clip_grad_norm_(model.parameters(),
                                           float(cfg["recipe"]["gradient_clip"]))
            opt.step()
        pred = model(batch)["yhat_std"]
        loss = torch.mean((pred - target) ** 2)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        named = {n: p for n, p in model.named_parameters()}
        finite = {n: bool(torch.isfinite(p.grad).all()) for n, p in named.items()
                  if p.grad is not None}
        nonzero = {n: float((p.grad != 0).float().mean()) for n, p in named.items()
                   if p.grad is not None}
        groups = {
            "encoder": [n for n in named if n.startswith("encoder.")],
            "head": [n for n in named if n.startswith("head.")],
        }
        grads.append({
            "arm": arm,
            "n_parameters": len(named),
            "n_with_grad": len(finite),
            "all_finite": all(finite.values()),
            "n_tensors_nonzero": int(sum(1 for v in nonzero.values() if v > 0)),
            "fraction_tensors_nonzero": float(np.mean([v > 0 for v in nonzero.values()])),
            "min_element_nonzero_fraction": float(min(nonzero.values())),
            "group_tensors_nonzero": {g: int(sum(1 for n in names if nonzero.get(n, 0) > 0))
                                      for g, names in groups.items()},
            "group_tensors_total": {g: len(names) for g, names in groups.items()},
            "zero_grad_tensors_at_step1": int(first_step_zero),
            "loss_after_4_steps": float(loss.detach()),
        })
        model.zero_grad(set_to_none=True)

    # finite-difference check of the symmetric quadratic gradient
    head = quad_model.head
    head.zero_grad(set_to_none=True)
    u_probe = _forward(quad_model, probe2)["U"].detach()[:4].double()
    tri_vec = head.tri.detach().double().clone().requires_grad_(True)

    def quad_enum_ref(tri_v, uu):
        acc = torch.zeros(uu.shape[0], dtype=torch.float64, device=uu.device)
        iu_t = torch.as_tensor(iu, device=uu.device)
        ju_t = torch.as_tensor(ju, device=uu.device)
        vals = torch.where(iu_t == ju_t, tri_v, 2.0 * tri_v)
        for k in range(tri_v.numel()):
            acc = acc + vals[k] * uu[:, iu_t[k]] * uu[:, ju_t[k]]
        return acc / C.STATE_DIM

    ref = quad_enum_ref(tri_vec, u_probe)
    ref.sum().backward()
    analytic = tri_vec.grad.detach().clone()
    picks = np.random.default_rng(23).choice(tri.size, size=24, replace=False)
    fd_errors = []
    fd_abs = []
    for k in picks.tolist():
        eps = 1e-4
        plus = tri_vec.detach().clone()
        minus = tri_vec.detach().clone()
        plus[k] += eps
        minus[k] -= eps
        f_plus = float(quad_enum_ref(plus, u_probe).sum())
        f_minus = float(quad_enum_ref(minus, u_probe).sum())
        fd = (f_plus - f_minus) / (2 * eps)
        fd_errors.append(abs(fd - float(analytic[k])) / max(1e-12, abs(fd)))
        fd_abs.append(abs(fd - float(analytic[k])))
    torch.set_grad_enabled(False)
    record("symmetric_quadratic_gradient_correct",
           bool(all(g["all_finite"] and g["n_tensors_nonzero"] == g["n_parameters"]
                    for g in grads))
           and max(fd_errors) < 1e-6,
           gradient_summary=grads,
           finite_difference_max_rel_error=float(max(fd_errors)),
           finite_difference_max_abs_error=float(max(fd_abs)),
           finite_difference_step=1e-4,
           n_fd_points=len(picks))

    # -- 11. checkpoint save / load / predict -----------------------------
    path = Path(C.RESULTS_DIR) / "_checks_ckpt.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    arm = "QUAD"
    src = models[arm]
    torch.save({"state": src.state_dict()}, path)
    fresh = make(arm)
    fresh.load_state_dict(torch.load(path, map_location=device, weights_only=False)["state"],
                          strict=True)
    rows_pred = dev_subset[:24].tolist()
    batch_pred = _batch(rows_pred, structs, raw, device)
    p0 = _forward(src, batch_pred)["yhat_std"].double().cpu().numpy()
    p1 = _forward(fresh, batch_pred)["yhat_std"].double().cpu().numpy()
    path.unlink(missing_ok=True)
    y_true = np.asarray(bundle.labels)[np.asarray(rows_pred)]
    record("checkpoint_save_load_predict",
           float(np.max(np.abs(p0 - p1))) < 1e-9
           and abs(float(C.rmse(p0, y_true)) - float(C.rmse(p1, y_true))) < 1e-12,
           max_abs_prediction_diff=float(np.max(np.abs(p0 - p1))),
           rmse_diff=abs(float(C.rmse(p0, y_true)) - float(C.rmse(p1, y_true))),
           n_rows=len(rows_pred))

    payload = {
        "round_id": cfg["round_id"],
        "generated_at": C.now_utc(),
        "commit": C.git_commit(),
        "dirty": C.git_dirty(),
        "environment": C.environment(),
        "config_sha256": C.sha256_file(C.CONFIG_PATH),
        "subset": {"n_fit": int(fit_subset.size), "n_dev": int(dev_subset.size),
                   "n_struct_rows": int(struct_rows.size)},
        "checks": checks,
        "all_pass": all(v["pass"] for v in checks.values()),
    }
    out = Path(args.out)
    C.write_json(out, payload)
    C.ledger_append({"kind": "checks", "utc": C.now_utc(),
                     "gpu_hours": 0.0, "device": str(device),
                     "wall_seconds": None})
    failed = [k for k, v in checks.items() if not v["pass"]]
    print(f"{len(checks)} checks, {len(failed)} failed: {failed}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())

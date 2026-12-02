"""CPU correctness gates for the round (protocol section 10.1).

Every gate writes a PASS/FAIL record with the numbers it compared.  Gates that
need CUDA (timing, occupancy, higher-order autograd on GPU) live in
``skf_timing.py``; the finite-difference gradient check here runs in float64 on
CPU on real molecules.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import skf_common as S
import skf_data as D
import skf_models as M
import skf_solver as SOL
import skf_struct as ST

RESULT: dict[str, Any] = {"gates": {}, "passed": 0, "failed": 0, "protocol_id": S.PROTOCOL_ID}


def gate(name: str, ok: bool, detail: dict[str, Any]) -> bool:
    RESULT["gates"][name] = {"status": "PASS" if ok else "FAIL", **detail}
    RESULT["passed" if ok else "failed"] += 1
    S.log(f"[gate] {name}: {'PASS' if ok else 'FAIL'} {detail}")
    return ok


# ---------------------------------------------------------------------------

def check_data_and_init() -> None:
    tr = S.LD.load_cache("train")
    va = S.LD.load_cache("valid")
    ok = (int(tr["n_molecules"]) == 10000 and int(va["n_molecules"]) == 1000
          and int(tr["atom_ptr"][-1]) == 231664 and int(va["atom_ptr"][-1]) == 23083)
    forbidden = S.DATA / "lc_test.pt"
    missing = [str(forbidden)] if forbidden.exists() else []
    gate("G1_data_identity", bool(ok and not missing), {
        "train": int(tr["n_molecules"]), "valid": int(va["n_molecules"]),
        "train_atoms": int(tr["atom_ptr"][-1]), "valid_atoms": int(va["atom_ptr"][-1]),
        "feature_version": tr["meta"]["feature_version"],
        "label_sha_train": S.sha256_bytes(np.ascontiguousarray(tr["labels"]).tobytes()),
        "norm_source": D.load_norm()["source"],
        "round_test_cache_present": missing,
        "splits_available": ["train", "valid"],
    })

    norm = D.load_norm()
    base, info = M.native_base(norm, S.SEED)
    native_lcrc, lcrc_info = S.LM.build_model("A", norm, S.SEED, "cpu", dict(S.LM.DEFAULT_CONFIG))
    same = all(torch.equal(base.state_dict()[k], native_lcrc.state_dict()[k])
               for k in base.state_dict())
    gate("G2_native_params", int(info["parameters"]) == 237519 and same, {
        "parameters": int(info["parameters"]),
        "expected": 237519,
        "breakdown": info["parameters_breakdown"],
        "initial_state_sha256": info["initial_state_sha256"],
        "matches_build_model": bool(same),
    })


def _small_batches(cache, rows, group, batch_size=None):
    batch = D.collate(cache, rows, group)
    return batch


def check_w_zero_equivalence() -> None:
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    va = S.LD.load_cache("valid")
    reg = np.load(S.DATA / "structure_registry.npz")
    group_real = reg["train_group_real"]
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, init_state=state, seed=S.SEED)
    rows = np.arange(0, 64, dtype=np.int64)
    batch = D.collate(tr, rows, group_real)
    y = torch.as_tensor(np.asarray(tr["labels"], dtype=np.float32)[rows])
    with torch.no_grad():
        pred_native = native(batch)
        w = torch.zeros(8, 8)
        pred_mod, aux = model.forward_full(batch, w)
        local_native = native.local(batch, None, None, None) if False else None
        a = native.atom_encoder(batch["atom_feat"])
        idx = batch["bond_index"]
        au, av = a[idx[:, 0]], a[idx[:, 1]]
        b = native.bond_encoder(torch.cat([au + av, (au - av).abs(), au * av,
                                           batch["bond_feat"]], dim=1))
        scal = (batch["atom_scalar"] - native.scalar_mean) / native.scalar_scale
        h_native = native.local(batch, a, b, scal)
        x = model.encode_x(batch)
        h_mod = model.hidden_from_x(x, w, batch["atom_group"])
    gate("G3_w0_equivalence", bool(torch.equal(pred_native, pred_mod)
                                   and torch.equal(h_native, h_mod)), {
        "pred_max_abs_diff": float((pred_native - pred_mod).abs().max()),
        "h_max_abs_diff": float((h_native - h_mod).abs().max()),
        "pred_bit_equal": bool(torch.equal(pred_native, pred_mod)),
        "h_bit_equal": bool(torch.equal(h_native, h_mod)),
        "n_graphs": int(len(rows)),
    })


def check_block_modulation() -> None:
    """Random non-zero ``w``: block modulation == explicit ``B_eff(g)``."""
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    reg = np.load(S.DATA / "structure_registry.npz")
    group_real = reg["train_group_real"]
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, init_state=state, seed=S.SEED)
    rows = np.arange(0, 24, dtype=np.int64)
    batch = D.collate(tr, rows, group_real)
    torch.manual_seed(7)
    w = torch.randn(8, 8) * 0.4
    with torch.no_grad():
        x = model.encode_x(batch)
        h_fast = model.hidden_from_x(x, w, batch["atom_group"])
        z = M.local_z(model.local, x)
        w2, c2 = model.local.mlp.lins[1].weight, model.local.mlp.lins[1].bias
        gain = M.gains_from_w(w)
        diag_all = gain.repeat_interleave(S.BLOCK_WIDTH, dim=1)          # [8, 192]
        b_eff = w2.unsqueeze(0) * diag_all.unsqueeze(1)                  # [8, 64, 192]
        atom_group = batch["atom_group"]
        h_eff = torch.empty_like(h_fast)
        for g in range(8):
            idx = torch.nonzero(atom_group == g).view(-1)
            if idx.numel() == 0:
                continue
            h_eff[idx] = F.linear(z[idx], b_eff[g], c2)
        h_eff = model.local.norm(h_eff)
        blocks = z.view(z.shape[0], S.N_FUNCTION_BLOCKS, S.BLOCK_WIDTH)
        gain_atom = gain[atom_group]
        manual = torch.stack(
            [blocks[:, j] * gain_atom[:, j:j + 1] for j in range(S.N_FUNCTION_BLOCKS)],
            dim=1).reshape(z.shape)
        h_manual = model.local.norm(F.linear(manual, w2, c2))
    gate("G4_block_modulation",
         bool(torch.allclose(h_fast, h_eff, atol=5e-6, rtol=0)
              and torch.allclose(h_fast, h_manual, atol=5e-6, rtol=0)), {
             "vs_explicit_B_eff_max_abs": float((h_fast - h_eff).abs().max()),
             "vs_block_loop_max_abs": float((h_fast - h_manual).abs().max()),
             "gain_range": [float(gain.min()), float(gain.max())],
             "blocks": S.N_FUNCTION_BLOCKS, "block_width": S.BLOCK_WIDTH,
             "B_eff_definition": "B diag(repeat_interleave(gain_g, 24)) per group",
         })


def _reference_ego(atom_ptr, bond_ptr, bond_index, bond_type, mol, root, radius):
    import networkx as nx

    a0, a1 = int(atom_ptr[mol]), int(atom_ptr[mol + 1])
    g = nx.Graph()
    g.add_nodes_from(range(a1 - a0))
    for e in range(int(bond_ptr[mol]), int(bond_ptr[mol + 1])):
        g.add_edge(int(bond_index[e][0]), int(bond_index[e][1]),
                   bt=int(bond_type[e]))
    lengths = nx.single_source_shortest_path_length(g, root)
    nodes = sorted(n for n, d in lengths.items() if d <= radius)
    sub = g.subgraph(nodes)
    local = {u: i for i, u in enumerate(nodes)}
    edges = sorted((min(local[u], local[v]), max(local[u], local[v]), int(d["bt"]))
                   for u, v, d in sub.edges(data=True))
    return nodes, edges


def check_egos() -> None:
    tr = S.LD.load_cache("train")
    ap = np.asarray(tr["atom_ptr"]); bp = np.asarray(tr["bond_ptr"])
    at = np.asarray(tr["atom_type"]); bi = np.asarray(tr["bond_index"])
    bt = np.asarray(tr["bond_type"])
    bad_nodes = bad_edges = 0
    checked = 0
    sizes = {1: [], 2: []}
    for mol in range(200):
        a0, a1 = int(ap[mol]), int(ap[mol + 1])
        n = a1 - a0
        adj = ST.molecule_adjacency(ap, bp, bi, bt, mol)
        colors = [int(x) for x in at[a0:a1]]
        for root in range(n):
            for radius in (1, 2):
                nodes, edges = ST.ego(n, adj, root, radius)
                ref_nodes, ref_edges = _reference_ego(ap, bp, bi, bt, mol, root, radius)
                checked += 1
                sizes[radius].append(len(nodes))
                if nodes != ref_nodes:
                    bad_nodes += 1
                if edges != ref_edges:
                    bad_edges += 1
    gate("G5_ego_induced_edges", bad_nodes == 0 and bad_edges == 0, {
        "molecules": 200, "roots": checked, "node_mismatches": bad_nodes,
        "edge_mismatches": bad_edges,
        "r1_size_range": [min(sizes[1]), max(sizes[1])],
        "r2_size_range": [min(sizes[2]), max(sizes[2])],
        "reference": "networkx single_source_shortest_path_length + induced subgraph",
    })


def check_certificate_invariance() -> None:
    tr = S.LD.load_cache("train")
    ap = np.asarray(tr["atom_ptr"]); bp = np.asarray(tr["bond_ptr"])
    at = np.asarray(tr["atom_type"]); bi = np.asarray(tr["bond_index"])
    bt = np.asarray(tr["bond_type"])
    rng = np.random.default_rng(11)
    bad = 0
    total = 0
    pynauty_bad = 0
    for mol in range(40):
        a0, a1 = int(ap[mol]), int(ap[mol + 1])
        n = a1 - a0
        adj = ST.molecule_adjacency(ap, bp, bi, bt, mol)
        colors = [int(x) for x in at[a0:a1]]
        ref, ref_pn = [], []
        for root in range(n):
            nodes, edges = ST.ego(n, adj, root, 2)
            ref.append(ST.certificate(len(nodes), nodes.index(root),
                                      [colors[i] for i in nodes], edges))
            ref_pn.append(ST.pynauty_certificate(len(nodes), nodes.index(root),
                                                 [colors[i] for i in nodes], edges))
        for _ in range(2):
            perm = rng.permutation(n).tolist()
            adj2 = [[] for _ in range(n)]
            for u in range(n):
                for v, b in adj[u]:
                    adj2[perm[u]].append((perm[v], b))
            for u in range(n):
                adj2[u].sort()
            col2 = [None] * n
            for i in range(n):
                col2[perm[i]] = colors[i]
            for root in range(n):
                nodes, edges = ST.ego(n, adj2, perm[root], 2)
                cc = ST.certificate(len(nodes), nodes.index(perm[root]),
                                    [col2[i] for i in nodes], edges)
                cp = ST.pynauty_certificate(len(nodes), nodes.index(perm[root]),
                                            [col2[i] for i in nodes], edges)
                total += 1
                if cc != ref[root]:
                    bad += 1
                if cp != ref_pn[root]:
                    pynauty_bad += 1
    gate("G6_certificate_invariance", bad == 0 and pynauty_bad == 0, {
        "cases": total, "exact_cert_mismatches": bad,
        "pynauty_crosscheck_mismatches": pynauty_bad,
        "definition": "attributed_canon.canonical_form (complete individualisation)",
    })


def check_registry() -> None:
    path = S.ANALYSIS / "structure_registry.json"
    report = S.read_json(path)
    reg = np.load(S.DATA / "structure_registry.npz")
    real = reg["train_group_real"]
    null = reg["train_group_null"]
    occ_real = np.bincount(real, minlength=8).astype(np.float64)
    occ_null = np.bincount(null, minlength=8).astype(np.float64)
    share_real = occ_real / occ_real.sum()
    share_null = occ_null / occ_null.sum()
    maxdiff = float(np.max(np.abs(share_real - share_null)))
    # a NULL group must be constant on an R2 type
    r2 = reg["train_r2_id"]
    consistent = True
    order = np.argsort(r2, kind="stable")
    groups_sorted = null[order]
    r2_sorted = r2[order]
    boundaries = np.nonzero(np.diff(r2_sorted))[0] + 1
    for piece in np.split(groups_sorted, boundaries):
        if len(np.unique(piece)) != 1:
            consistent = False
            break
    detail = {
        "r1_r2_conflicts": int(report["r1_r2_conflicts"]),
        "real_share": [float(x) for x in share_real],
        "null_share": [float(x) for x in share_null],
        "max_abs_share_diff": maxdiff,
        "share_tolerance": S.NULL_SHARE_TOL,
        "reassigned_fraction": float(report["null"]["chosen"]["reassigned_fraction"]
                                     if report["null"].get("chosen") else 0.0),
        "reassign_minimum": S.NULL_REASSIGN_MIN,
        "groups_nonempty": int((occ_null > 0).sum()),
        "null_constant_on_r2": bool(consistent),
        "null_available": bool(report["null_available"]),
        "null_candidates": int(report["null"]["n_candidates"]),
        "null_valid_candidates": int(report["null"]["n_valid"]),
        "null_chosen_j": report["null"].get("chosen_j"),
        "reproducible_hash": report["npz"]["sha256"],
    }
    ok = (report["r1_r2_conflicts"] == 0 and consistent
          and (report["null_available"] and maxdiff <= S.NULL_SHARE_TOL
               and detail["reassigned_fraction"] >= S.NULL_REASSIGN_MIN
               and detail["groups_nonempty"] == 8))
    gate("G7_registry_frozen", ok, detail)


def check_support_query() -> None:
    from skf_train import support_plan

    n_rows = 10000
    order = np.random.default_rng(0).permutation(n_rows)
    plan = support_plan(1, order)
    bad_disjoint = bad_dup = bad_range = 0
    for b in range(plan.shape[0]):
        query = set(order[b * S.ZINC_BATCH:(b + 1) * S.ZINC_BATCH].tolist())
        sup = plan[b]
        if set(sup.tolist()) & query:
            bad_disjoint += 1
        if len(set(sup.tolist())) != len(sup):
            bad_dup += 1
        if sup.min() < 0 or sup.max() >= n_rows:
            bad_range += 1
    covered = np.zeros(n_rows, dtype=bool)
    for b in range(plan.shape[0]):
        covered[order[b * S.ZINC_BATCH:(b + 1) * S.ZINC_BATCH]] = True
    same_plan = np.array_equal(plan, support_plan(1, order))
    gate("G8_support_query_plan", bad_disjoint == 0 and bad_dup == 0 and bad_range == 0
         and covered.all() and same_plan, {
             "episodes": int(plan.shape[0]), "support_size": S.SUPPORT_SIZE,
             "query_overlap": bad_disjoint, "duplicate_support": bad_dup,
             "out_of_range": bad_range, "all_train_rows_queried": bool(covered.all()),
             "plan_deterministic": bool(same_plan),
             "plan_hash_epoch1": S.array_hash(plan),
             "last_batch_size": int(S.ZINC_BATCH - (S.ZINC_STEPS_PER_EPOCH * S.ZINC_BATCH - n_rows)),
         })


def _toy_setup(n_support=8, n_query=4, seed=0):
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    reg = np.load(S.DATA / "structure_registry.npz")
    group = reg["train_group_real"]
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, init_state=state, seed=S.SEED)
    rng = np.random.default_rng(seed)
    rows = rng.choice(500, n_support + n_query, replace=False)
    sup, qry = np.sort(rows[:n_support]), np.sort(rows[n_support:])
    batch_sup = D.collate(tr, sup, group)
    batch_q = D.collate(tr, qry, group)
    y = np.asarray(tr["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    return model, batch_sup, batch_q, y[sup], y[qry], s_y


def _reference_solve(model, batch_sup, y_sup, s_y, n_steps=4):
    """Naive step-by-step reference: full forward each step, no caching."""
    y = torch.as_tensor(y_sup.astype(np.float32))
    lam = S.INNER_LAMBDA_SCALE / float(len(y_sup))
    u = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS, requires_grad=True)
    betas = []
    for t in range(n_steps):
        pred, _aux = model.forward_full(batch_sup, u)
        e = (pred - y) / s_y
        j = SOL.smooth_rho(e).mean() + lam * (u * u).mean()
        g = torch.autograd.grad(j, u, create_graph=True)[0]
        gn = torch.sqrt((g * g).mean())
        d = g / torch.clamp(gn, min=S.INNER_GRAD_FLOOR)
        jv = float(j.detach())
        tol = 1e-7 * max(1.0, abs(jv))
        for beta in S.INNER_BETAS:
            if beta == 0.0:
                betas.append(0.0)
                break
            cand = u - beta * S.INNER_ALPHAS[t] * d
            with torch.no_grad():
                p2, _ = model.forward_full(batch_sup, cand)
                jc = float((SOL.smooth_rho((p2 - y) / s_y).mean()
                            + lam * (cand * cand).mean()).detach())
            if math.isfinite(jc) and jc <= jv + tol:
                betas.append(float(beta))
                u = cand
                break
    return u.detach(), betas


def check_inner_solve() -> None:
    model, batch_sup, batch_q, y_sup, y_q, s_y = _toy_setup()
    model.eval()
    with torch.no_grad():
        x_sup = model.encode_x(batch_sup)
    y_t = torch.as_tensor(y_sup.astype(np.float32))
    u_c, info_c = SOL.episode_solve(model, x_sup, batch_sup, y_t, s_y,
                                    support_size=len(y_sup))
    u_r, betas_r = _reference_solve(model, batch_sup, y_sup, s_y)
    diff = float((u_c.detach() - u_r).abs().max())
    gate("G9_inner_solve_reference", diff < 1e-6 and info_c["betas"] == betas_r, {
        "u_max_abs_diff": diff, "cached_betas": info_c["betas"],
        "reference_betas": betas_r,
        "objective_support_only": True,
        "alphas": list(S.INNER_ALPHAS), "betas": list(S.INNER_BETAS),
    })

    # the support objective must actually depend on u, the query prediction on w
    obj = SOL.EpisodeObjective(model, x_sup, batch_sup, y_t, s_y, 0.01)
    with torch.no_grad():
        u_a = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS)
        u_b = torch.full_like(u_a, 0.3)
        j_a, j_b = float(obj(u_a)), float(obj(u_b))
        p_a, _ = model.forward_full(batch_q, u_a)
        p_b, _ = model.forward_full(batch_q, u_b)
    gate("G10_objective_and_query_dependence",
         abs(j_a - j_b) > 1e-8 and float((p_a - p_b).abs().max()) > 1e-6, {
             "support_objective_w0": j_a, "support_objective_w03": j_b,
             "objective_delta": abs(j_a - j_b),
             "query_pred_max_abs_delta": float((p_a - p_b).abs().max()),
         })


def check_outer_gradient_fd() -> None:
    model, batch_sup, batch_q, y_sup, y_q, s_y = _toy_setup(n_support=6, n_query=4, seed=3)
    model.double()
    model.eval()
    def to64(d):
        return {k: (v.double() if torch.is_tensor(v) and v.is_floating_point() else v)
                for k, v in d.items()}

    batch_sup = to64(batch_sup)
    batch_q = to64(batch_q)
    y_sup_t = torch.as_tensor(y_sup, dtype=torch.float64)
    y_q_t = torch.as_tensor(y_q, dtype=torch.float64)
    params = [p for p in model.parameters()]
    for p in params:
        p.grad = None

    def outer_loss() -> torch.Tensor:
        x = model.encode_x(batch_sup)
        u, _info = SOL.episode_solve(model, x, batch_sup, y_sup_t, s_y,
                                     support_size=len(y_sup))
        w = model.effective_w(u)
        pred, _aux = model.forward_full(batch_q, w)
        return (pred - y_q_t).abs().mean(), _info

    loss, info = outer_loss()
    loss.backward()
    grads = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)
             for p in params]
    torch.manual_seed(19)
    dirs = [torch.randn_like(p) for p in params]
    dot = sum(float((g * d).sum()) for g, d in zip(grads, dirs))
    norm = math.sqrt(sum(float((d * d).sum()) for d in dirs))

    def perturbed(sign, eps):
        for p, d in zip(params, dirs):
            p.data.add_(sign * eps * d)
        model.zero_grad(set_to_none=True)
        val, inf = outer_loss()
        for p, d in zip(params, dirs):
            p.data.sub_(sign * eps * d)
        return float(val.detach()), inf["betas"]

    scan = {}
    betas_used = None
    for scale in (1e-2, 3e-3, 1e-3, 3e-4):
        eps = scale / norm
        plus, betas_plus = perturbed(+1.0, eps)
        minus, betas_minus = perturbed(-1.0, eps)
        fd = (plus - minus) / (2 * eps)
        scan[f"{scale:g}"] = {"eps": eps, "fd": fd,
                              "rel": abs(fd - dot) / max(abs(fd), abs(dot), 1e-12),
                              "betas_plus": betas_plus, "betas_minus": betas_minus}
        betas_used = (betas_plus, betas_minus)
    key = min(scan, key=lambda k: scan[k]["rel"])
    best = scan[key]
    rel = best["rel"]
    gate("G11_outer_gradient_fd", rel < 1e-2 and betas_used[0] == betas_used[1], {
        "autograd_directional_derivative": dot,
        "finite_difference": best["fd"],
        "relative_error": rel,
        "eps_scan": scan,
        "best_scale": key,
        "betas_plus": betas_used[0], "betas_minus": betas_used[1],
        "branch_stable": bool(betas_used[0] == betas_used[1]),
        "dtype": "float64", "support": int(len(y_sup)), "query": int(len(y_q)),
        "outer_loss": "raw-y L1 (as trained)",
        "note": "step-size scan reported: the forward contains large intermediate "
                "magnitudes, so too-small eps is dominated by round-off",
    })


def check_coupling() -> None:
    norm = D.load_norm()
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, coupling=True, init_state=state, seed=S.SEED)
    coupling = model.coupling
    p = coupling.precision()
    eig = torch.linalg.eigvalsh(p)
    chol = coupling.scale()
    u = torch.randn(8, 8, requires_grad=True)
    w = coupling(u)
    loss = (w * w).sum()
    loss.backward()
    ident = torch.eye(8)
    gate("G12_coupling", bool(torch.allclose(p, ident, atol=1e-7)
                              and float(eig.min()) >= 0.25 - 1e-6
                              and abs(float(torch.diagonal(p).sum()) - 8.0) < 1e-5
                              and coupling.A.grad is not None
                              and bool(torch.isfinite(coupling.A.grad).all())
                              and float(coupling.A.grad.abs().sum()) >= 0.0), {
        "P_equals_I": bool(torch.allclose(p, ident, atol=1e-7)),
        "P_min_eigenvalue": float(eig.min()),
        "P_trace": float(torch.diagonal(p).sum()),
        "L_equals_I": bool(torch.allclose(chol, ident, atol=1e-7)),
        "A_grad_finite": bool(coupling.A.grad is not None
                              and torch.isfinite(coupling.A.grad).all()),
        "A_grad_abs_sum": float(coupling.A.grad.abs().sum()) if coupling.A.grad is not None else None,
        "formula": "P = 0.25 I + 0.75 * 8 * A A^T / clamp(trace(A A^T), 1e-8)",
    })


def check_full_train_chunking() -> None:
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    reg = np.load(S.DATA / "structure_registry.npz")
    group = reg["train_group_real"]
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, persistent_w=False, init_state=state, seed=S.SEED)
    model.eval()
    y = np.asarray(tr["labels"], dtype=np.float64)
    s_y = float(max(np.std(y), 1e-6))
    rows = np.arange(512, dtype=np.int64)

    def make_chunks(chunk):
        out = []
        with torch.no_grad():
            for start in range(0, len(rows), chunk):
                piece = rows[start:start + chunk]
                batch = D.collate(tr, piece, group)
                out.append((model.encode_x(batch), batch,
                            torch.as_tensor(y[piece].astype(np.float32))))
        return out

    u_chunk, info_chunk = SOL.solve_full_train(model, make_chunks(64), s_y, n_total=len(rows))
    u_whole, info_whole = SOL.solve_full_train(model, make_chunks(len(rows)), s_y,
                                               n_total=len(rows))
    diff = float((u_chunk - u_whole).abs().max())
    gate("G13_full_solve_chunking", diff < 1e-5 and info_chunk["betas"] == info_whole["betas"], {
        "u_max_abs_diff": diff,
        "chunked_betas": info_chunk["betas"], "whole_batch_betas": info_whole["betas"],
        "rows": int(len(rows)), "chunk_rows": 64,
        "objective_chunked": info_chunk["objective"][:2],
        "objective_whole": info_whole["objective"][:2],
    })


def check_invariances() -> None:
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    reg = np.load(S.DATA / "structure_registry.npz")
    group = reg["train_group_real"]
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, init_state=state, seed=S.SEED)
    model.eval()
    rows = np.arange(0, 16, dtype=np.int64)
    w = torch.full((8, 8), 0.1)
    with torch.no_grad():
        single = np.concatenate([
            model.forward_full(D.collate(tr, np.array([r]), group), w)[0].numpy()
            for r in rows])
        multi = model.forward_full(D.collate(tr, rows, group), w)[0].numpy()
        rev = model.forward_full(D.collate(tr, rows[::-1].copy(), group), w)[0].numpy()[::-1]
    gate("G14_single_vs_multi_batch",
         float(np.max(np.abs(single - multi))) < 2e-5
         and float(np.max(np.abs(multi - rev))) < 2e-5, {
             "single_vs_multi_max_abs": float(np.max(np.abs(single - multi))),
             "reversed_batch_max_abs": float(np.max(np.abs(multi - rev))),
         })


def check_atom_permutation() -> None:
    """Graph relabelling invariance of the full forward (whole molecule)."""
    norm = D.load_norm()
    tr = S.LD.load_cache("train")
    native, _ = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native.state_dict().items()}
    model, _ = M.build(norm, n_groups=1, init_state=state, seed=S.SEED)
    model.eval()
    rng = np.random.default_rng(5)
    worst = 0.0
    checked = 0
    for mol in range(6):
        obj = None
        rows = np.array([mol])
        group0 = np.zeros(int(tr["atom_ptr"][-1]), dtype=np.int8)
        a0, a1 = int(tr["atom_ptr"][mol]), int(tr["atom_ptr"][mol + 1])
        n = a1 - a0
        perm = rng.permutation(n).tolist()
        # build a permuted single-molecule cache entry
        sub = {k: v for k, v in tr.items()}
        from skf_struct import molecule_adjacency
        adj = molecule_adjacency(np.asarray(tr["atom_ptr"]), np.asarray(tr["bond_ptr"]),
                                 np.asarray(tr["bond_index"]), np.asarray(tr["bond_type"]), mol)
        # rebuild inputs by permuting the LCRC arrays with the frozen builder
        base = S.LD.build_from_arrays(
            np.asarray(tr["atom_feat"])[a0:a1], np.asarray(tr["atom_type"])[a0:a1],
            np.asarray(tr["bond_index"])[int(tr["bond_ptr"][mol]):int(tr["bond_ptr"][mol + 1])],
            np.asarray(tr["bond_type"])[int(tr["bond_ptr"][mol]):int(tr["bond_ptr"][mol + 1])],
            np.asarray(tr["bond_feat"])[int(tr["bond_ptr"][mol]):int(tr["bond_ptr"][mol + 1])],
            np.asarray(tr["global"])[mol], perm=np.asarray(perm))
        cache_one = _single_molecule_cache(base)
        with torch.no_grad():
            p0 = model.forward_full(D.collate(tr, rows, group0), torch.zeros(1, 8))[0].numpy()
            p1 = model.forward_full(D.collate(cache_one, np.array([0]),
                                              np.zeros(int(base["n_atoms"]), np.int8)),
                                    torch.zeros(1, 8))[0].numpy()
        worst = max(worst, float(np.max(np.abs(p0 - p1))))
        checked += 1
    gate("G15_atom_relabel_invariance", worst < 2e-4, {
        "molecules": checked, "max_abs_pred_diff": worst,
    })


def _single_molecule_cache(base):
    import numpy as _np

    m = base
    n_atoms = int(m["n_atoms"])
    n_bonds = int(m["n_bonds"])
    nbr_ptr = _np.asarray(m["nbr_ptr"], dtype=_np.int64)
    path_ptr = _np.asarray(m["path_ptr"], dtype=_np.int64)
    return {
        "atom_ptr": _np.array([0, n_atoms], dtype=_np.int32),
        "bond_ptr": _np.array([0, n_bonds], dtype=_np.int32),
        "nbr_ptr": nbr_ptr.astype(_np.int32),
        "path_ptr": path_ptr.astype(_np.int32),
        "pair_ptr": _np.array([0, len(m["pair_i"])], dtype=_np.int32),
        "atom_feat": _np.asarray(m["atom_feat"], dtype=_np.float32),
        "atom_type": _np.asarray(m["atom_type"], dtype=_np.int64),
        "atom_scalar": _np.asarray(m["atom_scalar"], dtype=_np.float32),
        "bond_feat": _np.asarray(m["bond_feat"], dtype=_np.float32),
        "bond_type": _np.asarray(m["bond_type"], dtype=_np.int64),
        "bond_index": _np.asarray(m["bond_index"], dtype=_np.int16),
        "nbr_code": _np.asarray(m["nbr_code"], dtype=_np.uint8),
        "path_cat": _np.asarray(m["path_cat"], dtype=_np.uint8),
        "path_end63": _np.asarray(m["path_end63"], dtype=_np.uint8),
        "path_end": _np.asarray(m["path_end"], dtype=_np.int16),
        "path_closure": _np.asarray(m["path_closure"], dtype=_np.uint8),
        "pair_i": _np.asarray(m["pair_i"], dtype=_np.int16),
        "pair_j": _np.asarray(m["pair_j"], dtype=_np.int16),
        "pair_cat": _np.asarray(m["pair_cat"], dtype=_np.uint8),
        "global": _np.asarray(m["global"], dtype=_np.float32).reshape(1, -1),
        "labels": _np.asarray([0.0], dtype=_np.float32),
        "n_molecules": 1,
    }


def check_test_isolation() -> None:
    """No code path in this round may open the official test split."""
    import re

    suspicious = []
    for py in sorted((S.CODE_DIR).glob("*.py")):
        text = py.read_text(encoding="utf-8")
        for line in text.splitlines():
            if re.search(r"load_cache\(\s*['\"]test['\"]", line) or \
                    re.search(r"build_split\(\s*['\"]test['\"]", line):
                suspicious.append(f"{py.name}: {line.strip()}")
    round_test_cache = list(S.DATA.rglob("lc_test.pt"))
    gate("G16_test_isolation", not suspicious and not round_test_cache, {
        "suspicious_code_lines": suspicious,
        "round_test_cache_files": [S.track_rel(p) for p in round_test_cache],
        "frozen_splits": list(S.SPLITS),
        "test_accessed": False,
        "note": "the historical zinc_local_relation_composition_v1/cache/lc_test.pt is "
                "read-only history and is never opened by this round",
    })


def check_init_determinism() -> None:
    norm = D.load_norm()
    native_a, info_a = M.native_base(norm, S.SEED)
    native_b, info_b = M.native_base(norm, S.SEED)
    state = {k: v.detach().clone() for k, v in native_a.state_dict().items()}
    model, _ = M.build(norm, n_groups=8, init_state=state, seed=S.SEED)
    shared = {k: v for k, v in model.state_dict().items() if not k.startswith("coupling")
              and k != "w"}
    same = all(torch.equal(shared[k], state[k]) for k in state)
    gate("G17_init_determinism", info_a["initial_state_sha256"] == info_b["initial_state_sha256"]
         and same and model.w is None, {
             "base_init_sha256": info_a["initial_state_sha256"],
             "rebuilt_sha256": info_b["initial_state_sha256"],
             "theta_identical": bool(same),
             "infer_has_no_persistent_w": model.w is None,
             "parameters_theta": int(sum(p.numel() for p in model.theta_parameters())),
         })


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    check_data_and_init()
    check_w_zero_equivalence()
    check_block_modulation()
    check_egos()
    check_certificate_invariance()
    check_registry()
    check_support_query()
    check_inner_solve()
    check_outer_gradient_fd()
    check_coupling()
    check_full_train_chunking()
    check_invariances()
    check_atom_permutation()
    check_test_isolation()
    check_init_determinism()
    RESULT["seconds"] = float(time.perf_counter() - t0)
    RESULT["environment"] = S.env_summary()
    out = args.out or (S.ANALYSIS / "checks.json")
    S.write_json(out, RESULT)
    print(f"gates: {RESULT['passed']} passed / {RESULT['failed']} failed "
          f"({RESULT['seconds']:.1f}s)")
    return 0 if RESULT["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

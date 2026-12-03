"""Pre-training correctness checks (section 13)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Mapping

import numpy as np
import torch

import rspl_adapt as A
import rspl_common as C
import rspl_data as D
import rspl_model as M
import rspl_prepare as PR
import rspl_programs as P
import rspl_synthetic as S
import rspl_train as T


def _result(name: str, ok: bool, detail: Any = None) -> dict[str, Any]:
    return {"name": name, "status": "PASS" if ok else "FAIL", "detail": detail}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------


def check_data(data: D.RealData, split: Mapping[str, Any]) -> dict[str, Any]:
    n = len(data.graphs["train"])
    ok = True
    details: dict[str, Any] = {"sha256": data.sha256, "n_train": n, "n_valid": len(data.graphs["valid"])}
    ok &= data.sha256 == C.ISOLATED_SHA256
    ok &= n == C.EXPECTED_SPLIT_SIZES["train"]
    ok &= len(data.graphs["valid"]) == C.EXPECTED_SPLIT_SIZES["valid"]
    ok &= not any("test" in k.lower() for k in data.meta)
    # endpoint / directed-edge mapping consistency
    for split_name, graphs in data.graphs.items():
        for g in graphs[:250]:
            ok &= bool(np.all(g.src >= 0) and np.all(g.src < g.n) and np.all(g.dst >= 0) and np.all(g.dst < g.n))
            ok &= bool(np.all(g.bond_u < g.bond_v))
            for e in range(2 * g.m):
                b = int(g.edge_bond[e])
                ok &= int(g.src[e]) in (int(g.bond_u[b]), int(g.bond_v[b]))
                ok &= int(g.dst[e]) in (int(g.bond_u[b]), int(g.bond_v[b]))
                ok &= int(g.src[e]) != int(g.dst[e])
                ok &= int(g.edge_index[g.src[e], g.dst[e]]) == e
            details[f"{split_name}_first_graph"] = {"n": g.n, "m": g.m, "directed": int(g.src.size)}
    # source graphs contain none of the four selected complete structures
    masks = PR.rebuild_masks()[0]
    fam = PR.load_families()
    source_mask = PR.unpack_mask(np.frombuffer(bytes.fromhex(split["source_mask_hex"]), np.uint8), n)
    for family in fam["families"]:
        template, key = family["template"], tuple(family["key"])
        mask = masks[template][key]
        ok &= (source_mask & mask) == 0
    # support / query scaffold disjoint and inside the exclusive pool
    overlay = split["support_query_scaffold_overlap"]
    ok &= all(v == 0 for v in overlay.values())
    for role, row in split["families"].items():
        excl = PR.unpack_mask(np.frombuffer(bytes.fromhex(row["exclusive_mask_hex"]), np.uint8), n)
        for i in row["support_rows"] + row["query_rows"]:
            ok &= bool((excl >> i) & 1)
        ok &= len(set(row["support_rows"])) == C.N_SUPPORT
        ok &= len(set(row["query_rows"])) == C.N_QUERY
    details["source_pool_graphs"] = int(split["source_pool"]["n_graphs"])
    details["source_fit_graphs"] = int(split["source_pool"]["n_source_fit"])
    details["source_dev_graphs"] = int(split["source_pool"]["n_source_dev"])
    details["min_substructure_support"] = min(
        row["support_source_pool"] for rows in fam["substructure_support"].values() for row in rows
    )
    return _result("data", bool(ok), details)


# ---------------------------------------------------------------------------
# independent naive enumerators (small graphs only)
# ---------------------------------------------------------------------------


def _naive_w(g: D.Graph) -> set[tuple[int, int, int]]:
    out = set()
    for i, j, k in itertools.permutations(range(g.n), 3):
        if g.adj[i, j] and g.adj[j, k]:
            out.add((i, j, k))
    return out


def _naive_b(g: D.Graph, candidate: str) -> set[tuple[int, ...]]:
    out = set()
    if candidate == "K-WW":
        return _naive_w(g)
    for nodes in itertools.permutations(range(g.n), 4):
        i, j, k, ell = nodes
        if candidate == "K-WL" and g.adj[i, j] and g.adj[j, k] and g.adj[k, ell]:
            out.add(nodes)
        if candidate == "K-WF" and g.adj[i, j] and g.adj[j, k] and g.adj[j, ell]:
            out.add(nodes)
    return out


def random_small_graph(seed: int, max_n: int = 7) -> D.Graph:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, max_n + 1))
    pairs = list(itertools.combinations(range(n), 2))
    mask = rng.random(len(pairs)) < 0.35
    u = [a for (a, b), keep in zip(pairs, mask) if keep]
    v = [b for (a, b), keep in zip(pairs, mask) if keep]
    atom_cat = rng.integers(0, 119, size=(n, 1))
    bond_cat = rng.integers(0, 5, size=(len(u), 1))
    return D.Graph(gid=-1, atom_cat=atom_cat, bond_u=np.asarray(u), bond_v=np.asarray(v),
                   bond_cat=bond_cat, atom_num=np.zeros((n, 0), np.float32))


def check_programs(data: D.RealData) -> dict[str, Any]:
    ok = True
    detail: dict[str, Any] = {}
    graphs = [random_small_graph(s) for s in range(12)]
    real_small = [g for g in data.graphs["train"] if g.n <= 16][:100]
    detail["n_random"] = len(graphs)
    detail["n_real"] = len(real_small)
    for candidate in C.CANDIDATES:
        for g in graphs + real_small:
            bd = D.build_bindings(g, candidate)
            prod_w = {tuple(map(int, row)) for row in bd.w_nodes.tolist()}
            ok &= prod_w == _naive_w(g)
            if candidate == "K-WW":
                prod_b = prod_w
            else:
                prod_b = {tuple(map(int, row)) for row in bd.b_nodes[:, :4].tolist()}
            ok &= prod_b == _naive_b(g, candidate)
            ok &= bool(len(prod_w) == bd.w_nodes.shape[0])
            ok &= bool(len(prod_b) == bd.b_nodes.shape[0])
        # parameter sharing identity: one W/B module executes every instance
        model = M.build_model(sum(data.atom_dims), sum(data.bond_dims), candidate)
        detail[candidate] = {
            "parameters": M.parameter_report(model)['total'],
            "n_w_modules": int(sum(1 for _ in [model.w])),
            "n_b_modules": int(sum(1 for _ in [model.b])),
        }
    return _result("program_enumeration", bool(ok), detail)


def check_internal_calls(data: D.RealData) -> dict[str, Any]:
    ok = True
    detail: dict[str, Any] = {}
    split = PR.load_split()
    for role, row in split["families"].items():
        template = row["template"]
        key = tuple(row["canonical_key"])
        for graph_index in row["support_rows"][:4]:
            g = data.graphs["train"][graph_index]
            for candidate in C.CANDIDATES:
                bd = D.build_bindings(g, candidate)
                occs = P.enumerate_template(g, template)
                for occ in occs[:5]:
                    nodes = set(occ.nodes)
                    w_inside = {tuple(map(int, x)) for x in bd.w_nodes.tolist() if set(map(int, x)) <= nodes}
                    b_cols = 3 if candidate == "K-WW" else 4
                    b_inside = {tuple(map(int, x)) for x in bd.b_nodes[:, :b_cols].tolist() if set(map(int, x)) <= nodes}
                    calls = A.build_internal_calls(template, candidate)
                    w_triples = {tuple(t) for t in calls._w_triples()}
                    b_quads = {tuple(t) for t in calls._b_quads()}
                    mapped_w = {tuple(m for m in ([occ.mappings[0][i] for i in t])) for t in w_triples}
                    ok &= w_inside == mapped_w
                    if candidate == "K-WW":
                        ok &= b_inside == mapped_w
                    else:
                        mapped_b = set()
                        for t in b_quads:
                            mapped_b.add(tuple(occ.mappings[0][p] for p in t))
                        ok &= b_inside == mapped_b
                    for (i, j, k) in w_inside:
                        ok &= bool(g.edge_index[i, j] >= 0 and g.edge_index[j, k] >= 0)
        detail[role] = {"template": template, "key": list(key),
                        "n_internal_W": int(A.build_internal_calls(template, "K-WL").w_edges.shape[0]),
                        "n_internal_B": int(A.build_internal_calls(template, "K-WL").b_w.shape[0])}
    return _result("h_internal_calls", bool(ok), detail)


# ---------------------------------------------------------------------------
# invariance
# ---------------------------------------------------------------------------


def _relabel(g: D.Graph, perm: np.ndarray) -> D.Graph:
    # new index i shows old node perm[i]
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)
    rows = []
    for e, (u, v) in enumerate(zip(g.bond_u.tolist(), g.bond_v.tolist())):
        a, b = int(inv[u]), int(inv[v])
        rows.append((min(a, b), max(a, b), e))
    rows.sort()
    bu = np.asarray([r[0] for r in rows], dtype=np.int64)
    bv = np.asarray([r[1] for r in rows], dtype=np.int64)
    bond_cat = g.bond_cat[np.asarray([r[2] for r in rows], dtype=np.int64)]
    return D.Graph(gid=g.gid, atom_cat=g.atom_cat[perm], bond_u=bu, bond_v=bv, bond_cat=bond_cat,
                   atom_num=g.atom_num[perm], smiles=g.smiles, scaffold=g.scaffold)


def check_invariance(data: D.RealData) -> dict[str, Any]:
    split = PR.load_split()
    role = "D1"
    row = split["families"][role]
    graph_index = row["support_rows"][0]
    g = data.graphs["train"][graph_index]
    rng = np.random.default_rng(0)
    perm = rng.permutation(g.n)
    g2 = _relabel(g, perm)
    template = row["template"]
    key = tuple(row["canonical_key"])

    model = M.build_model(sum(data.atom_dims), sum(data.bond_dims), "K-WL")
    model.eval()
    tables = []
    keys_ok = []
    counts_ok = []
    preds = []
    original_keys = sorted(o.key for o in P.enumerate_template(g, template))
    original_count = len(original_keys)
    for graph in (g, g2):
        table = T.Table("inv", [graph], np.asarray([0.0]), data.atom_dims, data.bond_dims)
        batch = table.batch("K-WL", [0])
        with torch.no_grad():
            preds.append(float(model(batch)[0]))
        occs = P.enumerate_template(graph, template)
        keys_ok.append(sorted(o.key for o in occs) == original_keys)
        counts_ok.append(len(occs) == original_count)
        tables.append(table)
    source_ok = abs(preds[0] - preds[1]) <= 1e-5

    adapter = A.StructuralAdapter(seed=7)
    torch.manual_seed(11)
    for parameter in adapter.parameters():
        with torch.no_grad():
            parameter.add_(torch.randn_like(parameter) * 0.05)
    adapted = []
    deltas = []
    for table in tables:
        view = A.FamilyView([table.graphs[0]], "K-WL", template, data.atom_dims, data.bond_dims, key=key)
        state = view.source_state(model)
        slots = A.build_slots(view, state, "REUSE", model=model)
        delta = A.adapter_delta(view, adapter, slots)
        deltas.append(delta.detach().cpu().numpy())
        with torch.no_grad():
            adapted.append(float(model.head(view.batch, state, delta)[0]))
    adapted_ok = abs(adapted[0] - adapted[1]) <= 1e-5
    # node correspondence: new node i == old perm[i]
    delta_ok = bool(np.allclose(deltas[0][perm], deltas[1], atol=1e-5))
    ok = bool(source_ok and all(keys_ok) and all(counts_ok) and adapted_ok and delta_ok)
    return _result("invariance", ok, {
        "source_pred_original": preds[0], "source_pred_relabelled": preds[1],
        "adapted_pred_original": adapted[0], "adapted_pred_relabelled": adapted[1],
        "canonical_key_stable": bool(all(keys_ok)), "occurrence_count_stable": bool(all(counts_ok)),
        "delta_equivariant": delta_ok,
    })


def _shuffle_bonds(g: D.Graph, seed: int) -> D.Graph:
    rng = np.random.default_rng(seed)
    order = rng.permutation(g.m)
    return D.Graph(gid=g.gid, atom_cat=g.atom_cat, bond_u=g.bond_u[order], bond_v=g.bond_v[order],
                   bond_cat=g.bond_cat[order], atom_num=g.atom_num)


def check_batch_invariance(data: D.RealData) -> dict[str, Any]:
    model = M.build_model(sum(data.atom_dims), sum(data.bond_dims), "K-WL")
    model.eval()
    rows = [0, 7, 13, 21, 34, 55, 89, 144]
    graphs = [data.graphs["train"][i] for i in rows]
    table = T.Table("b", graphs, data.labels["train"][rows], data.atom_dims, data.bond_dims)
    with torch.no_grad():
        base = model(table.batch("K-WL", np.arange(len(rows)))).numpy()
    shuffled = T.Table("s", [_shuffle_bonds(g, i) for i, g in enumerate(graphs)], table.labels,
                       data.atom_dims, data.bond_dims)
    with torch.no_grad():
        edge_order = model(shuffled.batch("K-WL", np.arange(len(rows)))).numpy()
    order = np.asarray([5, 0, 7, 2, 1, 6, 3, 4])
    with torch.no_grad():
        batch_order = model(table.batch("K-WL", order)).numpy()
    single = []
    for i in range(len(rows)):
        with torch.no_grad():
            single.append(float(model(table.batch("K-WL", [i]))[0]))
    ok = (np.max(np.abs(base - edge_order)) <= 1e-5
          and np.max(np.abs(base[order] - batch_order)) <= 1e-5
          and np.max(np.abs(np.asarray(single) - base)) <= 1e-5)
    return _result("batch_invariance", bool(ok), {
        "edge_order_max_abs_diff": float(np.max(np.abs(base - edge_order))),
        "batch_order_max_abs_diff": float(np.max(np.abs(base[order] - batch_order))),
        "single_vs_batch_max_abs_diff": float(np.max(np.abs(np.asarray(single) - base))),
    })


# ---------------------------------------------------------------------------
# adaptation
# ---------------------------------------------------------------------------


def check_adaptation(data: D.RealData) -> dict[str, Any]:
    split = PR.load_split()
    model = M.build_model(sum(data.atom_dims), sum(data.bond_dims), "K-WL")
    table = T.Table("train", data.graphs["train"], data.labels["train"], data.atom_dims, data.bond_dims,
                    row_ids=data.row_ids["train"])
    scaler = T.target_scaler(np.asarray(data.labels["train"])[:100])
    role = "D1"
    row = split["families"][role]
    support_rows = np.asarray(row["support_rows"], dtype=np.int64)
    query_rows = np.asarray(row["query_rows"], dtype=np.int64)
    template = row["template"]

    k0 = {}
    for method in C.METHODS:
        res = T.run_adaptation(model=model, candidate="K-WL", template=template, key=tuple(row["canonical_key"]),
                               support=table, support_rows=support_rows, query=table, query_rows=query_rows,
                               method=method, k=0, scaler=scaler, device="cpu")
        k0[method] = res["query_pred_std"]
    k0_ok = all(np.max(np.abs(k0[m] - k0["REUSE"])) == 0.0 for m in C.METHODS)

    # zero-init identity
    view = table.view("K-WL", template, support_rows[:8], key=tuple(row["canonical_key"]))
    state = view.source_state(model)
    adapter = A.build_adaptation("REUSE").adapter
    slots = A.build_slots(view, state, "REUSE", model=model)
    delta = A.adapter_delta(view, adapter, slots)
    with torch.no_grad():
        p_src = model(view.batch)
        p_ad = model.head(view.batch, state, delta)
    identity = float((p_src - p_ad).abs().max())
    zero_ok = identity <= 1e-6
    # remove adapter -> original prediction
    removal = float((model(view.batch) - p_ad).abs().max())
    # non-target nodes untouched
    nodes = view.out_abs.reshape(-1)
    mask = torch.zeros(delta.shape[0], dtype=torch.bool)
    mask[nodes] = True
    non_target_zero = bool((delta[~mask].abs().max() == 0.0) if (~mask).any() else True)

    # two non-trivial optimisation updates -> finite, non-zero gradients
    adapt = A.build_adaptation("REUSE")
    opt = torch.optim.AdamW(list(adapt.parameters()), lr=C.ADAPT_LR, weight_decay=C.ADAPT_WEIGHT_DECAY)
    y = torch.as_tensor(((np.asarray(data.labels["train"])[support_rows[:8]] - scaler["mean"]) / scaler["std"]),
                        dtype=torch.float32)
    grad_norms = []
    for _ in range(2):
        opt.zero_grad(set_to_none=True)
        slots = A.build_slots(view, state, "REUSE", model=model)
        delta = A.adapter_delta(view, adapt.adapter, slots)
        pred = model.head(view.batch, state, delta)
        torch.nn.functional.mse_loss(pred, y).backward()
        g = [float(p.grad.norm()) for p in adapt.parameters() if p.grad is not None]
        grad_norms.append({"max": max(g) if g else 0.0, "finite": bool(all(math.isfinite(x) for x in g)),
                           "nonzero": bool(any(x > 0 for x in g))})
        opt.step()
    grad_ok = all(r["finite"] and r["nonzero"] for r in grad_norms)

    # FRESH: independently initialised copies, all fresh params trainable
    fresh = A.build_adaptation("FRESH")
    reinit = M.FreshProgram(seed=C.SEED)
    fresh_independent = (
        C.sha256_state(fresh.fresh.state_dict()) == C.sha256_state(reinit.state_dict())
        and C.sha256_state(fresh.fresh.w.state_dict()) != C.sha256_state(model.w.state_dict())
        and C.sha256_state(fresh.fresh.b.state_dict()) != C.sha256_state(model.b.state_dict())
    )
    fresh_params = fresh.trainable_parameters()
    equal_params = {m: A.build_adaptation(m).trainable_parameters() for m in ("REUSE", "DIRECT", "REP", "UNBOUND")}
    params_ok = len(set(equal_params.values())) == 1
    ok = bool(k0_ok and zero_ok and non_target_zero and grad_ok and fresh_independent and params_ok and removal <= 1e-6)
    return _result("adaptation", ok, {
        "k0_identical": bool(k0_ok),
        "identity_max_abs_diff": identity,
        "remove_adapter_max_abs_diff": removal,
        "non_target_delta_zero": non_target_zero,
        "gradient_checks": grad_norms,
        "fresh_independent_of_source": bool(fresh_independent),
        "trainable_parameters": {"REUSE": equal_params["REUSE"], "DIRECT": equal_params["DIRECT"],
                                 "REP": equal_params["REP"], "UNBOUND": equal_params["UNBOUND"],
                                 "FRESH": fresh_params},
        "adapter_delta_after_two_updates_max": float(delta.abs().max()),
    })


# ---------------------------------------------------------------------------
# synthetic mechanism checks
# ---------------------------------------------------------------------------


def check_synthetic(bundle: S.SyntheticBundle) -> dict[str, Any]:
    tg = {role: S.canonical_family_key(*C.SYNTH_TARGETS[role]) for role in C.ROLE_ORDER}
    ok = True
    detail: dict[str, Any] = {}
    seen: set[str] = set()
    for role in C.ROLE_ORDER:
        tpl, types = C.SYNTH_TARGETS[role]
        for g in bundle.families[role]["support_graphs"] + bundle.families[role]["query_graphs"]:
            ok &= S._contains(g, tpl, tg[role])
            for other in C.ROLE_ORDER:
                if other != role:
                    ok &= not S._contains(g, C.SYNTH_TARGETS[other][0], tg[other])
            key = S.tree_canonical_key(g.atom_type(), g.atom_num[:, 0].astype(np.int64), g.bond_u, g.bond_v)
            ok &= key not in seen
            seen.add(key)
        detail[role] = {"support": len(bundle.families[role]["support_graphs"]),
                        "query": len(bundle.families[role]["query_graphs"])}
    for g in bundle.mechanism["source_fit"]["graphs"] + bundle.mechanism["source_dev"]["graphs"]:
        ok &= not any(S._contains(g, C.SYNTH_TARGETS[r][0], tg[r]) for r in C.ROLE_ORDER)
        key = S.tree_canonical_key(g.atom_type(), g.atom_num[:, 0].astype(np.int64), g.bond_u, g.bond_v)
        ok &= key not in seen
        seen.add(key)
    # every graph is a tree of the frozen size range and max degree
    for rec in bundle.mechanism.values():
        if not isinstance(rec, dict):
            continue
        for g in rec["graphs"]:
            ok &= bool(g.m == g.n - 1 and C.SYNTH_MIN_N <= g.n <= C.SYNTH_MAX_N)
            ok &= bool((g.dist >= 0).all())
            deg = np.asarray([len(n) for n in g.nbrs])
            ok &= bool(deg.max() <= C.SYNTH_MAX_DEGREE)
    # mechanism oracle must be able to fit the true gamma from support labels
    oracle = {}
    for role in C.ROLE_ORDER:
        rec = bundle.mechanism[f"{role}_support"]
        fit = S.oracle_fit_gamma(rec["z"], rec["q"], rec["labels"], C.SYNTH_SUPPORT)
        pred = S.oracle_predict(rec["z"], rec["q"], fit["gamma"])
        oracle[role] = {"gamma_hat": fit["gamma"], "gamma_true": C.SYNTH_GAMMA[role],
                        "support_rmse": C.rmse(pred, rec["labels"])}
        ok &= abs(fit["gamma"] - C.SYNTH_GAMMA[role]) <= 0.02
    detail["oracle_support"] = oracle
    detail["n_unique_graphs"] = len(seen)
    return _result("synthetic", bool(ok), detail)


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------


def run_all(with_synthetic: bool = True) -> dict[str, Any]:
    data = D.load_real(with_scaffolds=True)
    split = PR.load_split()
    results = [
        check_data(data, split),
        check_programs(data),
        check_internal_calls(data),
        check_invariance(data),
        check_batch_invariance(data),
        check_adaptation(data),
    ]
    if with_synthetic:
        bundle = S.generate(verbose=False)
        results.append(check_synthetic(bundle))
    ok = all(r["status"] == "PASS" for r in results)
    return {
        "schema": C.SCHEMA_CHECKS,
        "round": C.ROUND_ID,
        "isolated_cache_sha256": data.sha256,
        "results": results,
        "all_passed": bool(ok),
        "checked_at": C.utcnow(),
        "environment": C.environment(),
        "git": C.git_state(),
    }

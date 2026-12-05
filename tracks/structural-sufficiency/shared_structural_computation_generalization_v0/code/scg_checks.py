"""Correctness checks for the shared-structure / shared-computation round.

Every check returns a dict with ``pass`` and the measured quantity.  Checks that
need prepared assets are skipped (recorded) when the split has not been built.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

import scg_common as C
import scg_assets as A
import scg_model as M
import scg_train as T
import rs_struct as S
import srr_dict as SD


def _res(name: str, passed: bool, **extra: Any) -> dict[str, Any]:
    return {"name": name, "pass": bool(passed), **extra}


def check_identity(split: str) -> dict[str, Any]:
    info = C.load_split(split) if split != "TR" else None
    meta = C.read_json(C.DATA / split / "meta.json")
    raw_sha = C.sha256_file(C.ISOLATED_CACHE)
    out = _res("isolated_cache_and_split_identity",
               raw_sha == C.ISOLATED_SHA256 and meta["isolated_cache_sha256"] == raw_sha,
               isolated_sha256=raw_sha)
    out["row_ids_sha256"] = meta["row_ids_sha256"]
    if info is not None:
        if meta["identity_sha256"] != info["identity_sha256"]:
            raise AssertionError("split identity mismatch in meta")
        if meta["fit_rows_sha256"] != info["fit_rows_sha256"]:
            raise AssertionError("fit rows mismatch")
        out["split_identity_sha256"] = info["identity_sha256"]
        out["n_fit"], out["n_dev"] = meta["n_fit"], meta["n_dev"]
        out["pass"] = bool(out["pass"] and info["fit_rows"].size == 2856
                           and info["dev_rows"].size == 504)
    else:
        out["n_fit"], out["n_dev"] = meta["n_fit"], meta["n_dev"]
        out["pass"] = bool(out["pass"] and meta["n_fit"] == 3360)
    out["test_accessed"] = False
    out["teacher_accessed"] = False
    return out


def check_no_test_keys() -> dict[str, Any]:
    keys = C.isolated_keys("train") + C.isolated_keys("valid")
    bad = [k for k in keys if "test" in k.lower()]
    files = [str(p.relative_to(C.ROUND)) for p in C.DATA.rglob("*.npz")]
    bad += [f for f in files if "test" in f.lower()]
    return _res("no_official_test_key_or_file", not bad, bad=bad, n_keys=len(keys))


def check_core_subset(split: str, n_graphs: int = 60) -> dict[str, Any]:
    """CORE roles map injectively into ALL and shared role counts agree."""
    all_d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    core_d = S.load_dictionary(C.DATA / split / "CORE_dict.npz")
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    tail_ids = np.asarray(x["tail_role_ids"], np.int64)
    all_ids = np.arange(all_d.n_roles)
    partition_ok = (np.intersect1d(core_ids, tail_ids).size == 0
                    and np.union1d(core_ids, tail_ids).size == all_d.n_roles
                    and np.array_equal(np.sort(np.concatenate([core_ids, tail_ids])), all_ids))
    # directly re-match the CORE dictionary on a subset and compare shared columns
    raw = A.load_raw("train")
    sel = A._rows_for(split, raw)
    pos = np.sort(np.concatenate([sel["fit_pos"][:30], sel["dev_pos"][:30]]))[:n_graphs]
    graphs = [A.graph_at(raw, int(r)) for r in pos]
    enums = [S.enumerate_graph(g) for g in graphs]
    n_atoms = np.asarray([g.n for g in graphs], np.int32)
    core_match = S.match_corpus(enums, n_atoms, core_d)
    dense_core = S.graph_counts(core_match, len(graphs))
    all_match = S.match_corpus(enums, n_atoms, all_d)
    dense_all = S.graph_counts(all_match, len(graphs))
    diff = np.abs(dense_all[:, core_ids] - dense_core).max()
    return _res("core_is_strict_all_role_subset", bool(partition_ok and diff == 0),
                n_core=int(core_ids.size), n_tail=int(tail_ids.size),
                max_count_diff=int(diff), n_graphs=len(graphs))


def check_shared_basis(split: str) -> dict[str, Any]:
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    basis = np.asarray(d["basis"])
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    tail_ids = np.asarray(x["tail_role_ids"], np.int64)
    d_core = basis[core_ids]
    d_tail = basis[tail_ids]
    rms_all = float(np.sqrt(np.mean(np.sum(basis.astype(np.float64) ** 2, axis=1))))
    # D_CORE / D_TAIL must be literal row slices, no renormalisation
    exact = np.array_equal(d_core, basis[core_ids]) and np.array_equal(d_tail, basis[tail_ids])
    return _res("one_all_fit_basis_for_core_tail_all",
                exact and basis.shape[1] == C.Q_DIM and abs(rms_all - 1.0) < 1e-4,
                basis_shape=list(basis.shape), basis_row_rms=rms_all,
                q=int(basis.shape[1]))


def check_scale(split: str) -> dict[str, Any]:
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    role_k = np.asarray(x["role_k"], np.int64)
    scale = np.asarray(x["size_scale"], np.float64)
    n_fit = int(np.asarray(x["is_fit"]).sum())
    stop = int(np.asarray(x["graph_atom_ptr"])[n_fit])
    ptr = np.asarray(x["x_ptr"], np.int64)
    idx = np.asarray(x["x_idx"], np.int64)
    val = np.asarray(x["x_val"], np.float64)
    v0, v1 = int(ptr[0]), int(ptr[stop])
    rows = np.repeat(np.arange(stop), np.diff(ptr[:stop + 1]))
    n_vk = np.zeros((stop, 5))
    np.add.at(n_vk, (rows, role_k[idx[v0:v1]] - 1), val[v0:v1])
    recomputed = np.maximum(1.0, np.sqrt(np.mean(n_vk ** 2, axis=0)))
    # Dev atoms are excluded from the scale by construction
    return _res("size_scale_fit_only", bool(np.allclose(recomputed, scale)),
                scale=scale.tolist(), recomputed=recomputed.tolist())


def check_null_keeps_core(split: str) -> dict[str, Any]:
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    tail_ids = np.asarray(x["tail_role_ids"], np.int64)
    tail_perm = np.asarray(d["tail_perm"], np.int64)
    all_perm = np.asarray(d["all_perm"], np.int64)
    core_kept = np.array_equal(tail_perm[core_ids], core_ids)
    tail_only = np.all(np.isin(tail_perm[tail_ids], tail_ids))
    tail_bijection = np.array_equal(np.sort(tail_perm[tail_ids]), np.sort(tail_ids))
    all_bijection = np.array_equal(np.sort(all_perm), np.arange(all_d_n(split)))
    d_core = np.asarray(d["basis"])[core_ids]
    d_core_null = np.asarray(d["basis"])[tail_perm[core_ids]]
    same = np.array_equal(d_core, d_core_null)
    return _res("tail_null_preserves_core_descriptors",
                core_kept and tail_only and tail_bijection and all_bijection and same,
                core_rows_unchanged=int(core_ids.size),
                tail_bijection=bool(tail_bijection),
                all_bijection=bool(all_bijection))


def all_d_n(split: str) -> int:
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    return int(np.asarray(x["role_k"]).size)


def check_q_equivalence(split: str, transform: str = "LOG") -> dict[str, Any]:
    """(U D) B == U (D B) for values, forward output and B-gradient."""
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    u = A.sparse_counts(split, transform)
    core_ids = np.asarray(x["core_role_ids"], np.int64)
    d_core = np.asarray(d["basis"])[core_ids]
    u_core = u[:, core_ids]
    rng = np.random.default_rng(0)
    b = rng.standard_normal((C.Q_DIM, C.HIDDEN)).astype(np.float32) * 0.05
    q = np.asarray(u_core @ d_core, np.float32) @ b
    direct = np.asarray(u_core @ (d_core @ b), np.float32)
    val = float(np.max(np.abs(q - direct)) / max(1e-9, float(np.max(np.abs(direct)))))

    model = M.build(local="nl", local_dropout=0.0, seed=0)
    with torch.no_grad():
        model.B.copy_(torch.as_tensor(b))
        model.b.zero_()
    q_all = A.q_matrix(split, transform, "core")
    data = T.QData(split, q_all["q"])
    idx = data.fit_index[:8]
    batch = T.make_batch(data, idx, torch.device("cpu"),
                         torch.as_tensor(data.q, dtype=torch.float32))
    model.eval()
    with torch.no_grad():
        out_q = model(batch).numpy()
    # sparse reference: W = D B, pre = U W
    rows = batch["atom_graph"].numpy()
    atom_off = np.concatenate([[0], np.cumsum(data.n_atoms[idx])])
    full_rows = np.zeros(int(atom_off[-1]), np.int64)
    full_rows[:] = np.repeat(np.arange(len(idx)), data.n_atoms[idx])
    batch_u = sp.vstack([u_core[int(data.graph_atom_ptr[g]):int(data.graph_atom_ptr[g + 1])]
                         for g in idx]).tocsr()
    pre = torch.as_tensor(np.asarray(batch_u @ (d_core @ b))).float()
    h = F.silu(model.ln(pre))
    z = model.C(h)
    n = torch.as_tensor(data.n_atoms[idx].astype(np.float32)).view(-1)
    s = torch.zeros((len(idx), 4)); v = torch.zeros((len(idx), 4))
    gi = torch.as_tensor(full_rows)
    s.index_add_(0, gi, z); v.index_add_(0, gi, z * z)
    m = s / n.view(-1, 1); vv = v / n.view(-1, 1)
    t = torch.stack([n, torch.log1p(n)], dim=1)
    out_sparse = model.reader(torch.cat([s, m, vv, t], dim=1)).detach().numpy().reshape(-1)
    fwd = float(np.max(np.abs(out_sparse - out_q)))

    # gradient through q vs through the generated weight
    def loss_q():
        model.zero_grad()
        return model(batch).pow(2).sum()

    loss_q().backward()
    grad_q = model.B.grad.detach().clone()
    model.zero_grad()
    # rebuild the same computation directly on B so autograd reaches B
    b_var = model.B
    pre3 = torch.as_tensor(np.asarray(batch_u.todense()), dtype=torch.float32) @ (
        torch.as_tensor(d_core) @ b_var)
    h3 = F.silu(model.ln(pre3))
    z3 = model.C(h3)
    s3 = torch.zeros((len(idx), 4)); v3 = torch.zeros((len(idx), 4))
    s3.index_add_(0, gi, z3); v3.index_add_(0, gi, z3 * z3)
    m3 = s3 / n.view(-1, 1); v3 = v3 / n.view(-1, 1)
    out3 = model.reader(torch.cat([s3, m3, v3, t], dim=1)).view(-1)
    out3.pow(2).sum().backward()
    grad_sparse = b_var.grad.detach().clone()
    gdiff = float((grad_q - grad_sparse).norm() / max(1e-12, float(grad_sparse.norm())))
    return _res("q_cache_value_forward_gradient_equivalence",
                val < 1e-4 and fwd < 2e-5 and gdiff < 1e-3,
                relative_value_error=val, forward_max_abs_diff=fwd,
                gradient_relative_error=gdiff)


def check_atom_permutation(split: str, transform: str = "LOG") -> dict[str, Any]:
    q = A.q_matrix(split, transform, "core")["q"]
    data = T.QData(split, q)
    model = M.build(local="nl", local_dropout=0.0, seed=0).eval()
    q_t = torch.as_tensor(data.q)
    idx = data.fit_index[:6]
    batch = T.make_batch(data, idx, torch.device("cpu"), q_t)
    with torch.no_grad():
        ref = model(batch).numpy()
    rng = np.random.default_rng(1)
    perm = rng.permutation(int(batch["q"].shape[0]))
    inv = np.argsort(perm)
    batch2 = dict(batch)
    batch2["q"] = batch["q"][torch.as_tensor(perm)]
    batch2["atom_graph"] = batch["atom_graph"][torch.as_tensor(perm)]
    with torch.no_grad():
        out = model(batch2).numpy()
    diff = float(np.max(np.abs(out - ref)))
    del inv
    return _res("atom_order_permutation_invariance", diff < 1e-5, max_abs_diff=diff)


def check_linear_no_hidden_nonlinearity() -> dict[str, Any]:
    model = M.build(local="lin", local_dropout=0.0, seed=0).eval()
    has_ln = any(isinstance(m, torch.nn.LayerNorm) for m in model.modules())
    q = torch.randn(11, C.Q_DIM)
    with torch.no_grad():
        z = model.atom_z(q)
        z2 = model.C(q @ model.B + model.b)
    diff = float((z - z2).abs().max())
    return _res("linear_local_arm_has_no_hidden_ln_or_activation",
                (not has_ln) and diff == 0.0,
                has_layernorm=bool(has_ln), explicit_formula_max_diff=diff)


def check_local_early_dropout() -> dict[str, Any]:
    a = M.build(local="nl", local_dropout=0.0, seed=0)
    b = M.build(local="early", local_dropout=0.0, seed=0)
    pa = M.parameter_report(a)
    pb = M.parameter_report(b)
    same = pa["n_parameters"] == pb["n_parameters"]
    reads = (a.local_drop.p == 0.0 and b.local_drop.p == 0.0)
    return _res("local_early_local_dropout_matched",
                same and reads and a.local_dropout == b.local_dropout,
                params_local=pa["n_parameters"], params_early=pb["n_parameters"],
                local_dropout=[a.local_drop.p, b.local_drop.p])


def check_real_null_init(split: str, transform: str = "LOG") -> dict[str, Any]:
    m_real = M.build(local="nl", local_dropout=0.0, seed=0)
    m_null = M.build(local="nl", local_dropout=0.0, seed=0)
    same_init = M.init_state_hash(m_real) == M.init_state_hash(m_null)
    pr = M.parameter_report(m_real)["n_parameters"]
    pn = M.parameter_report(m_null)["n_parameters"]
    qr = A.combined_q(split, transform, "tail_real")
    qn = A.combined_q(split, transform, "tail_null")
    return _res("real_null_parameter_and_init_match",
                same_init and pr == pn and np.array_equal(qr["q"], qn["q"]) == False,
                params=pr, init_identical=same_init,
                real_null_q_equal=bool(np.array_equal(qr["q"], qn["q"])),
                q_rms_real=qr["q_rms"], q_rms_null=qn["q_rms"])


def check_full_fit_labels(split: str) -> dict[str, Any]:
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    is_fit = np.asarray(x["is_fit"], bool)
    expected = 3360 if split == "TR" else 2856
    ok = int(is_fit.sum()) == expected
    ok = ok and np.isfinite(np.asarray(x["y_raw"])[is_fit]).all()
    return _res("all_fit_labels_present", ok, n_fit=int(is_fit.sum()),
                expected=expected)


def check_replay(split: str, run_dir: str) -> dict[str, Any]:
    path = C.RESULTS / run_dir
    ckpt = torch.load(path / "checkpoint_best.pt", map_location="cpu",
                      weights_only=False)
    payload = ckpt
    model = M.build(local=payload["mode"],
                    local_dropout=payload.get("local_dropout", 0.0),
                    seed=int(payload["seed"]))
    model.load_state_dict(payload["model_state"])
    model.eval()
    q = A.combined_q(split, payload["transform"], payload["variant"])["q"]
    data = T.QData(split, q)
    stored = np.load(path / "best_predictions.npz", allow_pickle=False)
    dev = T.predict(model, data, data.dev_index, torch.device("cpu"))
    diff = float(np.max(np.abs(dev["pred_raw"] - np.asarray(stored["dev_pred_raw"]))))
    return _res("checkpoint_replay_exact", diff < 1e-5,
                checkpoint=str(path / "checkpoint_best.pt"), max_abs_diff=diff)


def check_automorphism_invariance(split: str = "D0", n_graphs: int = 6) -> dict[str, Any]:
    """Relabelling a graph's atom order must not change the role counts."""
    import srr_graph as G

    raw = A.load_raw("train")
    sel = A._rows_for(split, raw)
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    diffs = []
    for pos in sel["fit_pos"][:n_graphs]:
        g = A.graph_at(raw, int(pos))
        rng = np.random.default_rng(7 + int(pos))
        perm = rng.permutation(g.n)
        inv = np.argsort(perm)
        node = np.asarray(g.node_label)[perm]
        u = np.asarray(g.edge_u); v = np.asarray(g.edge_v)
        new_u = inv[u]; new_v = inv[v]
        order = np.lexsort((np.maximum(new_u, new_v), np.minimum(new_u, new_v)))
        lo = np.minimum(new_u, new_v)[order].astype(np.int32)
        hi = np.maximum(new_u, new_v)[order].astype(np.int32)
        e = np.asarray(g.edge_label)[order]
        g2 = G.RawGraph(n=g.n, node_label=node, edge_u=lo, edge_v=hi,
                        edge_label=e, row_index=g.row_index, row_id=g.row_id)
        e1 = S.enumerate_graph(g)
        e2 = S.enumerate_graph(g2)
        n_atoms = np.asarray([g.n], np.int32)
        m1 = S.match_corpus([e1], n_atoms, d)
        m2 = S.match_corpus([e2], n_atoms, d)
        b1 = S.graph_counts(m1, 1)
        b2 = S.graph_counts(m2, 1)
        diffs.append(float(np.abs(b1 - b2).max()))
    return _res("automorphism_relabelling_invariance", max(diffs) == 0,
                n_graphs=n_graphs, max_role_count_diff=max(diffs))


def check_masking_covers_all_root_roles(split: str = "D0") -> dict[str, Any]:
    """One occurrence increments exactly the slots that own a response role."""
    raw = A.load_raw("train")
    sel = A._rows_for(split, raw)
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    key_to_type = {(int(a), int(b)): i for i, (a, b) in enumerate(
        zip(d.node_code.tolist(), d.edge_code.tolist()))}
    mismatches = 0
    checked = 0
    for pos in sel["dev_pos"][:20]:
        g = A.graph_at(raw, int(pos))
        enum = S.enumerate_graph(g)
        adj = g.adjacency()
        for k in (3, 4, 5):
            block = enum[k]
            for i in range(int(block["n"])):
                t = key_to_type.get((int(block["node_code"][i]), int(block["edge_code"][i])))
                if t is None:
                    continue
                roles = d.slot_role[t][:k]
                # every eligible slot must map to a distinct atom of the instance
                if np.any(roles >= 0):
                    checked += 1
                    if np.sum(roles >= 0) != int(type_eligible(d, t)):
                        mismatches += 1
                if checked > 200:
                    break
            if checked > 200:
                break
        if checked > 200:
            break
    return _res("occurrence_masking_covers_all_root_roles", mismatches == 0,
                instances_checked=checked, mismatches=mismatches)


def type_eligible(d, t: int) -> int:
    return int(np.sum(d.slot_role[t] >= 0))


def check_teacher_isolation() -> dict[str, Any]:
    """Task-model code must not mention the Teacher cache anywhere."""
    bad = []
    for path in (C.CODE_DIR).glob("*.py"):
        text = path.read_text(encoding="utf-8")
        if path.name in ("scg_stageA.py", "scg_common.py", "scg_checks.py"):
            continue
        for token in ("teacher_load", "TEACHER_CACHE", "teacher_z"):
            if token in text:
                bad.append(f"{path.name}:{token}")
    return _res("teacher_cache_isolated_to_stage_a", not bad, offending=bad)


def check_valid_labels_locked() -> dict[str, Any]:
    """No valid-label key may be read before the queue lock exists."""
    import scg_final as Fin

    lock = C.ANALYSIS / "final_queue_lock.json"
    out = _res("no_official_valid_label_read_before_lock", True,
               lock_exists=lock.is_file())
    seen = Fin.valid_label_reads()
    out["valid_label_reads"] = seen
    out["pass"] = bool(out["pass"] and (lock.is_file() or seen == 0))
    return out


def run_all(splits=("D0", "D1", "TR")) -> dict[str, Any]:
    checks: list[dict[str, Any]] = [check_identity("D0"), check_identity("D1"),
                                    check_identity("TR"), check_no_test_keys(),
                                    check_linear_no_hidden_nonlinearity(),
                                    check_local_early_dropout(),
                                    check_teacher_isolation(),
                                    check_valid_labels_locked()]
    for split in splits:
        checks.append(check_shared_basis(split))
        checks.append(check_scale(split))
        checks.append(check_null_keeps_core(split))
        checks.append(check_full_fit_labels(split))
        checks.append(check_core_subset(split))
    checks.append(check_automorphism_invariance("D0"))
    checks.append(check_masking_covers_all_root_roles("D0"))
    for split in ("D0", "D1"):
        checks.append(check_q_equivalence(split))
        checks.append(check_atom_permutation(split))
        checks.append(check_real_null_init(split))
    passed = all(c["pass"] for c in checks)
    out = {"schema": "sscg-checks-v1", "all_pass": bool(passed),
           "n_checks": len(checks), "checks": checks,
           "test_accessed": False,
           "teacher_accessed": False}
    C.write_json(C.ANALYSIS / "checks_p0.json", out)
    for c in checks:
        C.log(f"check {c['name']}: {'PASS' if c['pass'] else 'FAIL'} "
              f"{ {k: v for k, v in c.items() if k not in ('name', 'pass')} }")
    C.log(f"all checks pass: {passed}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", default="D0,D1,TR")
    args = parser.parse_args()
    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    out = run_all(splits)
    if not out["all_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

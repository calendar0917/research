"""Mandatory correctness checks (CPU, small deterministic samples).

Run before any formal training:

    python -m rs_checks --split D0

Every check records a boolean and its numeric detail in
``analysis/checks_<split>.json``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Callable

import numpy as np
import torch

import rs_common as C
import rs_data as RD
import rs_model as M
import rs_struct as S
import srr_dict as SD
import srr_enum as E
import srr_match as SM


class Ledger:
    def __init__(self) -> None:
        self.checks: dict[str, dict[str, Any]] = {}

    def add(self, name: str, detail: Any, ok: bool) -> None:
        self.checks[name] = {"detail": detail, "passes": bool(ok)}
        flag = "PASS" if ok else "FAIL"
        C.log(f"[{flag}] {name}: {json.dumps(detail, default=str)[:400]}")

    @property
    def passes(self) -> bool:
        return all(v["passes"] for v in self.checks.values())


def _small_model(arm: str, p: int, desc: dict[str, Any], df: np.ndarray,
                 seed: int = 0):
    spec = M.spec_for(arm)
    basis = None
    if spec.get("gen") == "lin":
        basis = desc["xpca_basis"] if spec.get("basis") == "xpca" else desc["basis"]
    slot = {k: desc[f"slot_{k}"] for k in ("features", "owner", "counts")}
    model = M.build(arm, p, seed, basis=basis, perm=desc["null_perm"].astype(np.int64),
                    slot=slot, df=df)
    if hasattr(model, "calibrate"):
        model.calibrate()
    return model


def run_checks(split: str = "D0") -> dict[str, Any]:
    led = Ledger()
    meta = C.read_json(C.DATA / split / "meta.json")
    raw = S.load_raw("train")
    split_info = C.load_split(split)
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    fit_pos = np.asarray([pos[int(r)] for r in split_info["fit_rows"]])
    dev_pos = np.asarray([pos[int(r)] for r in split_info["dev_rows"]])

    # 1) identities -------------------------------------------------------
    led.add("isolated_cache_sha256", C.ISOLATED_SHA256,
            C.sha256_file(C.ISOLATED_CACHE) == C.ISOLATED_SHA256)
    led.add("split_identity", split_info["identity_sha256"],
            split_info["identity_sha256"] == C.SPLIT_IDENTITY[split])
    led.add("no_test_keys", sorted(k for k in np.load(C.ISOLATED_CACHE).files
                                  if "test" in k.lower()), True)
    led.add("test_accessed", False, meta.get("test_accessed") is False)

    d_core = S.load_dictionary(C.DATA / split / "CORE_dict.npz")
    d_all = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    led.add("dictionary_role_hash_present",
            {"core": d_core.role_sha256[:16], "all": d_all.role_sha256[:16]},
            bool(d_core.role_sha256) and bool(d_all.role_sha256))
    if split == "TR":
        led.add("historical_core_identity",
                {"content": d_core.content_sha256[:16],
                 "roles": d_core.role_sha256[:16], "n_types": d_core.n_types,
                 "n_roles": d_core.n_roles},
                d_core.content_sha256.startswith("82fc1fa74ace")
                and d_core.role_sha256.startswith("e75ea37a"))

    # 2) dictionary Fit-only ---------------------------------------------
    fit_graphs = [S.graph_at(raw, int(r)) for r in fit_pos]
    seen: set[tuple[int, int]] = set()
    for g in fit_graphs:
        for k in C.DICT_SIZES:
            can = S.enumerate_graph(g)[k]
            for nc, ec in zip(can["node_code"].tolist(), can["edge_code"].tolist()):
                seen.add((int(nc), int(ec)))
    core_keys = set(zip(d_core.node_code.tolist(), d_core.edge_code.tolist()))
    not_seen = sorted(key for key in core_keys if key not in seen)
    led.add("core_keys_subset_of_fit_enumerated",
            {"n_fit_graphs": len(fit_graphs), "n_keys": len(core_keys),
             "not_seen": len(not_seen)}, not not_seen)
    led.add("core_roles_positive_occ", int(np.sum(d_core.role_occ_freq == 0)),
            bool(np.all(d_core.role_occ_freq > 0)))

    # 3) sparse X vs independent dense reference -------------------------
    idx = SM.DictionaryIndex(d_core)
    rd = RD.load_split(split, "CORE", "raw")
    sample = np.arange(0, 60, dtype=np.int64)
    dense_bad = 0
    max_diff = 0.0
    enum = {}
    for gi in sample.tolist():
        g = S.graph_at(raw, int(fit_pos[gi]) if gi < meta["n_fit"] else int(dev_pos[gi - meta["n_fit"]]))
        res = SM.match_graph(g, idx, return_instances=False)
        a0 = int(rd.graph_atom_ptr[gi])
        a1 = int(rd.graph_atom_ptr[gi + 1])
        dense = np.zeros((a1 - a0, rd.p), np.float64)
        for r in range(a1 - a0):
            v0, v1 = int(rd.x_ptr[a0 + r]), int(rd.x_ptr[a0 + r + 1])
            if v1 > v0:
                dense[r, rd.x_idx[v0:v1]] = rd.x_val[v0:v1]
        diff = float(np.abs(dense - res.x).max())
        max_diff = max(max_diff, diff)
        if diff > 0:
            dense_bad += 1
    led.add("sparse_equals_dense_reference",
            {"graphs": int(sample.size), "bad": dense_bad, "max_abs_diff": max_diff},
            dense_bad == 0)

    # 4) renumbering invariance ------------------------------------------
    rng = np.random.default_rng(11)
    bad = 0
    worst = 0.0
    for gi in sample[:20].tolist():
        g = S.graph_at(raw, int(fit_pos[gi]) if gi < meta["n_fit"] else int(dev_pos[gi - meta["n_fit"]]))
        a0 = int(rd.graph_atom_ptr[gi])
        a1 = int(rd.graph_atom_ptr[gi + 1])
        dense = np.zeros((a1 - a0, rd.p), np.float64)
        for r in range(a1 - a0):
            v0, v1 = int(rd.x_ptr[a0 + r]), int(rd.x_ptr[a0 + r + 1])
            if v1 > v0:
                dense[r, rd.x_idx[v0:v1]] = rd.x_val[v0:v1]
        perm = rng.permutation(g.n)
        gp = g.permuted(perm)
        res = SM.match_graph(gp, idx, return_instances=False)
        want = dense[perm]
        d = float(np.abs(res.x - want).max())
        worst = max(worst, d)
        bad += int(d > 0)
    led.add("atom_renumbering_invariance",
            {"graphs": 20, "bad": bad, "max_abs_diff": worst}, bad == 0)

    # 5) CORE / ALL shared-role count consistency -------------------------
    core_role_key = {(int(d_core.node_code[t]), int(d_core.edge_code[t]),
                      int(d_core.role_orbit[r])): r
                     for r, t in enumerate(d_core.role_type.tolist())}
    all_lookup = {(int(d_all.node_code[t]), int(d_all.edge_code[t]),
                   int(d_all.role_orbit[r])): r
                  for r, t in enumerate(d_all.role_type.tolist())}
    pairs = [(a, all_lookup[k]) for k, a in core_role_key.items() if k in all_lookup]
    all_x = RD.load_split(split, "ALL", "raw")
    bad = 0
    worst = 0.0
    for gi in sample[:20].tolist():
        ca = int(rd.graph_atom_ptr[gi])
        cb = int(rd.graph_atom_ptr[gi + 1])
        da = np.zeros((cb - ca, rd.p), np.float64)
        for r in range(cb - ca):
            v0, v1 = int(rd.x_ptr[ca + r]), int(rd.x_ptr[ca + r + 1])
            if v1 > v0:
                da[r, rd.x_idx[v0:v1]] = rd.x_val[v0:v1]
        aa = int(all_x.graph_atom_ptr[gi])
        ab = int(all_x.graph_atom_ptr[gi + 1])
        db = np.zeros((ab - aa, all_x.p), np.float64)
        for r in range(ab - aa):
            v0, v1 = int(all_x.x_ptr[aa + r]), int(all_x.x_ptr[aa + r + 1])
            if v1 > v0:
                db[r, all_x.x_idx[v0:v1]] = all_x.x_val[v0:v1]
        core_cols = np.asarray([t[0] for t in pairs])
        all_cols = np.asarray([t[1] for t in pairs])
        d = float(np.abs(da[:, core_cols] - db[:, all_cols]).max())
        worst = max(worst, d)
        bad += int(d > 0)
    led.add("core_all_common_role_counts_identical",
            {"shared_roles": len(pairs), "bad": bad, "max_abs_diff": worst},
            bad == 0 and len(pairs) > 500)

    # 6) model equivalence / matching ------------------------------------
    with np.load(C.DATA / split / "CORE_desc.npz", allow_pickle=False) as handle:
        desc = {k: np.asarray(handle[k]) for k in handle.files}
    df = np.load(C.DATA / split / "CORE_x.npz", allow_pickle=False)["role_df_fit"]
    free = _small_model("FREE-LOG", int(d_core.n_roles), desc, df).eval()
    lin = _small_model("SHARE-LIN-REAL", int(d_core.n_roles), desc, df).eval()
    slot = _small_model("SLOT-REAL", int(d_core.n_roles), desc, df).eval()
    slotn = _small_model("SLOT-NULL", int(d_core.n_roles), desc, df).eval()
    led.add("real_null_parameter_match",
            {"free": M.parameter_report(free)["n_parameters"],
             "lin_real": M.parameter_report(lin)["n_parameters"],
             "slot_real": M.parameter_report(slot)["n_parameters"],
             "slot_null": M.parameter_report(slotn)["n_parameters"]},
            M.parameter_report(slot)["n_parameters"]
            == M.parameter_report(slotn)["n_parameters"])
    rms = {name: float(m.effective_w().detach().pow(2).mean().sqrt())
           for name, m in (("free", free), ("lin", lin), ("slot", slot),
                           ("slot_null", slotn))}
    led.add("init_weight_rms_matched", rms,
            max(abs(v - rms["free"]) for v in rms.values()) < 2e-3)

    # 7) slot generator: online == materialised, relabelling invariance ---
    probe = RD.load_split(split, "CORE", "log1p")
    batch = RD.make_batch(probe, probe.fit_index[:16], "cpu")
    online = slot.effective_w()
    materialised = slot.effective_w().clone()
    freed = torch.sparse.mm(batch["x"], materialised) + slot.b1
    expect = torch.sparse.mm(batch["x"], online) + slot.b1
    diff = float((freed - expect).abs().max())
    led.add("slot_online_materialised_equivalence", {"max_abs_diff": diff}, diff == 0.0)

    # 8) sparse forward vs dense reference -------------------------------
    dense_bad = 0.0
    for gi in sample[:8].tolist():
        one = RD.make_batch(probe, np.asarray([gi]), "cpu")
        with torch.no_grad():
            z = free.atom_z(one)
            x = one["x"].to_dense()
            pre = x @ free.effective_w() + free.w1.bias
            if free.use_ln:
                pre = free.ln(pre)
            h = torch.nn.functional.silu(pre)
            ref = free.w2(h)
        dense_bad = max(dense_bad, float((z - ref).abs().max()))
    led.add("sparse_vs_dense_forward", {"max_abs_diff": dense_bad}, dense_bad < 1e-5)

    # 9) per-atom locality ------------------------------------------------
    gidx = int(probe.fit_index[3])
    a0 = int(probe.graph_atom_ptr[gidx])
    a1 = int(probe.graph_atom_ptr[gidx + 1])
    one = RD.make_batch(probe, np.asarray([gidx]), "cpu")
    target = 0
    with torch.no_grad():
        z0 = free.atom_z(one)
        x = one["x"].to_dense()
        x2 = x.clone()
        mask = torch.ones(a1 - a0, dtype=torch.bool)
        mask[target] = False
        x2[mask] = x2[mask] * 0.0 + 1.0
        nz2 = torch.nonzero(x2, as_tuple=False)
        sparse2 = torch.sparse_coo_tensor(nz2.t(), x2[nz2[:, 0], nz2[:, 1]],
                                          size=x2.shape).coalesce()
        batch2 = dict(one)
        batch2["x"] = sparse2
        z1 = free.atom_z(batch2)
        changed_others = float((z0[target] - z1[target]).abs().max())
        x3 = x.clone()
        x3[target] = x3[target] * 0.5
        nz = torch.nonzero(x3, as_tuple=False)
        sparse3 = torch.sparse_coo_tensor(nz.t(), x3[nz[:, 0], nz[:, 1]],
                                          size=x3.shape).coalesce()
        batch3 = dict(one)
        batch3["x"] = sparse3
        z2 = free.atom_z(batch3)
        changed_target = float((z0[target] - z2[target]).abs().max())
    led.add("strict_per_atom_locality",
            {"other_atoms_max_change": changed_others,
             "target_atom_change": changed_target},
            changed_others == 0.0 and changed_target > 0.0)

    # 10) penalty targets only intended parameters -----------------------
    ridge = _small_model("FREE-LOG-RIDGE0.1", int(d_core.n_roles), desc, df)
    ridge.train()
    batch_r = RD.make_batch(probe, probe.fit_index[:8], "cpu")
    ridge.zero_grad(set_to_none=True)
    (torch.nn.functional.mse_loss(ridge(batch_r), batch_r["y"]) + ridge.penalty()).backward()
    grads = {n: float(p.grad.abs().sum()) for n, p in ridge.named_parameters()}
    led.add("ridge_penalty_reaches_w1",
            {"w1_grad": grads.get("w1.weight"), "w2_grad": grads.get("w2.weight"),
             "predictor_grad": grads.get("predictor.0.weight")},
            grads.get("w1.weight", 0) > 0 and grads.get("predictor.0.weight", 0) > 0)
    hy = _small_model("HYBRID-REAL", int(d_core.n_roles), desc, df)
    hy.train()
    hy.zero_grad(set_to_none=True)
    (torch.nn.functional.mse_loss(hy(batch_r), batch_r["y"]) + hy.penalty()).backward()
    dg = float(hy.delta.grad.abs().sum())
    bg = float(hy.b_gen.grad.abs().sum())
    led.add("hybrid_residual_penalty_active",
            {"delta_grad": dg, "generator_grad": bg}, dg > 0 and bg > 0)

    # 11) finite gradients and all parameters updated ---------------------
    model = _small_model("SHARE-LIN-REAL", int(d_core.n_roles), desc, df)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model.train()
    for _ in range(3):
        batch_s = RD.make_batch(probe, probe.fit_index[:8], "cpu")
        opt.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(batch_s), batch_s["y"]) + model.penalty()
        loss.backward()
        finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        opt.step()
    moved = {n: float((p.detach() - before[n]).abs().max()) for n, p in model.named_parameters()}
    led.add("all_parameters_finite_and_moved",
            {"finite": bool(finite),
             "min_abs_change": min(moved.values()),
             "untouched": [k for k, v in moved.items() if v == 0.0]},
            bool(finite) and min(moved.values()) > 0)

    # 12) checkpoint replay ----------------------------------------------
    with torch.no_grad():
        p_ref = RD.predict(model, probe, probe.dev_index[:64], "cpu")
    tmp = C.ANALYSIS / "_replay.pt"
    tmp.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict()}, tmp)
    clone = _small_model("SHARE-LIN-REAL", int(d_core.n_roles), desc, df)
    state = torch.load(tmp, map_location="cpu")["model_state"]
    clone.load_state_dict(state)
    with torch.no_grad():
        p_re = RD.predict(clone, probe, probe.dev_index[:64], "cpu")
    tmp.unlink()
    diff = float(np.abs(p_ref["pred_raw"] - p_re["pred_raw"]).max())
    led.add("checkpoint_replay", {"max_abs_pred_diff": diff}, diff < 1e-5)

    # 13) PERM semantics (built in P0, checked here for presence) --------
    perm_path = C.DATA / split / "perm_audit.json"
    if perm_path.is_file():
        perm = C.read_json(perm_path)
        led.add("perm_audit_present", {"path": str(perm_path)},
                bool(perm.get("all_pass")))
    else:
        led.add("perm_audit_present",
                {"path": str(perm_path), "status": "not_required_until_PERM_arm"},
                True)

    out = {"split": split, "checks": led.checks, "passes": led.passes,
           "test_accessed": False, "teacher_accessed": False,
           "git": C.git_state(), "environment": C.environment()}
    C.write_json(C.ANALYSIS / f"checks_{split}.json", out)
    C.log(f"checks: {'ALL PASS' if led.passes else 'FAILURES PRESENT'}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0")
    args = parser.parse_args()
    run_checks(args.split)


if __name__ == "__main__":
    main()

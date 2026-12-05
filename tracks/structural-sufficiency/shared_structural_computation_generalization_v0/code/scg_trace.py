"""Structural contribution trace: exact first-layer increments, real-occurrence
masking interventions and matched random controls.

The trace answers "is the learned computation structured?" for one trained arm:
which real occurrence contributes what, whether repeated observations of the same
structure type agree in direction, and how a real structure differs from a
structure-size / DF / mass matched random occurrence.

Model evidence only: masking an occurrence is an intervention on the model, not
a chemical edit.
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Mapping, Sequence

import numpy as np
import scipy.sparse as sp
import torch

import scg_common as C
import scg_assets as A
import scg_model as M
import scg_train as T
import rs_struct as S
import srr_enum as E
import srr_dict as SD


def load_arm(run_name: str) -> dict[str, Any]:
    path = C.RESULTS / run_name
    ckpt = torch.load(path / "checkpoint_final.pt", map_location="cpu",
                      weights_only=False)
    model = M.build(local=ckpt["mode"], local_dropout=ckpt["local_dropout"],
                    seed=int(ckpt["seed"]), use_v=bool(ckpt.get("use_v", True)))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    run = C.read_json(path / "run.json")
    return {"model": model, "run": run, "ckpt": ckpt,
            "B": ckpt["model_state"]["B"].detach().numpy().astype(np.float64),
            "b": ckpt["model_state"]["b"].detach().numpy().astype(np.float64)}


def transform_value(x: np.ndarray, transform: str, scale: np.ndarray) -> np.ndarray:
    if transform == "LOG":
        return np.log1p(x)
    if transform == "SCALED-LOG":
        return np.log1p(x) / scale
    if transform == "RAW-SCALED":
        return x / scale
    raise KeyError(transform)


def occurrence_delta(x: np.ndarray, transform: str, scale: np.ndarray) -> np.ndarray:
    """Exact decrement f(x) - f(x-1) when one occurrence is removed."""
    return transform_value(x, transform, scale) - transform_value(
        np.maximum(0, x - 1), transform, scale)


def role_mask(split: str, variant: str) -> np.ndarray:
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    p = int(np.asarray(x["role_k"]).size)
    mask = np.zeros(p, bool)
    core = np.asarray(x["core_role_ids"], np.int64)
    tail = np.asarray(x["tail_role_ids"], np.int64)
    if variant.startswith("core"):
        mask[core] = True
    elif variant.startswith("tail") or variant.startswith("all"):
        mask[:] = True
    else:
        raise KeyError(variant)
    return mask


def first_layer(split: str, run_name: str) -> dict[str, Any]:
    """Exact per-(atom, role) local increments and the size-level mass."""
    arm = load_arm(run_name)
    run = arm["run"]
    transform, variant = run["transform"], run["variant"]
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    basis = np.asarray(d["basis"]).astype(np.float64)
    role_k = np.asarray(x["role_k"], np.int64)
    scale = A.size_scale_of(split, role_k)
    W = basis @ arm["B"]                       # (P, 64) shared generated weights
    mask = role_mask(split, variant)
    ptr = np.asarray(x["x_ptr"], np.int64)
    idx = np.asarray(x["x_idx"], np.int64)
    val = np.asarray(x["x_val"], np.float64)
    n_fit_graphs = int(np.asarray(x["is_fit"]).sum())
    stop = int(np.asarray(x["graph_atom_ptr"])[n_fit_graphs])
    v0, v1 = int(ptr[0]), int(ptr[stop])
    cols = idx[v0:v1]
    counts = val[v0:v1]
    keep = mask[cols]
    cols, counts = cols[keep], counts[keep]
    value = transform_value(counts, transform, scale[cols])
    wnorm = np.linalg.norm(W[cols], axis=1)
    local_mass = value * wnorm
    # decomposition check on one Fit graph batch: sum of increments + b == pre
    q = A.combined_q(split, transform,
                     "core" if variant.startswith("core")
                     else ("tail_real" if variant.startswith("tail") else "all"))["q"]
    with torch.no_grad():
        pre_q = (torch.as_tensor(q[:200], dtype=torch.float32)
                 @ torch.as_tensor(arm["B"], dtype=torch.float32)
                 + torch.as_tensor(arm["b"], dtype=torch.float32))
    # direct sparse sum over the first 200 atoms
    checkpoint = object()
    del checkpoint
    pre_sparse = np.zeros((200, arm["B"].shape[1]))
    for a in range(200):
        s0, s1 = int(ptr[a]), int(ptr[a + 1])
        cs, xs = idx[s0:s1], val[s0:s1]
        keep = mask[cs]
        cs, xs = cs[keep], xs[keep]
        fv = transform_value(xs.astype(np.float64), transform, scale[cs])
        pre_sparse[a] = fv @ W[cs] + arm["b"]
    max_diff = float(np.max(np.abs(pre_sparse - pre_q.numpy().astype(np.float64))))
    sizes = {int(k): float(local_mass[role_k[cols] == k].sum())
             for k in C.DICT_SIZES}
    total = float(local_mass.sum())
    by_role = np.zeros(int(role_k.size))
    np.add.at(by_role, cols, local_mass)
    top_roles = np.argsort(-by_role)[:20]
    return {"arm": run_name, "transform": transform, "variant": variant,
            "decomposition_max_abs_diff": max_diff,
            "fit_local_mass_total": total,
            "local_mass_by_size": sizes,
            "local_mass_share_by_size": {k: (v / total if total > 0 else 0.0)
                                         for k, v in sizes.items()},
            "top_roles": [{"role": int(r), "k": int(role_k[r]),
                           "type": int(np.asarray(dict_role_type(split))[r]),
                           "local_mass": float(by_role[r])} for r in top_roles],
            "W_sha256": C.sha256_array(W.astype(np.float32))}


_ROLE_TYPE: dict[str, np.ndarray] = {}


def dict_role_type(split: str) -> np.ndarray:
    if split not in _ROLE_TYPE:
        _ROLE_TYPE[split] = np.asarray(np.load(C.DATA / split / "x.npz",
                                               allow_pickle=False)["role_type"], np.int64)
    return _ROLE_TYPE[split]


def collect_instances(split: str, type_ids: Sequence[int],
                      graph_indices: Sequence[int]) -> list[dict[str, Any]]:
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    key_to_type = {(int(a), int(b)): i for i, (a, b) in enumerate(
        zip(d.node_code.tolist(), d.edge_code.tolist()))}
    wanted = {int(t) for t in type_ids}
    raw = A.load_raw("train")
    sel = A._rows_for(split, raw)
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    row_ids = np.asarray(x["row_id"], np.int64)
    out = []
    for gi in graph_indices:
        local = int(sel["fit_pos"][gi]) if gi < sel["fit_pos"].size else \
            int(sel["dev_pos"][gi - sel["fit_pos"].size])
        graph = A.graph_at(raw, local)
        enum = S.enumerate_graph(graph)
        for k in (3, 4, 5):
            block = enum[k]
            for i in range(int(block["n"])):
                t = key_to_type.get((int(block["node_code"][i]), int(block["edge_code"][i])))
                if t is None or t not in wanted:
                    continue
                atoms = block["nodes"][i, :k].astype(np.int64)
                roles = d.slot_role[t][:k].astype(np.int64)
                out.append({"split": split, "graph": int(gi), "type": int(t),
                            "k": int(k), "atoms": atoms, "roles": roles,
                            "slots": np.arange(k), "row_id": int(row_ids[gi])})
    return out


def forward_graph(model, q: np.ndarray, n: int, device="cpu") -> float:
    qb = torch.as_tensor(q, dtype=torch.float32, device=device).view(-1, model.q_dim)
    batch = {"q": qb, "n": torch.tensor([float(n)], device=device),
             "atom_graph": torch.zeros(qb.shape[0], dtype=torch.long, device=device)}
    with torch.no_grad():
        return float(model(batch).item())


def mask_intervention(split: str, run_name: str, instances: Sequence[Mapping[str, Any]],
                      max_instances: int = 400) -> dict[str, Any]:
    """Exact whole-graph prediction change when one occurrence is removed."""
    arm = load_arm(run_name)
    run = arm["run"]
    model = arm["model"]
    transform, variant = run["transform"], run["variant"]
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    d = np.load(C.DATA / split / "desc.npz", allow_pickle=False)
    basis = np.asarray(d["basis"]).astype(np.float64)
    role_k = np.asarray(x["role_k"], np.int64)
    scale = A.size_scale_of(split, role_k)
    q = A.combined_q(split, transform,
                     "core" if variant.startswith("core")
                     else ("tail_real" if variant.startswith("tail") else "all"))["q"]
    ptr = np.asarray(x["x_ptr"], np.int64)
    graph_ptr = np.asarray(x["graph_atom_ptr"], np.int64)
    idx = np.asarray(x["x_idx"], np.int64)
    val = np.asarray(x["x_val"], np.float64)
    n_atoms = np.asarray(x["n_atoms"], np.int64)
    rows = []
    for rec in instances[:max_instances]:
        gi = int(rec["graph"])
        a0, a1 = int(graph_ptr[gi]), int(graph_ptr[gi + 1])
        qg = q[a0:a1].astype(np.float64).copy()
        base = forward_graph(model, qg, a1 - a0)
        for atom_local, role in zip(rec["atoms"].tolist(), rec["roles"].tolist()):
            atom = a0 + int(atom_local)
            if role < 0:
                continue
            s0, s1 = int(ptr[atom]), int(ptr[atom + 1])
            cs = idx[s0:s1]
            hit = np.flatnonzero(cs == role)
            if hit.size == 0:
                continue
            count = val[s0 + hit[0]]
            dl = float(occurrence_delta(np.asarray([count]), transform,
                                        np.asarray([scale[role]]))[0])
            qg[int(atom_local)] -= dl * basis[role]
        masked = forward_graph(model, qg, a1 - a0)
        rows.append({**{k: rec[k] for k in ("graph", "type", "k", "row_id")},
                     "base_pred": base, "masked_pred": masked,
                     "prediction_delta": masked - base})
    return {"arm": run_name, "n_instances": len(rows), "rows": rows}


def matched_random(split: str, run_name: str, instances: Sequence[Mapping[str, Any]],
                   all_pool: Sequence[Mapping[str, Any]], seed: int = 1703,
                   max_instances: int = 200) -> dict[str, Any]:
    """Same-size random real occurrences as the intervention baseline."""
    rng = np.random.default_rng(int(seed))
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    df = np.asarray(d.doc_freq, np.int64)
    by_size: dict[int, list[int]] = {}
    for j, rec in enumerate(all_pool):
        by_size.setdefault(int(rec["k"]), []).append(j)
    picks = []
    for rec in instances[:max_instances]:
        pool = by_size.get(int(rec["k"]), [])
        if len(pool) < 2:
            continue
        j = pool[int(rng.integers(0, len(pool)))]
        if int(all_pool[j]["type"]) == int(rec["type"]):
            continue
        picks.append({**all_pool[j], "matched_for": int(rec["type"]),
                      "matched_graph": int(rec["graph"]), "size": int(rec["k"])})
    return {"picks": picks, "df": df}


def describe_structure(d: SD.Dictionary, t: int) -> dict[str, Any]:
    k = int(d.k[t])
    labels = E.decode_node_code(int(d.node_code[t]), k)
    edge = E.decode_edge_code(int(d.edge_code[t]), k)
    atoms = []
    for lab in labels.tolist():
        h = lab % 6
        q = (lab // 6) % 6
        cls = lab // 36
        atoms.append({"class": int(cls), "charge": int(q), "h": int(h)})
    bonds = [{"i": i, "j": j, "class": int(edge[i, j])}
             for i in range(k) for j in range(i + 1, k) if int(edge[i, j]) > 0]
    return {"type": int(t), "k": k, "atoms": atoms, "bonds": bonds,
            "node_code": int(d.node_code[t]), "edge_code": int(d.edge_code[t]),
            "doc_freq": int(d.doc_freq[t])}


def run(run_name: str, split: str = "D0", *, n_types: int = 12,
        per_type: int = 24) -> dict[str, Any]:
    arm = load_arm(run_name)
    fl = first_layer(split, run_name)
    d = S.load_dictionary(C.DATA / split / "ALL_dict.npz")
    role_k = np.asarray(np.load(C.DATA / split / "x.npz",
                                allow_pickle=False)["role_k"], np.int64)
    top_roles = {int(r["type"]) for r in fl["top_roles"] if int(r["k"]) >= 3}
    ranked = []
    for rec in fl["top_roles"]:
        t = int(rec["type"])
        if t in top_roles:
            ranked.append(t)
    chosen = list(dict.fromkeys(ranked))[:n_types]
    if not chosen:
        # fall back to the most frequent high-order types
        cand = [t for t in range(d.n_types) if int(d.k[t]) >= 3]
        cand.sort(key=lambda t: -int(d.doc_freq[t]))
        chosen = cand[:n_types]
    x = np.load(C.DATA / split / "x.npz", allow_pickle=False)
    n_fit = int(np.asarray(x["is_fit"]).sum())
    fit_idx = np.arange(n_fit)
    dev_idx = np.arange(n_fit, int(np.asarray(x["n_atoms"]).size))
    fit_inst = collect_instances(split, chosen, fit_idx)
    dev_inst = collect_instances(split, chosen, dev_idx)
    # cap per type
    def cap(inst, m):
        out, seen = [], {}
        for rec in inst:
            t = int(rec["type"])
            if seen.get(t, 0) >= m:
                continue
            seen[t] = seen.get(t, 0) + 1
            out.append(rec)
        return out
    fit_inst = cap(fit_inst, per_type)
    dev_inst = cap(dev_inst, max(4, per_type // 2))
    fit_mask = mask_intervention(split, run_name, fit_inst, max_instances=300)
    dev_mask = mask_intervention(split, run_name, dev_inst, max_instances=300)
    pool = collect_instances(split, [t for t in range(d.n_types) if int(d.k[t]) >= 3],
                             dev_idx)
    pool = cap(pool, 60)
    rand = matched_random(split, run_name, dev_inst, pool)
    rand_mask = mask_intervention(split, run_name, rand["picks"], max_instances=200)
    # per-type direction consistency and real-vs-random comparison on Dev
    types = []
    for t in chosen:
        rows = [r for r in dev_mask["rows"] if int(r["type"]) == t]
        if not rows:
            continue
        deltas = np.asarray([r["prediction_delta"] for r in rows])
        types.append({
            "type": int(t), "n_dev_instances": int(len(rows)),
            "mean_abs_delta": float(np.mean(np.abs(deltas))),
            "sign_consistency": float(max(np.mean(deltas > 0), np.mean(deltas < 0))),
            "mean_delta": float(np.mean(deltas)),
            "structure": describe_structure(d, int(t)),
            "parents": [int(p) for p in _parents(d, int(t))],
        })
    real_abs = np.asarray([abs(r["prediction_delta"]) for r in dev_mask["rows"]])
    rand_abs = np.asarray([abs(r["prediction_delta"]) for r in rand_mask["rows"]])
    success = sorted(dev_mask["rows"], key=lambda r: -abs(r["prediction_delta"]))[:10]
    failure = [r for r in sorted(dev_mask["rows"],
                                 key=lambda r: -abs(r["prediction_delta"]))
               if abs(r["prediction_delta"]) < np.median(rand_abs)][:10]
    out = {"schema": "sscg-trace-v1", "arm": run_name, "split": split,
           "first_layer": fl,
           "types_analysed": types,
           "dev_real_instances": dev_mask["rows"][:120],
           "dev_random_instances": rand_mask["rows"][:120],
           "real_abs_delta_mean": float(real_abs.mean()) if real_abs.size else None,
           "random_abs_delta_mean": float(rand_abs.mean()) if rand_abs.size else None,
           "real_over_random": (float(real_abs.mean() / max(1e-12, rand_abs.mean()))
                                if real_abs.size and rand_abs.size else None),
           "success_cases": success, "failure_cases": failure,
           "cases": [{"structure_key_short": f"t{r['type']}_k{r['k']}",
                      "occurrence_mass": int(d.doc_freq[r["type"]]),
                      "prediction_delta": float(r["prediction_delta"])}
                     for r in success],
           "layer_totals": {str(k): float(v) for k, v in
                            fl["local_mass_share_by_size"].items()},
           "test_accessed": False}
    C.write_json(C.ANALYSIS / f"trace_{split}_{run_name}.json", out)
    C.log(f"trace {run_name}: first-layer diff {fl['decomposition_max_abs_diff']:.2e}, "
          f"real/random |Δ| {out['real_over_random']}")
    return out


def _parents(d: SD.Dictionary, t: int) -> list[int]:
    import scg_stageD as D
    key_to_type = {(int(a), int(b)): i for i, (a, b) in enumerate(
        zip(d.node_code.tolist(), d.edge_code.tolist()))}
    out = []
    for key in D.substructure_keys(d, t):
        pt = key_to_type.get(key)
        if pt is not None:
            out.append(pt)
    return sorted(set(out))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="D0")
    parser.add_argument("--types", type=int, default=12)
    args = parser.parse_args()
    run(args.run, args.split, n_types=args.types)


if __name__ == "__main__":
    main()

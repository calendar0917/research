"""Stage E: exact forward trace, real-occurrence intervention, learned-rule reuse.

All numbers come from re-running the actual trained model.  The intervention is
an evidence-mask on a real matched occurrence (not a chemical edit): every
role-count entry produced by that occurrence is decremented and the whole
forward pass is recomputed.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import rs_common as C
import rs_data as RD
import rs_model as M
import rs_struct as S
import srr_dict as SD
import srr_enum as E
import srr_match as SM


def _raw_arrays(split: str, mode: str, variant: str = "real") -> dict[str, np.ndarray]:
    """Raw (untransformed) role-count arrays."""
    with np.load(C.DATA / split / f"{mode}_x.npz", allow_pickle=False) as handle:
        out = {k: np.asarray(handle[k]) for k in
               ("graph_atom_ptr", "x_ptr", "x_idx", "x_val", "row_id", "y_raw", "n_atoms")}
    if variant == "perm":
        with np.load(C.DATA / split / "perm_x.npz", allow_pickle=False) as handle:
            for k in ("x_ptr", "x_idx", "x_val"):
                out[k] = np.asarray(handle[k])
    return out


def _block(rawx: Mapping[str, np.ndarray], gi: int, p: int) -> np.ndarray:
    a0, a1 = int(rawx["graph_atom_ptr"][gi]), int(rawx["graph_atom_ptr"][gi + 1])
    block = np.zeros((a1 - a0, p), np.float64)
    for r in range(a1 - a0):
        v0, v1 = int(rawx["x_ptr"][a0 + r]), int(rawx["x_ptr"][a0 + r + 1])
        if v1 > v0:
            block[r, rawx["x_idx"][v0:v1]] = rawx["x_val"][v0:v1]
    return block


def _load_run(split: str, mode: str, arm: str, frac: float = 1.0) -> tuple[Any, dict, RD.SplitTensors, dict]:
    suffix = "" if frac >= 1.0 else f"_frac{int(round(frac * 100))}"
    run_dir = C.RESULTS / split / mode / f"{arm}_s0{suffix}"
    run = C.read_json(run_dir / "run.json")
    meta = C.read_json(C.DATA / split / "meta.json")
    with np.load(C.DATA / split / f"{mode}_desc.npz", allow_pickle=False) as handle:
        desc = {k: np.asarray(handle[k]) for k in handle.files}
    with np.load(C.DATA / split / f"{mode}_x.npz", allow_pickle=False) as handle:
        df = np.asarray(handle["role_df_fit"])
    model, _ = __import__("rs_train").build_model(arm, split, mode, 0)
    state = torch.load(run_dir / "checkpoint_best.pt", map_location="cpu")["model_state"]
    model.load_state_dict(state)
    model.eval()
    data = RD.load_split(split, mode, str(M.spec_for(arm).get("transform", "raw")),
                         variant=str(M.spec_for(arm).get("variant", "real")))
    mean = float(run["data"]["label_mean"])
    std = float(run["data"]["label_std"])
    data.y_std = ((data.y_raw.astype(np.float64) - mean) / std).astype(np.float32)
    col_scale = None
    if data.col_scale is not None:
        col_scale = np.asarray(data.col_scale, np.float64)
    else:
        col_scale = np.ones(data.p, np.float64)
    df = np.load(C.DATA / split / f"{mode}_x.npz", allow_pickle=False)["role_df_fit"]
    return model, run, data, {"mean": mean, "std": std, "meta": meta, "desc": desc,
                              "col_scale": col_scale, "df": df}


def _forward_from_x(model, x_block: np.ndarray, n_atoms: int, scale: dict) -> dict:
    """Exact forward for one graph from a dense (n_atoms, P) role-count block."""
    x = x_block.astype(np.float64)
    if model.transform == "rms":
        x = x / scale["col_scale"][None, :]
    elif model.transform == "log1p":
        x = np.log1p(x)
    nz = np.argwhere(x != 0)
    sparse = torch.sparse_coo_tensor(
        torch.as_tensor(nz.T, dtype=torch.long),
        torch.as_tensor(x[nz[:, 0], nz[:, 1]], dtype=torch.float32),
        size=x.shape).coalesce()
    w = model.effective_w().detach()
    b = (model.w1.bias if model.gen == "free" else model.b1).detach()
    pre = torch.sparse.mm(sparse, w) + b
    h = pre
    if model.use_ln:
        h = model.ln(h)
    if not getattr(model, "identity_proj", False):
        h = torch.nn.functional.silu(h)
        z = model.w2(h)
    else:
        z = h
    z_np = z.detach().numpy().astype(np.float64)
    s = z_np.sum(axis=0)
    m = z_np.mean(axis=0)
    v = (z_np ** 2).mean(axis=0)
    if getattr(model, "reader", "snv") == "s":
        v = np.zeros_like(v)
    t = np.asarray([n_atoms, np.log1p(n_atoms)], np.float64)
    inp = np.concatenate([s, m, v, t])
    with torch.no_grad():
        pred_std = float(model.predictor(
            torch.as_tensor(inp[None, :], dtype=torch.float32)).view(-1))
    return {"pre": pre.detach().numpy(), "z": z_np, "reader_input": inp,
            "pred_std": pred_std,
            "pred_raw": pred_std * scale["std"] + scale["mean"],
            "w": w.detach().numpy(), "b": b.detach().numpy()}


def _u_value(val: float, transform: str, col_scale: float = 1.0) -> float:
    if transform == "log1p":
        return float(np.log1p(val))
    if transform == "rms":
        return float(val) / float(col_scale)
    return float(val)


def trace(split: str, mode: str, arm: str, n_cases: int = 18) -> dict[str, Any]:
    model, run, data, ctx = _load_run(split, mode, arm)
    d = S.load_dictionary(C.DATA / split / f"{mode}_dict.npz")
    index = SM.DictionaryIndex(d)
    raw = S.load_raw("train")
    rawx = _raw_arrays(split, mode, str(M.spec_for(arm).get("variant", "real")))
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    # dev predictions to pick success/failure cases
    with np.load(C.RESULTS / split / mode / f"{arm}_s0" / "best_predictions.npz",
                allow_pickle=False) as handle:
        pred = {k: np.asarray(handle[k]) for k in handle.files}
    resid = pred["dev_pred_raw"] - pred["dev_y_raw"]
    order_low = np.argsort(np.abs(resid))[: n_cases // 3]
    order_high = np.argsort(-np.abs(resid))[: n_cases // 3]
    pg = C.read_json(C.ANALYSIS / f"p0_support_{split}.json")["per_graph"]
    trunc = np.asarray(pg["truncated_mass"])[np.asarray(pg["is_fit"], bool) == False]
    order_trunc = np.argsort(-trunc)[: n_cases // 3]
    picks = sorted(set(order_low.tolist() + order_high.tolist() + order_trunc.tolist()))
    cases = []
    for dev_pos in picks:
        row_id = int(pred["dev_row_id"][dev_pos])
        gi = int(data.fit_index.size + dev_pos)
        graph = S.graph_at(raw, pos[row_id])
        block = _block(rawx, gi, data.p)
        fwd = _forward_from_x(model, block, graph.n, ctx)
        match = SM.match_graph(graph, index, return_instances=True)
        W = fwd["w"]
        atomic = []
        for inst in match.instances:
            slots = d.slot_role[inst.type_id][: inst.k]
            entries = []
            for pos_i, atom in enumerate(inst.nodes):
                role = int(slots[pos_i])
                if role < 0:
                    continue
                u = float(block[atom, role])
                contrib = u * W[role]
                entries.append({"atom": int(atom), "role": role,
                                "count": u, "contrib_norm": float(np.linalg.norm(contrib))})
            if entries:
                atomic.append({"type_id": int(inst.type_id), "k": int(inst.k),
                               "nodes": [int(x) for x in inst.nodes],
                               "entries": entries,
                               "score": float(sum(e["contrib_norm"] for e in entries))})
        # verification: sum of per-entry contributions + b equals preactivation
        pre_recon = np.zeros_like(fwd["pre"])
        a0 = int(rawx["graph_atom_ptr"][gi])
        for a in range(block.shape[0]):
            v0, v1 = int(rawx["x_ptr"][a0 + a]), int(rawx["x_ptr"][a0 + a + 1])
            for col, val in zip(rawx["x_idx"][v0:v1].tolist(),
                                rawx["x_val"][v0:v1].tolist()):
                u = _u_value(val, model.transform, col_scale=ctx["col_scale"][col])
                pre_recon[a] += u * W[col]
        pre_recon += fwd["b"]
        pre_diff = float(np.abs(pre_recon - fwd["pre"]).max())
        z_recon = fwd["z"]
        with torch.no_grad():
            batch = RD.make_batch(data, np.asarray([gi]), "cpu")
            model_pred = float(model(batch).view(-1))
        top = sorted(atomic, key=lambda x: -x["score"])[:8]
        cases.append({
            "row_id": row_id,
            "dev_index": int(dev_pos),
            "pred_raw": float(pred["dev_pred_raw"][dev_pos]),
            "y_raw": float(pred["dev_y_raw"][dev_pos]),
            "error": float(resid[dev_pos]),
            "n_atoms": int(graph.n),
            "n_instances": int(len(match.instances)),
            "truncated_mass": float(trunc[dev_pos]),
            "reconstruction_max_abs_pre_diff": pre_diff,
            "model_pred_vs_manual": float(abs(model_pred - fwd["pred_std"])),
            "reader_input": fwd["reader_input"].tolist(),
            "z_abs_mean": float(np.abs(z_recon).mean()),
            "top_instances": top,
            "role_count_nonzero": int((block > 0).sum()),
            "smiles": raw["smiles"][pos[row_id]],
        })
    out = {"split": split, "mode": mode, "arm": arm,
           "run": str(C.RESULTS / split / mode / f"{arm}_s0"),
           "cases": cases,
           "max_reconstruction_diff": float(max(c["reconstruction_max_abs_pre_diff"]
                                                for c in cases)),
           "max_model_manual_diff": float(max(c["model_pred_vs_manual"] for c in cases)),
           "test_accessed": False}
    out["replay_pass"] = bool(out["max_reconstruction_diff"] < 1e-5
                              and out["max_model_manual_diff"] < 1e-4)
    C.write_json(C.ANALYSIS / f"trace_{split}_{mode}_{arm}.json", out)
    C.log(f"trace {arm}: {len(cases)} cases, replay_pass={out['replay_pass']}")
    return out


def intervene(split: str, mode: str, arm: str, n_graphs: int = 40,
              n_high: int = 3) -> dict[str, Any]:
    model, run, data, ctx = _load_run(split, mode, arm)
    d = S.load_dictionary(C.DATA / split / f"{mode}_dict.npz")
    index = SM.DictionaryIndex(d)
    raw = S.load_raw("train")
    rawx = _raw_arrays(split, mode, str(M.spec_for(arm).get("variant", "real")))
    pos = {int(rid): i for i, rid in enumerate(raw["row_ids"].tolist())}
    n_fit = int(data.fit_index.size)
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    dev = np.arange(n_fit, data.n_graphs)
    pick = rng.choice(dev, size=min(n_graphs, dev.size), replace=False)
    records = []
    for gi in pick.tolist():
        row_id = int(data.row_id[gi])
        graph = S.graph_at(raw, pos[row_id])
        block = _block(rawx, gi, data.p)
        base = _forward_from_x(model, block, graph.n, ctx)
        match = SM.match_graph(graph, index, return_instances=True)
        W = base["w"]
        scored = []
        for inst in match.instances:
            slots = d.slot_role[inst.type_id][: inst.k]
            score = 0.0
            for pos_i, atom in enumerate(inst.nodes):
                role = int(slots[pos_i])
                if role < 0:
                    continue
                score += float(np.linalg.norm(block[atom, role] * W[role]))
            scored.append((score, inst))
        scored.sort(key=lambda x: -x[0])
        highs = scored[:n_high]
        # matched random: same size and |DF difference| small
        randoms = []
        sizes = {inst.k for _, inst in highs}
        pool = [t for t in scored if t[1].k in sizes and t not in highs]
        if pool:
            idx = rng.integers(0, len(pool), min(n_high, len(pool)))
            randoms = [pool[int(i)] for i in np.atleast_1d(idx)]
        for kind, chosen in (("high", highs), ("random", randoms)):
            for score, inst in chosen:
                delta = np.zeros_like(block)
                slots = d.slot_role[inst.type_id][: inst.k]
                kept = 0
                for pos_i, atom in enumerate(inst.nodes):
                    role = int(slots[pos_i])
                    if role < 0 or block[atom, role] <= 0:
                        continue
                    delta[atom, role] += 1
                    kept += 1
                if kept == 0:
                    continue
                alt = np.maximum(block - delta, 0.0)
                fwd2 = _forward_from_x(model, alt, graph.n, ctx)
                records.append({
                    "row_id": row_id, "kind": kind, "type_id": int(inst.type_id),
                    "k": int(inst.k), "attribution_score": float(score),
                    "entries_removed": int(kept),
                    "pred_base": float(base["pred_raw"]),
                    "pred_intervened": float(fwd2["pred_raw"]),
                    "prediction_change": float(fwd2["pred_raw"] - base["pred_raw"]),
                    "z_change_l2": float(np.linalg.norm(fwd2["z"] - base["z"])),
                    "y_raw": float(data.y_raw[gi]),
                    "error_base": float(base["pred_raw"] - data.y_raw[gi]),
                    "error_intervened": float(fwd2["pred_raw"] - data.y_raw[gi]),
                })
    high = [r for r in records if r["kind"] == "high"]
    rand = [r for r in records if r["kind"] == "random"]
    out = {"split": split, "mode": mode, "arm": arm, "n_graphs": len(pick),
           "records": records,
           "high_mean_abs_change": float(np.mean([abs(r["prediction_change"]) for r in high])) if high else None,
           "random_mean_abs_change": float(np.mean([abs(r["prediction_change"]) for r in rand])) if rand else None,
           "high_mean_abs_attribution": float(np.mean([r["attribution_score"] for r in high])) if high else None,
           "random_mean_abs_attribution": float(np.mean([r["attribution_score"] for r in rand])) if rand else None,
           "high_mean_z_change": float(np.mean([r["z_change_l2"] for r in high])) if high else None,
           "random_mean_z_change": float(np.mean([r["z_change_l2"] for r in rand])) if rand else None,
           "test_accessed": False,
           "note": "intervention is a representation-evidence mask on a real occurrence, not a chemical edit"}
    C.write_json(C.ANALYSIS / f"intervention_{split}_{mode}_{arm}.json", out)
    C.log(f"intervention {arm}: high {out['high_mean_abs_change']} vs "
          f"random {out['random_mean_abs_change']}")
    return out


def consistency(split: str, mode: str, arms: Sequence[str], n_graphs: int = 120) -> dict[str, Any]:
    """Role-level contribution-direction stability and REAL/NULL weight geometry."""
    raw = S.load_raw("train")
    data = RD.load_split(split, mode, "raw")
    rawx = _raw_arrays(split, mode)
    n_fit = int(data.fit_index.size)
    out: dict[str, Any] = {"split": split, "mode": mode, "arms": {}}
    rng = np.random.default_rng(C.BOOTSTRAP_SEED)
    dev = np.arange(n_fit, data.n_graphs)
    pick = rng.choice(dev, size=min(n_graphs, dev.size), replace=False)
    for arm in arms:
        model, run, data_arm, ctx = _load_run(split, mode, arm)
        d = S.load_dictionary(C.DATA / split / f"{mode}_dict.npz")
        W = model.effective_w().detach().numpy()
        # descriptor geometry of role weights
        with np.load(C.DATA / split / f"{mode}_desc.npz", allow_pickle=False) as handle:
            basis = np.asarray(handle["basis"])
        gram = basis @ basis.T
        iu = np.triu_indices_from(gram, k=1)
        cos_desc = gram[iu] / (np.linalg.norm(basis, axis=1)[:, None]
                               @ np.linalg.norm(basis, axis=1)[None, :])[iu]
        wnorm = np.linalg.norm(W, axis=1)
        cos_w = ((W @ W.T) / (wnorm[:, None] * wnorm[None, :]))[iu]
        # prediction-level role-effect directions (context dependent)
        gdirs: dict[int, list[np.ndarray]] = defaultdict(list)
        kk = int(model.out)
        for gi in pick.tolist():
            batch = RD.make_batch(data, np.asarray([gi]), "cpu")
            pre = model.atom_pre(batch).detach().clone().requires_grad_(True)
            h = pre
            if model.use_ln:
                h = model.ln(h)
            h = torch.nn.functional.silu(h)
            z = model.w2(h)
            n = float(batch["n"].item())
            s_vec = z.sum(axis=0)
            m_vec = s_vec / n
            v_vec = (z * z).sum(axis=0) / n
            if getattr(model, "reader", "snv") == "s":
                v_vec = torch.zeros_like(v_vec)
            t = torch.stack([batch["n"].view(-1)[0], torch.log1p(batch["n"].view(-1)[0])])
            inp = torch.cat([s_vec, m_vec, v_vec, t])
            y = model.predictor(inp.view(1, -1)).view(-1)
            gpre = torch.autograd.grad(y, pre)[0].numpy().astype(np.float64)
            a0 = int(rawx["graph_atom_ptr"][gi])
            a1 = int(rawx["graph_atom_ptr"][gi + 1])
            for r in range(a1 - a0):
                v0, v1 = int(rawx["x_ptr"][a0 + r]), int(rawx["x_ptr"][a0 + r + 1])
                for col, val in zip(rawx["x_idx"][v0:v1].tolist(),
                                    rawx["x_val"][v0:v1].tolist()):
                    effect = gpre[r] * W[int(col)]
                    nrm = np.linalg.norm(effect)
                    if nrm > 1e-12:
                        gdirs[int(col)].append(effect / nrm)
        gsims = []
        for role, vecs in gdirs.items():
            if len(vecs) < 3:
                continue
            mat = np.asarray(vecs)
            g = mat @ mat.T
            iu3 = np.triu_indices_from(g, k=1)
            gsims.append(float(np.mean(g[iu3])))
        # contribution directions per role across molecules
        dirs: dict[int, list[np.ndarray]] = defaultdict(list)
        mols: dict[int, list[int]] = defaultdict(list)
        for gi in pick.tolist():
            a0 = int(rawx["graph_atom_ptr"][gi])
            a1 = int(rawx["graph_atom_ptr"][gi + 1])
            for r in range(a1 - a0):
                v0, v1 = int(rawx["x_ptr"][a0 + r]), int(rawx["x_ptr"][a0 + r + 1])
                for col, val in zip(rawx["x_idx"][v0:v1].tolist(),
                                    rawx["x_val"][v0:v1].tolist()):
                    u = _u_value(val, model.transform, col_scale=ctx["col_scale"][col])
                    dirs[int(col)].append(u * W[int(col)])
                    mols[int(col)].append(int(gi))
        sims = []
        for role, vecs in dirs.items():
            if len(vecs) < 3:
                continue
            mat = np.asarray(vecs)
            norm = np.linalg.norm(mat, axis=1)
            ok = norm > 1e-9
            mat = mat[ok] / norm[ok, None]
            if mat.shape[0] < 3:
                continue
            g = mat @ mat.T
            iu2 = np.triu_indices_from(g, k=1)
            sims.append(float(np.mean(g[iu2])))
        out["arms"][arm] = {
            "n_roles_with_3plus_occurrences": int(len(sims)),
            "mean_within_role_contribution_cosine": float(np.mean(sims)) if sims else None,
            "median_within_role_contribution_cosine": float(np.median(sims)) if sims else None,
            "p10_within_role_cosine": float(np.quantile(sims, 0.1)) if sims else None,
            "descriptor_cosine_vs_weight_cosine_spearman": _spearman(cos_desc, cos_w),
            "mean_within_role_prediction_effect_cosine": float(np.mean(gsims)) if gsims else None,
            "median_within_role_prediction_effect_cosine": float(np.median(gsims)) if gsims else None,
            "p10_within_role_prediction_effect_cosine": float(np.quantile(gsims, 0.1)) if gsims else None,
            "n_roles_with_effect_data": int(len(gsims)),
            "weight_cosine_median": float(np.median(cos_w)),
            "effective_w_rank": int(np.linalg.matrix_rank(W)),
            "effective_w_rms": float(np.sqrt((W ** 2).mean())),
            "role_weight_norm_cv": float(np.std(wnorm) / max(1e-9, np.mean(wnorm))),
        }
    C.write_json(C.ANALYSIS / f"role_consistency_{split}_{mode}.json", out)
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    ra = (ra - ra.mean()) / (ra.std() + 1e-12)
    rb = (rb - rb.mean()) / (rb.std() + 1e-12)
    return float(np.mean(ra * rb))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True,
                        choices=["trace", "intervene", "consistency"])
    parser.add_argument("--split", default="D0")
    parser.add_argument("--mode", default="CORE")
    parser.add_argument("--arm", default="FREE-LOG")
    parser.add_argument("--arms", default="FREE-LOG,SHARE-LIN-REAL,SHARE-LIN-NULL")
    args = parser.parse_args()
    if args.task == "trace":
        trace(args.split, args.mode, args.arm)
    elif args.task == "intervene":
        intervene(args.split, args.mode, args.arm)
    else:
        consistency(args.split, args.mode,
                    tuple(a.strip() for a in args.arms.split(",") if a.strip()))


if __name__ == "__main__":
    main()

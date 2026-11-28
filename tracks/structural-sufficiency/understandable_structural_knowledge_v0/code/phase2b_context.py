"""Phase 2B — is a real attachment environment worth keeping?

For a fixed set of COARSE families we enumerate real *attachment events*
``e = (s, r, q)``: the structure identity ``s``, the role ``r`` of the connecting atom
inside the structure (canonical key with that atom marked), and the external
environment ``q`` (the external bond type plus the external atom's coarse attributes).

Two feature matrices share one column dictionary:

* ``R_g`` — the real count of the event in the molecule, scaled by ``1/sqrt(N_g)``;
* ``Q_g`` — the *attribution-free* matched marginal: the same number of sockets per
  structure role, but the external ``q`` values reallocated according to the molecule's
  own marginal distribution inside that layer.  ``Q`` is an expectation, never a real
  substructure.

A correction probe (frozen offset = the additive model's own prediction) then asks
whether the real attachment binding predicts the residual better than the matched
marginal.  This is a *probe*, not a new architecture; no attention, no context encoder.

Outputs
-------
``data/context_events_{dataset}.npz``   event counts per molecule + R/Q/common blocks
``analysis/context_{dataset}.json``     coverage, non-degeneracy, probe results, gate
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from typing import Any

import numpy as np
import scipy.sparse as sp

import phase1a_functions as A
import usk_common as K

sys.path.insert(0, str(K.MSDS / "code"))
import msds_enum as E  # noqa: E402

COARSE_ATOM = K.COARSE_ATOM_COLUMNS
COARSE_BOND = K.COARSE_BOND_COLUMNS
MIN_EVENT_MOL_SUPPORT = 20
MAX_EVENTS_PER_FAMILY = 64
MAX_TOTAL_EVENTS = 768
RIDGE = 0.01


# ---------------------------------------------------------------------------
# role canonicalisation
# ---------------------------------------------------------------------------


def key_string(key: tuple) -> str:
    """The registry text form: ``N[...]E[...]`` for HIV, plain ``repr`` for Lipo."""
    return _KEY_MODE[0](key)


_KEY_MODE: list = [None]


def role_key(nodes: list[int], atom_feat: np.ndarray,
             bond_attr: dict[tuple[int, int], tuple], mark: int) -> tuple:
    """Canonical key of the attributed subgraph with the attachment atom marked."""
    k = len(nodes)
    local = {v: i for i, v in enumerate(nodes)}
    attrs = [tuple(int(atom_feat[v][c]) for c in COARSE_ATOM) for v in nodes]
    pos = local[mark]
    attrs[pos] = attrs[pos] + (1,)
    edges = []
    for (a, b), battr in bond_attr.items():
        i, j = local[a], local[b]
        edges.append((min(i, j), max(i, j),
                      tuple(int(battr[c]) for c in COARSE_BOND)))
    neighbours: list[list[tuple[int, tuple]]] = [[] for _ in range(k)]
    for i, j, bt in edges:
        neighbours[i].append((j, bt))
        neighbours[j].append((i, bt))
    colors = E._refine(attrs, neighbours)
    cells: list[list[int]] = [[] for _ in range(max(colors) + 1)]
    for i, c in enumerate(colors):
        cells[c].append(i)
    cells = [c for c in cells if c]
    best = None
    import itertools

    for combo in itertools.product(*[list(itertools.permutations(c)) for c in cells]):
        order = [v for group in combo for v in group]
        p = {v: q for q, v in enumerate(order)}
        cand = (tuple(attrs[v] for v in order),
                tuple(sorted((min(p[i], p[j]), max(p[i], p[j]), bt) for i, j, bt in edges)))
        if best is None or cand < best:
            best = cand
    return best


# ---------------------------------------------------------------------------
# event enumeration
# ---------------------------------------------------------------------------


def enumerate_events(dataset: str, family_cols: list[int]) -> dict[str, Any]:
    """Real attachment events for the selected COARSE families."""
    X, meta = A.structure_design(dataset)
    keys = meta["keys"]
    ev_dataset = dataset
    family_idx = {K.FAMILIES.index(meta["family"][c]) for c in family_cols}
    key_to_col = {keys[c]: c for c in family_cols}
    if dataset == "hiv":
        import msds_data as D

        mols = D.load_molecules()
        rows = K.HIV().rows["train"]
    else:
        lipo = K.Lipo()
        mols = _lipo_mols(lipo)
        rows = lipo.rows["train"]
    n = int(mols.n_atoms.size)
    ev_per_mol: dict[int, Counter] = {}
    role_of: dict[tuple, tuple] = {}
    a_of: dict[tuple, tuple] = {}
    q_of: dict[tuple, tuple] = {}
    n_instances = 0
    for g in rows.tolist():
        lo, hi = int(mols.bond_offsets[g]), int(mols.bond_offsets[g + 1])
        bu, bv = mols.bond_u[lo:hi], mols.bond_v[lo:hi]
        n_atoms = int(mols.n_atoms[g])
        adj: dict[int, dict[int, tuple]] = defaultdict(dict)
        for a, b, f in zip(bu.tolist(), bv.tolist(), mols.bond_feat[lo:hi]):
            fa = tuple(int(x) for x in f)
            adj[a][b] = fa
            adj[b][a] = fa
        inst = E.instances_for_molecule(n_atoms, bu, bv)
        atom_feat = mols.atom_feat[int(mols.atom_offsets[g]):int(mols.atom_offsets[g + 1])]
        cnt: Counter = Counter()
        for fam, nodes in inst:
            if fam not in family_idx:
                continue
            nodes = tuple(sorted(nodes))
            node_set = set(nodes)
            local_bonds = {(min(x, y), max(x, y)): adj[x][y]
                           for x in nodes for y in adj[x] if y in node_set}
            ck = E.canonical_key(nodes, atom_feat, local_bonds, COARSE_ATOM, COARSE_BOND)
            ks = key_string(ck)
            col = key_to_col.get(ks)
            if col is None:
                continue
            n_instances += 1
            for u in nodes:
                for v, battr in adj[u].items():
                    if v in node_set:
                        continue
                    r = role_key(list(nodes), atom_feat, local_bonds, u)
                    q = (tuple(int(battr[c]) for c in COARSE_BOND),
                         tuple(int(atom_feat[v][c]) for c in COARSE_ATOM))
                    a = tuple(int(atom_feat[u][c]) for c in COARSE_ATOM)
                    rs = key_string(r)
                    qs = repr(q)
                    ev = (col, rs)
                    cnt[(col, rs, qs)] += 1
                    role_of.setdefault(ev, r)
                    a_of.setdefault(ev, a)
                    q_of.setdefault((rs, qs), q)
        if cnt:
            ev_per_mol[g] = cnt
    return {"events": ev_per_mol, "role_of": role_of, "a_of": a_of, "q_of": q_of,
            "n_instances": n_instances, "n_molecules": int(rows.size), "X": X, "meta": meta,
            "rows": rows}


def _lipo_mols(lipo: K.Lipo):
    class _M:
        pass

    m = _M()
    m.n_atoms = lipo.n_atoms
    m.atom_feat = lipo.atom_feat
    m.atom_offsets = lipo.atom_offsets
    m.bond_u = lipo.bond_u
    m.bond_v = lipo.bond_v
    m.bond_feat = lipo.bond_attr
    m.bond_offsets = lipo.bond_offsets
    return m


# ---------------------------------------------------------------------------
# vocabularies and matrices
# ---------------------------------------------------------------------------


def build_matrices(ev: dict[str, Any], fit_rows: np.ndarray) -> dict[str, Any]:
    events = ev["events"]
    role_of, a_of, q_of = ev["role_of"], ev["a_of"], ev["q_of"]
    fit_set = set(int(x) for x in fit_rows.tolist())
    doc = Counter()
    for g, cnt in events.items():
        if g not in fit_set:
            continue
        for key in cnt:
            doc[key] += 1
    ordered = sorted([k for k in doc if doc[k] >= MIN_EVENT_MOL_SUPPORT],
                     key=lambda k: (-doc[k], k[0], k[1], k[2]))
    per_family: dict[int, int] = defaultdict(int)
    vocab = []
    for k in ordered:
        if per_family[k[0]] >= MAX_EVENTS_PER_FAMILY:
            continue
        if len(vocab) >= MAX_TOTAL_EVENTS:
            break
        per_family[k[0]] += 1
        vocab.append(k)
    col_of = {k: i for i, k in enumerate(vocab)}
    # q vocabulary for the common marginal block and the role socket block
    q_doc = Counter()
    for k in vocab:
        q_doc[k[2]] += doc[k]
    q_vocab = [q for q, _ in sorted(q_doc.items(), key=lambda kv: (-kv[1], kv[0]))[:32]]
    q_col = {q: i for i, q in enumerate(q_vocab)}
    roles = sorted({(k[0], k[1]) for k in vocab}, key=lambda x: (x[0], x[1]))
    role_col = {r: i for i, r in enumerate(roles)}
    layers = sorted({a_of[(k[0], k[1])] for k in vocab}, key=repr)
    layer_col = {a: i for i, a in enumerate(layers)}

    n = ev["X"].shape[0]
    n_atoms = (K.HIV().n_atoms if ev["dataset"] == "hiv" else K.Lipo().n_atoms)
    isqrt = 1.0 / np.sqrt(np.maximum(n_atoms.astype(np.float64), 1))
    r_rows, r_cols, r_vals = [], [], []
    q_rows, q_cols, q_vals = [], [], []
    role_rows, role_cols, role_vals = [], [], []
    lay_rows, lay_cols, lay_vals = [], [], []
    uncovered = np.zeros(n, dtype=np.float64)
    for g, cnt in events.items():
        sockets = Counter()            # (col, role) -> n sockets per layer
        layer_q = Counter()            # (layer, q) -> count
        layer_tot = Counter()          # layer -> total
        for (col, rkey, qkey), c in cnt.items():
            sockets[(col, rkey, a_of[(col, rkey)])] += c
            layer_q[(a_of[(col, rkey)], qkey)] += c
            layer_tot[a_of[(col, rkey)]] += c
            j = col_of.get((col, rkey, qkey))
            if j is None:
                uncovered[g] += c
                continue
            r_rows.append(g)
            r_cols.append(j)
            r_vals.append(c)
        for (col, rkey, a), c in sockets.items():
            rc = role_col.get((col, rkey))
            if rc is not None:
                role_rows.append(g)
                role_cols.append(rc)
                role_vals.append(c)
        for (a, qkey), c in layer_q.items():
            lc = layer_col.get(a)
            qc = q_col.get(qkey)
            if lc is not None and qc is not None:
                lay_rows.append(g)
                lay_cols.append(lc * len(q_vocab) + qc)
                lay_vals.append(c)
        # matched marginal Q: sockets * within-layer q distribution
        for (col, rkey, a), nsock in sockets.items():
            tot = layer_tot[a]
            if tot <= 0:
                continue
            for qkey in q_vocab:
                c = layer_q.get((a, qkey), 0)
                if c == 0:
                    continue
                j = col_of.get((col, rkey, qkey))
                if j is None:
                    continue
                q_rows.append(g)
                q_cols.append(j)
                q_vals.append(nsock * c / tot)
    R = sp.csr_matrix((np.asarray(r_vals, dtype=np.float64),
                       (np.asarray(r_rows), np.asarray(r_cols))), shape=(n, len(vocab)))
    Q = sp.csr_matrix((np.asarray(q_vals, dtype=np.float64),
                       (np.asarray(q_rows), np.asarray(q_cols))), shape=(n, len(vocab)))
    ROLE = sp.csr_matrix((np.asarray(role_vals, dtype=np.float64),
                          (np.asarray(role_rows), np.asarray(role_cols))),
                         shape=(n, len(roles)))
    LAY = sp.csr_matrix((np.asarray(lay_vals, dtype=np.float64),
                         (np.asarray(lay_rows), np.asarray(lay_cols))),
                        shape=(n, len(layers) * len(q_vocab)))
    R = sp.diags(isqrt) @ R
    Q = sp.diags(isqrt) @ Q
    ROLE = sp.diags(isqrt) @ ROLE
    LAY = sp.diags(isqrt) @ LAY
    return {"R": R, "Q": Q, "ROLE": ROLE, "LAY": LAY, "vocab": vocab, "col_of": col_of,
            "roles": roles, "role_col": role_col, "layers": layers,
            "q_vocab": q_vocab, "uncovered": uncovered * isqrt, "doc": doc,
            "n_events_total": int(sum(sum(c.values()) for c in events.values())),
            "n_vocab": len(vocab), "per_family": dict(per_family)}


# ---------------------------------------------------------------------------
# probe
# ---------------------------------------------------------------------------


def _standardise(blocks: list[sp.csr_matrix], fit: np.ndarray) -> tuple[sp.csr_matrix, dict]:
    M = sp.hstack(blocks, format="csr")
    sub = M[fit]
    mu = np.asarray(sub.mean(axis=0)).ravel()
    sd = np.asarray(sub.multiply(sub).mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(sd - mu ** 2, 0.0))
    sd[sd < 1e-9] = 1.0
    inv = np.zeros_like(sd)
    ok = sd > 1e-9
    inv[ok] = 1.0 / sd[ok]
    Z = (M - sp.csr_matrix(np.tile(mu, (M.shape[0], 1)))) @ sp.diags(inv)
    return sp.csr_matrix(Z), {"mean": mu, "std": sd}


def fit_ridge_logistic(base: np.ndarray, Z: sp.csr_matrix, y: np.ndarray,
                       rows: np.ndarray, l2: float = RIDGE, iters: int = 400) -> np.ndarray:
    import torch

    torch.manual_seed(K.SEED)
    Zt = torch.from_numpy(np.ascontiguousarray(Z[rows].toarray(), dtype=np.float32))
    b = torch.from_numpy(np.asarray(base[rows], dtype=np.float32))
    yy = torch.from_numpy(np.asarray(y[rows], dtype=np.float32))
    w = torch.zeros(Zt.shape[1], requires_grad=True)
    c = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, c], max_iter=200, history_size=20,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = b + c + Zt @ w
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, yy) \
            + l2 * (w * w).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return np.concatenate([w.detach().numpy(), c.detach().numpy()])


def fit_ridge_mse(base: np.ndarray, Z: sp.csr_matrix, y: np.ndarray,
                  rows: np.ndarray, l2: float = RIDGE) -> np.ndarray:
    """Residual ridge in the model's own (raw) units: ``pred = base + Z w``."""
    Zr = Z[rows].toarray().astype(np.float64)
    Zr = np.hstack([Zr, np.ones((Zr.shape[0], 1))])
    pen = l2 * Zr.shape[0] * np.eye(Zr.shape[1])
    pen[-1, -1] = 0.0                     # intercept is not penalised
    A_ = Zr.T @ Zr + pen
    b = Zr.T @ (y[rows] - base[rows])
    return np.linalg.solve(A_, b)


def apply_ridge(Z: sp.csr_matrix, w: np.ndarray, base: np.ndarray) -> np.ndarray:
    return base + Z @ w[:-1] + w[-1]


def probe(dataset: str, mats: dict[str, Any], R_or_Q: str) -> dict[str, Any]:
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    check = np.asarray(internal[f"{dataset}_check"])
    if dataset == "hiv":
        base = dict(np.load(K.DATA / "oof_predictions_hiv.npz"))["bagged"]
        y = K.HIV().y.astype(np.float64)
        base_check = _fitvocab_prediction("H-FITVOCAB", K.HIV().n)
    else:
        base = dict(np.load(K.DATA / "oof_predictions_lipo.npz"))["bagged"]
        y = K.Lipo().y.astype(np.float64)
        base_check = _fitvocab_prediction("L-FITVOCAB", K.Lipo().n)
    blocks = [mats["ROLE"], mats["LAY"], mats[R_or_Q]]
    Z, scaler = _standardise(blocks, fit)
    import math

    if dataset == "hiv":
        w = fit_ridge_logistic(base, Z, y, fit)
        out = {}
        for name, rows, b in (("fit", fit, base), ("check", check, base_check)):
            z = apply_ridge(Z, w, b)
            out[name] = {"bce_base": K.bce_logits(b[rows], y[rows]),
                         "bce_corrected": K.bce_logits(z[rows], y[rows]),
                         "auc_base": K.roc_auc(y[rows], b[rows]),
                         "auc_corrected": K.roc_auc(y[rows], z[rows])}
            out[name]["bce_rel_change"] = (out[name]["bce_corrected"]
                                           / out[name]["bce_base"] - 1.0)
    else:
        w = fit_ridge_mse(base, Z, y, fit)
        out = {}
        for name, rows, b in (("fit", fit, base), ("check", check, base_check)):
            z = apply_ridge(Z, w, b)
            out[name] = {"rmse_base": K.reg_metrics(y[rows], b[rows])["rmse"],
                         "rmse_corrected": K.reg_metrics(y[rows], z[rows])["rmse"]}
            out[name]["rmse_rel_change"] = (out[name]["rmse_corrected"]
                                            / out[name]["rmse_base"] - 1.0)
    return {"weights": w, "scaler": scaler, "report": out,
            "n_features": int(Z.shape[1]), "block_sizes": [b.shape[1] for b in blocks]}


def _fitvocab_prediction(arm: str, n_total: int) -> np.ndarray:
    z = dict(np.load(K.RUNS / "diag" / f"{arm}_predictions.npz", allow_pickle=True))
    out = np.full(n_total, np.nan)
    for s, key in (("train", "rows_train"), ("valid", "rows_valid"), ("test", "rows_test")):
        rows = np.asarray(z[key], dtype=np.int64)
        out[rows] = np.asarray(z[f"pred_{s}"])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=("hiv", "lipo"), required=True)
    args = ap.parse_args()
    dataset = args.dataset
    failures = K.read_json(K.ANALYSIS / f"pair_failures_{dataset}.json")
    fams = [f["coarse_column"] for f in failures["families"]]
    internal = dict(np.load(K.DATA / "internal_splits.npz"))
    fit = np.asarray(internal[f"{dataset}_fit"])
    check = np.asarray(internal[f"{dataset}_check"])
    _KEY_MODE[0] = E.key_to_string if dataset == "hiv" else repr
    ev = enumerate_events(dataset, fams)
    ev["dataset"] = dataset
    mats = build_matrices(ev, fit)
    n = (K.HIV().n if dataset == "hiv" else K.Lipo().n)
    mats.update({k: v for k, v in ev.items() if k in ("role_of", "a_of", "q_of")})
    R, Q = mats["R"].tocsr(), mats["Q"].tocsr()
    diff = (R - Q)
    active = np.asarray((R > 0).sum(axis=1)).ravel() > 0
    payload = {
        "round_id": K.ROUND_ID, "dataset": dataset,
        "families": [{"coarse_column": f, "why": next(x["why"] for x in failures["families"]
                                                      if x["coarse_column"] == f)}
                     for f in fams],
        "vocabulary": {"n_events": mats["n_vocab"], "per_family": mats["per_family"],
                       "min_mol_support": MIN_EVENT_MOL_SUPPORT,
                       "max_per_family": MAX_EVENTS_PER_FAMILY, "max_total": MAX_TOTAL_EVENTS,
                       "n_role_columns": len(mats["roles"]),
                       "n_layer_q_columns": mats["LAY"].shape[1],
                       "n_q_values": len(mats["q_vocab"])},
        "coverage": {"n_event_instances_scanned": int(ev["n_instances"]),
                     "n_events_total": int(mats["n_events_total"]),
                     "n_molecules_with_events": int(active.sum()),
                     "mean_r_nonzero_per_molecule": float(np.asarray((R > 0).sum(axis=1)).mean()),
                     "uncovered_event_mass_mean": float(mats["uncovered"].mean()),
                     "uncovered_event_mass_frac": float(mats["uncovered"].sum()
                                                        / max(mats["R"].sum()
                                                              + mats["uncovered"].sum(), 1e-9))},
        "nondegeneracy": {"frac_molecules_R_ne_Q": float((diff.getnnz(axis=1) > 0).mean()),
                          "mean_abs_R_minus_Q": float(np.abs(diff).mean()),
                          "corr_R_Q": float(np.corrcoef(np.asarray(R.sum(axis=1)).ravel(),
                                                        np.asarray(Q.sum(axis=1)).ravel())[0, 1])},
    }
    if payload["nondegeneracy"]["frac_molecules_R_ne_Q"] < 0.02:
        payload["status"] = "CONTEXT_CONTROL_DEGENERATE"
        payload["gate"] = {"triggered": False, "reason": "R and Q are numerically identical"}
    else:
        res_R = probe(dataset, mats, "R")
        res_Q = probe(dataset, mats, "Q")
        payload["probe"] = {"R": {"report": res_R["report"], "n_features": res_R["n_features"],
                                 "block_sizes": res_R["block_sizes"]},
                            "Q": {"report": res_Q["report"], "n_features": res_Q["n_features"],
                                 "block_sizes": res_Q["block_sizes"]}}
        out = {}
        for split in ("fit", "check"):
            key = "bce_rel_change" if dataset == "hiv" else "rmse_rel_change"
            rr = res_R["report"][split][key]
            rq = res_Q["report"][split][key]
            out[split] = {"rel_change_R": rr, "rel_change_Q": rq,
                          "R_better_than_Q": bool(rr < rq)}
        payload["contrast"] = out
        trig_signal = out["check"]["rel_change_R"] < out["check"]["rel_change_Q"]
        not_worse = out["check"]["rel_change_R"] <= 0.02
        better_2pct = (out["check"]["rel_change_Q"] - out["check"]["rel_change_R"]) >= 0.02
        payload["gate"] = {"triggered": bool(trig_signal and not_worse and better_2pct),
                           "R_better_than_Q_on_D_check": bool(trig_signal),
                           "improvement_vs_Q": float(out["check"]["rel_change_Q"]
                                                     - out["check"]["rel_change_R"]),
                           "overall_not_worse_than_2pct": bool(not_worse),
                           "requires_2pct_gain": bool(better_2pct)}
    np.savez_compressed(K.DATA / f"context_{dataset}.npz",
                        R_indptr=R.indptr, R_indices=R.indices, R_data=R.data,
                        Q_indptr=Q.indptr, Q_indices=Q.indices, Q_data=Q.data,
                        ROLE_indptr=mats["ROLE"].indptr, ROLE_indices=mats["ROLE"].indices,
                        ROLE_data=mats["ROLE"].data,
                        LAY_indptr=mats["LAY"].indptr, LAY_indices=mats["LAY"].indices,
                        LAY_data=mats["LAY"].data,
                        uncovered=mats["uncovered"])
    K.write_json(K.ANALYSIS / f"context_{dataset}.json", payload)
    print(f"[2B] {dataset} events={mats['n_vocab']} R!=Q frac="
          f"{payload['nondegeneracy']['frac_molecules_R_ne_Q']:.3f} gate={payload['gate']}",
          flush=True)


if __name__ == "__main__":
    main()

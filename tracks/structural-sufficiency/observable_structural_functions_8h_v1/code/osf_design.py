"""Design-matrix cache and the frozen-model evaluation helpers.

``FixedPart`` holds everything that does not depend on the W scope candidate
(V/E designs, the W field blocks and the P/T mass flow), so the nine scope
candidates of the source selection only recompute the W basis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import osf_basis as B
import osf_common as C
import osf_records as R


@dataclass
class FixedPart:
    gid: int
    n: int
    m: int
    M_fixed: np.ndarray            # (448,) V + E contribution only
    w_fields: np.ndarray           # (n_w, 33)
    group: np.ndarray              # (n_w,)
    A_base: np.ndarray             # (n_w, 4) base weight * context (zero outside the group)
    A_pt: np.ndarray               # (n_w, 4) P/T mass flow (both groups)
    pt_pairs: dict[str, dict[str, np.ndarray]]
    pt_rewire: dict[str, dict[str, np.ndarray]]
    pt_ctx: dict[str, np.ndarray]
    pt_idx: dict[str, dict[str, np.ndarray]]
    pt_keys: dict[str, list[tuple]]
    present: tuple[str, ...]


def fixed_part(g, bundle: R.RecordBundle, stats: B.ContextStats, atom_dims, bond_dims,
               *, seed: int = 0) -> FixedPart:
    ctx_raw = R.context_raw(g, bundle)
    M = np.zeros(C.N_COEF)
    phi_v = B.v_phi(bundle.fields["V"], atom_dims, seed=seed)
    phi_e = B.e_phi(bundle.fields["E"], atom_dims, bond_dims, seed=seed)
    for name, phi in (("V", phi_v), ("E", phi_e)):
        base = bundle.base[name]
        c = B.context_weights(ctx_raw[name], stats, seed)
        a = base[:, None] * c
        if a.shape[0]:
            blk = phi.T @ a
            for j in range(C.CHANNELS):
                M[B._block_pos(name, j)] = blk[:, j]
    n_w = len(bundle.wedges)
    A_base = np.zeros((n_w, C.CHANNELS))
    A_pt = np.zeros((n_w, C.CHANNELS))
    pt_ctx: dict[str, np.ndarray] = {}
    pt_idx: dict[str, dict[str, np.ndarray]] = {}
    for group, name in ((0, "W0"), (1, "W1")):
        mask = bundle.wedge_group == group
        if not np.any(mask):
            continue
        c = B.context_weights(ctx_raw[name], stats, seed)
        A_base[mask] = bundle.base[name][mask, None] * c[mask]
    for template in ("P5", "T5"):
        pairs = bundle.pt_pairs[template]
        inst = bundle.pt[template]
        c = B.context_weights(ctx_raw[template], stats, seed)
        n_legal = np.asarray([x.calls.shape[0] for x in inst], dtype=np.int64)
        idx = np.repeat(np.arange(len(inst)), n_legal) if n_legal.size else np.zeros(0, np.int64)
        idx_r = np.repeat(np.arange(len(inst)), 2 * n_legal) if n_legal.size else np.zeros(0, np.int64)
        pt_ctx[template] = c
        pt_idx[template] = {"normal": idx, "rewire": idx_r}
        if pairs["a"].size:
            w = pairs["w"][:, None] * c[idx]
            np.add.at(A_pt, pairs["a"], 0.5 * w)
            np.add.at(A_pt, pairs["b"], 0.5 * w)
    return FixedPart(
        gid=bundle.gid, n=g.n, m=g.m, M_fixed=M,
        w_fields=bundle.fields["W0"],
        group=bundle.wedge_group,
        A_base=A_base, A_pt=A_pt,
        pt_pairs=bundle.pt_pairs, pt_rewire=bundle.pt_rewire,
        pt_ctx=pt_ctx, pt_idx=pt_idx, pt_keys=bundle.pt_keys,
        present=bundle.present,
    )


def design_rows(parts: Sequence[FixedPart], scope: B.Scope, atom_dims, bond_dims,
                *, seed: int = 0) -> np.ndarray:
    """(n_graphs, 448) aggregation rows for one W scope candidate."""
    out = np.zeros((len(parts), C.N_COEF))
    for row, part in enumerate(parts):
        M = part.M_fixed.copy()
        n_w = part.w_fields.shape[0]
        if n_w:
            phi_w = np.zeros((n_w, C.K_LOCAL["W0"]))
            for group, bank, scope_name in ((0, "W0", scope.w0), (1, "W1", scope.w1)):
                mask = part.group == group
                if np.any(mask):
                    phi_w[mask] = B.w_phi(part.w_fields[mask], bank, scope_name,
                                          atom_dims, bond_dims, seed=seed)
            A = part.A_base + part.A_pt
            for group, name in ((0, "W0"), (1, "W1")):
                mask = part.group == group
                if not np.any(mask):
                    continue
                blk = phi_w[mask].T @ A[mask]
                for j in range(C.CHANNELS):
                    M[B._block_pos(name, j)] += blk[:, j]
        out[row] = M
    return out


# ---------------------------------------------------------------------------
# evaluation of the frozen model on a handful of graphs
# ---------------------------------------------------------------------------


@dataclass
class EvalGraph:
    gid: int
    pieces: B.GraphPieces
    bundle: R.RecordBundle


def build_eval(g, bundle: R.RecordBundle, scope: B.Scope, stats: B.ContextStats,
               atom_dims, bond_dims) -> EvalGraph:
    return EvalGraph(gid=bundle.gid,
                     pieces=B.build_pieces(g, bundle, scope, stats, atom_dims, bond_dims),
                     bundle=bundle)


def _pair_ops(pieces: B.GraphPieces, d_call, n_call, template: str, rewire: bool):
    pairs = B.pt_pairs_of(pieces, rewire)[template]
    if pairs["a"].size == 0:
        return None
    dw, uv = B.op_values(d_call[pairs["a"]], n_call[pairs["a"]],
                         d_call[pairs["b"]], n_call[pairs["b"]])
    idx = pieces.pt_idx[template]["rewire" if rewire else "normal"]
    w = pairs["w"][:, None] * pieces.pt_ctx[template][idx]
    n_op = np.stack([(w * dw[k] * uv[k]).sum(axis=1) for k in range(C.N_OP)], axis=1)
    d_op = np.stack([(w * dw[k]).sum(axis=1) for k in range(C.N_OP)], axis=1)
    return n_op, d_op, idx


def vertices(ev: EvalGraph, coef_n: np.ndarray, coef_d: np.ndarray,
             pi0: np.ndarray, *, family: tuple[str, tuple] | None = None,
             rewire: bool = False, global3: bool = False,
             override: Mapping[int, tuple[np.ndarray, np.ndarray]] | None = None
             ) -> tuple[np.ndarray, np.ndarray]:
    """(N, D) for the four adaptation options of one graph.

    Option 0 is the source generic record (the target H keeps the source
    ``pi0``); options 1..3 are the max / min / product records at the target H
    only.  With ``global3`` every instance of the family's *template* is
    replaced, independent of the attribute key.
    """
    pieces = ev.pieces
    N_lin, D_lin = B.linear_terms(pieces, coef_n, coef_d)
    base_n, base_d = float(N_lin.sum()), float(D_lin.sum())
    d_call, n_call = B.call_values(pieces, coef_n, coef_d)
    if override:
        for call, (dv, nv) in override.items():
            d_call[call] = dv
            n_call[call] = nv
    tgt_n = np.zeros(C.N_OP)
    tgt_d = np.zeros(C.N_OP)
    rest_n = rest_d = 0.0
    any_target = False
    for template in ("P5", "T5"):
        out = _pair_ops(pieces, d_call, n_call, template, rewire)
        if out is None:
            continue
        n_op, d_op, idx = out
        if family is None:
            mask = np.zeros(n_op.shape[0], dtype=bool)
        elif global3 and template == family[0]:
            mask = np.ones(n_op.shape[0], dtype=bool)
        elif template == family[0]:
            flags = np.asarray([k == family[1] for k in pieces.pt_keys[template]], dtype=bool)
            mask = flags[idx] if flags.size else np.zeros(n_op.shape[0], dtype=bool)
        else:
            mask = np.zeros(n_op.shape[0], dtype=bool)
        if np.any(mask):
            any_target = True
            tgt_n += n_op[mask].sum(axis=0)
            tgt_d += d_op[mask].sum(axis=0)
        if np.any(~mask):
            rest = ~mask
            rest_n += sum(pi0[k] * float(n_op[rest, k].sum()) for k in range(C.N_OP))
            rest_d += sum(pi0[k] * float(d_op[rest, k].sum()) for k in range(C.N_OP))
    Ns = np.empty(C.N_OP)
    Ds = np.empty(C.N_OP)
    Ns[0] = base_n + rest_n + sum(pi0[k] * tgt_n[k] for k in range(C.N_OP))
    Ds[0] = base_d + rest_d + sum(pi0[k] * tgt_d[k] for k in range(C.N_OP))
    for k in range(1, C.N_OP):
        Ns[k] = base_n + rest_n + tgt_n[k]
        Ds[k] = base_d + rest_d + tgt_d[k]
    return Ns, Ds


def predict_rows(ev: EvalGraph, coef_n: np.ndarray, coef_d: np.ndarray) -> float:
    return B.forward_linear(ev.pieces, coef_n, coef_d)


def mix_predict(N: np.ndarray, D: np.ndarray, lam: np.ndarray) -> np.ndarray:
    return (N @ lam) / (D @ lam)


def vertices_with_override(ev: EvalGraph, coef_n: np.ndarray, coef_d: np.ndarray,
                           pi0: np.ndarray, family: tuple[str, tuple],
                           d_over: np.ndarray, n_over: np.ndarray,
                           call_group: Mapping[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """FRESH evaluation: H-internal old calls replaced by the refit table."""
    override = {int(call): (np.asarray(d_over[g]), np.asarray(n_over[g]))
                for call, g in call_group.items()}
    return vertices(ev, coef_n, coef_d, pi0, family=family, override=override)

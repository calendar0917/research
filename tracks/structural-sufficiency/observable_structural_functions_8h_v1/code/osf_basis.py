"""Fixed local split basis, topological context and the graph design row.

The model has exactly one property output.  For every record ``r`` and channel
``j`` the frozen basis gives a positive simplex vector ``phi_r``; the learned
per-channel coefficients give

    d_rj = phi_r . d_j ,     n_rj = phi_r . n_j ,

and the graph prediction is the ratio of the summed weighted values and summed
weights

    yhat_G = sum_rj a_rj n_rj / sum_rj a_rj d_rj ,   a_rj = base_r * c_rj(b).

``A_G`` (one row per graph, indexed by the 448 coefficient positions) satisfies
``yhat = A_G . n / (A_G . d)`` and ``A_G . d_prev = 1`` by construction.

P5/T5 records read the W function table.  With every binding at operation 0
their contribution is linear in the W coefficients, which is exactly the
"coefficient flows back to the two W calls" rule; the P/T record's **own**
anchor context is used, never the two W records' contexts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

import osf_common as C
import osf_records as R


# ---------------------------------------------------------------------------
# one-hot field block
# ---------------------------------------------------------------------------

ATOM_FIELDS = tuple(f"atom:{i}" for i in range(9))
BOND_FIELDS = tuple(f"bond:{i}" for i in range(3))


def field_dims(atom_dims: Sequence[int], bond_dims: Sequence[int]) -> dict[str, int]:
    out = {f"atom:{i}": int(atom_dims[i]) for i in range(9)}
    out.update({f"bond:{i}": int(bond_dims[i]) for i in range(3)})
    return out


def _slice_layout(field_ids: Sequence[str], dims: Mapping[str, int]) -> tuple[int, list[tuple[int, int]]]:
    spans = []
    cursor = 0
    for fid in field_ids:
        d = int(dims[fid])
        spans.append((cursor, cursor + d))
        cursor += d
    return cursor, spans


def onehot(fields: np.ndarray, field_ids: Sequence[str], dims: Mapping[str, int]) -> np.ndarray:
    """Concatenated one-hot of raw integer field block ``fields`` (R, len(field_ids))."""
    fields = np.asarray(fields, dtype=np.int64)
    total, spans = _slice_layout(field_ids, dims)
    x = np.zeros((fields.shape[0], total), dtype=np.float64)
    for col, (fid, (start, stop)) in enumerate(zip(field_ids, spans)):
        vals = fields[:, col]
        bad = (vals < 0) | (vals >= stop - start)
        if np.any(bad):
            raise ValueError(f"field {fid}: category {vals[bad][:4]} outside [0,{stop - start})")
        x[np.arange(fields.shape[0]), start + vals] = 1.0
    return x


# ---------------------------------------------------------------------------
# fixed random basis
# ---------------------------------------------------------------------------

_R_CACHE: dict[tuple, np.ndarray] = {}


def _r_block(bank: str, fid: str, dim: int, k: int, seed: int = 0) -> np.ndarray:
    key = (bank, fid, int(dim), int(k), int(seed))
    if key not in _R_CACHE:
        _R_CACHE[key] = C.rng_from("R", seed, bank, fid).standard_normal((int(dim), int(k)))
    return _R_CACHE[key]


def random_basis(bank: str, field_ids: Sequence[str], dims: Mapping[str, int], k: int,
                 seed: int = 0) -> np.ndarray:
    total, spans = _slice_layout(field_ids, dims)
    out = np.zeros((total, k), dtype=np.float64)
    for fid, (start, stop) in zip(field_ids, spans):
        out[start:stop] = _r_block(bank, fid, stop - start, k, seed)
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# scope description
# ---------------------------------------------------------------------------

W_SCOPES = ("centre", "arm", "arms")


@dataclass(frozen=True)
class Scope:
    w0: str = "arms"
    w1: str = "arms"

    def __post_init__(self) -> None:
        for s in (self.w0, self.w1):
            if s not in W_SCOPES:
                raise ValueError(f"unknown W scope {s!r}")

    @property
    def label(self) -> str:
        return f"w0={self.w0},w1={self.w1}"

    @property
    def length(self) -> int:
        rank = {s: i for i, s in enumerate(W_SCOPES)}
        return rank[self.w0] + rank[self.w1]

    def as_json(self) -> dict[str, Any]:
        return {"w0": self.w0, "w1": self.w1, "length_rank": int(self.length)}

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "Scope":
        return cls(str(payload["w0"]), str(payload["w1"]))


ALL_SCOPES = tuple(Scope(a, b) for a in W_SCOPES for b in W_SCOPES)


def _w_field_plan(scope: str) -> tuple[list[str], list[str]]:
    """(ordered field ids of the double-arm block, field ids of the single arm)."""
    if scope == "centre":
        return list(ATOM_FIELDS), list(ATOM_FIELDS[:0])
    if scope == "arm":
        return list(ATOM_FIELDS) * 3 + list(BOND_FIELDS) * 2, list(ATOM_FIELDS) + ["b_placeholder"]
    raise ValueError(scope)


# the fixed W basis draws each *role* block from a stable bank field name so
# that a field shared by two scope candidates keeps the same random coefficients
W_BLOCK_FIELDS = (
    [f"atom:centre:{i}" for i in range(9)]
)
W_END_FIELDS = [f"atom:end:{i}" for i in range(9)]
W_BOND_FIELDS = [f"bond:arm:{i}" for i in range(3)]


def w_basis(bank: str, scope: str, atom_dims: Sequence[int], bond_dims: Sequence[int],
            k: int = 32, seed: int = 0) -> dict[str, np.ndarray]:
    atom_dims = [int(x) for x in atom_dims]
    bond_dims = [int(x) for x in bond_dims]
    centre = np.concatenate([_r_block(bank, f, atom_dims[i], k, seed) for i, f in enumerate(W_BLOCK_FIELDS)])
    end = np.concatenate([_r_block(bank, f, atom_dims[i], k, seed) for i, f in enumerate(W_END_FIELDS)])
    bond = np.concatenate([_r_block(bank, f, bond_dims[i], k, seed) for i, f in enumerate(W_BOND_FIELDS)])
    return {"centre": centre, "end": end, "bond": bond}


def w_phi(w_fields: np.ndarray, bank: str, scope: str, atom_dims, bond_dims, k: int = 32,
          seed: int = 0) -> np.ndarray:
    """W basis for the double-arm stacked field block (end0, centre, end1, e0, e1)."""
    dims = field_dims(atom_dims, bond_dims)
    blocks = w_basis(bank, scope, atom_dims, bond_dims, k, seed)
    n = w_fields.shape[0]
    if n == 0:
        return np.zeros((0, k))
    a0 = w_fields[:, 0:9]
    ce = w_fields[:, 9:18]
    a1 = w_fields[:, 18:27]
    b0 = w_fields[:, 27:30]
    b1 = w_fields[:, 30:33]

    def arm(atom_end, bond):
        return (onehot(ce, ATOM_FIELDS, dims) @ blocks["centre"]
                + onehot(atom_end, ATOM_FIELDS, dims) @ blocks["end"]
                + onehot(bond, BOND_FIELDS, dims) @ blocks["bond"])

    if scope == "centre":
        logits = onehot(ce, ATOM_FIELDS, dims) @ blocks["centre"]
        return _softmax(logits / np.sqrt(9.0))
    if scope == "arm":
        l1 = arm(a0, b0)
        l2 = arm(a1, b1)
        return 0.5 * (_softmax(l1 / np.sqrt(21.0)) + _softmax(l2 / np.sqrt(21.0)))
    if scope == "arms":
        def enc(atom0, atom1, bond0, bond1):
            return (onehot(atom0, ATOM_FIELDS, dims) @ blocks["end"]
                    + onehot(ce, ATOM_FIELDS, dims) @ blocks["centre"]
                    + onehot(atom1, ATOM_FIELDS, dims) @ blocks["end"]
                    + onehot(bond0, BOND_FIELDS, dims) @ blocks["bond"]
                    + onehot(bond1, BOND_FIELDS, dims) @ blocks["bond"])
        fwd = enc(a0, a1, b0, b1)
        rev = enc(a1, a0, b1, b0)
        return 0.5 * (_softmax(fwd / np.sqrt(33.0)) + _softmax(rev / np.sqrt(33.0)))
    raise ValueError(scope)


def v_phi(v_fields: np.ndarray, atom_dims, k: int = 24, seed: int = 0) -> np.ndarray:
    dims = field_dims(atom_dims, (1, 1, 1))
    basis = np.concatenate([_r_block("V", f, int(atom_dims[i]), k, seed) for i, f in enumerate(ATOM_FIELDS)])
    x = onehot(v_fields, ATOM_FIELDS, dims)
    return _softmax((x @ basis) / np.sqrt(9.0))


def e_phi(e_fields: np.ndarray, atom_dims, bond_dims, k: int = 24, seed: int = 0) -> np.ndarray:
    dims = field_dims(atom_dims, bond_dims)
    src = np.concatenate([_r_block("E", f"src:{i}", int(atom_dims[i]), k, seed) for i in range(9)])
    dst = np.concatenate([_r_block("E", f"dst:{i}", int(atom_dims[i]), k, seed) for i in range(9)])
    bnd = np.concatenate([_r_block("E", f"bond:{i}", int(bond_dims[i]), k, seed) for i in range(3)])
    logits = (onehot(e_fields[:, 0:9], ATOM_FIELDS, dims) @ src
              + onehot(e_fields[:, 9:18], ATOM_FIELDS, dims) @ dst
              + onehot(e_fields[:, 18:21], BOND_FIELDS, dims) @ bnd)
    return _softmax(logits / np.sqrt(21.0))


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, raw: np.ndarray) -> "ContextStats":
        raw = np.asarray(raw, dtype=np.float64)
        mean = raw.mean(axis=0)
        std = raw.std(axis=0)
        std = np.where(std < 1e-12, 0.0, std)
        return cls(mean=mean, std=std)

    def standardise(self, raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        out = (raw - self.mean) / np.where(self.std > 0, self.std, 1.0)
        out[:, self.std <= 0] = 0.0
        return np.clip(out, -4.0, 4.0)

    def as_json(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_json(cls, payload) -> "ContextStats":
        return cls(np.asarray(payload["mean"], dtype=np.float64),
                   np.asarray(payload["std"], dtype=np.float64))


_S_CACHE: dict[int, np.ndarray] = {}


def context_matrix(seed: int = 0) -> np.ndarray:
    """The fixed ``S / sqrt(dim b)`` gate matrix (4 x 10)."""
    if seed not in _S_CACHE:
        _S_CACHE[seed] = C.rng_from("S", seed).standard_normal((C.CHANNELS, C.CONTEXT_DIM)) / np.sqrt(C.CONTEXT_DIM)
    return _S_CACHE[seed]


def context_weights(raw: np.ndarray, stats: ContextStats, seed: int = 0) -> np.ndarray:
    if raw.shape[0] == 0:
        return np.zeros((0, C.CHANNELS))
    b = stats.standardise(raw)
    return _softmax(b @ context_matrix(seed).T)


# ---------------------------------------------------------------------------
# graph design row M  (448,) with  M . d = denominator,  M . n = numerator
# ---------------------------------------------------------------------------


@dataclass
class GraphPieces:
    """Everything needed to evaluate one graph's ratio model."""

    gid: int
    M: np.ndarray                 # (448,)
    species: dict[str, dict[str, np.ndarray]]   # phi, a, anchor
    wedge_phi: np.ndarray         # (n_w, 32)
    wedge_group: np.ndarray       # (n_w,) 0 -> W0 bank, 1 -> W1 bank
    wedge_a: np.ndarray           # (n_w, 4)
    pt: dict[str, list[R.PTInstance]]
    pt_pairs: dict[str, dict[str, np.ndarray]]
    pt_rewire: dict[str, dict[str, np.ndarray]]
    pt_ctx: dict[str, np.ndarray]
    pt_idx: dict[str, dict[str, np.ndarray]]
    pt_keys: dict[str, list[tuple]]
    present: tuple[str, ...]


def _block_pos(species: str, channel: int) -> slice:
    off = C.SPECIES_OFFSET[species]
    k = C.K_LOCAL[species]
    return slice(channel * C.PER_CHANNEL + off, channel * C.PER_CHANNEL + off + k)


def build_pieces(g, bundle: R.RecordBundle, scope: Scope, stats: ContextStats,
                 atom_dims, bond_dims, *, seed: int = 0, keep: bool = True) -> GraphPieces:
    ctx_raw = R.context_raw(g, bundle)
    species: dict[str, dict[str, np.ndarray]] = {}
    M = np.zeros(C.N_COEF, dtype=np.float64)

    phi_v = v_phi(bundle.fields["V"], atom_dims, seed=seed)
    phi_e = e_phi(bundle.fields["E"], atom_dims, bond_dims, seed=seed)
    n_w = len(bundle.wedges)
    phi_w = np.zeros((n_w, C.K_LOCAL["W0"]))
    for group, bank, scope_name in ((0, "W0", scope.w0), (1, "W1", scope.w1)):
        mask = bundle.wedge_group == group
        if np.any(mask):
            phi_w[mask] = w_phi(bundle.fields["W0"][mask], bank, scope_name,
                                atom_dims, bond_dims, seed=seed)

    for species_name, phi in (("V", phi_v), ("E", phi_e), ("W0", phi_w), ("W1", phi_w)):
        base = bundle.base[species_name]
        c = context_weights(ctx_raw[species_name], stats, seed)
        a = base[:, None] * c
        species[species_name] = {"phi": phi, "a": a, "base": base, "c": c,
                                 "anchor": bundle.anchors[species_name]}
        if a.shape[0]:
            blk = phi.T @ a                      # (K, 4)
            for j in range(C.CHANNELS):
                M[_block_pos(species_name, j)] = blk[:, j]

    # P/T under operation 0: half of each mapping's mass to each real W call
    wedge_a = np.zeros((n_w, C.CHANNELS))
    pt_ctx: dict[str, np.ndarray] = {}
    pt_idx: dict[str, dict[str, np.ndarray]] = {}
    for template in ("P5", "T5"):
        pairs = bundle.pt_pairs[template]
        inst = bundle.pt[template]
        c = context_weights(ctx_raw[template], stats, seed)
        n_legal = np.asarray([x.calls.shape[0] for x in inst], dtype=np.int64)
        idx = np.repeat(np.arange(len(inst)), n_legal) if n_legal.size else np.zeros(0, np.int64)
        idx_r = np.repeat(np.arange(len(inst)), 2 * n_legal) if n_legal.size else np.zeros(0, np.int64)
        pt_ctx[template] = c
        pt_idx[template] = {"normal": idx, "rewire": idx_r}
        if pairs["a"].size == 0:
            continue
        w = pairs["w"][:, None] * c[idx]
        np.add.at(wedge_a, pairs["a"], 0.5 * w)
        np.add.at(wedge_a, pairs["b"], 0.5 * w)
    for group, species_name in ((0, "W0"), (1, "W1")):
        mask = bundle.wedge_group == group
        if np.any(mask):
            blk = phi_w[mask].T @ wedge_a[mask]
            for j in range(C.CHANNELS):
                M[_block_pos(species_name, j)] += blk[:, j]

    return GraphPieces(
        gid=bundle.gid, M=M,
        species=species if keep else {},
        wedge_phi=phi_w,
        wedge_group=bundle.wedge_group,
        wedge_a=wedge_a,
        pt=bundle.pt,
        pt_pairs=bundle.pt_pairs,
        pt_rewire=bundle.pt_rewire,
        pt_ctx=pt_ctx,
        pt_idx=pt_idx,
        pt_keys=bundle.pt_keys,
        present=bundle.present,
    )


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------

OP_NAMES = C.OP_NAMES


def op_values(d_a: np.ndarray, n_a: np.ndarray, d_b: np.ndarray, n_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The four public operations, each returning (weight, local value) arrays.

    Shapes: ``(..., channels)``.  Operation 0 is the source binding.
    """
    s = 0.5 * (d_a + d_b)
    w = (n_a + n_b) / np.maximum(d_a + d_b, 1e-12)
    h = 2.0 * d_a * d_b / np.maximum(d_a + d_b, 1e-12)
    u_a = n_a / np.maximum(d_a, 1e-12)
    u_b = n_b / np.maximum(d_b, 1e-12)
    v = 0.5 * np.abs(np.tanh(u_a) - np.tanh(u_b))
    d0, u0 = s, w
    d1, u1 = s * (1.0 + v), np.maximum(u_a, u_b)
    d2, u2 = s / (1.0 + v), np.minimum(u_a, u_b)
    d3, u3 = h, np.tanh(u_a) * np.tanh(u_b)
    return (np.stack([d0, d1, d2, d3], axis=0), np.stack([u0, u1, u2, u3], axis=0))


def linear_terms(pieces: GraphPieces, coef_n: np.ndarray, coef_d: np.ndarray):
    """Per-channel (N, D) of the V/E/W records plus the two W call values."""
    n_ch = C.CHANNELS
    N = np.zeros(n_ch)
    D = np.zeros(n_ch)
    for species_name in ("V", "E", "W0", "W1"):
        item = pieces.species[species_name]
        phi, a = item["phi"], item["a"]
        if phi.shape[0] == 0:
            continue
        dn = np.stack([phi @ coef_d[_block_pos(species_name, j)] for j in range(n_ch)], axis=1)
        nn = np.stack([phi @ coef_n[_block_pos(species_name, j)] for j in range(n_ch)], axis=1)
        N += (a * nn).sum(axis=0)
        D += (a * dn).sum(axis=0)
    return N, D


def call_values(pieces: GraphPieces, coef_n: np.ndarray, coef_d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(d, n) of every real W call, shape (n_w, 4), each read from its own W bank."""
    n_w = pieces.wedge_phi.shape[0]
    out_d = np.zeros((n_w, C.CHANNELS))
    out_n = np.zeros((n_w, C.CHANNELS))
    if n_w == 0:
        return out_d, out_n
    for group, species_name in ((0, "W0"), (1, "W1")):
        mask = pieces.wedge_group == group
        if not np.any(mask):
            continue
        phi = pieces.wedge_phi[mask]
        for j in range(C.CHANNELS):
            out_d[mask, j] = phi @ coef_d[_block_pos(species_name, j)]
            out_n[mask, j] = phi @ coef_n[_block_pos(species_name, j)]
    return out_d, out_n


def pt_pairs_of(pieces: GraphPieces, rewire: bool = False) -> dict[str, dict[str, np.ndarray]]:
    return pieces.pt_rewire if rewire else pieces.pt_pairs


def forward_vertices(pieces: GraphPieces, coef_n: np.ndarray, coef_d: np.ndarray,
                     rewire: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(N, D) of the full graph for each of the four operation vertices."""
    N0, D0 = linear_terms(pieces, coef_n, coef_d)
    Ns = np.full(C.N_OP, N0.sum())
    Ds = np.full(C.N_OP, D0.sum())
    if pieces.wedge_phi.shape[0] == 0:
        return Ns, Ds
    d_call, n_call = call_values(pieces, coef_n, coef_d)
    for template in ("P5", "T5"):
        pairs = pt_pairs_of(pieces, rewire)[template]
        if pairs["a"].size == 0:
            continue
        dw, uv = op_values(d_call[pairs["a"]], n_call[pairs["a"]],
                           d_call[pairs["b"]], n_call[pairs["b"]])
        idx = pieces.pt_idx[template]["rewire" if rewire else "normal"]
        w = pairs["w"][:, None] * pieces.pt_ctx[template][idx]
        for k in range(C.N_OP):
            Ns[k] += float((w * dw[k] * uv[k]).sum())
            Ds[k] += float((w * dw[k]).sum())
    return Ns, Ds


def forward_mix(pieces: GraphPieces, coef_n: np.ndarray, coef_d: np.ndarray,
                pi: np.ndarray, rewire: bool = False) -> float:
    Ns, Ds = forward_vertices(pieces, coef_n, coef_d, rewire)
    return float((pi @ Ns) / (pi @ Ds))


def forward_linear(pieces: GraphPieces, coef_n: np.ndarray, coef_d: np.ndarray) -> float:
    """Operation 0 everywhere: exactly ``M . n / M . d``."""
    return float(pieces.M @ coef_n / (pieces.M @ coef_d))


# ---------------------------------------------------------------------------
# coefficient helpers
# ---------------------------------------------------------------------------


def pack(blocks: Mapping[str, Mapping[str, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    n = np.zeros(C.N_COEF)
    d = np.zeros(C.N_COEF)
    for species_name in C.K_LOCAL:
        for j in range(C.CHANNELS):
            sl = _block_pos(species_name, j)
            n[sl] = blocks[species_name]["n"][:, j]
            d[sl] = blocks[species_name]["d"][:, j]
    return n, d


def unpack(coef_n: np.ndarray, coef_d: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for species_name, k in C.K_LOCAL.items():
        nn = np.zeros((k, C.CHANNELS))
        dd = np.zeros((k, C.CHANNELS))
        for j in range(C.CHANNELS):
            sl = _block_pos(species_name, j)
            nn[:, j] = coef_n[sl]
            dd[:, j] = coef_d[sl]
        out[species_name] = {"n": nn, "d": dd}
    return out


def initial_coefficients() -> tuple[np.ndarray, np.ndarray]:
    """d == 1, n == 0 (the frozen initial state of the continuous fit)."""
    return np.zeros(C.N_COEF), np.ones(C.N_COEF)

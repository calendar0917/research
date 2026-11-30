"""R2 controlled variants on top of the frozen GWIC ``SENTENCE_BASE`` path.

The frozen module is imported read-only.  ``R2Variant`` re-states the exact
``SENTENCE_BASE`` forward with explicit hook points so that

* the un-intervened path is verified bit-identical to ``GwicModel.forward``,
* ``early`` / ``unbind`` / row-permutation / readout-block substitution differ in
  exactly one place each.

Interventions (all label-free, all deterministic):

``early``      per-molecule mean of the pre-backbone root feature x_v broadcast back
               to every root of that molecule
``unbind``     inside each molecule the S2 block ``[path_sum, content_sum]`` is
               cyclically shifted among roots that share the full 9-column OGB atom
               categorical attributes (canonical atom-index order, singletons kept)
``row_perm``   whole x_v rows permuted inside each molecule (mathematical negative
               control: graph pooled statistics cannot change)
``zero_h``     the three h graph blocks of the readout are fixed to zero
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import gwic_model as GM

ATOM_DIMS = (119, 4, 12, 12, 6, 6, 7, 2, 2)


def _collate(rows, structs, raw, device):
    import gwic_tensor as T

    return T.collate(np.asarray(rows, np.int64).tolist(), structs, raw, device)


def group_key(batch: Mapping[str, torch.Tensor]) -> np.ndarray:
    """(molecule, full 9-field atom attributes) group id, exact integer encoding."""
    af = batch["atom_feat"].detach().cpu().numpy().astype(np.int64)
    mol = batch["atom_mol"].detach().cpu().numpy().astype(np.int64)
    rad = np.zeros(af.shape[0], np.int64)
    for i, d in enumerate(ATOM_DIMS):
        rad = rad * int(d) + af[:, i]
    return mol * np.int64(1 << 40) + rad


def s2_permutation(batch: Mapping[str, torch.Tensor]) -> np.ndarray:
    """Deterministic cyclic +1 shift inside every same-attribute root group."""
    key = group_key(batch)
    n = key.size
    perm = np.arange(n, dtype=np.int64)
    order = np.argsort(key, kind="mergesort")
    ks = key[order]
    start = 0
    while start < n:
        end = start + 1
        while end < n and ks[end] == ks[start]:
            end += 1
        if end - start > 1:
            idx = order[start:end]
            perm[idx] = np.roll(idx, 1)
        start = end
    return perm


class R2Variant(GM.GwicModel):
    """Frozen ``SENTENCE_BASE`` with explicit, isolated intervention hooks."""

    # -- pre-backbone root feature -----------------------------------------
    def encode_x(self, batch, a, b, *, s2_perm=None, row_perm=None, early=False,
                 return_blocks=False):
        n_atoms = int(a.shape[0])
        idx = batch["bond_index"]
        if idx.numel():
            u, v = idx[:, 0], idx[:, 1]
            deg = a.new_zeros(n_atoms)
            deg = deg.index_add_(0, u, torch.ones_like(u, dtype=a.dtype))
            deg = deg.index_add_(0, v, torch.ones_like(v, dtype=a.dtype))
            bsum = a.new_zeros((n_atoms, self.bond_dim))
            bsum.index_add_(0, u, b)
            bsum.index_add_(0, v, b)
        else:
            deg = a.new_zeros(n_atoms)
            bsum = a.new_zeros((n_atoms, self.bond_dim))
        bmean = bsum / deg.clamp(min=1.0)[:, None]

        if idx.numel():
            atom_type = batch["atom_feat"][:, 0]
            btype = batch["bond_feat"][:, 0]
            u, v = idx[:, 0], idx[:, 1]
            code_u = atom_type[v] * self.n_bond_types + btype
            code_v = atom_type[u] * self.n_bond_types + btype
            nbr_code = torch.cat([code_u, code_v], dim=0)
            nbr_seg = torch.cat([u, v], dim=0)
            nbr_sum = GM._seg_sum(self.nbr_emb(nbr_code), nbr_seg, n_atoms, self.nbr_dim)
        else:
            nbr_sum = a.new_zeros((n_atoms, self.nbr_dim))

        n_paths = int(batch["path_cat"].numel())
        if n_paths:
            cat = batch["path_cat"]
            end_type = batch["path_end_type"]
            joint = self.path_joint(self.path_u(cat) * self.path_v(end_type))
            path_feat = torch.cat([self.path_emb(cat), self.end_emb(end_type), joint,
                                   self.close_emb(batch["path_closure"])], dim=1)
            path_sum = GM._seg_sum(path_feat, batch["path_seg"], n_atoms, path_feat.shape[1])
            content = self.path_gate(cat) * a[batch["path_end_atom"]]
            content_sum = GM._seg_sum(content, batch["path_seg"], n_atoms, self.atom_dim)
        else:
            path_sum = a.new_zeros((n_atoms, 2 * self.rank + self.end_dim + 8))
            content_sum = a.new_zeros((n_atoms, self.atom_dim))

        # ---- controlled binding intervention: permute the S2 block only -----
        if s2_perm is not None:
            sp = torch.as_tensor(np.asarray(s2_perm, np.int64), device=a.device)
            path_sum = path_sum[sp]
            content_sum = content_sum[sp]

        if batch["r2_bond"].numel():
            r2b = b[batch["r2_bond"]]
            r2_sum = GM._seg_sum(r2b, batch["r2_seg"], n_atoms, self.bond_dim)
            r2_count = a.new_zeros(n_atoms)
            r2_count.index_add_(0, batch["r2_seg"],
                                torch.ones_like(batch["r2_seg"], dtype=a.dtype))
            r2_mean = r2_sum / r2_count.clamp(min=1.0)[:, None]
            bucket = GM._seg_sum(r2b, batch["r2_bucket_seg"], n_atoms * 3, self.bond_dim)
        else:
            r2_sum = a.new_zeros((n_atoms, self.bond_dim))
            r2_mean = a.new_zeros((n_atoms, self.bond_dim))
            r2_count = a.new_zeros(n_atoms)
            bucket = a.new_zeros((n_atoms * 3, self.bond_dim))
        bucket = bucket.view(n_atoms, 3 * self.bond_dim)

        d1_sum = (GM._seg_sum(a[batch["dist1_atoms"]], batch["dist1_seg"], n_atoms,
                              self.atom_dim) if batch["dist1_atoms"].numel()
                  else a.new_zeros((n_atoms, self.atom_dim)))
        d2_sum = (GM._seg_sum(a[batch["dist2_atoms"]], batch["dist2_seg"], n_atoms,
                              self.atom_dim) if batch["dist2_atoms"].numel()
                  else a.new_zeros((n_atoms, self.atom_dim)))
        d1_count = a.new_zeros(n_atoms)
        d2_count = a.new_zeros(n_atoms)
        if batch["dist1_atoms"].numel():
            d1_count.index_add_(0, batch["dist1_seg"],
                                torch.ones_like(batch["dist1_seg"], dtype=a.dtype))
        if batch["dist2_atoms"].numel():
            d2_count.index_add_(0, batch["dist2_seg"],
                                torch.ones_like(batch["dist2_seg"], dtype=a.dtype))
        d1_mean = d1_sum / d1_count.clamp(min=1.0)[:, None]
        d2_mean = d2_sum / d2_count.clamp(min=1.0)[:, None]

        scal = (batch["atom_scalars"] - self.atom_scalar_mean) / self.atom_scalar_scale
        n_r2_atoms = 1.0 + d1_count + d2_count
        r2_scal = torch.stack([torch.log1p(n_r2_atoms), torch.log1p(r2_count),
                               (r2_count - n_r2_atoms + 1.0)], dim=1)

        x = torch.cat([a, bsum, bmean, nbr_sum, path_sum, content_sum,
                       r2_sum, r2_mean, bucket, d1_sum, d1_mean, d2_sum, d2_mean,
                       scal, r2_scal], dim=1)
        if x.shape[1] != self.backbone_in_dim:
            raise ValueError(f"backbone input width {x.shape[1]} != {self.backbone_in_dim}")

        # ---- controlled order intervention: aggregate roots first ----------
        if early:
            n_mol = int(batch["n_molecules"])
            agg = a.new_zeros((n_mol, x.shape[1]))
            agg.index_add_(0, batch["atom_mol"], x)
            cnt = a.new_zeros(n_mol)
            cnt.index_add_(0, batch["atom_mol"], torch.ones_like(batch["atom_mol"],
                                                                 dtype=a.dtype))
            x = agg / cnt.clamp(min=1.0)[:, None]
            x = x[batch["atom_mol"]]

        if row_perm is not None:
            rp = torch.as_tensor(np.asarray(row_perm, np.int64), device=a.device)
            x = x[rp]

        if return_blocks:
            self._last_blocks = {"path_sum": path_sum, "content_sum": content_sum,
                                 "x": x, "bsum": bsum, "bmean": bmean,
                                 "nbr_sum": nbr_sum, "r2_sum": r2_sum,
                                 "d1_sum": d1_sum, "d2_sum": d2_sum, "scal": scal,
                                 "r2_scal": r2_scal}
        return x

    def encode_h_variant(self, batch, a, b, **kw):
        x = self.encode_x(batch, a, b, **kw)
        return self.backbone_norm(self.backbone_mlp(x))

    def forward_variant(self, batch, *, early=False, unbind=False, row_perm=None,
                        zero_h=False, h_override=None, ab_override=None,
                        g_override=None, return_aux=False):
        a = self.embed_atoms(batch["atom_feat"])
        bond_raw = self.embed_bonds_raw(batch["bond_feat"])
        b = self.encode_bonds(a, batch["bond_index"], bond_raw)
        perm = s2_permutation(batch) if unbind else None
        h = self.encode_h_variant(batch, a, b, early=early, s2_perm=perm,
                                  row_perm=row_perm)
        n_atoms = int(a.shape[0])
        n_mol = int(batch["n_molecules"])
        g = (batch["graph_scalars"] - self.graph_mean) / self.graph_scale
        h_sum, h_mean, h_std, atom_count = GM._seg_stats(h, batch["atom_mol"], n_mol)
        if zero_h:
            h_sum = torch.zeros_like(h_sum)
            h_mean = torch.zeros_like(h_mean)
            h_std = torch.zeros_like(h_std)
        if h_override is not None:
            for key, cur in (("h_sum", h_sum), ("h_mean", h_mean), ("h_std", h_std)):
                v = torch.as_tensor(np.asarray(h_override[key], np.float32), device=h.device)
                if key == "h_sum":
                    h_sum = v.reshape(1, -1).expand_as(cur)
                elif key == "h_mean":
                    h_mean = v.reshape(1, -1).expand_as(cur)
                else:
                    h_std = v.reshape(1, -1).expand_as(cur)
        a_sum, a_mean, a_std, _ = GM._seg_stats(a, batch["atom_mol"], n_mol)
        b_sum, b_mean, b_std, _ = GM._seg_stats(b, batch["bond_mol"], n_mol)
        if ab_override is not None:
            out = {}
            for key, cur in (("a_mean", a_mean), ("a_std", a_std),
                             ("b_mean", b_mean), ("b_std", b_std)):
                out[key] = torch.as_tensor(np.asarray(ab_override[key], np.float32),
                                           device=h.device).reshape(1, -1).expand_as(cur)
            a_mean, a_std = out["a_mean"], out["a_std"]
            b_mean, b_std = out["b_mean"], out["b_std"]
        if g_override is not None:
            v = torch.as_tensor(np.asarray(g_override, np.float32), device=h.device)
            g = v.reshape(1, -1).expand_as(g)
        readout_in = torch.cat([h_sum, h_mean, h_std, a_mean, a_std,
                                b_mean, b_std, g], dim=1)
        if readout_in.shape[1] != self.readout_in_dim:
            raise ValueError("readout width drift")
        yhat = self.readout_mlp(readout_in).view(-1) + self.beta
        if not return_aux:
            return {"yhat_std": yhat}
        return {"yhat_std": yhat, "h": h, "a": a, "b": b, "g": g,
                "h_sum": h_sum, "h_mean": h_mean, "h_std": h_std,
                "a_mean": a_mean, "a_std": a_std, "b_mean": b_mean, "b_std": b_std,
                "readout_in": readout_in, "n_atoms": n_atoms, "n_molecules": n_mol}


def _row_multiset_equal(a: np.ndarray, b: np.ndarray) -> bool:
    """Exact row-multiset equality (not per-column sorting)."""
    if a.shape != b.shape:
        return False

    def canon(z: np.ndarray) -> np.ndarray:
        order = np.lexsort(z.T[::-1])
        return z[order]

    return bool(np.array_equal(canon(a), canon(b)))


def verify_frozen_equivalence(model, batch) -> dict[str, Any]:
    """The un-intervened variant path must equal the frozen production forward."""
    model.eval()
    with torch.no_grad():
        ref = model.forward(batch, arm="SENTENCE_BASE")["yhat_std"]
        var = model.forward_variant(batch)["yhat_std"]
    return {"max_abs_diff": float((ref - var).abs().max()),
            "equal": bool(torch.allclose(ref, var, atol=1e-6)),
            "n_molecules": int(batch["n_molecules"])}


def intervention_strength(model, batch) -> dict[str, Any]:
    """Label-free validity audit of the UNBIND intervention on one batch."""
    import gwic_tensor as T

    model.eval()
    perm = s2_permutation(batch)
    with torch.no_grad():
        aux0 = model.forward_variant(batch, return_aux=True)
        # blocks
        a = model.embed_atoms(batch["atom_feat"])
        braw = model.embed_bonds_raw(batch["bond_feat"])
        b = model.encode_bonds(a, batch["bond_index"], braw)
        model.encode_x(batch, a, b, return_blocks=True)
        blk0 = {k: v.clone() for k, v in model._last_blocks.items()}
        model.encode_x(batch, a, b, s2_perm=perm, return_blocks=True)
        blk1 = {k: v.clone() for k, v in model._last_blocks.items()}
        aux1 = model.forward_variant(batch, unbind=True, return_aux=True)

    x0 = blk0["x"].detach().cpu().numpy()
    x1 = blk1["x"].detach().cpu().numpy()
    mol = batch["atom_mol"].detach().cpu().numpy()
    n_mol = int(batch["n_molecules"])
    changed = np.zeros(n_mol, bool)
    roots_changed = 0
    roots_total = 0
    for m in range(n_mol):
        take = mol == m
        roots_total += int(take.sum())
        roots_changed += int(np.sum(np.abs(x0[take] - x1[take]).max(axis=1) > 0))
        changed[m] = not _row_multiset_equal(x0[take], x1[take])
    ps0 = np.sort(blk0["path_sum"].numpy(), axis=0)
    ps1 = np.sort(blk1["path_sum"].numpy(), axis=0)
    cs0 = np.sort(blk0["content_sum"].numpy(), axis=0)
    cs1 = np.sort(blk1["content_sum"].numpy(), axis=0)
    # graph-mean invariance of the S2 block
    gm0 = np.zeros((n_mol, blk0["path_sum"].shape[1]))
    gm1 = np.zeros_like(gm0)
    np.add.at(gm0, mol, blk0["path_sum"].numpy())
    np.add.at(gm1, mol, blk1["path_sum"].numpy())
    cnt = np.bincount(mol, minlength=n_mol).astype(np.float64)
    gm0 /= cnt[:, None]
    gm1 /= cnt[:, None]
    return {
        "n_molecules": n_mol,
        "n_roots": roots_total,
        "path_sum_multiset_preserved": bool(np.array_equal(ps0, ps1)),
        "content_sum_multiset_preserved": bool(np.array_equal(cs0, cs1)),
        "graph_mean_preserved": bool(np.allclose(gm0, gm1, atol=1e-6)),
        "roots_with_changed_s2": int(roots_changed),
        "root_fraction_changed": float(roots_changed / max(1, roots_total)),
        "molecules_with_changed_joint_row_multiset": int(changed.sum()),
        "molecule_fraction_changed": float(changed.mean()),
        "prediction_max_abs_change": float((aux0["yhat_std"] - aux1["yhat_std"]).abs().max()),
    }

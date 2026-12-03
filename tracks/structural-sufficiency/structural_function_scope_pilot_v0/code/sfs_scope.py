"""The projection rule, the runtime column verification and the scope record.

Object of study (unchanged network)::

    z = SiLU(W x + b),   h = LayerNorm(B z + c),   W in R^{192 x in_dim}

The only intervention: for each real input-column group ``j`` (A/B/C) keep the
144 hidden-unit row blocks with the largest ``||W[r, cols_j]||_2`` and set the
other 48 row blocks exactly to zero.

* discovery phase (fork .. freeze): the selection is recomputed after **every**
  AdamW update, the weights outside it are zeroed, the AdamW moments are left
  alone, the forward stays dense (so a zeroed entry still receives gradient and
  can re-enter the active set);
* frozen phase (freeze .. end): the mask is fixed and both the masked weights
  and their AdamW moments are forced to zero after every update.

This is a projection-style AdamW heuristic, not an optimal discrete solve and
not a preconditioned proximal optimizer.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

import sfs_common as S
import sfs_data as D


# ---------------------------------------------------------------------------
# selection / projection
# ---------------------------------------------------------------------------


def top_rows(norm: np.ndarray, keep: int) -> np.ndarray:
    """Indices of the ``keep`` largest norms; ties broken by ascending index."""
    norm = np.asarray(norm, dtype=np.float64)
    order = np.lexsort((np.arange(norm.size), -norm))
    return np.sort(order[:keep].astype(np.int64))


class ScopeController:
    """Per-group top-144 selection of hidden-unit row blocks of ``W``."""

    def __init__(self, param: torch.nn.Parameter, groups: Mapping[str, np.ndarray],
                 keep: int = S.KEEP_PER_GROUP, label: str = "scope") -> None:
        self.param = param
        self.label = label
        self.n_rows, self.n_cols = (int(v) for v in param.shape)
        self.groups = [np.asarray(groups[name], dtype=np.int64) for name in S.GROUPS]
        self.keep = int(keep)
        self.device = param.device
        self._cols_t = [torch.as_tensor(g, dtype=torch.long, device=self.device) for g in self.groups]
        self.keep_rows = np.zeros((len(S.GROUPS), self.keep), dtype=np.int64)
        self.mask_bool = torch.zeros((self.n_rows, self.n_cols), dtype=torch.bool, device=self.device)
        self.mask_float = torch.zeros_like(param)
        self.frozen = False
        self.freeze_epoch: int | None = None
        self.freeze_keep_rows: np.ndarray | None = None
        self.history: list[dict[str, Any]] = []
        self.n_reselects = 0
        self.n_steps = 0
        self.violations = 0
        self.initialised = False

    # -- selection ---------------------------------------------------------
    def norms(self) -> np.ndarray:
        with torch.no_grad():
            weight = self.param.detach()
            out = np.empty((len(self.groups), self.n_rows), dtype=np.float64)
            for gi, cols in enumerate(self._cols_t):
                block = weight.index_select(1, cols).to(torch.float64)
                out[gi] = torch.sqrt((block * block).sum(dim=1)).cpu().numpy()
        return out

    def select(self) -> np.ndarray:
        norm = self.norms()
        sel = np.stack([top_rows(norm[gi], self.keep) for gi in range(len(self.groups))], axis=0)
        return sel

    def _rebuild_mask(self) -> None:
        mask = np.zeros((self.n_rows, self.n_cols), dtype=bool)
        for gi, cols in enumerate(self.groups):
            mask[np.ix_(self.keep_rows[gi], cols)] = True
        self.mask_bool.copy_(torch.from_numpy(mask).to(self.device))
        self.mask_float.copy_(self.mask_bool.to(self.param.dtype))

    def apply(self) -> dict[str, bool]:
        """Recompute the selection from the current ``W`` and project onto it."""
        sel = self.select()
        changed = not (self.initialised and np.array_equal(sel, self.keep_rows))
        if changed:
            self.keep_rows = sel
            self._rebuild_mask()
            self.n_reselects += 1
        self.initialised = True
        with torch.no_grad():
            self.param.data.masked_fill_(~self.mask_bool, 0.0)
        return {"changed": changed}

    # -- moments -----------------------------------------------------------
    def _state(self, optimizer) -> Mapping[str, Any] | None:
        return optimizer.state.get(self.param)

    def zero_moments(self, optimizer) -> int:
        state = self._state(optimizer)
        if not state:
            return 0
        n = 0
        with torch.no_grad():
            for key in ("exp_avg", "exp_avg_sq"):
                value = state.get(key)
                if isinstance(value, torch.Tensor):
                    value.masked_fill_(~self.mask_bool, 0.0)
                    n += 1
        return n

    def inactive_nonzero(self, optimizer=None) -> dict[str, int]:
        """Count non-zeros outside the mask (weights and moments)."""
        out: dict[str, int] = {}
        with torch.no_grad():
            out["weight"] = int(torch.count_nonzero(self.param.detach()[~self.mask_bool]).item())
            state = self._state(optimizer) if optimizer is not None else None
            if state:
                for key in ("exp_avg", "exp_avg_sq"):
                    value = state.get(key)
                    if isinstance(value, torch.Tensor):
                        out[key] = int(torch.count_nonzero(value[~self.mask_bool]).item())
        return out

    # -- phase transitions -------------------------------------------------
    def freeze(self, optimizer, epoch: int) -> dict[str, Any]:
        self.apply()
        self.frozen = True
        self.freeze_epoch = int(epoch)
        self.freeze_keep_rows = self.keep_rows.copy()
        self.zero_moments(optimizer)
        return {
            "epoch": int(epoch),
            "keep_rows_sha256": S.sha256_array(self.freeze_keep_rows),
            "histogram": self.histogram(self.freeze_keep_rows),
            "inactive_nonzero_at_freeze": self.inactive_nonzero(optimizer),
        }

    def after_step(self, optimizer) -> None:
        """Called after every ``optimizer.step()``."""
        self.n_steps += 1
        if self.frozen:
            with torch.no_grad():
                self.param.data.masked_fill_(~self.mask_bool, 0.0)
            self.zero_moments(optimizer)
            bad = self.inactive_nonzero(optimizer)
            if any(v != 0 for v in bad.values()):
                self.violations += 1
        else:
            self.apply()

    # -- record ------------------------------------------------------------
    def memberships(self, keep_rows: np.ndarray | None = None) -> np.ndarray:
        """(hidden, n_groups) bool matrix of which groups a unit is active in."""
        keep = self.keep_rows if keep_rows is None else keep_rows
        member = np.zeros((self.n_rows, len(S.GROUPS)), dtype=bool)
        for gi in range(len(S.GROUPS)):
            member[keep[gi], gi] = True
        return member

    def histogram(self, keep_rows: np.ndarray | None = None) -> dict[str, Any]:
        member = self.memberships(keep_rows)
        counts = member.sum(axis=1)
        return {
            "n_full_scope (3 groups)": int((counts == 3).sum()),
            "n_two_groups": int((counts == 2).sum()),
            "n_one_group": int((counts == 1).sum()),
            "n_no_input (0 groups)": int((counts == 0).sum()),
            "hidden": int(self.n_rows),
            "per_group_active_units": {name: int(keep_rows[gi].size) if keep_rows is not None
                                       else int(self.keep_rows[gi].size)
                                       for gi, name in enumerate(S.GROUPS)},
        }

    def record_epoch(self, epoch: int) -> dict[str, Any]:
        keep = self.keep_rows.copy()
        previous = None if not self.history else self.history[-1]["keep_rows"]
        entry: dict[str, Any] = {
            "epoch": int(epoch),
            "keep_rows": keep,
            "frozen": bool(self.frozen),
            "histogram": self.histogram(keep),
        }
        if previous is not None:
            changed_slots = int((keep != previous).sum())
            entry["changed_group_slots"] = changed_slots
            entry["changed_group_slot_fraction"] = float(changed_slots / keep.size)
            member = self.memberships(keep)
            prev_member = self.memberships(previous)
            entry["changed_unit_membership"] = int((member != prev_member).any(axis=1).sum())
        self.history.append(entry)
        return entry

    def history_payload(self) -> dict[str, np.ndarray]:
        epochs = np.asarray([e["epoch"] for e in self.history], dtype=np.int64)
        keep = np.stack([e["keep_rows"] for e in self.history], axis=0) if self.history else np.zeros(
            (0, len(S.GROUPS), self.keep), dtype=np.int64)
        payload = {"epochs": epochs, "keep_rows": keep}
        if self.frozen and self.freeze_keep_rows is not None:
            payload["frozen_keep_rows"] = self.freeze_keep_rows
        return payload

    def reload(self, epoch: int, keep: np.ndarray, frozen: bool) -> None:
        self.keep_rows = np.asarray(keep, dtype=np.int64)
        self._rebuild_mask()
        self.initialised = True
        self.frozen = bool(frozen)
        if frozen and self.freeze_keep_rows is None:
            self.freeze_keep_rows = self.keep_rows.copy()

    def summary(self) -> dict[str, Any]:
        keep = self.freeze_keep_rows if self.freeze_keep_rows is not None else self.keep_rows
        churn = [e.get("changed_group_slot_fraction") for e in self.history
                 if e.get("changed_group_slot_fraction") is not None]
        return {
            "label": self.label,
            "frozen": bool(self.frozen),
            "freeze_epoch": self.freeze_epoch,
            "n_steps": int(self.n_steps),
            "n_reselects": int(self.n_reselects),
            "keep_per_group": int(self.keep),
            "group_sizes": {name: int(g.size) for name, g in zip(S.GROUPS, self.groups)},
            "active_slots": int(S.KEEP_PER_GROUP * sum(g.size for g in self.groups)),
            "total_slots": int(self.n_rows * self.n_cols),
            "active_fraction": float(S.KEEP_PER_GROUP * sum(g.size for g in self.groups)
                                     / float(self.n_rows * self.n_cols)),
            "histogram_at_freeze": self.histogram(keep),
            "histogram_first_record": self.histogram(self.history[0]["keep_rows"]) if self.history else None,
            "churn": {
                "n_epoch_pairs": len(churn),
                "mean_fraction": float(np.mean(churn)) if churn else None,
                "max_fraction": float(np.max(churn)) if churn else None,
                "first_fraction": float(churn[0]) if churn else None,
                "last_fraction": float(churn[-1]) if churn else None,
            },
            "frozen_violations": int(self.violations),
            "keep_rows_sha256": S.sha256_array(keep),
        }


# ---------------------------------------------------------------------------
# runtime verification of the three input-column sets
# ---------------------------------------------------------------------------


class _Perturb:
    """Scale one tensor in place for the duration of the block."""

    def __init__(self, tensor: torch.Tensor, factor: float) -> None:
        self.tensor = tensor
        self.factor = float(factor)
        self.original = None

    def __enter__(self):
        self.original = self.tensor.detach().clone()
        with torch.no_grad():
            self.tensor.mul_(self.factor)
        return self

    def __exit__(self, *exc):
        with torch.no_grad():
            self.tensor.copy_(self.original)
        return False


def _capture_local_input(model, batch, device):
    """Run one forward and return the exact tensor that reaches ``W``."""
    _, first, _, _ = D.local_mlp(model)
    grabbed: dict[str, torch.Tensor] = {}

    def hook(_module, inputs):
        grabbed["x"] = inputs[0].detach().clone()

    handle = first.register_forward_pre_hook(hook)
    was_training = model.training
    model.eval()
    with torch.no_grad():
        model({k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()})
    handle.remove()
    model.train(was_training)
    return grabbed["x"]


def _sources(trunk, local, batch, device):
    """Independent re-derivation of every named source of the local MLP input."""
    batch = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in batch.items()}
    a = trunk.atom_encoder(batch["atom_feat"])
    idx = batch["bond_index"]
    if idx.numel():
        au, av = a[idx[:, 0]], a[idx[:, 1]]
        bond_input = torch.cat([au + av, (au - av).abs(), au * av, batch["bond_feat"]], dim=1)
    else:
        bond_input = torch.zeros((0, 3 * a.shape[1] + batch["bond_feat"].shape[1]),
                                 dtype=a.dtype, device=a.device)
    b = trunk.bond_encoder(bond_input)
    n_atoms = int(a.shape[0])
    degree = a.new_zeros(n_atoms)
    b_sum = a.new_zeros((n_atoms, b.shape[1]))
    if idx.numel():
        u, v = idx[:, 0], idx[:, 1]
        degree = degree.index_add_(0, u, torch.ones_like(u, dtype=a.dtype)).index_add_(
            0, v, torch.ones_like(v, dtype=a.dtype))
        b_sum = b_sum.index_add_(0, u, b).index_add_(0, v, b)
    b_mean = b_sum / degree.clamp(min=1.0).unsqueeze(1)

    rank = int(local.rank)
    nbr = a.new_zeros((n_atoms, rank))
    if batch["nbr_code"].numel():
        nbr = nbr.index_add_(0, batch["nbr_atom"], local.nbr_emb(batch["nbr_code"]))

    if batch["path_cat"].numel():
        joint = local.joint_proj(local.path_u(batch["path_cat"]) * local.path_v(batch["path_end63"]))
        parts = [local.path_emb(batch["path_cat"]), local.end_emb(batch["path_end63"]), joint,
                 local.close_emb(batch["path_closure"])]
        path_emb = torch.cat(parts, dim=1)
        path_agg = a.new_zeros((n_atoms, path_emb.shape[1])).index_add_(
            0, batch["path_atom"], path_emb)
        gate = local.path_gate(batch["path_cat"])
        content = a.new_zeros((n_atoms, a.shape[1])).index_add_(
            0, batch["path_atom"], a[batch["path_end"]] * gate)
    else:
        path_agg = a.new_zeros((n_atoms, 3 * rank + 8))
        content = a.new_zeros((n_atoms, a.shape[1]))
    scal = (batch["atom_scalar"] - trunk.scalar_mean) / trunk.scalar_scale
    return {"a": a, "b_sum": b_sum, "b_mean": b_mean, "nbr": nbr,
            "path_agg": path_agg, "content_agg": content, "scal": scal}


def verify_columns(model, task: str, batch, device="cpu", atol: float = 0.0) -> dict[str, Any]:
    """Prove the declared A/B/C column sets against the *running* forward.

    1. exact equality of every declared source block with the tensor that the
       model actually concatenates (independent re-derivation);
    2. exact partition of all ``in_dim`` columns by the three groups;
    3. behavioural marker test: perturb one source at a time and record which
       columns of the real input move.
    """
    if hasattr(model, "local"):
        trunk = model
    else:
        trunk = model.arm.trunk
    local, first, _, _ = D.local_mlp(model)
    spec = S.COLUMN_GROUPS[task]
    blocks = spec["source_blocks"]

    x = _capture_local_input(model, batch, device)
    src = _sources(trunk, local, batch, device)
    if x.shape[1] != spec["in_dim"]:
        raise RuntimeError(f"{task}: local input width {x.shape[1]} != declared {spec['in_dim']}")

    exact: dict[str, Any] = {}
    rebuilt = []
    for name in sorted(blocks, key=lambda n: blocks[n][0]):
        lo, hi = blocks[name]
        reference = src[name]
        slice_ = x[:, lo:hi]
        same_width = bool(reference.shape[1] == hi - lo)
        diff = float((slice_ - reference).abs().max().item()) if same_width else float("inf")
        ok = bool(same_width and (torch.equal(slice_, reference) if atol == 0
                                  else diff <= float(atol)))
        exact[name] = {
            "range": [int(lo), int(hi)],
            "width": int(hi - lo),
            "exact_match": ok,
            "max_abs_diff": diff if same_width else None,
        }
        rebuilt.append((lo, hi, reference))
    rebuilt_x = torch.cat([ref for _, _, ref in sorted(rebuilt, key=lambda t: t[0])], dim=1)
    layout_diff = float((rebuilt_x - x).abs().max().item()) if rebuilt_x.shape == x.shape else float("inf")
    layout_exact = bool(rebuilt_x.shape == x.shape
                        and (torch.equal(rebuilt_x, x) if atol == 0 else layout_diff <= float(atol)))

    groups = S.group_columns(task)
    partition = {
        "n_columns": int(x.shape[1]),
        "group_sizes": {name: int(g.size) for name, g in groups.items()},
        "union_is_all_columns": bool(np.array_equal(np.sort(np.concatenate(list(groups.values()))),
                                                    np.arange(x.shape[1]))),
        "pairwise_disjoint": bool(sum(len(set(groups[a].tolist()) & set(groups[b].tolist()))
                                      for a in S.GROUPS for b in S.GROUPS if a < b) == 0),
    }

    tol = max(float(atol), 0.0)

    def changed_columns() -> np.ndarray:
        after = _capture_local_input(model, batch, device)
        diff = (after - x).abs().amax(dim=0) > tol
        return np.nonzero(diff.cpu().numpy())[0]

    markers: dict[str, Any] = {}
    leaf_targets = {
        "nbr": ("nbr_emb.weight", "nbr"),
        "path_type": ("path_emb.weight", "path_agg"),
        "path_end": ("end_emb.weight", "path_agg"),
        "path_joint": ("joint_proj.weight", "path_agg"),
        "path_closure": ("close_emb.weight", "path_agg"),
        "content_gate": ("path_gate.weight", "content_agg"),
    }
    moved_by_marker: dict[str, np.ndarray] = {}
    for name, (attr, block) in leaf_targets.items():
        param = local
        for piece in attr.split("."):
            param = getattr(param, piece)
        with _Perturb(param, 1.75):
            moved = changed_columns()
        moved_by_marker[name] = moved
        lo, hi = blocks[block]
        markers[name] = {
            "perturbed": f"local.{attr}",
            "declared_block": block,
            "n_changed_columns": int(moved.size),
            "declared_columns": [[int(lo), int(hi)]],
            "within_declared": bool(np.isin(moved, np.arange(lo, hi)).all()),
        }
    # scalar block: perturb the raw atom scalars
    scaled = dict(batch)
    scaled["atom_scalar"] = scaled["atom_scalar"] * 1.75 + 0.25
    moved = changed_columns_of(model, scaled, x, device, tol=tol)
    lo, hi = blocks["scal"]
    moved_by_marker["atom_scalars"] = moved
    markers["atom_scalars"] = {
        "perturbed": "batch['atom_scalar']",
        "declared_block": "scal",
        "n_changed_columns": int(moved.size),
        "declared_columns": [[int(lo), int(hi)]],
        "within_declared": bool(np.isin(moved, np.arange(lo, hi)).all()),
    }
    # the atom encoding cannot be isolated at the concat (it also feeds the bond
    # encoder and the S2 endpoint content); record the exact propagated set.
    atom_encoder = trunk.atom_encoder
    last = atom_encoder.lins[-1]
    with _Perturb(last.weight, 1.75):
        moved = changed_columns()
    propagated_blocks = [key for key in ("a", "b_sum", "b_mean", "content_agg") if key in blocks]
    propagated = np.concatenate([np.arange(*blocks[key]) for key in propagated_blocks])
    moved_by_marker["atom_encoding"] = moved
    markers["atom_encoding"] = {
        "perturbed": "atom_encoder last linear weight",
        "n_changed_columns": int(moved.size),
        "propagates_to": ", ".join(propagated_blocks),
        "within_propagated": bool(np.isin(moved, propagated).all()),
        "excluded_path_agg": bool(not np.isin(moved, np.arange(*blocks["path_agg"])).any()),
        "excluded_scalars": bool(not np.isin(moved, np.arange(*blocks["scal"])).any()),
        "note": ("the centre-atom encoding is not a leaf of the concat: it also "
                 "enters the bond encoder and the S2 endpoint content, so this "
                 "marker is an upper bound, the exact-equality test above pins it"),
    }

    coverage: dict[str, Any] = {}
    for block, keys in (("nbr", ["nbr"]), ("content_agg", ["content_gate"]),
                        ("scal", ["atom_scalars"]),
                        ("path_agg", ["path_type", "path_end", "path_joint", "path_closure"])):
        lo, hi = blocks[block]
        union = np.unique(np.concatenate([moved_by_marker.get(k, np.zeros(0, int)) for k in keys])) \
            if keys else np.zeros(0, np.int64)
        coverage[block] = {
            "markers": keys,
            "declared_width": int(hi - lo),
            "union_width": int(union.size),
            "covers_declared_block": bool(np.array_equal(np.sort(union), np.arange(lo, hi))),
        }

    return {
        "task": task,
        "in_dim": int(x.shape[1]),
        "declared_blocks": {k: list(v) for k, v in blocks.items()},
        "exact_source_equality": exact,
        "all_blocks_exact": bool(all(v["exact_match"] for v in exact.values())),
        "declare_order_equals_real_concat": layout_exact,
        "layout_max_abs_diff": layout_diff,
        "atol": float(atol),
        "partition": partition,
        "groups": {name: {"n_cols": int(g.size), "blocks": spec["groups"][name]["blocks"],
                          "definition": spec["groups"][name]["definition"]}
                   for name, g in groups.items()},
        "markers": markers,
        "marker_coverage": coverage,
        "all_markers_consistent": bool(
            all(m.get("within_declared", m.get("within_propagated")) for m in markers.values())
            and all(v["covers_declared_block"] for v in coverage.values())),
    }


def changed_columns_of(model, batch, reference_x, device="cpu", tol: float = 0.0) -> np.ndarray:
    after = _capture_local_input(model, batch, device)
    diff = (after - reference_x).abs().amax(dim=0) > float(tol)
    return np.nonzero(diff.cpu().numpy())[0]


# ---------------------------------------------------------------------------
# behavioural scope checks
# ---------------------------------------------------------------------------


def check_frozen_unit_independence(param: torch.Tensor, keep_rows: np.ndarray,
                                   groups: Mapping[str, np.ndarray], *,
                                   n_samples: int = 64, seed: int = 7) -> dict[str, Any]:
    """For a frozen row block excluded from group j, group-j inputs cannot move it.

    A hidden unit is *excluded* from group j when its row block is not in the
    kept set; the invariant is then exactly ``W[r, cols_j] == 0``, so changing
    only the group-j columns of ``x`` must leave that unit's pre-activation (and
    its SiLU output) bit-identical.
    """
    rng = np.random.default_rng(int(seed))
    n_rows, n_cols = (int(v) for v in param.shape)
    weight = param.detach().clone()
    x = torch.as_tensor(rng.normal(size=(int(n_samples), n_cols)), dtype=weight.dtype)
    bias = torch.zeros(n_rows, dtype=weight.dtype)
    base_pre = weight @ x.T + bias.unsqueeze(1)
    rows_of = {name: np.asarray(g, dtype=np.int64) for name, g in groups.items()}
    keep = np.asarray(keep_rows)
    out: dict[str, Any] = {}
    for gi, name in enumerate(S.GROUPS):
        cols = rows_of[name]
        delta = torch.as_tensor(rng.normal(size=(int(n_samples), cols.size)) * 3.0,
                                dtype=weight.dtype)
        moved = x.clone()
        moved[:, torch.as_tensor(cols)] += delta
        new_pre = weight @ moved.T + bias.unsqueeze(1)
        inactive = np.setdiff1d(np.arange(n_rows), keep[gi])
        active = keep[gi]
        inactive_same = bool(torch.equal(base_pre[inactive], new_pre[inactive]))
        active_changed = int((~torch.isclose(base_pre[active], new_pre[active])).any(dim=1).sum())
        out[name] = {
            "excluded_units": int(inactive.size),
            "kept_units": int(active.size),
            "excluded_units_output_unchanged": inactive_same,
            "max_abs_change_on_excluded": float((new_pre[inactive] - base_pre[inactive]).abs().max())
            if inactive.size else 0.0,
            "kept_units_with_changed_output": int(active_changed),
        }
    out["all_excluded_unchanged"] = bool(all(v["excluded_units_output_unchanged"]
                                             for k, v in out.items() if isinstance(v, dict)))
    return out

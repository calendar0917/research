"""Unified-protocol trainer for every SPBA-v0 arm.

One training loop, one batch order, one evaluation schedule.  Model families are
wrapped behind a tiny ``Arm`` interface so the loop cannot treat them differently.

Arms
----
P-COUNT, COUNT-NORM-LEGACY, COUNT-Z-LEGACY       dense frozen NORM design
P-GINE0 / P-GINE2 / P-GINE5                      frozen usk_models.GINE
P-R2, R2-EARLY, R2-UNBIND, R2-GLOBAL-ONLY        frozen GWIC SENTENCE_BASE
P-RICE-RAW, P-RICE-CUM, RICE-CUM-LOW             frozen RICE
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

# official Test rows never enter any model, loss, cache or metric of this round.
ALLOWED = None
# set per training call; makes the fold-fit rows visible to the data/normaliser layer
FIT_ROWS: np.ndarray | None = None


def current_fit() -> np.ndarray:
    return C.rows()["fit"] if FIT_ROWS is None else FIT_ROWS


def allowed_rows() -> np.ndarray:
    global ALLOWED
    if ALLOWED is None:
        r = C.rows()
        ALLOWED = np.sort(np.union1d(r["train"], r["valid"]))
        C.check_no_test(ALLOWED, "allowed rows")
    return ALLOWED


def eval_rows() -> dict[str, np.ndarray]:
    r = C.rows()
    return {"fit": r["fit"], "check": r["check"], "train": r["train"], "valid": r["valid"]}


def lr_at(step: int, warmup_steps: int, total_steps: int, peak: float, minimum: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(peak) * (step + 1) / float(warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return float(minimum) + 0.5 * (float(peak) - float(minimum)) * (
        1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# deterministic GINE initialisation (same shared tensors at every depth)
# ---------------------------------------------------------------------------


def _module_seed(name: str, seed: int) -> int:
    h = hashlib.sha256(f"spba|{seed}|{name}".encode()).digest()
    return int.from_bytes(h[:8], "big") % (2 ** 31 - 1)


def init_gine_by_name(model, seed: int = 0) -> dict[str, str]:
    """PyTorch-default initialisation, but each named module from its own generator.

    Consequence: ``atom_emb.*``, ``atom_lin``, ``bond_emb``, ``bond_lin`` and
    ``head.*`` hold bit-identical values for GINE0 / GINE2 / GINE5, which a single
    global ``torch.manual_seed`` cannot guarantee because the depth changes how much
    of the stream the convolutional layers consume.
    """
    import torch
    import torch.nn as nn

    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding):
            g = torch.Generator().manual_seed(_module_seed(name, seed))
            module.weight.data.normal_(0.0, 1.0, generator=g)
        elif isinstance(module, nn.Linear):
            g = torch.Generator().manual_seed(_module_seed(name, seed))
            bound = 1.0 / math.sqrt(module.in_features)
            module.weight.data.uniform_(-bound, bound, generator=g)
            if module.bias is not None:
                module.bias.data.uniform_(-bound, bound, generator=g)
        elif isinstance(module, nn.BatchNorm1d):
            module.reset_parameters()
    return shared_hash(model)


def shared_hash(model) -> dict[str, str]:
    import torch

    out: dict[str, str] = {}
    sd = model.state_dict()
    for group, prefixes in {
        "atom_encoder": ("atom_emb.", "atom_lin."),
        "bond_encoder": ("bond_emb.", "bond_lin."),
        "head": ("head.",),
    }.items():
        h = hashlib.sha256()
        for k in sorted(sd):
            if any(k.startswith(p) for p in prefixes):
                h.update(k.encode())
                h.update(np.ascontiguousarray(sd[k].cpu().numpy()).tobytes())
        out[group] = h.hexdigest()
    return out


class SpbaGINE:
    """Thin wrapper: the model *is* ``usk_models.GINE`` (never re-implemented)."""

    def __init__(self, layers: int) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as Fn
        import usk_models as UM

        torch.manual_seed(0)
        self.model = UM.GINE(in_dim=9, edge_dim=3, hidden=128, layers=int(layers),
                             dropout=0.1)
        if int(layers) == 0:
            del self.model.bond_emb
            del self.model.bond_lin
        self.init = init_gine_by_name(self.model, C.SEED)
        self.layers = int(layers)

    def forward(self, data):
        import torch
        import torch.nn.functional as Fn
        from torch_geometric.nn import global_mean_pool

        m = self.model
        h = sum(emb(data.x[:, i].long()) for i, emb in enumerate(m.atom_emb))
        h = m.atom_lin(h)
        if len(m.convs):
            e = sum(emb(data.edge_attr[:, i].long()) for i, emb in enumerate(m.bond_emb))
            e = m.bond_lin(e)
            for conv, norm in zip(m.convs, m.norms):
                h = h + m.drop(Fn.relu(norm(conv(h, data.edge_index, e))))
        g = global_mean_pool(h, data.batch)
        return m.head(g).view(-1)

    def forward_layers(self, data):
        """h^(0..L): h0 = atom encoder + atom_lin; h^l = h^(l-1) + residual update."""
        import torch
        import torch.nn.functional as Fn
        from torch_geometric.nn import global_mean_pool

        m = self.model
        h = sum(emb(data.x[:, i].long()) for i, emb in enumerate(m.atom_emb))
        h = m.atom_lin(h)
        states = [h]
        if len(m.convs):
            e = sum(emb(data.edge_attr[:, i].long()) for i, emb in enumerate(m.bond_emb))
            e = m.bond_lin(e)
            for conv, norm in zip(m.convs, m.norms):
                upd = m.drop(Fn.relu(norm(conv(h, data.edge_index, e))))
                h = h + upd
                states.append(h)
        g = [global_mean_pool(s, data.batch) for s in states]
        return {"states": states, "graph": g,
                "yhat": m.head(g[-1]).view(-1)}

    def n_params(self) -> tuple[int, int]:
        n = int(sum(p.numel() for p in self.model.parameters()))
        return n, n


def verify_gine_equivalence() -> dict[str, Any]:
    """GINE2/GINE5 wrapper output must equal the imported class with the same weights."""
    import torch
    from torch_geometric.data import Batch
    import usk_models as UM

    out = {}
    graphs = C.gine_graphs()[:8]
    b = Batch.from_data_list(graphs)
    for layers in (2, 5):
        torch.manual_seed(1)
        ref = UM.GINE(in_dim=9, edge_dim=3, hidden=128, layers=layers, dropout=0.1)
        ref.eval()
        w = SpbaGINE(layers)
        w.model.load_state_dict(ref.state_dict())
        w.model.eval()
        with torch.no_grad():
            a = ref(b)
            c = w.forward(b)
        out[f"layers{layers}"] = {"max_abs_diff": float((a - c).abs().max()),
                                  "equal": bool(torch.allclose(a, c, atol=1e-6))}
    return out


# ---------------------------------------------------------------------------
# arm wrappers
# ---------------------------------------------------------------------------


class DenseArm:
    kind = "dense"

    def __init__(self, design: np.ndarray, zscore: bool = False) -> None:
        import torch
        import skr_common as SK

        self.X = np.ascontiguousarray(design, dtype=np.float32)
        fit = C.rows()["fit"]
        self.meta: dict[str, Any] = {}
        if zscore:
            mu = self.X[fit].mean(axis=0)
            sd = self.X[fit].std(axis=0)
            keep = sd > 1e-8
            sd = np.where(keep, sd, 1.0)
            Z = np.ascontiguousarray((self.X - mu) / sd, dtype=np.float32)
            Z[:, ~keep] = 0.0
            self.X = Z
            self.meta = {"x_mean": mu.tolist(), "x_std": sd.tolist(),
                         "n_constant_columns": int((~keep).sum()),
                         "zscore": True}
        torch.manual_seed(C.SEED)
        np.random.seed(C.SEED)
        self.model = SK.MLP(self.X.shape[1])
        self.Xt = None
        self.device = None
        self._col_scale = None

    def to(self, device: str) -> "DenseArm":
        import torch

        self.device = device
        self.Xt = torch.from_numpy(self.X).to(device)
        self.model = self.model.to(device)
        return self

    def n_params(self) -> tuple[int, int]:
        n = int(sum(p.numel() for p in self.model.parameters()))
        return n, n

    def step(self, rows: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        import torch
        import torch.nn.functional as Fn

        self.model.train()
        opt = self.opt
        for g in opt.param_groups:
            g["lr"] = lr
        idx = torch.from_numpy(np.asarray(rows, np.int64)).to(self.device)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        opt.zero_grad(set_to_none=True)
        out = self.model(self.Xt[idx])
        loss = Fn.mse_loss(out, tgt)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        opt.step()
        return float(loss.detach()), float(gn)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        import torch

        self.model.eval()
        idx = torch.from_numpy(np.asarray(rows, np.int64)).to(self.device)
        with torch.no_grad():
            return self.model(self.Xt[idx]).detach().cpu().numpy().astype(np.float64)

    def state(self) -> dict[str, Any]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd: Mapping[str, Any]) -> None:
        self.model.load_state_dict({k: v for k, v in sd.items()})


class GineArm:
    kind = "graph"

    def __init__(self, layers: int, graphs, predict_rows: np.ndarray,
                 batch_mol: int = 64) -> None:
        self.layers = int(layers)
        self.graphs = graphs
        self.sub = [graphs[int(i)] for i in predict_rows]
        self.predict_rows = np.asarray(predict_rows, np.int64)
        self.pos = {int(r): k for k, r in enumerate(self.predict_rows.tolist())}
        self.batch_mol = int(batch_mol)
        wrapped = SpbaGINE(self.layers)
        self.model = wrapped.model
        self.wrapper = wrapped
        self.init = wrapped.init
        self.device = "cpu"
        self.opt = None

    def to(self, device: str) -> "GineArm":
        self.device = device
        self.model = self.model.to(device)
        return self

    def n_params(self) -> tuple[int, int]:
        return self.wrapper.n_params()

    def _batch(self, rows: np.ndarray):
        from torch_geometric.data import Batch

        return Batch.from_data_list([self.graphs[int(r)] for r in rows]).to(self.device)

    def step(self, rows: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        import torch
        import torch.nn.functional as Fn

        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = self._batch(rows)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.wrapper.forward(b)
        loss = Fn.mse_loss(out, tgt)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.opt.step()
        return float(loss.detach()), float(gn)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        import torch
        from torch_geometric.data import Batch

        rows = np.asarray(rows, np.int64)
        out = np.empty(rows.size, np.float64)
        # always evaluate the same fixed set in the same order -> no batch drift
        self.model.eval()
        idx = np.array([self.pos[int(r)] for r in rows.tolist()], np.int64)
        with torch.no_grad():
            for s in range(0, rows.size, 256):
                part = [self.sub[k] for k in idx[s:s + 256]]
                b = Batch.from_data_list(part).to(self.device)
                out[s:s + len(part)] = self.wrapper.forward(b).cpu().numpy()
        return out

    def state(self) -> dict[str, Any]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd: Mapping[str, Any]) -> None:
        self.model.load_state_dict(dict(sd))


class R2Arm:
    kind = "graph"

    def __init__(self, bundle, structs, predict_rows: np.ndarray,
                 mode: str = "late", batch_mol: int = 64) -> None:
        import torch
        import gwic_model as M

        self.mode = mode
        self.bundle = bundle
        self.structs = structs
        self.raw = bundle["raw"]
        self.predict_rows = np.asarray(predict_rows, np.int64)
        cfg = C.read_json(C.GWIC / "configs" / "gwic.json")
        model, info = M.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                   bundle["norm"], use_words=False, config=cfg)
        # same constructed object and same frozen initialisation; only the method
        # namespace is extended so the intervention hooks exist
        import spba_r2 as _R2

        model.__class__ = _R2.R2Variant
        self.model = model
        self.zeroed = self._zero_unseen(bundle)
        self.info = info
        self.device = "cpu"
        self.batch_mol = int(batch_mol)
        self.opt = None
        self.init = info["init_hashes"]

    def _zero_unseen(self, bundle) -> dict[str, int]:
        import gwic_data as GD

        atom_ok, bond_ok = GD.category_support(bundle["raw"], current_fit(),
                                               bundle["atom_dims"], bundle["bond_dims"])
        return self.model.zero_unseen(atom_ok, bond_ok, bundle["atom_dims"],
                                      bundle["bond_dims"])

    def to(self, device: str) -> "R2Arm":
        self.device = device
        self.model = self.model.to(device)
        return self

    def n_params(self) -> tuple[int, int]:
        total = int(sum(p.numel() for p in self.model.parameters()))
        if self.mode == "global_only":
            active = total - int(sum(p.numel() for p in self.model.readout_mlp.parameters()))
            active -= 0
            return int(active), total
        return total, total

    def _out(self, batch, **kw):
        return self.model.forward_variant(batch, **kw)

    def step(self, rows: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        import torch
        import spba_r2

        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = spba_r2._collate(rows, self.structs, self.raw, self.device)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self._variant_out(b)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.opt.step()
        return float(loss.detach()), float(gn)

    def _variant_out(self, b):
        import torch

        if self.mode == "late":
            return self.model.forward_variant(b)["yhat_std"]
        if self.mode == "early":
            return self.model.forward_variant(b, early=True)["yhat_std"]
        if self.mode == "unbind":
            return self.model.forward_variant(b, unbind=True)["yhat_std"]
        if self.mode == "global_only":
            return self.model.forward_variant(b, zero_h=True)["yhat_std"]
        raise KeyError(self.mode)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        import torch
        import spba_r2

        self.model.eval()
        rows = np.asarray(rows, np.int64)
        out = np.empty(rows.size, np.float64)
        with torch.no_grad():
            for s in range(0, rows.size, 256):
                part = rows[s:s + 256]
                b = spba_r2._collate(part, self.structs, self.raw, self.device)
                out[s:s + part.size] = self._variant_out(b).cpu().numpy()
        return out

    def state(self) -> dict[str, Any]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd: Mapping[str, Any]) -> None:
        self.model.load_state_dict(dict(sd))


class RiceArm:
    kind = "graph"

    def __init__(self, bundle, structs, predict_rows: np.ndarray, mode: str,
                 batch_mol: int = 64) -> None:
        import torch
        import rice_model as RM

        self.mode = mode
        self.structs = structs
        self.raw = bundle["raw"]
        self.predict_rows = np.asarray(predict_rows, np.int64)
        cfg = C.read_json(C.RICE / "configs" / "rice.json")
        self.arm_name = "RICE_CUMULANT" if mode in ("cum", "cum_low") else "RICE_RAW"
        model, info = RM.build_model(bundle["atom_dims"], bundle["bond_dims"], C.SEED,
                                     bundle["norm"], config=cfg)
        self.model = model
        self.info = info
        self.device = "cpu"
        self.batch_mol = int(batch_mol)
        self.opt = None
        self.init = info["init_hashes"]
        import gwic_data as GD

        atom_ok, bond_ok = GD.category_support(bundle["raw"], current_fit(),
                                               bundle["atom_dims"], bundle["bond_dims"])
        self.zeroed = model.zero_unseen(atom_ok, bond_ok)

    def to(self, device: str) -> "RiceArm":
        self.device = device
        self.model = self.model.to(device)
        return self

    def n_params(self) -> tuple[int, int]:
        n = int(sum(p.numel() for p in self.model.parameters()))
        return n, n

    def _out(self, b):
        if self.mode == "cum_low":
            return self.model(b, arm=self.arm_name, size_off=(3, 4),
                              size_off_counts=False)["yhat_std"]
        return self.model(b, arm=self.arm_name)["yhat_std"]

    def step(self, rows: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        import torch
        import rice_tensor as T

        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        b = T.collate(rows.tolist(), self.structs, self.raw, self.device)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self._out(b)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
        self.opt.step()
        return float(loss.detach()), float(gn)

    def predict(self, rows: np.ndarray) -> np.ndarray:
        import torch
        import rice_tensor as T

        self.model.eval()
        rows = np.asarray(rows, np.int64)
        out = np.empty(rows.size, np.float64)
        with torch.no_grad():
            for s in range(0, rows.size, 256):
                part = rows[s:s + 256]
                b = T.collate(part.tolist(), self.structs, self.raw, self.device)
                out[s:s + part.size] = self._out(b).cpu().numpy()
        return out

    def state(self) -> dict[str, Any]:
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd: Mapping[str, Any]) -> None:
        self.model.load_state_dict(dict(sd))


# ---------------------------------------------------------------------------
# data bundles for the R2 / RICE families (D_fit-only normalisers)
# ---------------------------------------------------------------------------


class Bundle(dict):
    """dict with attribute access (RICE / GWIC frozen data layers use both)."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def build_graph_bundle() -> Any:
    """Label-safe bundle with D_fit / D_check / Train / Valid, fit-only statistics."""
    import gwic_data as GD

    raw = GD._load_raw()
    tr = GD._load_train_labels()
    r = C.rows()
    y = C.labels()
    official_train = np.sort(np.asarray(raw["train_idx"], np.int64))
    official_valid = np.sort(np.asarray(raw["valid_idx"], np.int64))
    n_mol = int(np.asarray(raw["node_ptr"]).size - 1)
    if not np.array_equal(np.sort(tr["row_id"]), official_train):
        raise ValueError("train label rows mismatch")
    # structure-only views for every molecule we are allowed to touch
    allowed = allowed_rows()
    graph = np.zeros((n_mol, 8), np.float64)
    for row in allowed.tolist():
        graph[row] = GD.graph_scalars(GD.molecule_view(raw, row))
    fit = current_fit()
    gm = graph[fit].mean(axis=0)
    gs = graph[fit].std(axis=0)
    gs = np.where(gs > 1e-12, gs, 1.0)
    atom_rows = [GD.atom_scalars(GD.molecule_view(raw, int(i))) for i in fit.tolist()]
    a_scal = np.concatenate(atom_rows, axis=0)
    am = a_scal.mean(axis=0)
    asc = a_scal.std(axis=0)
    asc = np.where(asc > 1e-12, asc, 1.0)
    atom_dims, bond_dims = GD.atom_bond_dims()
    scaler = {"mean": float(y[fit].mean()), "std": float(y[fit].std()), "n": int(fit.size)}
    scaf = np.asarray(C.scaffolds(), dtype=str)
    return Bundle(
        parent=GD, raw=raw, labels=y, fit_rows=fit, eval_rows=r["check"],
        official_train=official_train, official_valid=official_valid,
        graph_scalars=graph, graph_mean=gm, graph_scale=gs,
        atom_scalar_mean=am, atom_scalar_scale=asc,
        atom_dims=atom_dims, bond_dims=bond_dims, scaler=scaler,
        norm={"graph_mean": gm, "graph_scale": gs,
              "atom_scalar_mean": am, "atom_scalar_scale": asc},
        scaffold_by_row={str(i): str(scaf[i]) for i in allowed.tolist()},
        hashes={"raw_cache_sha256": raw.get("cache_sha256"),
                "train_labels_sha256": tr["sha256"],
                "label_asset": C.rel(C.DATA / "labels_allowed.npz")},
    )


def build_r2_structs(bundle) -> dict[int, Any]:
    import gwic_structure as S

    return S.build_all(bundle["raw"], allowed_rows())


def build_rice_structs(bundle) -> dict[int, Any]:
    import rice_structure as S

    return S.build_all(bundle, allowed_rows())


# ---------------------------------------------------------------------------
# factory
# ---------------------------------------------------------------------------


def build_arm(arm: str, device: str) -> tuple[Any, dict[str, Any]]:
    import torch

    info: dict[str, Any] = {"arm": arm}
    if arm in ("P-COUNT", "COUNT-NORM-LEGACY", "COUNT-Z-LEGACY"):
        X, meta = C.count_design_norm()
        z = arm == "COUNT-Z-LEGACY"
        a = DenseArm(X, zscore=z).to(device)
        info.update({"design": {k: v for k, v in meta.items()
                                if k not in ("counts_csr", "C", "F", "keys")},
                     "design_sha256": C.array_sha256(X),
                     "zscore": z, "col_meta": a.meta})
        return a, info
    if arm.startswith("P-GINE"):
        layers = {"P-GINE0": 0, "P-GINE2": 2, "P-GINE5": 5}[arm]
        graphs = C.gine_graphs()
        a = GineArm(layers, graphs, allowed_rows()).to(device)
        info.update({"layers": layers, "shared_init_hashes": a.init})
        return a, info
    if arm.startswith("P-R2") or arm in ("R2-EARLY", "R2-UNBIND", "R2-GLOBAL-ONLY"):
        mode = {"P-R2": "late", "R2-EARLY": "early", "R2-UNBIND": "unbind",
                "R2-GLOBAL-ONLY": "global_only"}[arm]
        bundle = build_graph_bundle()
        structs = build_r2_structs(bundle)
        a = R2Arm(bundle, structs, allowed_rows(), mode=mode).to(device)
        info.update({"mode": mode, "parameter_ledger": a.info["parameters"],
                     "init_hashes": a.init, "zeroed_unseen_categories": a.zeroed,
                     "normalisers": {"graph_mean": bundle["graph_mean"].tolist(),
                                     "graph_scale": bundle["graph_scale"].tolist(),
                                     "atom_scalar_mean": bundle["atom_scalar_mean"].tolist(),
                                     "atom_scalar_scale": bundle["atom_scalar_scale"].tolist()},
                     "target_scaler": bundle["scaler"]})
        return a, info
    if arm.startswith("P-RICE") or arm == "RICE-CUM-LOW":
        mode = {"P-RICE-RAW": "raw", "P-RICE-CUM": "cum",
                "RICE-CUM-LOW": "cum_low"}[arm]
        bundle = build_graph_bundle()
        structs = build_rice_structs(bundle)
        a = RiceArm(bundle, structs, allowed_rows(), mode=mode).to(device)
        info.update({"mode": mode, "parameter_ledger": a.info["parameters"],
                     "init_hashes": a.init, "zeroed_unseen_categories": a.zeroed,
                     "normalisers": {"graph_mean": bundle["graph_mean"].tolist(),
                                     "graph_scale": bundle["graph_scale"].tolist()},
                     "target_scaler": bundle["scaler"]})
        return a, info
    raise KeyError(arm)


# ---------------------------------------------------------------------------
# training loop
# ---------------------------------------------------------------------------


def train(arm: str, epochs: int | None = None, device: str = "cuda",
          recipe: Mapping[str, Any] | None = None, tag: str | None = None,
          save: bool = True, fit_override: np.ndarray | None = None,
          order_seed: int | None = None
          ) -> dict[str, Any]:
    import torch

    rc = dict(recipe or C.RECIPE)
    epochs = int(rc["epochs"] if epochs is None else epochs)
    tag = tag or arm
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(C.SEED)

    global FIT_ROWS

    y = C.labels()
    rows_all = allowed_rows()
    er = eval_rows()
    FIT_ROWS = None if fit_override is None else np.asarray(fit_override, np.int64)
    fit = er["fit"] if FIT_ROWS is None else FIT_ROWS
    C.check_no_test(fit, "fit rows")
    yz_full = (y - float(y[fit].mean())) / float(y[fit].std())
    ymu, ysd = float(y[fit].mean()), float(y[fit].std())

    t_prep = time.perf_counter()
    runner, info = build_arm(arm, device)
    info["prep_seconds"] = time.perf_counter() - t_prep
    if arm in ("P-COUNT", "COUNT-NORM-LEGACY", "COUNT-Z-LEGACY"):
        runner.opt = torch.optim.AdamW(runner.model.parameters(), lr=float(rc.get("peak_lr", rc.get("lr", 3e-4))),
                                       weight_decay=float(rc["weight_decay"]))
    else:
        runner.opt = torch.optim.AdamW(runner.model.parameters(),
                                       lr=float(rc["peak_lr"]),
                                       weight_decay=float(rc["weight_decay"]))
    n_active, n_total = runner.n_params()
    init_sd_hash = hashlib.sha256()
    for k, v in sorted(runner.state().items()):
        init_sd_hash.update(k.encode())
        init_sd_hash.update(np.ascontiguousarray(v.cpu().numpy()).tobytes())

    # `order_seed` exists only for the phase-0b batch-order control; every formal arm
    # uses the frozen shared order C.SEED + 101.
    rng = np.random.default_rng(C.SEED + 101 if order_seed is None else int(order_seed))
    n_fit = int(fit.size)
    steps_per_epoch = int(math.ceil(n_fit / int(rc["batch_molecules"])))
    total_steps = epochs * steps_per_epoch
    warmup_steps = int(rc["warmup_epochs"]) * steps_per_epoch
    # shared batch order for every arm
    orders = [rng.permutation(n_fit) for _ in range(epochs)]

    curve: list[dict[str, Any]] = []
    best = {"epoch": -1, "valid_rmse": float("inf"), "state": None}
    final_state = None
    step = 0
    t0 = time.perf_counter()
    grad_first = None
    for epoch in range(1, epochs + 1):
        order = orders[epoch - 1]
        tot, seen = 0.0, 0
        gns: list[float] = []
        for start in range(0, n_fit, int(rc["batch_molecules"])):
            sel = order[start:start + int(rc["batch_molecules"])]
            lr = lr_at(step, warmup_steps, total_steps, float(rc["peak_lr"]),
                       float(rc["min_lr"]))
            loss, gn = runner.step(fit[sel], yz_full[fit[sel]], lr)
            tot += loss * sel.size
            seen += sel.size
            gns.append(gn)
            if grad_first is None:
                grad_first = gn
            step += 1
        pred = runner.predict(rows_all) * ysd + ymu
        row: dict[str, Any] = {"epoch": epoch, "fit_loss": tot / seen,
                               "grad_norm_mean": float(np.mean(gns)),
                               "grad_norm_max": float(np.max(gns)),
                               "lr": lr_at(step - 1, warmup_steps, total_steps,
                                           float(rc["peak_lr"]), float(rc["min_lr"]))}
        pos = {int(r): k for k, r in enumerate(rows_all.tolist())}
        for s in ("fit", "check", "train", "valid"):
            idx = np.array([pos[int(r)] for r in er[s].tolist()], np.int64)
            p = pred[idx]
            yy = y[er[s]]
            row[f"{s}_rmse"] = C.rmse(yy, p)
            row[f"{s}_mae"] = C.mae(yy, p)
        curve.append(row)
        if row["valid_rmse"] < best["valid_rmse"] - 1e-12:
            best = {"epoch": epoch, "valid_rmse": float(row["valid_rmse"]),
                    "state": runner.state()}
        final_state = runner.state()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"[{tag}] ep{epoch:03d} fit={row['fit_rmse']:.4f} "
                  f"check={row['check_rmse']:.4f} train={row['train_rmse']:.4f} "
                  f"valid={row['valid_rmse']:.4f} best={best['valid_rmse']:.4f} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    seconds = time.perf_counter() - t0

    runner.load(best["state"])
    pred_best = runner.predict(rows_all) * ysd + ymu
    runner.load(final_state)
    pred_final = runner.predict(rows_all) * ysd + ymu

    out_dir = C.RUNS / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if save:
        torch.save({"arm": arm, "state_dict": best["state"], "best_epoch": best["epoch"],
                    "recipe": rc, "info": {k: v for k, v in info.items()
                                           if k != "col_meta"}},
                   out_dir / "best.pt")
    pos = {int(r): k for k, r in enumerate(rows_all.tolist())}

    def pack(pred_all):
        return {s: pred_all[np.array([pos[int(r)] for r in er[s].tolist()], np.int64)]
                for s in ("fit", "check", "train", "valid")}

    pb = pack(pred_best)
    pf = pack(pred_final)
    np.savez_compressed(out_dir / "predictions.npz",
                        row_id=rows_all, pred_best=pred_best, pred_final=pred_final,
                        **{f"rows_{s}": er[s] for s in er},
                        **{f"best_{s}": pb[s] for s in er},
                        **{f"final_{s}": pf[s] for s in er},
                        best_epoch=np.asarray(best["epoch"]))
    C.write_csv(out_dir / "curve.csv", curve)

    metrics_best = {s: C.point_metrics(y[er[s]], pb[s]) for s in er}
    metrics_final = {s: C.point_metrics(y[er[s]], pf[s]) for s in er}
    report = {
        "round_id": C.ROUND_ID, "tag": tag, "arm": arm,
        "recipe": rc, "seed": C.SEED,
        "epochs": epochs, "steps_per_epoch": steps_per_epoch,
        "n_fit": n_fit, "n_predict_rows": int(rows_all.size),
        "active_parameters": int(n_active), "total_parameters": int(n_total),
        "init_state_sha256": init_sd_hash.hexdigest(),
        "first_step_grad_norm": grad_first,
        "best_epoch": int(best["epoch"]),
        "seconds": seconds,
        "gpu_hours": seconds / 3600.0,
        "prep_seconds": info.get("prep_seconds"),
        "device": device, "gpu": (torch.cuda.get_device_name(0)
                                  if torch.cuda.is_available() and device != "cpu" else None),
        "environment": C.environment(), "git": C.git_state(),
        "metrics_best": metrics_best, "metrics_final": metrics_final,
        "fit_check_gap_rmse": metrics_best["check"]["rmse"] - metrics_best["fit"]["rmse"],
        "info": info,
        "evidence": {"fit": "D_fit (training rows)", "check": "D_check (held out)",
                     "train": "Official Train (contains D_check; not a clean fit error)",
                     "valid": "Official Valid (checkpoint selection)",
                     "test": "NOT READ"},
        "checkpoint": C.rel(out_dir / "best.pt"),
        "checkpoint_sha256": C.sha256_file(out_dir / "best.pt") if save else None,
        "predictions": C.rel(out_dir / "predictions.npz"),
        "predictions_sha256": C.sha256_file(out_dir / "predictions.npz"),
    }
    C.write_json(out_dir / "report.json", report)
    print(f"[{tag}] done best_epoch={best['epoch']} "
          f"check={metrics_best['check']['rmse']:.4f} "
          f"valid={metrics_best['valid']['rmse']:.4f} sec={seconds:.0f}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--device", default="cuda" if _cuda() else "cpu")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--legacy", action="store_true",
                    help="phase-0 legacy reader recipe (lr 1e-3, batch 128, no scheduler)")
    ap.add_argument("--verify-gine", action="store_true")
    ap.add_argument("--order-seed", type=int, default=None,
                    help="override the batch-order seed (phase-0b control only)")
    a = ap.parse_args()
    if a.verify_gine:
        print(json.dumps(verify_gine_equivalence(), indent=1))
        return
    rc = dict(C.RECIPE)
    if a.legacy:
        rc = {"optimizer": "AdamW", "peak_lr": 1e-3, "min_lr": 1e-3, "weight_decay": 1e-4,
              "batch_molecules": 128, "warmup_epochs": 0, "schedule": "constant",
              "epochs": 240, "eval_batch": 256, "gradient_clip": 5.0, "seed": 0}
    rep = train(a.arm, epochs=a.epochs, device=a.device, recipe=rc, tag=a.tag,
                order_seed=a.order_seed)
    print(json.dumps({k: rep[k] for k in ("tag", "best_epoch", "seconds",
                                         "active_parameters", "total_parameters")}))


def _cuda() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


if __name__ == "__main__":
    main()

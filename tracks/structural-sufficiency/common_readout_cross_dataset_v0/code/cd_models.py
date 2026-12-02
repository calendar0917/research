"""Common nonlinear readout + the two inherited local encoders.

The readout is the frozen ``CommonReader`` of ``common_readout_confirmation_v1``
(``common_readout_confirmation_v1/code/crc_models.py``), parameterised only in
``global_dim`` and ``n_out`` so that it can be attached to a different dataset.
Its computation is unchanged::

    q  = SiLU(Linear(128, 128)(h))
    s1 = graph_sum(h)                  m1 = s1 / n
    m2 = graph_sum(h * h) / n          sq = graph_sum(q)
    z  = cat([s1, m1, m2, sq, (g - mean)/scale, n, log1p(n)])
    y  = Linear(192, n_out)(Dropout(SiLU(Linear(z_dim, 192)(z))))

``n`` is the true atom count, ``g`` is the dataset's full Train-standardised
graph descriptor block, and ``h`` is the local state the historical encoder
produces.  For ZINC ``h`` is 64-d and is right-padded with zeros to 128 exactly
as the MolLipo L-COMMON arm did; no learned projection is introduced.

Each dataset keeps its own, untouched local encoder::

* PCBA: ``BSModel`` (LCRC-A Wide-2x) with ``build_model('W2', ..., seed=0)``;
* ZINC: ``LCRC`` arm ``A`` with ``build_model('A', norm, seed=0)`` including the
  masked-SSL ``atom_encoder`` / ``bond_encoder`` initialisation.

The historical prediction modules ``f``, ``rho`` and (PCBA) the four-head
attention ``readout`` are removed, not frozen and not bypassed: the new model
contains exactly one property readout.
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import cd_common as C


# ---------------------------------------------------------------------------
# the common readout
# ---------------------------------------------------------------------------


def _graph_counts(atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    return atom_batch.new_zeros(n_graphs, dtype=torch.float32).index_add_(
        0, atom_batch, torch.ones_like(atom_batch, dtype=torch.float32)
    )


def _sum_pool(values: torch.Tensor, atom_batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
    out = values.new_zeros((n_graphs, values.shape[1]))
    return out.index_add_(0, atom_batch, values)


class CommonReader(nn.Module):
    """Frozen common readout (same definition, dataset-parameterised widths)."""

    def __init__(
        self,
        *,
        global_dim: int,
        n_out: int,
        norm: Mapping[str, Any],
        dropout: float,
        common_width: int = C.COMMON_WIDTH,
        pred_hidden: int = C.PRED_HIDDEN,
    ) -> None:
        super().__init__()
        self.common_width = int(common_width)
        self.global_dim = int(global_dim)
        self.n_out = int(n_out)
        self.z_dim = C.z_dim(self.global_dim)
        self.dropout_p = float(dropout)
        self.q = nn.Linear(self.common_width, self.common_width)
        self.predictor = nn.Sequential(
            nn.Linear(self.z_dim, int(pred_hidden)),
            nn.SiLU(),
            nn.Dropout(self.dropout_p),
            nn.Linear(int(pred_hidden), self.n_out),
        )
        self.register_buffer(
            "global_mean", torch.as_tensor(norm["global_mean"], dtype=torch.float32)
        )
        self.register_buffer(
            "global_scale", torch.as_tensor(norm["global_scale"], dtype=torch.float32)
        )
        if tuple(self.global_mean.shape) != (self.global_dim,):
            raise RuntimeError(
                f"global_mean {tuple(self.global_mean.shape)} != {(self.global_dim,)}"
            )
        if tuple(self.global_scale.shape) != (self.global_dim,):
            raise RuntimeError("global_scale shape mismatch")

    # -- pieces ------------------------------------------------------------
    def z_global(self, batch: Mapping[str, Any]) -> torch.Tensor:
        g = batch["global"]
        if g.shape[1] != self.global_dim:
            raise RuntimeError(f"global block width {g.shape[1]} != {self.global_dim}")
        return (g - self.global_mean) / self.global_scale

    def parts(
        self,
        h: torch.Tensor,
        atom_batch: torch.Tensor,
        n_graphs: int,
        batch: Mapping[str, Any],
    ) -> dict[str, Any]:
        if h.shape[1] != self.common_width:
            raise RuntimeError(
                f"readout input width {h.shape[1]} != {self.common_width}"
            )
        n = _graph_counts(atom_batch, n_graphs)
        denom = n.clamp(min=1.0).unsqueeze(1)
        q = F.silu(self.q(h))
        s1 = _sum_pool(h, atom_batch, n_graphs)
        m1 = s1 / denom
        m2 = _sum_pool(h * h, atom_batch, n_graphs) / denom
        sq = _sum_pool(q, atom_batch, n_graphs)
        gz = self.z_global(batch)
        z = torch.cat(
            [s1, m1, m2, sq, gz, n.unsqueeze(1), torch.log1p(n).unsqueeze(1)], dim=1
        )
        if z.shape[1] != self.z_dim:
            raise RuntimeError(f"z width {z.shape[1]} != {self.z_dim}")
        pred = self.predictor(z)
        return {
            "pred": pred,
            "z": z,
            "q": q,
            "s1": s1,
            "m1": m1,
            "m2": m2,
            "sq": sq,
            "n": n,
            "global_z": gz,
            "h": h,
        }

    def forward(self, h: torch.Tensor, batch: Mapping[str, Any], n_graphs: int) -> torch.Tensor:
        return self.parts(h, batch["atom_batch"], int(n_graphs), batch)["pred"]


def pad_to_common(h: torch.Tensor, *, width: int = C.COMMON_WIDTH) -> torch.Tensor:
    """Right zero-pad a local state to the common width (no learned projection)."""
    if h.shape[1] == width:
        return h
    if h.shape[1] > width:
        raise RuntimeError(f"local state width {h.shape[1]} exceeds common width {width}")
    pad = torch.zeros((h.shape[0], width - h.shape[1]), dtype=h.dtype, device=h.device)
    return torch.cat([h, pad], dim=1)


def reference_predictions(
    reader: CommonReader,
    h: torch.Tensor,
    atom_batch: torch.Tensor,
    n_graphs: int,
    batch: Mapping[str, Any],
) -> torch.Tensor:
    """Independent per-graph reference of :meth:`CommonReader.forward`.

    Uses ``F.linear`` with the reader's own tensors and an explicit Python loop
    over graphs, so it shares no index_add / pooling code with the fast path.
    """
    g = batch["global"]
    q_w, q_b = reader.q.weight, reader.q.bias
    lin1, lin2 = reader.predictor[0], reader.predictor[3]
    counts = torch.bincount(atom_batch, minlength=n_graphs).tolist()
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + int(c))
    out = []
    for gi in range(int(n_graphs)):
        lo, hi = offsets[gi], offsets[gi + 1]
        hg = h[lo:hi]
        n = float(hg.shape[0])
        s1 = hg.sum(dim=0)
        m1 = s1 / max(n, 1.0)
        m2 = (hg * hg).sum(dim=0) / max(n, 1.0)
        sq = F.silu(F.linear(hg, q_w, q_b)).sum(dim=0)
        gz = (g[gi] - reader.global_mean) / reader.global_scale
        z = torch.cat(
            [
                s1,
                m1,
                m2,
                sq,
                gz,
                torch.tensor([n], dtype=hg.dtype, device=hg.device),
                torch.tensor([float(torch.log1p(torch.tensor(n)))], dtype=hg.dtype, device=hg.device),
            ]
        )
        hidden = F.silu(F.linear(z, lin1.weight, lin1.bias))
        out.append(F.linear(hidden, lin2.weight, lin2.bias))
    return torch.stack(out, dim=0)


# ---------------------------------------------------------------------------
# PCBA arm: inherited W2 encoder + common readout
# ---------------------------------------------------------------------------


class PCBACommonModel(nn.Module):
    """``encoder`` = historical W2 encode path, ``reader`` = common readout."""

    name = "PCBA-COMMON"

    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__()
        self.encoder = encoder
        self.reader = reader

    def encode_h(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """``(a, b, scal)`` encode + one local block + the encoder's own dropout."""
        _a, _b, _scal, h = self.encoder.encode_h(batch)
        return h

    def parts(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        h = self.encode_h(batch)
        parts = self.reader.parts(h, batch["atom_batch"], int(batch["n_graphs"]), batch)
        parts["local_h"] = h
        return parts

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return self.parts(batch)["pred"]


# ---------------------------------------------------------------------------
# ZINC arm: inherited LCRC-A encoder + common readout
# ---------------------------------------------------------------------------


class ZincCommonModel(nn.Module):
    """``encoder`` = historical LCRC-A ``_encode``, ``reader`` = common readout."""

    name = "ZINC-COMMON"

    def __init__(self, encoder: nn.Module, reader: CommonReader) -> None:
        super().__init__()
        self.encoder = encoder
        self.reader = reader

    def encode_local(self, batch: Mapping[str, Any]) -> torch.Tensor:
        _a, _b, h = self.encoder._encode(batch)
        return h

    def encode_h(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return pad_to_common(self.encode_local(batch))

    def parts(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        local = self.encode_local(batch)
        h = pad_to_common(local)
        parts = self.reader.parts(h, batch["atom_batch"], int(batch["n_graphs"]), batch)
        parts["local_h"] = local
        parts["h"] = h
        return parts

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        return self.parts(batch)["pred"].view(-1)


# ---------------------------------------------------------------------------
# builders
# ---------------------------------------------------------------------------


def build_reader(
    *,
    global_dim: int,
    n_out: int,
    norm: Mapping[str, Any],
    dropout: float,
    seed: int = 0,
) -> tuple[CommonReader, dict[str, Any]]:
    """Reader drawn on its own seed-``seed`` stream (PyTorch default init)."""
    before = torch.get_rng_state().clone()
    try:
        torch.manual_seed(int(seed))
        reader = CommonReader(
            global_dim=int(global_dim), n_out=int(n_out), norm=norm, dropout=float(dropout)
        )
    finally:
        torch.set_rng_state(before)
    if not torch.equal(before, torch.get_rng_state()):
        raise RuntimeError("reader initialisation leaked into the global torch RNG")
    audit = {
        "seed": int(seed),
        "init": "torch.manual_seed(seed) + nn.Linear default (isolated stream)",
        "global_widthdim": int(global_dim),
        "n_out": int(n_out),
        "z_dim": int(reader.z_dim),
        "common_width": int(reader.common_width),
        "predictor_hidden": int(reader.predictor[0].out_features),
        "dropout": float(reader.dropout_p),
        "parameters": int(sum(p.numel() for p in reader.parameters())),
        "state_sha256": C.state_fingerprint(reader.state_dict()),
        "global_rng_unchanged": True,
    }
    return reader, audit


def strip_pcba_predictors(encoder: nn.Module) -> dict[str, Any]:
    """Remove ``f``, ``rho`` and the attention ``readout`` from ``BSModel``."""
    removed = {}
    for name in ("f", "rho", "readout"):
        mod = getattr(encoder, name, None)
        if mod is None:
            raise RuntimeError(f"historical W2 has no module {name!r}; refusing to guess")
        removed[name] = {
            "parameters": int(sum(p.numel() for p in mod.parameters())),
            "class": type(mod).__name__,
        }
        delattr(encoder, name)
    return removed


def strip_zinc_predictors(encoder: nn.Module) -> dict[str, Any]:
    """Remove ``f`` and ``rho`` from ``LCRC``; never build a relation head."""
    removed = {}
    for name in ("f", "rho"):
        mod = getattr(encoder, name, None)
        if mod is None:
            raise RuntimeError(f"historical LCRC has no module {name!r}; refusing to guess")
        removed[name] = {
            "parameters": int(sum(p.numel() for p in mod.parameters())),
            "class": type(mod).__name__,
        }
        delattr(encoder, name)
    if getattr(encoder, "rel", None) is not None:
        raise RuntimeError("relation head present; this round forbids it")
    return removed


def _state_equal_on_cpu(
    current: Mapping[str, Any], historical: Mapping[str, Any]
) -> bool:
    """Every historical tensor that still exists must be bit-identical (on CPU)."""
    shared = [k for k in historical if k in current]
    if not shared:
        return False
    return all(
        torch.equal(
            current[k].detach().cpu(),
            historical[k].detach().cpu(),
        )
        for k in shared
    )


def _assert_no_prediction_parameters(model: nn.Module) -> None:
    bad = C.removed_prediction_keys(model)
    if bad:
        raise RuntimeError(f"removed prediction parameters still registered: {bad}")


def build_pcba_model(
    task: Any, *, seed: int = 0, device: str | torch.device = "cpu"
) -> tuple[PCBACommonModel, dict[str, Any]]:
    """Historical W2 (seed 0) encoder + common readout; nothing else."""
    if int(seed) != int(C.PCBA["seed"]):
        raise RuntimeError("PCBA arm is frozen to seed 0")
    w2, w2_audit = C.BM.build_model(
        "W2", task.spec, task.norm, C.PCBA["n_out"], seed=int(seed), device="cpu"
    )
    historical_state = {k: v.detach().clone() for k, v in w2.state_dict().items()}
    historical_parameters = int(sum(p.numel() for p in w2.parameters()))
    removed = strip_pcba_predictors(w2)
    _assert_no_prediction_parameters(w2)
    reader, reader_audit = build_reader(
        global_dim=int(C.PCBA["global_dim"]),
        n_out=int(C.PCBA["n_out"]),
        norm=task.norm,
        dropout=float(C.PCBA["reader_dropout"]),
        seed=int(seed),
    )
    model = PCBACommonModel(w2, reader).to(torch.device(device))
    breakdown = C.parameter_breakdown(model)
    expected = historical_parameters - sum(v["parameters"] for v in removed.values()) + reader_audit["parameters"]
    if breakdown["n_parameters"] != expected:
        raise RuntimeError(
            f"parameter bookkeeping mismatch {breakdown['n_parameters']} != {expected}"
        )
    audit = {
        "unit": C.PCBA["unit"],
        "encoder": C.PCBA["encoder"],
        "encoder_widths": C.PCBA["encoder_widths"],
        "historical_w2_parameters": historical_parameters,
        "historical_w2_state_sha256": C.state_fingerprint(historical_state),
        "historical_w2_width_audit_all_match": bool(w2_audit["width_audit"]["all_match"]),
        "removed_modules": removed,
        "removed_parameter_total": int(sum(v["parameters"] for v in removed.values())),
        "reader": reader_audit,
        "parameters": breakdown,
        "encoder_state_sha256": C.state_fingerprint(
            {k: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
        ),
        "encoder_state_matches_historical": _state_equal_on_cpu(
            {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")},
            historical_state,
        ),
        "one_property_readout": True,
        "removed_prediction_parameters_present": C.removed_prediction_keys(model),
        "local_dropout": float(model.encoder.drop.p),
        "added_local_dropout": False,
    }
    return model, audit


def build_zinc_model(
    norm: Mapping[str, Any], *, seed: int = 0, device: str | torch.device = "cpu"
) -> tuple[ZincCommonModel, dict[str, Any]]:
    """Historical LCRC-A (seed 0, SSL atom/bond init) + common readout."""
    if int(seed) != int(C.ZINC["seed"]):
        raise RuntimeError("ZINC arm is frozen to seed 0")
    encoder, encoder_info = C.LZM.build_model("A", norm, int(seed), "cpu")
    historical_state = {k: v.detach().clone() for k, v in encoder.state_dict().items()}
    historical_parameters = int(sum(p.numel() for p in encoder.parameters()))
    removed = strip_zinc_predictors(encoder)
    _assert_no_prediction_parameters(encoder)
    reader, reader_audit = build_reader(
        global_dim=int(C.ZINC["global_dim"]),
        n_out=int(C.ZINC["n_out"]),
        norm=norm,
        dropout=float(C.ZINC["reader_dropout"]),
        seed=int(seed),
    )
    model = ZincCommonModel(encoder, reader).to(torch.device(device))
    breakdown = C.parameter_breakdown(model)
    expected = historical_parameters - sum(v["parameters"] for v in removed.values()) + reader_audit["parameters"]
    if breakdown["n_parameters"] != expected:
        raise RuntimeError(
            f"parameter bookkeeping mismatch {breakdown['n_parameters']} != {expected}"
        )
    kept = {x[len("encoder."):] for x in model.state_dict() if x.startswith("encoder.")}
    audit = {
        "unit": C.ZINC["unit"],
        "encoder": C.ZINC["encoder"],
        "historical_lcrc_parameters": historical_parameters,
        "historical_lcrc_state_sha256": C.state_fingerprint(historical_state),
        "historical_lcrc_builder_parameters": int(encoder_info["parameters"]),
        "historical_ssl": encoder_info["ssl"],
        "removed_modules": removed,
        "removed_parameter_total": int(sum(v["parameters"] for v in removed.values())),
        "reader": reader_audit,
        "parameters": breakdown,
        "encoder_state_sha256": C.state_fingerprint(
            {k: v for k, v in model.state_dict().items() if k.startswith("encoder.")}
        ),
        "encoder_state_matches_historical": _state_equal_on_cpu(
            {k[len("encoder."):]: v for k, v in model.state_dict().items() if k.startswith("encoder.")},
            historical_state,
        ),
        "one_property_readout": True,
        "removed_prediction_parameters_present": C.removed_prediction_keys(model),
        "relation_head": None,
        "padding": "right zero-pad 64 -> 128 (no learned projection)",
        "local_width": 64,
        "common_width": C.COMMON_WIDTH,
        "dropout": 0.0,
    }
    return model, audit


def build_model(
    dataset: str, task_or_norm: Any, *, seed: int = 0, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    key = str(dataset).lower()
    if key == "pcba":
        return build_pcba_model(task_or_norm, seed=int(seed), device=device)
    if key == "zinc":
        return build_zinc_model(task_or_norm, seed=int(seed), device=device)
    raise KeyError(dataset)


# ---------------------------------------------------------------------------
# module-call audit (the round forbids re-using removed heads)
# ---------------------------------------------------------------------------


def count_module_calls(model: nn.Module, batch: Mapping[str, Any]) -> dict[str, int]:
    counters = {
        "atom_encoder": 0,
        "bond_encoder": 0,
        "local": 0,
        "reader.q": 0,
        "reader.predictor": 0,
    }
    enc = model.encoder
    targets = [
        ("atom_encoder", enc.atom_encoder),
        ("bond_encoder", enc.bond_encoder),
        ("local", enc.local),
        ("reader.q", model.reader.q),
        ("reader.predictor", model.reader.predictor),
    ]
    handles = []
    for name, module in targets:
        def _hook(_m, _inp, _out, key=name):
            counters[key] += 1

        handles.append(module.register_forward_hook(_hook))
    try:
        model.eval()
        with torch.inference_mode():
            model(batch)
    finally:
        for h in handles:
            h.remove()
    return counters


__all__ = [
    "CommonReader",
    "PCBACommonModel",
    "ZincCommonModel",
    "build_model",
    "build_pcba_model",
    "build_reader",
    "build_zinc_model",
    "count_module_calls",
    "pad_to_common",
    "reference_predictions",
    "strip_pcba_predictors",
    "strip_zinc_predictors",
]

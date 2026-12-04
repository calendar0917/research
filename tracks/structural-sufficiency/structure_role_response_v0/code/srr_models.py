"""Models for SRR-v0: the RAW GNN reference and the four dictionary arms.

The dictionary arms share exactly one local parameter matrix ``A in R^{P x 4}``
and the compact 14-dimensional SN-V head.  The RAW reference is the inherited
GX-EGO2 trunk (radius-2 RAW ego, width 128, root-only BatchNorm, physical-atom
shared dropout), an unbiased deterministic 128->4 projection and the original
CommonReader restricted to the SN-V blocks.  No attention, no recursion in the
dictionary arms, no teacher and no extra regulariser.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import srr_common as C

PRED_COLUMNS = np.asarray(
    list(range(0, 4)) + list(range(128, 132)) + list(range(256, 260)) + [554, 555],
    dtype=np.int64,
)
if PRED_COLUMNS.size != 14:
    raise RuntimeError("compact predictor column selection is not 14-wide")


def _ensure_paths() -> None:
    paths = [
        C.TRACK / "local_structure_computation_scope_diagnostic_v0" / "code",
        C.TRACK / "low_dimensional_readout_decomposition_v0" / "code",
        C.TRACK / "gx_ego2_output_rank_diagnostic_v0" / "code",
        C.TRACK / "structural_encoder_bottleneck_v0" / "code",
        C.TRACK / "common_readout_confirmation_v1" / "code",
        C.TRACK / "lcrc_cross_task_preparation_v1" / "code",
    ]
    for p in paths:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def _dummy_norm() -> dict[str, np.ndarray]:
    return {"global_mean": np.zeros(42, dtype=np.float32),
            "global_scale": np.ones(42, dtype=np.float32)}


# ---------------------------------------------------------------------------
# compact predictor
# ---------------------------------------------------------------------------


def build_compact_predictor(seed: int) -> nn.Sequential:
    """Extract the 14 activation columns of the seed-specific CommonReader."""
    _ensure_paths()
    import crc_models as CRM

    reader = CRM.build_reader(_dummy_norm(), int(seed))
    old = reader.predictor
    new = nn.Sequential(
        nn.Linear(14, C.PRED_HIDDEN),
        nn.SiLU(),
        nn.Dropout(C.DROPOUT),
        nn.Linear(C.PRED_HIDDEN, 1),
    )
    with torch.no_grad():
        new[0].weight.copy_(old[0].weight[:, PRED_COLUMNS])
        new[0].bias.copy_(old[0].bias)
        new[3].weight.copy_(old[3].weight)
        new[3].bias.copy_(old[3].bias)
    return new


def compact_predictor_equivalence(seed: int = 0, atol: float = 1e-6) -> dict[str, Any]:
    _ensure_paths()
    import crc_models as CRM

    reader = CRM.build_reader(_dummy_norm(), int(seed)).eval()
    compact = build_compact_predictor(seed).eval()
    torch.manual_seed(123)
    z = torch.randn(17, 556)
    z_masked = torch.zeros_like(z)
    z_masked[:, torch.as_tensor(PRED_COLUMNS)] = z[:, torch.as_tensor(PRED_COLUMNS)]
    z_compact = z[:, torch.as_tensor(PRED_COLUMNS)]
    with torch.no_grad():
        a = reader.predictor(z_masked).view(-1)
        b = compact(z_compact).view(-1)
    diff = float(torch.max(torch.abs(a - b)))
    return {"seed": int(seed), "max_abs_diff": diff, "passes": diff <= atol,
            "n_columns": int(PRED_COLUMNS.size), "columns": PRED_COLUMNS.tolist()}


# ---------------------------------------------------------------------------
# initialisation stream for A
# ---------------------------------------------------------------------------


def a_init(p: int, scale: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng([int(seed), 17])
    return rng.normal(0.0, float(scale), size=(int(p), C.K_RESPONSE)).astype(np.float32)


# ---------------------------------------------------------------------------
# dictionary response model
# ---------------------------------------------------------------------------


def _v_null_batch(cat_b: torch.Tensor, cat_corr: torch.Tensor,
                  cat_n: torch.Tensor, cat_graph: torch.Tensor,
                  a: torch.Tensor, n_atoms: torch.Tensor,
                  n_graphs: int) -> torch.Tensor:
    """Vectorised analytic de-organised second moment.

    cat_b (C, P), cat_corr (C, P) = cat_d - cat_b^2 / n_c,
    cat_n (C,), cat_graph (C,) maps each category record to its graph,
    a (P, K), n_atoms (B,).
    """
    inv = torch.where(cat_n > 0, 1.0 / cat_n.clamp(min=1.0),
                      torch.zeros_like(cat_n))                    # (C,)
    bca = cat_b @ a                                                # (C, K)
    term1 = bca.square() * inv.unsqueeze(-1)
    term2 = cat_corr @ a.square()
    val = term1 + term2
    out = torch.zeros((int(n_graphs), a.shape[1]), dtype=a.dtype, device=a.device)
    out.index_add_(0, cat_graph, val)
    return out / n_atoms.clamp(min=1).unsqueeze(-1)


class DictResponseModel(nn.Module):
    """Single local response matrix A + compact SN-V predictor."""

    def __init__(self, arm: str, p: int, a_init_value: np.ndarray,
                 predictor: nn.Module) -> None:
        super().__init__()
        if arm not in ("DICT-S", "DICT-V", "DICT-V-NULL"):
            raise KeyError(arm)
        self.arm = str(arm)
        self.p = int(p)
        self.a = nn.Parameter(torch.as_tensor(a_init_value, dtype=torch.float32))
        if tuple(self.a.shape) != (self.p, C.K_RESPONSE):
            raise RuntimeError("A shape mismatch")
        self.predictor = predictor

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        a = self.a
        n = batch["n"].to(a.device).float()
        if self.arm == "DICT-S":
            s = batch["b"].to(a.device) @ a
            m = s / n.unsqueeze(-1)
            v = torch.zeros_like(s)
        elif self.arm == "DICT-V":
            x = batch["x"].to(a.device)
            graph_of_atom = batch["atom_graph"].to(a.device)
            z = torch.sparse.mm(x, a)                       # (N_total, K)
            n_graphs = int(n.shape[0])
            s = torch.zeros((n_graphs, a.shape[1]), dtype=a.dtype, device=a.device)
            vs = torch.zeros_like(s)
            s.index_add_(0, graph_of_atom, z)
            vs.index_add_(0, graph_of_atom, z * z)
            v = vs / n.unsqueeze(-1)
            m = s / n.unsqueeze(-1)
        elif self.arm == "DICT-V-NULL":
            s = batch["b"].to(a.device) @ a
            m = s / n.unsqueeze(-1)
            v = _v_null_batch(batch["cat_b"].to(a.device), batch["cat_corr"].to(a.device),
                              batch["cat_n"].to(a.device), batch["cat_graph"].to(a.device),
                              a, n, int(n.shape[0]))
        else:  # pragma: no cover
            raise RuntimeError(self.arm)
        t = torch.stack([n, torch.log1p(n)], dim=1)
        inp = torch.cat([s, m, v, t], dim=1)
        if inp.shape[1] != 14:
            raise RuntimeError(f"compact readout width {inp.shape[1]} != 14")
        return self.predictor(inp).view(-1)


class CountModel(nn.Module):
    """Full role-count bag baseline (no four-dimensional response bottleneck)."""

    def __init__(self, p: int, mean: np.ndarray, scale: np.ndarray, seed: int) -> None:
        super().__init__()
        self.p = int(p)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("scale", torch.as_tensor(scale, dtype=torch.float32))
        torch.manual_seed(int(seed))
        self.head = nn.Sequential(
            nn.Linear(self.p + 2, C.PRED_HIDDEN),
            nn.SiLU(),
            nn.Dropout(C.DROPOUT),
            nn.Linear(C.PRED_HIDDEN, 1),
        )

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        b = batch["b"].to(self.mean.device)
        n = batch["n"].to(self.mean.device).float()
        raw = torch.cat([b / torch.sqrt(n.clamp(min=1)).unsqueeze(-1),
                         n.unsqueeze(-1), torch.log1p(n).unsqueeze(-1)], dim=1)
        z = (raw - self.mean.unsqueeze(0)) / self.scale.unsqueeze(0)
        return self.head(z).view(-1)


def count_input_statistics(train_b: np.ndarray, train_n: np.ndarray) -> dict[str, np.ndarray]:
    n = np.asarray(train_n, dtype=np.float64)
    raw = np.concatenate([
        np.asarray(train_b, dtype=np.float64) / np.sqrt(np.maximum(n, 1.0)).reshape(-1, 1),
        n.reshape(-1, 1), np.log1p(n).reshape(-1, 1),
    ], axis=1)
    mean = raw.mean(axis=0)
    scale = raw.std(axis=0)
    scale[scale == 0] = 1.0
    return {"mean": mean.astype(np.float32), "scale": scale.astype(np.float32),
            "raw": raw.astype(np.float32)}


# ---------------------------------------------------------------------------
# model reports
# ---------------------------------------------------------------------------


def parameter_report_dict(model: nn.Module) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    a_params = int(sum(p.numel() for n, p in named if n == "a"))
    pred = int(sum(p.numel() for n, p in named if n.startswith("predictor.")))
    head = int(sum(p.numel() for n, p in named if n.startswith("head.")))
    return {
        "n_parameters": total,
        "response_parameters": a_params,
        "predictor_parameters": pred,
        "head_parameters": head,
        "encoder_parameters": 0,
        "n_parameter_tensors": len(named),
        "parameter_shapes": {n: list(p.shape) for n, p in named},
        "arm": getattr(model, "arm", "DICT-COUNT"),
        "k": C.K_RESPONSE,
    }


def init_report_dict(model: nn.Module) -> dict[str, Any]:
    params = {k: v.detach().clone() for k, v in model.state_dict().items()
              if k in dict(model.named_parameters())}
    a = {k: v for k, v in params.items() if k == "a"}
    head = {k: v for k, v in params.items() if k != "a"}
    return {"parameter_state_sha256": C.sha256_state(params),
            "response_sha256": C.sha256_state(a),
            "head_sha256": C.sha256_state(head),
            "parameter_names": sorted(params)}


# ---------------------------------------------------------------------------
# RAW GNN reference
# ---------------------------------------------------------------------------


def build_raw_gnn(b, ego, seed: int):
    """The previous round's RAW-GNN with an explicit seed (no supervised init)."""
    _ensure_paths()
    import lscd_common as LC
    import lscd_models as LM
    import crc_models as CRM

    trunk = CRM.build_fixed_gx_trunk(b.spec, b.norm, int(seed))
    LC.GR.set_global_seeds(int(seed))
    reader = LC.LM.MaskedCommonReader(b.norm, LC.reader_mask("SN-V"))
    model = LM.ScopeArm(trunk, reader, ego, "RAW-GNN-V", "RAW", 2)
    return model


def raw_gnn_report(model) -> dict[str, Any]:
    named = list(model.named_parameters())
    total = int(sum(p.numel() for _, p in named))
    enc = int(sum(p.numel() for n, p in named if n.startswith("encoder.")))
    reader = int(sum(p.numel() for n, p in named if n.startswith("reader.")))
    bottleneck = int(sum(p.numel() for n, p in named if n.startswith("bottleneck.")))
    node = model.node_input_mask.detach().cpu().numpy()
    edge = model.edge_input_mask.detach().cpu().numpy()
    block = model.reader.block_mask.detach().cpu().numpy()
    return {
        "n_parameters": total,
        "encoder_parameters": enc,
        "response_parameters": bottleneck,
        "predictor_parameters": reader,
        "k": int(model.k),
        "radius": int(model.radius),
        "input_mode": model.input_mode,
        "node_enabled": int(node.sum()),
        "edge_enabled": int(edge.sum()),
        "node_width": int(node.size),
        "edge_width": int(edge.size),
        "reader_enabled_columns": int(block.sum()),
        "reader_enabled_blocks": [name for name in ("sum", "mean", "second_moment",
                                                    "learned_pooling", "global", "size")
                                  if block[_block_slice(name)].all()],
        "global_enabled": bool(block[_block_slice("global")].any()),
        "learned_pooling_enabled": bool(block[_block_slice("learned_pooling")].any()),
        "node_mask_sha256": C.sha256_array(node.astype(np.uint8)),
        "edge_mask_sha256": C.sha256_array(edge.astype(np.uint8)),
        "reader_mask_sha256": C.sha256_array(block.astype(np.uint8)),
    }


def _block_slice(name: str) -> slice:
    blocks = {"sum": (0, 128), "mean": (128, 256), "second_moment": (256, 384),
              "learned_pooling": (384, 512), "global": (512, 554), "size": (554, 556)}
    return slice(*blocks[name])


# ---------------------------------------------------------------------------
# lightweight GNN checks (bundle-free parts + optional replay)
# ---------------------------------------------------------------------------


def gnn_core_checks() -> dict[str, Any]:
    import json

    _ensure_paths()
    import lscd_common as LC
    import lscd_models as LM
    import crc_models as CRM
    import lscd_ego as LE
    import numpy as np

    out: dict[str, Any] = {"checks": {}, "passes": True}

    def add(name: str, value: Any, ok: bool) -> None:
        out["checks"][name] = {"value": value, "passes": bool(ok)}
        if not ok:
            out["passes"] = False

    compact = compact_predictor_equivalence(0)
    add("compact_predictor_equivalence", compact, compact["passes"])

    try:
        b = LC.bundle()
        ego = LE.build_geometry_index(b, 2)
        model = build_raw_gnn(b, ego, 1)
        report = raw_gnn_report(model)
        add("raw_input_widths", {"node": report["node_enabled"],
                                 "edge": report["edge_enabled"]},
            report["node_enabled"] == 28 and report["edge_enabled"] == 5)
        add("raw_no_global_no_q", {
            "global_enabled": report["global_enabled"],
            "learned_pooling_enabled": report["learned_pooling_enabled"],
            "reader_blocks": report["reader_enabled_blocks"]},
            (not report["global_enabled"]) and (not report["learned_pooling_enabled"])
            and set(report["reader_enabled_blocks"]) == {"sum", "mean", "second_moment", "size"})
        add("raw_k_radius", {"k": report["k"], "radius": report["radius"]},
            report["k"] == 4 and report["radius"] == 2)
        add("raw_widths", {"n_layers": len(model.encoder.convs),
                           "width": int(model.encoder.convs[0].nn[2].weight.shape[0])},
            len(model.encoder.convs) == 5
            and int(model.encoder.convs[0].nn[2].weight.shape[0]) == 128)
        add("raw_parameter_count", report["n_parameters"], report["n_parameters"] == 464646)
        # eval root state independent of batch composition
        rows = LC.SD.eval_order(b, "valid")[0]
        model.eval()
        device = next(model.parameters()).device
        with torch.no_grad():
            b1 = LC.ST._to_device(LC.SD.collate(b, "valid", rows[[0]]), device)
            p1 = model(b1).detach().cpu().numpy().reshape(-1)
            b2 = LC.ST._to_device(LC.SD.collate(b, "valid", rows[[0, 1]]), device)
            p2 = model(b2).detach().cpu().numpy().reshape(-1)
        diff = float(abs(p1[0] - p2[0]))
        add("eval_batch_independence", diff, diff <= 1e-6)
        # historical RAW-s1 checkpoint replay with the inherited definition
        prev = C.TRACK / "local_structure_computation_scope_diagnostic_v0" / "results" / "RAW-s1"
        if (prev / "checkpoint_final.pt").is_file():
            ckpt = torch.load(prev / "checkpoint_final.pt", map_location="cpu", weights_only=False)
            model.load_state_dict({k: v.clone() for k, v in ckpt["model_state"].items()}, strict=True)
            model.to(device)
            outv = LC.ST.evaluate(model, b, "valid", device)
            with np.load(prev / "final_predictions.npz", allow_pickle=False) as handle:
                stored = np.asarray(handle["valid_pred_raw"])
            diff = float(np.max(np.abs(outv["pred_raw"] - stored)))
            add("historical_raw_replay", {"max_abs_diff": diff,
                                           "rmse": outv["rmse_raw"]}, diff <= 1e-4)
        else:
            add("historical_raw_replay", "checkpoint missing", True)
    except Exception as exc:  # pragma: no cover
        add("raw_reference_checks", f"{type(exc).__name__}: {exc}", False)
    return {"passes": bool(out["passes"]), "detail": out}

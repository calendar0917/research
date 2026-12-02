"""FIXED1 with a nonlinear conditional response to the receiver's fixed h0.

For every block ``l`` (both blocks) the original FIXED1 message is

    z_source = LN_l(h0)                         # fixed source states
    s        = z_source[src] + edge_msg
    p        = SiLU(s)                          # FIXED1
    m[i]     = sum_j p[j -> i]                  # scatter_sum

This screen replaces only the per-edge response by

    t        = 0.5 * z_source[dst]              # receiver state, from fixed h0
    p        = SiLU(s + t) - SiLU(t)

leaving the target update path untouched:

    z_target = LN_l(h_current)                  # block 1: h0, block 2: h1
    h_next   = h_current + FFN_l(z_target, m)

No parameter is added, no extra branch/feature/attention/loss is introduced.
``force_t_zero=True`` is the exact FIXED1 limit (used by the equivalence check).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

import scr_common as C
import ds_common as D
import ds_model as M


# ---------------------------------------------------------------------------
# conditional response
# ---------------------------------------------------------------------------


def pointwise_response(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """``SiLU(s + t) - SiLU(t)``.  Zero when ``s == 0``."""
    return F.silu(s + t) - F.silu(t)


def edge_response(
    z_source: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_msg: torch.Tensor,
    *,
    scale: float = C.COND_SCALE,
    force_zero: bool = False,
) -> torch.Tensor:
    """Per-directed-edge response for the fixed source and receiver states."""
    s = z_source.index_select(0, src) + edge_msg
    if force_zero or float(scale) == 0.0:
        # Exact FIXED1 message; avoids any +0.0 / -0.0 subtlety.
        return F.silu(s)
    t = float(scale) * z_source.index_select(0, dst)
    return pointwise_response(s, t)


def aggregate_conditional(
    z_source: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_msg: torch.Tensor,
    *,
    scale: float = C.COND_SCALE,
    force_zero: bool = False,
) -> torch.Tensor:
    """``m[i] = sum_{j->i} response(j, i)`` over real directed bonds."""
    if src.numel() == 0:
        return torch.zeros_like(z_source)
    p = edge_response(z_source, src, dst, edge_msg, scale=scale, force_zero=force_zero)
    return torch.zeros_like(z_source).index_add_(0, dst, p)


# ---------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------


class CRModel(M.DSModel):
    """The frozen FIXED1 graph with a conditional response in both blocks."""

    def __init__(
        self,
        spec: Any,
        norm: Mapping[str, Any],
        n_out: int,
        cfg: Mapping[str, Any],
        *,
        cond_scale: float = C.COND_SCALE,
        n_layers: int = 2,
        block_hidden: int = 256,
    ):
        # ``arm="FIXED1"`` keeps the inherited DSModel construction/audit path;
        # both computation stages are overridden below.
        super().__init__(
            spec, norm, int(n_out), dict(cfg), arm="FIXED1", n_layers=int(n_layers),
            block_hidden=int(block_hidden),
        )
        if int(n_layers) != 2 or int(block_hidden) != 2 * int(self.cfg["width"]):
            raise ValueError("this round inherits exactly two FIXED1 blocks")
        self.cond_scale = float(cond_scale)
        self.force_t_zero = False

    # -- the two blocks -----------------------------------------------------

    def stage1(
        self,
        h0: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_msg: torch.Tensor,
        *,
        arm: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        blk1 = self.blocks[0]
        z1 = blk1.norm(h0)
        m1 = aggregate_conditional(
            z1, src, dst, edge_msg, scale=self.cond_scale, force_zero=self.force_t_zero
        )
        return h0 + M._apply_ffn(blk1, z1, m1), m1

    def stage2(
        self,
        h1: torch.Tensor,
        h0: torch.Tensor,
        src: torch.Tensor,
        dst: torch.Tensor,
        edge_msg: torch.Tensor,
        *,
        arm: str | None = None,
        gamma: float | None = None,
        c_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        blk2 = self.blocks[1]
        z_target = blk2.norm(h1)
        z_source = blk2.norm(h0)
        m2 = aggregate_conditional(
            z_source, src, dst, edge_msg, scale=self.cond_scale, force_zero=self.force_t_zero
        )
        h2 = h1 + M._apply_ffn(blk2, z_target, m2)
        info = {
            "arm": "COND",
            "cond_scale": float(self.cond_scale) if not self.force_t_zero else 0.0,
            "force_t_zero": bool(self.force_t_zero),
            "layer2_reads": (
                "h0 of the real 1-hop neighbours + h0[dst] conditioning; never h1[j]"
            ),
            "m2": m2,
        }
        return h2, m2, info


# ---------------------------------------------------------------------------
# construction: bit-for-bit the historical FIXED1 seed-0 initialisation
# ---------------------------------------------------------------------------


def build_cr_model(
    spec: Any,
    norm: Mapping[str, Any],
    n_out: int,
    *,
    seed: int = C.SEED,
    device: torch.device | str = "cpu",
    zero_residual: bool = True,
    verify: bool = True,
    cond_scale: float = C.COND_SCALE,
    strict_init_fingerprint: bool | None = None,
) -> tuple[CRModel, dict[str, Any]]:
    """Build the arm from the frozen W2 constructor state of ``seed``.

    This is ``ds_model.build_ds_model`` with only the class swapped: the W2 part
    comes from ``bs_model.build_model``, the new modules are constructed inside a
    forked RNG and filled by the historical private generator
    (``seed * 1_000_003 + 17``), and both ``fc2`` outputs are zeroed.
    """
    cfg = dict(D.BC.config_for_scale(2))
    reference, ref_audit = D.BM.build_model(
        "W2", spec, norm, int(n_out), seed=int(seed), device="cpu", verify_parameters=True
    )
    rng_after_w2 = torch.get_rng_state().clone()
    with torch.random.fork_rng(devices=[]):
        model = CRModel(spec, norm, int(n_out), cfg, cond_scale=cond_scale)
    if not torch.equal(rng_after_w2, torch.get_rng_state()):
        raise RuntimeError("CRModel construction advanced the global torch RNG")
    load = model.load_state_dict(reference.state_dict(), strict=False)
    expected_missing = {k for k in model.state_dict() if D.is_new_parameter(k)}
    if set(load.missing_keys) != expected_missing or load.unexpected_keys:
        raise RuntimeError(f"W2 state load mismatch: {sorted(load.missing_keys)}")
    base_before = D.state_fingerprint(D.trunk_subset(model.state_dict()))
    init_audit = D.initialize_dynamic_modules(model, seed=int(seed), zero_residual=bool(zero_residual))
    base_after = D.state_fingerprint(D.trunk_subset(model.state_dict()))
    if base_before != base_after:
        raise RuntimeError("new-module initialisation changed the W2 part of the state")
    model.to(torch.device(device))
    audit = D.parameter_audit(model)
    if verify and not audit["all_match"]:
        raise RuntimeError(f"parameter audit failed for COND: {audit['checks']}")
    ref_state = {k: v.detach().cpu() for k, v in reference.state_dict().items()}
    ours = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    base_equal = D.compare_states(D.state_subset(ours, new=False), ref_state)
    if verify and not base_equal["all_equal"]:
        raise RuntimeError(f"W2 part is not bitwise identical to the W2 constructor: {base_equal}")
    initial_fp = D.state_fingerprint(D.state_cpu(model))
    out = {
        "arm": C.ARM,
        "role": "FIXED1 with a nonlinear conditional response to the receiver's fixed h0 state",
        "access_class": "fixed_source_one_hop_conditional",
        "seed": int(seed),
        "widths": dict(cfg),
        "parameters": audit,
        "w2_reference_parameters": int(ref_audit["total_parameters"]),
        "w2_part_bitwise_equal_reference": base_equal,
        "w2_trunk_init_fingerprint": base_before,
        "w2_trunk_fingerprint_matches_recorded_w2_seed0": base_before
        == D.W2_SEED0["trunk_init_fingerprint"],
        "base_state_sha256": base_before,
        "new_state_sha256": D.state_fingerprint(D.state_subset(model.state_dict(), new=True)),
        "initial_state_sha256": initial_fp,
        "initial_state_matches_historical_FIXED1_seed0": initial_fp
        == C.HIST_INITIAL_STATE_SHA256,
        "base_state_matches_historical_FIXED1_seed0": base_before == C.HIST_BASE_STATE_SHA256,
        "new_state_matches_historical_FIXED1_seed0": D.state_fingerprint(
            D.state_subset(model.state_dict(), new=True)
        )
        == C.HIST_NEW_STATE_SHA256,
        "init": init_audit,
        "cond_scale": float(cond_scale),
        "formula": "z_source=LN_l(h0); t=0.5*z_source[dst]; p=SiLU(z_source[src]+edge_msg+t)-SiLU(t); m=scatter_sum(p,dst); z_target=LN_l(h_current); h_next=h_current+FFN_l(z_target,m)",
        "n_state_tensors": len(model.state_dict()),
        "device": str(device),
    }
    strict = strict_init_fingerprint
    if strict is None:
        strict = bool(verify)
    if strict and int(seed) == 0 and initial_fp != C.HIST_INITIAL_STATE_SHA256:
        raise RuntimeError(
            f"initial state {initial_fp} != historical FIXED1 seed-0 {C.HIST_INITIAL_STATE_SHA256}"
        )
    return model, out


def set_options(model: CRModel, *, cond_scale: float, force_t_zero: bool = False) -> CRModel:
    if not isinstance(model, CRModel):
        raise TypeError("expected a CRModel")
    model.cond_scale = float(cond_scale)
    model.force_t_zero = bool(force_t_zero)
    return model


__all__ = [
    "CRModel",
    "aggregate_conditional",
    "build_cr_model",
    "edge_response",
    "pointwise_response",
    "set_options",
]

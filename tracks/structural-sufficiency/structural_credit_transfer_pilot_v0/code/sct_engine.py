"""Gradient / prediction engine for the routed carrier.

Everything the intervention and the engineering gates need:

* ``donor_grad``  -- raw-y L1 gradient over the whole donor set ``D`` (optionally
  in microbatches, weighted by sample count so the result is the full-batch
  gradient),
* ``predict_rows`` -- forward predictions for a row set, with or without a
  routing mask,
* ``mae``.

No optimiser state, no momentum, no weight decay: the intervention applies
``theta <- theta - delta * g / ||g||`` itself (PROTOCOL §8).
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

import sct_common as S
import sct_model as SM


def _to_device(batch, device):
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def chunks(seq: np.ndarray, size: int) -> Iterable[np.ndarray]:
    for s in range(0, len(seq), max(int(size), 1)):
        yield seq[s:s + int(size)]


def batch_and_mask(model, cache, maskbook, rows, arm, chunk, device):
    batch = _to_device(S.LD.collate(cache, chunk), device)
    mask = None
    if maskbook is not None and arm is not None:
        off = batch["atom_off"].detach().cpu().numpy().astype(np.int64)
        mask = maskbook.mask_for_batch(chunk, arm, off, int(batch["atom_feat"].shape[0]),
                                       device=batch["atom_feat"].device,
                                       dtype=batch["atom_feat"].dtype)
    return batch, mask


def donor_grad(model, cache, maskbook, rows, y, arm, *, names=None, micro=None, device="cuda:0",
               loss_scale: float = 1.0, keep_names: bool = False):
    """Full-``D`` gradient of the raw-y L1 loss under one routing arm.

    ``names`` selects which parameter tensors receive gradient (all parameters
    that require grad otherwise).  The loss is the mean over all donors, so
    splitting ``rows`` into microbatches and weighting each chunk by its row
    share reproduces the full-batch gradient (G7).
    """
    rows = np.asarray(rows, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    model.zero_grad(set_to_none=True)
    micro = len(rows) if micro is None else int(micro)
    total = float(len(rows))
    for chunk in chunks(rows, micro):
        batch, mask = batch_and_mask(model, cache, maskbook, rows, arm, chunk, device)
        pred = SM.forward_routed(model, batch, mask)
        yc = torch.as_tensor(y[np.searchsorted(rows, chunk)], dtype=torch.float32, device=pred.device)
        loss = F.l1_loss(pred.view(-1), yc.view(-1)) * (len(chunk) / total) * float(loss_scale)
        loss.backward()
    if names is None:
        names = [n for n, p in model.named_parameters() if p.requires_grad]
    vec = SM.flat_grad(model, names, model)
    return (vec, names) if keep_names else vec


def loss_only(model, cache, maskbook, rows, y, arm, *, micro=None, device="cuda:0") -> float:
    rows = np.asarray(rows, dtype=np.int64)
    y = np.asarray(y, dtype=np.float64)
    total, acc = float(len(rows)), 0.0
    with torch.no_grad():
        model.eval()
        for chunk in chunks(rows, len(rows) if micro is None else int(micro)):
            batch, mask = batch_and_mask(model, cache, maskbook, rows, arm, chunk, device)
            pred = SM.forward_routed(model, batch, mask)
            yc = torch.as_tensor(y[np.searchsorted(rows, chunk)], dtype=torch.float32, device=pred.device)
            acc += float((pred.view(-1) - yc.view(-1)).abs().sum()) * (len(chunk) / total)
        model.train()
    return acc / max(total, 1.0)


@torch.no_grad()
def predict_rows(model, cache, rows, *, maskbook=None, arm=None, device="cuda:0",
                 batch_size: int = 512) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.int64)
    model.eval()
    out = []
    with S.isolated_rng():
        for chunk in chunks(rows, batch_size):
            batch, mask = batch_and_mask(model, cache, maskbook, rows, arm, chunk, device)
            out.append(SM.forward_routed(model, batch, mask).detach().float().cpu().numpy().reshape(-1))
    return np.concatenate(out, 0) if out else np.zeros(0, np.float32)


def mae(pred, y) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    return float(np.mean(np.abs(pred - y))) if y.size else float("nan")


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(a.norm())
    nb = float(b.norm())
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return float(torch.dot(a, b) / (na * nb))


__all__ = ["donor_grad", "loss_only", "predict_rows", "mae", "cosine", "chunks", "batch_and_mask"]

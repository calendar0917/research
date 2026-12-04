"""LINEAR and MLP diagnostic probes on the frozen 1,018-dim role counts X.

Both probes predict the four-dim teacher response only and are supervised only
by Train teacher responses (per-channel standardised).  MolLipo labels are used
exclusively for the final descriptive whole-graph evaluation.

* LINEAR is an unregularised least-squares fit of ``zhat = X A + b`` solved from
  the exact normal equations with a symmetric eigendecomposition (stable,
  rank-revealing, no ridge coefficient search).
* MLP is the fixed diagnostic ``1018 -> 128 -> SiLU -> 4`` with Train per-column
  RMS normalisation of X and the frozen 30-epoch recipe.
"""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np
import scipy.sparse as sp

import sso_common as C


def csr_matrix(srr: Mapping[str, np.ndarray], split: str) -> sp.csr_matrix:
    ptr = np.asarray(srr[f"{split}_x_csr_ptr"], dtype=np.int64)
    col = np.asarray(srr[f"{split}_x_csr_col"], dtype=np.int64)
    val = np.asarray(srr[f"{split}_x_csr_val"], dtype=np.float64)
    n_rows = int(ptr.size - 1)
    return sp.csr_matrix((val, col, ptr), shape=(n_rows, C.ROLE_COUNT_DIM))


def rms_scale(srr: Mapping[str, np.ndarray], split: str = "train") -> np.ndarray:
    """Per-column Train RMS used as a fixed input scale (zero columns -> 1)."""
    x = csr_matrix(srr, split)
    mean_square = np.asarray(x.multiply(x).mean(axis=0)).reshape(-1)
    scale = np.sqrt(mean_square.astype(np.float64))
    scale[scale <= 0] = 1.0
    return scale


def linear_solve(srr: Mapping[str, np.ndarray], target_std: np.ndarray,
                 *, chunk: int = 4096) -> dict[str, Any]:
    """Unregularised least squares ``zhat = X A + b`` on standardised targets."""
    t0 = time.perf_counter()
    x = csr_matrix(srr, "train").tocsc()
    target = np.asarray(target_std, dtype=np.float64)
    n, p = x.shape
    if target.shape != (n, C.K_RESPONSE):
        raise RuntimeError("target shape does not match X")
    xtx = np.zeros((p + 1, p + 1), dtype=np.float64)
    xty = np.zeros((p + 1, C.K_RESPONSE), dtype=np.float64)
    for start in range(0, n, int(chunk)):
        stop = min(n, start + int(chunk))
        block = x[start:stop].toarray()
        aug = np.concatenate([block, np.ones((stop - start, 1))], axis=1)
        xtx += aug.T @ aug
        xty += aug.T @ target[start:stop]
    eigvals, eigvecs = np.linalg.eigh(xtx)
    largest = float(eigvals.max())
    tol = largest * max(xtx.shape) * np.finfo(np.float64).eps
    keep = eigvals > tol
    rank = int(keep.sum())
    coeff = (eigvecs[:, keep] / eigvals[keep]) @ (eigvecs[:, keep].T @ xty)
    a = coeff[:p]
    b = coeff[p]
    residual = xtx @ coeff - xty
    orthogonality = float(np.linalg.norm(residual))
    relative = orthogonality / max(float(np.linalg.norm(xty)), 1e-30)
    # explicit stationarity residual X^T (X A + b - Z)
    pred = x @ a + b
    stat = x.T @ (pred - target)
    out = {
        "solve": "symmetric eigendecomposition of the exact normal equations",
        "n_rows": int(n), "n_columns": int(p), "augmented_columns": int(p + 1),
        "rank": rank, "rank_deficient": bool(rank < p + 1),
        "eigenvalue_max": largest,
        "eigenvalue_min_kept": float(eigvals[keep].min()) if rank else None,
        "condition_number": float(largest / eigvals[keep].min()) if rank else None,
        "eigenvalue_tolerance": float(tol),
        "normal_equation_residual_norm": orthogonality,
        "normal_equation_relative_residual": relative,
        "stationarity_residual_norm": float(np.linalg.norm(stat)),
        "converged": bool(relative <= 1e-10),
        "A": a.astype(np.float64), "b": b.astype(np.float64),
        "seconds": time.perf_counter() - t0,
    }
    return out


def predict_linear(srr: Mapping[str, np.ndarray], probe: Mapping[str, Any],
                   split: str) -> np.ndarray:
    x = csr_matrix(srr, split)
    return (x @ probe["A"] + probe["b"]).astype(np.float32)


class MLP:
    """Fixed single-hidden-layer probe ``1018 -> 128 -> SiLU -> 4``."""

    def __init__(self, scale: np.ndarray, device, *, width: int = C.MLP_WIDTH,
                 seed: int = C.SEED):
        import torch
        from torch import nn

        torch.manual_seed(int(seed))
        self.model = nn.Sequential(
            nn.Linear(C.ROLE_COUNT_DIM, int(width)),
            nn.SiLU(),
            nn.Linear(int(width), C.K_RESPONSE),
        ).to(device)
        self.scale = torch.as_tensor(
            np.asarray(scale, dtype=np.float32)[None, :], device=device)
        self.device = device

    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def forward_dense(self, x):
        return self.model(x / self.scale)

    def batches(self, srr: Mapping[str, np.ndarray], split: str):
        x = np.asarray(srr[f"{split}_x"], dtype=np.float32)
        return x

    def predict(self, srr: Mapping[str, np.ndarray], split: str,
                *, chunk: int = 8192) -> np.ndarray:
        import torch

        x = self.batches(srr, split)
        out = np.zeros((x.shape[0], C.K_RESPONSE), dtype=np.float32)
        self.model.eval()
        with torch.no_grad():
            for start in range(0, x.shape[0], int(chunk)):
                stop = min(x.shape[0], start + int(chunk))
                block = torch.as_tensor(x[start:stop], dtype=torch.float32,
                                        device=self.device)
                out[start:stop] = self.forward_dense(block).cpu().numpy()
        return out


def train_mlp(srr: Mapping[str, np.ndarray], z_std: Mapping[str, np.ndarray],
              device, *, epochs: int = C.EPOCHS, batch: int = C.ROOT_BATCH,
              seed: int = C.SEED, scale: np.ndarray | None = None,
              log_every: int = 5, save_state: bool = True) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    t0 = time.perf_counter()
    if scale is None:
        scale = rms_scale(srr)
    model = MLP(scale, device, seed=seed)
    init_sha = C.sha256_state({name: value.detach().clone()
                               for name, value in model.model.state_dict().items()})
    params = model.n_parameters()
    optimizer = torch.optim.AdamW(model.model.parameters(), lr=C.LR,
                                  betas=tuple(C.ADAM_BETAS), eps=C.ADAM_EPS,
                                  weight_decay=C.WEIGHT_DECAY)
    rng = np.random.default_rng(int(seed))
    x_train = model.batches(srr, "train")
    n_train = int(x_train.shape[0])
    t_train = np.asarray(z_std["train"], dtype=np.float32)
    t_valid = np.asarray(z_std["valid"], dtype=np.float32)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, int(epochs) + 1):
        t_epoch = time.perf_counter()
        model.model.train()
        order = rng.permutation(n_train)
        grad_max = 0.0
        finite = True
        for start in range(0, n_train, int(batch)):
            chunk = order[start:start + int(batch)]
            xb = torch.as_tensor(x_train[chunk], dtype=torch.float32, device=device)
            yb = torch.as_tensor(t_train[chunk], dtype=torch.float32, device=device)
            optimizer.zero_grad(set_to_none=True)
            pred = model.forward_dense(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.model.parameters(), C.GRAD_CLIP))
            optimizer.step()
            grad_max = max(grad_max, gn)
            if not torch.isfinite(pred).all() or not np.isfinite(loss.item()):
                finite = False
        pred_train = model.predict(srr, "train")
        pred_valid = model.predict(srr, "valid")
        mse_train = float(np.mean((pred_train.astype(np.float64) - t_train) ** 2))
        mse_valid = float(np.mean((pred_valid.astype(np.float64) - t_valid) ** 2))
        curve.append({"epoch": epoch, "train_mse_std": mse_train,
                      "valid_mse_std": mse_valid, "grad_norm_max": grad_max,
                      "finite": bool(finite and np.isfinite([mse_train, mse_valid]).all()),
                      "epoch_seconds": time.perf_counter() - t_epoch})
        if not curve[-1]["finite"]:
            raise RuntimeError("MLP produced a non-finite value")
        if log_every and (epoch % log_every == 0 or epoch == 1):
            C.log(f"MLP s{seed}: epoch {epoch} train {mse_train:.5f} "
                  f"valid {mse_valid:.5f} {curve[-1]['epoch_seconds']:.2f}s")
    out = {
        "arm": "MLP", "seed": int(seed), "epochs": int(epochs),
        "batch": int(batch), "lr": C.LR, "weight_decay": C.WEIGHT_DECAY,
        "grad_clip": C.GRAD_CLIP, "n_parameters": params,
        "input": "1018-dim role counts, Train per-column RMS scale, zero column -> 1",
        "hidden": C.MLP_WIDTH, "activation": "SiLU", "dropout": 0.0,
        "target": "teacher four-dim response, Train per-channel standardised",
        "curve": curve, "seconds": time.perf_counter() - t0,
        "scale_sha256": C.sha256_array(np.asarray(scale, dtype=np.float32)),
        "scale": np.asarray(scale, dtype=np.float64).tolist(),
        "grad_norm_max": float(max(r["grad_norm_max"] for r in curve)),
        "finite": bool(all(r["finite"] for r in curve)),
        "final": {"epoch": curve[-1]["epoch"],
                  "train_mse_std": curve[-1]["train_mse_std"],
                  "valid_mse_std": curve[-1]["valid_mse_std"]},
        "pred_train_std": model.predict(srr, "train"),
        "pred_valid_std": model.predict(srr, "valid"),
    }
    if save_state:
        out["state"] = {name: value.detach().cpu().numpy()
                        for name, value in model.model.state_dict().items()}
        out["state_sha256"] = C.sha256_state(
            {name: value for name, value in model.model.state_dict().items()})
    return out

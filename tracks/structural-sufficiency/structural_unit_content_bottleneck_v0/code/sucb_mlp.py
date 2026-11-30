"""Phase A — two direct-count MLP readers on FROZEN-INV (GPU).

A-INV-MEAN: n_s / N_G, no size features.
A-INV-NORM: [P-COUNT size(2) | n_s / sqrt(N_G)].
A-ALL-NORM: same as A-INV-NORM on ALL-SEEN-INV (conditional Phase B extra).

The reader is exactly the pre-registered ReLU/dropout MLP; training reuses the
LSCF-v0 unified loop (same recipe, batch order, target scaler, checkpoint rule).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn

import sucb_common as U
import lscf_common as L
import lscf_train as T


class ReLUMlp(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 1,
                 dropout: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(int(in_dim), int(hidden))
        self.fc2 = nn.Linear(int(hidden), int(hidden))
        self.fc3 = nn.Linear(int(hidden), int(out_dim))
        self.dropout = float(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = Fn.dropout(Fn.relu(self.fc1(x)), p=self.dropout, training=self.training)
        x = Fn.dropout(Fn.relu(self.fc2(x)), p=self.dropout, training=self.training)
        return self.fc3(x)


class DenseArm:
    kind = "dense_inventory"

    def __init__(self, design: np.ndarray, info: dict, device: str) -> None:
        self.X = np.ascontiguousarray(design, dtype=np.float32)
        self.device = device
        self.clip = float(L.RECIPE["gradient_clip"])
        torch.manual_seed(U.SEED)
        np.random.seed(U.SEED)
        self.model = ReLUMlp(self.X.shape[1]).to(device)
        self.Xt = torch.from_numpy(self.X).to(device)
        self.n_total = int(sum(p.numel() for p in self.model.parameters()))
        self.ledger = {"total": self.n_total, "input_dim": int(self.X.shape[1]),
                       **info}
        self.opt = torch.optim.AdamW(self.model.parameters(),
                                     lr=float(L.RECIPE["peak_lr"]),
                                     weight_decay=float(L.RECIPE["weight_decay"]))

    def step(self, rows_local: np.ndarray, yz: np.ndarray, lr: float) -> tuple[float, float]:
        self.model.train()
        for g in self.opt.param_groups:
            g["lr"] = lr
        idx = torch.from_numpy(np.asarray(rows_local, np.int64)).to(self.device)
        tgt = torch.from_numpy(np.asarray(yz, np.float32)).to(self.device)
        self.opt.zero_grad(set_to_none=True)
        out = self.model(self.Xt[idx]).view(-1)
        loss = torch.mean((out - tgt) ** 2)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.opt.step()
        return float(loss.detach()), float(gn)

    @torch.no_grad()
    def predict(self, rows_local: np.ndarray, batch: int = 512) -> np.ndarray:
        self.model.eval()
        rows_local = np.asarray(rows_local, np.int64)
        out = np.empty(rows_local.size, np.float64)
        for s in range(0, rows_local.size, batch):
            part = rows_local[s:s + batch]
            idx = torch.from_numpy(part).to(self.device)
            out[s:s + part.size] = self.model(self.Xt[idx]).view(-1).cpu().numpy()
        return out

    def state(self):
        return {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

    def load(self, sd):
        self.model.load_state_dict({k: v for k, v in sd.items()})


def design(arm: str) -> tuple[np.ndarray, dict]:
    t0 = time.perf_counter()
    size = U.size_design()
    if arm == "A-INV-MEAN":
        meta = U.frozen_counts()
        X = U.zero_eval_only(U.normalized(meta["X"], "mean"), meta)
        D = np.asarray(X.toarray(), np.float64)
        info = {"inventory": "FROZEN-INV", "normalisation": "n/N_G",
                "size_features": False, "zeroed_eval_only_columns": int(meta["eval_only"].sum())}
    elif arm == "A-INV-NORM":
        X, meta = U.frozen_norm_design()
        D = np.hstack([size, np.asarray(X.toarray(), np.float64)])
        info = {"inventory": "FROZEN-INV", "normalisation": "n/sqrt(N_G)",
                "size_features": True, "zeroed_eval_only_columns": int(meta["eval_only"].sum())}
    elif arm == "A-ALL-NORM":
        X, meta = U.all_norm_design()
        D = np.hstack([size, np.asarray(X.toarray(), np.float64)])
        info = {"inventory": "ALL-SEEN-INV", "normalisation": "n/sqrt(N_G)",
                "size_features": True, "zeroed_eval_only_columns": int(meta["eval_only"].sum()),
                "n_columns": int(X.shape[1])}
    else:
        raise KeyError(arm)
    info.update({"input_dim": int(D.shape[1]), "prep_seconds": time.perf_counter() - t0,
                 "reader": "Linear(d,128)-ReLU-Dropout(.1)-Linear(128,128)-ReLU-Dropout(.1)-Linear(128,1)"})
    return D, info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    tag = args.tag or args.arm
    D, info = design(args.arm)
    print(f"[{tag}] design={D.shape} info={info}", flush=True)
    arm = DenseArm(D, info, args.device)
    print(f"[{tag}] params={arm.n_total} device={args.device}", flush=True)
    L.RUNS = U.RUNS  # write this round's artifacts, keep the shared loop verbatim
    rep = T.train(arm, tag, U.allowed_rows(), dict(L.RECIPE), epochs=args.epochs,
                  info=info)
    print(f"[{tag}] fit={rep['metrics_best']['fit']['rmse']:.4f} "
          f"check={rep['metrics_best']['check']['rmse']:.4f} "
          f"valid={rep['metrics_best']['valid']['rmse']:.4f} "
          f"gpu_h={rep['gpu_hours']:.4f}", flush=True)


if __name__ == "__main__":
    main()

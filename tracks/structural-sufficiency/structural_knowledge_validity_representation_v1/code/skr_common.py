"""Shared, frozen assets, designs, models and evaluation for SKV-v1.

Round: ``structural-knowledge-validity-representation-v1``.

The predecessor round's frozen loaders/metrics are imported read-only; nothing in
USK-v0 is modified.  Everything this round adds is explicit here:

* integer structural counts (verified against the frozen design values),
* NORM / RAW structure designs with identical column identity,
* the five matched training arms and their exact recipes,
* additive extraction / decomposition helpers.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ROUND_ID = "structural-knowledge-validity-representation-v1"
SEED = 0

CODE = Path(__file__).resolve().parent
ROUND = CODE.parent
ANALYSIS = ROUND / "analysis"
CONFIGS = ROUND / "configs"
RUNS = ROUND / "runs"
DATA = ROUND / "data"
FIGURES = ANALYSIS / "figures"

REPO = ROUND.parents[2]
SS = REPO / "tracks" / "structural-sufficiency"
USK = SS / "understandable_structural_knowledge_v0"
SFL = SS / "structural_function_learning_v0"
ISRD = SS / "interpretable_structural_rule_diagnosis_v1"
ISRD1 = SS / "interpretable_structural_rule_discovery_v1"
MSDS = SS / "molhiv_multigranular_structure_sharing_v0"

sys.path.insert(0, str(USK / "code"))
import usk_common as U  # noqa: E402  (frozen predecessor loaders / metrics)

EPOCHS = {"hiv": 50, "lipo": 240}
FOLD_EPOCHS = {"hiv": 7, "lipo": 120}
BATCH = {"hiv": 256, "lipo": 128}
LR = 1e-3
WEIGHT_DECAY = 1e-4
CLIP = 5.0
DROPOUT = 0.1
KNOTS = 4
KNOT_QUANTILES = (0.25, 0.50, 0.75, 0.90)
SIZE_CLIP = 10.0
ARMS = ("ADD-NORM", "ADD-RAW", "MLP-NORM", "MLP-RAW", "SIZE-ONLY")


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def write_json(path: Path | str, payload: Any) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=U._json_default) + "\n")
    return U.sha256_file(path)


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text())


def sha256_file(path: Path | str) -> str:
    return U.sha256_file(path)


def rel(path: Path | str) -> str:
    return U.rel(path)


def git_state() -> dict[str, Any]:
    return U.git_state()


def environment() -> dict[str, Any]:
    return U.environment()


# ---------------------------------------------------------------------------
# internal split asset (frozen USK-v0)
# ---------------------------------------------------------------------------


def internal() -> dict[str, np.ndarray]:
    return dict(np.load(USK / "data" / "internal_splits.npz"))


def hiv_registry() -> dict[str, Any]:
    return U.hiv_registry()


# ---------------------------------------------------------------------------
# dataset / vocabulary with exact integer counts
# ---------------------------------------------------------------------------


def _round_counts(M: sp.csr_matrix, n_atoms: np.ndarray) -> tuple[sp.csr_matrix, float]:
    """Recover integer counts from ``count/sqrt(N)``; return max absolute deviation."""
    M = M.tocsr(copy=True)
    scale = np.sqrt(np.maximum(n_atoms.astype(np.float64), 1.0))
    dev = M.data * np.repeat(scale, np.diff(M.indptr))
    err = float(np.abs(dev - np.round(dev)).max()) if dev.size else 0.0
    M.data = np.round(dev).astype(np.int32)
    return M, err


class StructData:
    """One (dataset, scope) structure table in *integer count* coordinates."""

    def __init__(self, dataset: str, scope: str) -> None:
        assert dataset in ("hiv", "lipo") and scope in ("main", "check")
        self.dataset = dataset
        self.scope = scope
        self.uc = U.HIV() if dataset == "hiv" else U.Lipo()
        self.n = int(self.uc.n)
        self.y = np.asarray(self.uc.y, dtype=np.float64)
        self.rows = {k: np.asarray(v, dtype=np.int64) for k, v in self.uc.rows.items()}
        self.n_atoms = np.asarray(self.uc.n_atoms, dtype=np.int64)
        self.n_bonds = (np.asarray(self.uc.n_bonds, dtype=np.int64) if dataset == "hiv"
                        else np.asarray(self.uc.n_bonds, dtype=np.int64))
        self.split_code = (self.uc.split_code() if dataset == "hiv" else self.uc.split_code)
        self._load_structures()
        self._metadata()

    # -- raw structures ----------------------------------------------------
    def _load_structures(self) -> None:
        d = self.dataset
        s = self.scope
        if d == "hiv":
            if s == "main":
                self.C = self.uc.C.tocsr(copy=True)
                self.F = self.uc.F.tocsr(copy=True)
                self.C, e1 = _round_counts(self.C, self.n_atoms)
                self.F, e2 = _round_counts(self.F, self.n_atoms)
                self.count_recovery_max_err = max(e1, e2)
                self.vocab_source = "SGA-v1 frozen Train vocabulary (754 COARSE + 3652 FULL)"
            else:
                z = np.load(USK / "data" / "hiv_fit_vocab_design.npz")
                self.C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]))
                self.F = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]))
                self.C, e1 = _round_counts(self.C, self.n_atoms)
                self.F, e2 = _round_counts(self.F, self.n_atoms)
                self.count_recovery_max_err = max(e1, e2)
                self._fit_types = np.asarray(z["coarse_types"], dtype=np.int64)
                self._fit_ftypes = np.asarray(z["full_types"], dtype=np.int64)
                self._fit_parent = np.asarray(z["full_parent"], dtype=np.int64)
                self.vocab_source = "USK-v0 frozen D_fit-only vocabulary (MSDS rules)"
        else:
            path = USK / "data" / ("lipo_design_cf_fitvocab_v1.npz" if s == "check"
                                   else "lipo_design_cf_v1.npz")
            z = np.load(path)
            self.C = sp.csr_matrix((z["C_data"], z["C_indices"], z["C_indptr"]))
            self.F = sp.csr_matrix((z["F_data"], z["F_indices"], z["F_indptr"]))
            self.C, e1 = _round_counts(self.C, self.n_atoms)
            self.F, e2 = _round_counts(self.F, self.n_atoms)
            self.count_recovery_max_err = max(e1, e2)
            self._lipo = {k: z[k] for k in z.files}
            self.vocab_source = ("USK-v0 frozen Lipo D_fit-only vocabulary"
                                 if s == "check" else "USK-v0 frozen Lipo Train vocabulary")
        self.C.sum_duplicates(); self.C.sort_indices()
        self.F.sum_duplicates(); self.F.sort_indices()
        self.C = self.C.astype(np.int32)
        self.F = self.F.astype(np.int32)
        self.n_coarse = int(self.C.shape[1])
        self.n_full = int(self.F.shape[1])
        self.n_struct = self.n_coarse + self.n_full

    # -- canonical keys / families / parent map ---------------------------
    def _metadata(self) -> None:
        d = self.dataset
        if d == "hiv":
            inst = U.hiv_instances()
            if self.scope == "main":
                reg = hiv_registry()
                self.keys = np.concatenate([
                    reg["C"]["canonical_key"].to_numpy().astype(str),
                    reg["F"]["canonical_key"].to_numpy().astype(str)])
                self.family = np.concatenate([
                    reg["C"]["family"].to_numpy().astype(str),
                    reg["F"]["family"].to_numpy().astype(str)])
                self.parent = np.concatenate([
                    np.full(self.n_coarse, -1, dtype=np.int64),
                    U.full_parent_columns().astype(np.int64)])
                self.granularity = np.array(["COARSE"] * self.n_coarse
                                            + ["FULL"] * self.n_full)
            else:
                self.keys = np.concatenate([
                    np.asarray(inst["coarse_keys"], dtype=object)[self._fit_types].astype(str),
                    np.asarray(inst["full_keys"], dtype=object)[self._fit_ftypes].astype(str)])
                fam_all = np.array(U.FAMILIES, dtype=object)
                self.family = np.concatenate([
                    fam_all[np.asarray(inst["coarse_family"])[self._fit_types]],
                    fam_all[np.asarray(inst["full_family"])[self._fit_ftypes]]]).astype(str)
                self.parent = np.concatenate([np.full(self.n_coarse, -1, dtype=np.int64),
                                              self._fit_parent.astype(np.int64)])
                self.granularity = np.array(["COARSE"] * self.n_coarse
                                            + ["FULL"] * self.n_full)
        else:
            z = self._lipo
            self.keys = np.concatenate([np.asarray(z["coarse_keys"]).astype(str),
                                        np.asarray(z["full_keys"]).astype(str)])
            fam = np.concatenate([z["coarse_family"], z["full_family"]]).astype(np.int64)
            self.family = np.array(U.FAMILIES, dtype=object)[fam].astype(str)
            self.parent = np.concatenate([np.full(self.n_coarse, -1, dtype=np.int64),
                                          np.asarray(z["full_parent"], dtype=np.int64)])
            self.granularity = np.array(["COARSE"] * self.n_coarse + ["FULL"] * self.n_full)
        # support on an explicit row set is always recomputed; never inferred.
        self.doc = None
        self.scaffold_support = None

    def structure_counts(self) -> sp.csr_matrix:
        return sp.hstack([self.C, self.F], format="csr").astype(np.float64)

    def support(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rows = np.asarray(rows, dtype=np.int64)
        X = self.structure_counts()[rows]
        doc = np.asarray((X > 0).sum(axis=0)).ravel().astype(np.int64)
        scaf = np.asarray(self.uc.scaffold, dtype=str)
        codes, inv = np.unique(scaf[rows], return_inverse=True)
        coo = X.tocoo()
        seen = np.zeros((codes.size, X.shape[1]), dtype=bool)
        seen[inv[coo.row], coo.col] = True
        return doc, seen.sum(axis=0).astype(np.int64)

    # -- design ------------------------------------------------------------
    def size_log(self) -> np.ndarray:
        return np.column_stack([np.log1p(self.n_atoms.astype(np.float64)),
                                np.log1p(self.n_bonds.astype(np.float64))])

    def design(self, rep: str, fit_rows: np.ndarray, rows: np.ndarray | None = None,
               n_ref: float | None = None, size_stats_rows: np.ndarray | None = None
               ) -> tuple[sp.csr_matrix, dict[str, Any]]:
        """``[size(2) | C | F]`` under NORM or RAW; identical column identity."""
        assert rep in ("NORM", "RAW")
        sel = np.arange(self.n) if rows is None else np.asarray(rows, dtype=np.int64)
        fit_rows = np.asarray(fit_rows, dtype=np.int64)
        stats_rows = fit_rows if size_stats_rows is None else np.asarray(size_stats_rows)
        if n_ref is None:
            n_ref = float(np.median(self.n_atoms[fit_rows]))
        # size terms: Fit-only mean/std, historical clip
        sl = self.size_log()
        mu = sl[stats_rows].mean(axis=0)
        sd = sl[stats_rows].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        size = np.clip((sl[sel] - mu) / sd, -SIZE_CLIP, SIZE_CLIP)
        n_clipped = int(np.sum(np.abs((sl[sel] - mu) / sd) > SIZE_CLIP))
        scale = (np.sqrt(np.maximum(self.n_atoms[sel].astype(np.float64), 1.0))
                 if rep == "NORM" else np.full(sel.size, np.sqrt(n_ref), dtype=np.float64))
        C = sp.diags(1.0 / scale) @ self.C[sel]
        Fm = sp.diags(1.0 / scale) @ self.F[sel]
        X = sp.hstack([sp.csr_matrix(size.astype(np.float64)), C, Fm], format="csr")
        meta = {"rep": rep, "n_ref": float(n_ref), "size_mean": mu, "size_std": sd,
                "size_clip": SIZE_CLIP, "n_size_clipped": n_clipped,
                "structure_scale": ("count/sqrt(max(N,1))" if rep == "NORM"
                                    else "count/sqrt(N_ref)"),
                "n_columns": int(X.shape[1]), "vocabulary": self.vocab_source,
                "n_coarse": self.n_coarse, "n_full": self.n_full}
        return X, meta


_CACHE: dict[tuple[str, str], StructData] = {}


def data(dataset: str, scope: str) -> StructData:
    key = (dataset, scope)
    if key not in _CACHE:
        _CACHE[key] = StructData(dataset, scope)
    return _CACHE[key]


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


class AdditiveNN(nn.Module):
    """``b + sum_j f_j(x_j)`` with four learnable knots and ``f_j(0)=0``."""

    def __init__(self, knots: np.ndarray, active: np.ndarray,
                 a0: np.ndarray | None = None, v0: np.ndarray | None = None) -> None:
        super().__init__()
        p = knots.shape[0]
        if a0 is None or v0 is None:
            rng = np.random.default_rng(SEED)
            a0 = (rng.normal(0.0, 0.01, p) * active).astype(np.float32)
            v0 = (rng.normal(0.0, 0.01, (p, KNOTS)) * active[:, None]).astype(np.float32)
        self.a = nn.Parameter(torch.from_numpy(np.asarray(a0, dtype=np.float32).copy()))
        self.v = nn.Parameter(torch.from_numpy(np.asarray(v0, dtype=np.float32).copy()))
        self.t = nn.Parameter(torch.from_numpy(knots.astype(np.float32)))
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer("active", torch.from_numpy(active.astype(np.float32)))

    def feature_values(self, x: torch.Tensor) -> torch.Tensor:
        r = torch.relu(x.unsqueeze(-1) - self.t) - torch.relu(-self.t)
        return (self.a * x + (self.v * r).sum(-1)) * self.active

    def forward(self, x: torch.Tensor, dropon: bool = True) -> torch.Tensor:
        f = self.feature_values(x)
        if self.training and dropon:
            f = Fn.dropout(f, p=DROPOUT, training=True)
        return self.bias + f.sum(dim=1)


class MLP(nn.Module):
    def __init__(self, n_in: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(n_in, 128)
        self.h2 = nn.Linear(128, 128)
        self.out = nn.Linear(128, 1)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor, dropon: bool = True) -> torch.Tensor:
        z = self.drop(Fn.relu(self.w1(x))) if (self.training and dropon) else Fn.relu(self.w1(x))
        z = self.drop(Fn.relu(self.h2(z))) if (self.training and dropon) else Fn.relu(self.h2(z))
        return self.out(z).squeeze(-1)


def knot_init(x_fit: np.ndarray, active_floor: int = 1) -> tuple[np.ndarray, np.ndarray]:
    p = x_fit.shape[1]
    knots = np.zeros((p, KNOTS), dtype=np.float32)
    active = np.zeros(p, dtype=bool)
    for j in range(p):
        col = x_fit[:, j]
        nz = col[col != 0]
        if nz.size < active_floor:
            continue
        active[j] = True
        knots[j] = np.quantile(nz, KNOT_QUANTILES).astype(np.float32)
    return knots, active


def init_hash(model: nn.Module, exclude=("t",)) -> str:
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if any(name == e or name.startswith(e + ".") for e in exclude):
            continue
        h.update(name.encode())
        h.update(np.ascontiguousarray(p.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def _to_dense(X: sp.csr_matrix) -> np.ndarray:
    return np.ascontiguousarray(X.toarray(), dtype=np.float32)


@torch.no_grad()
def predict_tensor(model: nn.Module, xt: torch.Tensor, batch: int = 4096) -> np.ndarray:
    model.eval()
    out = np.empty(xt.shape[0], dtype=np.float64)
    for s in range(0, xt.shape[0], batch):
        out[s:s + batch] = model(xt[s:s + batch]).detach().cpu().numpy()
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------


def _make_model(arm: str, dense: np.ndarray, fit_rows: np.ndarray,
                share: dict[str, Any] | None = None) -> tuple[nn.Module, dict[str, Any]]:
    if arm.startswith("ADD") or arm == "SIZE-ONLY":
        knots, active = knot_init(dense[fit_rows])
        if share is not None and "a0" in share:
            model = AdditiveNN(knots, active, share["a0"], share["v0"])
        else:
            model = AdditiveNN(knots, active)
            if share is not None:
                share["a0"] = model.a.detach().cpu().numpy().copy()
                share["v0"] = model.v.detach().cpu().numpy().copy()
        info = {"knots_init_quantiles": list(KNOT_QUANTILES),
                "n_active": int(active.sum()), "n_inactive": int((~active).sum()),
                "knot_init_hash": hashlib.sha256(knots.tobytes() + active.tobytes()).hexdigest()}
        return model, info
    torch.manual_seed(SEED)
    model = MLP(dense.shape[1])
    return model, {}


def train_arm(dataset: str, scope: str, arm: str, fit_rows: np.ndarray,
              out_dir: Path, epochs: int | None = None, batch: int | None = None,
              select_best: bool = True, holdout_rows: np.ndarray | None = None,
              holdout_label: str = "", share: dict[str, Any] | None = None,
              fit_vocab_scope: str | None = None) -> dict[str, Any]:
    """Train one arm.  ``fit_vocab_scope`` defaults to ``scope`` (main/check)."""
    assert arm in ARMS
    fit_rows = np.asarray(fit_rows, dtype=np.int64)
    epochs = EPOCHS[dataset] if epochs is None else epochs
    batch = BATCH[dataset] if batch is None else batch
    vocab_scope = scope if fit_vocab_scope is None else fit_vocab_scope
    ds = data(dataset, vocab_scope)
    rep = arm.split("-")[-1] if arm != "SIZE-ONLY" else "NORM"
    X, dmeta = ds.design(rep, fit_rows)
    if arm == "SIZE-ONLY":
        X = X[:, :2].tocsr()
        dmeta["n_struct_used"] = 0
    else:
        dmeta["n_struct_used"] = ds.n_struct
    dense = _to_dense(X)
    del X
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model, minfo = _make_model(arm, dense, fit_rows, share)
    model = model.to(dev)
    n_par = int(sum(p.numel() for p in model.parameters()))
    ih = init_hash(model, exclude=("t",))
    opt = torch.optim.AdamW(
        [{"params": [model.a, model.v, model.bias], "weight_decay": WEIGHT_DECAY},
         {"params": [model.t], "weight_decay": 0.0}]
        if isinstance(model, AdditiveNN)
        else [{"params": list(model.parameters()), "weight_decay": WEIGHT_DECAY}], lr=LR)
    xt = torch.from_numpy(dense).to(dev)
    y = ds.y
    if dataset == "hiv":
        y_fit = torch.from_numpy(y[fit_rows].astype(np.float32)).to(dev)
        mu, sd = 0.0, 1.0
    else:
        mu = float(y[fit_rows].mean())
        sd = float(y[fit_rows].std())
        y_fit = torch.from_numpy(((y[fit_rows] - mu) / sd).astype(np.float32)).to(dev)
    rng = np.random.default_rng(SEED)
    orders = [rng.permutation(fit_rows.size) for _ in range(epochs)]
    best = {"epoch": -1, "value": -np.inf if dataset == "hiv" else np.inf}
    best_state = None
    best_pred = None
    last_pred = None
    curve: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    evalsets = {s: ds.rows[s] for s in U.SPLITS}
    if holdout_rows is not None:
        evalsets[holdout_label or "holdout"] = np.asarray(holdout_rows, dtype=np.int64)
    for epoch in range(1, epochs + 1):
        model.train()
        order = orders[epoch - 1]
        tot, seen = 0.0, 0
        for start in range(0, fit_rows.size, batch):
            sel = order[start:start + batch]
            opt.zero_grad(set_to_none=True)
            out = model(xt[fit_rows[sel]])
            loss = (Fn.binary_cross_entropy_with_logits(out, y_fit[sel]) if dataset == "hiv"
                    else Fn.mse_loss(out, y_fit[sel]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            tot += float(loss.item()) * sel.size
            seen += sel.size
        pred = predict_tensor(model, xt)
        row: dict[str, Any] = {"epoch": epoch, "fit_loss": tot / seen}
        for name, rows in evalsets.items():
            z = pred[rows]
            if dataset == "hiv":
                m = U.hiv_metrics(y[rows], z)
                row[f"{name}_roc_auc"] = m["roc_auc"]
                row[f"{name}_ap"] = m["average_precision"]
                row[f"{name}_bce"] = m["bce"]
                row[f"{name}_brier"] = m["brier"]
            else:
                p = z * sd + mu
                m = U.reg_metrics(y[rows], p)
                row[f"{name}_rmse"] = m["rmse"]
                row[f"{name}_mae"] = m["mae"]
        curve.append(row)
        value = row["valid_roc_auc"] if dataset == "hiv" else row["valid_rmse"]
        better = value > best["value"] if dataset == "hiv" else value < best["value"]
        if better or not select_best:
            best = {"epoch": epoch, "value": float(value)}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_pred = pred.copy()
        last_pred = pred.copy()
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            key = "valid_roc_auc" if dataset == "hiv" else "valid_rmse"
            print(f"[{arm}] {dataset}/{scope} ep{epoch:03d} {key}={row[key]:.4f} "
                  f"{time.perf_counter() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)
    pred_best = best_pred if best_pred is not None else predict_tensor(model, xt)
    # stored predictions are always in the evaluation units: logits for HIV,
    # original target units for Lipo (never the internal standardised target).
    if dataset != "hiv":
        pred_best = pred_best * sd + mu
    seconds = time.perf_counter() - t0
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = out_dir.name
    ckpt = out_dir / f"{tag}.pt"
    torch.save({"arm": arm, "dataset": dataset, "scope": scope,
                "state_dict": best_state, "dense_shape": list(dense.shape),
                "meta": {"rep": rep, "n_ref": dmeta["n_ref"],
                         "size_mean": dmeta["size_mean"], "size_std": dmeta["size_std"],
                         "target_mean": mu, "target_std": sd,
                         "fit_rows": fit_rows, "n_struct_used": dmeta["n_struct_used"],
                         "vocab_scope": vocab_scope}}, ckpt)
    payload = {
        "round_id": ROUND_ID, "arm": arm, "dataset": dataset, "scope": scope,
        "architecture": ("b + sum_j f_j(x_j); f_j=a_j x + sum_k v_jk(relu(x-t_jk)-relu(-t_jk)); "
                         "4 learnable knots; dropout(0.1) on single-feature outputs"
                         if isinstance(model, AdditiveNN) else
                         "Linear(d,128)->ReLU->Dropout(0.1)->Linear(128,128)->ReLU->Dropout(0.1)->Linear(128,1)"),
        "recipe": {"epochs": epochs, "batch_size": batch, "optimizer":
                   f"AdamW lr={LR} wd={WEIGHT_DECAY}",
                   "grad_clip": CLIP, "dropout": DROPOUT, "scheduler": None,
                   "loss": "BCEWithLogits" if dataset == "hiv" else "MSE on Fit-standardised target",
                   "checkpoint": (("max Valid ROC-AUC" if dataset == "hiv" else "min Valid RMSE")
                                  + ", ties -> earlier epoch") if select_best
                                 else "fixed horizon, no checkpoint selection",
                   "selection_reads_test": False, "selection_reads_dcheck": False},
        "seed": SEED, "parameters": n_par, "init_hash_non_knot": ih,
        "knot_info": minfo, "design": dmeta,
        "n_fit_rows": int(fit_rows.size),
        "target_standardisation": {"mean": mu, "std": sd, "fit_rows": int(fit_rows.size)},
        "fit_rows_sha256": U.sha256_array(fit_rows),
        "fit_rows": fit_rows.tolist() if fit_rows.size < 5000 else None,
        "eval_rows": {k: {"n": int(v.size), "sha256": U.sha256_array(v)}
                      for k, v in evalsets.items()},
        "best_epoch": int(best["epoch"]), "seconds": seconds, "curve": curve,
        "device": dev, "gpu_name": (torch.cuda.get_device_name(0)
                                    if torch.cuda.is_available() else None),
        "environment": environment(), "git": git_state(),
        "checkpoint": {"path": rel(ckpt), "sha256": sha256_file(ckpt)},
        "evidence_label": {"train": "TRAIN", "valid": "VALID_SELECTED",
                           "test": "EXPOSED_DEVELOPMENT_TEST"},
    }
    if holdout_rows is not None:
        payload["evidence_label"][holdout_label or "holdout"] = "FOLD_HOLDOUT"
    np.savez_compressed(out_dir / f"{tag}_predictions.npz",
                        pred_all=pred_best, rows_all=np.arange(ds.n),
                        **{f"rows_{k}": v for k, v in evalsets.items()})
    with (out_dir / f"{tag}_curve.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0].keys()))
        w.writeheader()
        w.writerows(curve)
    write_json(ANALYSIS / "model_reports" / f"{tag}.json",
               {k: v for k, v in payload.items() if k != "fit_rows"})
    print(f"[{arm}] {dataset}/{scope} best_epoch={best['epoch']} sec={seconds:.0f} "
          f"params={n_par} init={ih[:12]}", flush=True)
    return payload


# ---------------------------------------------------------------------------
# frozen-model prediction loading
# ---------------------------------------------------------------------------


def frozen_predictions(dataset: str) -> dict[str, np.ndarray]:
    """Official-split frozen predictions in the official row order (all lengths)."""
    out: dict[str, np.ndarray] = {}
    if dataset == "hiv":
        p = U.FrozenPreds()
        for name in p.sources:
            try:
                out[name] = p.logit(name)
            except Exception as exc:  # pragma: no cover
                print(f"[frozen] {name} unavailable: {exc}", flush=True)
        f = USK / "runs" / "models" / "H-GINE_predictions.npz"
        if f.exists():
            z = dict(np.load(f, allow_pickle=True))
            full = np.full(41127, np.nan)
            for s in U.SPLITS:
                full[np.asarray(z[f"rows_{s}"], dtype=np.int64)] = np.asarray(z[f"pred_{s}"])
            out["H-GINE"] = full
    else:
        spec = [("L-ADD", "L-ADD"), ("L-JOINT", "L-JOINT"), ("L-XGB", "L-XGB"),
                ("L-GINE", "L-GINE")]
        for name, arm in spec:
            f = USK / "runs" / "models" / f"{arm}_predictions.npz"
            if not f.exists():
                continue
            z = dict(np.load(f, allow_pickle=True))
            full = np.full(4200, np.nan)
            for s in U.SPLITS:
                full[np.asarray(z[f"rows_{s}"], dtype=np.int64)] = np.asarray(z[f"pred_{s}"])
            out[name] = full
    return out


def new_model_predictions() -> dict[str, np.ndarray]:
    """Load every trained SKV-v1 arm prediction, keyed ``DATASET/SCOPE/ARM``."""
    out: dict[str, np.ndarray] = {}
    if not RUNS.exists():
        return out
    for f in sorted(RUNS.glob("*/*/*_predictions.npz")):
        key = f.parent.parent.name.upper() + "/" + f.parent.name.upper() + "/" + f.name[:-16]
        z = dict(np.load(f, allow_pickle=True))
        if "pred_all" in z:
            out[key] = np.asarray(z["pred_all"], dtype=np.float64)
    return out


def model_predictions(dataset: str, scope: str) -> dict[str, np.ndarray]:
    """All comparable predictions for a dataset/scope, including frozen references."""
    out: dict[str, np.ndarray] = {}
    prefix = dataset.upper() + "/" + scope.upper() + "/"
    for k, v in new_model_predictions().items():
        if k.startswith(prefix):
            out[k.rsplit("/", 1)[-1]] = v
    frozen = frozen_predictions(dataset)
    for k, v in frozen.items():
        # references are official-split (Train-trained); reuse only in MAIN scope
        if scope == "main":
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# additive function helpers
# ---------------------------------------------------------------------------


def additive_params(path: Path | str, n_size: int = 2) -> dict[str, np.ndarray]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = {k: np.asarray(v, dtype=np.float64) for k, v in blob["state_dict"].items()}
    assert "a" in sd
    return {"a": sd["a"][n_size:], "v": sd["v"][n_size:], "t": sd["t"][n_size:],
            "a_size": sd["a"][:n_size], "v_size": sd["v"][:n_size],
            "t_size": sd["t"][:n_size],
            "bias": float(np.asarray(sd["bias"]).reshape(-1)[0]),
            "meta": blob.get("meta", {})}


def f_eval(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    """``f_j(x)`` for every column j and every value in ``x`` (broadcast)."""
    a, v, t = params["a"], params["v"], params["t"]
    x2 = np.asarray(x, dtype=np.float64)
    if x2.ndim == 1:
        x2 = x2[:, None]
    r = np.maximum(x2[:, :, None] - t[:, None, :], 0.0) - np.maximum(-t[:, None, :], 0.0)
    return a[:, None] * x2 + (v[:, None, :] * r).sum(axis=-1)


def f_eval_size(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    a, v, t = params["a_size"], params["v_size"], params["t_size"]
    x2 = np.asarray(x, dtype=np.float64)
    if x2.ndim == 1:
        x2 = x2[:, None]
    r = np.maximum(x2[:, :, None] - t[:, None, :], 0.0) - np.maximum(-t[:, None, :], 0.0)
    return a[:, None] * x2 + (v[:, None, :] * r).sum(axis=-1)

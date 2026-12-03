"""Task adapters: the two inherited recipes, wrapped without modification.

Each adapter exposes the *exact* native data path, target space, schedule and
evaluation of its own round.  Nothing is re-tuned here; the adapters exist so
the scoped/control arms share one training-loop implementation.

ZINC     -- ``zinc_local_relation_composition_v1``  (``lc_data``/``lc_models``)
MolLipo  -- ``common_readout_confirmation_v1``      (``crc_data``/``crc_models``/``gr_common``)

Only Train/Valid are ever read; :class:`sfs_common.TestAccessGuard` records every
file opened by ``torch.load``/``np.load`` during a run.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

import sfs_common as S

_ZINC = None
_LIPO = None


def _ensure_paths() -> None:
    for path in (str(S.ZINC_CODE), str(S.LIPO_CODE)):
        if path not in sys.path:
            sys.path.insert(0, path)


def zinc_modules():
    global _ZINC
    _ensure_paths()
    if _ZINC is None:
        import lc_common
        import lc_data
        import lc_models

        _ZINC = {"common": lc_common, "data": lc_data, "models": lc_models}
    return _ZINC


def lipo_modules():
    global _LIPO
    _ensure_paths()
    if _LIPO is None:
        import crc_common
        import crc_data

        crc_data.prepare_imports()
        import crc_models
        import gr_common
        _LIPO = {"common": crc_common, "data": crc_data, "models": crc_models, "gr": gr_common}
    return _LIPO


# ---------------------------------------------------------------------------
# local-MLP access (the single object of study)
# ---------------------------------------------------------------------------


def local_mlp(model):
    """Return ``(LocalContent, first Linear, second Linear, LayerNorm)``."""
    if hasattr(model, "local"):                      # ZINC LCRC
        local = model.local
    elif hasattr(model, "arm") and hasattr(model.arm, "trunk"):
        local = model.arm.trunk.local                # MolLipo L-native (ArmA)
    else:  # pragma: no cover - defensive
        raise RuntimeError("cannot locate the local content module")
    lins = local.mlp.lins
    return local, lins[0], lins[1], local.norm


def scope_param(model):
    """``W`` -- the first-layer weight of the local MLP (hidden x input)."""
    _, first, _, _ = local_mlp(model)
    return first.weight


# ---------------------------------------------------------------------------
# ZINC
# ---------------------------------------------------------------------------


class ZincTask:
    name = "zinc"
    recipe = S.RECIPES["zinc"]
    in_dim = int(S.COLUMN_GROUPS["zinc"]["in_dim"])
    metric = "mae"
    metric_key = "valid_mae"
    y_key = "y"

    def __init__(self, device) -> None:
        self.device = device
        L = zinc_modules()
        self.L = L
        self.D = L["data"]
        self.M = L["models"]
        self.norm = self.D.load_norm()
        self.caches = {split: self.D.load_cache(S.assert_split(split)) for split in S.SPLITS}
        for split, cache in self.caches.items():
            if cache["meta"]["feature_version"] != L["common"].FEATURE_VERSION:
                raise RuntimeError(f"zinc {split} cache feature version mismatch")
            if int(cache["n_molecules"]) != int(self.recipe[f"n_{split}"]):
                raise RuntimeError(f"zinc {split} size {cache['n_molecules']} != {self.recipe[f'n_{split}']}")
        self.rows = {split: np.arange(int(self.caches[split]["n_molecules"]), dtype=np.int64)
                     for split in S.SPLITS}
        self.labels = {split: np.asarray(self.caches[split]["labels"], dtype=np.float64)
                       for split in S.SPLITS}
        self.steps_per_epoch = int(math.ceil(self.rows["train"].size / int(self.recipe["batch_size"])))
        self.total_steps = self.steps_per_epoch * int(self.recipe["epochs"])
        self.warmup_steps = int(self.recipe["warmup_steps"])
        self.norm_fingerprint = self.D.norm_fingerprint(self.norm)

    # -- model / optimizer -------------------------------------------------
    def build_model(self, device=None):
        model, info = self.M.build_model("A", self.norm, S.SEED, device or self.device,
                                         dict(self.M.DEFAULT_CONFIG))
        return model, info

    def make_optimizer(self, model):
        torch = __import__("torch")
        return torch.optim.AdamW(model.parameters(), lr=float(self.recipe["peak_lr"]),
                                 weight_decay=float(self.recipe["weight_decay"]))

    def init_rng(self) -> dict[str, Any]:
        torch = __import__("torch")
        gen = torch.Generator().manual_seed(int(S.SEED) + int(self.recipe["data_order_seed"]))
        return {"gen": gen, "torch": torch.get_rng_state()}

    def rng_packed(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return {"gen_state": state["gen"].get_state(), "torch_rng": state["torch"].clone()}

    def rng_unpacked(self, packed: Mapping[str, Any]) -> dict[str, Any]:
        torch = __import__("torch")
        gen = torch.Generator()
        gen.set_state(packed["gen_state"])
        return {"gen": gen, "torch": packed["torch_rng"].clone()}

    def next_order(self, state) -> np.ndarray:
        torch = __import__("torch")
        return torch.randperm(int(self.rows["train"].size), generator=state["gen"]).numpy()

    # -- batches / loss / schedule ----------------------------------------
    def make_batch(self, split: str, rows: Sequence[int]):
        return self.D.collate(self.caches[S.assert_split(split)], np.asarray(rows, dtype=np.int64))

    def target(self, split: str, rows: Sequence[int]):
        torch = __import__("torch")
        return torch.as_tensor(self.labels[S.assert_split(split)][np.asarray(rows, dtype=np.int64)],
                               dtype=torch.float32, device=self.device)

    def loss(self, pred, target):
        torch = __import__("torch")
        return torch.nn.functional.l1_loss(pred.view(-1), target.view(-1))

    def lr_for_step(self, step_1based: int) -> float:
        """``lc_train``: LR for the update about to be taken (1-based)."""

        return float(self.L["common"].C.cosine_with_warmup_lr(
            int(step_1based), self.total_steps, self.warmup_steps,
            float(self.recipe["peak_lr"]), float(self.recipe["min_lr"]),
        ))

    # -- evaluation --------------------------------------------------------
    def predict(self, model, split: str, rows: Sequence[int], batch_size: int | None = None) -> np.ndarray:
        torch = __import__("torch")
        split = S.assert_split(split)
        rows = np.asarray(rows, dtype=np.int64)
        size = int(batch_size or self.recipe["eval_batch_size"])
        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad(), self.L["common"].C.isolated_rng():
            for start in range(0, rows.size, size):
                chunk = rows[start:start + size]
                pred = model(self.to_device(self.make_batch(split, chunk)))
                preds.append(pred.detach().float().cpu().numpy().reshape(-1))
        return np.concatenate(preds, 0) if preds else np.zeros(0, np.float64)

    def to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        return {k: (v.to(self.device, non_blocking=True) if hasattr(v, "to") else v)
                for k, v in batch.items()}

    def evaluate(self, model, split: str, batch_size: int | None = None) -> dict[str, Any]:
        split = S.assert_split(split)
        rows = self.rows[split]
        pred = self.predict(model, split, rows, batch_size)
        y = self.labels[split]
        return {
            "split": split,
            "row_ids": rows,
            "y_raw": y,
            "pred_raw": pred.astype(np.float64),
            "mae": S.mae(pred, y),
            "rmse": S.rmse(pred, y),
            "n_rows": int(rows.size),
        }

    # -- provenance --------------------------------------------------------
    def data_identity(self) -> dict[str, Any]:
        return {
            "dataset": "official PyG ZINC subset=True (train/valid only)",
            "splits": list(S.SPLITS),
            "sizes": {split: int(self.caches[split]["n_molecules"]) for split in S.SPLITS},
            "cache_paths": {split: str(self.D.cache_path(split).relative_to(S.REPO))
                            for split in S.SPLITS},
            "cache_file_sha256": {split: S.sha256_file(self.D.cache_path(split)) for split in S.SPLITS},
            "cache_content_sha256": {split: self.D.content_fingerprint(self.caches[split])
                                     for split in S.SPLITS},
            "label_sha256": {split: S.sha256_array(self.labels[split]) for split in S.SPLITS},
            "feature_version": self.L["common"].FEATURE_VERSION,
            "norm_fingerprint": self.norm_fingerprint,
            "norm_source": self.norm["source"],
            "official_test_loaded": False,
        }


# ---------------------------------------------------------------------------
# MolLipo
# ---------------------------------------------------------------------------


class LipoTask:
    name = "mollipo"
    recipe = S.RECIPES["mollipo"]
    in_dim = int(S.COLUMN_GROUPS["mollipo"]["in_dim"])
    metric = "rmse"
    metric_key = "valid_rmse"
    y_key = "y"

    def __init__(self, device) -> None:
        self.device = device
        L = lipo_modules()
        self.L = L
        self.D = L["data"]
        self.M = L["models"]
        self.GR = L["gr"]
        self.bundle = self.D.load_bundle()
        self.b = self.bundle
        if self.bundle.split_sizes != {split: int(self.recipe[f"n_{split}"]) for split in S.SPLITS}:
            raise RuntimeError(f"mollipo split sizes {self.bundle.split_sizes} mismatch")
        self.rows = {split: np.arange(int(self.bundle.split_sizes[split]), dtype=np.int64)
                     for split in S.SPLITS}
        self.y = {split: np.asarray(self.bundle.targets_raw[split], dtype=np.float64)
                  for split in S.SPLITS}
        self.y_std = {split: np.asarray(self.bundle.y_std[split], dtype=np.float64)
                      for split in S.SPLITS}
        self.scaler = dict(self.bundle.scaler)
        self.steps_per_epoch = int(math.ceil(self.rows["train"].size / int(self.recipe["batch_size"])))
        self.total_steps = self.steps_per_epoch * int(self.recipe["epochs"])
        self.warmup_steps = int(self.recipe["warmup_epochs"]) * self.steps_per_epoch
        self.eval_order = {split: self.D.eval_order(self.bundle, split) for split in S.SPLITS}

    # -- model / optimizer -------------------------------------------------
    def build_model(self, device=None):
        model = self.M.build_unit("L-native-s1", self.b, seed=int(S.SEED)).to(device or self.device)
        info = {
            "unit": "L-native-s1",
            "reader": "native f/rho (cr_models.ArmA)",
            "encoder": "C1 (NO_BOND_MEAN)",
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "parameter_tensors": int(len(list(model.parameters()))),
            "init_state_sha256": S.sha256_state(model.state_dict()),
        }
        return model, info

    def make_optimizer(self, model):
        torch = __import__("torch")
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(self.recipe["peak_lr"]),
            betas=tuple(self.recipe["betas"]),
            eps=float(self.recipe["eps"]),
            weight_decay=float(self.recipe["weight_decay"]),
        )

    def init_rng(self) -> dict[str, Any]:
        torch = __import__("torch")
        info = self.GR.set_global_seeds(int(S.SEED))
        rng = np.random.default_rng(int(self.recipe["data_order_seed"]))
        return {"rng": rng, "torch": torch.get_rng_state(), "cuda": self._cuda_rng(), "seeded": info}

    @staticmethod
    def _cuda_rng():
        torch = __import__("torch")
        if torch.cuda.is_available():
            return torch.cuda.get_rng_state_all()
        return None

    def _set_cuda_rng(self, state) -> None:
        torch = __import__("torch")
        if state is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state)

    def rng_packed(self, state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "numpy_bit_generator": state["rng"].bit_generator.state,
            "torch_rng": state["torch"].clone(),
            "cuda_rng": None if state["cuda"] is None else [t.clone() for t in state["cuda"]],
        }

    def rng_unpacked(self, packed: Mapping[str, Any]) -> dict[str, Any]:
        torch = __import__("torch")
        rng = np.random.default_rng()
        rng.bit_generator.state = packed["numpy_bit_generator"]
        state = {"rng": rng, "torch": packed["torch_rng"].clone(),
                 "cuda": None if packed["cuda_rng"] is None else [t.clone() for t in packed["cuda_rng"]]}
        self._set_cuda_rng(state["cuda"])
        torch.set_rng_state(state["torch"])
        return state

    def next_order(self, state) -> np.ndarray:
        return state["rng"].permutation(int(self.rows["train"].size))

    # -- batches / loss / schedule ----------------------------------------
    def make_batch(self, split: str, rows: Sequence[int]):
        return self.D.collate(self.bundle, S.assert_split(split), np.asarray(rows, dtype=np.int64))

    def target(self, split: str, rows: Sequence[int]):
        torch = __import__("torch")
        rows = np.asarray(rows, dtype=np.int64)
        return torch.as_tensor(self.y_std[S.assert_split(split)][rows], dtype=torch.float32,
                               device=self.device)

    def loss(self, pred, target):
        torch = __import__("torch")
        return torch.nn.functional.mse_loss(pred.view(-1), target.view(-1))

    def lr_for_step(self, step_1based: int) -> float:
        """``crc_train``: ``gr_common.lr_at('Rf', global_step, ...)``, 0-based."""

        return float(self.GR.lr_at("Rf", int(step_1based) - 1, int(self.rows["train"].size),
                                   int(self.recipe["epochs"])))

    # -- evaluation --------------------------------------------------------
    def to_device(self, batch: Mapping[str, Any]) -> dict[str, Any]:
        return {k: (v.to(self.device, non_blocking=True) if hasattr(v, "to") else v)
                for k, v in batch.items()}

    def predict(self, model, split: str, rows: Sequence[int], batch_size: int | None = None) -> np.ndarray:
        torch = __import__("torch")
        split = S.assert_split(split)
        rows = np.asarray(rows, dtype=np.int64)
        size = int(batch_size or self.recipe["eval_batch_size"])
        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, rows.size, size):
                chunk = rows[start:start + size]
                batch = self.to_device(self.make_batch(split, chunk))
                preds.append(model(batch).detach().float().cpu().numpy().astype(np.float64).reshape(-1))
        pred_std = np.concatenate(preds, 0) if preds else np.zeros(0, np.float64)
        return pred_std * float(self.scaler["std"]) + float(self.scaler["mean"])

    def evaluate(self, model, split: str, batch_size: int | None = None) -> dict[str, Any]:
        split = S.assert_split(split)
        order, row_ids, y_raw = self.eval_order[split]
        pred = self.predict(model, split, order, batch_size)
        return {
            "split": split,
            "row_ids": row_ids,
            "y_raw": np.asarray(y_raw, dtype=np.float64),
            "pred_raw": pred.astype(np.float64),
            "mae": S.mae(pred, y_raw),
            "rmse": S.rmse(pred, y_raw),
            "n_rows": int(row_ids.size),
        }

    # -- provenance --------------------------------------------------------
    def data_identity(self) -> dict[str, Any]:
        return {
            "dataset": self.bundle.dataset,
            "splits": list(S.SPLITS),
            "sizes": self.bundle.split_sizes,
            "isolated_cache": str(S.LIPO_ROUND / "data/mollipo_train_valid_v1.npz"),
            "isolated_cache_sha256": self.bundle.meta["sha256"],
            "meta_label_sha256": self.bundle.meta["label_sha256"],
            "meta_row_id_sha256": self.bundle.meta["row_id_sha256"],
            "meta_digest_lcrc": self.bundle.meta["digest_lcrc"],
            "spec_hash": self.bundle.extra["spec_hash"],
            "norm_fingerprint": self.bundle.extra["norm_fingerprint"],
            "scaler": {"mean": float(self.scaler["mean"]), "std": float(self.scaler["std"]),
                       "n": int(self.scaler["n"]), "fit_split": self.scaler["fit_split"]},
            "official_test_loaded": False,
        }


def make_task(name: str, device):
    if name == "zinc":
        return ZincTask(device)
    if name == "mollipo":
        return LipoTask(device)
    raise KeyError(name)


def recipe_plan(task) -> dict[str, Any]:
    """Machine-readable plan, identical for the three arms of one task."""
    return {
        "task": task.name,
        "recipe_source": task.recipe["source"],
        "epochs": int(task.recipe["epochs"]),
        "prefix_epochs": int(task.recipe["prefix_epochs"]),
        "freeze_epoch": int(task.recipe["freeze_epoch"]),
        "batch_size": int(task.recipe["batch_size"]),
        "eval_batch_size": int(task.recipe["eval_batch_size"]),
        "steps_per_epoch": int(task.steps_per_epoch),
        "total_steps": int(task.total_steps),
        "warmup_steps": int(task.warmup_steps),
        "peak_lr": float(task.recipe["peak_lr"]),
        "min_lr": float(task.recipe["min_lr"]),
        "weight_decay": float(task.recipe["weight_decay"]),
        "grad_clip": float(task.recipe["grad_clip"]),
        "loss": task.recipe["loss"],
        "schedule": task.recipe["schedule"],
        "betas": None if task.recipe["betas"] is None else list(task.recipe["betas"]),
        "eps": None if task.recipe["eps"] is None else float(task.recipe["eps"]),
        "data_order_seed": int(task.recipe["data_order_seed"]),
        "seed": int(S.SEED),
        "metric": task.recipe["metric"],
        "selection": task.recipe["selection"],
        "splits_evaluated": list(S.SPLITS),
        "scope": {
            "hidden": int(S.HIDDEN),
            "keep_per_group": int(S.KEEP_PER_GROUP),
            "drop_per_group": int(S.DROP_PER_GROUP),
            "group_sizes": S.group_sizes(task.name),
            "null_perm_seed": int(S.NULL_PERM_SEED),
            "active_slots": S.active_slot_count(task.name),
            "removed_slots": S.removed_slot_count(task.name),
            "projection": "after every AdamW update until freeze, then frozen",
        },
        "test_accessed": False,
    }

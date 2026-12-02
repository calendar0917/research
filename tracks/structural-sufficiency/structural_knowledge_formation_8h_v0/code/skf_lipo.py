"""MolLipo cross-task stage: L-COMMON + the same 8x24 block gain, same 4-step inference.

The model is the already-validated ``L-COMMON`` arm (LCRC-C1 ``LocalTrunk`` +
``CommonReader``).  The *only* change is the same multiplicative gain on the
192-d SiLU hidden activation of ``LocalTrunk.local.mlp``:

    z_v = SiLU(A x_v + a) ; z_v_mod = z_v * repeat_interleave(1 + 0.5 tanh(w[g(v)]), 24)
    h_v = LayerNorm(B z_v_mod + b) ; dropout 0.10 ; zero-pad 64 -> 128 ; CommonReader

Structure identity uses **all 9 OGB atom categorical fields and all 3 bond
categorical fields** (the frozen graph-cache tensors, which are index-aligned
with the LCRC cache; verified in the CPU gate).

Losses (historical ``Rf`` recipe): outer standardised-y MSE, inner objective
standardised-y MSE + ``lambda_A mean(u^2)``.  Evaluation converts back to raw-y
RMSE, the primary metric for this dataset.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import skf_common as S
import skf_models as M
import skf_solver as SOL
import skf_struct as ST

LIPO = S.LIPO_CODE
import sys as _sys  # noqa: E402

if str(LIPO) not in _sys.path:
    _sys.path.insert(0, str(LIPO))

import crc_common as CC  # noqa: E402
import crc_data as CD  # noqa: E402

EPOCHS = 360
BATCH = 128
STEPS_PER_EPOCH = 27
TOTAL_UPDATES = EPOCHS * STEPS_PER_EPOCH
PEAK_LR = 3e-4
MIN_LR = 1e-5
WD = 1e-3
CLIP = 5.0
EVAL_EVERY = 10
SUPPORT = S.SUPPORT_SIZE

ARMS = {
    "L-BASE": {"kind": "base"},
    "L-E-R": {"kind": "erm", "grouping": "REAL"},
    "L-E-G": {"kind": "erm", "grouping": "GLOBAL"},
    "L-I-R": {"kind": "infer", "grouping": "REAL"},
    "L-I-N": {"kind": "infer", "grouping": "NULL"},
    "L-I-G": {"kind": "infer", "grouping": "GLOBAL"},
    "L-I-RC": {"kind": "infer", "grouping": "REAL", "coupling": True},
    "L-I-NC": {"kind": "infer", "grouping": "NULL", "coupling": True},
}


def lr_at(step: int) -> float:
    span = max(1, TOTAL_UPDATES)
    progress = min(1.0, max(0.0, float(step) / float(span)))
    return MIN_LR + 0.5 * (PEAK_LR - MIN_LR) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# exact ego identities from the 9 + 3 categorical fields
# ---------------------------------------------------------------------------

def lipo_identities(bundle, split: str, shared=None):
    g = bundle.gine[split]
    atom_feat = np.asarray(g["atom_feat"])
    bond_feat = np.asarray(g["bond_feat"])
    node_ptr = np.asarray(g["node_ptr"], dtype=np.int64)
    bond_ptr = np.asarray(g["bond_ptr"], dtype=np.int64)
    bond_u = np.asarray(g["bond_u"], dtype=np.int64)
    bond_v = np.asarray(g["bond_v"], dtype=np.int64)
    n_mol = len(node_ptr) - 1
    if shared is None:
        shared = {"key_index": {}, "keys": []}
    key_index, keys = shared["key_index"], shared["keys"]
    total = int(node_ptr[-1])
    r1 = np.zeros(total, dtype=np.int32)
    r2 = np.zeros(total, dtype=np.int32)
    mol_of = np.zeros(total, dtype=np.int32)
    for mol in range(n_mol):
        a0, a1 = int(node_ptr[mol]), int(node_ptr[mol + 1])
        n = a1 - a0
        b0, b1 = int(bond_ptr[mol]), int(bond_ptr[mol + 1])
        adj = [[] for _ in range(n)]
        for e in range(b0, b1):
            u, v = int(bond_u[e]), int(bond_v[e])
            key = tuple(int(x) for x in bond_feat[e])
            adj[u].append((v, key))
            adj[v].append((u, key))
        for v in range(n):
            adj[v].sort()
        colors = [tuple(int(x) for x in atom_feat[a0 + i]) for i in range(n)]
        mol_of[a0:a1] = mol
        for root in range(n):
            for radius, out in ((1, r1), (2, r2)):
                nodes, edges = ST.ego(n, adj, root, radius)
                cert = ST.certificate(len(nodes), nodes.index(root),
                                      [colors[i] for i in nodes], edges)
                idx = key_index.get(cert)
                if idx is None:
                    idx = len(keys)
                    key_index[cert] = idx
                    keys.append(cert)
                out[a0 + root] = idx
    return {"r1_id": r1, "r2_id": r2, "atom_mol": mol_of, "keys": keys,
            "n_molecules": n_mol, "n_atoms": total}


def prepare_registry(bundle=None, out_npz=None, out_json=None) -> dict:
    bundle = bundle or CD.load_bundle()
    shared = {"key_index": {}, "keys": []}
    tr = lipo_identities(bundle, "train", shared)
    n_train_keys = len(shared["keys"])
    va = lipo_identities(bundle, "valid", shared)
    n_all = len(shared["keys"])
    r2_to_r1 = np.full(n_all, -1, dtype=np.int64)
    conflicts = 0
    for r1, r2 in zip(tr["r1_id"].tolist(), tr["r2_id"].tolist()):
        if r2_to_r1[r2] < 0:
            r2_to_r1[r2] = r1
        elif r2_to_r1[r2] != r1:
            conflicts += 1
    for r1, r2 in zip(va["r1_id"].tolist(), va["r2_id"].tolist()):
        if r2_to_r1[r2] < 0:
            r2_to_r1[r2] = r1
        elif r2_to_r1[r2] != r1:
            conflicts += 1
    n_groups = S.N_STRUCTURE_GROUPS
    real_map, counts = ST.real_registry(tr["r1_id"], shared["keys"], n_groups)
    null_map, null_report = ST.null_registry(
        shared["keys"], tr["r1_id"], tr["r2_id"], tr["atom_mol"], real_map, r2_to_r1, n_groups)
    if null_map is None:
        null_resolved = None
        train_null = np.zeros_like(tr["r1_id"], dtype=np.int8)
        valid_null = np.zeros_like(va["r1_id"], dtype=np.int8)
    else:
        occ = null_report["chosen"]["group_occurrence"]
        null_resolved = ST.resolve_mapping(shared["keys"], tr["r2_id"], null_map, occ)
        train_null = null_resolved[tr["r2_id"]].astype(np.int8)
        valid_null = null_resolved[va["r2_id"]].astype(np.int8)
    arrays = {
        "train_r1_id": tr["r1_id"], "train_r2_id": tr["r2_id"],
        "valid_r1_id": va["r1_id"], "valid_r2_id": va["r2_id"],
        "train_atom_mol": tr["atom_mol"],
        "train_group_real": real_map[tr["r1_id"]].astype(np.int8),
        "valid_group_real": real_map[va["r1_id"]].astype(np.int8),
        "train_group_null": train_null, "valid_group_null": valid_null,
        "real_map": real_map,
        "null_map": (null_resolved if null_resolved is not None
                     else np.full(n_all, -1, dtype=np.int8)),
    }
    npz = Path(out_npz) if out_npz else (S.DATA / "lipo_structure_registry.npz")
    S.ensure_dir(npz.parent)
    np.savez_compressed(npz, **arrays)
    payload = {
        "dataset": "ogbg-mollipo",
        "train_molecules": 3360, "valid_molecules": 420,
        "train_atoms": int(tr["n_atoms"]), "valid_atoms": int(va["n_atoms"]),
        "train_key_count": int(n_train_keys), "all_key_count": int(n_all),
        "r1_r2_conflicts": int(conflicts),
        "null_available": bool(null_map is not None),
        "null": {k: v for k, v in null_report.items() if k != "candidate_summary"},
        "arrays": {k: S.array_hash(v) for k, v in arrays.items()},
        "npz": {"path": S.track_rel(npz), "sha256": S.sha256_file(npz)},
        "atom_fields": 9, "bond_fields": 3,
    }
    S.write_json(Path(out_json) if out_json else (S.ANALYSIS / "lipo_structure_registry.json"),
                 payload)
    return payload


def registry() -> dict[str, np.ndarray]:
    path = S.DATA / "lipo_structure_registry.npz"
    with np.load(path) as h:
        return {k: h[k] for k in h.files}


def groups_for(arm: str):
    spec = ARMS[arm]
    reg = registry()
    if spec["kind"] == "base":
        return None, None
    if spec["grouping"] == "GLOBAL":
        return (np.zeros(int(reg["train_group_real"].size), dtype=np.int8),
                np.zeros(int(reg["valid_group_real"].size), dtype=np.int8))
    key = spec["grouping"].lower()
    return reg[f"train_group_{key}"], reg[f"valid_group_{key}"]


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------

def build_arm_objects():
    """The historical L-COMMON arm (bit-identical seed-0 construction).

    ``crc_models.canonical_c1_state`` reproduces the canonical C1 trunk state on
    the seed stream and ``crc_models.build_reader`` the historical common
    reader; ``LCommonArm`` then combines them exactly as in the confirmation
    round.
    """
    import crc_models as CM

    bundle = CD.load_bundle()
    spec, norm = bundle.spec, bundle.norm
    _cr_common, cr_models, _dissect = CM._rc()
    trunk = cr_models.LocalTrunk(spec, norm)
    trunk.load_canonical(CM.canonical_c1_state(spec, norm, S.SEED))
    reader = CM.build_reader(norm, S.SEED)
    return bundle, CM.LCommonArm(trunk, reader)


class ModLipo(torch.nn.Module):
    def __init__(self, base_arm, n_groups: int, *, persistent_w: bool = False,
                 coupling: bool = False):
        super().__init__()
        self.arm = base_arm
        self.n_groups = int(n_groups)
        self.w = torch.nn.Parameter(torch.zeros(n_groups, S.N_FUNCTION_BLOCKS)) \
            if persistent_w else None
        self.coupling = M.Coupling(n_groups) if coupling else None

    # -- pieces ---------------------------------------------------------
    def _enc(self):
        return self.arm.encoder

    def encode_x(self, batch):
        enc = self._enc()
        a, b, scal = enc.encode(batch)
        _h, aux = enc.local(batch, a, b, scal)
        return aux["local_input"]

    def hidden_from_x(self, x, w, atom_group=None, *, dropout: bool = False):
        enc = self._enc()
        lins = enc.local.mlp.lins
        z = F.silu(F.linear(x, lins[0].weight, lins[0].bias))
        if atom_group is None:
            gain = M.gains_from_w(w)[0].unsqueeze(0).expand(z.shape[0], -1)
        else:
            gain = M.gains_from_w(w)[atom_group]
        gain = gain.repeat_interleave(S.BLOCK_WIDTH, dim=1)
        h = enc.local.norm(F.linear(z * gain, lins[1].weight, lins[1].bias))
        if dropout:
            h = enc.drop(h)
        return h

    def predict(self, h, batch):
        enc = self._enc()
        pad = torch.zeros((h.shape[0], CC.COMMON_WIDTH - h.shape[1]),
                          dtype=h.dtype, device=h.device)
        hp = torch.cat([h, pad], dim=1)
        parts = self.arm.reader.parts(hp, batch["atom_batch"], int(batch["n_graphs"]), batch)
        return parts["pred_std"], parts

    def forward_full(self, batch, w, *, dropout: bool = False):
        x = self.encode_x(batch)
        h = self.hidden_from_x(x, w, batch.get("atom_group"), dropout=dropout)
        pred, parts = self.predict(h, batch)
        return pred, {"x": x, "h": h, **parts}

    def forward_cached(self, x, batch, w):
        h = self.hidden_from_x(x, w, batch.get("atom_group"), dropout=False)
        pred, parts = self.predict(h, batch)
        return pred, {"h": h, **parts}

    def effective_w(self, u):
        return u if self.coupling is None else self.coupling(u)

    def param_breakdown(self):
        theta = int(sum(p.numel() for n, p in self.named_parameters()
                        if not n.startswith("coupling")))
        state = 0 if self.w is None else int(self.w.numel())
        coupling = 0 if self.coupling is None else int(sum(
            p.numel() for p in self.coupling.parameters()))
        return {"parameters_theta": theta, "parameters_state": state,
                "parameters_coupling": coupling,
                "parameters_total": theta + state + coupling}


# ---------------------------------------------------------------------------
# collate with per-atom structure groups
# ---------------------------------------------------------------------------

class LipoObjective:
    """``J_A(u) = mean((pred_std - y_std)^2) + lambda_A mean(u^2)``."""

    def __init__(self, model, x_sup, batch_sup, y_sup, lam):
        self.model = model
        self.x_sup = x_sup
        self.batch_sup = batch_sup
        self.y_sup = y_sup
        self.lam = float(lam)

    def __call__(self, u):
        w = self.model.effective_w(u)
        pred, _ = self.model.forward_cached(self.x_sup, self.batch_sup, w)
        return ((pred - self.y_sup) ** 2).mean() + self.lam * (u * u).mean()


def lipo_full_objective(model, chunks, u, lam, n_total, need_grad):
    total = 0.0
    gacc = torch.zeros_like(u) if need_grad else None
    for x, batch, y in chunks:
        w = model.effective_w(u)
        pred, _ = model.forward_cached(x, batch, w)
        s = ((pred - y) ** 2).sum()
        total += float(s.detach())
        if need_grad:
            gacc = gacc + torch.autograd.grad(s, u, retain_graph=False)[0]
    value = total / float(n_total) + lam * float((u * u).mean().detach())
    if not need_grad:
        return value, None
    return value, gacc / float(n_total) + lam * 2.0 * u / float(u.numel())


def solve_full_train_lipo(model, chunks, n_total, alphas, device):
    lam = S.INNER_LAMBDA_SCALE / float(n_total)
    u = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS, dtype=torch.float32, device=device)
    info = {"betas": [], "objective": [], "grad_norm": [], "n_total": n_total}
    with SOL._NoParamGrad(model):
        for alpha in alphas:
            u = u.detach().requires_grad_(True)
            value, grad = lipo_full_objective(model, chunks, u, lam, n_total, True)
            info["objective"].append(float(value))
            gnorm = torch.sqrt((grad * grad).mean())
            info["grad_norm"].append(float(gnorm.detach()))
            direction = grad / torch.clamp(gnorm, min=S.INNER_GRAD_FLOOR)
            tol = 1e-7 * max(1.0, abs(value))
            chosen, best = 0.0, None
            for beta in S.INNER_BETAS:
                if beta == 0.0:
                    break
                cand = (u - beta * alpha * direction).detach()
                v, _ = lipo_full_objective(model, chunks, cand, lam, n_total, False)
                if np.isfinite(v) and v <= value + tol:
                    chosen, best = float(beta), cand
                    break
            info["betas"].append(chosen)
            if best is not None:
                u = best
        return u.detach(), info


def collate(bundle, split: str, rows, group) -> dict:
    batch = CD.collate(bundle, split, np.asarray(rows, dtype=np.int64))
    if group is not None:
        node_ptr = np.asarray(bundle.gine[split]["node_ptr"], dtype=np.int64)
        rows = np.asarray(rows, dtype=np.int64)
        idx = np.concatenate([np.arange(int(node_ptr[r]), int(node_ptr[r + 1]), dtype=np.int64)
                              for r in rows])
        batch["atom_group"] = torch.from_numpy(np.asarray(group)[idx].astype(np.int64))
    return batch


def to_device(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def support_plan_lipo(epoch: int, order: np.ndarray, n_rows: int = 3360) -> np.ndarray:
    rng = np.random.default_rng(S.SEED + S.SUPPORT_RNG_OFFSET + int(epoch))
    n_batches = int(math.ceil(n_rows / BATCH))
    plan = np.empty((n_batches, SUPPORT), dtype=np.int64)
    for b in range(n_batches):
        query = order[b * BATCH:(b + 1) * BATCH]
        blocked = np.zeros(n_rows, dtype=bool)
        blocked[query] = True
        taken = blocked.copy()
        picked = np.empty(SUPPORT, dtype=np.int64)
        n = 0
        while n < SUPPORT:
            draw = rng.integers(0, n_rows, size=max(64, (SUPPORT - n) * 2))
            for d in draw.tolist():
                if taken[d]:
                    continue
                taken[d] = True
                picked[n] = d
                n += 1
                if n == SUPPORT:
                    break
        plan[b] = picked
    return plan


# ---------------------------------------------------------------------------
# evaluation / deployment
# ---------------------------------------------------------------------------

def predict(model, bundle, split, rows, group, w, device, batch_size=256, raw=True,
            native=False):
    model.eval()
    rows = np.asarray(rows, dtype=np.int64)
    out = []
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = rows[start:start + batch_size]
            batch = to_device(collate(bundle, split, chunk, group), device)
            if native:
                pred = model(batch)
            else:
                pred, _ = model.forward_full(batch, w)
            out.append(pred.detach().float().cpu().numpy().reshape(-1))
    pred = np.concatenate(out) if out else np.zeros(0, dtype=np.float32)
    if raw:
        pred = pred * float(bundle.scaler["std"]) + float(bundle.scaler["mean"])
    return pred


def deploy_eval(model, arm, bundle, group_train, group_valid, device, chunk_rows=1024):
    spec = ARMS[arm]
    n_train = 3360
    rows_train = np.arange(n_train, dtype=np.int64)
    y_std = np.asarray(bundle.y_std["train"], dtype=np.float32)
    t0 = time.perf_counter()
    out: dict[str, Any] = {"arm": arm}
    if spec["kind"] == "infer":
        chunks = []
        with torch.no_grad():
            for start in range(0, n_train, chunk_rows):
                rows = rows_train[start:start + chunk_rows]
                batch = to_device(collate(bundle, "train", rows, group_train), device)
                chunks.append((model.encode_x(batch), batch,
                               torch.as_tensor(y_std[rows], dtype=torch.float32, device=device)))
        u, sinfo = solve_full_train_lipo(model, chunks, n_train, list(S.INNER_ALPHAS), device)
        w = SOL.deploy_w(model, u)
        out["u_full"] = u.cpu().numpy()
        out["w_full"] = w.cpu().numpy()
        out["solve"] = sinfo
        with torch.no_grad():
            preds = []
            for x, batch, y in chunks:
                p, _ = model.forward_cached(x, batch, w)
                preds.append((p * float(bundle.scaler["std"]) + float(bundle.scaler["mean"])).cpu().numpy())
            pred_train = np.concatenate(preds)
        del chunks
    else:
        w = None if spec["kind"] == "base" else model.w.detach()
        pred_train = predict(model, bundle, "train", rows_train, group_train, w, device,
                             native=(spec["kind"] == "base"))
        if w is not None:
            out["w_final"] = w.cpu().numpy()
    y_train_raw = np.asarray(bundle.targets_raw["train"], dtype=np.float64)
    out["train_rmse"] = float(np.sqrt(np.mean((pred_train - y_train_raw) ** 2)))
    rows_valid = np.arange(int(bundle.caches["valid"]["n_molecules"]), dtype=np.int64)
    pred = predict(model, bundle, "valid", rows_valid, group_valid, w, device,
                   native=(spec["kind"] == "base"))
    y_valid = np.asarray(bundle.targets_raw["valid"], dtype=np.float64)
    out["valid_rmse"] = float(np.sqrt(np.mean((pred - y_valid) ** 2)))
    out["valid_mae"] = float(np.mean(np.abs(pred - y_valid)))
    out["valid_pred"] = pred
    out["seconds"] = float(time.perf_counter() - t0)
    return out


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------

def run_arm(arm: str, *, epochs: int, device: str, out_dir: Path | None = None,
            resume: bool = True) -> dict:
    spec = ARMS[arm]
    out = Path(out_dir) if out_dir else (S.RUNS / f"lipo_{arm.lower().replace('-', '_')}")
    S.ensure_dir(out)
    bundle, base_arm = build_arm_objects()
    group_train, group_valid = groups_for(arm)
    theta_state = {k: v.detach().clone() for k, v in base_arm.state_dict().items()}
    if spec["kind"] == "base":
        model = base_arm.to(device)
        n_groups = 1
    else:
        n_groups = 1 if spec["grouping"] == "GLOBAL" else S.N_STRUCTURE_GROUPS
        torch.manual_seed(S.SEED)
        model = ModLipo(base_arm, n_groups, persistent_w=(spec["kind"] == "erm"),
                        coupling=bool(spec.get("coupling", False)))
        model.to(device)
    arm_state = (model.state_dict() if spec["kind"] == "base" else model.arm.state_dict())
    init_sha = S.sha256_bytes(b"".join(v.detach().cpu().numpy().tobytes()
                                       for k, v in sorted(arm_state.items())))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=PEAK_LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=WD)
    if int(sum(p.numel() for g in opt.param_groups for p in g["params"])) != int(
            sum(p.numel() for p in model.parameters())):
        raise RuntimeError("optimizer does not cover all parameters")
    n_train = 3360
    y_std = np.asarray(bundle.y_std["train"], dtype=np.float32)
    lam_state = 0.01 * 256.0 / n_train
    rng = np.random.default_rng(S.SEED)
    curve: list[dict] = []
    best = {"valid_rmse": float("inf"), "epoch": -1, "train_rmse": None}
    epoch_start, global_step, elapsed_prior = 1, 0, 0.0
    res_path = out / "resumable.pt"
    if resume and res_path.exists():
        ck = torch.load(res_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        rng.bit_generator.state = ck["rng_state"]
        epoch_start = int(ck["epoch"]) + 1
        global_step = int(ck["global_step"])
        curve, best = ck["curve"], ck["best"]
        elapsed_prior = float(ck.get("elapsed_seconds", 0.0))
        S.log(f"[{arm}] resumed at epoch {epoch_start}")
    started = time.perf_counter()
    rows = np.arange(n_train, dtype=np.int64)
    for epoch in range(epoch_start, int(epochs) + 1):
        model.train()
        order = rng.permutation(rows)
        plan = support_plan_lipo(epoch, order) if spec["kind"] == "infer" else None
        for b, start in enumerate(range(0, n_train, BATCH)):
            chunk = order[start:start + BATCH]
            global_step += 1
            for g in opt.param_groups:
                g["lr"] = lr_at(global_step)
            batch = to_device(collate(bundle, "train", chunk, group_train), device)
            y = torch.as_tensor(y_std[chunk], dtype=torch.float32, device=device)
            if spec["kind"] == "infer":
                sup = plan[b]
                batch_s = to_device(collate(bundle, "train", sup, group_train), device)
                y_s = torch.as_tensor(y_std[sup], dtype=torch.float32, device=device)
                x_s = model.encode_x(batch_s)
                obj = LipoObjective(model, x_s, batch_s, y_s,
                                    S.INNER_LAMBDA_SCALE / len(sup))
                u0 = torch.zeros(model.n_groups, S.N_FUNCTION_BLOCKS,
                                 dtype=torch.float32, device=device).requires_grad_(True)
                u, info = SOL.inner_solve(obj, u0)
                w = model.effective_w(u)
                pred, _ = model.forward_full(batch, w, dropout=True)
                loss = F.mse_loss(pred.view(-1), y.view(-1))
            elif spec["kind"] == "base":
                pred = model(batch)
                loss = F.mse_loss(pred.view(-1), y.view(-1))
            else:
                pred, _ = model.forward_full(batch, model.w, dropout=True)
                loss = F.mse_loss(pred.view(-1), y.view(-1)) + lam_state * (model.w ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, CLIP)
            opt.step()
        if epoch % EVAL_EVERY == 0 or epoch == int(epochs):
            dep = deploy_eval(model, arm, bundle, group_train, group_valid, device)
            entry = {"epoch": epoch, "valid_rmse": dep["valid_rmse"],
                     "valid_mae": dep["valid_mae"], "train_rmse": dep["train_rmse"],
                     "deploy_seconds": dep["seconds"], "global_step": global_step,
                     "lr": float(lr_at(global_step))}
            if "w_full" in dep:
                wf = dep["w_full"]
                entry["rms_u"] = float(np.sqrt(np.mean(dep["u_full"] ** 2)))
                entry["rms_w"] = float(np.sqrt(np.mean(wf ** 2)))
                entry["gain_min"] = float((1 + 0.5 * np.tanh(wf)).min())
                entry["gain_max"] = float((1 + 0.5 * np.tanh(wf)).max())
                entry["solve_betas"] = dep["solve"]["betas"]
            curve.append(entry)
            if entry["valid_rmse"] < best["valid_rmse"] - 1e-12:
                best = {"valid_rmse": entry["valid_rmse"], "epoch": epoch,
                        "train_rmse": entry["train_rmse"]}
                S.atomic_save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                               "epoch": epoch, "valid_rmse": entry["valid_rmse"], "arm": arm},
                              out / "best.pt")
            S.atomic_save({"model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                           "optimizer": opt.state_dict(), "rng_state": rng.bit_generator.state,
                           "epoch": epoch, "global_step": global_step, "curve": curve,
                           "best": best,
                           "elapsed_seconds": elapsed_prior + (time.perf_counter() - started),
                           "arm": arm}, res_path)
            S.log(f"[{arm}] epoch {epoch:3d} valid RMSE {entry['valid_rmse']:.6f} "
                  f"best {best['valid_rmse']:.6f}@{best['epoch']} ({dep['seconds']:.1f}s)")
    wall = elapsed_prior + (time.perf_counter() - started)
    vals = [c["valid_rmse"] for c in curve]
    res = {
        "dataset": "mollipo", "arm": arm, "seed": S.SEED, "kind": spec["kind"],
        "grouping": spec.get("grouping"), "coupling": bool(spec.get("coupling", False)),
        "epochs_requested": int(epochs), "epochs_completed": int(curve[-1]["epoch"]) if curve else 0,
        "global_step": int(global_step), "best_epoch": int(best["epoch"]),
        "best_valid": float(best["valid_rmse"]), "endpoint_valid": float(vals[-1]) if vals else None,
        "mean_last3_grid_valid": float(np.mean(vals[-3:])) if vals else None,
        "best_valid_mae": float(min(c["valid_mae"] for c in curve)) if curve else None,
        "train_metric_at_best": best.get("train_rmse"),
        "train_metric_at_final": float(curve[-1]["train_rmse"]) if curve else None,
        "wall_seconds": float(wall), "curve": curve, "init_state_sha256": init_sha,
        "parameters": (model.param_breakdown() if spec["kind"] != "base" else
                       {"parameters_theta": int(sum(p.numel() for p in model.parameters())),
                        "parameters_state": 0, "parameters_coupling": 0,
                        "parameters_total": int(sum(p.numel() for p in model.parameters()))}),
        "environment": S.env_summary(),
        "test_accessed": False,
    }
    S.write_json(out / "train.json", res)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default=None, choices=list(ARMS) + [None])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--prepare", action="store_true")
    args = ap.parse_args(argv)
    if args.prepare:
        payload = prepare_registry()
        print({k: payload[k] for k in ("train_key_count", "all_key_count",
                                      "r1_r2_conflicts", "null_available")})
        return 0
    if not args.arm:
        ap.error("--arm is required unless --prepare")
    res = run_arm(args.arm, epochs=args.epochs, device=args.device,
                  out_dir=Path(args.out) if args.out else None)
    print({k: res[k] for k in ("arm", "epochs_completed", "best_epoch", "best_valid",
                               "endpoint_valid", "mean_last3_grid_valid")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

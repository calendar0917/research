"""Seed-1 confirmation, part B: the two conditional supervised runs.

Only the *training set* differs between the arms.  Everything else is the
historical Recipe B platform, unchanged from v0:

* model ``zinc_recipe_trunk_v2/ad2_models.P3NullModel`` (413,505 parameters);
* the frozen seed-0 masked-SSL encoder, loaded for both arms;
* ``zinc_arch_discovery_v1/ad_train.collate(..., candidate="P3N")``;
* batch 128, 600 epochs, raw-``y`` L1, AdamW (1e-3 -> 1e-5 cosine after a
  500-update linear warm-up, wd 1e-5, betas (0.9,0.999), eps 1e-8, clip 5);
* the historical ``zct_support.fit_batches`` donor-slot schedule, so both arms
  see the same B0 molecules in the same order at the same positions and 451
  donor slots per epoch;
* selection by **M** MAE only (historical Monitor set), plus a final-epoch
  checkpoint.

The supervised seed is 1.  Both arms use it, so the initial state and the batch
order are shared; only donor identities differ.  No seed-0 supervised
checkpoint is loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import pst1_common as C  # noqa: E402
import ad_common as AC  # noqa: E402
import ad_data as D  # noqa: E402
import ad_train as T1  # noqa: E402
import pst_support as SP  # noqa: E402
import zct_support as ZS  # noqa: E402
import zct_train as ZT  # noqa: E402

ARMS = ("PART", "CONTROL")
RECIPE = dict(T1.RECIPE_VARIANTS["B"])
BATCH_SIZE = int(RECIPE["batch_size"])
EPOCHS = int(RECIPE["epochs"])
WARMUP = int(RECIPE["warmup_steps"])
LR = float(RECIPE["lr"])
MIN_LR = float(RECIPE["min_lr"])
WD = float(RECIPE["weight_decay"])
CLIP = float(RECIPE["grad_clip"])
EPS = 1e-8
BETAS = (0.9, 0.999)


def _batch_signature(batches: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    sizes = np.asarray([[len(b), len(d)] for b, d in batches], dtype=np.int64)
    h = hashlib.sha256()
    h.update(sizes.tobytes())
    for b, d in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes())
    return {
        "n_batches": int(len(batches)),
        "size_sha256": hashlib.sha256(sizes.tobytes()).hexdigest(),
        "b0_rows_sha256": h.hexdigest(),
        "rows_per_epoch": int(sizes.sum()),
        "donor_slots": int(sizes[:, 1].sum()),
        "b0_slots": int(sizes[:, 0].sum()),
    }


@torch.no_grad()
def forward_mode_check(model, cache: Mapping[str, Any], rows: np.ndarray, device) -> dict[str, float]:
    """Training-mode vs evaluation-mode forward on one fixed batch (dropout = 0)."""
    batch = T1._to_device(T1.collate(cache, rows, "P3N"), device)
    model.train()
    a = model(batch).detach().clone()
    model.eval()
    b = model(batch).detach().clone()
    model.train()
    d = (a - b).abs()
    return {"max_abs_diff_train_vs_eval": float(d.max()) if d.numel() else 0.0,
            "mean_abs_diff_train_vs_eval": float(d.mean()) if d.numel() else 0.0}


def train(arm: str, seed: int, device, out: Path, epochs: int = EPOCHS) -> dict[str, Any]:
    if arm not in ARMS:
        raise ValueError(arm)
    gate_path = C.SUPPORT_AUDIT
    C.require(gate_path.exists(), f"support audit missing: {gate_path}")
    C.require(C.json_load(gate_path)["verdict"] == "PASS",
              "support intervention gate is not PASS; training is forbidden")
    sel, audit = SP.load_selection()
    sup, manifest = ZS.load_support()
    base_rows = np.asarray(sel["b0"], dtype=np.int64)
    donor_rows = np.asarray(sel["d_part" if arm == "PART" else "d_control"], dtype=np.int64)
    monitor = np.asarray(sup["monitor"], dtype=np.int64)
    rows_fit = np.sort(np.concatenate([base_rows, donor_rows]))
    C.require(base_rows.size == C.B0_SIZE and donor_rows.size == C.N_PAIRS
              and rows_fit.size == C.F_SIZE, "training-set sizes changed")
    C.require(C.sha256_array(base_rows) == C.EXPECTED_B0_SHA256, "B0 row ids changed")
    expected_donor = (C.EXPECTED_D_PART_SHA256 if arm == "PART" else C.EXPECTED_D_CONTROL_SHA256)
    C.require(C.sha256_array(donor_rows) == expected_donor, "donor row ids changed")
    C.require(C.sha256_array(monitor) == C.EXPECTED_MONITOR_SHA256, "M row ids changed")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    norm = D.load_norm()
    cache = D.load_cache("train")
    y = np.asarray(cache["labels"], dtype=np.float64)
    C.require(int(cache["n_molecules"]) == 10000, "train cache changed")
    C.require(C.sha256_array(np.asarray(cache["labels"])) == C.EXPECTED_TRAIN_LABELS_SHA256,
              "training labels changed")

    model, info = ZT.build_model(norm, seed, device)
    init_hash = AC.state_hash(model)
    if int(seed) == C.SEED:
        C.require(init_hash == C.EXPECTED_INIT_S1,
                  f"seed-1 initial state changed: {init_hash[:16]}")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    steps = math.ceil(rows_fit.size / BATCH_SIZE)
    total_updates = steps * epochs
    curve: list[dict[str, Any]] = []
    best = {"mae": float("inf"), "epoch": -1}
    started = time.perf_counter()
    signatures: list[dict[str, Any]] = []
    mode_check: dict[str, float] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        batches = ZS.fit_batches(base_rows, donor_rows, epoch, seed)
        sig = _batch_signature(batches)
        C.require(sig["donor_slots"] == C.N_PAIRS and sig["b0_slots"] == C.B0_SIZE,
                  "donor-slot schedule changed")
        signatures.append(sig)
        if mode_check is None:
            mode_check = forward_mode_check(model, cache, np.concatenate([base_rows[:64], donor_rows[:64]]),
                                            device)
        err, cnt = 0.0, 0
        for k_batch, (b_rows, d_rows) in enumerate(batches):
            rows = np.concatenate([b_rows, d_rows])
            batch = T1._to_device(T1.collate(cache, rows, "P3N"), device)
            target = torch.as_tensor(y[rows], dtype=torch.float32, device=device)
            pred = model(batch)
            loss = F.l1_loss(pred.view(-1), target.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            if not math.isfinite(float(gn)):
                raise RuntimeError("non-finite gradient")
            step = (epoch - 1) * steps + k_batch + 1
            rate = AC.cosine_with_warmup_lr(step, total_updates, WARMUP, LR, MIN_LR)
            for group in opt.param_groups:
                group["lr"] = rate
            opt.step()
            err += float((pred.detach().view(-1) - target).abs().sum())
            cnt += len(rows)
        monitor_mae = float(T1.evaluate(model, cache, monitor, candidate="P3N", device=device,
                                       batch_size=256)[1])
        sec = time.perf_counter() - started
        curve.append({"epoch": int(epoch), "online_train_mae": err / cnt,
                      "monitor_mae": monitor_mae, "lr": rate, "steps": steps,
                      "batch_sig_sha256": sig["size_sha256"], "elapsed_seconds": sec})
        if monitor_mae < best["mae"]:
            best = {"mae": monitor_mae, "epoch": int(epoch)}
            AC.atomic_torch_save({"state_dict": AC.cpu_state(model), "epoch": int(epoch),
                                 "monitor_mae": monitor_mae, "arm": arm, "seed": int(seed),
                                 "updates": int(step), "init_state_sha256": init_hash},
                                out / "best_M.pt")
        C.log(f"[{arm} s{seed}] ep={epoch:03d} M={monitor_mae:.6f} train={err / cnt:.6f} "
              f"lr={rate:.3e} best={best['mae']:.6f}@{best['epoch']} {sec:.1f}s")

    AC.atomic_torch_save({"state_dict": AC.cpu_state(model), "epoch": int(epochs),
                         "monitor_mae": float(monitor_mae), "arm": arm, "seed": int(seed),
                         "updates": int(total_updates), "init_state_sha256": init_hash},
                        out / "final.pt")
    final_monitor = float(T1.evaluate(model, cache, monitor, candidate="P3N", device=device,
                                      batch_size=256)[1])
    preflight_path = C.ANALYSIS / "preflight.json"
    result = {
        "schema": "pst-v1-train-v1",
        "arm": arm,
        "seed": int(seed),
        "historical_round": "partial-structural-supervision-transfer-v0",
        "rows": int(rows_fit.size),
        "b0_rows": int(base_rows.size),
        "donor_rows": int(donor_rows.size),
        "steps_per_epoch": int(steps),
        "epochs": int(epochs),
        "updates": int(total_updates),
        "recipe": {**{k: RECIPE[k] for k in ("optimizer", "lr", "min_lr", "weight_decay",
                                             "batch_size", "epochs", "warmup_steps",
                                             "grad_clip", "dropout")}},
        "loss": "raw-y L1",
        "schedule": "ad_common.cosine_with_warmup_lr(step, total=33600, 500, 1e-3, 1e-5)",
        "betas": list(BETAS), "eps": EPS,
        "init_state_sha256": init_hash,
        "model_info": info,
        "parameter_count": int(info["parameters"]),
        "selection": "argmin(M MAE), strict <, earlier epoch on tie",
        "best_M": best,
        "final_M": final_monitor,
        "curve": curve,
        "batch_signature_first": signatures[0],
        "batch_signature_last": signatures[-1],
        "batch_signature_all_equal": bool(len({s["size_sha256"] for s in signatures}) == 1),
        "b0_order_distinct_epochs": int(len({s["b0_rows_sha256"] for s in signatures})),
        "b0_order_all_epochs_sha256": hashlib.sha256(
            "".join(s["b0_rows_sha256"] for s in signatures).encode()).hexdigest(),
        "forward_mode_check": mode_check,
        "data": {
            "base_rows_sha256": C.sha256_array(base_rows),
            "donor_rows_sha256": C.sha256_array(donor_rows),
            "monitor_rows_sha256": C.sha256_array(monitor),
            "train_labels_sha256": C.sha256_array(np.asarray(cache["labels"])),
            "official_valid_read": False,
            "official_test_read": False,
            "q_target_or_q_background_read": False,
        },
        "support_audit_sha256": C.sha256_file(C.SUPPORT_AUDIT),
        "support_audit_canonical_sha256": C.canonical_audit_digest(C.json_load(C.SUPPORT_AUDIT)),
        "preflight_sha256": C.sha256_file(preflight_path) if preflight_path.exists() else None,
        "wall_seconds": float(time.perf_counter() - started),
        "gpu_hours": None if str(device).startswith("cpu") else float(time.perf_counter() - started) / 3600.0,
        "device": str(device),
        "environment": C.env_state(),
        "git": C.git_state(),
    }
    C.json_dump(out / "train.json", result)
    C.log(f"[{arm} s{seed}] done best_M={best['mae']:.6f}@{best['epoch']} final_M={final_monitor:.6f} "
          f"wall={result['wall_seconds']:.1f}s")
    return result


def run_dir(arm: str, seed: int) -> Path:
    return C.RUNS / f"{arm}_s{int(seed)}"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out) if args.out else run_dir(args.arm, args.seed)
    if (out / "train.json").exists():
        C.log(f"{out} already complete")
        return 0
    train(args.arm, args.seed, torch.device(args.device), out, epochs=args.epochs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

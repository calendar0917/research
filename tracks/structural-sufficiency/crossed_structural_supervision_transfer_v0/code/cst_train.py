"""The two supervised arms (A on F_A, B on F_B), seed 0.

Only the *training set* differs.  Everything else is the historical Recipe B
platform:

* model ``zinc_recipe_trunk_v2/ad2_models.P3NullModel`` (413,505 parameters);
* the frozen seed-0 masked-SSL encoder, loaded for both arms;
* ``zinc_arch_discovery_v1/ad_train.collate(..., candidate="P3N")``;
* batch 128, 600 epochs, raw-``y`` L1, AdamW (1e-3 -> 1e-5 cosine after a
  500-update linear warm-up, wd 1e-5, betas (0.9,0.999), eps 1e-8, clip 5);
* the historical ``zct_support.fit_batches`` donor-slot schedule, so both arms
  see the same B0 molecules in the same order at the same positions and 451
  donor slots per epoch; the paired donors (D_A[i], D_B[i]) occupy the same
  slot because the *same* permutation is applied to both donor arrays;
* selection by **M** MAE only, plus a final-epoch checkpoint.

No label of Q_A, Q_B, Q_background or Official Valid is read.  Official Test is
never touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import cst_common as C
import ad_common as AC
import ad_data as D
import ad_train as T1
import zct_support as ZS
import zct_train as ZT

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


def _batch_signature(batches: Sequence[tuple[np.ndarray, np.ndarray]],
                     perm: np.ndarray) -> dict[str, Any]:
    sizes = np.asarray([[len(b), len(d)] for b, d in batches], dtype=np.int64)
    h = hashlib.sha256()
    h.update(sizes.tobytes())
    for b, _ in batches:
        h.update(np.asarray(b, dtype=np.int64).tobytes())
    return {
        "n_batches": int(len(batches)),
        "size_sha256": hashlib.sha256(sizes.tobytes()).hexdigest(),
        "b0_rows_sha256": h.hexdigest(),
        "b0_concat_sha256": C.sha256_array(np.concatenate([np.asarray(b, dtype=np.int64)
                                                           for b, _ in batches])),
        "donor_perm_sha256": C.sha256_array(np.asarray(perm, dtype=np.float32)),
        "rows_per_epoch": int(sizes.sum()),
        "donor_slots": int(sizes[:, 1].sum()),
        "b0_slots": int(sizes[:, 0].sum()),
    }


@torch.no_grad()
def forward_mode_check(model, cache: Mapping[str, Any], rows: np.ndarray, device) -> dict[str, float]:
    batch = T1._to_device(T1.collate(cache, rows, "P3N"), device)
    model.train()
    a = model(batch).detach().clone()
    model.eval()
    b = model(batch).detach().clone()
    model.train()
    d = (a - b).abs()
    return {"max_abs_diff_train_vs_eval": float(d.max()) if d.numel() else 0.0,
            "mean_abs_diff_train_vs_eval": float(d.mean()) if d.numel() else 0.0}


def _require_structural_pass() -> None:
    path = C.ANALYSIS / "feasibility_attempts.json"
    C.require(path.exists(), "feasibility record missing; CPU search has not run")
    feas = C.json_load(path)
    C.require(feas["verdict"] == "PASS", "structural search verdict is not PASS; training forbidden")
    sel = C.json_load(C.ANALYSIS / "selected_gates.json")
    C.require(all(g["pass"] for g in sel["gates"].values()),
              "selected attempt has a failing gate; training forbidden")
    pre = C.ANALYSIS / "preflight.json"
    C.require(pre.exists(), "preflight missing; training forbidden")
    pf = C.json_load(pre)
    C.require(pf["verdict"] == "PASS", "preflight is not PASS; training forbidden")


def _load_sets() -> dict[str, np.ndarray]:
    d = dict(np.load(C.ANALYSIS / "crossed_sets.npz"))
    keys = C.load_keys()
    off2 = np.asarray(keys["mol_k2_off"], dtype=np.int64)
    mol_k2 = np.asarray(keys["mol_k2"], dtype=np.int64)
    hu = set(int(x) for x in d["h_a"].tolist()) | set(int(x) for x in d["h_b"].tolist())
    n = C.EXPECTED["n_train"]
    has_union = np.asarray([bool(set(mol_k2[off2[m]:off2[m + 1]].tolist()) & hu)
                            for m in range(n)], dtype=bool)
    for name in ("b0", "f_a", "f_b"):
        C.require(int(has_union[d[name]].sum()) == 0, f"{name} contains a complete H_union key")
    C.require(np.setdiff1d(d["b0"], d["f_a"]).size == 0
              and np.setdiff1d(d["b0"], d["f_b"]).size == 0,
              "F_A / F_B do not share the full B0")
    C.require(np.intersect1d(d["d_a"], d["d_b"]).size == 0, "donor sets overlap")
    C.require(np.intersect1d(d["b0"], np.concatenate([d["d_a"], d["d_b"]])).size == 0,
              "B0 overlaps a donor set")
    C.require(np.array_equal(np.sort(np.concatenate([d["b0"], d["d_a"]])), np.sort(d["f_a"])),
              "F_A != B0 union D_A")
    C.require(np.array_equal(np.sort(np.concatenate([d["b0"], d["d_b"]])), np.sort(d["f_b"])),
              "F_B != B0 union D_B")
    return d


def train(arm: str, seed: int, device, out: Path, epochs: int = EPOCHS) -> dict[str, Any]:
    if arm not in C.ARMS:
        raise ValueError(arm)
    _require_structural_pass()
    d = _load_sets()
    base_rows = np.asarray(d["b0"], dtype=np.int64)
    donor_rows = np.asarray(d["d_a" if arm == "A" else "d_b"], dtype=np.int64)
    rows_fit = np.sort(np.concatenate([base_rows, donor_rows]))
    C.require(base_rows.size == int(d["b0"].size)
              and donor_rows.size == C.N_PAIRS
              and rows_fit.size == int(d["f_a"].size), "training-set sizes changed")
    C.require(np.array_equal(rows_fit, np.sort(d["f_a" if arm == "A" else "f_b"])),
              "training rows are not F_A/F_B")

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    norm = D.load_norm()
    cache = D.load_cache("train")
    y = np.asarray(cache["labels"], dtype=np.float64)
    C.require(int(cache["n_molecules"]) == 10000, "train cache changed")
    C.require(C.sha256_array(y) == C.EXPECTED["train_labels_sha256"], "train labels changed")
    monitor = np.asarray(d["monitor"], dtype=np.int64)

    model, info = ZT.build_model(norm, seed, device)
    init_hash = AC.state_hash(model)
    C.require(int(info["parameters"]) == C.EXPECTED["parameter_count"],
              f"parameter count {info['parameters']} != {C.EXPECTED['parameter_count']}")
    C.require(info["sha256"] == C.EXPECTED["ssl_encoder_sha256"], "SSL encoder hash changed")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, eps=EPS, weight_decay=WD)
    steps = math.ceil(rows_fit.size / BATCH_SIZE)
    total_updates = steps * epochs
    curve: list[dict[str, Any]] = []
    best = {"mae": float("inf"), "epoch": -1}
    started = time.perf_counter()
    signatures: list[dict[str, Any]] = []
    mode_check: dict[str, float] | None = None
    perm_digest = hashlib.sha256()

    for epoch in range(1, epochs + 1):
        model.train()
        batches = ZS.fit_batches(base_rows, donor_rows, epoch, seed)
        _rng = np.random.default_rng([int(seed), int(epoch), 7])
        _rng.permutation(len(base_rows))
        perm = _rng.permutation(len(donor_rows))
        sig = _batch_signature(batches, perm)
        C.require(sig["donor_slots"] == C.N_PAIRS and sig["b0_slots"] == base_rows.size,
                  "donor-slot schedule changed")
        signatures.append(sig)
        perm_digest.update(perm.tobytes())
        if mode_check is None:
            mode_check = forward_mode_check(
                model, cache, np.concatenate([base_rows[:64], donor_rows[:64]]), device)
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
                      "batch_sig_sha256": sig["size_sha256"],
                      "b0_rows_sha256": sig["b0_rows_sha256"],
                      "donor_perm_sha256": sig["donor_perm_sha256"],
                      "elapsed_seconds": sec})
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
    result = {
        "schema": "cst-v0-train-v1",
        "arm": arm,
        "seed": int(seed),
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
        "schedule": f"ad_common.cosine_with_warmup_lr(step, total={total_updates}, 500, 1e-3, 1e-5)",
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
        "donor_permutation_distinct_epochs": int(len({s["donor_perm_sha256"] for s in signatures})),
        "all_epoch_permutation_digest_sha256": perm_digest.hexdigest(),
        "forward_mode_check": mode_check,
        "data": {
            "base_rows_sha256": C.sha256_array(base_rows),
            "donor_rows_sha256": C.sha256_array(donor_rows),
            "training_rows_sha256": C.sha256_array(rows_fit),
            "monitor_rows_sha256": C.sha256_array(monitor),
            "train_labels_sha256": C.sha256_array(y),
            "label_rows_used": "training rows and M only",
            "q_a_rows_read": False,
            "q_b_rows_read": False,
            "q_background_rows_read": False,
            "official_valid_read": False,
            "official_test_read": False,
        },
        "feasibility_sha256": C.sha256_file(C.ANALYSIS / "feasibility_attempts.json"),
        "selected_gates_sha256": C.sha256_file(C.ANALYSIS / "selected_gates.json"),
        "preflight_sha256": C.sha256_file(C.ANALYSIS / "preflight.json"),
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
    ap.add_argument("--arm", required=True, choices=list(C.ARMS))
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

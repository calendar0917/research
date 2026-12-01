"""Part A: read-only PCBA diagnostic of the fixed S2 holdout H.

No training, no checkpoint selection, no new data read.  For each of the three
existing final checkpoints (SOURCE / TARGET / REAL of
``pcba_structural_identity_transfer_pilot_v0``) three weight variants are built
in memory:

* ``NATIVE``  — the checkpoint's own E;
* ``H_ZERO``  — only the 8 H rows are set to 0;
* ``H_PERM``  — only the 8 H rows are permuted with the *original* seed-0
  permutation pi restricted to H (``E'[h] = E[pi[h]]``).

Nothing else changes: not the read-out, not the non-H rows, not the input
matrix, not the scaler.  All variants are evaluated on the 9,163 Official Valid
molecules that contain at least one H type, with the checkpoint's own task panel
and with the same scoreable-task rule (>= 20 positives and >= 20 negatives).

The diagnostic also records whether the H types are count-equivalent inside H
(reverse directed paths) and whether pi crosses those equivalence classes.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

import pst_common as C  # inserts the historical code paths first
import pit_common as PC  # noqa: E402
import pit_eval as PE  # noqa: E402
import pit_model as PM  # noqa: E402
import pit_structure as PS  # noqa: E402

CHECKPOINTS = {
    # name: (path, expected e_sha256 or None)
    "SOURCE": (C.PCBA_PRIOR / "analysis" / "checkpoints" / "SOURCE_final.pt", C.EXPECTED["e_source_sha256"]),
    # TARGET/REAL trained every E row in the pilot round, so only SOURCE's final E
    # is pinned to a recorded historical hash; for the others the checkpoint's own
    # recorded e_sha256 must equal the tensor it stores.
    "TARGET": (C.PCBA_PRIOR / "analysis" / "checkpoints" / "TARGET_final.pt", None),
    "REAL": (C.PCBA_PRIOR / "analysis" / "checkpoints" / "REAL_final.pt", None),
}


def variants_of(E: torch.Tensor, h: Sequence[int], pi: np.ndarray) -> dict[str, torch.Tensor]:
    """Build the three weight variants; only H rows ever differ."""
    H = np.asarray(sorted(h), dtype=np.int64)
    out: dict[str, torch.Tensor] = {}
    out["NATIVE"] = E.clone()
    z = E.clone()
    z[H] = 0.0
    out["H_ZERO"] = z
    p = E.clone()
    p[H] = E[torch.as_tensor(pi[H], dtype=torch.long)]
    out["H_PERM"] = p
    return out


def logit_diff(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    return {
        "max_abs": float(np.abs(d).max()) if d.size else 0.0,
        "mean_abs": float(np.abs(d).mean()) if d.size else 0.0,
        "rms": float(np.sqrt((d * d).mean())) if d.size else 0.0,
        "n_cells": int(d.size),
        "n_differing_cells": int((d != 0).sum()),
        "fraction_differing_cells": float((d != 0).mean()) if d.size else 0.0,
    }


def h_equivalence_classes(csr, valid_positions: np.ndarray, h: Sequence[int]) -> dict[str, Any]:
    """Count vectors of the H columns over the H-containing Valid molecules."""
    H = np.asarray(sorted(h), dtype=np.int64)
    counts = np.zeros((len(valid_positions), len(H)), dtype=np.int64)
    for i, p in enumerate(valid_positions.tolist()):
        addr, cnt = csr.row_slice(int(p))
        pos = np.searchsorted(H, addr)
        ok = (pos < len(H)) & (H[np.minimum(pos, len(H) - 1)] == addr)
        if ok.any():
            counts[i, pos[ok]] = cnt[ok].astype(np.int64)
    groups: dict[tuple, list[int]] = {}
    for j, addr in enumerate(H.tolist()):
        groups.setdefault(tuple(counts[:, j].tolist()), []).append(int(addr))
    classes = [sorted(v) for v in groups.values()]
    # pairwise equality summary for the declared reverse-path pairs
    pairs = []
    for a, b in C.H_REVERSE_PAIRS:
        ja, jb = H.tolist().index(a), H.tolist().index(b)
        pairs.append({
            "pair": [a, b],
            "identical_molecule_counts": bool(np.array_equal(counts[:, ja], counts[:, jb])),
            "n_molecules_differing": int((counts[:, ja] != counts[:, jb]).sum()),
            "total_count_a": int(counts[:, ja].sum()),
            "total_count_b": int(counts[:, jb].sum()),
        })
    return {
        "h_addresses": H.tolist(),
        "n_molecules": int(len(valid_positions)),
        "equivalence_classes": classes,
        "n_classes": len(classes),
        "class_sizes": [len(x) for x in classes],
        "reverse_path_pairs": pairs,
        "all_pairs_identical": bool(all(p["identical_molecule_counts"] for p in pairs)),
        "non_zero_columns": int((counts.sum(axis=0) > 0).sum()),
        "column_totals": {str(int(a)): int(counts[:, j].sum()) for j, a in enumerate(H.tolist())},
    }


def permutation_classes(E: torch.Tensor, h: Sequence[int], pi: np.ndarray,
                        classes: list[list[int]]) -> dict[str, Any]:
    """Does pi cross the count-equivalence classes, or only permute within them?"""
    H = np.asarray(sorted(h), dtype=np.int64)
    cls_of = {}
    for ci, members in enumerate(classes):
        for m in members:
            cls_of[int(m)] = ci
    mapping = {int(a): int(pi[a]) for a in H.tolist()}
    within = [a for a, b in mapping.items() if cls_of.get(a) == cls_of.get(b)]
    across = [a for a, b in mapping.items() if cls_of.get(a) != cls_of.get(b)]
    # effective no-op: rows with an identical partner row inside H produce the
    # same embedding-bag contribution, so a permutation inside a class is invisible
    moved_rows = int(sum(1 for a, b in mapping.items()
                         if not torch.equal(E[int(a)], E[int(b)])))
    return {
        "pi_on_H": {str(a): b for a, b in mapping.items()},
        "n_within_class": len(within),
        "n_across_class": len(across),
        "within_class_rows": sorted(within),
        "across_class_rows": sorted(across),
        "crosses_classes": bool(len(across) > 0),
        "n_rows_whose_weight_vector_actually_moves": moved_rows,
        "n_fixed_points_on_H": int(sum(1 for a, b in mapping.items() if a == b)),
    }


def panel_tasks(checkpoint_tasks: Sequence[int], target_tasks: Sequence[int]) -> list[int]:
    return [int(t) for t in checkpoint_tasks]


def evaluate_variant(model, csr, rows, scaler, device, y, tasks) -> tuple[np.ndarray, dict[str, Any]]:
    logits = PE.predict(model, csr, rows, scaler, device)
    records = PE.per_task_ap(y, logits, tasks)
    macro = PE.macro_ap(records)
    return logits, {"per_task": records, **macro}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=4096)
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    C.ANALYSIS.mkdir(parents=True, exist_ok=True)

    rows = PC.read_split()
    with np.load(C.PCBA_ZST / "analysis" / "holdout_mask.npz", allow_pickle=False) as z:
        valid_M = np.asarray(z["valid_M"], dtype=bool)
        h_addresses = np.asarray(z["h_addresses"], dtype=np.int64)
    C.require(h_addresses.tolist() == list(C.H_ADDRESSES), "H addresses differ from the frozen set")
    C.require(int(valid_M.sum()) == C.EXPECTED["n_valid_with_h"], "H-containing Valid count mismatch")

    panel = C.json_load(C.PCBA_ZST / "analysis" / "task_panel.json")
    target_tasks = [int(t) for t in panel["target_tasks"]]
    C.require(target_tasks == C.EXPECTED["target_tasks"], "target panel differs")
    source_tasks = [int(t) for t in panel["source_panel"]]

    scaler_path = C.PCBA_ZST / "analysis" / "scaler.json"
    C.require(C.sha256_file(scaler_path) == C.EXPECTED["scaler_sha256"], "scaler hash mismatch")
    scaler = C.json_load(scaler_path)
    vocab = C.json_load(C.PCBA_ZST / "analysis" / "vocab.json")

    csr = PS.StructureCSR.load(C.PCBA_ZST / "cache" / "struct_csr.npz", int(vocab["dim"]))
    csr_id = csr.identity()
    C.require(csr_id["sha256"] == C.EXPECTED["struct_csr_identity_sha256"], "CSR identity mismatch")

    pi_path = C.PCBA_PRIOR / "analysis" / "checkpoints" / "permutation.npy"
    pi = np.load(pi_path).astype(np.int64)
    C.require(C.sha256_array(pi) == C.EXPECTED["permutation_sha256"], "pi hash mismatch")

    labels = np.load(PC.LABEL_ARTIFACT, mmap_mode="r", allow_pickle=False)
    y_valid = np.asarray(labels[rows["valid"]], dtype=np.float32)

    idx_primary = np.flatnonzero(valid_M)
    pos_rows = int(PC.SPLIT_SIZES["train"]) + idx_primary  # CSR rows of the H-containing Valid molecules
    device = torch.device(args.device)

    H = np.asarray(sorted(C.H_ADDRESSES), dtype=np.int64)
    eq = h_equivalence_classes(csr, pos_rows, H)

    out: dict[str, Any] = {
        "schema": "pst-v0-pcba-readonly-v1",
        "created_utc": C.utcnow(),
        "device": str(device),
        "assets": {
            "struct_csr": {**csr_id, "path": C.repo_rel(C.PCBA_ZST / "cache" / "struct_csr.npz")},
            "scaler_sha256": C.sha256_file(scaler_path),
            "permutation_sha256": C.sha256_array(pi),
            "label_artifact": C.repo_rel(Path(PC.LABEL_ARTIFACT)),
            "valid_rows": int(rows["valid"].size),
            "n_valid_with_h": int(idx_primary.size),
            "h_addresses": H.tolist(),
            "source_panel_tasks": source_tasks,
            "target_panel_tasks": target_tasks,
            "evaluation_rule": "Official Valid molecules with >=1 H type; per panel >=20 pos and >=20 neg",
        },
        "h_equivalence": eq,
        "checkpoints": {},
        "logit_differences": {},
        "per_task_rows": [],
        "notes": [
            "inference ablation only; no model is trained and no checkpoint is selected",
            "SOURCE is scored on its own 90-task source panel, TARGET/REAL on the 16-task target panel",
            "AP values across panels are not comparable; only within-checkpoint variants are",
        ],
    }

    for name in C.A_CHECKPOINTS:
        path, expected_e = CHECKPOINTS[name]
        if not path.exists():
            out["checkpoints"][name] = {"status": "ASSET_MISSING", "path": C.repo_rel(path)}
            continue
        cp = torch.load(path, map_location="cpu", weights_only=False)
        E = cp["E"].to(torch.float32)
        got = PC.sha256_array(E.numpy())
        C.require(got == cp["e_sha256"], f"{name}: stored e_sha256 does not match the tensor")
        if expected_e is not None:
            C.require(got == expected_e, f"{name}: E hash mismatch ({got} != {expected_e})")
        tasks = [int(t) for t in cp["tasks"]]
        C.require(tasks == (source_tasks if name == "SOURCE" else target_tasks),
                  f"{name}: checkpoint task panel differs from the frozen panel")
        y = y_valid[idx_primary][:, tasks]
        variants = variants_of(E, H, pi)

        per_variant: dict[str, Any] = {}
        logits: dict[str, np.ndarray] = {}
        for vname in C.A_VARIANTS:
            model = PM.StructuralTransferModel(int(cp["dim"]), int(cp["n_tasks"]), variants[vname],
                                               cp["head_weight"], cp["head_bias"]).to(device)
            logits[vname], rep = evaluate_variant(model, csr, pos_rows, scaler, device, y, tasks)
            rep["masked_bce"] = PE.masked_bce(logits[vname], y)
            per_variant[vname] = rep
            np.save(C.ANALYSIS / f"pcba_logits_{name}_{vname}.npy", logits[vname].astype(np.float32))

        scoreable = [t for t, rec in per_variant["NATIVE"]["per_task"].items()
                     if rec.get("ap") is not None
                     and int(rec["n_positive"]) >= C.A_MIN_POS and int(rec["n_negative"]) >= C.A_MIN_NEG]
        scoreable = sorted(int(t) for t in scoreable)
        C.require(len(scoreable) >= 8, f"{name}: fewer than 8 scoreable tasks on the H set")
        macro = {v: float(np.mean([per_variant[v]["per_task"][str(t)]["ap"] for t in scoreable]))
                 for v in C.A_VARIANTS}

        deltas = {}
        for v in ("H_ZERO", "H_PERM"):
            d = PE.per_task_differences(
                {str(t): per_variant[v]["per_task"][str(t)] for t in scoreable},
                {str(t): per_variant["NATIVE"]["per_task"][str(t)] for t in scoreable})
            deltas[f"{v}_minus_NATIVE"] = {
                "macro_ap_delta": macro[v] - macro["NATIVE"],
                "median_task_delta": d["median_delta"],
                "n_improved": d["n_improved"],
                "n_degraded": d["n_degraded"],
                "n_tied": d["n_tied"],
                "remove_one_task_macro_range": [
                    float(min(d["remove_one_task_macro_range"])),
                    float(max(d["remove_one_task_macro_range"])),
                ] if d["remove_one_task_macro_range"] else None,
                "per_task": d["per_task"],
                "masked_bce": per_variant[v]["masked_bce"],
                "masked_bce_delta": per_variant[v]["masked_bce"] - per_variant["NATIVE"]["masked_bce"],
            }
            out["logit_differences"][f"{name}:{v}-NATIVE"] = logit_diff(logits[v], logits["NATIVE"])

        out["checkpoints"][name] = {
            "status": "OK",
            "path": C.repo_rel(path),
            "file_sha256": PC.sha256_file(path),
            "e_sha256": PC.sha256_array(E.numpy()),
            "epoch": int(cp.get("epoch", -1)),
            "panel": "source" if name == "SOURCE" else "target",
            "tasks": tasks,
            "n_tasks": int(cp["n_tasks"]),
            "scoreable_tasks_on_H": scoreable,
            "n_scoreable": len(scoreable),
            "n_molecules": int(idx_primary.size),
            "n_observed_cells": int(np.isfinite(y).sum()),
            "macro_ap": macro,
            "variants": per_variant,
            "deltas": deltas,
        }
        out["checkpoints"][name]["permutation_vs_classes"] = permutation_classes(E, H, pi, eq["equivalence_classes"])
        for t in scoreable:
            out["per_task_rows"].append({
                "checkpoint": name,
                "task": int(t),
                "n_positive": int(per_variant["NATIVE"]["per_task"][str(t)]["n_positive"]),
                "n_negative": int(per_variant["NATIVE"]["per_task"][str(t)]["n_negative"]),
                "ap_native": float(per_variant["NATIVE"]["per_task"][str(t)]["ap"]),
                "ap_h_zero": float(per_variant["H_ZERO"]["per_task"][str(t)]["ap"]),
                "ap_h_perm": float(per_variant["H_PERM"]["per_task"][str(t)]["ap"]),
            })

    out["runtime_seconds"] = float(time.perf_counter() - t0)
    out["git"] = C.git_state()
    out["environment"] = C.env_state()
    out["boundary"] = C.boundary()
    C.json_dump(C.ANALYSIS / "pcba_readonly.json", out)

    header = "checkpoint,task,n_positive,n_negative,ap_native,ap_h_zero,ap_h_perm\n"
    C.ANALYSIS.joinpath("pcba_per_task.csv").write_text(
        header + "".join(
            f"{r['checkpoint']},{r['task']},{r['n_positive']},{r['n_negative']},"
            f"{r['ap_native']:.8f},{r['ap_h_zero']:.8f},{r['ap_h_perm']:.8f}\n"
            for r in out["per_task_rows"]), encoding="utf-8")

    for name in C.A_CHECKPOINTS:
        rec = out["checkpoints"][name]
        if rec.get("status") != "OK":
            C.log(f"[A {name}] {rec['status']}")
            continue
        m = rec["macro_ap"]
        d = rec["deltas"]
        C.log(f"[A {name}] panel={rec['panel']} tasks={rec['n_scoreable']} "
              f"AP native={m['NATIVE']:.6f} zero={m['H_ZERO']:.6f} perm={m['H_PERM']:.6f} "
              f"d_zero={d['H_ZERO_minus_NATIVE']['macro_ap_delta']:+.6f} "
              f"d_perm={d['H_PERM_minus_NATIVE']['macro_ap_delta']:+.6f} "
              f"logit|z|={out['logit_differences'][f'{name}:H_ZERO-NATIVE']['mean_abs']:.4f} "
              f"logit|p|={out['logit_differences'][f'{name}:H_PERM-NATIVE']['mean_abs']:.4f}")
    C.log(f"[A] classes={eq['n_classes']} pairs_identical={eq['all_pairs_identical']} "
          f"seconds={out['runtime_seconds']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

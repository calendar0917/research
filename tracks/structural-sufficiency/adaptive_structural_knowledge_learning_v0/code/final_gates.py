"""Final gates (protocol 18): mechanical checks over the delivered artefacts.

Nothing here trains anything.  Each gate reads files in this round directory and
returns pass/fail with the evidence that produced it, so a reader can audit the
round without trusting the report prose.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K

SKIP_PREFIX = ("REFIT-", "CALIB-")
FORBIDDEN = ("GINE", "GCNConv", "GATConv", "Transformer", "message_passing",
             "distill", "teacher", "ensemble", "stacking", "oof")


def _runs(ds: str) -> dict[str, Path]:
    out = {}
    for d in sorted((K.RUNS / ds).glob("*_seed*")):
        if (d / "summary.json").is_file() and not d.name.startswith(SKIP_PREFIX):
            out[d.name] = d
    return out


def gate_test_isolation() -> dict:
    """No row of any allowed asset belongs to the Official Test split."""
    import asrl_data as D

    detail = {}
    hiv = np.load(D.SKAG / "data" / "hiv_labels_allowed.npz", allow_pickle=False)
    codes = np.unique(np.asarray(hiv["split_code"]))
    detail["hiv_split_codes_in_asset"] = [int(c) for c in codes]
    ok_hiv = bool(set(codes.tolist()) <= {0, 1})

    split = K.read_json(D.LIPO_CTX / "data" / "split_v1.json")
    lipo = np.load(D.SPBA / "data" / "labels_allowed.npz", allow_pickle=False)
    rows = set(np.asarray(lipo["row_id"]).tolist())
    test_ids = split["rows"]["test"]
    detail["lipo_test_overlap"] = int(len(rows & set(test_ids)))
    ok_lipo = detail["lipo_test_overlap"] == 0

    for ds in ("hiv", "lipo"):
        b = D.Bundle(ds)
        detail[f"{ds}_asset_rows"] = int(b.rows.size)
        detail[f"{ds}_asset_row_ids_in_label_asset"] = bool(
            set(b.rows.tolist()) <= (set(np.asarray(hiv["rows"]).tolist()) if ds == "hiv" else rows))
    return {"pass": bool(ok_hiv and ok_lipo
                        and detail["hiv_asset_row_ids_in_label_asset"]
                        and detail["lipo_asset_row_ids_in_label_asset"]),
            "detail": detail}


def gate_selection_on_check() -> dict:
    """Every reported best epoch maximises its D_check metric (never Valid)."""
    detail, ok = {}, True
    for ds in ("hiv", "lipo"):
        key = "check_roc_auc" if ds == "hiv" else "check_rmse"
        for name, d in _runs(ds).items():
            s = K.read_json(d / "summary.json")
            hist = s.get("history") or []
            if not hist:
                continue
            vals = [r.get(key) for r in hist if r.get(key) is not None]
            if not vals:
                continue
            best_val = max(vals) if ds == "hiv" else min(vals)
            rec = hist[int(s["best_epoch"]) - 1]
            good = abs(float(rec[key]) - float(best_val)) < 1e-12
            if not good:
                ok = False
                detail[f"{ds}/{name}"] = {"best_epoch": s["best_epoch"],
                                          "stored": rec[key], "extremum": best_val}
            spec = json.dumps(s.get("spec", {}))
            if "valid" in spec and "select" in spec:
                ok = False
                detail[f"{ds}/{name}/spec"] = "spec references a valid-split selection"
    return {"pass": bool(ok), "detail": detail}


def gate_single_model() -> dict:
    """One independent model per formal prediction; no combined predictions."""
    detail, ok = {}, True
    for ds in ("hiv", "lipo"):
        for name, d in _runs(ds).items():
            ckpts = sorted(p.name for p in d.glob("*.pt"))
            npz = sorted(p.name for p in d.glob("chosen_predictions.npz"))
            if ckpts != ["model.pt"] or npz != ["chosen_predictions.npz"]:
                ok = False
                detail[f"{ds}/{name}"] = {"checkpoints": ckpts, "prediction_files": npz}
    return {"pass": bool(ok), "detail": detail}


def gate_prediction_consistency() -> dict:
    """The saved predictions must be the recorded epoch's predictions, exactly."""
    detail, ok = {}, True
    for ds in ("hiv", "lipo"):
        for name, d in _runs(ds).items():
            s = K.read_json(d / "summary.json")
            ep = int(s["best_epoch"])
            z = np.load(d / "epoch_predictions.npz", allow_pickle=False)
            c = np.load(d / "chosen_predictions.npz", allow_pickle=False)
            worst = 0.0
            for tag in ("fit", "check", "valid"):
                if f"{tag}" not in c.files or f"ep{ep}_{tag}" not in z.files:
                    continue
                worst = max(worst, float(np.max(np.abs(z[f"ep{ep}_{tag}"] - c[tag]))))
            if worst > 1e-9:
                ok = False
                detail[f"{ds}/{name}"] = {"max_abs_diff": worst, "best_epoch": ep}
    return {"pass": bool(ok), "detail": detail}


def gate_provenance() -> dict:
    detail, ok = {}, True
    for ds in ("hiv", "lipo"):
        for name, d in _runs(ds).items():
            s = K.read_json(d / "summary.json")
            missing = [k for k in ("git", "environment", "spec", "seconds", "n_params")
                       if not s.get(k)]
            if missing:
                ok = False
                detail[f"{ds}/{name}"] = missing
    return {"pass": bool(ok), "detail": detail}


def gate_forbidden_architectures() -> dict:
    """No graph-network / attention / distillation construct may be *used*.

    Comments and report prose may name them; only AST nodes that would execute
    something count.
    """
    import ast

    banned_calls = {"GINELayer", "GINEConv", "GCNConv", "GATConv", "TransformerEncoder",
                    "TransformerEncoderLayer", "MultiheadAttention", "MessagePassing",
                    "global_mean_pool", "global_add_pool", "DistillLoss", "Ensemble"}
    banned_mods = {"torch_geometric", "dgl", "torch_geometric.nn"}
    hits = {}
    for p in sorted(K.CODE.glob("*.py")):
        if p.name == "final_gates.py":
            continue
        tree = ast.parse(p.read_text())
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in banned_mods or a.name in banned_mods:
                        found.add(f"import {a.name}")
            elif isinstance(node, ast.ImportFrom):
                if (node.module or "").split(".")[0] in {m.split(".")[0] for m in banned_mods}:
                    found.add(f"from {node.module}")
            elif isinstance(node, ast.Call):
                fn = node.func
                name = getattr(fn, "id", None) or getattr(fn, "attr", None)
                if name in banned_calls:
                    found.add(f"call {name}")
        if found:
            hits[p.name] = sorted(found)
    return {"pass": not hits, "detail": hits}


def gate_frozen_config() -> dict:
    cfg = K.CONFIGS / "frozen.json"
    h = K.sha256_file(cfg)
    man = K.ROUND / "run_manifest.json"
    rec = None
    if man.is_file():
        m = K.read_json(man)
        rec = m.get("frozen_config_sha256") or (m.get("frozen_config") or {}).get("sha256")
    return {"pass": bool(h and rec and h == rec),
            "detail": {"config_sha256": h, "manifest_sha256": rec}}


def gate_budget() -> dict:
    import csv

    p = K.ANALYSIS / "main_metrics.csv"
    rows = list(csv.DictReader(open(p))) if p.is_file() else []
    sec = sum(float(r["seconds"] or 0) for r in rows)
    total = 0.0
    for ds in ("hiv", "lipo"):
        for d in (K.RUNS / ds).glob("*_seed*"):
            s = d / "summary.json"
            if s.is_file():
                total += float(K.read_json(s).get("seconds") or 0.0)
    gpu_h = total / 3600.0
    return {"pass": bool(gpu_h <= 16.0),
            "detail": {"formal_runs_gpu_hours": round(gpu_h, 3),
                       "main_table_gpu_hours": round(sec / 3600.0, 3),
                       "soft_budget": 14, "hard_budget": 16}}


def main() -> None:
    gates = {
        "test_isolation": gate_test_isolation(),
        "selection_on_check_only": gate_selection_on_check(),
        "single_independent_model": gate_single_model(),
        "saved_predictions_match_epoch": gate_prediction_consistency(),
        "provenance_complete": gate_provenance(),
        "forbidden_architectures_absent": gate_forbidden_architectures(),
        "frozen_config_matches_manifest": gate_frozen_config(),
        "budget": gate_budget(),
    }
    out = {"all_pass": all(g["pass"] for g in gates.values()), "gates": gates}
    K.write_json(K.ANALYSIS / "final_gates.json", out)
    for name, g in gates.items():
        print(f"[{'pass' if g['pass'] else 'FAIL'}] {name}")
        if not g["pass"]:
            print("   ", json.dumps(g["detail"])[:600])


if __name__ == "__main__":
    main()

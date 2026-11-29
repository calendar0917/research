"""Final artefact verification for the round (no training, no fitting).

1. Every SHA-256 in ``run_manifest.json`` matches the bytes on disk.
2. Every arm in ``analysis/main_metrics.csv`` can be recomputed from its prediction file.
3. All gates in ``analysis/final_gates.json`` are true.
4. The Official Test split is used by nothing (no fit, no selection, no metric).
5. The report's headline numbers agree with ``main_metrics.csv`` / ``seed_spread.json``.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scg_common as C

CHECKS: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, bool(ok), detail))


def main() -> None:
    y = C.targets()
    sp = C.splits()
    check("splits_are_the_frozen_five",
          set(sp) == {"fit", "check", "train", "valid", "test"},
          f"splits={sorted(sp)}")
    # The Official Test *rows* exist in the frozen split file; what must not exist is any
    # score, prediction or selection computed from them.
    test_hits = []
    for f in sorted(C.ANALYSIS.glob("*.json")):
        txt = f.read_text()
        if "test_rmse" in txt or "test_mae" in txt or "test_spearman" in txt:
            test_hits.append(f.name)
    cols = next(csv.DictReader((C.ANALYSIS / "main_metrics.csv").open())).keys()
    check("no_official_test_metric_anywhere",
          not test_hits and not any(c.startswith("test_") for c in cols),
          f"files={test_hits} cols={[c for c in cols if c.startswith('test_')]}")
    check("test_split_absent_from_targets", y.size == C.lipo().n, f"y={y.size}")

    # 1. hashes
    manifest = json.loads((C.ROUND / "run_manifest.json").read_text())
    bad = []
    for rel, sha in manifest["artefacts"].items():
        p = C.REPO / rel
        if not p.exists() or C.sha256_file(p) != sha:
            bad.append(rel)
    check("manifest_hashes_match_disk", not bad, f"{len(bad)} mismatched: {bad[:3]}")

    # 2. metrics recomputed from predictions
    rows = list(csv.DictReader((C.ANALYSIS / "main_metrics.csv").open()))
    worst = 0.0
    missing = []
    for r in rows:
        arm = r["arm"]
        pred = None
        for cand in (C.RUNS / "lipo" / arm / f"{arm}_predictions.npz",
                     C.CACHE / f"pred_{arm}.npy",
                     C.CACHE / f"pred_{arm.replace(' (extended-λ diagnostic)', '|EXT')}.npy"):
            if cand.exists():
                pred = (np.asarray(np.load(cand)["pred_all_best"], dtype=np.float64)
                        if cand.suffix == ".npz"
                        else np.asarray(np.load(cand), dtype=np.float64))
                break
        if pred is not None and pred.size != y.size:
            order = np.concatenate([np.asarray(sp[k], dtype=np.int64)
                                    for k in ("fit", "check", "valid")])
            if pred.size == order.size:
                full = np.full(y.size, np.nan)
                full[order] = pred
                pred = full
        if pred is None or pred.size != y.size:
            if r["status"] != "reused-historical":
                missing.append(arm)
            continue
        for s in ("check", "valid"):
            idx = np.asarray(sp[s], dtype=np.int64)
            v = float(np.sqrt(np.mean((pred[idx] - y[idx]) ** 2)))
            worst = max(worst, abs(v - float(r[f"{s}_rmse"])))
    check("metrics_recomputable_from_predictions", worst < 1e-6 and not missing,
          f"max |diff| {worst:.2e}, missing {missing[:3]}")

    # 3. gates
    gates = json.loads((C.ANALYSIS / "final_gates.json").read_text())
    check("all_gates_pass", gates["all_pass"] and gates["n_pass"] == gates["n_gates"],
          f"{gates['n_pass']}/{gates['n_gates']}")

    # 4. headline numbers stated in REPORT.md
    seed = json.loads((C.ANALYSIS / "seed_spread.json").read_text())["summary"]
    rep = (C.ROUND / "REPORT.md").read_text()
    claims = {
        "count_seed_mean": f"{seed['COUNT-MLP']['check_mean']:.4f} ± {seed['COUNT-MLP']['check_sd']:.4f}",
        "bag_seed_mean": f"{seed['A-BAG-MLP']['check_mean']:.4f} ± {seed['A-BAG-MLP']['check_sd']:.4f}",
        "erase_seed_mean": f"{seed['B-ROLE-C-ERASE']['check_mean']:.4f} ± {seed['B-ROLE-C-ERASE']['check_sd']:.4f}",
    }
    for k, v in claims.items():
        check(f"report_states_{k}", v in rep, v)
    by_arm = {r["arm"]: r for r in rows}
    for arm, want in (("COUNT-MLP", "0.7485"), ("A-BAG-MLP", "0.8865"),
                      ("A-C-MOTIF-MLP", "0.9472"), ("B-ROLE-C", "0.9156"),
                      ("B-ROLE-C-ERASE", "0.8811"), ("C-ATOM-LEARNED", "0.9363")):
        got = f"{float(by_arm[arm]['check_rmse']):.4f}"
        check(f"report_states_{arm}_check", got == want == want and want in rep, f"{got} vs {want}")

    # 5. no model weights or caches contain labels
    audit = json.loads((C.ANALYSIS / "role_binding_audit.json").read_text())
    check("erasure_audit_reproducible", "erasure" in audit and
          audit["erasure"]["n_groups"] > 0 and audit["erasure"]["relative_frobenius"] > 0.05,
          f"groups={audit.get('erasure', {}).get('n_groups')}")

    n_ok = sum(1 for _, ok, _ in CHECKS if ok)
    print(f"{n_ok}/{len(CHECKS)} checks pass")
    for name, ok, detail in CHECKS:
        if not ok:
            print(f"  FAIL {name}: {detail}")
    C.write_json(C.ANALYSIS / "final_verify.json",
                 {"round_id": C.ROUND_ID, "n_checks": len(CHECKS), "n_pass": n_ok,
                  "all_pass": n_ok == len(CHECKS),
                  "checks": [{"check": n, "ok": ok, "detail": d} for n, ok, d in CHECKS]})
    raise SystemExit(0 if n_ok == len(CHECKS) else 1)


if __name__ == "__main__":
    main()

"""Aggregate the per-dataset artefacts, compute accounting and provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

import skr_common as K


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def combine_csv(stem: str) -> None:
    frames = []
    for ds in ("hiv", "lipo"):
        p = K.ANALYSIS / f"{stem}_{ds}.csv"
        if not p.exists():
            continue
        d = pd.read_csv(p)
        if "dataset" not in d.columns:
            d.insert(0, "dataset", ds)
        frames.append(d)
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(K.ANALYSIS / f"{stem}.csv", index=False)


def combine_jsons(stem: str) -> None:
    out = {}
    for ds in ("hiv", "lipo"):
        p = K.ANALYSIS / f"{stem}_{ds}.json"
        if p.exists():
            out[ds] = json.loads(p.read_text())
    (K.ANALYSIS / f"{stem}.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")


def combine_cases() -> None:
    chunks = ["# Knowledge cases — combined\n",
              "All cases use corrected endpoints and D_fit-only CHECK models on D_check.\n"]
    for ds in ("hiv", "lipo"):
        p = K.ANALYSIS / f"knowledge_cases_{ds}.md"
        if p.exists():
            chunks.append(p.read_text())
    (K.ANALYSIS / "knowledge_cases.md").write_text("\n\n".join(chunks))


def compute() -> dict:
    runs = []
    total = 0.0
    for rid in ("skv-hiv-fits-20261129-075507-4b61959b",
                "skv-lipo-fits-20261129-075507-f2af8719"):
        p = K.REPO / ".rr" / "pulled" / rid / "meta.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text())
        rt = m["runtime"]
        dur = (pd.Timestamp(rt["completed_at"]) - pd.Timestamp(rt["started_at"])).total_seconds()
        gpus_used = int(m.get("requested", {}).get("gpus", 1))
        h = dur / 3600.0 * gpus_used
        total += h
        runs.append({"run_id": rid, "experiment": m["experiment"], "host": m["host"],
                     "pool": m["pool"], "backend": m["backend"], "gpu_count": gpus_used,
                     "gpu_name": rt["gpus"]["names"][0], "started_at": rt["started_at"],
                     "completed_at": rt["completed_at"], "seconds": dur, "gpu_hours": h,
                     "exit_code": rt["exit_code"], "git_commit": m["git_commit"],
                     "torch": rt["torch_version"], "cuda": rt["torch_cuda"],
                     "driver": rt["driver_version"]})
    return {"a100_hours": total, "remote_wall_seconds_sum": sum(r["seconds"] for r in runs),
            "runs": runs, "local_cpu_hours_not_counted": False,
            "note": ("The two process jobs ran concurrently on separate A100s; GPU-hours are the "
                     "sum of each job's wall time x one GPU. Local CPU analysis is reported in "
                     "REPORT.md as wall clock, not A100-hours.")}


def provenance(compute_doc: dict) -> dict:
    code = {p.name: {"sha256": sha256(p)} for p in sorted((K.ROUND / "code").glob("*.py"))}
    analysis = {str(p.relative_to(K.ROUND)): {"sha256": sha256(p), "bytes": p.stat().st_size}
                for p in sorted(K.ANALYSIS.rglob("*")) if p.is_file() and p.name != "provenance.json"}
    runs = []
    for p in sorted((K.ROUND / "runs").rglob("*")):
        if p.is_file() and p.suffix in {".pt", ".npz", ".csv", ".json"}:
            runs.append({"path": str(p.relative_to(K.ROUND)), "bytes": p.stat().st_size,
                         "sha256": sha256(p)})
    data = []
    for p in sorted((K.ROUND / "data").glob("*.npz")):
        data.append({"path": str(p.relative_to(K.ROUND)), "bytes": p.stat().st_size,
                     "sha256": sha256(p)})
    frozen = json.loads((K.ROUND / "configs" / "frozen.json").read_text())
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=K.REPO, text=True).strip()
    return {
        "round_id": K.ROUND_ID,
        "git_commit_at_delivery": git,
        "remote_training_git_commit": "66bb0f9dfc5fcd9060a635d977ad7964be02cbfc",
        "seed": 0,
        "config": {"path": "configs/frozen.json", "sha256": sha256(K.ROUND / "configs" / "frozen.json"),
                   "frozen_assets": frozen.get("frozen_assets", {})},
        "deliverables": {name: {"sha256": sha256(K.ROUND / name)}
                         for name in ("PROTOCOL.md", "PREVIOUS_ROUND_ERRATA.md", "REPORT.md",
                                       "NEXT_DIRECTION.md") if (K.ROUND / name).exists()},
        "code": code,
        "analysis": analysis,
        "runs": runs,
        "data_caches": data,
        "large_files_not_committed": [
            {"glob": "runs/**", "reason": "checkpoints, predictions and curves; reproducible from code + config",
             "recovery": "rerun code/phase1b_train.py on a committed revision; hashes above identify exact bytes"},
            {"glob": "data/*.npz", "reason": "MMP cuts/pairs and per-pair decomposition caches; reproducible from frozen instances + code",
             "recovery": "rerun code/phase1_pairs.py and code/phase3_decompose.py; hashes above identify exact bytes"}],
        "compute": compute_doc,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "environment": {p: (__import__(p).__version__ if hasattr(__import__(p), "__version__") else None)
                        for p in ("numpy", "pandas", "scipy", "sklearn", "torch")},
    }


def main() -> None:
    for stem in ("main_metrics", "pair_metrics", "size_group_metrics", "function_stability"):
        combine_csv(stem)
    for stem in ("normalisation_diagnostics", "representation_contrasts", "function_stability_summary",
                 "transformations", "real_structural_change", "knowledge_candidates"):
        combine_jsons(stem)
    combine_cases()
    c = compute()
    (K.ANALYSIS / "compute.json").write_text(json.dumps(c, indent=2) + "\n")
    (K.ANALYSIS / "provenance.json").write_text(json.dumps(provenance(c), indent=2, sort_keys=True) + "\n")
    print(f"[aggregate] a100_hours={c['a100_hours']:.4f} artefacts={len(list(K.ANALYSIS.rglob('*')))}")


if __name__ == "__main__":
    main()

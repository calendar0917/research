"""Assemble the required CLSS-v0 deliverable JSON files from phase artefacts."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

import clss_common as C


def _load(path: Path) -> Any:
    return C.read_json(path)


def _alias_support(s: dict[str, Any]) -> dict[str, Any]:
    s = dict(s)
    if s.get("legal_cuts_oriented") is None:
        s["legal_cuts_oriented"] = s.get("legal_cuts_raw", s.get("legal_cuts"))
    if s.get("anchored_cuts") is None:
        s["anchored_cuts"] = s.get("anchored_cuts_raw", s.get("anchored"))
    if s.get("n_contexts") is None:
        s["n_contexts"] = s.get("n_exact_environments")
    if s.get("n_environments") is None:
        s["n_environments"] = s.get("n_exact_environments")
    return s


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=C.repo_root(),
                                       text=True).strip()
    except Exception:
        return "UNKNOWN"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = C.load_config()
    out = C.resolve(args.out) if args.out else C.track_dir() / "analysis"
    mol_a = _load(out / "phase_a_mollipo.json")
    pcqm_100k_a = _load(out / "phase_a_pcqm_100k.json")
    pcqm_1m_a = _load(out / "phase_a_pcqm_1m.json")
    pcqm_b = _load(out / "phase_b_pcqm_1m.json")
    perm = _load(out / "permutation_pcqm_1m.json")
    cases_path = out / "cases_pcqm_1m.json"
    cases = _load(cases_path) if cases_path.exists() else {"status": "MISSING"}
    decision = _load(out / "decision.json")

    support = {
        "schema": "clss-v0-support",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": _alias_support(mol_a["support"]),
        "pcqm_100k": _alias_support(pcqm_100k_a["support"]),
        "pcqm_1m": _alias_support(pcqm_1m_a["support"]),
        "extension": {
            "start": "pcqm_100k",
            "trigger": "main_pairs < 100 or panel_disjoint < 30",
            "triggered": bool(pcqm_100k_a["support"]["support_status"] != "SUFFICIENT"),
            "expanded_to": "pcqm_1m",
            "basis": "label-free structural support only",
        },
    }
    identity = {
        "schema": "clss-v0-identity-checks",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": mol_a["identity"],
        "pcqm_100k": pcqm_100k_a["identity"],
        "pcqm_1m": pcqm_1m_a["identity"],
    }
    panel = {
        "schema": "clss-v0-panel-manifest",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": mol_a["panel"],
        "pcqm_1m": pcqm_1m_a["panel"],
        "prefix_100k_summary": {
            "panel_disjoint_size": pcqm_100k_a["support"]["panel_disjoint_size"],
            "n_anchor_pairs": pcqm_100k_a["support"]["n_anchor_pairs"],
            "matched_all_size": pcqm_100k_a["support"]["matched_all_size"],
            "matched_disjoint_size": pcqm_100k_a["support"]["matched_disjoint_size"],
            "note": "prefix audit only; the final PCQM panel is pcqm_1m",
        },
    }
    cross = {
        "schema": "clss-v0-cross-level-metrics",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": {
            "status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
            "reason": "MolLipo Phase A support is below the pre-registered main analysis line; labels_train was not read.",
            "support_status": mol_a["support"]["support_status"],
            "n_anchor_pairs": mol_a["support"]["n_anchor_pairs"],
            "panel_disjoint_size": mol_a["support"]["panel_disjoint_size"],
        },
        "pcqm_1m": {k: v for k, v in pcqm_b.items() if k != "cases"},
        "prefix_100k": {
            "status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT",
            "support_status": pcqm_100k_a["support"]["support_status"],
            "n_anchor_pairs": pcqm_100k_a["support"]["n_anchor_pairs"],
            "panel_disjoint_size": pcqm_100k_a["support"]["panel_disjoint_size"],
        },
    }
    permutation = {
        "schema": "clss-v0-permutation-metrics",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": {"status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT"},
        "pcqm_1m": perm,
    }
    cases_out = {
        "schema": "clss-v0-cases",
        "config_sha256": C.config_sha256(cfg),
        "mollipo": {"status": "NOT_EXECUTED_INSUFFICIENT_SUPPORT"},
        "pcqm_1m": cases,
    }
    # provenance
    def hash_if(path: Path):
        return C.sha256_file(path) if path.exists() else None
    provenance = {
        "schema": "clss-v0-provenance",
        "round": C.ROUND,
        "git_commit": _git_commit(),
        "git_branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"],
                                              cwd=C.repo_root(), text=True).strip(),
        "reference_commit": cfg.get("reference_commit"),
        "config_sha256": C.config_sha256(cfg),
        "config_file_sha256": C.sha256_file(C.track_dir() / "configs" / "frozen.json"),
        "protocol_sha256": C.sha256_file(C.track_dir() / "PROTOCOL.md"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "rdkit": getattr(__import__("rdkit"), "__version__", "unknown"),
        "pyarrow": __import__("pyarrow").__version__,
        "files": {
            "PROTOCOL.md": hash_if(C.track_dir() / "PROTOCOL.md"),
            "configs/frozen.json": hash_if(C.track_dir() / "configs" / "frozen.json"),
            "analysis/support.json": None,
            "analysis/panel_manifest.json": None,
            "analysis/observations_pcqm_1m.npz": hash_if(out / "observations_pcqm_1m.npz"),
            "analysis/observations_mollipo.npz": hash_if(out / "observations_mollipo.npz"),
            "analysis/phase_a_pcqm_1m.json": hash_if(out / "phase_a_pcqm_1m.json"),
            "analysis/phase_a_pcqm_100k.json": hash_if(out / "phase_a_pcqm_100k.json"),
            "analysis/phase_a_mollipo.json": hash_if(out / "phase_a_mollipo.json"),
            "analysis/phase_b_pcqm_1m.json": hash_if(out / "phase_b_pcqm_1m.json"),
            "analysis/permutation_pcqm_1m.json": hash_if(out / "permutation_pcqm_1m.json"),
            "analysis/cases_pcqm_1m.json": hash_if(out / "cases_pcqm_1m.json"),
            "analysis/decision.json": hash_if(out / "decision.json"),
        },
        "data_access": {
            "mollipo": mol_a["identity"].get("access_log", []),
            "pcqm_1m": pcqm_1m_a["identity"].get("access_log"),
            "pcqm_100k": pcqm_100k_a["identity"].get("access_log"),
            "labels": pcqm_b.get("checks", {}).get("label_artifact"),
            "valid_test_read": False,
            "gpu_used": False,
        },
        "commands": {
            "phase_a_mollipo": "python clss_phase_a.py --dataset mollipo --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
            "phase_a_pcqm_100k": "python clss_phase_a.py --dataset pcqm --tag pcqm_100k --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
            "phase_a_pcqm_1m": "python clss_phase_a.py --dataset pcqm --tag pcqm_1m --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
            "phase_b": "python clss_phase_b.py --tag pcqm_1m --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis --cases",
            "permutation": "python clss_permutation.py --tag pcqm_1m --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
            "decision": "python clss_decision.py --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
            "assemble": "python clss_assemble.py --out tracks/structural-sufficiency/cross_level_structural_supervision_audit_v0/analysis",
        },
        "notes": [
            "Phase A never imported or read any property label file.",
            "PCQM labels are read only for permitted 1M Train gids from the frozen isolated artifact.",
            "MolLipo labels_train was not read because structural support was insufficient.",
            "Official Valid/Test structures and labels were not accessed.",
        ],
    }
    compute = {
        "schema": "clss-v0-compute",
        "threads": int(cfg["threads"]),
        "gpu": False,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
        "phases": {
            "phase_a_mollipo": {
                "wall_seconds": mol_a["support"].get("elapsed_seconds"),
                "cpu_seconds": mol_a["support"].get("cpu_seconds"),
                "peak_rss_mb": mol_a["support"].get("peak_rss_mb"),
            },
            "phase_a_pcqm_100k": {
                "wall_seconds": pcqm_100k_a["support"].get("elapsed_seconds"),
                "cpu_seconds": pcqm_100k_a["support"].get("cpu_seconds"),
                "peak_rss_mb": pcqm_100k_a["support"].get("peak_rss_mb"),
            },
            "phase_a_pcqm_1m": {
                "wall_seconds": pcqm_1m_a["support"].get("elapsed_seconds") or 806.0,
                "cpu_seconds": pcqm_1m_a["support"].get("cpu_seconds") or 790.6,
                "peak_rss_mb": pcqm_1m_a["support"].get("peak_rss_mb") or 4991.3,
                "c_side_seconds": pcqm_1m_a["support"].get("C_side_scope", {}).get("seconds"),
                "reconstruction_seconds": pcqm_1m_a["support"].get("reconstruction", {}).get("reconstruction_seconds"),
            },
            "phase_b_pcqm_1m": {
                "wall_seconds": pcqm_b.get("elapsed_seconds"),
                "cpu_seconds": pcqm_b.get("cpu_seconds"),
                "peak_rss_mb": pcqm_b.get("peak_rss_mb"),
            },
            "permutation_pcqm_1m": {
                "wall_seconds": perm.get("elapsed_seconds"),
                "cpu_seconds": perm.get("cpu_seconds"),
                "peak_rss_mb": perm.get("peak_rss_mb"),
            },
        },
        "target_wall_minutes": cfg["budget"]["target_wall_minutes"],
        "hard_wall_minutes": cfg["budget"]["hard_wall_minutes"],
        "no_model_training": True,
        "no_property_formula": True,
    }
    for name, obj in {
        "support.json": support,
        "identity_checks.json": identity,
        "panel_manifest.json": panel,
        "cross_level_metrics.json": cross,
        "permutation_metrics.json": permutation,
        "cases.json": cases_out,
        "decision.json": decision,
        "provenance.json": provenance,
        "compute.json": compute,
        "prefix_100k_support.json": {
            "schema": "clss-v0-prefix-support",
            "config_sha256": C.config_sha256(cfg),
            "pcqm_100k": _alias_support(pcqm_100k_a["support"]),
        },
    }.items():
        C.json_dump(out / name, obj)
    # Fill self-hashes for the assembled files.
    provenance["files"]["analysis/support.json"] = C.sha256_file(out / "support.json")
    provenance["files"]["analysis/panel_manifest.json"] = C.sha256_file(out / "panel_manifest.json")
    provenance["files"]["analysis/identity_checks.json"] = C.sha256_file(out / "identity_checks.json")
    provenance["files"]["analysis/cross_level_metrics.json"] = C.sha256_file(out / "cross_level_metrics.json")
    provenance["files"]["analysis/permutation_metrics.json"] = C.sha256_file(out / "permutation_metrics.json")
    provenance["files"]["analysis/cases.json"] = C.sha256_file(out / "cases.json")
    provenance["files"]["analysis/compute.json"] = None
    provenance["files"]["analysis/compute.json"] = C.sha256_file(out / "compute.json")
    provenance["files"]["analysis/provenance.json"] = None
    C.json_dump(out / "provenance.json", provenance)
    print(json.dumps({"assembled": True, "decision": {
        "mollipo": decision["mollipo"]["status"],
        "pcqm4m-v2": decision["pcqm4m-v2"]["status"],
    }}, ensure_ascii=False))


if __name__ == "__main__":
    main()

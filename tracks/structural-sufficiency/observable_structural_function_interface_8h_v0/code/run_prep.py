"""Preparation stage: build caches, freeze the panel and audit structure support.

Runs on CPU.  Reads only structure/identity tables until the panel freeze file
exists; the label attachment happens afterwards in ``osfi_panel.attach_panel_labels``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import osfi_common as C
import osfi_data as D
import osfi_graph as G
import osfi_panel as P


def save_cache(name: str, obj: dict[str, Any]) -> str:
    import torch

    C.CACHE.mkdir(parents=True, exist_ok=True)
    path = C.CACHE / f"{name}.pt"
    torch.save(obj, path)
    return C.sha256_file(path)


def radius2_support(path: Path) -> dict[str, Any]:
    """Exact typed radius-2 support of Valid against the official Train 10k."""
    import torch

    tr = torch.load(C.ZINC_TRAIN, map_location="cpu", weights_only=False, mmap=True)
    va = torch.load(C.ZINC_VALID, map_location="cpu", weights_only=False, mmap=True)

    def graphs(cache):
        ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
        bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
        at = np.asarray(cache["atom_type"], dtype=np.int64)
        bi = np.asarray(cache["bond_index"], dtype=np.int64)
        bt = np.asarray(cache["bond_type"], dtype=np.int64)
        out = []
        for m in range(int(cache["n_molecules"])):
            a0, a1 = int(ap[m]), int(ap[m + 1])
            b0, b1 = int(bp[m]), int(bp[m + 1])
            bonds = [(int(u), int(v), int(t) + 1) for (u, v), t in
                     zip(bi[b0:b1].tolist(), bt[b0:b1].tolist())]
            out.append((at[a0:a1], bonds))
        return out

    tr_sets, _ = D.radius2_signature_sets(graphs(tr))
    va_sets, va_atoms = D.radius2_signature_sets(graphs(va))
    seen = set().union(*tr_sets) if tr_sets else set()
    all_supported = np.zeros(len(va_sets), dtype=bool)
    unseen_fraction = np.zeros(len(va_sets), dtype=np.float64)
    for i, ss in enumerate(va_sets):
        per_atom = va_atoms[i]
        unseen = [a for a in per_atom if a not in seen]
        all_supported[i] = len(unseen) == 0
        unseen_fraction[i] = len(unseen) / max(1, len(per_atom))
    res = {
        "train_train_signature_vocab": int(len(seen)),
        "valid_molecules": int(len(va_sets)),
        "all_local_structures_seen": int(all_supported.sum()),
        "at_least_one_unseen": int((~all_supported).sum()),
        "unseen_atom_mass_fraction": float(unseen_fraction.mean()),
        "unseen_atom_mass_fraction_among_any_unseen": float(unseen_fraction[~all_supported].mean())
        if (~all_supported).any() else 0.0,
        "definition": "exact typed radius-2 rooted signatures, Train-10k vocabulary",
    }
    np.savez(C.CACHE / "zinc_radius2.npz", all_supported=all_supported,
             unseen_fraction=unseen_fraction)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    args = ap.parse_args()
    C.ensure_dirs()
    t0 = time.time()
    report: dict[str, Any] = {"stages": {}}

    if args.stage in ("all", "lipo"):
        t = time.time()
        lipo = D.prepare_lipo()
        sha = save_cache("lipo", lipo)
        report["stages"]["lipo"] = {
            "seconds": round(time.time() - t, 1), "cache_sha256": sha,
            "coverage": lipo["coverage"], "reassembly_fail": lipo["reassembly_fail"],
            "spec": lipo["spec"], "vocab_fields": lipo["vocab"]["fields"],
            "n_fit": int(len(lipo["fit_rows"])), "n_dev": int(len(lipo["dev_rows"])),
            "n_cut_fit": int(sum(r["has_cut"] for r in lipo["cut_rows"] if r["split"] == "fit")),
            "n_cut_dev": int(sum(r["has_cut"] for r in lipo["cut_rows"] if r["split"] == "dev")),
            "cut_candidates": {str(k): int(v) for k, v in
                               zip(*np.unique([r["n_candidates"] for r in lipo["cut_rows"]],
                                              return_counts=True))},
        }
    if args.stage in ("all", "zinc"):
        t = time.time()
        zinc = D.prepare_zinc()
        sha = save_cache("zinc", zinc)
        rep = {
            "seconds": round(time.time() - t, 1), "cache_sha256": sha,
            "coverage": zinc["coverage"], "reassembly_fail": zinc["reassembly_fail"],
            "spec": zinc["spec"], "vocab_fields": zinc["vocab"]["fields"],
            "n_train": zinc["n_train"], "n_valid": zinc["n_valid"],
            "n_cut_train": int(sum(r["has_cut"] for r in zinc["cut_rows"] if r["split"] == "train")),
            "n_cut_valid": int(sum(r["has_cut"] for r in zinc["cut_rows"] if r["split"] == "valid")),
        }
        try:
            rep["radius2"] = radius2_support(C.CACHE / "zinc_radius2.npz")
        except Exception as exc:  # pragma: no cover
            rep["radius2_error"] = repr(exc)
        report["stages"]["zinc"] = rep
    if args.stage in ("all", "panel"):
        t = time.time()
        freeze = P.prepare_panel()
        rep = {"freeze_seconds": round(time.time() - t, 1),
               "status": freeze.get("status"), "k_ref": freeze.get("k_ref_final"),
               "fallback": freeze.get("fallback"),
               "contexts": freeze.get("contexts_accepted"),
               "cells": freeze.get("n_selected_molecules"),
               "splits": freeze.get("accepted_contexts_by_split"),
               "subset_support": freeze.get("subset_support")}
        if freeze.get("status") == "FROZEN_BEFORE_LABELS":
            t2 = time.time()
            panel = P.attach_panel_labels(freeze)
            sha = save_cache("panel", panel)
            rep.update({"attach_seconds": round(time.time() - t2, 1), "cache_sha256": sha,
                        "n_samples": panel["n_samples"], "missing_cut": panel["n_missing_cut"],
                        "spec": panel["spec"], "reference_S_ids": panel["reference_S_ids"],
                        "reference_S_keys": freeze["reference_S_keys"]})
            report["identity"] = osfi_identity(lipo=CACHE_LIPO(), panel=panel)  # noqa: F821
        report["stages"]["panel"] = rep
    report["seconds"] = round(time.time() - t0, 1)
    report["env"] = C.env_info()
    report["git"] = {"sha": C.git_sha(), "dirty": C.git_dirty()}
    C.write_json(C.ANALYSIS / "support_audit.json", report)
    print(json.dumps(report, indent=1)[:4000])


def CACHE_LIPO() -> dict[str, Any]:
    import torch

    return torch.load(C.CACHE / "lipo.pt", map_location="cpu", weights_only=False)


def osfi_identity(lipo, panel) -> dict[str, Any]:
    gids = np.load(C.PCQM_GIDS)
    allow = set(int(g) for g in gids.tolist())
    rows = [int(s["row"]) for s in panel["samples"]]
    return {
        "panel_rows": len(rows),
        "panel_unique_rows": len(set(rows)),
        "panel_rows_outside_train1m": int(sum(1 for g in rows if g not in allow)),
        "lipo_npz_sha256": C.sha256_file(C.LIPO_NPZ),
        "lipo_expected": C.EXPECTED_SHA["lipo_npz"],
        "d0_split_sha256": C.sha256_file(C.D0_SPLIT),
        "d0_expected": C.EXPECTED_SHA["d0_split"],
        "catalogue_sha256": C.sha256_file(C.CATALOGUE),
        "catalogue_expected": C.EXPECTED_SHA["catalogue_pairs"],
        "lipo_fit": int(len(lipo["fit_rows"])), "lipo_dev": int(len(lipo["dev_rows"])),
        "lipo_fit_dev_overlap": int(len(np.intersect1d(lipo["fit_rows"], lipo["dev_rows"]))),
    }


if __name__ == "__main__":
    main()

"""Compute the protocol section 15 gates on the real cached data."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

import osfi_checks as CK
import osfi_common as C
import osfi_graph as G


def load(name: str) -> dict:
    import torch

    return torch.load(C.CACHE / f"{name}.pt", map_location="cpu", weights_only=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    C.ensure_dirs()
    t0 = time.time()
    lipo = load("lipo")
    zinc = load("zinc")
    panel = load("panel")
    lspec = G.spec_from_dict(lipo["spec"])
    pspec = G.spec_from_dict(panel["spec"])

    checks: dict = {"gates": {}, "synthetic": {}, "identity": {}, "env": C.env_info(),
                    "git": {"sha": C.git_sha(), "dirty": C.git_dirty()}}

    checks["identity"] = CK.data_identity(panel, lipo, zinc)

    gates = []
    gates.append(CK.gate_relabel_invariance(lipo, lspec))
    gates.append(CK.gate_relabel_invariance(panel, pspec, n=6))
    gates.append(CK.gate_edge_order(panel, pspec))
    gates.append(CK.gate_batch_invariance(panel, pspec))
    gates.append(CK.gate_bind_mean_shapes(panel, pspec))
    gates.append(CK.gate_no_extra_inputs(pspec))
    gates.append(CK.gate_no_extra_inputs(lspec))
    gates.append(CK.gate_oracle_isolation())
    gates.append(CK.gate_unique_cut_numbering(lipo, zinc))
    gates.append(CK.gate_data_identity_names())
    refs = [int(x) for x in C.read_json(C.ANALYSIS / "panel_freeze.json")["reference_S_ids"]]
    channel = {r: i for i, r in enumerate(refs)}
    k_ref = len(refs) - 1
    for space in ("linear", "quadratic"):
        gates.append(CK.gate_matched_layout(pspec, k_ref, space, refs, channel))
        gates.append(CK.gate_anchor_algebra(pspec, k_ref, space, refs, channel,
                                            _synthetic_samples(panel, refs, pspec, k_ref)))
    checks["gates"] = gates
    checks["synthetic"]["response_matrix"] = CK.synthetic_oracle_check()
    checks["synthetic"]["reference_pinning"] = CK.check_reference_pinning_synthetic()

    # measured MEAN intervention strength on real fragments
    import torch

    enc = G.Enc(pspec)
    graphs = [s["C"] for s in panel["samples"][:64] if s.get("C") is not None]
    batch = G.build_batch(graphs, pspec, torch.device("cpu"))
    stats: dict = {}
    with torch.no_grad():
        enc(batch, mode="mean", mixing_stats=stats)
    checks["mean_intervention_panel"] = stats
    frac = np.mean([v["nontrivial_fraction"] for v in stats.values()])
    checks["mean_nontrivial_fraction_panel"] = float(frac)
    checks["weak_binding_intervention_panel"] = bool(frac < 0.30)

    checks["all_pass"] = bool(
        checks["identity"]["pass"]
        and all(g["pass"] for g in gates)
        and checks["synthetic"]["response_matrix"]["ok"]
        and checks["synthetic"]["reference_pinning"]["pass"])
    checks["seconds"] = round(time.time() - t0, 1)
    C.write_json(C.ANALYSIS / "checks.json", checks)
    print(json.dumps({"all_pass": checks["all_pass"],
                      "gates": {g["name"]: g["pass"] for g in gates},
                      "identity_pass": checks["identity"]["pass"],
                      "synthetic_ok": checks["synthetic"]["response_matrix"]["ok"],
                      "mean_nontrivial_fraction": checks["mean_nontrivial_fraction_panel"]},
                     indent=1))


def _synthetic_samples(panel: dict, refs, spec, k_ref: int):
    """Real C graphs combined with the real reference S graphs for the algebra check."""
    by_sid = {}
    for s in panel["samples"]:
        by_sid.setdefault(int(s["S_id"]), s["S"])
    out = []
    contexts = {}
    for s in panel["samples"]:
        if s["is_reference"]:
            continue
        contexts.setdefault(int(s["context"]), s["C"])
        if len(contexts) >= 2:
            break
    for ctx, c_graph in contexts.items():
        for sid in refs:
            out.append({"C": c_graph, "S": by_sid[int(sid)], "S_id": int(sid)})
        nonref = [k for k in by_sid if k not in set(refs)][:1]
        for sid in nonref:
            out.append({"C": c_graph, "S": by_sid[int(sid)], "S_id": int(sid)})
    return out


if __name__ == "__main__":
    main()

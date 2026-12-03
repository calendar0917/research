"""Two real worked examples: node roles, input scope, old (d,u), new mixing,
and the denominator change of the whole-graph ratio."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import osf_adapt as A
import osf_basis as B
import osf_common as C
import osf_design as DS
import osf_real as RL


def _top_instance(ev: DS.EvalGraph, fam: A.FamilyData) -> int | None:
    keys = ev.pieces.pt_keys[fam.template]
    hits = [i for i, k in enumerate(keys) if k == fam.key]
    return hits[0] if hits else None


def example(role: str, model: A.SourceModel, data: RL.StageData, lam: np.ndarray) -> dict[str, Any]:
    fam = data.families[role]
    # pick the support graph with the largest vertex spread (most informative)
    best = None
    for i, ev in enumerate(fam.support):
        Ns, Ds = DS.vertices(ev, model.n, model.d, model.pi0, family=fam.family())
        spread = float(np.max(Ns / Ds) - np.min(Ns / Ds))
        if best is None or spread > best[0]:
            best = (spread, i, Ns, Ds)
    spread, idx, Ns, Ds = best
    ev = fam.support[idx]
    pieces = ev.pieces
    inst_i = _top_instance(ev, fam)
    inst = pieces.pt[fam.template][inst_i]
    template, key = fam.family()
    roles = list(C.P5_CALLS) if template == "P5" else list(C.T5_CALLS)
    mapping = inst.mappings_nodes[0]
    anchors = [int(mapping[B.__dict__.get("ANCHOR_POS", {}).get(template, 0)])] if False else []
    node_attrs = {}
    g_loc = int(data.manifest.families[role].support_rows[idx])
    g = data.real.graphs["train"][g_loc]
    for pos, node in enumerate(mapping):
        node_attrs[f"pos{pos}"] = {"node": int(node),
                                   "atom_cat": [int(x) for x in g.atom_cat[int(node)]]}
    d_call, n_call = B.call_values(pieces, model.n, model.d)
    calls = []
    for row in inst.calls.tolist():
        for c in row:
            calls.append({"call": int(c), "bank": "W0" if int(pieces.wedge_group[c]) == 0 else "W1",
                          "d": [float(x) for x in d_call[int(c)]],
                          "u": [float(n_call[int(c)] / d_call[int(c)])]})
    denom = {"D_option0": float(Ds[0]), "D_vertices": [float(x) for x in Ds],
             "relative_change": [float(x / Ds[0] - 1.0) for x in Ds]}
    return {
        "role": role, "support_row": int(g_loc), "template": template,
        "canonical_key": list(key), "anchor_position": 2 if template == "P5" else 0,
        "anchor_node": int(mapping[2] if template == "P5" else mapping[0]),
        "call_windows": [[int(x) for x in w] for w in roles],
        "role_mapping": [int(x) for x in mapping],
        "node_attributes": node_attrs,
        "old_values": calls,
        "lambda": [float(x) for x in lam],
        "vertex_spread_std": spread,
        "denominator": denom,
        "label_std": float(fam.y_support[idx]),
        "note": "these numbers describe the model's computation, not chemistry",
    }


def run() -> dict[str, Any]:
    frozen = C.read_json(C.ANALYSIS / "freeze.json")
    scope = B.Scope(frozen["scope"]["w0"], frozen["scope"]["w1"])
    data = RL.load_stage(("D1", "D2"), scope)
    src = RL.fit_source(data)
    model = src["model"]
    out = {}
    for role in ("D1", "D2"):
        fam = data.families[role]
        Ns, Ds = A.family_vertices(fam, model, "support", mode="point")
        k = 16
        fit = A.fit_point(Ns[:k], Ds[:k], fam.y_support[:k], alpha=frozen["alpha"])
        out[role] = example(role, model, data, fit["pi"])
        out[role]["k"] = k
    payload = {"source": {"rmse_fit_raw": src["rmse_fit_raw"], "rmse_dev_raw": src["rmse_dev_raw"],
                          "pi": src["pi"]["pi"].tolist()},
               "examples": out}
    C.write_json(C.ANALYSIS / "real_examples.json", payload)
    return payload


if __name__ == "__main__":
    print(json.dumps(run(), indent=1)[:3000])

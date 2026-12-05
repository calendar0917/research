"""Post-hoc single-type Dev diagnostics on the frozen model (no training).

This is not part of the selection rule.  It answers which of the 32 locked types
individually move the frozen model's Dev RMSE, and how much the top-k nested
unions move it.  The model, checkpoint and selection are frozen.
"""

from __future__ import annotations

import argparse
from typing import Any

import numpy as np

import tg_common as C

import sp_train as SPT
import tg_train
from tg_validate import _dev_pack, _mask_q, _predict_dev


def run(split: str) -> dict[str, Any]:
    sel = C.load_selection(split)
    if sel["status"] != "FROZEN":
        raise RuntimeError("selection is not frozen")
    types = [int(e["type_id"]) for e in sel["discovered"]]
    scores = [float(e["score"]) for e in sel["discovered"]]
    order = np.argsort(-np.asarray(scores), kind="stable")
    types = [types[i] for i in order]
    roles_of_type = C.type_roles(split)
    run_dir = SPT.C.RESULTS / f"p0_{split}_CACHE-LEGACY"
    model, ckpt, _ = tg_train.load_model_from_checkpoint(run_dir / "checkpoint_best.pt")
    model.eval()
    q_full = C.q_all(split)
    pack = _dev_pack(split, q_full)
    basis = C.basis(split)
    mean, std = float(ckpt["label_mean"]), float(ckpt["label_std"])
    y = pack["y"]
    full = _predict_dev(model, pack, pack["q"], mean, std)
    full_rmse = float(np.sqrt(np.mean((full - y) ** 2)))
    se_full = (full - y) ** 2
    rows = []
    mol_sets = {}
    for t in types:
        roles = roles_of_type[t]
        qm, cov = _mask_q(pack, basis, roles)
        pred = _predict_dev(model, pack, qm, mean, std)
        se = (pred - y) ** 2
        contrib = se - se_full
        changed = np.flatnonzero(np.abs(qm - pack["q"]).sum(axis=1) != 0)
        graphs = np.unique(pack["atom_graph"][changed]) if changed.size else np.zeros(0, np.int64)
        mol_sets[t] = set(int(g) for g in graphs.tolist())
        rows.append({
            "type_id": int(t), "k": int(C.structure_json(split, t)["k"]),
            "type_key": C.structure_json(split, t)["type_key"],
            "n_dev_molecules": int(graphs.size),
            "dev_coverage": float(graphs.size) / float(pack["n"].size),
            "rmse_masked": float(np.sqrt(np.mean(se))),
            "harm_rmse": float(np.sqrt(np.mean(se)) - full_rmse),
            "mean_mse_contribution": float(np.mean(contrib)),
            "positive_fraction": float(np.mean(contrib[graphs] > 0)) if graphs.size else 0.0,
            "roles": [int(r) for r in roles],
            "coverage": cov,
        })
    cumulative = []
    for k in (1, 2, 4, 8, 16, 32):
        roles = sorted({int(r) for t in types[:k] for r in roles_of_type[t]})
        qm, cov = _mask_q(pack, basis, roles)
        pred = _predict_dev(model, pack, qm, mean, std)
        rmse = float(np.sqrt(np.mean((pred - y) ** 2)))
        cumulative.append({"top_k": k, "roles": len(roles), "rmse": rmse,
                           "harm_rmse": rmse - full_rmse,
                           "coverage": cov})
    top8 = types[:8]
    overlap = {}
    for i, a in enumerate(top8):
        for b in top8[i + 1:]:
            inter = len(mol_sets[a] & mol_sets[b])
            union = len(mol_sets[a] | mol_sets[b])
            overlap[f"{a}|{b}"] = {"intersection": int(inter),
                                   "jaccard": float(inter / union) if union else 0.0}
    body = {
        "split": split, "selection_sha256": sel["selection_sha256"],
        "full_rmse": full_rmse, "n_dev": int(pack["n"].size),
        "types_by_score": rows, "cumulative_topk": cumulative,
        "pairwise_molecule_overlap_top8": overlap,
        "label": "post-hoc diagnostic; no selection, no training",
        "utc": C.utcnow(),
    }
    C.write_json(C.ANALYSIS / f"single_type_{split}.json", body)
    C.log(f"single-type {split}: full {full_rmse:.4f}; top1 harm {rows[0]['harm_rmse']:.4f} "
          f"(type {rows[0]['type_id']}), top32 harm {cumulative[-1]['harm_rmse']:.4f}")
    return body


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="D0", choices=list(C.SPLITS))
    args = parser.parse_args()
    run(args.split)


if __name__ == "__main__":
    main()

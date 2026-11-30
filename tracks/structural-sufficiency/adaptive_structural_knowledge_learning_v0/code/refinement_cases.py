"""Phase D 11.2 - frozen fine-detail refinement intervention on a trained B model.

For a real FULL type f we hide *only* its fine identity: its occurrences are
scored at the MID resolution the model already knows (its C/M content is kept).
We then read off, on real D_check molecules,

    D_f(G) = prediction_full(G) - prediction_coarsened_f(G)
    U_f(G) = loss_coarsened_f(G) - loss_full(G)

U_f > 0 means that, for this model and this molecule context, keeping the fine
detail is better for prediction.  This is a model- and context-dependent quantity:
it is not a chemical causal effect and is not additive across structures.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import asrl_common as K
import asrl_data as D
import asrl_model as M

MAX_CASES = 6
MIN_DOC = 20
MIN_SCAF = 5


def _candidates(b: D.Bundle) -> list[dict]:
    fit = b.fit
    doc = np.asarray((b.xF[fit] > 0).sum(axis=0)).ravel()
    mass = np.asarray(b.xF[fit].sum(axis=0)).ravel()
    f2m = b.f2m[b.f_keep]
    n_children = np.bincount(f2m, minlength=b.nM)
    # scaffold support of each FULL type over D_fit
    scaff = b.scaffold
    rows, cols = b.xF[fit].nonzero()
    pairs = np.unique(np.stack([cols, scaff[fit][rows]], axis=1), axis=0)
    scaf_doc = np.bincount(pairs[:, 0], minlength=b.nF)
    cand = np.flatnonzero((doc >= MIN_DOC) & (scaf_doc >= MIN_SCAF)
                          & (n_children[f2m] >= 2) & b.has_f_param)
    order = np.argsort(-mass[cand])
    out = []
    seen_m = set()
    for i in cand[order].tolist():
        m = int(f2m[i])
        if m in seen_m:
            continue
        seen_m.add(m)
        out.append({"f": i, "m": m, "c": int(b.m2c[m]), "doc_freq_fit": int(doc[i]),
                    "scaffold_freq_fit": int(scaf_doc[i]),
                    "fit_mass_frac": float(mass[i] / max(mass.sum(), 1e-12))})
        if len(out) >= MAX_CASES:
            break
    return out


def _loss(b: D.Bundle, rows: np.ndarray, pred: np.ndarray) -> np.ndarray:
    if b.name == "hiv":
        pos = float(b.y[b.fit].sum())
        neg = float(b.fit.size - pos)
        w = np.where(b.y > 0, b.fit.size / (2 * pos), b.fit.size / (2 * neg))
        w = w / w[b.fit].mean()
        z = pred
        y = b.y[rows]
        ll = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return w[rows] * ll
    return (pred - b.y[rows]) ** 2


def run(dataset: str, arm: str = "B-RESOLUTION") -> dict:
    b = D.Bundle(dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck_path = K.RUNS / dataset / f"{arm}_seed0" / "model.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    torch.manual_seed(int(ck["spec"].get("seed", K.SEED)))
    model = M.DetailReader(b, seed=int(ck["spec"].get("seed", K.SEED)))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    raw = ck["spec"].get("parameterisation", "detail") == "raw"
    size = M.size_block(b, b.fit)
    rows = b.check
    base = M.predict(model, b.xF, size, rows, device, kind="detail", raw=raw)
    out = {"dataset": dataset, "arm": arm, "model_best_epoch": ck.get("best_epoch"),
           "n_check_rows": int(rows.size), "cases": []}
    with torch.no_grad():
        eff = model.eff_weights(raw=raw).clone() if raw else model.eff_weights().clone()
        # coarsened response for one type = drop its fine identity only
        WC, WM, WF = model._pads()
        if not raw:
            wc_avg, wm_avg = model._averages(WC, WM, WF)
    for case in _candidates(b):
        f = case["f"]
        rows_f = np.flatnonzero(np.asarray(b.xF[rows][:, f].todense()).ravel() > 0)
        if rows_f.size < 5:
            continue
        sel = rows[rows_f]
        eff_c = eff.clone()
        with torch.no_grad():
            if raw:
                # RAW: remove the fine column, keep C and M
                eff_c[f] = (WC[torch.tensor([b.c_gather[f]])]
                            + WM[torch.tensor([b.m_gather[f]])]).squeeze(0)
            else:
                eff_c[f] = (WC[torch.tensor([b.c_gather[f]])]
                            + (WM[torch.tensor([b.m_gather[f]])]
                               - wc_avg[torch.tensor([b.c_gather[f]])])).squeeze(0)
        model.eval()
        p_full = M.predict(model, b.xF, size, sel, device, kind="detail", raw=raw)
        with torch.no_grad():
            out_batches = []
            for s0 in range(0, sel.size, 4096):
                sl = sel[s0:s0 + 4096]
                xs = torch.from_numpy(size[sl]).to(device)
                xb = M.sparse_batch(b.xF, sl, device)
                out_batches.append(model(xs, xb, eff_c).detach().cpu().numpy())
            p_coarse = np.concatenate(out_batches) if out_batches else np.zeros(0)
        l_full = _loss(b, sel, p_full)
        l_coarse = _loss(b, sel, p_coarse)
        rec = dict(case)
        rec.update({
            "n_check_molecules": int(sel.size),
            "n_check_scaffolds": int(np.unique(b.scaffold[sel]).size),
            "mean_abs_delta_prediction": float(np.mean(np.abs(p_coarse - p_full))),
            "mean_delta_prediction": float(np.mean(p_coarse - p_full)),
            "sum_utility": float(np.sum(l_coarse - l_full)),
            "mean_utility": float(np.mean(l_coarse - l_full)),
            "frac_utility_positive": float(np.mean(l_coarse - l_full > 0)),
            "loss_full": float(np.mean(l_full)), "loss_coarsened": float(np.mean(l_coarse)),
        })
        if dataset == "hiv":
            rec["n_positive"] = int(b.y[sel].sum())
            rec["n_negative"] = int(sel.size - b.y[sel].sum())
        out["cases"].append(rec)
    # attribute-level description (which columns are kept / hidden)
    mid = {"M_ENV": (D.MID_CANDIDATES[0][1], D.MID_CANDIDATES[0][2]),
           "M_ATTR": (D.MID_CANDIDATES[1][1], D.MID_CANDIDATES[1][2])}[b.midspec]
    out["attribute_view"] = {
        "midspec": b.midspec,
        "coarse_atom_columns": list(D.COARSE_ATOM_COLS),
        "mid_atom_columns": list(mid[0]),
        "full_atom_columns": list(D.FULL_ATOM_COLS),
        "mid_bond_columns": list(mid[1]),
        "hidden_at_mid": {"atom": [c for c in D.FULL_ATOM_COLS if c not in mid[0]],
                          "bond": [c for c in D.FULL_BOND_COLS if c not in mid[1]]},
        "kept_at_mid": {"atom": list(mid[0]), "bond": list(mid[1])},
    }
    K.write_json(K.ANALYSIS / f"refinement_cases_{dataset}.json", out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", default="B-RESOLUTION")
    args = ap.parse_args()
    out = run(args.dataset, args.arm)
    print(json.dumps({k: out[k] for k in ("dataset", "arm", "attribute_view")}, indent=1))
    for c in out["cases"]:
        print(f"  f={c['f']} doc={c['doc_freq_fit']} mols={c['n_check_molecules']} "
              f"|dP|={c['mean_abs_delta_prediction']:.4f} U={c['sum_utility']:.4f} "
              f"frac+={c['frac_utility_positive']:.2f}")


if __name__ == "__main__":
    main()

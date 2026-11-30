"""Phase D 11.3 - task-adaptive structural-detail selection.

Question: with a *fixed* fine-detail budget, does choosing which fine identities
deserve an independent coordinate from held-out refinement utility beat choosing
by frequency, or a matched random choice?

Procedure (all frozen before any task result is inspected):
  1. candidate set from D_fit support only (doc >= 20, scaffold >= 5, MID parent
     with >= 2 learnable FULL children), ranked by occurrence mass, cap 512;
  2. one fixed calibration scaffold fold of D_fit is held out; a B-family model
     is trained on the other folds at the champion's frozen epoch (no D_check
     use, no epoch search);
  3. for every candidate the held-out refinement utility is measured on the
     calibration molecules;
  4. K = floor(n_cand/2) fine identities are kept, chosen by task utility /
     frequency / matched random.  Everything else keeps its real MID/COARSE
     content but loses the independent fine coordinate.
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

MIN_DOC = 20
MIN_SCAF = 5
MAX_CAND = 512
CAL_FOLD = 0
SUPPORT_BINS = (20, 50, 200)
# Pre-declared calibration budget (no D_check use, no epoch search): the utility
# estimate needs a partly converged B-family model, so the calibration epoch is a
# fixed fraction of the training budget rather than the D_check-selected checkpoint.
CALIB_EPOCH = {"hiv": 20, "lipo": 60}


def candidates(b: D.Bundle) -> dict:
    fit = b.fit
    doc = np.asarray((b.xF[fit] > 0).sum(axis=0)).ravel()
    mass = np.asarray(b.xF[fit].sum(axis=0)).ravel()
    rows, cols = b.xF[fit].nonzero()
    pairs = np.unique(np.stack([cols, b.scaffold[fit][rows]], axis=1), axis=0)
    scaf_doc = np.bincount(pairs[:, 0], minlength=b.nF)
    n_learnable_child = np.bincount(b.f2m[b.fit_vis_f], minlength=b.nM)
    ok = (doc >= MIN_DOC) & (scaf_doc >= MIN_SCAF) & b.fit_vis_f
    ok &= (n_learnable_child[b.f2m] >= 2)
    cand = np.flatnonzero(ok)
    order = np.argsort(-mass[cand], kind="stable")
    cand = cand[order][:MAX_CAND]
    total = float(np.asarray(b.xF[fit].sum()))
    mass_frac = float(mass[cand].sum() / max(total, 1e-12))
    return {"ids": cand, "doc": doc[cand], "scaf": scaf_doc[cand],
            "mass": mass[cand], "mass_frac": mass_frac,
            "order": b.full_order[cand], "n_candidates": int(cand.size),
            "weak": bool(cand.size < 8 or mass_frac < 0.10)}


def _loss(b: D.Bundle, rows, pred, fit_rows):
    if b.name == "hiv":
        pos = float(b.y[fit_rows].sum())
        neg = float(fit_rows.size - pos)
        w = np.where(b.y > 0, fit_rows.size / (2 * pos), fit_rows.size / (2 * neg))
        w = w / w[fit_rows].mean()
        z = pred
        y = b.y[rows]
        return w[rows] * (np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z))))
    return (pred - b.y[rows]) ** 2


def calibration(b: D.Bundle, arm: str, train_rows: np.ndarray, cal_rows: np.ndarray,
                epoch: int, seed: int = K.SEED, out_dir: Path | None = None):
    spec = {"arm": f"CALIB-{arm}", "kind": "detail", "parameterisation": "detail",
            "seed": seed, "epochs": epoch, "frozen_epoch": epoch,
            "save_epochs": [epoch], "fit_rows": train_rows.tolist(), "phase": "calib"}
    summary = M.train_arm(b, spec, out_dir=out_dir, verbose=False)
    ck = torch.load(Path(out_dir) / "model.pt", map_location="cpu", weights_only=False)
    torch.manual_seed(seed)
    model = M.DetailReader(b, seed=seed)
    model.load_state_dict(ck["state_dict"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    size = M.size_block(b, train_rows)
    base = M.predict(model, b.xF, size, cal_rows, device, kind="detail")
    l_full = _loss(b, cal_rows, base, train_rows)
    with torch.no_grad():
        eff = model.eff_weights().clone()
        WC, WM, WF = model._pads()
        wc_avg, wm_avg = model._averages(WC, WM, WF)
    return model, size, device, cal_rows, base, l_full, eff, (WC, WM, wc_avg)


def score_candidates(b: D.Bundle, model, size, device, cal_rows, base, l_full, eff,
                     levels, cand: np.ndarray) -> dict:
    WC, WM, wc_avg = levels
    scores = np.full(b.nF, np.nan)
    stats = []
    for f in cand.tolist():
        rows_f = np.flatnonzero(np.asarray(b.xF[cal_rows][:, f].todense()).ravel() > 0)
        if rows_f.size < 5:
            continue
        sel = cal_rows[rows_f]
        eff_c = eff.clone()
        with torch.no_grad():
            ci = torch.tensor([b.c_gather[f]])
            mi = torch.tensor([b.m_gather[f]])
            eff_c[f] = (WC[ci] + (WM[mi] - wc_avg[ci])).squeeze(0)
            preds = []
            for s0 in range(0, sel.size, 4096):
                sl = sel[s0:s0 + 4096]
                z = model(torch.from_numpy(size[sl]).to(device),
                          M.sparse_batch(b.xF, sl, device), eff_c)
                preds.append(z.detach().cpu().numpy())
        p_c = np.concatenate(preds)
        l_c = _loss(b, sel, p_c, b.fit)
        u = float(np.sum(l_c - l_full[rows_f]))
        scores[f] = u
        stats.append({"f": int(f), "n_molecules": int(sel.size),
                      "n_scaffolds": int(np.unique(b.scaffold[sel]).size),
                      "utility": u, "mean_utility": u / sel.size,
                      "mean_abs_delta": float(np.mean(np.abs(p_c - base[rows_f])))})
    return {"scores": scores, "stats": stats}


def _select(cand: np.ndarray, K_: int, scores: np.ndarray, doc: np.ndarray,
            order: np.ndarray, seed: int = K.SEED) -> dict:
    """doc/order are aligned with `cand`; returns dicts of positions in `cand`."""
    valid = np.isfinite(scores[cand])
    pos = np.flatnonzero(valid)
    task = pos[np.argsort(-scores[cand][pos], kind="stable")][:K_]
    freq = np.argsort(-doc, kind="stable")[:K_]
    rng = np.random.default_rng(seed)
    bins_doc = np.digitize(doc, SUPPORT_BINS)
    cells = {}
    for i in range(cand.size):
        cells.setdefault((int(order[i]), int(bins_doc[i])), []).append(int(i))
    chosen = []
    quotas = {k: int(round(K_ * len(v) / cand.size)) for k, v in cells.items()}
    for k in sorted(cells):
        v = np.asarray(cells[k], np.int64)
        q = min(len(v), max(0, quotas[k]))
        if q:
            chosen.extend(rng.choice(v, size=q, replace=False).tolist())
    taken = set(chosen)
    rest = [int(i) for i in range(cand.size) if int(i) not in taken]
    rng.shuffle(rest)
    chosen.extend(rest[: max(0, K_ - len(chosen))])
    random_sel = np.asarray(chosen[:K_], np.int64)
    return {"task": task, "freq": freq, "random": random_sel}


def run(dataset: str, arm: str = "B-RESOLUTION", calib_epoch: int | None = None,
        limit: int = 0) -> dict:
    b = D.Bundle(dataset)
    epoch = int(calib_epoch or CALIB_EPOCH[dataset])
    cand = candidates(b)
    if limit:  # debug only: truncate the ranked candidate list
        keep = cand["ids"][:limit]
        m = np.isin(cand["ids"], keep)
        for k in ("ids", "doc", "scaf", "mass", "order"):
            cand[k] = cand[k][m]
        cand["n_candidates"] = int(cand["ids"].size)
    out = {"dataset": dataset, "arm": arm, "calibration_epoch": epoch,
           "candidate_rule": {"min_doc": MIN_DOC, "min_scaffold": MIN_SCAF,
                              "max_candidates": MAX_CAND, "calibration_fold": CAL_FOLD},
           "n_candidates": cand["n_candidates"], "candidate_mass_frac": cand["mass_frac"],
           "weak": cand["weak"]}
    if cand["weak"]:
        out["decision"] = "REFINEMENT_SELECTION_WEAK"
        K.write_json(K.ANALYSIS / f"refinement_selection_{dataset}.json", out)
        return out
    train_rows = b.fit[b.fold3[b.fit] != CAL_FOLD]
    cal_rows = b.fit[b.fold3[b.fit] == CAL_FOLD]
    out["calibration"] = {"n_train_rows": int(train_rows.size),
                          "n_calibration_rows": int(cal_rows.size),
                          "frozen_epoch": epoch}
    model, size, device, cal_rows, base, l_full, eff, levels = calibration(
        b, arm, train_rows, cal_rows, epoch, out_dir=K.RUNS / dataset / f"CALIB-{arm}_seed0")
    sc = score_candidates(b, model, size, device, cal_rows, base, l_full, eff, levels,
                          cand["ids"])
    K_ = int(cand["n_candidates"] // 2)
    sel_pos = _select(cand["ids"], K_, sc["scores"], cand["doc"], cand["order"])
    sel = {k: cand["ids"][v] for k, v in sel_pos.items()}
    kept_mass = {name: float(cand["mass"][np.isin(cand["ids"], ids)].sum()
                             / max(cand["mass"].sum(), 1e-12))
                 for name, ids in sel.items()}
    out.update({"K": K_, "n_candidates_scored": int(np.isfinite(sc["scores"][cand["ids"]]).sum()),
                "kept_candidate_mass_frac": kept_mass,
                "score_summary": {name: {"sum": float(np.nansum(sc["scores"][ids])),
                                         "mean": float(np.nanmean(sc["scores"][ids]))}
                                  for name, ids in sel.items()},
                "candidates": cand["ids"].tolist(),
                "scores": {str(int(f)): float(sc["scores"][f])
                           for f in cand["ids"].tolist() if np.isfinite(sc["scores"][f])},
                "case_stats": sc["stats"][:40],
                "selection": {name: ids.tolist() for name, ids in sel.items()},
                "kept_fine": {name: sorted(set(cand["ids"].tolist()) - set(ids.tolist()))
                              for name, ids in sel.items()}})
    if limit:
        out["decision"] = "DEBUG_LIMITED_RUN"
        print(json.dumps({"debug": True, "n_candidates": out["n_candidates"]}))
        return out
    for name, ids in out["kept_fine"].items():
        np.savez_compressed(K.DATA / f"selection_{dataset}_{name}.npz",
                            ids=np.asarray(ids, np.int64),
                            selected=np.asarray(sel[name], np.int64))
    K.write_json(K.ANALYSIS / f"refinement_selection_{dataset}.json", out)
    print(json.dumps({k: out[k] for k in ("n_candidates", "candidate_mass_frac", "K",
                                          "kept_candidate_mass_frac", "score_summary")},
                     indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["hiv", "lipo"])
    ap.add_argument("--arm", default="B-RESOLUTION")
    ap.add_argument("--calib-epoch", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="debug only: cap candidates")
    args = ap.parse_args()
    run(args.dataset, args.arm, args.calib_epoch or None, args.limit)


if __name__ == "__main__":
    main()

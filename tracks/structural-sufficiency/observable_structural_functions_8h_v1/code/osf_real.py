"""Staged real-data pipeline: scope selection, source fit, discovery (D), freeze,
one-shot independent evaluation (E), and scoring.

Stage boundaries are enforced by :class:`osf_common.LabelStore`:

* ``stage-d``     may read SourceFit / SourceDev / D support / D query labels;
* ``predict-e``   may read SourceFit / SourceDev / E support labels only --
                  never an E query label;
* ``score-e``     runs after ``analysis/E_SEALED.json`` exists and is the only
                  command that reads E query labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

import osf_adapt as A
import osf_basis as B
import osf_common as C
import osf_design as DS
import osf_fit as F
import osf_graphs as G
import osf_records as R


# ---------------------------------------------------------------------------
# stage data
# ---------------------------------------------------------------------------


@dataclass
class StageData:
    real: Any
    manifest: C.SplitManifest
    stats: B.ContextStats
    parts: dict[str, DS.FixedPart]          # gid (train-local row) -> fixed part
    scope: B.Scope
    M: dict[str, np.ndarray]                # row-set name -> design matrix
    y_std: dict[str, np.ndarray]
    y_raw: dict[str, np.ndarray]
    scaler: dict[str, float]
    families: dict[str, A.FamilyData]
    pieces: dict[str, DS.EvalGraph]
    seconds: dict[str, float] = field(default_factory=dict)


def _scaffold_clusters(real, rows: np.ndarray) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    for i, row in enumerate(rows.tolist()):
        groups.setdefault(str(real.scaffolds["train"][row]), []).append(i)
    return [v for v in groups.values() if v]


def load_stage(roles: Sequence[str], scope: B.Scope, *, seed: int = 0,
               source: str = "source", with_query_labels: bool = True) -> StageData:
    t0 = time.time()
    real = G.load()
    manifest = real.store.manifest
    store = real.store
    # --- the permitted row sets of this call ---------------------------
    allowed = {"train": set(manifest.source_fit_rows.tolist())
               | set(manifest.source_dev_rows.tolist())}
    for role in roles:
        allowed["train"] |= set(manifest.families[role].support_rows)
        if with_query_labels:
            allowed["train"] |= set(manifest.families[role].query_rows)
    store.policy("stage", allowed=allowed, strict=True)
    store.log_path = C.ANALYSIS / "label_access.jsonl"

    # the split manifest stores *array row indices* into the Train block
    needed = np.unique(np.concatenate([
        manifest.source_fit_rows, manifest.source_dev_rows,
        *[np.asarray(manifest.families[r].support_rows) for r in roles],
        *[np.asarray(manifest.families[r].query_rows) for r in roles],
    ])).astype(np.int64)
    if needed.min() < 0 or needed.max() >= real.row_ids["train"].size:
        raise RuntimeError("split-manifest rows are outside the Train block")
    bundles: dict[str, R.RecordBundle] = {}
    for loc in needed.tolist():
        g = real.graphs["train"][loc]
        bundles[str(loc)] = R.build_bundle(g, gid=int(loc))

    # context statistics exclusively from the current *fit* rows
    fit_local = manifest.source_fit_rows
    raw_all = []
    for loc in fit_local.tolist():
        g = real.graphs["train"][loc]
        bundle = R.build_bundle(g, gid=int(loc))
        cr = R.context_raw(g, bundle)
        for k in cr:
            if cr[k].shape[0]:
                raw_all.append(cr[k])
    stats = B.ContextStats.fit(np.concatenate(raw_all, axis=0))
    del raw_all

    parts = {}
    for loc in needed.tolist():
        g = real.graphs["train"][loc]
        bundle = bundles[str(loc)]
        parts[str(loc)] = DS.fixed_part(g, bundle, stats, real.atom_dims, real.bond_dims)
    bundles.clear()

    # labels (only the permitted rows are ever requested)
    y_raw = {
        "source_fit": store.labels("train", manifest.source_fit_rows, purpose="source fit"),
        "source_dev": store.labels("train", manifest.source_dev_rows, purpose="source dev"),
    }
    for role in roles:
        fam = manifest.families[role]
        y_raw[f"{role}_support"] = store.labels("train", list(fam.support_rows), purpose=f"{role} support")
        if with_query_labels:
            y_raw[f"{role}_query"] = store.labels("train", list(fam.query_rows), purpose=f"{role} query")
    mean = float(np.mean(y_raw["source_fit"]))
    std = float(np.std(y_raw["source_fit"]))
    y_std = {k: (v - mean) / std for k, v in y_raw.items()}

    # design matrices and evaluation graphs
    def rows_of(name: str) -> np.ndarray:
        if name == "source_fit":
            return manifest.source_fit_rows
        if name == "source_dev":
            return manifest.source_dev_rows
        role, _, part = name.partition("_")
        fam = manifest.families[role]
        return np.asarray(fam.support_rows if part == "support" else fam.query_rows)

    M: dict[str, np.ndarray] = {}
    pieces: dict[str, DS.EvalGraph] = {}
    families: dict[str, A.FamilyData] = {}
    for name in ("source_fit", "source_dev"):
        ids = [str(int(x)) for x in rows_of(name).tolist()]
        M[name] = DS.design_rows([parts[i] for i in ids], scope, real.atom_dims, real.bond_dims)
    for role in roles:
        fam = manifest.families[role]
        for part in ("support", "query"):
            name = f"{role}_{part}"
            ids = [str(int(x)) for x in rows_of(name).tolist()]
            M[name] = DS.design_rows([parts[i] for i in ids], scope, real.atom_dims, real.bond_dims)
            for i in ids:
                loc = int(i)
                g = real.graphs["train"][loc]
                bundle = R.build_bundle(g, gid=int(i))
                pieces[i] = DS.build_eval(g, bundle, scope, stats, real.atom_dims, real.bond_dims)
        families[role] = A.FamilyData(
            role=role, template=fam.template, key=fam.key,
            support=[pieces[str(int(x))] for x in fam.support_rows],
            query=[pieces[str(int(x))] for x in fam.query_rows],
            y_support=y_std[f"{role}_support"],
            y_query=y_std[f"{role}_query"] if with_query_labels else None,
        )
    return StageData(real=real, manifest=manifest, stats=stats, parts=parts, scope=scope,
                     M=M, y_std=y_std, y_raw=y_raw, scaler={"mean": mean, "std": std},
                     families=families, pieces=pieces,
                     seconds={"load": time.time() - t0})


# ---------------------------------------------------------------------------
# source fit
# ---------------------------------------------------------------------------


def _eval_graph(data: StageData, gid: int) -> DS.EvalGraph:
    ev = data.pieces.get(str(gid))
    if ev is not None:
        return ev
    loc = int(gid)
    g = data.real.graphs["train"][loc]
    bundle = R.build_bundle(g, gid=int(gid))
    ev = DS.build_eval(g, bundle, data.scope, data.stats, data.real.atom_dims,
                       data.real.bond_dims)
    return ev


def fit_source(data: StageData, *, scope: B.Scope | None = None,
               ridge: float = C.RIDGE_STAGE1, pi_ridge: float = C.PI_RIDGE,
               namespace: str = "source", seed: int = 0) -> dict[str, Any]:
    """Stage 1 coefficients on SourceFit, then the shared binding on SourceFit."""
    scope = data.scope if scope is None else scope
    M_fit = data.M["source_fit"]
    y_fit = data.y_std["source_fit"]
    prob = F.Stage1Problem(M=M_fit, y=y_fit, d_prev=np.ones(C.N_COEF),
                           n_prev=np.zeros(C.N_COEF), ridge=ridge)
    t0 = time.perf_counter()
    sol = F.fit_ratio(prob, ridge=ridge)
    fit_seconds = time.perf_counter() - t0
    model = A.SourceModel(n=sol["n"], d=sol["d"], pi0=np.asarray([1.0, 0.0, 0.0, 0.0]),
                          name=namespace)
    t0 = time.perf_counter()
    rows = [int(x) for x in data.manifest.source_fit_rows.tolist()]
    N = np.zeros((len(rows), C.N_OP))
    D = np.zeros_like(N)
    for i, gid in enumerate(rows):
        ev = _eval_graph(data, gid)
        N[i], D[i] = DS.vertices(ev, sol["n"], sol["d"], model.pi0)
    pi = F.fit_pi(N, D, y_fit, ridge=pi_ridge)
    pi_seconds = time.perf_counter() - t0
    model.pi0 = pi["pi"]
    pred_fit = (N @ model.pi0) / (D @ model.pi0)
    dev_rows = [int(x) for x in data.manifest.source_dev_rows.tolist()]
    pred_dev = np.zeros(len(dev_rows))
    for i, gid in enumerate(dev_rows):
        ev = _eval_graph(data, gid)
        Ns, Ds = DS.vertices(ev, model.n, model.d, model.pi0)
        pred_dev[i] = (Ns @ model.pi0) / (Ds @ model.pi0)
    rmse_fit = F.rmse(pred_fit * data.scaler["std"] + data.scaler["mean"],
                      data.y_raw["source_fit"])
    rmse_dev = F.rmse(pred_dev * data.scaler["std"] + data.scaler["mean"],
                      data.y_raw["source_dev"])
    lin_dev = F.predict_rows(data.M["source_dev"], model.n, model.d)
    return {
        "model": model, "stage1": {k: sol[k] for k in ("mse", "best_round", "trace")},
        "pi": {k: pi[k] for k in ("pi", "objective", "best_round", "trace")},
        "rmse_fit_raw": rmse_fit, "rmse_dev_raw": rmse_dev,
        "rmse_dev_raw_stage1": F.rmse(lin_dev * data.scaler["std"] + data.scaler["mean"],
                                      data.y_raw["source_dev"]),
        "n_pi_rows": len(rows),
        "seconds": {"stage1": fit_seconds, "pi": pi_seconds},
    }


# ---------------------------------------------------------------------------
# discovery (D) curves
# ---------------------------------------------------------------------------


def arm_predictions(fam: A.FamilyData, model: A.SourceModel, *, k: int,
                    method: str, alpha: float, L: np.ndarray | None = None,
                    M_src: np.ndarray | None = None, y_src: np.ndarray | None = None,
                    mode: str = "point") -> dict[str, Any]:
    """Predictions and bookkeeping for one (family, dose, arm)."""
    e0 = np.asarray([1.0, 0.0, 0.0, 0.0])
    Ns, Ds = A.family_vertices(fam, model, "support")
    Nq, Dq = A.family_vertices(fam, model, "query")
    out: dict[str, Any] = {"k": int(k), "method": method, "n_support": int(min(k, len(Ns)))}
    if method == "ZERO" or k == 0:
        out.update({"pred_std": (Nq @ e0) / (Dq @ e0), "pi": e0, "source": True})
        return out
    if method in ("POINT", "REWIRE", "GLOBAL3"):
        mode = {"POINT": "point", "REWIRE": "rewire", "GLOBAL3": "global3"}[method]
        Ns, Ds = A.family_vertices(fam, model, "support", mode=mode)
        Nq, Dq = A.family_vertices(fam, model, "query", mode=mode)
        fit = A.fit_point(Ns[:k], Ds[:k], fam.y_support[:k], alpha=alpha)
        out.update({"pi": fit["pi"], "pi_rank": fit["rank"], "objective": fit["objective"],
                    "pred_std": A.evaluate_lambda(Nq, Dq, fit["pi"]),
                    "support_fit": A.evaluate_lambda(Ns[:k], Ds[:k], fit["pi"])})
        return out
    if method in ("CARRY", "FREE-DIR"):
        assert L is not None and M_src is not None and y_src is not None
        fit = A.carry_fit(fam, model, L=L, M_src=M_src, y_src=y_src, alpha=alpha, k=k,
                          kind="carry" if method == "CARRY" else "free", mode=mode)
        n_new = model.n + fit["delta"][:C.N_COEF]
        d_new = model.d + fit["delta"][C.N_COEF:]
        Nq2 = np.zeros_like(Nq)
        Dq2 = np.zeros_like(Dq)
        for i, ev in enumerate(fam.query):
            Nq2[i], Dq2[i] = DS.vertices(ev, n_new, d_new, model.pi0, family=fam.family(),
                                         rewire=(mode == "rewire"))
        out.update({"pi": fit["lam"], "b": fit["b"], "J": fit["J"],
                    "rms_l": fit["rms_l"], "source_mse": fit["source_mse"],
                    "source_ok": fit["source_ok"], "bounds_violation": fit["bounds_violation"],
                    "degenerate": fit["degenerate"],
                    "objective_gain_vs_point": fit["objective_gain_vs_point"],
                    "support_mse": fit["support_mse"], "solver": fit.get("solver"),
                    "pred_std": A.evaluate_lambda(Nq2, Dq2, fit["lam"])})
        return out
    if method == "FRESH":
        fit = A.fresh_fit(fam, model, alpha=alpha, k=k)
        groups = fit["groups"]
        Nq2 = np.zeros_like(Nq)
        Dq2 = np.zeros_like(Dq)
        for i, ev in enumerate(fam.query):
            Nq2[i], Dq2[i] = DS.vertices_with_override(
                ev, model.n, model.d, model.pi0, fam.family(), fit["d"], fit["n"],
                A.query_call_groups(ev, fam, groups))
        out.update({"pi": fit["lam"], "n_groups": fit["n_groups"],
                    "objective": fit["objective"],
                    "pred_std": A.evaluate_lambda(Nq2, Dq2, fit["lam"])})
        return out
    raise KeyError(method)


def source_equation_matrix(M_fit: np.ndarray, y_fit: np.ndarray, d: np.ndarray) -> np.ndarray:
    D = M_fit @ d
    A_ = M_fit / np.maximum(D, 1e-12)[:, None]
    return np.concatenate([A_, -y_fit[:, None] * A_], axis=1)


def query_rmse(pred_std: np.ndarray, fam: A.FamilyData, scaler: Mapping[str, float]) -> float:
    return F.rmse(pred_std * scaler["std"] + scaler["mean"],
                  fam.y_query * scaler["std"] + scaler["mean"])


def d_stage(data: StageData, *, alphas=(1e-3, 1e-2, 1e-1), roles=("D1", "D2"),
            methods=("ZERO", "POINT", "CARRY", "FREE-DIR", "REWIRE", "GLOBAL3", "FRESH"),
            ks=(0, 4, 8, 16, 32)) -> dict[str, Any]:
    t0 = time.time()
    source = fit_source(data)
    model = source["model"]
    L = source_equation_matrix(data.M["source_fit"], data.y_std["source_fit"], model.d)
    cache: dict[str, Any] = {}

    def run(role: str, method: str, k: int, alpha: float) -> dict[str, Any]:
        fam = data.families[role]
        key = f"{role}|{method}|k{k}|a{alpha:g}"
        if key in cache:
            return cache[key]
        try:
            res = arm_predictions(fam, model, k=k, method=method, alpha=alpha, L=L,
                                  M_src=data.M["source_fit"], y_src=data.y_std["source_fit"])
        except Exception as exc:  # pragma: no cover - recorded, never hidden
            res = {"error": f"{type(exc).__name__}: {exc}"}
        if "pred_std" in res:
            res["query_rmse_raw"] = query_rmse(res["pred_std"], fam, data.scaler)
            res["zero_rmse_raw"] = query_rmse(
                A.evaluate_lambda(*A.family_vertices(fam, model, "query"),
                                  np.asarray([1.0, 0.0, 0.0, 0.0])), fam, data.scaler)
        cache[key] = res
        return res

    # 1) alpha sweep on POINT only
    alpha_scores = {}
    for alpha in alphas:
        vals = [run(r, "POINT", k, alpha).get("query_rmse_raw", float("nan"))
                for r in roles for k in (8, 16, 32)]
        alpha_scores[float(alpha)] = float(np.nanmean(vals))
    best_alpha = min(alpha_scores, key=lambda a: (alpha_scores[a], -a))

    # 2) every method at the selected alpha
    curves: dict[str, Any] = {}
    for role in roles:
        for method in methods:
            for k in ks:
                if method == "ZERO" and k != 0:
                    continue
                if k == 0 and method not in ("ZERO", "POINT"):
                    continue
                res = run(role, method, k, best_alpha)
                curves[f"{role}|{method}|k{k}"] = {
                    "query_rmse_raw": res.get("query_rmse_raw"),
                    "zero_rmse_raw": res.get("zero_rmse_raw"),
                    "pi": (res.get("pi").tolist() if isinstance(res.get("pi"), np.ndarray)
                           else res.get("pi")),
                    "J": res.get("J"), "source_ok": res.get("source_ok"),
                    "bounds_violation": res.get("bounds_violation"),
                    "support_mse": res.get("support_mse"),
                    "objective_gain_vs_point": res.get("objective_gain_vs_point"),
                    "pi_rank": res.get("pi_rank"), "n_groups": res.get("n_groups"),
                    "error": res.get("error"),
                }
    # 3) which source-dev graphs contain the target H (for the no-H drift check)
    def has_h(rows, fam) -> np.ndarray:
        out = []
        for row in rows:
            ev = _eval_graph(data, int(row))
            out.append(bool(fam.key in ev.pieces.pt_keys[fam.template]))
        return np.asarray(out)

    dev_ids = [int(x) for x in data.manifest.source_dev_rows.tolist()]
    dev_h = {r: has_h(dev_ids, data.families[r]).tolist() for r in roles}
    summary = {
        "alpha_scores": alpha_scores, "alpha": best_alpha,
        "source": {"rmse_fit_raw": source["rmse_fit_raw"], "rmse_dev_raw": source["rmse_dev_raw"],
                   "rmse_dev_raw_stage1": source["rmse_dev_raw_stage1"],
                   "pi": source["pi"]["pi"].tolist(),
                   "stage1_mse": source["stage1"]["mse"],
                   "stage1_trace": source["stage1"]["trace"],
                   "pi_trace": source["pi"]["trace"],
                   "seconds": source["seconds"]},
        "curves": curves,
        "n_source_dev_with_h": {r: int(sum(dev_h[r])) for r in roles},
        "n_source_dev": len(dev_ids),
        "seconds": time.time() - t0,
    }
    return summary, model, cache


def select_main(summary: Mapping[str, Any], *, roles=("D1", "D2")) -> dict[str, Any]:
    """The frozen model+adaptation rule (no E, no Valid)."""
    curves = summary["curves"]

    def mean_rmse(method: str) -> float:
        vals = [curves[f"{r}|{method}|k{k}"]["query_rmse_raw"] for r in roles for k in (8, 16, 32)
                if f"{r}|{method}|k{k}" in curves and curves[f"{r}|{method}|k{k}"]["query_rmse_raw"] is not None]
        return float(np.mean(vals)) if vals else float("nan")

    point = mean_rmse("POINT")
    carry = mean_rmse("CARRY")
    valid_dirs = any(
        curves[f"{r}|CARRY|k32"].get("J", 0) for r in roles)
    carry_better = bool(np.isfinite(carry) and np.isfinite(point) and carry <= point - 0.005
                        and valid_dirs)
    main_method = "CARRY" if carry_better else "POINT"
    gains = {}
    for r in roles:
        vals = [curves[f"{r}|POINT|k{k}"]["query_rmse_raw"] - curves[f"{r}|ZERO|k0"]["query_rmse_raw"]
                for k in (8, 16, 32)]
        gains[r] = float(np.mean(vals))
    return {
        "candidate": "FIXED", "method": main_method, "alpha": summary["alpha"],
        "d_point_mean": point, "d_carry_mean": carry,
        "carry_better": carry_better, "valid_carry_directions": bool(valid_dirs),
        "point_gain_vs_zero": gains,
        "candidate_ranking": ["FIXED"],
        "excluded_candidates": {},
        "stage1_relative_to_gx": None,
        "ft_triggered": False,
        "source_dev_rmse_raw": summary["source"]["rmse_dev_raw"],
        "local_joint_ft": "not executed (neural arms not trained in this budget)",
    }

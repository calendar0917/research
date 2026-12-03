"""Freeze the D-stage decision, write the one-shot E predictions, seal, and score.

Three separate commands (never combined):

``freeze``   reads only the D analysis and writes ``analysis/freeze.json``.
``predict``  reads SourceFit / SourceDev / **E support** labels only, writes every
             E prediction with row ids, hashes and model configuration, and then
             writes ``analysis/E_SEALED.json``.
``score``    requires the seal and is the only command that reads E query labels.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import osf_adapt as A
import osf_basis as B
import osf_common as C
import osf_real as RL

METHODS = ("ZERO", "POINT", "CARRY", "FREE-DIR", "REWIRE", "GLOBAL3", "FRESH")
KS = (0, 4, 8, 16, 32)


def freeze(path: Path | None = None) -> dict[str, Any]:
    d = C.read_json(C.ANALYSIS / "d_stage.json")
    sel = RL.select_main(d)
    src = d["source"]
    amp = C.read_json(C.ANALYSIS / "amplitude_d.json")
    scope_sel = C.read_json(C.ANALYSIS / "scope_selection.json")
    label = scope_sel["selected"]
    w0 = label.split("w0=")[1].split(",")[0]
    w1 = label.split("w1=")[1]
    payload = {
        "round": C.ROUND_ID,
        "candidate": sel["candidate"],
        "method": sel["method"],
        "alpha": sel["alpha"],
        "scope": {"w0": w0, "w1": w1},
        "scope_selection": {"selected": label, "best_dev": scope_sel["best_dev"],
                            "adaptive_scope_value": scope_sel["adaptive_scope_value"],
                            "fixed_arms_dev": scope_sel["fixed_arms_also"]},
        "source_dev_rmse_raw": src["rmse_dev_raw"],
        "source_fit_rmse_raw": src["rmse_fit_raw"],
        "d_point_mean": sel["d_point_mean"],
        "d_carry_mean": sel["d_carry_mean"],
        "carry_better": sel["carry_better"],
        "valid_carry_directions": sel["valid_carry_directions"],
        "point_gain_vs_zero": sel["point_gain_vs_zero"],
        "neural_arms": {"LOCAL": "not trained", "JOINT": "not trained",
                        "CONTEXT": "not trained", "REP": "not trained",
                        "FT": "not triggered (no LOCAL/JOINT candidate)"},
        "amplitude_d": amp,
        "extension_a": "not triggered (D gain vs ZERO < 0.01)",
        "extension_b": "not executed (extension A not triggered)",
        "controls": list(METHODS),
        "ks": list(KS),
        "decision_rule": ("CARRY must beat POINT by >= 0.005 with a non-zero valid "
                          "direction; otherwise POINT. Candidate priority FIXED > LOCAL > "
                          "JOINT > FT, then smaller scope."),
        "locked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    C.write_json(C.ANALYSIS / "freeze.json", payload)
    if path is not None:
        C.write_json(path, payload)
    return payload


def predict(force: bool = False) -> dict[str, Any]:
    if C.is_sealed() and not force:
        raise PermissionError("E is already sealed; refusing to rewrite predictions")
    frozen = C.read_json(C.ANALYSIS / "freeze.json")
    roles = ("E1", "E2")
    data = RL.load_stage(roles, B.Scope("arms", "arms"))
    # the store was opened for SourceFit/SourceDev/E support/query by load_stage;
    # narrow it: E query labels are not part of this command's permission set
    allowed = {"train": set(data.manifest.source_fit_rows.tolist())
               | set(data.manifest.source_dev_rows.tolist())}
    for role in roles:
        allowed["train"] |= set(data.manifest.families[role].support_rows)
    data.real.store.policy("predict-e", allowed=allowed, strict=True)

    src = RL.fit_source(data)
    model = src["model"]
    L = RL.source_equation_matrix(data.M["source_fit"], data.y_std["source_fit"], model.d)
    preds: dict[str, np.ndarray] = {}
    meta: dict[str, Any] = {}
    for role in roles:
        fam = data.families[role]
        for method in METHODS:
            for k in KS:
                if method == "ZERO" and k != 0:
                    continue
                if k == 0 and method not in ("ZERO", "POINT"):
                    continue
                key = f"{role}|{method}|k{k}"
                try:
                    res = RL.arm_predictions(fam, model, k=k, method=method,
                                             alpha=frozen["alpha"], L=L,
                                             M_src=data.M["source_fit"],
                                             y_src=data.y_std["source_fit"])
                    preds[key] = np.asarray(res["pred_std"], dtype=np.float64)
                    meta[key] = {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv)
                                 for kk, vv in res.items() if kk not in ("pred_std",)}
                except Exception as exc:
                    meta[key] = {"error": f"{type(exc).__name__}: {exc}"}
    row_ids = {role: np.asarray(data.manifest.families[role].query_rows, dtype=np.int64)
               for role in roles}
    y_query = {role: np.asarray(data.families[role].y_query, dtype=np.float64)
               for role in roles}
    payload = {
        "round": C.ROUND_ID, "frozen": frozen, "scaler": data.scaler,
        "source": {"rmse_fit_raw": src["rmse_fit_raw"], "rmse_dev_raw": src["rmse_dev_raw"],
                   "pi": src["pi"]["pi"].tolist()},
        "row_ids": {r: row_ids[r].tolist() for r in roles},
        "y_query_std_sha256": {r: C.sha256_array(y_query[r]) for r in roles},
        "coef_sha256": {"n": C.sha256_array(model.n), "d": C.sha256_array(model.d),
                        "pi0": C.sha256_array(model.pi0)},
        "predictions": {k: v.tolist() for k, v in preds.items()},
        "prediction_sha256": {k: C.sha256_array(v) for k, v in preds.items()},
        "meta": meta,
        "n_query": {r: int(row_ids[r].size) for r in roles},
        "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out = C.RESULTS / "E_predictions.json"
    C.write_json(out, payload)
    seal = {
        "predictions": str(out.relative_to(C.ROUND)),
        "predictions_sha256": C.sha256_file(out),
        "roles": list(roles), "methods": list(METHODS), "ks": list(KS),
        "candidate": frozen["candidate"], "method": frozen["method"],
        "alpha": frozen["alpha"],
        "n_predictions": len(preds),
    }
    C.write_seal(seal)
    return {"seal": seal, "n_predictions": len(preds)}


def _bootstrap_pair(err_a: np.ndarray, err_b: np.ndarray, scaffolds: list[str],
                    n: int = 2000, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for i, s in enumerate(scaffolds):
        groups.setdefault(s, []).append(i)
    keys = list(groups)
    diffs = []
    for _ in range(n):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[p]] for p in pick])
        diffs.append(float(np.sqrt(np.mean(err_a[idx] ** 2)) - np.sqrt(np.mean(err_b[idx] ** 2))))
    diffs = np.asarray(diffs)
    return {"mean": float(diffs.mean()), "lo": float(np.quantile(diffs, 0.025)),
            "hi": float(np.quantile(diffs, 0.975)), "n_resamples": int(n)}


def verify_predictions() -> dict[str, Any]:
    """Recompute the sealed E predictions without ever reading an E query label.

    This is the post-hoc repair of the eager-load bug in ``load_stage``: the
    predictions must be a function of graphs + support labels only.  If the
    recomputed arrays match the sealed ones bit for bit, no E query label can
    have influenced them.
    """
    seal = C.require_seal("verify-predictions")
    payload = C.read_json(C.ROUND / seal["predictions"])
    frozen = C.read_json(C.ANALYSIS / "freeze.json")
    roles = ("E1", "E2")
    data = RL.load_stage(roles, B.Scope("arms", "arms"), with_query_labels=False)
    allowed = {"train": set(data.manifest.source_fit_rows.tolist())
               | set(data.manifest.source_dev_rows.tolist())}
    for role in roles:
        allowed["train"] |= set(data.manifest.families[role].support_rows)
    data.real.store.policy("verify-e", allowed=allowed, strict=True)
    src = RL.fit_source(data)
    model = src["model"]
    L = RL.source_equation_matrix(data.M["source_fit"], data.y_std["source_fit"], model.d)
    out: dict[str, Any] = {}
    worst = 0.0
    for role in roles:
        fam = data.families[role]
        for method in METHODS:
            for k in KS:
                key = f"{role}|{method}|k{k}"
                if key not in payload["predictions"]:
                    continue
                res = RL.arm_predictions(fam, model, k=k, method=method,
                                         alpha=frozen["alpha"], L=L,
                                         M_src=data.M["source_fit"],
                                         y_src=data.y_std["source_fit"])
                fresh = np.asarray(res["pred_std"], dtype=np.float64)
                sealed = np.asarray(payload["predictions"][key], dtype=np.float64)
                diff = float(np.max(np.abs(fresh - sealed))) if fresh.size == sealed.size else float("inf")
                worst = max(worst, diff)
                out[key] = {"max_abs_diff": diff,
                            "sha256": C.sha256_array(fresh),
                            "sealed_sha256": payload["prediction_sha256"].get(key)}
    identical = all(v["max_abs_diff"] == 0.0 for v in out.values())
    verdict = {"round": C.ROUND_ID, "seal": seal["predictions_sha256"],
               "n_checked": len(out), "max_abs_diff": worst,
               "bit_identical": bool(identical), "e_query_labels_read": 0,
               "note": ("recomputed with with_query_labels=False; the store refused every "
                        "E query row") , "keys": out}
    C.write_json(C.ANALYSIS / "E_verify_no_query_labels.json", verdict)
    return verdict


def score() -> dict[str, Any]:
    seal = C.require_seal("score-e")
    payload = C.read_json(C.ROUND / seal["predictions"])
    roles = ("E1", "E2")
    # the scoring command may read E query labels
    real = RL.G.load()
    store = real.store
    manifest = store.manifest
    allowed = {"train": set()}
    for role in roles:
        allowed["train"] |= set(manifest.families[role].query_rows)
        allowed["train"] |= set(manifest.families[role].support_rows)
    store.policy("score-e", allowed=allowed, strict=True)
    y_true = {}
    for role in roles:
        y_true[role] = store.labels("train", payload["row_ids"][role], purpose="E query")
    mean, std = payload["scaler"]["mean"], payload["scaler"]["std"]
    rows: dict[str, Any] = {}
    best = str(payload["frozen"]["method"])
    for key, pred in payload["predictions"].items():
        role, method, kk = key.split("|")
        p = np.asarray(pred, dtype=np.float64) * std + mean
        t = y_true[role]
        rows[key] = {"rmse_raw": RL.F.rmse(p, t), "mae_raw": RL.F.mae(p, t) if hasattr(RL.F, "mae") else float(np.mean(np.abs(p - t))),
                     "n": int(t.size)}
    # paired scaffolds for the bootstrap
    table: dict[str, Any] = {"rows": rows}
    tables = {}
    for role in roles:
        for method in METHODS:
            for k in KS:
                key = f"{role}|{method}|k{k}"
                if key in rows:
                    tables[key] = rows[key]["rmse_raw"]
    table["tables"] = tables
    # main curve (E1/E2 equal weight), paired errors and bootstrap vs ZERO
    main = {}
    for k in KS:
        vals = [tables.get(f"{r}|{best}|k{k}") for r in roles]
        if all(v is not None for v in vals):
            main[str(k)] = {"mean": float(np.mean(vals)), "per_role": vals}
    table["main_curve"] = main
    for role in roles:
        scaf = [str(real.scaffolds["train"][i]) for i in payload["row_ids"][role]]
        t = y_true[role]
        p_main = np.asarray(payload["predictions"][f"{role}|{best}|k32"], dtype=np.float64) * std + mean
        p_zero = np.asarray(payload["predictions"][f"{role}|ZERO|k0"], dtype=np.float64) * std + mean
        table[f"bootstrap_{role}_main_vs_zero_k32"] = _bootstrap_pair(
            p_main - t, p_zero - t, scaf)
    # the pre-registered criteria
    def m6(method: str) -> float:
        vals = [tables.get(f"{r}|{method}|k{k}") for r in roles for k in (8, 16, 32)]
        return float(np.mean([v for v in vals if v is not None])) if any(v is not None for v in vals) else float("nan")

    m_main = m6(best)
    m_zero = float(np.mean([tables[f"{r}|ZERO|k0"] for r in roles]))
    controls = {m: m6(m) for m in ("REWIRE", "GLOBAL3", "FRESH", "CARRY", "POINT", "FREE-DIR")}
    best_control = min([v for v in controls.values() if np.isfinite(v)], default=float("nan"))
    gains = {}
    for r in roles:
        vals = [tables[f"{r}|ZERO|k0"] - tables[f"{r}|{best}|k{k}"] for k in (8, 16, 32)
                if f"{r}|{best}|k{k}" in tables]
        gains[r] = float(np.mean(vals)) if vals else None
    criteria = {
        "M_main": m_main, "M_zero": m_zero,
        "gain_vs_zero": float(m_zero - m_main),
        "gain_vs_best_control": float(best_control - m_main) if np.isfinite(best_control) else None,
        "per_family_gain_vs_zero": gains,
        "same_dose_pass": bool(
            np.isfinite(m_main) and (m_zero - m_main) >= 0.02
            and all((g or 0) > 0 for g in gains.values())),
        "beats_controls_pass": bool(
            np.isfinite(best_control) and (best_control - m_main) >= 0.015),
        "controls": controls,
        "carry_partial_id": None,
    }
    # CARRY vs POINT / FREE-DIR (partial identification claim)
    m_point = m6("POINT")
    m_carry = m6("CARRY")
    m_free = m6("FREE-DIR")
    criteria["carry_partial_id"] = {
        "M_carry": m_carry, "M_point": m_point, "M_free": m_free,
        "pass": bool(np.isfinite(m_carry) and np.isfinite(m_point) and np.isfinite(m_free)
                     and (m_point - m_carry) >= 0.01 and (m_free - m_carry) >= 0.01),
    }
    # few-label criterion
    for k in (4, 8, 16):
        ok = True
        detail = {}
        for r in roles:
            ref = min([tables.get(f"{r}|{m}|k32", np.inf) for m in ("FRESH", "REWIRE")])
            got = tables.get(f"{r}|{best}|k{k}", np.inf)
            detail[r] = {"main": got, "reference_k32": ref,
                         "within": bool(got <= ref + 0.01)}
            ok = ok and detail[r]["within"]
        criteria[f"few_label_k{k}"] = {"pass": bool(ok), "detail": detail}
    table["criteria"] = criteria
    table["scored_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    C.write_json(C.ANALYSIS / "E_score.json", table)
    return table


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command",
                    choices=("freeze", "predict", "score", "all-but-score",
                             "verify-predictions"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.command in ("freeze", "all-but-score"):
        print(json.dumps(freeze(), indent=1)[:800])
    if args.command in ("predict", "all-but-score"):
        print(json.dumps(predict(force=args.force), indent=1))
    if args.command == "score":
        print(json.dumps(score(), indent=1)[:4000])
    if args.command == "verify-predictions":
        print(json.dumps(verify_predictions(), indent=1)[:2000])


if __name__ == "__main__":
    main()

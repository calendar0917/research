"""Frozen scoring of every arm, the pre-registered contrasts, and the decision.

Nothing here trains or selects.  The prediction archive and the checkpoint
hashes are read from ``prediction_lock.json``; the query labels are only
unlocked after that lock is presented to ``sct_labels.LabelGate``.

Primary endpoint: step 10, raw-y MAE.  Steps 1 and 5 are mechanism-consistency
diagnostics and are never used to pick a "best" step.

Contrasts (PROTOCOL §10), all positive = improvement with respect to the base:

    T_a(Q)        = R_BASE(Q) - R_a(Q)
    A_target      = R_NULL_mean(Q_target)   - R_TARGET(Q_target)
    A_background  = R_NULL_mean(Q_background) - R_TARGET(Q_background)
    S             = A_target - A_background
    B_target      = R_FULL(Q_target) - R_TARGET(Q_target)
    B_all         = R_FULL(Q_all)    - R_TARGET(Q_all)

``R_NULL_mean`` is the mean of the two NULL *risks*, not an ensemble of their
predictions.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

import sct_common as S
from sct_labels import LabelGate

BOOT_N = 2000
BOOT_SEED = 20261208
PRIMARY_STEP = 10
DIAG_STEPS = (1, 5)
ARMS = ("FULL", "TARGET", "NULL0", "NULL1", "RAW_FULL", "RAW_TARGET", "HEAD_ONLY", "JOINT")
GROUP_OF = {"D": "d_plus", "M": "monitor", "Q_target": "q_target", "Q_background": "q_background"}


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def load_everything():
    lock = S.read_json(S.ANALYSIS / "prediction_lock.json")
    arch_path = S.REPO / lock["prediction_archive"]
    if S.sha256_file(arch_path) != lock["prediction_archive_sha256"]:
        raise RuntimeError("prediction archive hash does not match the lock")
    z = np.load(arch_path)
    preds = {k: z[k] for k in z.files}
    cache = S.load_lcrc_train()
    support = S.load_support()
    gate = LabelGate(cache, support, log_path=S.ANALYSIS / "eval_label_access.jsonl")
    gate.unlock_query(lock["prediction_archive_sha256"], purpose="final query scoring")
    labels = {g: gate.get("Q" if g.startswith("Q_") else g,
                           preds[f"rows|{g}"], f"score_group_{g}") for g in GROUP_OF}
    return lock, preds, cache, support, gate, labels


def _risk(pred, y) -> float:
    return float(np.mean(np.abs(np.asarray(pred, np.float64) - np.asarray(y, np.float64))))


def _rows(preds, g) -> np.ndarray:
    return preds[f"rows|{g}"] if f"rows|{g}" in preds else preds[f"rows|{g}"]


# ---------------------------------------------------------------------------
# main table
# ---------------------------------------------------------------------------

def main_table(preds, labels, lock) -> pd.DataFrame:
    arms = [a for a in lock["arms"]]
    rows = []
    for arm in arms:
        for step in lock["steps"]:
            key = f"{arm}|{step}|"
            if key + "D" not in preds:
                continue
            for g in GROUP_OF:
                k = f"{arm}|{step}|{g}"
                if k not in preds:
                    continue
                rows.append({"arm": arm, "step": int(step), "group": g, "n": int(len(labels[g])),
                             "mae": _risk(preds[k], labels[g])})
    df = pd.DataFrame(rows)
    base = df[df.arm == "FULL"][df.step == 0].set_index("group")["mae"].to_dict()
    df["baseline_mae"] = df["group"].map(base)
    df["T_vs_base"] = df["baseline_mae"] - df["mae"]
    # Q_all = Q_target + Q_background
    extra = []
    for arm in df["arm"].unique():
        for step in sorted(df[df.arm == arm]["step"].unique()):
            sel = df[(df.arm == arm) & (df.step == step) & (df.group.isin(["Q_target", "Q_background"]))]
            if len(sel) != 2:
                continue
            n_t = sel[sel.group == "Q_target"]["n"].iloc[0]
            n_b = sel[sel.group == "Q_background"]["n"].iloc[0]
            m = (sel[sel.group == "Q_target"]["mae"].iloc[0] * n_t
                 + sel[sel.group == "Q_background"]["mae"].iloc[0] * n_b) / (n_t + n_b)
            extra.append({"arm": arm, "step": int(step), "group": "Q_all", "n": int(n_t + n_b),
                          "mae": float(m), "baseline_mae": float(np.nan), "T_vs_base": float(np.nan)})
    if extra:
        ex = pd.DataFrame(extra)
        base_all = ex[ex.arm == "FULL"][ex.step == 0]["mae"].iloc[0]
        ex["baseline_mae"] = base_all
        ex["T_vs_base"] = base_all - ex["mae"]
        df = pd.concat([df, ex], ignore_index=True)
    return df.sort_values(["group", "step", "arm"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------

def _boot_ci(values: np.ndarray, rng, n: int = BOOT_N) -> tuple[float, float]:
    """Percentile CI of the mean of ``values`` over molecule resamples."""
    values = np.asarray(values, np.float64)
    n_mol = len(values)
    idx = rng.integers(0, n_mol, size=(n, n_mol))
    means = values[idx].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _cluster_boot_ci(values: np.ndarray, clusters: np.ndarray, rng, n: int = BOOT_N):
    values = np.asarray(values, np.float64)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    pos = {c: np.flatnonzero(clusters == c) for c in uniq}
    out = np.empty(n)
    for b in range(n):
        pick = uniq[rng.integers(0, len(uniq), size=len(uniq))]
        acc, cnt = 0.0, 0
        for c in pick:
            idx = pos[c]
            acc += values[idx].sum()
            cnt += idx.size
        out[b] = acc / max(cnt, 1)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def scaffold_proxy(cache, rows) -> np.ndarray:
    """Cheap Bemis-Murcko-like cluster id: cyclic block skeleton signature.

    Identical multiset of biconnected cyclic blocks (sizes, atom types) plus the
    total atom count.  This is a *proxy* for scaffold identity, not a canonical
    Murcko scaffold.
    """
    import networkx as nx

    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    bp = np.asarray(cache["bond_ptr"], dtype=np.int64)
    bi = np.asarray(cache["bond_index"], dtype=np.int64)
    at = np.asarray(cache["atom_type"], dtype=np.int64)
    out = []
    for r in np.asarray(rows, dtype=np.int64).tolist():
        a0, a1 = int(ap[r]), int(ap[r + 1])
        b0, b1 = int(bp[r]), int(bp[r + 1])
        gph = nx.Graph()
        gph.add_nodes_from(range(a1 - a0))
        gph.add_edges_from((int(u), int(v)) for u, v in bi[b0:b1])
        blocks = []
        for comp in nx.biconnected_components(gph):
            if len(comp) >= 3:
                blocks.append((len(comp), tuple(sorted(int(at[a0 + i]) for i in comp))))
        out.append((int(a1 - a0), tuple(sorted(blocks))))
    ids = {sig: i for i, sig in enumerate(sorted(set(out), key=repr))}
    return np.asarray([ids[s] for s in out], dtype=np.int64)


# ---------------------------------------------------------------------------
# contrasts
# ---------------------------------------------------------------------------

def _group_stats(et, en0, en1, efull, ebase, rng, clusters=None):
    et = np.asarray(et, np.float64)
    en0 = np.asarray(en0, np.float64)
    en1 = np.asarray(en1, np.float64)
    efull = np.asarray(efull, np.float64)
    ebase = np.asarray(ebase, np.float64)
    d = 0.5 * (en0 + en1) - et
    out = {
        "n": int(len(et)),
        "risk_target": float(et.mean()), "risk_null0": float(en0.mean()),
        "risk_null1": float(en1.mean()), "risk_null_mean": float(0.5 * (en0.mean() + en1.mean())),
        "risk_full": float(efull.mean()), "risk_base": float(ebase.mean()),
        "A": float(0.5 * (en0.mean() + en1.mean()) - et.mean()),
        "A_vs_NULL0": float(en0.mean() - et.mean()),
        "A_vs_NULL1": float(en1.mean() - et.mean()),
        "A_ci": _boot_ci(d, rng),
        "A_trimmed5": _trimmed(d, 5),
        "frac_molecules_target_better_than_null_mean": float(np.mean(et < 0.5 * (en0 + en1))),
        "frac_molecules_target_better_than_null0": float(np.mean(et < en0)),
        "frac_molecules_target_better_than_null1": float(np.mean(et < en1)),
        "median_paired_error_change": float(np.median(d)),
        "B_full_minus_target": float(efull.mean() - et.mean()),
        "B_ci": _boot_ci(efull - et, rng),
        "T_target_vs_base": float(ebase.mean() - et.mean()),
        "T_target_vs_base_ci": _boot_ci(ebase - et, rng),
        "T_full_vs_base": float(ebase.mean() - efull.mean()),
        "T_full_vs_base_ci": _boot_ci(ebase - efull, rng),
        "mean_abs_error": {"base": float(ebase.mean()), "full": float(efull.mean()),
                           "target": float(et.mean()), "null0": float(en0.mean()),
                           "null1": float(en1.mean())},
    }
    if clusters is not None:
        out["A_cluster_bootstrap_ci"] = _cluster_mean_ci(d, clusters, rng)
        out["n_clusters"] = int(len(np.unique(clusters)))
    return out


def contrasts(preds, labels, lock, *, step: int = PRIMARY_STEP) -> dict:
    rng = np.random.default_rng(BOOT_SEED)
    out: dict = {"step": int(step), "bootstrap": {"n": BOOT_N, "seed": BOOT_SEED,
                                                  "unit": "query molecule (paired)",
                                                  "note": "single-seed, fixed-model-state query "
                                                          "uncertainty only; not training variance"},
                 "primary_endpoint": True}

    def abs_err(arm, g):
        return np.abs(np.asarray(preds[f"{arm}|{step}|{g}"], np.float64)
                      - np.asarray(labels[g], np.float64))

    def base_abs_err(g):
        return np.abs(np.asarray(preds[f"FULL|0|{g}"], np.float64) - np.asarray(labels[g], np.float64))

    risks = {}
    for arm in ARMS:
        for g in GROUP_OF:
            k = f"{arm}|{step}|{g}"
            if k in preds:
                risks[f"{arm}|{g}"] = _risk(preds[k], labels[g])
    out["risk"] = risks
    base = {g: _risk(preds[f"FULL|0|{g}"], labels[g]) for g in GROUP_OF}
    out["risk_base"] = base
    out["T"] = {k: base[k.split("|")[1]] - v for k, v in risks.items()}

    cache = S.load_lcrc_train()
    clus = {
        "Q_target": scaffold_proxy(cache, preds["rows|Q_target"]),
        "Q_background": scaffold_proxy(cache, preds["rows|Q_background"]),
    }
    groups = {}
    for g, clusters in clus.items():
        groups[g] = _group_stats(abs_err("TARGET", g), abs_err("NULL0", g), abs_err("NULL1", g),
                                 abs_err("FULL", g), base_abs_err(g), rng, clusters)
    cat = lambda a: np.concatenate([abs_err(a, "Q_target"), abs_err(a, "Q_background")])
    groups["Q_all"] = _group_stats(cat("TARGET"), cat("NULL0"), cat("NULL1"), cat("FULL"),
                                   np.concatenate([base_abs_err("Q_target"), base_abs_err("Q_background")]),
                                   rng)
    out["H1_groups"] = groups

    d_t = 0.5 * (abs_err("NULL0", "Q_target") + abs_err("NULL1", "Q_target")) - abs_err("TARGET", "Q_target")
    d_b = 0.5 * (abs_err("NULL0", "Q_background") + abs_err("NULL1", "Q_background")) \
        - abs_err("TARGET", "Q_background")
    out["A_target"] = float(groups["Q_target"]["A"])
    out["A_background"] = float(groups["Q_background"]["A"])
    out["S"] = float(groups["Q_target"]["A"] - groups["Q_background"]["A"])
    out["S_ci"] = _paired_difference_ci(d_t, d_b, rng)
    out["S_cluster_bootstrap"] = {
        "ci": _paired_difference_ci_cluster(d_t, d_b, clus["Q_target"], clus["Q_background"], rng),
        "n_clusters_target": int(len(np.unique(clus["Q_target"]))),
        "n_clusters_background": int(len(np.unique(clus["Q_background"]))),
        "cluster_definition": "cyclic-block skeleton proxy (block sizes + block atom types + atom count)",
    }

    if f"RAW_TARGET|{step}|Q_target" in preds:
        r_raw = {a: _risk(preds[f"{a}|{step}|Q_target"], labels["Q_target"])
                 for a in ("RAW_FULL", "RAW_TARGET")}
        e_rt, e_rf = abs_err("RAW_TARGET", "Q_target"), abs_err("RAW_FULL", "Q_target")
        out["RAW"] = {
            "risk": r_raw,
            "delta_RAW_TARGET_minus_RAW_FULL": float(r_raw["RAW_FULL"] - r_raw["RAW_TARGET"]),
            "ci": _boot_ci(e_rf - e_rt, rng),
            "T_RAW_full_vs_base": float(base["Q_target"] - r_raw["RAW_FULL"]),
            "T_RAW_target_vs_base": float(base["Q_target"] - r_raw["RAW_TARGET"]),
            "frac_molecules_raw_target_better": float(np.mean(e_rt < e_rf)),
        }
    if f"HEAD_ONLY|{step}|Q_target" in preds:
        out["localisation"] = {
            a: {"Q_target": _risk(preds[f"{a}|{step}|Q_target"], labels["Q_target"]),
                "Q_background": _risk(preds[f"{a}|{step}|Q_background"], labels["Q_background"]),
                "T_Q_target": float(base["Q_target"] - _risk(preds[f"{a}|{step}|Q_target"], labels["Q_target"])),
                "T_Q_background": float(base["Q_background"] - _risk(preds[f"{a}|{step}|Q_background"],
                                                                     labels["Q_background"]))}
            for a in ("HEAD_ONLY", "JOINT") if f"{a}|{step}|Q_target" in preds}
    return out


def _trimmed(values: np.ndarray, k: int) -> float:
    v = np.asarray(values, np.float64)
    if len(v) <= k:
        return float("nan")
    drop = np.argsort(-np.abs(v))[:k]
    keep = np.ones(len(v), dtype=bool)
    keep[drop] = False
    return float(v[keep].mean())


def _paired_difference_ci(a: np.ndarray, b: np.ndarray, rng, n: int = BOOT_N):
    """CI of mean(a) - mean(b) resampling the two groups independently-paired by molecule."""
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    ia = rng.integers(0, len(a), size=(n, len(a)))
    ib = rng.integers(0, len(b), size=(n, len(b)))
    diff = a[ia].mean(1) - b[ib].mean(1)
    return [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


def _paired_difference_ci_cluster(a, b, ca, cb, rng, n: int = BOOT_N):
    ia = _cluster_mean_draws(a, ca, rng, n)
    ib = _cluster_mean_draws(b, cb, rng, n)
    diff = ia - ib
    return [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))]


def _cluster_mean_draws(values, clusters, rng, n: int):
    values = np.asarray(values, np.float64)
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    pos = {c: np.flatnonzero(clusters == c) for c in uniq}
    out = np.empty(n)
    for i in range(n):
        pick = uniq[rng.integers(0, len(uniq), size=len(uniq))]
        acc, cnt = 0.0, 0
        for c in pick:
            idx = pos[c]
            acc += float(values[idx].sum())
            cnt += idx.size
        out[i] = acc / max(cnt, 1)
    return out


def _cluster_mean_ci(values, clusters, rng, n: int = BOOT_N):
    draws = _cluster_mean_draws(values, clusters, rng, n)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


# ---------------------------------------------------------------------------
# per-molecule / per-key tables
# ---------------------------------------------------------------------------

def per_molecule_frame(preds, labels, cache) -> pd.DataFrame:
    rows = []
    g_rows = {g: np.asarray(preds[f"rows|{g}"]) for g in GROUP_OF}
    clusters = {g: scaffold_proxy(cache, g_rows[g]) for g in ("Q_target", "Q_background")}
    for g in ("D", "M", "Q_target", "Q_background"):
        n = len(labels[g])
        r = g_rows[g]
        frame = {
            "group": [g] * n, "row": r.astype(int), "y": labels[g],
            "pred_base": preds[f"FULL|0|{g}"],
        }
        for arm in ARMS:
            k = f"{arm}|{PRIMARY_STEP}|{g}"
            if k in preds:
                frame[f"pred_{arm}"] = preds[k]
                frame[f"ae_{arm}"] = np.abs(preds[k] - labels[g])
        if g in clusters:
            frame["scaffold_proxy"] = clusters[g]
        rows.append(pd.DataFrame(frame))
    return pd.concat(rows, ignore_index=True)


def per_key_frame(preds, labels, cache, support) -> pd.DataFrame:
    import sct_common as S2

    keys = S2.load_zct_keys()
    ak2 = np.asarray(keys["atom_key2"], dtype=np.int64)
    ap = np.asarray(cache["atom_ptr"], dtype=np.int64)
    tgt = sorted(int(k) for k in np.asarray(support["target_keys"]).tolist())
    plan = dict(np.load(S2.CACHE / "plan.npz"))
    D = np.asarray(plan["D"], dtype=np.int64)
    q_rows = np.asarray(preds["rows|Q_target"], dtype=np.int64)
    ae = {a: np.abs(np.asarray(preds[f"{a}|{PRIMARY_STEP}|Q_target"], np.float64) - labels["Q_target"])
          for a in ("FULL", "TARGET", "NULL0", "NULL1")}
    out = []
    for k in tgt:
        carry_q = np.array([k in set(ak2[ap[r]:ap[r + 1]].tolist()) for r in q_rows.tolist()])
        n_don = int(sum(1 for m in D.tolist() if k in set(ak2[ap[m]:ap[m + 1]].tolist())))
        rec = {"key": k, "n_D_molecules": n_don, "n_Q_target_molecules": int(carry_q.sum())}
        if carry_q.any():
            for a in ae:
                rec[f"ae_{a}"] = float(ae[a][carry_q].mean())
            rec["A_key"] = float(0.5 * (rec["ae_NULL0"] + rec["ae_NULL1"]) - rec["ae_TARGET"])
            rec["B_key"] = float(rec["ae_FULL"] - rec["ae_TARGET"])
        out.append(rec)
    return pd.DataFrame(out).sort_values("key").reset_index(drop=True)


# ---------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------

A_BAR = 0.003
S_BAR = 0.003
B_BAR = 0.003
BACKGROUND_TOL = 0.001


def decide(con: dict, cal: dict, stats: dict, gates: dict, base: dict) -> dict:
    h1g = con["H1_groups"]
    qt, qb = h1g["Q_target"], h1g["Q_background"]
    checks = {}

    checks["H1_target_beats_base"] = bool(qt["T_target_vs_base"] > 0)
    checks["H1_A_target_ge_bar"] = bool(qt["A"] >= A_BAR)
    checks["H1_S_ge_bar"] = bool(con["S"] >= S_BAR)
    checks["H1_same_sign_both_nulls"] = bool(qt["A_vs_NULL0"] > 0 and qt["A_vs_NULL1"] > 0)
    checks["H1_A_ci_low_gt_0"] = bool(qt["A_ci"][0] > 0)
    s_ci = con.get("S_ci") or [float("nan"), float("nan")]
    checks["H1_S_ci_low_gt_0"] = bool(s_ci[0] > 0)
    checks["H1_not_tail_driven"] = bool(qt["A_trimmed5"] > 0
                                        and qt["frac_molecules_target_better_than_null_mean"] >= 0.5)
    h1_keys = [k for k in checks if k.startswith("H1_")]
    h1_pass = all(checks[k] for k in h1_keys)

    h2 = {}
    h2["B_target_ge_bar"] = bool(qt["B_full_minus_target"] >= B_BAR)
    h2["B_target_ci_low_gt_0"] = bool(qt["B_ci"][0] > 0)
    h2["target_does_not_hurt_background"] = bool(qb["T_target_vs_base"] >= -BACKGROUND_TOL)
    h2["target_does_not_hurt_all"] = bool(h1g["Q_all"]["T_target_vs_base"] >= -BACKGROUND_TOL)
    raw = con.get("RAW") or {}
    h2["raw_direction_consistent"] = bool(raw.get("delta_RAW_TARGET_minus_RAW_FULL", float("nan")) > 0) \
        if raw else False
    trav = _trajectory(con, stats)
    h2["trajectory_stable"] = bool(trav["ok"])
    h2_pass = bool(h1_pass and all(h2.values()))

    ampl = {}
    if raw:
        tgt_norm_gain = qt["T_target_vs_base"]
        ampl["norm_matched_TARGET_gain"] = float(tgt_norm_gain)
        ampl["raw_TARGET_gain"] = float(raw.get("T_RAW_target_vs_base", float("nan")))
        ampl["raw_TARGET_beats_raw_FULL"] = bool(raw.get("delta_RAW_TARGET_minus_RAW_FULL", -1) > 0)
        ampl["amplification_only"] = bool(tgt_norm_gain > 0 and not ampl["raw_TARGET_beats_raw_FULL"]
                                          and raw.get("T_RAW_target_vs_base", 0) <= 0)

    full_effect = h1g["Q_target"]["T_full_vs_base"]
    probe_ok = bool(full_effect > 0.0005)
    gates_ok = bool(gates.get("all_hard_gates_ok")) and bool(base.get("gates", {}).get("BASE_READY"))
    routing_support_ok = S.read_json(S.ANALYSIS / "mask_audit_plan.json")["gates"]["all_ok"]

    if not gates_ok:
        label, why = "INCONCLUSIVE", "engineering gates or BASE_READY failed"
    elif not routing_support_ok:
        label, why = "INSUFFICIENT_ROUTING_SUPPORT", "support gates failed"
    elif cal.get("verdict") != "CALIBRATED":
        label, why = "INCONCLUSIVE", "STEP_CALIBRATION_FAILED"
    elif not probe_ok:
        label, why = "NO_TRANSFER_AT_PROBE_SCALE", (
            f"FULL did not move Q_target (T_full={full_effect:+.6f}) inside this probe; "
            "H1/H2 cannot be judged fairly")
    elif h1_pass and h2_pass and not ampl.get("amplification_only", False):
        label, why = "ROUTING_PROMISING", "H1 and H2 both pass and amplification alone is excluded"
    elif h1_pass and h2_pass and ampl.get("amplification_only", False):
        label, why = "AMPLIFICATION_ONLY_OR_UNRESOLVED", "target gain disappears under the same-coefficient control"
    elif h1_pass:
        label, why = "STRUCTURAL_TRANSFER_ONLY", "H1 passes but no usable interference (H2) was shown"
    else:
        label, why = "NO_SELECTIVE_TRANSFER_EVIDENCE", "H1 did not reach the pre-registered bars"

    return {
        "verdict": label, "reason": why,
        "H1_checks": {k: checks[k] for k in h1_keys}, "H1_pass": h1_pass,
        "H2_checks": h2, "H2_pass": h2_pass,
        "amplification": ampl,
        "full_probe_effect_Q_target": float(full_effect),
        "probe_scale_ok": probe_ok,
        "bars": {"A": A_BAR, "S": S_BAR, "B": B_BAR, "background_tol": BACKGROUND_TOL},
        "documents_that_do_not_bound_the_claim": [
            "gradient cosine / gradient norm / parameter change are reported as mechanism diagnostics, never as evidence",
            "key-level statistics are support and consistency diagnostics, not independent replicates",
        ],
    }


TRAJECTORY_DRIFT_MAX = 0.02


def _trajectory(con: dict, stats: dict) -> dict:
    """Pre-registered stability check across the recorded steps 1/5/10.

    (a) the sign of ``R_FULL - R_TARGET`` on Q_target must not flip,
    (b) |R_TARGET(10) - R_TARGET(1)| <= 0.02 raw-y MAE,
    (c) every logged step finite and every arm completed.
    """
    steps = con.get("risk_by_step", {})
    signs, risks_t = [], {}
    for s in ("1", "5", "10"):
        r = steps.get(s, {})
        rf, rt = r.get("FULL|Q_target"), r.get("TARGET|Q_target")
        if rf is None or rt is None:
            return {"ok": False, "reason": f"missing risk at step {s}", "signs": signs}
        signs.append(float(np.sign(rf - rt)))
        risks_t[s] = {"FULL": float(rf), "TARGET": float(rt)}
    finite = all(math.isfinite(v) for d in risks_t.values() for v in d.values())
    drift = abs(risks_t["10"]["TARGET"] - risks_t["1"]["TARGET"])
    arms_ok = all(rec.get("status") == "ok" for rec in stats.get("arms", {}).values()
                  if rec.get("status") != "skipped_no_delta")
    ok = bool(len(set(signs)) == 1 and finite and drift <= TRAJECTORY_DRIFT_MAX and arms_ok)
    return {"ok": ok, "signs_full_minus_target": signs, "risks": risks_t,
            "target_drift_10_vs_1": float(drift), "drift_max": TRAJECTORY_DRIFT_MAX,
            "all_arms_completed": arms_ok}


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-decision", action="store_true")
    a = ap.parse_args()
    lock, preds, cache, support, gate, labels = load_everything()
    mt = main_table(preds, labels, lock)
    mt.to_csv(S.ANALYSIS / "main_table.csv", index=False)
    con = contrasts(preds, labels, lock)
    # step-wise contrast table (diagnostics)
    stepwise = {}
    for step in (1, 5, 10):
        stepwise[str(step)] = {f"{k}": v for k, v in
                               contrasts(preds, labels, lock, step=step)["risk"].items()}
    con["risk_by_step"] = stepwise
    S.write_json(S.ANALYSIS / "transfer_contrasts.json", con)
    pm = per_molecule_frame(preds, labels, cache)
    pm.to_csv(S.ANALYSIS / "per_molecule.csv", index=False)
    pk = per_key_frame(preds, labels, cache, support)
    pk.to_csv(S.ANALYSIS / "per_key.csv", index=False)
    S.write_json(S.ANALYSIS / "label_access_eval.json", gate.summary())
    if not a.skip_decision:
        cal = S.read_json(S.ANALYSIS / "step_calibration.json")
        stats = S.read_json(S.ANALYSIS / "intervention_stats.json")
        gates = S.read_json(S.ANALYSIS / "engineering_gates.json")
        base = S.read_json(S.RUNS / "base_LCRCA_s0" / "train.json")
        dec = decide(con, cal, stats, gates, base)
        S.write_json(S.ANALYSIS / "decision.json", dec)
        S.log(f"[decision] {dec['verdict']} :: {dec['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Supplementary diagnostics recomputed from the frozen tables (CPU, offline).

Nothing here changes a pre-registered endpoint; it only adds the descriptive
checks the report cites (FULL-vs-NULL, tail sensitivity, per-key consistency,
key-rarity relation, step-by-step risk).

    uv run python .../code/sct_supplement.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import sct_common as S

BOOT_N = 2000
BOOT_SEED = 20261208


def _boot_diff(a: np.ndarray, b: np.ndarray, rng, n: int = BOOT_N):
    ia = rng.integers(0, len(a), size=(n, len(a)))
    ib = rng.integers(0, len(b), size=(n, len(b)))
    d = a[ia].mean(1) - b[ib].mean(1)
    return [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def _boot_mean(v: np.ndarray, rng, n: int = BOOT_N):
    idx = rng.integers(0, len(v), size=(n, len(v)))
    return [float(np.percentile(v[idx].mean(1), 2.5)), float(np.percentile(v[idx].mean(1), 97.5))]


def _trim(v: np.ndarray, k: int = 5) -> float:
    if len(v) <= k:
        return float("nan")
    keep = np.ones(len(v), bool)
    keep[np.argsort(-np.abs(v))[:k]] = False
    return float(v[keep].mean())


def g11(stats: dict) -> dict:
    """G11 re-derived from the committed arm records (the gate file points here)."""
    arms = {}
    ok = True
    for arm, rec in stats.get("arms", {}).items():
        steps = rec.get("steps", [])
        finite = all(s.get("finite", False) for s in steps)
        moved = all((s.get("update_norm") or 0.0) > 0 for s in steps)
        enc_changed = bool(rec.get("encoder_changed"))
        reader_frozen = bool(rec.get("reader_frozen"))
        space = rec.get("updated_space")
        expected = {"encoder": (True, True), "reader": (False, False), "all": (True, False)}[space]
        good = bool(finite and moved and enc_changed == expected[0] and reader_frozen == expected[1]
                    and rec.get("status") == "ok")
        ok = ok and good
        arms[arm] = {"status": rec.get("status"), "finite": finite, "moved": moved,
                     "encoder_changed": enc_changed, "reader_frozen": reader_frozen,
                     "updated_space": space, "ok": good,
                     "cumulative_path_length": rec.get("cumulative_path_length"),
                     "max_relative_update_norm_error": rec.get("max_relative_update_norm_error")}
    return {
        "ok": bool(ok), "arms": arms,
        "criterion": ("every arm completed, every logged step finite, every update moved the "
                      "parameters, the encoder changed exactly when it was supposed to and the "
                      "reader stayed bitwise frozen exactly when it was supposed to"),
        "source": "analysis/intervention_stats.json",
    }


def write_main_table_md(mt: pd.DataFrame, con: dict) -> None:
    order = ["FULL", "TARGET", "NULL0", "NULL1", "RAW_FULL", "RAW_TARGET", "HEAD_ONLY", "JOINT"]
    groups = ["D", "M", "Q_target", "Q_background", "Q_all"]
    lines = ["# SCT v0 main table (raw-y MAE, step 10 = pre-registered endpoint)", ""]
    base = {g: float(mt[(mt.arm == "FULL") & (mt.step == 0) & (mt.group == g)].mae.iloc[0]) for g in groups}
    head = "| arm | " + " | ".join(f"{g} (base {base[g]:.5f})" for g in groups) + " |"
    lines.append(head)
    lines.append("|" + "---|" * (len(groups) + 1))
    for arm in order:
        row = [arm]
        for g in groups:
            sel = mt[(mt.arm == arm) & (mt.step == 10) & (mt.group == g)]
            row.append(f"{float(sel.mae.iloc[0]):.5f}" if len(sel) else "—")
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Pre-registered contrasts (Q_target unless stated)", "",
              f"* A_target = {con['A_target']:+.5f} {[round(x, 5) for x in con['H1_groups']['Q_target']['A_ci']]}",
              f"* A_background = {con['A_background']:+.5f} "
              f"{[round(x, 5) for x in con['H1_groups']['Q_background']['A_ci']]}",
              f"* S = {con['S']:+.5f} {[round(x, 5) for x in con['S_ci']]}",
              f"* B_target = {con['H1_groups']['Q_target']['B_full_minus_target']:+.5f} "
              f"{[round(x, 5) for x in con['H1_groups']['Q_target']['B_ci']]}",
              f"* T_FULL(Q_target) = {con['H1_groups']['Q_target']['T_full_vs_base']:+.5f}",
              f"* T_TARGET(Q_target) = {con['H1_groups']['Q_target']['T_target_vs_base']:+.5f}",
              f"* RAW_TARGET - RAW_FULL = {con['RAW']['delta_RAW_TARGET_minus_RAW_FULL']:+.5f} "
              f"{[round(x, 5) for x in con['RAW']['ci']]}", ""]
    (S.ANALYSIS / "main_table.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    rng = np.random.default_rng(BOOT_SEED)
    pm = pd.read_csv(S.ANALYSIS / "per_molecule.csv")
    pk = pd.read_csv(S.ANALYSIS / "per_key.csv")
    mt = pd.read_csv(S.ANALYSIS / "main_table.csv")
    out: dict = {"source": "per_molecule.csv / per_key.csv / main_table.csv", "seed": BOOT_SEED}

    def grp(name: str) -> pd.DataFrame:
        return pm[pm.group == name].reset_index(drop=True)

    qt, qb, mm, dd = grp("Q_target"), grp("Q_background"), grp("M"), grp("D")

    def arm_ae(df, arm):
        return df[f"ae_{arm}"].to_numpy(float)

    # ---- FULL vs the non-target path (not a pre-registered endpoint) ------
    def full_vs_null(df, name):
        ef = arm_ae(df, "FULL")
        en = 0.5 * (arm_ae(df, "NULL0") + arm_ae(df, "NULL1"))
        return {
            "group": name, "n": int(len(df)),
            "risk_full": float(ef.mean()), "risk_null_mean": float(en.mean()),
            "full_minus_null_mean": float(en.mean() - ef.mean()),
            # paired by molecule, exactly like the registered contrasts
            "ci_paired": _boot_mean(en - ef, rng),
            "ci_unpaired_reference": _boot_diff(en, ef, rng),
            "frac_molecules_full_better": float(np.mean(ef < en)),
        }

    out["FULL_vs_NULL_mean"] = [full_vs_null(d, n) for d, n in
                                ((qt, "Q_target"), (qb, "Q_background"), (mm, "M"), (dd, "D"))]

    # ---- tail sensitivity of the two registered contrasts -----------------
    a_t = 0.5 * (arm_ae(qt, "NULL0") + arm_ae(qt, "NULL1")) - arm_ae(qt, "TARGET")
    b_t = arm_ae(qt, "FULL") - arm_ae(qt, "TARGET")
    out["tail_sensitivity"] = {
        "A_target": {"full": float(a_t.mean()), "trim5": _trim(a_t, 5),
                     "trim10": _trim(a_t, 10),
                     "worst_abs_paired_changes": [float(x) for x in
                                                  np.sort(np.abs(a_t))[-5:][::-1]]},
        "B_target": {"full": float(b_t.mean()), "trim5": _trim(b_t, 5),
                     "trim10": _trim(b_t, 10),
                     "worst_abs_paired_changes": [float(x) for x in
                                                  np.sort(np.abs(b_t))[-5:][::-1]]},
        "note": ("the trimmed value is a sensitivity check only; the untrimmed "
                 "number stays the reported main metric"),
    }

    # ---- per-key consistency (diagnostic, keys are not replicates) -------
    kk = pk.dropna(subset=["A_key"])
    sp1 = stats.spearmanr(kk["n_D_molecules"], kk["A_key"])
    sp2 = stats.spearmanr(kk["n_Q_target_molecules"], kk["A_key"])
    out["per_key"] = {
        "n_keys": int(len(pk)), "n_keys_with_query_support": int(len(kk)),
        "n_keys_A_positive": int((kk["A_key"] > 0).sum()),
        "n_keys_B_positive": int((kk["B_key"] > 0).sum()),
        "median_A_key": float(kk["A_key"].median()), "median_B_key": float(kk["B_key"].median()),
        "sign_test_A": float(stats.binomtest(int((kk["A_key"] > 0).sum()), len(kk), 0.5).pvalue),
        "sign_test_B": float(stats.binomtest(int((kk["B_key"] > 0).sum()), len(kk), 0.5).pvalue),
        "spearman_A_vs_donor_support": {"rho": float(sp1.statistic), "p": float(sp1.pvalue)},
        "spearman_A_vs_query_support": {"rho": float(sp2.statistic), "p": float(sp2.pvalue)},
        "note": "a query molecule can carry several keys; keys are support diagnostics, not independent trials",
    }

    # ---- per-molecule win rates -----------------------------------------
    out["win_rates"] = {
        "Q_target_TARGET_better_than_NULL_mean": float(np.mean(arm_ae(qt, "TARGET")
                                                             < 0.5 * (arm_ae(qt, "NULL0") + arm_ae(qt, "NULL1")))),
        "Q_target_FULL_better_than_TARGET": float(np.mean(arm_ae(qt, "FULL") < arm_ae(qt, "TARGET"))),
        "Q_target_TARGET_better_than_base": float(np.mean(
            arm_ae(qt, "TARGET") < np.abs(qt["pred_base"] - qt["y"]))),
        "Q_background_TARGET_better_than_base": float(np.mean(arm_ae(qb, "TARGET") < np.abs(qb["pred_base"] - qb["y"]))),
    }

    # ---- step-wise risk (from main_table) --------------------------------
    steps = {}
    for step in (0, 1, 5, 10):
        sel = mt[mt.step == step]
        steps[str(step)] = {f"{r.arm}|{r.group}": float(r.mae) for r in sel.itertuples()}
    out["risk_by_step"] = steps

    # ---- donor-group and monitor behaviour ------------------------------
    out["arm_summary"] = {a: {"D": float(arm_ae(dd, a).mean()), "M": float(arm_ae(mm, a).mean()),
                              "Q_target": float(arm_ae(qt, a).mean()),
                              "Q_background": float(arm_ae(qb, a).mean())}
                          for a in ("FULL", "TARGET", "NULL0", "NULL1", "RAW_FULL",
                                    "RAW_TARGET", "HEAD_ONLY", "JOINT")}
    out["G11_derivation"] = g11(S.read_json(S.ANALYSIS / "intervention_stats.json"))
    S.write_json(S.ANALYSIS / "supplementary.json", out)
    write_main_table_md(mt, S.read_json(S.ANALYSIS / "transfer_contrasts.json"))
    S.log("[supplement] written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

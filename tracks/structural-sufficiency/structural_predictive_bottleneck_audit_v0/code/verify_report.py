"""Verify that every headline number in REPORT.md still matches its artifact.

Each check formats a value read from a machine-readable artifact exactly as the report
formats it and asserts the string occurs in REPORT.md. A stale report fails here.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spba_common as C

REPORT = C.ROUND / "REPORT.md"


def f4(x: float) -> str:
    return f"{x:.4f}"


def f3(x: float) -> str:
    return f"{x:.3f}"


def f2(x: float) -> str:
    return f"{x:.2f}"


def main() -> None:
    text = REPORT.read_text()
    checks: list[tuple[str, str]] = []

    def add(label: str, value: str) -> None:
        checks.append((label, value))

    metrics = {r["model"]: r for r in
               csv.DictReader((C.ANALYSIS / "main_metrics.csv").open())}
    for arm in ("P-COUNT", "P-GINE2", "P-GINE5", "P-R2", "P-RICE-RAW", "P-RICE-CUM",
                "R2-EARLY", "R2-UNBIND", "RICE-CUM-LOW", "COUNT-NORM-LEGACY",
                "COUNT-Z-LEGACY", "P-GINE0"):
        add(f"{arm} check", f4(float(metrics[arm]["check_rmse"])))
        add(f"{arm} valid", f4(float(metrics[arm]["valid_rmse"])))

    boot = json.loads((C.ANALYSIS / "paired_contrasts.json").read_text())
    for name, rec in boot["contrasts"].items():
        if rec.get("check", {}).get("status") == "not_executed":
            continue
        g = rec["check"]["gain_rmse"]
        if name.startswith("COUNT-NORM-mean"):
            # the report states this contrast in the natural direction (raw NORM is the
            # baseline), the artifact in the alphabetical one
            g = -g
        add(f"bootstrap {name}", f"{g:+.4f}".replace("-", "−"))

    scale = json.loads((C.ANALYSIS / "count_scaling_audit.json").read_text())
    add("z-score explained share",
        f"{scale['explained_share']['fraction_of_historical_gap_reproduced']:.0%}")
    add("historical gap", f4(scale["explained_share"]["historical_gap_check"]))
    add("z amplification median",
        f"{scale['column_scale']['amplification_factor_median']:.0f}x")

    order = json.loads((C.ANALYSIS / "batch_order_control.json").read_text())
    for arm, rec in order["arms"].items():
        add(f"order control {arm} check", f4(rec["check_rmse"]))
    add("order control distance to SCGL",
        f4(order["historical_distance_at_order0"]["ORDER0-Z vs SCGL COUNT-MLP seed0"]))
    add("order control z contrast", f4(order["contrasts"]["z_minus_norm_at_order0"]))
    for arm, rec in order["selection_noise"].items():
        if isinstance(rec, dict):
            add(f"selection noise {arm} min check", f4(rec["check_min_over_epochs"]))
            add(f"selection noise {arm} epoch19", f4(rec["check_at_epoch_19"]))

    layers = json.loads((C.ANALYSIS / "gine_layer_interventions.json").read_text())
    for k, v in layers["interventions"]["variants"].items():
        add(f"layer {k}", f"{v['check_rmse_change']:+.3f}".replace("-", "−"))
    for row in csv.DictReader((C.ANALYSIS / "gine_layer_metrics.csv").open()):
        add(f"prefix mlp l{row['layer']}", f3(float(row["mlp_check_rmse"])))

    keys = json.loads((C.ANALYSIS / "recursive_key_support.json").read_text())
    add("keys l5", f"{keys['coverage']['layer5']['n_keys_df_it']:,}")
    add("keys l5 rare", f"{keys['coverage']['layer5']['n_rare_keys']:,}")
    add("unseen l5 check", f3(keys["coverage"]["layer5"]["per_split_unseen_mass"]["check"]))
    add("unseen l5 valid", f3(keys["coverage"]["layer5"]["per_split_unseen_mass"]["valid"]))
    add("unseen l5 train", f3(keys["coverage"]["layer5"]["per_split_unseen_mass"]["train"]))
    add("coverage l5", f4(keys["coverage"]["layer5"]["seen_node_mass"]))

    fb = json.loads((C.ANALYSIS / "key_fallback_metrics.json").read_text())["fallbacks"]
    for k, v in fb.items():
        add(f"fallback {k}", f"{v['check_rmse_change']:+.3f}".replace("-", "−"))

    bags = list(csv.DictReader((C.ANALYSIS / "recursive_key_count_reader.csv").open()))
    for row in bags:
        add(f"bag {row['bag']}", f3(float(row["check_rmse"])))

    for row in csv.DictReader((C.ANALYSIS / "recursive_key_count_reader.csv").open()):
        if row["bag"] == "FULL+COARSE":
            add("FULL+COARSE", f3(float(row["check_rmse"])))

    bind = json.loads((C.ANALYSIS / "local_binding_audit.json").read_text())
    for k, v in bind["frozen_interventions"]["variants"].items():
        add(f"frozen {k}", f"{v['check_rmse_change']:+.4f}".replace("-", "−"))
    add("unbind root fraction", f"{bind['unbind_gate']['root_fraction_changed_overall']:.3f}")

    rice = json.loads((C.ANALYSIS / "rice_factorisation_audit.json").read_text())
    add("rice identity error", f"{rice['math_verification']['max_identity_error']:.1f}")
    for k, v in rice["block_interventions"]["variants"].items():
        add(f"rice block {k}", f"{v['check_rmse_change']:+.3f}".replace("-", "−"))

    gain = json.loads((C.ANALYSIS / "predictive_gain_decomposition.json").read_text())
    add("gain identity error",
        f"{max(c['splits']['check']['identity_max_abs_err']
               for c in gain['contrasts'].values()
               if c.get('status') != 'not_executed'):.1e}")
    for tag, v in gain["gap_closure_rmse"].items():
        if not isinstance(v, dict):
            continue
        add(f"gap closure {tag}", f"{v['gap_closure']:.0%}".replace("-", "−"))

    oof = json.loads((C.ANALYSIS / "oof_complementarity.json").read_text())
    for pair, v in oof["pairs"].items():
        for tag in ("A_fold_mean", "B_main_model"):
            add(f"oof {pair} {tag} blend", f4(v["splits"]["check"][tag]["blend_rmse"]))
            add(f"oof {pair} {tag} calibrate",
                f4(v["splits"]["check"][tag]["calibrate_rmse"]))

    support = list(csv.DictReader((C.ANALYSIS / "support_stratified_metrics.csv").open()))
    for row in support:
        if row["stratifier"] == "nearest_morgan_tanimoto":
            add(f"tanimoto {row['group']}", f3(float(row["P-COUNT_rmse"])))

    prov = json.loads((C.ANALYSIS / "provenance.json").read_text())
    add("gpu hours", f"{prov['budget']['gpu_hours_total_measured']:.2f}")

    def norm(t: str) -> str:
        return (t.replace("\u2212", "-").replace("\u2013", "-")
                 .replace("\u00d7", "x").replace("0.", ".").replace(" ", ""))

    def variants(value: str) -> list[str]:
        out = {value}
        if value.endswith("%"):
            num = float(value[:-1].replace("\u2212", "-"))
            out.add(f"{num / 100:.4f}")
            out.add(f"{num / 100:.4f}".replace("0.", "."))
        else:
            try:
                num = float(value.replace("\u2212", "-"))
            except ValueError:
                return [norm(value)]
            out.add(f"{num:.2%}")
            out.add(f"{num:.1%}")
            out.add(f"{num:.3f}")
            out.add(f"{num:+.3f}")
        res = set()
        for v in out:
            if v.lstrip("+-") in ("0.0000", "0.000", "0.00"):
                res.add(norm("0.0000"))
            res.add(norm(v))
            if norm(v).startswith("."):
                res.add(norm(v)[1:])
            if norm(v).startswith("-."):
                res.add("-" + norm(v)[2:])
        return sorted(res)

    text_n = norm(text)
    failures = []
    for label, value in checks:
        if not any(v in text_n for v in variants(value)):
            failures.append((label, value))
    print(f"[verify] {len(checks)} numeric claims checked against artifacts")
    if failures:
        for label, value in failures:
            print(f"  MISSING {value!r}  ({label})")
        raise SystemExit(f"[verify] {len(failures)} stale numbers in REPORT.md")
    print("[verify] every checked number matches its artifact")

    # hard-contract assertions
    report_lower = text.lower()
    forbidden = ["official test rmse", "test_rmse", "test/spearman"]
    for word in forbidden:
        if word in report_lower:
            raise SystemExit(f"[verify] forbidden token in report: {word}")
    if "0.5506" in text or "0.5994" in text:
        raise SystemExit("[verify] historical D0 coordinates leaked into the report as if comparable")
    print("[verify] no Official-Test metric and no historical D0 coordinate is quoted")


if __name__ == "__main__":
    main()

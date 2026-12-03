"""Assemble every number of the round into markdown tables + a summary JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

import osf_common as C

KS = (0, 4, 8, 16, 32)
METHODS = ("ZERO", "POINT", "CARRY", "FREE-DIR", "REWIRE", "GLOBAL3", "FRESH")


def _load(name: str, default=None):
    path = C.ANALYSIS / name
    if not path.is_file():
        return default
    return C.read_json(path)


def tables() -> dict[str, Any]:
    out: dict[str, Any] = {}
    synth = _load("synth_gate.json", {})
    checks = _load("checks.json", {})
    d = _load("d_stage.json", {})
    e = _load("E_score.json", {})
    amp = _load("amplitude_d.json", {})
    full_fixed = _load("full_fixed.json", {})
    full_gx = _load("full_gx.json", {})
    gx_source = _load("gx_source.json", {})
    comp = _load("full_competitiveness.json", {})
    freeze = _load("freeze.json", {})
    ex = _load("real_examples.json", {})

    lines: list[str] = []
    if synth:
        pos = synth["positive"]
        lines.append("### Synthetic gate (independent generator, seed 0)\n")
        lines.append(f"sigma_y = {synth['sigma_y']:.6f}; passed = **{synth['passed']}**\n")
        lines.append("| scope | dev RMSE |")
        lines.append("|---|---|")
        for key, val in sorted(pos["dev_rmse"].items(), key=lambda kv: kv[1]):
            mark = " **(true)**" if key == "0,1,3" else ""
            lines.append(f"| {key} | {val:.3e}{mark} |")
        lines.append("")
        lines.append(f"table alignment: d err {pos['table_err_d']:.2e}, n err "
                     f"{pos['table_err_n']:.2e}; H rank {pos['h_rank']} "
                     f"(null {pos['h_null']}); forward vs enumeration "
                     f"{pos['forward_vs_enumeration_max_abs']:.2e}\n")
        lines.append("| new connection | rank(8) | rank(32) | main RMSE/sigma | zero RMSE/sigma | oracle |")
        lines.append("|---|---|---|---|---|---|")
        for conn, v in synth["new_operations"].items():
            lines.append(f"| {conn} | {v['rank8']} | {v['rank32']} | "
                         f"{v['query_rmse_over_sigma']:.2e} | {v['zero_over_sigma']:.4f} | "
                         f"{v['oracle_rmse']:.2e} |")
        lines.append("")
        lines.append("| locked connection | main RMSE/sigma | FRESH RMSE/sigma | ZERO/sigma |")
        lines.append("|---|---|---|---|")
        for conn, v in synth["locked_fresh"].items():
            lines.append(f"| {conn} | {v['main_over_sigma']:.2e} | {v['fresh_over_sigma']:.4f} | "
                         f"{v['zero_rmse']/synth['sigma_y']:.4f} |")
        lines.append("")
        u = synth["unidentifiable"]
        lines.append(f"unidentifiable world: mixed rank {u['mixed_rank']}, blocked rank "
                     f"{u['blocked_rank']} (x10/÷10 {u['rank_x10_div10']}), block-scale "
                     f"residual max {max(u['block_scale_residual']):.2e}, support labels identical "
                     f"{u['source_and_support_identical']}, cross-block query RMSE difference "
                     f"{u['query_world_rmse_diff']:.4f} ({u['query_world_rmse_diff_over_sigma']:.3f} sigma), "
                     f"feasible interval width {u['feasible_interval_width_mean']:.3f}, bridged rank "
                     f"{u['bridged_rank']}, bridged query RMSE {u['bridged_query_rmse_over_sigma']:.2e} sigma\n")
        lines.append(f"noise: observed RMSE {synth['noise']['observed_rmse']:.4f} vs clean "
                     f"{synth['noise']['clean_rmse']:.4f}; misspecification (max(Y,c)) shadowed "
                     f"fractions " + ", ".join(f"{k} {v['shadowed_fraction']:.2f}"
                                               for k, v in synth["misspecification"].items()) + "\n")
        lines.append("| second source world | main RMSE | wrong-table RMSE |")
        lines.append("|---|---|---|")
        for conn, v in synth["second_source"].items():
            lines.append(f"| {conn} | {v['main_query_rmse']:.2e} | {v['wrong_source_query_rmse']:.4f} |")
    out["synth"] = synth

    if checks:
        lines.append("\n### Correctness checks\n")
        lines.append(f"records ok = {checks['records']['ok']}, model ok = "
                     f"{checks['model']['ok']}, labels ok = {checks['labels']['ok']}\n")
        m = checks["model"]
        lines.append(f"forward vs M {m['forward_vs_M']:.1e}, ratio vs explicit A "
                     f"{m['ratio_vs_A']:.1e}, scale invariance {m['scale_invariance']:.1e}, "
                     f"min denominator {m['min_denominator']:.4f}, mixture-bound violations "
                     f"{m['mixture_bound_violations']}, reorder error {m['reorder_error']:.1e}\n")

    if d:
        s = d["source"]
        lines.append("\n### Real source model (FIXED, scope arms/arms)\n")
        lines.append(f"SourceFit raw RMSE {s['rmse_fit_raw']:.4f}, SourceDev raw RMSE "
                     f"{s['rmse_dev_raw']:.4f} (stage-1 only {s['rmse_dev_raw_stage1']:.4f}); "
                     f"source pi = {s['pi']}; alpha = {d['alpha']}\n")
        lines.append("| family | method | " + " | ".join(f"k={k}" for k in KS) + " |")
        lines.append("|---|---|" + "---|" * len(KS))
        for role in ("D1", "D2"):
            for method in METHODS:
                cells = []
                for k in KS:
                    key = f"{role}|{method}|k{k}"
                    v = d["curves"].get(key, {}).get("query_rmse_raw")
                    cells.append("—" if v is None else f"{v:.4f}")
                lines.append(f"| {role} | {method} | " + " | ".join(cells) + " |")
        lines.append("\nselection: " + json.dumps(d.get("selection", {}))[:600] + "\n")

    if e:
        lines.append("\n### Independent E (main = FIXED+%s, alpha=%s)\n" % (
            freeze.get("method"), freeze.get("alpha")))
        lines.append("| family | method | " + " | ".join(f"k={k}" for k in KS) + " |")
        lines.append("|---|---|" + "---|" * len(KS))
        for role in ("E1", "E2"):
            for method in METHODS:
                cells = []
                for k in KS:
                    v = e["tables"].get(f"{role}|{method}|k{k}")
                    cells.append("—" if v is None else f"{v:.4f}")
                lines.append(f"| {role} | {method} | " + " | ".join(cells) + " |")
        crit = e["criteria"]
        lines.append("\ncriteria: " + json.dumps({k: crit[k] for k in
                                                  ("M_main", "M_zero", "gain_vs_zero",
                                                   "gain_vs_best_control", "same_dose_pass",
                                                   "beats_controls_pass")}, indent=1) + "\n")
        lines.append("controls M: " + json.dumps(crit["controls"]) + "\n")
        lines.append("CARRY partial identification: " + json.dumps(crit["carry_partial_id"]) + "\n")
        lines.append("few-label: " + json.dumps({k: v["pass"] for k, v in crit.items()
                                                 if k.startswith("few_label")}) + "\n")
        for key in e:
            if key.startswith("bootstrap_"):
                lines.append(f"{key}: {json.dumps(e[key])}\n")
    if amp:
        lines.append("\n### Reachable amplitude (four vertices, frozen source model)\n")
        lines.append("| row set | mean spread (std) | mean spread (raw) | oracle interval RMSE | zero RMSE |")
        lines.append("|---|---|---|---|---|")
        for key, v in amp.items():
            lines.append(f"| {key} | {v['spread_std_mean']:.4f} | {v['spread_raw_mean']:.4f} | "
                         f"{v.get('oracle_interval_rmse_std', float('nan')):.4f} | "
                         f"{v.get('zero_rmse_std', float('nan')):.4f} |")

    if full_fixed or full_gx:
        lines.append("\n### Full Official Train performance (after the E seal)\n")
        if full_fixed:
            lines.append(f"FIXED: Train RMSE {full_fixed['train_rmse_raw']:.4f}, "
                         f"Official Valid RMSE **{full_fixed['valid_rmse_raw']:.4f}** "
                         f"(unique bounded solution, no epochs)\n")
        if full_gx:
            lines.append(f"GX-COMMON-FIXED-s0: best {full_gx['best']['valid_rmse_raw']:.4f} "
                         f"(epoch {full_gx['best']['epoch']}), final "
                         f"{full_gx['final']['valid_rmse_raw']:.4f}, last20 "
                         f"{full_gx['last20']['valid_rmse_raw']:.4f}, "
                         f"{full_gx['gpu_hours']:.3f} A100-h\n")
        if comp:
            lines.append("competitiveness: " + json.dumps(comp, indent=1) + "\n")
    if gx_source:
        lines.append("\n### GX source reference (SourceFit 2027 -> SourceDev 226)\n")
        lines.append(f"best dev {gx_source['best_dev']}, final {gx_source['final_dev']:.4f}, "
                     f"last20 {gx_source['last20_dev']:.4f}, {gx_source['gpu_hours']:.3f} A100-h\n")

    text = "\n".join(lines)
    C.atomic_write_text(C.ANALYSIS / "report_tables.md", text + "\n")
    out["tables_markdown"] = text
    C.write_json(C.ANALYSIS / "summary.json", {
        "round": C.ROUND_ID,
        "synth_passed": synth.get("passed"),
        "source_dev_rmse_raw": d.get("source", {}).get("rmse_dev_raw"),
        "alpha": d.get("alpha"),
        "main_method": freeze.get("method"),
        "E": e.get("criteria") if e else None,
        "full_fixed_valid": full_fixed.get("valid_rmse_raw"),
        "full_gx": None if not full_gx else {k: full_gx[k] for k in ("best", "final", "last20")},
        "gx_source": None if not gx_source else {"best_dev": gx_source["best_dev"],
                                                 "last20_dev": gx_source["last20_dev"]},
        "competitiveness": comp,
    })
    return out


if __name__ == "__main__":
    res = tables()
    print(res["tables_markdown"][:6000])
